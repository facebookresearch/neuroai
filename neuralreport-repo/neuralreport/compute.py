# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Compute observability for validation runs (banner, phase timing, device probe).

Banner and device probes are dependency-light and best-effort. Timing contexts
preserve application failures while making the execution and phase breakdown
visible without modifying ``neuralset``.
"""

import contextlib
import logging
import shutil
import time
import typing as tp

from ._timing import stopwatch
from ._timing_record import parse_phase_timings, parse_timing_block

logger = logging.getLogger(__name__)


def _cuda_summary() -> str:
    """One-line description of CUDA visibility in *this* process.

    Reflects the process that calls it: for a local (``cluster=None``) run this
    is where extraction/scoring actually happens, so the device reported here is
    the one the embedding model will use.  For a SLURM run the real device is
    resolved on the worker, not here (see :func:`log_compute_banner`).
    """
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch should be present, but never fail
        return "torch unavailable"
    if not torch.cuda.is_available():
        return "CUDA not available (will run on CPU)"
    count = torch.cuda.device_count()
    try:
        names = ", ".join(torch.cuda.get_device_name(i) for i in range(count))
    except Exception:  # noqa: BLE001
        names = "?"
    return f"CUDA available: {count} device(s) [{names}]"


def _slurm_reachable() -> bool:
    """True when a SLURM client (``sbatch``) is on PATH."""
    return shutil.which("sbatch") is not None


def log_compute_banner(infra: tp.Mapping[str, tp.Any] | None) -> None:
    """Log a compact banner describing how/where this run will compute.

    Surfaces, in one place at the start of a task:

    * CUDA visibility in the report process (the device a *local* run uses);
    * whether SLURM is reachable from this host;
    * the effective executor (``cluster``), partition, and GPU/CPU request that
      the merged ``infra`` will hand to exca.

    For ``cluster=slurm`` the extraction/scoring runs on workers, so the device
    is resolved there; the banner says as much rather than implying the report
    host's GPU is used.
    """
    try:
        infra = dict(infra or {})
        cluster = infra.get("cluster")
        partition = infra.get("slurm_partition")
        gpus = infra.get("gpus_per_node")
        cpus = infra.get("cpus_per_task")
        logger.info("=== compute ===")
        logger.info("  report process: %s", _cuda_summary())
        logger.info("  slurm client reachable: %s", _slurm_reachable())
        if cluster in (None, "local"):
            where = (
                "in this process (local)"
                if cluster is None
                else "in local exca subprocess(es)"
            )
            logger.info(
                "  executor: cluster=%r -> extraction/scoring run %s; device "
                "resolved here",
                cluster,
                where,
            )
        else:
            # Each job resolves its own placement (run-wide / GPU-only values
            # over the site defaults), so show both kinds.
            from ._placement import resolve_slurm_placement

            partition = "cpu jobs: {}, gpu jobs: {}".format(
                resolve_slurm_placement(infra, gpu=False).get(
                    "slurm_partition", "cluster default"
                ),
                resolve_slurm_placement(infra, gpu=True).get(
                    "slurm_partition", "cluster default"
                ),
            )
            logger.info(
                "  executor: cluster=%r partition=%r -> extraction/scoring run "
                "on SLURM workers; device resolved on the worker (gpus_per_node="
                "%s, cpus_per_task=%s requested where applicable)",
                cluster,
                partition,
                gpus,
                cpus,
            )
        logger.info("===============")
    except Exception:  # noqa: BLE001 - banner is best-effort
        logger.debug("compute banner failed", exc_info=True)


def describe_extractor_device(extractor_dict: tp.Mapping[str, tp.Any]) -> None:
    """Log the *resolved* device + infra of a feature/neuro extractor config.

    Validates a copy of *extractor_dict* (cheap: model construction only checks
    the HF snapshot, model weights stay lazy) so ``device="auto"`` is resolved to
    the concrete device that will be used, and reports the extractor's own infra
    (cluster + GPU request).  This is the single most useful line for answering
    "did the embedding actually run on a GPU?".

    Best-effort: any failure (no ``infra``/``device`` field, validation error)
    is swallowed and logged at debug level.
    """
    try:
        name = extractor_dict.get("name")
        if name is None:
            return
        import neuralset.extractors as nse

        extractor = nse.BaseExtractor.model_validate(dict(extractor_dict))
        device = getattr(extractor, "device", None)
        sub = getattr(extractor, "infra", None)
        if device is None and sub is None:
            return
        bits = [f"extractor={name}"]
        if device is not None:
            bits.append(f"device={device}")
        if sub is not None:
            bits.append(
                f"infra.cluster={getattr(sub, 'cluster', None)} "
                f"gpus_per_node={getattr(sub, 'gpus_per_node', None)} "
                f"cpus_per_task={getattr(sub, 'cpus_per_task', None)}"
            )
        logger.info("  %s", " | ".join(bits))
        _warn_slow_image_processor(name, extractor)
    except Exception:  # noqa: BLE001 - device probe is best-effort
        logger.debug("extractor device probe failed", exc_info=True)


def _warn_slow_image_processor(name: str, extractor: tp.Any) -> None:
    """Warn when a HuggingFaceImage extractor would use the *slow* processor.

    The slow HF image processor (``BitImageProcessor`` & friends) resizes and
    normalises each variable-size image in pure Python on the main thread. On
    large stimuli (e.g. THINGS images up to 3000x3000) this runs at ~1.5 img/s
    and leaves the GPU idle, dominating embedding time; the fast processor is
    ~170x faster. Catch the omission early and point at the one-line fix.
    """
    if name != "HuggingFaceImage":
        return
    hf_config = getattr(extractor, "hf_config", None)
    proc_kwargs = getattr(hf_config, "processor_kwargs", None) or {}
    if proc_kwargs.get("use_fast") is True:
        return
    logger.warning(
        "  %s uses the SLOW image processor (use_fast not set): expect ~1.5 "
        "img/s with the GPU idle on large images. Set "
        "hf_config.processor_kwargs={'do_rescale': False, 'use_fast': True} "
        "for a ~170x speedup.",
        name,
    )


class PhaseTimings:
    """One invocation clock with nonoverlapping coarse phases and step details.

    Use ``phase(name)`` around sequential work, ``record(..., external=True)``
    for durations measured before invocation entry, and ``snapshot()`` whenever
    the caller needs elapsed, accounted and overhead seconds. Step details are
    a breakdown of their phase, not additional time to add to it.
    """

    def __init__(self) -> None:
        self._started = time.perf_counter()
        self._timings: dict[str, float] = {}
        self._accounted: dict[str, float] = {}
        self._active_phase: str | None = None
        self.steps: dict[str, dict[str, float]] = {}

    @contextlib.contextmanager
    def phase(self, label: str) -> tp.Iterator[None]:
        """Measure a coarse phase, also recording its elapsed time on error."""
        if self._active_phase is not None:
            raise RuntimeError(
                "PhaseTimings phases must be sequential; use step timings for nested work"
            )
        self._active_phase = label
        logger.info("[phase] %s: start", label)
        try:
            with stopwatch() as measured:
                yield
        finally:
            self._active_phase = None
            self.record(label, measured.seconds)
            logger.info("[phase] %s: done in %s", label, _fmt_duration(measured.seconds))

    def record(self, label: str, seconds: float, *, external: bool = False) -> None:
        """Accumulate measured seconds; external phases do not count toward elapsed.

        Repeated labels are summed consistently in logs, HTML and stored records.
        Invalid measurements are logged and omitted, never treated as zero.
        """
        valid = parse_phase_timings([(label, seconds)])
        if label not in valid:
            return
        self._timings[label] = self._timings.get(label, 0.0) + valid[label]
        if not external:
            self._accounted[label] = self._accounted.get(label, 0.0) + valid[label]

    def items(self) -> list[tuple[str, float]]:
        """A defensive copy of phase totals, in first-seen order."""
        return list(parse_phase_timings(self._timings).items())

    def snapshot(self) -> dict[str, tp.Any]:
        """Current schema-0 phase/step data and invocation elapsed accounting.

        The caller determines the boundary by when it samples this clock. For
        report tasks the final snapshot is taken immediately before record
        writing; the write itself and the later index rebuild are excluded.
        """
        total = time.perf_counter() - self._started
        phases = dict(self.items())
        accounted = sum(self._accounted.values())
        return parse_timing_block(
            {
                "schema": 0,
                "phases": phases,
                "steps": self.steps,
                "total_s": total,
                "accounted_s": accounted,
                "overhead_s": max(0.0, total - accounted),
            }
        )

    def log_summary(self, snapshot: dict[str, tp.Any] | None = None) -> None:
        """Log the supplied final snapshot, or sample the clock for direct callers."""
        snapshot = self.snapshot() if snapshot is None else snapshot
        phases = list(snapshot.get("phases", {}).items())
        if not phases:
            return
        width = max(len(label) for label, _ in phases)
        logger.info("=== phase timings ===")
        for label, seconds in phases:
            logger.info("  %-*s  %10s", width, label, _fmt_duration(seconds))
        for key, label in (
            ("total_s", "ELAPSED"),
            ("accounted_s", "ACCOUNTED"),
            ("overhead_s", "OVERHEAD"),
        ):
            if key in snapshot:
                logger.info("  %-*s  %10s", width, label, _fmt_duration(snapshot[key]))
        logger.info("=====================")


def _fmt_duration(seconds: float) -> str:
    """Human-readable duration like ``1h02m03s`` / ``2m05s`` / ``4.2s``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"
