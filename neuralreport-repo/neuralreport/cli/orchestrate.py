# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Batch orchestration for ``neuralreport validate``.

Owns the run-logging + summary plumbing, study-name canonicalisation, and the
parallel fan-out (``--jobs > 1``): each study is validated in its own
``neuralreport validate <study>`` subprocess so one crash can never abort the
batch and the heavy compute can spread across cores.  The sequential ``validate``
dispatch (:func:`neuralreport.cli._run_validate`) and ``main`` live in the
package ``__init__``.
"""

import argparse
import concurrent.futures
import dataclasses
import datetime
import json
import logging
import re
import subprocess
import sys
import tempfile
import time
import typing as tp
import uuid
from pathlib import Path

import neuralset as ns

from .. import _utils, verdict
from ..config import StudyValidation, _merge_task_config
from ..report import _fmri_projection_slug

logger = logging.getLogger(__name__)


def _setup_run_logging(
    output_dir: str,
    log_file: str | None = None,
    *,
    enabled: bool = True,
) -> tuple[Path | None, logging.Handler | None]:
    """Attach a file handler capturing the whole ``validate`` run.

    Writes to *log_file* when given, otherwise to
    ``<output_dir>/logs/validate-<timestamp>.log`` (creating the ``logs/``
    folder).  Also routes Python ``warnings`` through logging so MNE/sklearn/
    numpy warnings land in the same file.

    Best-effort: any failure to set up the log is logged and swallowed so it can
    never abort the batch.  Returns ``(log_path, handler)`` or ``(None, None)``.
    """
    if not enabled:
        return None, None
    try:
        if log_file is not None:
            log_path = Path(log_file).expanduser()
        else:
            logs_dir = Path(output_dir).expanduser() / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            log_path = logs_dir / f"validate-{stamp}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root = logging.getLogger()
        root.addHandler(handler)
        if root.level > logging.INFO:
            root.setLevel(logging.INFO)
        # Funnel warnings.warn(...) into the "py.warnings" logger -> root -> file.
        logging.captureWarnings(True)
        logger.info("Run log: %s", log_path)
        return log_path, handler
    except Exception as exc:  # noqa: BLE001 - logging setup must not break the run
        logger.warning("Could not set up run log file: %s", exc)
        return None, None


def _write_run_summary(
    output_dir: str,
    *,
    succeeded: list[str],
    failures: list[tuple[str, str]],
    log_path: Path | None = None,
    empties: list[str] | None = None,
    receipts: list[dict[str, tp.Any]] | None = None,
) -> Path | None:
    """Publish this invocation's summary and refresh the latest copy atomically."""
    empty = [] if empties is None else empties
    logs_dir = Path(output_dir).expanduser() / "logs"
    run_id = uuid.uuid4().hex
    summary = {
        "invocation_id": run_id,
        "generated": datetime.datetime.now(datetime.UTC).isoformat(),
        "total": len(succeeded) + len(empty) + len(failures),
        "n_succeeded": len(succeeded),
        "n_empty": len(empty),
        "n_failed": len(failures),
        "succeeded": succeeded,
        "empty": empty,
        "failed": [{"study": n, "error": err} for n, err in failures],
        "log_file": str(log_path) if log_path is not None else None,
    }
    if receipts is not None:
        summary["receipts"] = receipts
    out = logs_dir / f"validation_summary-{run_id}.json"
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        _utils.write_json_atomic(out, summary)
    except OSError:
        logger.exception("Could not write validation summary to %s", out)
        return None
    try:
        _utils.write_json_atomic(logs_dir / "validation_summary.json", summary)
    except OSError:
        logger.exception("Could not update the latest validation summary in %s", logs_dir)
    return out


# ---------------------------------------------------------------------------
# Parallel batch execution (--jobs > 1)
#
# Each study is validated in its own ``neuralreport validate <study>``
# subprocess so one crash can never abort the batch and the heavy compute can
# fan out across cores.  Per-study output is captured to ``<log-dir>/<study>.log``
# and rolled up into an ok / empty / failed summary; the parent owns the single
# index build at the end.
# ---------------------------------------------------------------------------


def _write_study_receipt(
    receipt_path: Path,
    study: str,
    validation: StudyValidation,
    task: str | None,
    tier: str | None,
    report_outputs: list[Path],
) -> None:
    invocation_id = receipt_path.stem
    tier = validation.default_tier if tier is None else tier
    expected: dict[str | None, StudyValidation] = {None: validation}
    if validation.tasks:
        expected = {
            name: _merge_task_config(validation, config)
            for name, config in validation.tasks.items()
            if task is None or name == task
        }
    if len(report_outputs) != len(expected) or not report_outputs:
        raise ValueError(f"Missing or unexpected current task outputs for {study}")

    reports = []
    for path in report_outputs:
        record = _utils.read_current_report_record(path)
        name = record.get("task")
        if not (name is None or isinstance(name, str)) or name not in expected:
            raise ValueError(f"Missing or unexpected current task {name!r} for {path}")
        effective = expected.pop(name)
        projection = _fmri_projection_slug(effective)
        if (
            record.get("invocation_id") != invocation_id
            or record.get("study") != study
            or record.get("tier") != tier
            or record.get("projection") != projection
            or "task" not in record
        ):
            raise ValueError(
                f"Report record does not match the current invocation: {path}"
            )

        analyses = record.get("analyses")
        if not isinstance(analyses, dict) or not isinstance(record.get("verdict"), str):
            raise ValueError(f"Missing structured validation result for {path}")
        directions = [
            name
            for name in ("decoding", "encoding")
            if getattr(effective, name) is not None
        ]
        for direction in directions:
            if not verdict._has_scored_subjects(analyses.get(direction)):
                raise ValueError(f"Missing scored {direction} results for {path}")

        connectivity = record.get("connectivity_result", {})
        has_connectivity = connectivity.get("n_subjects", 0) > 0
        conn = effective.connectivity
        if (
            conn is not None
            and conn.target_field is not None
            and conn.target_type is not None
        ):
            if not has_connectivity or connectivity.get("predicted") is not True:
                raise ValueError(f"Missing scored connectivity results for {path}")
        reports.append(
            {
                "task": name,
                "tier": tier,
                "projection": projection,
                "report_path": str(path.absolute()),
                "record_path": str(_utils.record_path_for(path).absolute()),
                "has_results": bool(directions) or has_connectivity,
            }
        )
    _utils.write_json_atomic(
        receipt_path, {"study": study, "invocation_id": invocation_id, "reports": reports}
    )


_EXC_RE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception):\s*\S")


def _extract_failure_reason(log_path: Path) -> str:
    """Pull a one-line root cause out of a study log (best effort)."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return ""
    if lines and lines[0].startswith("$ "):
        lines = lines[1:]
    for line in reversed(lines):
        stripped = line.strip()
        if _EXC_RE.match(stripped):
            return stripped[:300]
    for line in reversed(lines):  # fallback: last non-empty line
        if line.strip():
            return line.strip()[:300]
    return ""


def _child_validate_flags(args: argparse.Namespace, output_dir: str) -> list[str]:
    """Flags forwarded to each per-study ``neuralreport validate`` subprocess.

    The parent owns the index build and the batch roll-up, so children get
    ``--no-build-index`` and ``--no-log-file`` (their stdout/stderr is already
    captured to the per-study log).
    """
    flags: list[str] = [
        "--output-dir",
        output_dir,
        "--no-build-index",
        "--no-log-file",
    ]
    if args.study_folder:
        flags += ["--study-folder", args.study_folder]
    if args.cache_dir:
        flags += ["--cache-dir", args.cache_dir]
    if args.query:
        flags += ["--query", args.query]
    if args.cluster:
        flags += ["--cluster", args.cluster]
    if args.slurm_partition:
        flags += ["--slurm-partition", args.slurm_partition]
    if args.slurm_qos:
        flags += ["--slurm-qos", args.slurm_qos]
    if args.slurm_account:
        flags += ["--slurm-account", args.slurm_account]
    if args.slurm_gpu_partition:
        flags += ["--slurm-gpu-partition", args.slurm_gpu_partition]
    if args.slurm_gpu_qos:
        flags += ["--slurm-gpu-qos", args.slurm_gpu_qos]
    if args.slurm_time_min is not None:
        flags += ["--slurm-time-min", str(args.slurm_time_min)]
    if args.slurm_gpus_per_node is not None:
        flags += ["--slurm-gpus-per-node", str(args.slurm_gpus_per_node)]
    if args.slurm_constraint:
        flags += ["--slurm-constraint", args.slurm_constraint]
    if args.tier:
        flags += ["--tier", args.tier]
    if args.task is not None:
        flags += ["--task", args.task]
    if getattr(args, "network_atlas", None):
        flags += ["--network-atlas", args.network_atlas]
    if getattr(args, "mesh", None):
        flags += ["--mesh", args.mesh]
    if getattr(args, "projection", None):
        flags += ["--projection", args.projection]
    if getattr(args, "embedding", None):
        flags += ["--embedding", args.embedding]
    if (
        getattr(args, "speech_encoding", None)
        and args.speech_encoding != "stepwise_mapper"
    ):
        flags += ["--speech-encoding", args.speech_encoding]
    if getattr(args, "all_event_types", False):
        flags += ["--all-event-types"]
    if args.mode:
        flags += ["--mode", args.mode]
    return flags


@dataclasses.dataclass(frozen=True)
class _StudyOutcome:
    study: str
    status: tp.Literal["ok", "EMPTY", "FAIL"]
    log_path: Path
    elapsed: float
    reason: str = ""
    receipt: dict[str, tp.Any] | None = None


def _run_one_study(study: str, log_dir: Path, base_flags: list[str]) -> _StudyOutcome:
    """Accept a successful subprocess only with its private result receipt."""
    log_path = log_dir / f"{study}.log"
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="neuralreport-") as tmp:
            receipt_path = Path(tmp) / f"{uuid.uuid4().hex}.json"
            cmd = [sys.executable, "-m", "neuralreport", "validate", study, *base_flags]
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"$ {' '.join(cmd)}\n\n")
                log.flush()
                proc = subprocess.run(
                    [*cmd, "--_batch-receipt", str(receipt_path)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0:
                raise ValueError(
                    _extract_failure_reason(log_path) or f"exit status {proc.returncode}"
                )
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "Missing or unreadable current validation receipt"
                ) from exc
            reports = receipt.get("reports") if isinstance(receipt, dict) else None
            if (
                not isinstance(reports, list)
                or not reports
                or receipt.get("study") != study
                or receipt.get("invocation_id") != receipt_path.stem
                or not all(
                    isinstance(report, dict)
                    and isinstance(report.get("report_path"), str)
                    and isinstance(report.get("record_path"), str)
                    and isinstance(report.get("has_results"), bool)
                    for report in reports
                )
            ):
                raise ValueError("Invalid current validation receipt")
    except (OSError, ValueError) as exc:
        return _StudyOutcome(study, "FAIL", log_path, time.monotonic() - start, str(exc))

    has_results = any(report["has_results"] for report in reports)
    return _StudyOutcome(
        study,
        "ok" if has_results else "EMPTY",
        log_path,
        time.monotonic() - start,
        "" if has_results else "no scored or connectivity results",
        receipt,
    )


def _run_validate_parallel(
    names: list[str],
    args: argparse.Namespace,
    output_dir: str,
    log_dir: Path,
) -> None:
    """Validate *names* concurrently, ``args.jobs`` subprocesses at a time."""
    log_dir.mkdir(parents=True, exist_ok=True)
    base_flags = _child_validate_flags(args, output_dir)

    print(
        f"Running {len(names)} studies, {args.jobs} at a time.\n"
        f"  output-dir: {output_dir}\n"
        f"  log-dir:    {log_dir}"
    )

    results: dict[int, _StudyOutcome] = {}
    total = len(names)
    start_all = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(_run_one_study, name, log_dir, base_flags): i
            for i, name in enumerate(names)
        }
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            result = results[futures[fut]] = fut.result()
            tail = "" if result.status == "ok" else f" -> {result.log_path}"
            if result.reason:
                tail += f"\n        {result.reason}"
            print(
                f"[{done}/{total}] {result.status:5s} {result.study} ({result.elapsed:.0f}s){tail}"
            )

    # Rebuild the index once for the whole batch (on by default; children were
    # told --no-build-index).  Never let an index failure fail the batch.
    if args.build_index:
        try:
            from ..index import build_index

            build_index(output_dir, args.cache_dir)
        except Exception as exc:  # noqa: BLE001 - index is best-effort
            logger.warning("Index generation failed: %s", exc)

    outcomes = [results[i] for i in range(total)]
    failures = [(r.study, r.reason) for r in outcomes if r.status == "FAIL"]
    empties = [(r.study, r.reason) for r in outcomes if r.status == "EMPTY"]
    succeeded = [r.study for r in outcomes if r.status == "ok"]
    summary_path = _write_run_summary(
        output_dir,
        succeeded=succeeded,
        failures=failures,
        empties=[study for study, _ in empties],
        receipts=[r.receipt for r in outcomes if r.receipt is not None],
    )

    print(
        f"\nDone in {time.monotonic() - start_all:.0f}s: "
        f"{len(succeeded)} ok, {len(empties)} empty, {len(failures)} failed (of {total})."
    )
    if empties:
        print("\nEmpty reports (valid reports without analysis results):")
        for study, reason in sorted(empties):
            print(f"  {study}: {reason or 'no results'}")
    if summary_path is not None:
        print(f"Summary: {summary_path}")
    if failures:
        print("\nFailed studies:")
        for study, reason in sorted(failures):
            print(f"  {study}: {reason}")
        raise SystemExit(1)


def _canonicalize_study_names(names: list[str]) -> list[str]:
    """Map user-provided study names to their registered casing.

    Downstream study resolution keys on the exact registered name, but the CLI
    should accept any casing (e.g. ``gifford2022large`` for ``Gifford2022Large``).
    Resolve each name case-insensitively against the full study catalog (not just
    studies with an existing validation config, so newly added studies can still
    be auto-routed by any casing); leave unknown names unchanged so downstream
    error messages stay meaningful.
    """
    lower_map = {k.lower(): k for k in ns.Study.catalog()}
    return [lower_map.get(name.lower(), name) for name in names]
