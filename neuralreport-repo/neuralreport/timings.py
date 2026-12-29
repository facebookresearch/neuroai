# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Descriptive statistics over the latest report snapshots' schema-0 timings.

Invocation wall times describe the current run, including cache reads. Requested
mode does not establish a cache hit: a ``cached`` invocation can compute new
subjects. Subject measurements stay with cached scores and describe the original
computation. By default each identified subject measurement contributes once,
not once per report/tier that reuses it. Driver timings remain per invocation.
"""

import math
import statistics
import typing as tp
from dataclasses import dataclass
from pathlib import Path

from ._snapshots import latest_snapshots
from ._timing_record import parse_timing_block

__all__ = ["TimingStats", "aggregate_timings", "grouped_timings", "load_timing_blocks"]


@dataclass(frozen=True)
class TimingStats:
    """Descriptive statistics for one timing key (seconds)."""

    n: int
    mean_s: float
    median_s: float
    p95_s: float
    min_s: float
    max_s: float


def _stats(values: list[float]) -> TimingStats:
    """Reduce non-empty validated durations, using nearest-rank p95."""
    ordered = sorted(values)
    lower, upper = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
    try:
        mean = statistics.fmean(ordered)
    except OverflowError:
        # The mean is representable even when the intermediate sum is not.
        scale = ordered[-1]
        mean = scale * statistics.fmean(value / scale for value in ordered)
    return TimingStats(
        n=len(ordered),
        mean_s=mean,
        # Avoid overflowing the sum of two large but valid durations.
        median_s=lower + (upper - lower) / 2,
        p95_s=ordered[math.ceil(0.95 * len(ordered)) - 1],
        min_s=ordered[0],
        max_s=ordered[-1],
    )


def load_timing_blocks(
    output_dir: str | Path,
    *,
    mode: str | None = None,
) -> list[dict]:
    """Load validated timing blocks from the latest live study/task/tier snapshots.

    ``mode=None`` includes every requested mode; an explicit mode filters only
    that recorded request, not observed cache provenance. Superseded snapshots
    and blocks with unsupported schemas are skipped.

    The returned blocks retain ``context``. Missing study/task/tier fields are
    filled from the record's index when available, never guessed from filenames.
    Analysis identity comes only from recorded context; index ``device`` is a
    study modality, not the subject's compute device, and is not copied. Missing
    context stays absent (or explicitly ``None``), forming a ``None`` group in
    :func:`grouped_timings`.
    """
    blocks: list[dict] = []
    for snapshot in latest_snapshots(output_dir):
        block = parse_timing_block(snapshot.record.get("timings"))
        if not block or (mode is not None and block.get("mode") != mode):
            continue
        context = block.setdefault("context", {})
        for key in ("study", "task", "tier"):
            value = snapshot.index.get(key)
            if key not in context and (value is None or isinstance(value, str)):
                if key in snapshot.index:
                    context[key] = value
        if "cluster" not in context and "cluster" in block:
            context["cluster"] = block["cluster"]
        blocks.append(block)
    return blocks


def _aggregate(
    blocks: list[dict], subject_sampling: tp.Literal["unique", "appearances"]
) -> dict[str, dict[str, TimingStats]]:
    if subject_sampling not in ("unique", "appearances"):
        raise ValueError("subject_sampling must be 'unique' or 'appearances'")
    collected: dict[str, dict[str, list[float]]] = {}
    seen: set[tuple[str, str, str]] = set()

    def add(group: str, key: str, seconds: float) -> None:
        collected.setdefault(group, {}).setdefault(key, []).append(seconds)

    for block in blocks:
        for group in ("phases", "extractors", "sections", "slurm_jobs", "slurm_queue"):
            for key, seconds in block.get(group, {}).items():
                add(group, key, seconds)
        for phase, steps in block.get("steps", {}).items():
            for key, seconds in steps.items():
                add("steps", f"{phase}: {key}", seconds)
        for phase, subjects in block.get("subject_compute", {}).items():
            for record in subjects.values():
                for stage in ("load_s", "fit_s", "score_s"):
                    if stage not in record:
                        continue
                    identity = record.get("measurement_id")
                    if subject_sampling == "unique" and identity is not None:
                        key = (phase, stage, identity)
                        if key in seen:
                            continue
                        seen.add(key)
                    add("subject_compute", f"{phase}: {stage}", record[stage])
        for key, record in block.get("extractor_prepare", {}).items():
            if "seconds" in record:
                add("extractor_prepare", key, record["seconds"])
        for key in ("total_s", "accounted_s", "overhead_s"):
            if key in block:
                add("total", key, block[key])
    return {
        group: {key: _stats(values) for key, values in keyed.items()}
        for group, keyed in collected.items()
    }


def aggregate_timings(
    output_dir: str | Path,
    *,
    mode: str | None = None,
    subject_sampling: tp.Literal["unique", "appearances"] = "unique",
) -> dict[str, dict[str, TimingStats]]:
    """Return ``{group: {key: TimingStats}}`` across latest report snapshots.

    Groups are phases, extractors, sections, steps (``<phase>: <step>``),
    extractor_prepare (prepare seconds), subject_compute (``<phase>: load_s``
    etc.), slurm_jobs, slurm_queue and total (total_s/accounted_s/overhead_s).
    Missing/invalid durations do not contribute; a measured zero does.

    ``subject_sampling='unique'`` deduplicates cached subject measurements by
    measurement_id within each phase/stage across report/tier appearances.
    Records without an id are counted independently: a subject label alone does
    not identify a computation. ``'appearances'`` instead weights every subject
    appearance in a latest report, including reused measurements. Both conventions
    weight subjects, not studies equally. Other groups always weight invocations.
    See :func:`load_timing_blocks` for mode and snapshot selection.
    """
    return _aggregate(load_timing_blocks(output_dir, mode=mode), subject_sampling)


def grouped_timings(
    output_dir: str | Path,
    *,
    by: tp.Literal["study", "task", "tier", "analysis", "cluster", "device"],
    mode: str | None = None,
    subject_sampling: tp.Literal["unique", "appearances"] = "unique",
) -> dict[str | None, dict[str, dict[str, TimingStats]]]:
    """Aggregate separate populations as ``{context_value: aggregate_timings}``.

    Study/task/tier/analysis/cluster group by recorded block context. Missing context
    forms a ``None`` population, not a fabricated identity. Device grouping
    returns only subject_compute statistics using each cached measurement's
    effective device; invocation durations cannot be assigned to worker devices.
    Deduplication is independent within each population. ``mode`` and
    ``subject_sampling`` have the same meaning as in :func:`aggregate_timings`.
    """
    if by not in ("study", "task", "tier", "analysis", "cluster", "device"):
        raise ValueError("by must be study, task, tier, analysis, cluster or device")
    populations: dict[str | None, list[dict]] = {}
    for block in load_timing_blocks(output_dir, mode=mode):
        if by != "device":
            populations.setdefault(block["context"].get(by), []).append(block)
            continue
        devices: dict[str | None, dict] = {}
        for phase, subjects in block.get("subject_compute", {}).items():
            for subject, record in subjects.items():
                device = record.get("device")
                devices.setdefault(device, {}).setdefault(phase, {})[subject] = record
        for device, subjects in devices.items():
            populations.setdefault(device, []).append({"subject_compute": subjects})
    # Validate the sampling argument even when no populations are present.
    _aggregate([], subject_sampling)
    return {
        key: _aggregate(blocks, subject_sampling) for key, blocks in populations.items()
    }
