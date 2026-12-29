# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Runtime HTML from timing blocks normalized at the report boundary.

Renderers do not validate individual tables again. The caller-owned section
measurements are the exception: they are filled on the render thread and must
be normalized when Runtime consumes them, not before rendering starts.
"""

import html
import logging
import math
import typing as tp

from .._utils import format_utc_stamp
from ..compute import _fmt_duration

logger = logging.getLogger(__name__)


def _duration_total(values: tp.Iterable[float]) -> float | None:
    """Keep individually valid cells if their derived total cannot be represented."""
    try:
        total = math.fsum(values)
    except OverflowError:
        total = math.inf
    if not math.isfinite(total):
        logger.warning("Timing total overflowed; total and shares omitted")
        return None
    return total


def _timing_table(
    caption: str,
    name_header: str,
    rows: list[tuple[str, float]],
    *,
    total_label: str = "TOTAL",
    extra: tuple[str, dict[str, float]] | None = None,
) -> str:
    """Duration/share table from normalized rows, with optional extra durations."""
    total = _duration_total(secs for _, secs in rows)
    body: list[str] = []
    for label, secs in rows:
        pct = f"{100.0 * (secs / total):.1f}%" if total is not None and total > 0 else ""
        cell = ""
        if extra is not None and label in extra[1]:
            cell = _fmt_duration(extra[1][label])
        body.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f'<td class="num">{html.escape(_fmt_duration(secs))}</td>'
            f'<td class="num">{html.escape(pct)}</td>'
            + (f'<td class="num">{html.escape(cell)}</td>' if extra else "")
            + "</tr>"
        )
    body.append(
        '<tr class="runtime-total">'
        f"<td>{html.escape(total_label)}</td>"
        f'<td class="num">{html.escape(_fmt_duration(total)) if total is not None else ""}</td>'
        "<td></td>" + ("<td></td>" if extra else "") + "</tr>"
    )
    extra_th = f"<th>{html.escape(extra[0])}</th>" if extra else ""
    return (
        '<table class="runtime-table">'
        f"<caption>{html.escape(caption)}</caption>"
        f"<thead><tr><th>{html.escape(name_header)}</th>"
        f"<th>Duration</th><th>Share</th>{extra_th}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody>"
        "</table>"
    )


def _prepare_table(prepare: dict[str, dict[str, tp.Any]]) -> str:
    """Per-extractor prepare wall time and provenance from normalized records."""

    def count(rec: dict[str, tp.Any], key: str) -> str:
        if key not in rec:
            return ""
        n, total = rec[key], rec.get("items", 0)
        if not n:
            return "0"
        if total:
            try:
                percentage = 100.0 * (n / total)
                if math.isfinite(percentage):
                    return f"{n:,} ({percentage:.0f}%)"
            except OverflowError:
                pass
            logger.warning("Timing count ratio overflowed; percentage omitted")
        return f"{n:,}"

    def secs(value: float | None) -> str:
        return _fmt_duration(value) if value is not None else ""

    body = []
    for name, rec in sorted(
        prepare.items(), key=lambda kv: kv[1].get("seconds", 0.0), reverse=True
    ):
        task = secs(rec.get("slurm_task_max_s"))
        states = rec.get("slurm_task_states")
        if states:
            task = f"{task} ({', '.join(states)})"
        cells = [
            html.escape(name),
            html.escape(secs(rec.get("seconds"))),
            f"{rec['items']:,}" if "items" in rec else "",
            html.escape(count(rec, "cached")),
            html.escape(count(rec, "from_concurrent_run")),
            html.escape(count(rec, "computed")),
            html.escape(secs(rec.get("wait_s"))),
            html.escape(task),
        ]
        body.append(
            "<tr>"
            + f"<td>{cells[0]}</td>"
            + "".join(f'<td class="num">{c}</td>' for c in cells[1:])
            + "</tr>"
        )
    headers = [
        "Extractor",
        "Wall time",
        "Items",
        "Shared cache",
        "Concurrent run",
        "Computed",
        "Waited",
        "Longest SLURM task",
    ]
    return (
        '<table class="runtime-table">'
        "<caption>Extractor preparation</caption>"
        f"<thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody>"
        "</table>"
        + _runtime_note(
            "Wall time covers each extractor's concrete prepare call, including "
            "setup, cache checks, queueing and waits on another run. Nested extractor "
            "time is credited to the inner extractor. Rows can overlap when extractors "
            "prepare concurrently. <em>Shared cache</em>: items already cached when "
            "this run looked; <em>Concurrent run</em>: items another run finished "
            "while this one waited; <em>Computed</em>: items this run scheduled for "
            "computation. Blank cells mean the measurement is unavailable, not zero."
        )
    )


def _subject_table(phase: str, subjects: dict[str, dict[str, tp.Any]]) -> str:
    """Per-subject load/fit/score time from normalized Analysis measurements."""

    def total(rec: dict[str, tp.Any]) -> float | None:
        if not all(key in rec for key in ("load_s", "fit_s", "score_s")):
            return None
        return _duration_total(rec[key] for key in ("load_s", "fit_s", "score_s"))

    def duration(rec: dict[str, tp.Any], key: str) -> str:
        return _fmt_duration(rec[key]) if key in rec else ""

    body = []
    for subject, rec in sorted(
        subjects.items(), key=lambda kv: total(kv[1]) or 0.0, reverse=True
    ):
        cells = [
            duration(rec, "load_s"),
            duration(rec, "fit_s"),
            duration(rec, "score_s"),
            _fmt_duration(combined) if (combined := total(rec)) is not None else "",
            format_utc_stamp(rec.get("computed_at", "")) or "",
        ]
        body.append(
            f"<tr><td>{html.escape(subject)}</td>"
            + "".join(f'<td class="num">{html.escape(c)}</td>' for c in cells)
            + "</tr>"
        )
    headers = ["Subject", "Load", "Fit", "Score", "Total", "Computed"]
    return (
        '<table class="runtime-table">'
        f"<caption>Per-subject {html.escape(phase)} compute</caption>"
        f"<thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody>"
        "</table>"
        + _runtime_note(
            "Measured inside each subject's scoring job and cached with its scores: "
            "<em>Load</em> materializes the subject's data, <em>Fit</em> and "
            "<em>Score</em> sum over CV splits. A subject served from cache shows "
            "its original timings and <em>Computed</em> date."
        )
    )


def render_timing_tables(block: dict[str, tp.Any]) -> str:
    """Render one normalized schema-0 block; empty observations produce no tables."""

    def by_duration(d: dict[str, float]) -> list[tuple[str, float]]:
        return sorted(d.items(), key=lambda kv: kv[1], reverse=True)

    phases = block.get("phases", {})
    extractors = block.get("extractors", {})
    prepare = block.get("extractor_prepare", {})
    slurm = block.get("slurm_jobs", {})
    cluster = block.get("cluster")
    sections = block.get("sections", {})
    tables: list[str] = []
    if phases:
        tables.append(_timing_table("Pipeline phases", "Phase", list(phases.items())))
    rows: list[tuple[str, float]] = []
    for phase, by_step in block.get("steps", {}).items():
        rows += [(f"{phase}: {label}", s) for label, s in by_duration(by_step)]
        observed = _duration_total(by_step.values())
        # Driver steps are nested within their coarse phase, not added to it.
        if phase in phases and observed is not None:
            rest = phases[phase] - observed
            if rest >= 1.0:
                rows.append((f"{phase}: other", rest))
    if rows:
        tables.append(
            _timing_table(
                "Decoding / encoding steps (driver)",
                "Step",
                rows,
                total_label="decoding + encoding",
            )
        )
    if prepare:
        tables.append(_prepare_table(prepare))
    if extractors:
        tables.append(
            "<details><summary>Observed extractor call time (diagnostic)</summary>"
            + _timing_table(
                "Observed base-extractor calls",
                "Extractor",
                by_duration(extractors),
                total_label="observed call duration sum",
            )
            + _runtime_note(
                "Incomplete diagnostic: overridden calls and worker-process work may be "
                "missing, and nested call durations overlap. This is not total "
                "feature-extraction elapsed time."
            )
            + "</details>"
        )
    elif (cluster or slurm) and not prepare:
        configured = (
            f" Configured cluster: <code>{html.escape(cluster)}</code>."
            if cluster
            else ""
        )
        tables.append(
            _runtime_note(
                "Embedding / feature extraction is not broken out for this invocation. "
                "Features may have been reused from cache; the driver does not "
                "measure extraction on workers." + configured
            )
        )
    if slurm:
        # Concurrent scoring jobs consume job time, not elapsed wall time.
        queue = block.get("slurm_queue", {})
        tables.append(
            _timing_table(
                "Per-subject scoring jobs",
                "SLURM job",
                by_duration(slurm),
                total_label="scoring job time",
                extra=("Queued", queue) if queue else None,
            )
        )
    for phase, per_subject in block.get("subject_compute", {}).items():
        if per_subject:
            tables.append(_subject_table(phase, per_subject))
    if sections:
        tables.append(
            _timing_table(
                "Report sections",
                "Section",
                by_duration(sections),
                total_label="sections subtotal",
            )
        )
    return '<div class="runtime-tables">' + "".join(tables) + "</div>" if tables else ""


def _runtime_note(text: str) -> str:
    return (
        '<p style="color:var(--color-foreground-secondary); margin:0 0 0.4em;">'
        f"{text}</p>"
    )


def _prior_timings_note(prior: dict[str, tp.Any]) -> str:
    """Where the previous invocation's measurements came from."""
    when = format_utc_stamp(prior.get("recorded_at", ""))
    if when is None:
        date = "date unknown"
    elif prior.get("recorded_at_source") == "file_mtime":
        date = f"on or before {when} (approximate, from file timestamp)"
    else:
        date = f"on {when}"
    mode = html.escape(prior.get("mode") or "unknown")
    return _runtime_note(
        f"Previous invocation requested <code>{mode}</code> mode, {html.escape(date)}. "
        "These are historical measurements, not this invocation's elapsed time."
    )


def render_runtime(
    current: dict[str, tp.Any],
    previous: dict[str, tp.Any] | None = None,
    *,
    generated_at: str | None = None,
    elapsed_snapshot: dict[str, tp.Any] | None = None,
) -> str:
    """Current invocation first, with an optional dated, collapsed comparison.

    All blocks must already be normalized. Sections are a render-time subtotal;
    Runtime cannot time itself and the enclosing report phase is still open.
    The final task elapsed and report phase total are persisted to JSON instead.
    """
    when = format_utc_stamp(generated_at or "")
    fragment = (
        _runtime_note(f"Current invocation, measured on {html.escape(when)}.")
        if when
        else ""
    )
    elapsed = (elapsed_snapshot or {}).get("total_s")
    if elapsed is not None:
        fragment += _runtime_note(
            f"Elapsed before report rendering: {html.escape(_fmt_duration(elapsed))}. "
            "Final task elapsed, accounted subtotal and overhead are stored before "
            "the atomic record write; record-write time, routing and the final index "
            "rebuild are outside that task boundary."
        )
    fragment += render_timing_tables(current)
    if previous is not None:
        fragment += (
            '<details style="margin-top:0.5em;">'
            '<summary style="cursor:pointer;">Previous invocation</summary>'
            + _prior_timings_note(previous)
            + render_timing_tables(previous)
            + "</details>"
        )
    return fragment
