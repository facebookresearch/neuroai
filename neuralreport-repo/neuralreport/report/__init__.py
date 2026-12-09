# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HTML report generator for validation runs.

``generate_report`` is the coordinator: it builds a
:class:`~neuralreport.report._assemble.ReportContext` and hands it to the ordered
section builders in :mod:`neuralreport.report._assemble`, then renders the
returned sections into an HTML file (its interactive JS served as ES modules from
a colocated ``_static/`` dir written by ``_assets.write_static_bundle``).
"""

from __future__ import annotations

import datetime
import logging
import os
import typing as tp
from pathlib import Path

from .._assets import write_static_bundle
from .._timing_record import parse_phase_timings, parse_timing_block
from .._utils import format_utc_stamp
from ..config import StudyValidation
from ..template import render_report
from ._assemble import ReportContext, build_sections
from ._common import (
    _analysis_caption,  # noqa: F401  (re-exported for tests)
    _fmri_mesh,  # noqa: F401  (re-exported for runner + tests)
    _fmri_projection_slug,  # noqa: F401  (re-exported for runner + tests)
    _is_fmri,  # noqa: F401  (re-exported for runner + tests)
    _resolve_metric,  # noqa: F401  (re-exported for runner + tests)
)
from .config_toml import (
    _INFRA_NOTE,  # noqa: F401  (re-exported for tests)
    _build_validation_config_html,  # noqa: F401  (re-exported for tests)
    _config_to_toml,  # noqa: F401  (re-exported for tests)
    _highlight_toml,  # noqa: F401  (re-exported for tests)
)
from .manifest import _index_record

if tp.TYPE_CHECKING:
    import pandas as pd
    import xarray

    from neuralset.events import study

logger = logging.getLogger(__name__)

__all__ = ["generate_report"]


def generate_report(
    study_cls: type[study.Study],
    validation: StudyValidation,
    report_path: Path,
    decoding_scores: xarray.DataArray | None = None,
    encoding_scores: xarray.DataArray | None = None,
    events: pd.DataFrame | None = None,
    query: str | None = None,
    infra: dict[str, tp.Any] | None = None,
    cache_path: Path | None = None,
    study_path: Path | None = None,
    events_url_map: dict[str, str] | None = None,
    report_figures: tp.Any | None = None,
    summary: dict[str, tp.Any] | None = None,
    tier: str | None = None,
    tier_description: str | None = None,
    tier_query: str | None = None,
    served_root: Path | None = None,
    phase_timings: list[tuple[str, float]] | None = None,
    extractor_timings: dict[str, float] | None = None,
    slurm_timings: dict[str, float] | None = None,
    section_timings: dict[str, float] | None = None,
    prior_timings: dict[str, tp.Any] | None = None,
    generated_at: str | None = None,
    disk_usage_cache: dict[str, tp.Any] | None = None,
    disk_usage_out: dict[str, tp.Any] | None = None,
    record_out: dict[str, tp.Any] | None = None,
    slurm_queue: dict[str, float] | None = None,
    step_timings: dict[str, dict[str, float]] | None = None,
    prepare_timings: dict[str, dict[str, tp.Any]] | None = None,
    subject_timings: dict[str, dict[str, dict[str, tp.Any]]] | None = None,
    invocation_timings: dict[str, tp.Any] | None = None,
) -> Path:
    """Generate a validation report from validation scores.

    Produces a flat HTML file at *report_path* (e.g.
    ``output_dir/<slug>_validation.html``), sitting next to the colocated
    ``.cache`` it links to (plus the colocated ``_static/`` ES modules it loads).
    The page is a thin, Furo-styled document with a sticky table-of-contents
    sidebar (grouped by section) and a
    light/dark theme toggle.  Content order: metadata, Data Volume, Study
    Overview, an embedded **Events** browser (participant and timeline
    dropdowns driving an interactive events table linked to the event-time
    plot, with a time-range slider), the interactive **Decoding** group grand
    average, the QC drop grid, the **Encoding** comparison widget
    (grand average next to a selectable participant — topomaps for EEG/MEG or
    interactive brain surfaces for fMRI), and the optional connectivity /
    data-quality sections.

    The interactive events table reads per-(participant, timeline) events
    directly from the colocated parquet cache (via ``events_url_map``), read
    client-side with hyparquet.  Every timeline that appears in *events* must
    carry a parquet URL in *events_url_map* (a missing URL is a programming
    error and raises). Lazy loading requires serving over HTTP with byte ranges
    (e.g. ``neuralreport serve``) for the ``fetch`` to succeed.

    Metadata sections always render regardless of which analysis steps are
    configured.  A TOML with no step sections produces a valid metadata-only
    report.

    Parameters
    ----------
    study_cls : type[Study]
        The study class (provides ``_info``, ``bibtex``, ``url``, etc.).
    validation : StudyValidation
        The validation config for this study.
    report_path : Path
        The HTML file to write (its parent is created if needed and serves as
        the URL base / served root for cache-relative links).
    decoding_scores : xarray.DataArray or None
        Scores from a decoding ``SlidingWindow.get_scores()`` call.  When
        ``None`` the decoding section is skipped.
    encoding_scores : xarray.DataArray or None
        Per-channel scores from an encoding ``SlidingWindow.get_scores()``
        call (``mean=False`` forced by the builder).  When ``None`` the
        encoding section is skipped.
    events : pd.DataFrame or None
        Events DataFrame returned by ``study_instance.run()``.  Required
        to build the events browser, the drop grid, and connectivity.
    query : str or None
        CLI-time study-level pandas query override.  Accepted for caller
        compatibility; the loaded ``events`` already reflect it.
    infra : dict or None
        CLI-time infra overrides (``cluster`` / ``slurm_partition`` /
        ``timeout_min`` / ...), accepted for caller compatibility.
    cache_path : Path or None
        Shared root folder for all exca caches.  Forwarded to the index-page
        manifest writer.
    study_path : Path or None
        Root folder of the study data.  When provided, the Data Volume
        section gains a per-folder disk-usage table.
    events_url_map : dict[str, str] or None
        Maps each timeline string (the ``timeline`` column value) to a relative
        URL for its cached parquet file.  The events table reads that parquet
        client-side via hyparquet.  Required when *events* is provided: every
        timeline must have an entry.  ``None`` is only valid when *events* is
        ``None`` (metadata-only report).
    report_figures : ReportFigures or None
        The exca-cached figure renderer
        (:class:`~neuralreport.figures.ReportFigures`).  When provided, the QC
        drop grid, the encoding comparison panels and the connectivity SVGs
        are rendered into (and read back from) the colocated figure cache and
        linked by URL; there is no ``assets/`` folder.  When ``None`` those
        figure sections are skipped (metadata / inline-only report).
    summary : dict or None
        The machine-readable verdict (``summary.json`` payload from
        :func:`neuralreport.verdict.build_summary`).  When provided, a
        **Validation Verdict** section and a colored verdict pill in the header
        surface the verdict directly in the report.
    phase_timings : list[tuple[str, float]] or None
        Ordered ``(label, seconds)`` pipeline-phase durations
        (:meth:`~neuralreport.compute.PhaseTimings.items`) to surface in the
        **Runtime** section.  The enclosing "report + figures" phase is still
        open at call time, so it is absent here (represented by the sections
        subtotal); the exact total lands in the JSON sidecar.
    extractor_timings : dict[str, float] or None
        Optional observed base-extractor call durations. An incomplete diagnostic:
        overrides/workers may be absent and nested durations overlap.
        (:func:`neuralreport._extractor_timing.collect_extractor_timings`).
    step_timings : dict or None
        ``{phase: {step_label: seconds}}`` driver time per chain step of the
        decoding / encoding phases
        (:func:`neuralreport._step_timing.collect_step_timings`).
    prepare_timings : dict or None
        Per-extractor ``prepare`` wall time and cache provenance from the driver
        (:func:`neuralreport._extractor_timing.collect_prepare_stats`), shown on
        every route, including SLURM.
    slurm_timings : dict[str, float] or None
        ``{job_id: seconds}`` wall time of the jobs this run sent to the
        cluster (:func:`neuralreport._slurm_timing.collect_slurm_timings`),
        which the in-process phase timings above cannot see.
    slurm_queue : dict[str, float] or None
        Submit-to-start wait of the same jobs, keyed like *slurm_timings*
        (:func:`neuralreport._slurm_timing.as_queue_rows`).
    subject_timings : dict or None
        ``{phase: {subject: {load_s, fit_s, score_s, computed_at}}}`` measured
        inside each per-subject ``Analysis`` and cached with its scores
        (:func:`neuralreport._analysis.analysis.subject_timings`).
    section_timings : dict[str, float] or None
        Caller-owned, mutable dict filled **in place** by :func:`build_sections`
        with each section builder's render time; the caller reads it back after
        this returns (to persist alongside the JSON sidecar). Render-thread-only:
        do not mutate it concurrently or read it until rendering returns. Its
        contents are validated when Runtime consumes them, after earlier builders.
    prior_timings : dict or None
        A dated comparison with a prior invocation of the same analysis context,
        collapsed below the current invocation. Requested mode is not treated
        as proof of a cache hit.
    invocation_timings : dict or None
        Current elapsed/accounted timing snapshot before rendering begins.
        The finalized values are recorded before the atomic record write.
    generated_at : str or None
        UTC ISO timestamp of this run (the sidecar's ``generated_at``), used for
        the page's "generated" stamp and the **Runtime** section's dates.
        Defaults to the current time when the caller does not supply one.
    disk_usage_cache : dict or None
        A prior run's persisted ``disk_usage`` block (from the summary sidecar).
        When it is for this same ``study_path`` the Data Volume section reuses it
        and skips the (NFS-bound) disk walk.  Pass ``None`` to force a fresh walk
        (e.g. on a ``--mode force`` run).
    disk_usage_out : dict or None
        Caller-owned, mutable dict filled **in place** with the current
        ``disk_usage`` breakdown (fresh or carried forward from the cache); the
        caller reads it back after this returns to persist in the JSON sidecar.
    record_out : dict or None
        Caller-owned, mutable dict filled **in place** with the index fields of
        the per-report record (``index`` + ``cache_deps``; see
        :func:`neuralreport.report.manifest._index_record`), for the runner to
        write into ``<stem>.summary.json`` next to the report.

    Returns
    -------
    Path
        The path to the written report HTML file.
    """
    report_path = Path(report_path)
    # The report HTML's parent dir is the URL base for its relative links; the
    # served root (where ``.cache`` + ``index.html`` live) may be an ancestor
    # when the report is nested in a per-study ``<slug>/`` folder.  Keeping the
    # two separate lets figure/events URLs stay report-relative (``../.cache/``)
    # while the servability check still resolves against the served root.
    output_dir = report_path.parent
    served_root = Path(served_root) if served_root is not None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # The report's interactive JS ships as ES modules from a ``_static/`` dir
    # under the served root; write it and compute the report-relative URL (``
    # _static`` for a flat report, ``../_static`` for a nested ``<slug>/`` one).
    static_root = write_static_bundle(served_root)
    static_url = Path(os.path.relpath(static_root, output_dir)).as_posix()

    # Assemble the ordered sections.  Each builder renders only when its inputs
    # exist, so a metadata-only config still yields a valid report.
    timings = parse_timing_block(
        {
            "schema": 0,
            "phases": parse_phase_timings(phase_timings),
            **{
                key: value
                for key, value in {
                    "cluster": (infra or {}).get("cluster"),
                    "extractors": extractor_timings,
                    "extractor_prepare": prepare_timings,
                    "slurm_jobs": slurm_timings,
                    "slurm_queue": slurm_queue,
                    "steps": step_timings,
                    "subject_compute": subject_timings,
                }.items()
                if value is not None
            },
        }
    )
    if section_timings is not None and not isinstance(section_timings, dict):
        logger.warning("Skipping malformed section timing output mapping")
        section_timings = None
    ctx = ReportContext.build(
        study_cls=study_cls,
        validation=validation,
        decoding_scores=decoding_scores,
        encoding_scores=encoding_scores,
        events=events,
        study_path=study_path,
        # Per-(participant, timeline) events are read straight from the colocated
        # parquet cache via ``events_url_map``.
        events_url_map=events_url_map or {},
        report_figures=report_figures,
        summary=summary,
        output_dir=output_dir,
        served_root=served_root,
        timings=timings,
        section_timings=section_timings,
        prior_timings=parse_timing_block(prior_timings)
        if prior_timings is not None
        else None,
        generated_at=generated_at,
        invocation_timings=parse_timing_block(invocation_timings),
        disk_usage_cache=disk_usage_cache,
        disk_usage_out=disk_usage_out,
    )
    sections = build_sections(ctx)

    # Render the report.  The page stamp and the sidecar's ``generated_at`` are
    # the same instant, so the caller's value wins over a fresh clock read.
    generated = format_utc_stamp(generated_at or "") or datetime.datetime.now(
        datetime.UTC
    ).strftime("%Y-%m-%d %H:%M UTC")
    verdict = str(summary.get("verdict", "")) if summary is not None else ""
    report_path.write_text(
        render_report(
            f"{ctx.study_name}: Validation",
            sections,
            generated=generated,
            verdict=verdict,
            static_url=static_url,
            served_root_url=os.path.relpath(served_root, output_dir) + "/",
        ),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)

    # The index fields of the per-report record (best-effort), handed back to
    # the caller, which writes the one record next to the report.
    record = _index_record(
        study_cls,
        validation,
        report_path,
        cache_path,
        report_figures,
        tier=tier,
        tier_description=tier_description,
        tier_query=tier_query,
        served_root=served_root,
    )
    if record_out is not None:
        record_out.update(record)
    return report_path
