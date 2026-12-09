# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Top-level validation runner: orchestrates scoring, events loading, and report."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import tempfile
import time
import typing as tp
import uuid
from datetime import UTC, datetime
from pathlib import Path

from exca.steps import backends, identity

import neuralset as ns
from neuralfetch.utils import root_study_folder

if tp.TYPE_CHECKING:
    import pandas as pd

from . import _placement, _timeline_cache, cache_graph, verdict
from ._extractor_timing import collect_extractor_timings, collect_prepare_stats
from ._slurm_timing import (
    SLURM_CLUSTERS,
    as_queue_rows,
    as_timing_rows,
    collect_slurm_timings,
)
from ._snapshots import format_stamp, latest_record, parse_report_stem, report_filename
from ._step_timing import collect_step_timings
from ._timing_record import parse_timing_block
from ._utils import (
    describe_record_lock,
    record_lock,
    record_path_for,
    resolve_cache_dir,
    write_json_atomic,
    writes_shared_outputs,
)
from .builders import (
    _build_decoding,
    _build_encoding,
    _build_events_transforms,
    _build_neuro_extractor,
    _build_study_config,
    forced_fanout_scoring_infra,
)
from .compute import (
    PhaseTimings,
    describe_extractor_device,
    log_compute_banner,
)
from .config import (
    ConfigMapping,
    StudyValidation,
    _and_queries,
    _merge_task_config,
    _resolve_study_class,
    _with_tier_decimation,
    canonical_study_name,
    resolve_tier,
)
from .figures import ReportFigures
from .report import (
    _fmri_mesh,
    _fmri_projection_slug,
    _is_fmri,
    _resolve_metric,
    generate_report,
)
from .router.build import _LIGHT_N_SUBJECTS, _stratified_light_query
from .router.classify import _SUBJECT_LABEL_FIELDS, _subject_label_route

logger = logging.getLogger(__name__)


def _safe_tier(tier: str) -> str:
    """Filesystem-safe, lowercased tier token for the report filename."""
    return "".join(c if c.isalnum() else "-" for c in tier.lower()).strip("-")


def _snapshot_key(
    slug: str,
    task: str | None = None,
    tier: str | None = None,
    projection: str | None = None,
) -> str:
    """The key ``<slug>[_<task>][_<tier>][_<projection>]`` for stamped reports."""
    parts = [slug]
    if task:
        parts.append(task)
    if tier:
        parts.append(_safe_tier(tier))
    if projection:
        parts.append(_safe_tier(projection))
    return "_".join(parts)


def _log_device_probe(
    validation: StudyValidation,
    infra: dict[str, tp.Any] | None,
    cache_path: Path,
) -> None:
    """Best-effort log of the resolved device for the feature/neuro extractors.

    Mirrors ``_build_sliding_window``'s infra injection so the probed infra
    (cluster/gpus) matches what scoring will actually use; ``folder`` lets a
    ``cluster=slurm`` config validate for the probe.
    """
    for _ed in (dict(validation.extractor or {}), dict(validation.neuro or {})):
        if not _ed:
            continue
        if infra is not None:
            _placement._inject_infra(_ed, {**infra, "folder": str(cache_path)})
        describe_extractor_device(_ed)


def _build_and_score(
    kind: str,
    cfg: tp.Any,
    build_fn: tp.Callable[..., tp.Any],
    *,
    name: str,
    validation: StudyValidation,
    study_folder: Path,
    cache_path: Path,
    query: str | None,
    infra: dict[str, tp.Any] | None,
    timings: PhaseTimings,
    failures: list[str],
) -> tuple[tp.Any | None, tp.Any | None]:
    """Build and run one analysis chain (decoding or encoding).

    Returns ``(chain_obj, scores)``.  ``chain_obj`` is the pristine (un-run)
    chain kept for embedding into :class:`ReportFigures` so the figure cache uid
    tracks its full config; ``scores`` is the deep-cloned run result (``None``
    when *cfg* is absent or the run raised, in which case a message is appended
    to *failures*).  The engine (epoch-locked ridge / continuous mapper / TRF)
    is selected by ``cfg.method`` inside *build_fn*.
    """
    if cfg is None:
        return None, None
    logger.info("Building %s chain for %s (method=%s) ...", kind, name, cfg.method)
    chain_obj = build_fn(
        name,
        validation,
        study_folder=study_folder,
        cache_dir=cache_path,
        query=query,
        infra=infra,
    )
    logger.info("Running %s chain.run() ...", kind)
    scores = None
    try:
        with timings.phase(kind), collect_step_timings(chain_obj) as step_times:
            timings.steps[kind] = step_times
            scoring_chain = chain_obj
            scoring_infra = forced_fanout_scoring_infra(infra, chain_obj)
            if scoring_infra is not None:
                from neuralreport._analysis import ScatterDataset

                # Force extraction once; scoring workers only read its cache.
                *upstream, scatter = chain_obj.model_copy(deep=True).steps
                assert isinstance(scatter, ScatterDataset), scatter
                logger.info("Forcing %s extraction in the driver ...", kind)
                ns.Chain(steps=upstream).run()
                scoring_chain = build_fn(
                    name,
                    validation,
                    study_folder=study_folder,
                    cache_dir=cache_path,
                    query=query,
                    infra=scoring_infra,
                )
            if (
                infra is not None
                and infra.get("mode") == "force"
                and infra.get("scoring_mode") == "read-only"
            ):
                scoring_chain.lookup().clear_cache(recursive=False)
            scores = scoring_chain.model_copy(deep=True).run()
    except Exception as exc:  # pragma: no cover
        logger.error(
            "%s chain.run() failed, skipping %s section",
            kind.capitalize(),
            kind.capitalize(),
            exc_info=True,
        )
        failures.append(f"{kind.capitalize()} scoring failed: {exc}")
    return chain_obj, scores


def _run_scoring_chains(
    name: str,
    validation: StudyValidation,
    *,
    study_folder: Path,
    cache_path: Path,
    query: str | None,
    infra: dict[str, tp.Any] | None,
    timings: PhaseTimings,
) -> tuple[tp.Any | None, tp.Any | None, tp.Any | None, tp.Any | None, list[str]]:
    """Build + run the (optional) decoding and encoding chains.

    Returns ``(decoding_obj, encoding_obj, decoding_scores, encoding_scores,
    failures)``.  The chain objects are kept pristine so they can be embedded in
    :class:`ReportFigures` (their full config, incl. nested ``infra.version``,
    then flows into the figure cache uid); each is always scored via a deep clone
    so the canonical object stays untouched.
    """
    failures: list[str] = []
    decoding_obj, decoding_scores = _build_and_score(
        "decoding",
        validation.decoding,
        _build_decoding,
        name=name,
        validation=validation,
        study_folder=study_folder,
        cache_path=cache_path,
        query=query,
        infra=infra,
        timings=timings,
        failures=failures,
    )
    encoding_obj, encoding_scores = _build_and_score(
        "encoding",
        validation.encoding,
        _build_encoding,
        name=name,
        validation=validation,
        study_folder=study_folder,
        cache_path=cache_path,
        query=query,
        infra=infra,
        timings=timings,
        failures=failures,
    )
    return decoding_obj, encoding_obj, decoding_scores, encoding_scores, failures


def _load_events(
    name: str,
    *,
    study_folder: Path,
    cache_path: Path,
    query: str | None,
    infra: dict[str, tp.Any] | None,
    timings: PhaseTimings,
) -> tuple[
    pd.DataFrame | None,
    ns.Study | None,
    dict[str, tp.Any] | None,
    Path,
    list[str],
]:
    """Load the study events for the report figures.

    Uses the same config as ``SlidingWindow`` (same cache uid) so it shares the
    per-timeline parquet the report links to (no recompute).  Returns
    ``(events_df, study_instance, study_config, study_path, failures)``; a
    load failure is swallowed into *failures* (the report is still written).
    ``study_path`` is the resolved on-disk study folder (the instance may
    relocate ``path`` into a study-named subfolder during run).
    """
    failures: list[str] = []
    events_df: pd.DataFrame | None = None
    study_instance: ns.Study | None = None
    study_config: dict[str, tp.Any] | None = None
    study_path: Path = Path(study_folder)
    try:
        study_config, _ = _build_study_config(
            name, study_folder, cache_path, query, infra
        )
        study_instance = ns.Study.model_validate(study_config)
        with timings.phase("events loading (Study.run)"):
            events_df = study_instance.run()
        study_path = Path(getattr(study_instance, "path", study_folder))
    except Exception as exc:  # pragma: no cover
        # Some exceptions (e.g. a bare/argument-less error) stringify to "",
        # which used to make "events loading failed: " a dead end -- fall back
        # to repr() and log the full traceback so the real cause is findable.
        detail = str(exc) or repr(exc)
        logger.warning(
            "Skipping ERP/ERF + drop grid: could not load events: %s",
            detail,
            exc_info=True,
        )
        failures.append(f"events loading failed: {detail}")
    return events_df, study_instance, study_config, study_path, failures


def _with_scored_chance(
    validation: StudyValidation, events_df: pd.DataFrame | None
) -> tuple[StudyValidation, pd.DataFrame | None]:
    """Set a classification's decoding chance from the events as scoring sees them.

    Returns ``(validation, scored_events)``: the validation with
    :func:`~neuralreport.verdict.with_decoding_chance` applied, and *events_df*
    after the validation's ``events_transforms``.  Best-effort: a
    non-classification route, or a failure (a transform failure is already
    recorded by the scoring phase), returns ``(validation, None)``.
    """
    if events_df is None or verdict.balanced_accuracy_target(validation) is None:
        return validation, None
    try:
        scored_events = events_df.copy()  # some transforms mutate in place
        for transform in _build_events_transforms(validation):
            scored_events = transform.run(scored_events)
        from .router.build import _DEVICE_EXTRACTOR
        from .router.classify import (
            _NEURAL_MODALITY_TO_DEVICE,
            _neural_modality,
            _recording_covered_events,
        )

        selected = validation.neuro.get("name")
        device = next(
            (d for d, name in _DEVICE_EXTRACTOR.items() if name == selected), None
        )
        if device is None:
            device = _NEURAL_MODALITY_TO_DEVICE[_neural_modality(scored_events)]
        scored_events = _recording_covered_events(scored_events, device)
        return verdict.with_decoding_chance(validation, scored_events), scored_events
    except Exception:
        logger.warning("Could not derive the decoding chance level", exc_info=True)
        return validation, None


def _make_report_figures(
    validation: StudyValidation,
    study_config: dict[str, tp.Any] | None,
    *,
    decoding_obj: tp.Any | None,
    encoding_obj: tp.Any | None,
    cache_path: Path,
    infra: dict[str, tp.Any] | None,
    events_df: pd.DataFrame | None,
    decoding_scores: tp.Any | None,
    encoding_scores: tp.Any | None,
) -> ReportFigures | None:
    """Build the exca-cached figure renderer, or ``None`` when events are absent.

    Owns every generated SVG/HTML figure (encoding panels, QC drop grid,
    connectivity matrices), writing them into the colocated cache so the report
    links to them by URL (no ``assets/`` folder).  It embeds the
    decoding/encoding/study/extractor objects so the figure cache uid tracks
    their full config; on a cache miss it pulls scores/events back via cache
    hits.  Only built when events loaded, since every figure section needs them.
    """
    if events_df is None or study_config is None:
        return None
    fmri = _is_fmri(validation)
    neuro_extractor = None
    if validation.neuro:
        try:
            neuro_extractor = _build_neuro_extractor(
                validation, cache_dir=cache_path, infra=infra
            )._extractor
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not build neuro extractor for figures: %s", exc)
    # Use a fresh study instance (not the one whose cache was already touched by
    # _build_events_url_map and now holds an unpicklable thread-local that would
    # break exca's figure-uid deepcopy).  The figure step runs clones of every
    # embedded object, so these stay pristine.
    report_figures = ReportFigures(
        validation=validation,
        fmri=fmri,
        mesh=_fmri_mesh(validation),
        dec_metric=_resolve_metric(validation.decoding, validation),
        enc_metric=_resolve_metric(validation.encoding, validation),
        study=ns.Study.model_validate(study_config),
        decoding=decoding_obj,
        encoding=encoding_obj,
        neuro_extractor=neuro_extractor,
    )
    # Point the figure caches at the colocated cache (sequential/local rendering
    # via the inline ``Cached`` backend -- a versioned on-disk memoization cache,
    # never SLURM fan-out).  ``folder`` is excluded from the cache uid (only
    # config + nested infra.version drive it).  The ``mode`` mirrors the
    # study/analysis caches (``--mode`` from the CLI).
    raw_fig_mode = (infra or {}).get("mode") or "cached"
    fig_mode: identity.ModeType = (
        tp.cast(identity.ModeType, raw_fig_mode)
        if raw_fig_mode in tp.get_args(identity.ModeType)
        else "cached"
    )
    report_figures.figures_backend = backends.Cached(folder=cache_path, mode=fig_mode)
    report_figures.matrices_backend = backends.Cached(folder=cache_path, mode=fig_mode)
    report_figures.evoked_backend = backends.Cached(folder=cache_path, mode=fig_mode)

    # Inject the results already computed above (events + both score arrays) so
    # the figure renderers reuse them instead of re-running the (cache-hit)
    # chains / re-loading events.  Seeded into a private memo, so they do not
    # affect the figure-cache uid; a full cache hit performs no analysis at all.
    report_figures.inject_results(
        events=events_df,
        decoding_scores=decoding_scores,
        encoding_scores=encoding_scores,
    )
    return report_figures


def _run_single_task(
    name: str,
    study_cls: type[ns.Study],
    validation: StudyValidation,
    report_path: Path,
    output_dir: Path,
    study_folder: Path,
    cache_path: Path,
    query: str | None,
    infra: dict[str, tp.Any] | None,
    generated_at: str,
    invocation_id: str | None = None,
    task: str | None = None,
    tier: str | None = None,
    tier_description: str | None = None,
    tier_query: str | None = None,
    route_seconds: float | None = None,
) -> Path:
    """Run decoding / encoding / TRF for one effective validation config and write a report.

    This is the inner loop body, extracted so that both the single-task and
    multi-task paths in :func:`validate_study` can share it without duplication.

    Parameters
    ----------
    name : str
        Registered study name, used as the label in log messages and the
        ``SlidingWindow`` study config.
    study_cls : type[Study]
        The study class (provides ``_info``, ``bibtex``, ``url``, etc.).
    validation : StudyValidation
        Effective (already merged) config for this task.
    report_path : Path
        The HTML file the report is written to (e.g.
        ``output_dir/<slug>/<slug>_<stamp>_validation.html``).  Per-timeline
        events are read straight from the colocated parquet cache.
    output_dir : Path
        Root directory expected to be served over HTTP (the parent of
        *report_path*).  Used as both the URL base and the servability guard
        when building the events parquet URLs: a cache outside this root is
        linked to through the virtual ``_cache/`` prefix.
    study_folder : Path
        Root folder containing the study data.
    cache_path : Path
        Shared root folder for all exca caches.
    query : str or None
        Optional pandas query applied to the study before timeline loading.
    infra : dict or None
        Effective infrastructure config (already merged with CLI overrides).
    generated_at : str
        UTC ISO instant of the whole run, from which *report_path*'s snapshot
        stamp was built.  Dates the report page, the record and a fresh timings
        block, so all three agree with the filename.

    Returns
    -------
    Path
        The path to the written report HTML file.

    Raises
    ------
    RuntimeError
        If an expected analysis was swallowed (decoding / encoding / TRF
        scoring raised, or events could not be loaded).  The report is still
        written first so partial output and the failure context are available,
        then this is raised so the run is visibly a failure (non-zero exit)
        rather than a silent results-less "success".
    """
    timings = PhaseTimings()
    invocation_id = invocation_id or uuid.uuid4().hex
    timing_context = {
        "study": name,
        "task": task,
        "tier": tier,
        "cluster": (infra or {}).get("cluster") or "inline",
        "analysis": hashlib.sha256(
            json.dumps(
                {
                    "query": query,
                    "validation": validation.model_dump(
                        mode="json",
                        exclude={"infra", "tier", "default_tier", "timing_diagnostics"},
                    ),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    }
    # Swallowed-but-fatal problems: collected here, the report is still written,
    # then re-raised at the end so the process exits non-zero (see Raises).
    failures: list[str] = []

    # The report lives in a per-study ``<slug>/`` subfolder of the served root
    # (``output_dir``); create it up front so figure/events URLs (report-relative)
    # and the verdict sidecar written next to the HTML have a home.
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute observability (best-effort): one banner describing the executor +
    # GPU visibility, the resolved device of the feature/neuro extractors, and a
    # per-phase wall-clock breakdown so the dominant cost (embedding extraction
    # vs decoding/encoding scoring vs events loading vs figures) is visible.
    # Routing was measured before task entry. Keep it as a separate phase;
    # it is excluded from this task's elapsed/accounted boundary.
    if route_seconds is not None:
        timings.record("routing", route_seconds, external=True)
    log_compute_banner(infra)
    _log_device_probe(validation, infra, cache_path)

    # Build + run the (optional) decoding/encoding chains.  The chain objects are
    # kept pristine (scored via deep clone) so they can be embedded in
    # ReportFigures, whose cache uid then tracks their full config.
    #
    # Base-call timings are optional diagnostics: overrides, nested calls and
    # worker processes prevent treating their sum as full extraction time.
    # Concrete prepare timings/provenance are the standard extractor view.
    #
    # ``dispatches`` collects the items this task computes (the cache
    # ownership signal), across the scoring scope here, the events scope and
    # the report scope below, where the record claims them; it is this task's
    # alone (bound to its execution context) and dropped with it, so a batch
    # process never accumulates or mixes claims.
    dispatches: cache_graph.DispatchSink = {}
    scoring_started = time.time()
    extractor_collector: tp.ContextManager[dict[str, float]] = (
        collect_extractor_timings()
        if validation.timing_diagnostics
        else contextlib.nullcontext({})
    )
    with (
        extractor_collector as extractor_times,
        collect_prepare_stats() as prepare_stats,
        cache_graph.record_cache_usage(
            cache_path, dispatches=dispatches
        ) as scoring_folders,
    ):
        (
            decoding_obj,
            encoding_obj,
            decoding_scores,
            encoding_scores,
            score_failures,
        ) = _run_scoring_chains(
            name,
            validation,
            study_folder=study_folder,
            cache_path=cache_path,
            query=query,
            infra=infra,
            timings=timings,
        )
    failures.extend(score_failures)

    # The scoring phase above is wall time for the whole fan-out; ask SLURM to
    # break it down per job, so a straggler or a job killed on its walltime is
    # visible (empty when everything was a cache hit).  Only the registries of
    # the steps this run touched are read, so a concurrent run's jobs stay out.
    cluster = (infra or {}).get("cluster")
    scoring_jobs = collect_slurm_timings(
        (scoring_folders or ()) if cluster in SLURM_CLUSTERS else (),
        since=scoring_started,
        prepare_stats=prepare_stats,
    )
    slurm_times = as_timing_rows(scoring_jobs)
    slurm_queue = as_queue_rows(scoring_jobs)
    from ._analysis.analysis import subject_timings

    subject_compute = {
        kind: per_subject
        for kind, scores in (("decoding", decoding_scores), ("encoding", encoding_scores))
        if (per_subject := subject_timings(scores))
    }
    logger.info("Loading events for report figures ...")
    # Same dispatch sink: events written here are this task's too.
    with cache_graph.record_cache_usage(cache_path, dispatches=dispatches):
        loaded = _load_events(
            name,
            study_folder=study_folder,
            cache_path=cache_path,
            query=query,
            infra=infra,
            timings=timings,
        )
    events_df, study_instance, study_config, study_path, event_failures = loaded
    failures.extend(event_failures)
    validation, scored_events = _with_scored_chance(validation, events_df)

    # Point the events table at the cached parquet directly (through the virtual
    # ``_cache/`` prefix when the cache lives outside the served root).  An
    # unlinkable parquet raises, so this is a hard error rather than a swallowed one.
    events_url_map: dict[str, str] | None = None
    if events_df is not None and study_instance is not None:
        with timings.phase("events url map"):
            events_url_map = _timeline_cache.events_url_map(
                study_instance, report_dir=report_path.parent, served_root=output_dir
            )

    # Build the exca-cached figure renderer (built only when events loaded,
    # after the events URL map so it uses a fresh study instance -- see
    # ``_make_report_figures``).  This wires the renderer; the figures render
    # lazily later, inside the report sections (timed under "report + figures").
    with timings.phase("figures build"):
        report_figures = _make_report_figures(
            validation,
            study_config,
            decoding_obj=decoding_obj,
            encoding_obj=encoding_obj,
            cache_path=cache_path,
            infra=infra,
            events_df=events_df,
            decoding_scores=decoding_scores,
            encoding_scores=encoding_scores,
        )

    # Build the machine-readable verdict *before* the report so it can be
    # surfaced inside the HTML (a verdict pill + section).  Best-effort: a
    # failure to summarise must not invalidate an otherwise-complete report.
    summary: dict[str, tp.Any] | None = None
    try:
        with timings.phase("verdict"):
            summary = verdict.build_summary(
                study_name=name,
                validation=validation,
                decoding_scores=decoding_scores,
                encoding_scores=encoding_scores,
                events=events_df,
                scored_events=scored_events,
                dataset_info=getattr(study_cls, "_info", None),
                task=task,
                tier=tier,
            )
    except Exception:  # pragma: no cover - verdict is best-effort
        logger.error("Failed to build summary.json for %s", name, exc_info=True)

    # Record every exca cache folder the build touches so the report's record
    # carries an authoritative dependency graph (consumed by ``treeshake``).
    # ``generate_report`` re-touches the study events, per-timeline loader,
    # gathered scores and figure/evoked/connectivity caches while rendering, so
    # the scope needs only cover it -- plus a best-effort ``lookup()`` on each
    # chain to observe the per-subject scatter branch folders even when the
    # gathered result is a warm cache hit that never re-reads them (``lookup``
    # reads the body cache keys without recompute).  The snapshot is taken at the
    # tail of ``generate_report`` (``report.manifest._index_record``), still in
    # scope.
    # Shared, mutable dict ``generate_report`` fills in place with each report
    # section's render time; readable here after it returns (for the JSON).  The
    # "report + figures" phase is still open when we pass ``timings.items()`` in,
    # so the visible Runtime section represents report cost via a sections
    # subtotal; the exact phase total lands in the JSON once the block closes.
    section_timings: dict[str, float] = {}
    # Sizing the study tree over NFS is the dominant cost of the Data Volume
    # section, so reuse the prior run's breakdown persisted in the report record
    # (skipping the walk) unless this is a forced rebuild.  ``disk_usage_out`` is
    # filled in place during the render and persisted below alongside ``timings``.
    record_path = record_path_for(report_path)
    snapshot_key, _stamp = parse_report_stem(report_path.stem)
    # This run is a new snapshot, so its own record does not exist yet: the
    # fields that must survive a rerun come from the newest record of the same
    # snapshot key.  Letting that lapse would reset ``cache_deps.owned`` every
    # run, and the tree-shaker would lose track of the stale branches it is
    # allowed to reclaim.
    prev_record_path = latest_record(report_path.parent, snapshot_key)
    mode = (infra or {}).get("mode") or "cached"
    # Historical timing blocks are optional comparisons for the same config;
    # every invocation records its own fresh timings, including partial hits.
    # Disk sizes may still be reused when not forced.
    prev_record = _read_record(prev_record_path)
    prev_summary = prev_record if mode != "force" else None
    disk_usage_cache: dict[str, tp.Any] | None = None
    prev_timings: dict[str, tp.Any] | None = None
    if isinstance(prev_summary, dict):
        prev_du = prev_summary.get("disk_usage")
        if isinstance(prev_du, dict):
            disk_usage_cache = prev_du
        if isinstance(prev_summary.get("timings"), dict):
            candidate = parse_timing_block(prev_summary["timings"])
            if candidate.get("context") == timing_context:
                prev_timings = candidate
    disk_usage_out: dict[str, tp.Any] = {}
    record_out: dict[str, tp.Any] = {}
    # Whether the dependency graph can be trusted to list every branch this
    # report uses: not after a scoring/events failure or a failed branch lookup
    # (the tree-shaker then leaves this report's cache dirs alone).
    graph_complete = not failures
    with cache_graph.record_cache_usage(cache_path, dispatches=dispatches):
        for chain_obj in (decoding_obj, encoding_obj):
            if chain_obj is None:
                continue
            try:
                chain_obj.lookup()
            except Exception:  # noqa: BLE001 - branch priming is best-effort
                graph_complete = False
                logger.debug("Chain lookup for dependency graph failed", exc_info=True)
        with timings.phase("report + figures"):
            generate_report(
                study_cls,
                validation,
                report_path,
                decoding_scores=decoding_scores,
                encoding_scores=encoding_scores,
                events=events_df,
                query=query,
                infra=infra,
                cache_path=cache_path,
                study_path=study_path,
                events_url_map=events_url_map,
                report_figures=report_figures,
                summary=summary,
                tier=tier,
                tier_description=tier_description,
                tier_query=tier_query,
                served_root=output_dir,
                phase_timings=timings.items(),
                extractor_timings=extractor_times,
                step_timings=timings.steps,
                prepare_timings=prepare_stats,
                slurm_timings=slurm_times,
                slurm_queue=slurm_queue,
                subject_timings=subject_compute,
                section_timings=section_timings,
                prior_timings=prev_timings,
                generated_at=generated_at,
                invocation_timings=timings.snapshot(),
                disk_usage_cache=disk_usage_cache,
                disk_usage_out=disk_usage_out,
                record_out=record_out,
            )

    # The one per-report record, next to the human report: the verdict
    # (``summary``, when it could be built), the index fields and dependency
    # graph (``record_out``), the structured ``timings`` block, the on-disk size
    # breakdown and the carried-forward ownership record.  The automation loop
    # (:func:`neuralreport.neural_report`), the landing page, export, timing
    # statistics and the tree-shaker all read it.  ``generate_report`` has
    # returned and the "report + figures" phase has closed, so ``timings.items()``
    # is now the complete phase list and ``section_timings`` is fully populated.
    # Invocation measurements are always fresh, including on partial cache hits.
    # Cached subject timings retain their own measurement ids and dates.
    fresh_timings = {
        "schema": 0,
        "context": timing_context,
        "extractors": dict(extractor_times),
        "extractor_prepare": dict(prepare_stats),
        "subject_compute": subject_compute,
        "slurm_jobs": dict(slurm_times),
        "slurm_queue": dict(slurm_queue),
        "cluster": cluster,
        "sections": dict(section_timings),
        "mode": mode,
        "recorded_at": generated_at,
    }

    def _fallback_record_fields(
        prev: dict[str, tp.Any] | None, report_path: Path, served_root: Path
    ) -> dict[str, tp.Any]:
        prev_index = prev.get("index") if isinstance(prev, dict) else None
        if isinstance(prev_index, dict):
            index = copy.deepcopy(prev_index)
        else:
            index = {
                "study": study_cls.__name__,
                "tier": tier,
                "tier_description": tier_description,
                "tier_query": tier_query,
            }
            with contextlib.suppress(Exception):  # labels are best-effort
                from .config import _task_label
                from .report._common import _modality_label

                index["task"] = _task_label(validation)
                index["device"] = _modality_label(study_cls, validation)
        # Whatever the labels came from, the record describes *this* snapshot.
        # Leaving the predecessor's report path here would point the latest
        # record at a report the tree-shaker is about to retire as superseded,
        # and leave the one just rendered with no record at all.
        index["report"] = Path(os.path.relpath(report_path, served_root)).as_posix()
        index["snapshot_key"] = snapshot_key
        root = cache_graph.cache_root_id(cache_path) if cache_path is not None else None
        deps: dict[str, tp.Any] = {
            "cache_root": root,
            "complete": False,
            "top_level": [],
            "branches": [],
            "owned": {},  # the previous record's (every root) merged by _carry_forward
        }
        prev_deps = prev.get("cache_deps") if isinstance(prev, dict) else None
        if (
            isinstance(prev_deps, dict)
            and root is not None
            and prev_deps.get("cache_root") == root
        ):
            for key in ("top_level", "branches"):
                if isinstance(prev_deps.get(key), list):
                    deps[key] = list(prev_deps[key])
        return {"index": index, "cache_deps": deps}

    connectivity_result = (
        report_figures._connectivity_result()
        if validation.connectivity is not None and report_figures is not None
        else None
    )

    def _assemble(prev: dict[str, tp.Any] | None) -> dict[str, tp.Any]:
        record: dict[str, tp.Any] = dict(summary or {})
        record.update(copy.deepcopy(record_out))
        if connectivity_result is not None:
            record["connectivity_result"] = connectivity_result
        if "cache_deps" not in record_out:
            # Assembling the index fields failed.  Still write enough for the
            # record to be found and attributed (the previous index, else a
            # minimal one), under *this* run's cache root with the graph marked
            # incomplete, so the tree-shaker never judges this study's branches
            # from missing or stale metadata.  Ownership (every root) is carried
            # forward; previous references only if they are for this cache.
            record.update(_fallback_record_fields(prev, report_path, output_dir))
        elif not graph_complete:
            record["cache_deps"]["complete"] = False
        record["generated_at"] = generated_at
        record["invocation_id"] = invocation_id
        record["effective_query"] = query
        record["task"] = task
        record["projection"] = _fmri_projection_slug(validation)
        record["index"]["projection"] = record["projection"]
        record["index"]["task_name"] = task
        _carry_forward(
            record,
            prev,
            fresh_timings=fresh_timings,
            disk_usage=disk_usage_out,
        )
        record["timings"].update(timings.snapshot())
        return record

    record, written = _persist_task_record(name, record_path, prev_record_path, _assemble)

    timings.log_summary(record.get("timings") if written else None)
    logger.info("Task complete, report written to %s", report_path)
    if failures:
        # Report is on disk; now make the swallowed problem visible as a
        # non-zero exit so batch runners flag it as FAIL instead of "ok".
        raise RuntimeError(
            f"{name}: report written to {report_path}, but " + "; ".join(failures)
        )
    return report_path


#: Revision-check attempts for the record write when its lock cannot be taken.
_RECORD_WRITE_ATTEMPTS = 3


def _persist_task_record(
    name: str,
    record_path: Path,
    prev_record_path: Path | None,
    assemble: tp.Callable[[dict[str, tp.Any] | None], dict[str, tp.Any]],
) -> tuple[dict[str, tp.Any], bool]:
    # This run's record is a new file nothing else writes, so the lock is taken
    # on the *previous* snapshot's record -- the one a concurrent ownership
    # pruning rewrites -- and the carry-forward re-reads it under that lock
    # right before the atomic write (see ``_utils.record_lock``).  If the lock
    # cannot be taken (timeout, or a share refusing the lock file), the report
    # run still writes its record, best-effort: a bounded revision check
    # re-assembles from the fresh previous record and retries, skipping the
    # write if that record keeps changing.
    try:
        record: dict[str, tp.Any] = {}
        written = False
        if prev_record_path is None:
            # First snapshot of this key: nothing to carry forward.
            record = assemble(None)
            write_json_atomic(record_path, record)
            written = True
        else:
            with record_lock(prev_record_path) as locked:
                if locked:
                    record = assemble(_read_record(prev_record_path))
                    write_json_atomic(record_path, record)
                    written = True
            if not locked:
                for _attempt in range(_RECORD_WRITE_ATTEMPTS):
                    raw = _read_bytes(prev_record_path)
                    record = assemble(_parse_record(raw))
                    if _read_bytes(prev_record_path) == raw:
                        write_json_atomic(record_path, record)
                        written = True
                        logger.warning(
                            "Wrote %s for %s while %s was unlocked (could not "
                            "take its %s); a concurrent pruning of the carried-"
                            "forward ownership record may be undone.",
                            record_path.name,
                            name,
                            prev_record_path.name,
                            describe_record_lock(prev_record_path),
                        )
                        break
                else:
                    logger.warning(
                        "Not writing %s for %s: no lock on %s and it kept "
                        "changing concurrently. The report HTML is written; the "
                        "next run writes the next snapshot's record.",
                        record_path.name,
                        name,
                        prev_record_path.name,
                    )
        if written:
            logger.info("Verdict for %s: %s", name, record.get("verdict"))
    except Exception:  # pragma: no cover - the record is best-effort
        logger.error("Failed to write %s for %s", record_path.name, name, exc_info=True)

    return record, written


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _parse_record(raw: bytes | None) -> dict[str, tp.Any] | None:
    try:
        data = json.loads(raw) if raw is not None else None
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _read_record(path: Path | None) -> dict[str, tp.Any] | None:
    """The record at *path*, or ``None`` when it is absent or unreadable."""
    return _parse_record(_read_bytes(path)) if path is not None else None


def _carry_forward(
    record: dict[str, tp.Any],
    prev_record: dict[str, tp.Any] | None,
    *,
    fresh_timings: dict[str, tp.Any],
    disk_usage: dict[str, tp.Any],
) -> None:
    """Fill *record*'s fields that must survive a rerun, from *prev_record*.

    The single carry-forward step for the per-report record:

    * ``timings``: always this invocation's freshly measured block. Cached
      subject results carry their original computation dates independently.
    * ``disk_usage``: *disk_usage* (filled during the render, fresh or reused
      from the prior record's block when not forced), when non-empty.
    * ``cache_deps.owned``: always the prior record's (every cache root) with
      this run's items merged under this run's ``cache_root``
      (:func:`neuralreport.cache_graph.merge_owned`), so a settings change that
      leaves a cache branch stale keeps it recorded for the tree-shaker.
    """
    record["timings"] = parse_timing_block(fresh_timings)
    if disk_usage:
        record["disk_usage"] = disk_usage
    deps = record.setdefault("cache_deps", {"top_level": [], "branches": []})
    root = deps.get("cache_root")
    owned = deps.get("owned")
    computed = owned.get(root) if isinstance(owned, dict) and root else None
    deps["owned"] = cache_graph.merge_owned(
        prev_record, computed if isinstance(computed, dict) else {}, root
    )


def _assert_writable_report_dir(report_dir: Path) -> None:
    """Fail fast if ``report_dir`` can't be created/written.

    Scoring runs for many minutes before the report is written, so probing
    write access up front avoids discarding all that compute when the dir is
    owned by a previous run under a different user.
    """
    try:
        report_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=report_dir, prefix=".write_probe-"):
            pass
    except OSError as exc:
        raise RuntimeError(
            f"Report directory {report_dir} is not writable ({exc}). It may be "
            "owned by a previous run under a different user -- remove/chown it, "
            "or pass a different --output-dir."
        ) from exc


def _build_index_safely(output_dir: str | Path, cache_path: str | Path | None) -> None:
    """Best-effort index rebuild; never let it fail a validation run."""
    try:
        from .index import build_index

        build_index(output_dir, cache_path)
    except Exception as exc:  # noqa: BLE001 - index is best-effort
        logger.warning("Index generation failed: %s", exc)


def _study_summary(study: ns.Study) -> pd.DataFrame | None:
    """The full per-timeline summary (``iter_timelines`` metadata, no event
    loading), or ``None`` when the study can't enumerate its timelines."""
    try:
        return study.study_summary(apply_query=False)
    except Exception:
        logger.debug("study_summary failed; label routing falls back.", exc_info=True)
        return None


def _label_routing_query(summary: pd.DataFrame | None) -> str | None:
    """Class-stratified light-tier query when the summary carries a subject label.

    Sniffing these subjects reveals every class of a ``diagnosis`` / ``group`` label without
    loading the whole cohort, and routes on exactly the subjects the light
    report then runs.
    """
    if summary is None:
        return None
    field, n_classes = _subject_label_route(summary)
    if n_classes < 2:
        return None
    query, _ = _stratified_light_query(summary, field, per_class=_LIGHT_N_SUBJECTS)
    return query


def _should_rebuild_for_subject_label(
    summary: pd.DataFrame | None, events: pd.DataFrame
) -> bool:
    """Whether to rebuild all subjects to reveal a subject-level label route.

    For a label the summary can't see: ``True`` when the events carry a label
    field that is absent from the summary (or the summary failed), since its
    class count is unknowable without loading every subject.
    """
    if "subject" not in events.columns:
        return False
    present = [f for f in _SUBJECT_LABEL_FIELDS if f in events.columns]
    if not present:
        return False
    return summary is None or any(f not in summary.columns for f in present)


# fMRI is routed on a small multi-subject slice (not the usual single subject):
# a study that mixes acquisition rates across subjects (e.g. multi-field-strength
# 1.5T/3T/7T data) must resample to a common grid, and the router can only detect
# that when the routing events actually span the differing native rates.  Three
# matches the default light-tier scope (``subject_index < 3``) -- i.e. the
# subjects the light report actually runs -- so the routed rate matches the run.
_FMRI_ROUTING_QUERY = "subject_index < 3"


def _has_fmri_events(events: pd.DataFrame) -> bool:
    """True when the built events contain any ``Fmri`` rows (an fMRI study)."""
    cols = getattr(events, "columns", ())
    return "type" in cols and bool((events["type"] == "Fmri").any())


def route_study_config(
    name: str,
    *,
    study_folder: str | Path | None = None,
    cache_dir: str | Path | None = None,
    query: str | None = None,
    infra: dict[str, tp.Any] | None = None,
    mesh: str | None = None,
    fmri_projection: str | None = None,
    embedding: str | dict[str, tp.Any] | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    route_all: bool = False,
) -> ConfigMapping:
    """Build a study's events and return the routed config dict.

    The routing half of :func:`route_study` with no file writes and no
    :class:`StudyValidation` coercion -- it returns the raw ``select_data_config``
    mapping (including ``study_name``), ready for ``router._dumps_toml``.

    Examples
    --------
    >>> import neuralreport
    >>> config = neuralreport.route_study_config("Grootswagers2022Human")
    >>> config["study_name"], config["neuro"]["name"]  # doctest: +SKIP
    ('Grootswagers2022Human', 'EegExtractor')

    A single subject is sniffed to classify modality + stimulus structure; fMRI
    then re-sniffs a small multi-subject slice (:data:`_FMRI_ROUTING_QUERY`) so
    the router can detect heterogeneous native rates and pin a common resample
    frequency.  When that routes to metadata-only but the study summary
    carries a varying subject-level ``diagnosis`` / ``group`` label, the class-stratified
    light-tier subjects are re-sniffed to resolve it. An explicit *query* skips
    both. Opt-in multi-event routing instead loads events for the full requested
    cohort, so later participants' event types and labels are not hidden by a
    first-subject sample.

    Parameters
    ----------
    name, study_folder, cache_dir, query, infra
        Same meaning as in :func:`route_study` (``query`` defaults to the first
        subject -- enough to sniff modality + stimulus structure).
    mesh, fmri_projection, embedding, speech_encoding
        Selection knobs forwarded to :func:`router.select_data_config`: the
        curated fMRI mesh (``None`` keeps the default), the fMRI projection axis
        (``"schaefer1000"`` / ``"fs5"``; ``None`` auto-resolves -- volumetric
        sources default to ``schaefer1000``, surface-native stay on their mesh
        capped at fsaverage5), an open embedding override, and the heard-audio
        encoding step.  ``mesh``/``fmri_projection``/``embedding`` are only
        forwarded when set so non-fMRI / non-embedding routes keep their defaults.
    frequency, bandpass
        Explicit resample rate and band, overriding the device's shared preset
        (see :func:`router.build_validation_data_config`); forwarded only when
        set, so the preset applies by default.
    route_all : bool
        When ``True``, inspect events for the full requested cohort (all
        subjects unless *query* narrows it), then route every supported usable
        type via :func:`router.select_all_data_config`. This can load more
        timelines than the default single-subject sniff. A single usable type
        stays flat; no usable types keep metadata/subject-label fallbacks.
    """
    from . import router

    # Accept any casing on the CLI / API: normalise to the registered class name
    # so the study resolves and the emitted ``study_name`` is canonical.
    name = canonical_study_name(name)
    study_folder = Path(study_folder) if study_folder is not None else root_study_folder()
    cache_path = Path(cache_dir) if cache_dir is not None else None
    # Multi-event routing needs every label/type in the requested cohort;
    # timeline metadata cannot prove what event loading will emit.
    routing_query = query if query is not None or route_all else "subject_index < 1"

    study_config, _ = _build_study_config(
        name, study_folder, cache_path, routing_query, infra
    )
    study = ns.Study.model_validate(study_config)
    events = study.run()

    # fMRI: widen to a multi-subject slice so cross-subject rate heterogeneity is
    # visible to the router (the single-subject sniff above cannot see it).  Only
    # when the caller did not pin an explicit query.
    if not route_all and query is None and _has_fmri_events(events):
        study_config, _ = _build_study_config(
            name, study_folder, cache_path, _FMRI_ROUTING_QUERY, infra
        )
        study = ns.Study.model_validate(study_config)
        events = study.run()

    select_kwargs: dict[str, tp.Any] = {"speech_encoding": speech_encoding}
    if mesh is not None:
        select_kwargs["mesh"] = mesh
    if fmri_projection is not None:
        select_kwargs["fmri_projection"] = fmri_projection
    if embedding is not None:
        select_kwargs["embedding"] = embedding
    if frequency is not None:
        select_kwargs["frequency"] = frequency
    if bandpass != "default":
        select_kwargs["bandpass"] = bandpass

    select_fn = router.select_all_data_config if route_all else router.select_data_config
    data_config = select_fn(events, name, **select_kwargs)

    # Subject-level labels set only at event load require an all-subject rebuild;
    # otherwise the summary supplies a class-stratified routing query.
    if not route_all and query is None and data_config.get("data_quality"):
        summary = _study_summary(study)
        if _should_rebuild_for_subject_label(summary, events):
            logger.info(
                "%s: subject-level label field is set only at event load; "
                "rebuilding all subjects to resolve its classes.",
                name,
            )
            study_config_all, _ = _build_study_config(
                name, study_folder, cache_path, None, infra
            )
            events = ns.Study.model_validate(study_config_all).run()
            data_config = select_fn(events, name, **select_kwargs)
        elif (label_query := _label_routing_query(summary)) is not None:
            logger.info(
                "%s: metadata-only sniff; re-sniffing the class-stratified "
                "light-tier subjects to resolve its subject-level label.",
                name,
            )
            study_config, _ = _build_study_config(
                name, study_folder, cache_path, label_query, infra
            )
            events = ns.Study.model_validate(study_config).run()
            data_config = select_fn(events, name, **select_kwargs)

    return data_config


def route_study(
    name: str,
    *,
    output_dir: str | Path | None = None,
    study_folder: str | Path | None = None,
    cache_dir: str | Path | None = None,
    query: str | None = None,
    infra: dict[str, tp.Any] | None = None,
    mesh: str | None = None,
    fmri_projection: str | None = None,
    embedding: str | dict[str, tp.Any] | None = None,
    speech_encoding: tp.Literal["stepwise_mapper", "trf"] = "stepwise_mapper",
    frequency: float | None = None,
    bandpass: tuple[float, float] | None | tp.Literal["default"] = "default",
    route_all: bool = False,
    write: bool = True,
) -> StudyValidation:
    """Auto-route a study to a validation config from its built events.

    Builds the study's events (``Study.run``), classifies them via
    :func:`router.select_data_config`, optionally dumps the generated TOML
    into a ``configs/`` subfolder of *output_dir*, and returns the validated
    config to run.  The dumped file is re-runnable with
    ``--config <output_dir>/configs/<slug>.toml``.

    Parameters
    ----------
    name : str
        Registered study name (e.g. ``"Grootswagers2022Human"``).
    output_dir : str or pathlib.Path, optional
        Where the report is written.  The routed ``<slug>.toml`` is written
        into a ``configs/`` subfolder of this directory.
        Required when ``write`` is ``True``.
    study_folder, cache_dir, query, infra
        Same meaning as in :func:`validate_study`.  ``query`` narrows the events
        built for classification; when ``None`` only the first subject is loaded
        (enough to sniff the modality + stimulus structure, and far cheaper than
        a full build).  ``cache_dir`` is passed through so the per-timeline
        parquet built here is reused by the subsequent full run.
    mesh, fmri_projection, embedding, speech_encoding
        Selection knobs forwarded through :func:`route_study_config` to the
        router: curated fMRI mesh, fMRI projection axis (``"schaefer1000"`` /
        ``"fs5"``; ``None`` auto-resolves), open embedding override, and
        heard-audio encoding step.  They select which curated/registered option
        the routed config uses; study authors who need full control bypass
        routing with ``--config``.
    frequency, bandpass
        Explicit resample rate and band forwarded through
        :func:`route_study_config`, overriding the device's shared preset.
    route_all : bool
        Forwarded to :func:`route_study_config`: when ``True``, emit one task per
        present non-neural event type instead of a single precedence-picked route.
    write : bool
        When ``True`` (default), dump the routed TOML next to the report.  Set
        ``False`` to route in-memory only (no file written).
    """
    from . import router

    data_config = route_study_config(
        name,
        study_folder=study_folder,
        cache_dir=cache_dir,
        query=query,
        infra=infra,
        mesh=mesh,
        fmri_projection=fmri_projection,
        embedding=embedding,
        speech_encoding=speech_encoding,
        frequency=frequency,
        bandpass=bandpass,
        route_all=route_all,
    )
    if write:
        if output_dir is None:
            raise ValueError("route_study(write=True) requires an output_dir.")
        configs_dir = Path(output_dir).expanduser() / "configs"
        toml_path = configs_dir / f"{name.lower()}.toml"
        configs_dir.mkdir(parents=True, exist_ok=True)
        toml_path.write_text(router._dumps_toml(data_config), encoding="utf-8")
        logger.info("Wrote routed config for %s at %s", name, toml_path)

    body = {k: v for k, v in data_config.items() if k != "study_name"}
    return StudyValidation.model_validate(body)


@writes_shared_outputs
def validate_study(
    name: str,
    output_dir: str | Path,
    validation: StudyValidation,
    study_folder: str | Path | None = None,
    cache_dir: str | Path | None = None,
    query: str | None = None,
    infra: dict[str, tp.Any] | None = None,
    task: str | None = None,
    tier: str | None = None,
    build_index: bool = False,
    route_seconds: float | None = None,
    tabbed_report: bool = False,
    report_outputs: list[Path] | None = None,
    *,
    _invocation_id: str | None = None,
) -> Path:
    """Run the standard validation analysis for a study and generate an HTML report.

    Parameters
    ----------
    name : str
        Registered study name (e.g. ``"Grootswagers2022Human"``).
    output_dir : str or Path
        Directory where the HTML report is written.  Required; callers must
        pick an explicit location so generated reports are never scattered
        into an implicit home-folder default.
    validation : StudyValidation
        The config to run, e.g. one built by :func:`route_study` (auto-routing)
        or loaded via :func:`~neuralreport.config.load_validation_file`
        (``--config``).  Only the study *class* is resolved by name; there is
        no registry to fall back to.
    study_folder : str or Path or None
        Root folder containing the study data.  Falls back to
        :func:`~neuralfetch.utils.root_study_folder` if not provided.
    cache_dir : str or Path or None
        Shared root folder for all exca caches (study timelines, sliding-window
        scores, neuro/extractor artifacts).  Defaults to ``output_dir/.cache``
        so the cache is colocated with the report and the events table can read
        the per-timeline parquet files directly.
    query : str or None
        Optional pandas query applied to the study before ``_load_timelines``
        runs, so only matching timelines are loaded.  Uses
        :func:`neuralset.events.utils.query_with_index` semantics (virtual
        columns ``subject``, ``subject_index``, ``subject_timeline_index``).
        Examples: ``"subject_index < 1"``, ``"subject_index in [0, 1, 2]"``,
        ``"subject_timeline_index < 1"``.
    infra : dict or None
        Override infrastructure config (cluster, slurm_partition, etc.).
    task : str or None
        When the study's validation config defines a ``[tasks]`` section,
        passing a task name here runs only that named task.  When ``None``
        (default), all tasks are run sequentially.  For studies without a
        ``[tasks]`` section this parameter is ignored.

        To run tasks in parallel, invoke ``validate_study`` (or the CLI)
        once per task as separate processes; each will submit its own SLURM
        jobs independently and write its own report (under its own stamp, since
        each is a separate invocation).
    tier : str or None
        Name of a ``[tier.<name>]`` overlay declared in the study's validation
        TOML (e.g. ``"light"``, ``"full"``).  The overlay's ``query`` is
        AND-combined with ``query`` and its ``infra`` is merged over the
        study-level ``[infra]`` defaults (caller ``infra`` still wins); its
        ``time_decimation``, when set, replaces the decoding step's.  ``None``
        runs the base config unchanged.  Requesting a tier the study does not
        declare raises ``ValueError``.
    build_index : bool
        When ``True``, rebuild ``output_dir/index.html`` from the per-report
        records once the study's task(s) finish.  Defaults to ``False`` for the
        Python API: each report always writes its own record next to it, so the
        cross-report index can be (cheaply) regenerated on demand via
        :func:`neuralreport.index.build_index` or the ``neuralreport index``
        command.  The CLI defaults this to ``True`` (it rebuilds once at the end
        of the batch).
    route_seconds : float or None
        Wall time (seconds) the caller spent auto-routing this study, measured
        around :func:`route_study` before this call.  Folded into each report's
        phase breakdown as the ``"routing"`` phase.  ``None`` (default) when the
        config was preloaded (``--config``) and no routing happened.

    tabbed_report : bool
        Assemble a presentation-only report from this invocation's task reports
        when more than one task runs. No additional analysis is performed.
    report_outputs : list[Path] or None
        If provided, append this invocation's exact individual task HTML paths,
        including cached rerenders, but not the derived tabbed report. Used by
        the programmatic verdict collector to avoid duplicate task counting or
        including another projection, tier, task, or older run.

    Returns
    -------
    Path
        Path to the generated report HTML file, written in the study's
        ``output_dir/<slug>/`` folder next to the colocated ``.cache``:
        ``<slug>[_<task_name>][_<tier>]_<stamp>_validation.html``, where
        ``<stamp>`` is this invocation's UTC instant, so the run is a snapshot
        rather than a replacement of the one before it (see
        :mod:`neuralreport._snapshots`).  For multi-task studies this is the
        file of the last task run when all tasks are executed.
    """
    study_cls = _resolve_study_class(name)
    # Canonicalise casing (the CLI/API accept any casing): the registry keys on
    # the exact class name, so downstream ``study_name`` / slug / log lines and
    # report filenames all use the registered spelling.
    name = study_cls.__name__
    slug = name.lower()
    output_dir = Path(output_dir).expanduser()
    # Fail fast on an unwritable output dir before the expensive scoring.
    _assert_writable_report_dir(output_dir)

    # Resolve the requested tier overlay (raises if the study does not declare
    # it).  The overlay only ever touches scope (query) + compute (infra and
    # decoding time_decimation); the TOML stays the single source of truth for
    # the science.
    tier_overlay = resolve_tier(validation, tier)
    if tier is not None:
        logger.info("Applying tier %r overlay for %s", tier, name)
    query = _and_queries(query, tier_overlay.query)

    # Effective tier = explicit request, else the study's ``default_tier`` (both
    # resolve through ``resolve_tier`` above).  This is what gets encoded into
    # the report filename / manifest so per-tier reports coexist and the
    # manifest is self-describing (carries the resolved description + query).
    # Untiered studies (no request, no default) keep the base filename/key.
    effective_tier = tier if tier is not None else validation.default_tier
    tier_description = tier_overlay.description or None
    tier_query = tier_overlay.query
    # Single-task fMRI projection token; multi-task tokens use effective configs.
    projection_slug = _fmri_projection_slug(validation)

    # Infra precedence: study-level [infra] < tier overlay < caller (CLI).
    if validation.infra or tier_overlay.infra or infra:
        effective_infra: dict[str, tp.Any] = dict(validation.infra or {})
        if tier_overlay.infra:
            effective_infra.update(tier_overlay.infra)
        if infra:
            effective_infra.update(infra)
        infra = effective_infra

    if study_folder is None:
        study_folder = root_study_folder()
    study_folder = Path(study_folder)

    # The cache is the explicit one, else NEURALREPORT_CACHE_DIR, else a
    # ``.cache`` colocated under the output dir.  The report links to its
    # parquet/figures with relative URLs: directly when colocated, through the
    # virtual ``_cache/`` prefix (mapped by ``neuralreport serve``) otherwise.
    cache_path = resolve_cache_dir(output_dir, cache_dir)

    # One instant for the whole invocation: it stamps every report this call
    # writes (so a multi-task study's tasks form one snapshot of the study, not
    # one per task) and dates each report page, record and fresh timings block.
    started = datetime.now(UTC)
    invocation_id = _invocation_id if _invocation_id is not None else uuid.uuid4().hex
    stamp = format_stamp(started)
    generated_at = started.isoformat(timespec="seconds")

    if validation.tasks:
        # Multi-task path: loop over tasks, merging each into an effective config.
        tasks_to_run = validation.tasks
        if task is not None:
            if task not in tasks_to_run:
                available = ", ".join(sorted(tasks_to_run))
                raise ValueError(
                    f"Task {task!r} not found in validation config for {name!r}. "
                    f"Available tasks: {available}"
                )
            tasks_to_run = {task: tasks_to_run[task]}

        last_report_path = (
            output_dir
            / slug
            / report_filename(
                _snapshot_key(slug, tier=effective_tier, projection=projection_slug),
                stamp,
            )
        )
        task_reports: list[Path] = []
        projection_slugs: set[str | None] = set()
        for task_name, task_cfg in tasks_to_run.items():
            logger.info("Running task %r for study %s ...", task_name, name)
            effective = _with_tier_decimation(
                _merge_task_config(validation, task_cfg), tier_overlay
            )
            # Combine the caller query with the task-level query.
            effective_query = query
            if task_cfg.query is not None:
                effective_query = (
                    f"({query}) and ({task_cfg.query})" if query else task_cfg.query
                )
            task_report_path = (
                output_dir
                / slug
                / report_filename(
                    _snapshot_key(
                        slug, task_name, effective_tier, _fmri_projection_slug(effective)
                    ),
                    stamp,
                )
            )
            last_report_path = _run_single_task(
                name=name,
                study_cls=study_cls,
                validation=effective,
                report_path=task_report_path,
                output_dir=output_dir,
                study_folder=study_folder,
                cache_path=cache_path,
                query=effective_query,
                infra=infra,
                generated_at=generated_at,
                invocation_id=invocation_id,
                task=task_name,
                tier=effective_tier,
                tier_description=tier_description,
                tier_query=tier_query,
                route_seconds=route_seconds,
            )
            if report_outputs is not None:
                report_outputs.append(last_report_path)
            task_reports.append(last_report_path)
            projection_slugs.add(_fmri_projection_slug(effective))
        if tabbed_report and len(task_reports) > 1:
            from .combine import combine_reports

            if len(projection_slugs) != 1:
                raise ValueError("Automatic task tabs require one shared projection")
            combined_path = (
                output_dir
                / slug
                / report_filename(
                    _snapshot_key(
                        slug, "all_tasks", effective_tier, next(iter(projection_slugs))
                    ),
                    stamp,
                )
            )
            last_report_path = combine_reports(
                task_reports, combined_path, served_root=output_dir, cache_dir=cache_dir
            )
            logger.info("Tabbed report written to %s", last_report_path)
        logger.info("Validation complete for %s", name)
        if build_index:
            _build_index_safely(output_dir, cache_path)
        return last_report_path
    # Single-task path: one report in the study's folder, next to the
    # colocated cache.
    report_path = _run_single_task(
        name=name,
        study_cls=study_cls,
        validation=_with_tier_decimation(validation, tier_overlay),
        report_path=(
            output_dir
            / slug
            / report_filename(
                _snapshot_key(slug, tier=effective_tier, projection=projection_slug),
                stamp,
            )
        ),
        output_dir=output_dir,
        study_folder=study_folder,
        cache_path=cache_path,
        query=query,
        infra=infra,
        generated_at=generated_at,
        invocation_id=invocation_id,
        tier=effective_tier,
        tier_description=tier_description,
        tier_query=tier_query,
        route_seconds=route_seconds,
    )
    if report_outputs is not None:
        report_outputs.append(report_path)
    logger.info("Validation complete for %s: %s", name, report_path)
    if build_index:
        _build_index_safely(output_dir, cache_path)
    return report_path
