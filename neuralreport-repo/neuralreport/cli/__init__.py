# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone CLI for the ``neuralreport`` package.

A subcommand dispatcher whose ``validate`` subcommand runs a study's validation
analysis and emits an HTML report.  ``validate`` is *implicit*:
``neuralreport <study> ...`` is shorthand for ``neuralreport validate
<study> ...`` (the ``validate`` and ``index`` words still work explicitly).
A bare ``neuralreport`` (no arguments) defaults to ``serve``.

By default ``validate`` **auto-routes** each study: it builds the study's events,
classifies them (see :mod:`neuralreport.router`), dumps the generated TOML into a
``configs/`` subfolder of the output dir, and runs it.  Use ``--config FILE`` to
run a standalone TOML directly (bypassing routing).

Subcommands:

* ``validate`` - auto-route (or load) a study's config and emit an HTML report.
* ``index`` - (re)generate the ``index.html`` landing page from cached manifests.
* ``serve`` - launch an HTTP server for the report output directory.
* ``treeshake`` - report of stale per-subject cache branches no report
  references, plus report snapshots a newer run replaced; dry-run by default,
  ``--execute`` quarantines (never hard-deletes) them. Cache-branch moves also
  require ``--writers-stopped`` for offline maintenance. Only branches
  neuralreport recorded in its ownership record are candidates; this does not
  provide atomic exclusion of writers sharing the cache.
* ``export`` - rebuild ``index.html`` (on by default), then list every file
  needed to serve the reports, with sizes (otherwise read-only).  Covers the
  latest snapshot of each study/task/tier unless ``--all-snapshots`` is
  passed.  With ``--single-file`` it also writes a self-contained
  ``<report>.single.html`` per report.
* ``publish`` - rebuild ``index.html``, then upload only the new or changed
  files the latest reports need to a destination (``--to`` or
  ``NEURALREPORT_PUBLISH_TO``: ``file://``, ``s3://`` or a plugged-in scheme),
  ``index.html`` last; ``--dry-run`` shows the plan.

Usage::

    # Auto-route + run (implicit validate):
    neuralreport Grootswagers2022Human \\
        --output-dir ~/dataset_validations

    # Run a hand-authored config directly (no routing):
    neuralreport --config my_config.toml \\
        --output-dir ~/dataset_validations

    # Run the heavy compute on SLURM (60 min wall-clock budget):
    neuralreport validate Grootswagers2022Human \\
        --output-dir ~/dataset_validations \\
        --cluster slurm --slurm-time-min 60

    # Site SLURM placement (e.g. in your shell rc): CPU-only jobs and GPU jobs
    # get their own partition / QOS; explicit --slurm-* flags still win.
    export NEURALREPORT_DEFAULT_CLUSTER=slurm
    export NEURALREPORT_DEFAULT_SLURM_PARTITION=cpu
    export NEURALREPORT_DEFAULT_SLURM_QOS=cpu_qos
    export NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION=gpu
    export NEURALREPORT_DEFAULT_SLURM_GPU_QOS=gpu_qos

    # Serve the generated reports over HTTP (defaults to 127.0.0.1:8000):
    neuralreport serve --output-dir ~/dataset_validations

    # Batch: run several studies (progress bar; continues past failures):
    neuralreport validate Grootswagers2022Human Allen2022Massive \\
        --output-dir ~/dataset_validations

    # Batch in parallel: fan studies out as concurrent subprocesses, 8 at a
    # time, with a per-study log and an ok/empty/failed roll-up:
    neuralreport validate Grootswagers2022Human Allen2022Massive \\
        --jobs 8 --output-dir ~/dataset_validations

    # Preview without running:
    neuralreport validate Grootswagers2022Human --dry-run --output-dir ~/out

    # Multi-task studies: run all tasks defined in the TOML sequentially:
    neuralreport validate Duan2026OmniIeeg \\
        --output-dir ~/dataset_validations

    # Run a single named task (useful for targeted runs or parallel dispatch):
    neuralreport validate Duan2026OmniIeeg --task hfo \\
        --output-dir ~/dataset_validations

Environment defaults:

* ``NEURALREPORT_OUTPUT_DIR`` - default for ``--output-dir``.
* ``NEURALREPORT_CACHE_DIR`` - default for ``--cache-dir``.  When neither the
  flag nor this variable is set, the cache defaults to ``<output-dir>/.cache``
  so the report and its parquet/figure cache are colocated.

Set both once and run ``validate`` without path flags::

    export NEURALREPORT_OUTPUT_DIR=/path/to/shared/neuralreports
    export NEURALREPORT_CACHE_DIR=$NEURALREPORT_OUTPUT_DIR/.cache
    neuralreport validate Grootswagers2022Human

Analysis logic lives in the sibling modules of this package; this package is
argparse glue only.  The heavy batch orchestration lives in
:mod:`neuralreport.cli.orchestrate` and the HTTP server in
:mod:`neuralreport.cli.serve`; both are re-exported here so the whole CLI
surface (and the names tests monkeypatch) stays on ``neuralreport.cli``.
"""

import argparse
import json
import logging
import os
import sys
import time
import typing as tp
from pathlib import Path

from tqdm import tqdm

from .. import _resource_roots
from ..config import load_validation_file
from ..router.build import _FMRI_PROJECTIONS
from ..runner import route_study, validate_study
from . import _export
from .orchestrate import (
    _canonicalize_study_names,
    _child_validate_flags,
    _run_validate_parallel,
    _setup_run_logging,
    _write_run_summary,
    _write_study_receipt,
)
from .serve import _add_serve_arguments, _run_serve

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def _add_validate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--_batch-receipt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "study",
        nargs="*",
        default=[],
        help=(
            "One or more study names (e.g. Grootswagers2022Human). Pass several "
            "to run them as a batch."
        ),
    )
    parser.add_argument(
        "--study-folder",
        default=None,
        help="Root folder for study data (default: auto-detect via NEURALSET_STUDY_FOLDER).",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help=(
            "Directory for the HTML report (required). "
            "Defaults to the NEURALREPORT_OUTPUT_DIR environment variable "
            "when set."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Cache directory for intermediate results. Defaults to the "
            "NEURALREPORT_CACHE_DIR environment variable when set, otherwise "
            "to <output-dir>/.cache (colocated, so the events table can read "
            "the cached parquet directly)."
        ),
    )
    parser.add_argument(
        "--query",
        default=None,
        help=(
            "Optional pandas query to pre-filter timelines, e.g. "
            "'subject_index < 1' or 'subject_index in [0, 1, 2]' "
            "(uses neuralset.events.utils.query_with_index semantics)."
        ),
    )
    parser.add_argument(
        "--cluster",
        default=os.environ.get("NEURALREPORT_DEFAULT_CLUSTER"),
        help=(
            "Execution backend passed to exca ('auto', 'slurm' or 'local'). "
            "Propagates to SlidingWindow, "
            "neuro extractor, and feature extractor. Defaults to the "
            "NEURALREPORT_DEFAULT_CLUSTER environment variable when set "
            "(e.g. a SLURM site exports this as 'slurm'); "
            "with neither, the config's own cluster applies (routed tiers: "
            "'auto', SLURM when sbatch is available; a config without one runs "
            "in-process). Pass --cluster local to force local execution."
        ),
    )
    parser.add_argument(
        "--slurm-partition",
        default=None,
        dest="slurm_partition",
        help=(
            "SLURM partition for every job of the run. Only used when "
            "--cluster slurm. When omitted, each job falls back to the site "
            "default: NEURALREPORT_DEFAULT_SLURM_PARTITION for CPU-only jobs, "
            "NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION (else the former) for jobs "
            "that request a GPU; with neither set, SLURM's cluster default."
        ),
    )
    parser.add_argument(
        "--slurm-qos",
        default=None,
        dest="slurm_qos",
        help=(
            "SLURM QOS for every job of the run (must be valid for the "
            "partition). Only used when --cluster slurm. When omitted, falls "
            "back to NEURALREPORT_DEFAULT_SLURM_QOS for CPU-only jobs and "
            "NEURALREPORT_DEFAULT_SLURM_GPU_QOS (else the former) for GPU jobs."
        ),
    )
    parser.add_argument(
        "--slurm-gpu-partition",
        default=None,
        dest="slurm_gpu_partition",
        help=(
            "SLURM partition for the jobs that request a GPU only (CPU-only jobs "
            "are unaffected); wins over --slurm-partition for those jobs. When "
            "omitted, falls back to --slurm-partition, else "
            "NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION."
        ),
    )
    parser.add_argument(
        "--slurm-gpu-qos",
        default=None,
        dest="slurm_gpu_qos",
        help=(
            "SLURM QOS for the jobs that request a GPU only (CPU-only jobs are "
            "unaffected); wins over --slurm-qos for those jobs. When omitted, "
            "falls back to --slurm-qos, else NEURALREPORT_DEFAULT_SLURM_GPU_QOS."
        ),
    )
    parser.add_argument(
        "--slurm-account",
        default=None,
        dest="slurm_account",
        help=(
            "SLURM account to charge every job to. Only used when --cluster "
            "slurm. When omitted, falls back to NEURALREPORT_DEFAULT_SLURM_ACCOUNT, "
            "else your SLURM default account."
        ),
    )
    parser.add_argument(
        "--slurm-time-min",
        type=int,
        default=None,
        dest="slurm_time_min",
        help=(
            "SLURM wall-time limit in minutes (maps to exca's timeout_min). "
            "Partition defaults are typically 5 min, so set this for any "
            "non-trivial run. Only used when --cluster slurm."
        ),
    )
    parser.add_argument(
        "--slurm-gpus-per-node",
        type=int,
        default=None,
        dest="slurm_gpus_per_node",
        help=(
            "Number of GPUs to request per SLURM worker (maps to exca's "
            "gpus_per_node). Propagates to the neuro/feature extractors and the "
            "decoding/encoding scoring backend. Only used when --cluster slurm."
        ),
    )
    parser.add_argument(
        "--slurm-constraint",
        default=None,
        dest="slurm_constraint",
        help=(
            "SLURM node feature constraint (maps to exca's slurm_constraint, "
            "e.g. 'volta32gb' to pin a 32 GB V100 on a mixed-GPU partition). "
            "Only used when --cluster slurm."
        ),
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=["cached", "retry", "force", "read-only"],
        dest="mode",
        help=(
            "Cache mode passed through to exca for the study events cache and the "
            "downstream extractor/analysis caches: "
            "'cached' (default) reuses any cached result and computes only misses; "
            "'retry' recomputes only entries that previously errored; "
            "'force' ignores the cache and recomputes everything (busts stale "
            "results); 'read-only' never computes and raises on a cache miss. "
            "Use --mode force after changing study source code, since the exca "
            "cache key is the config UID and does not change when Python changes."
        ),
    )
    parser.add_argument(
        "--task",
        default=None,
        dest="task",
        help=(
            "Run only the named task defined in the study's [tasks.<name>] TOML section. "
            "When omitted, all tasks are run sequentially. "
            "Use in parallel shell invocations to run tasks concurrently on SLURM "
            "(e.g. --task hfo & --task soz &)."
        ),
    )
    parser.add_argument(
        "--tier",
        default=None,
        dest="tier",
        help=(
            "Apply a [tier.<name>] overlay from the study's validation TOML "
            "(e.g. 'light', 'full'). The overlay only changes scope (query) and "
            "compute (infra, decoding time_decimation); the TOML stays the "
            "single source of truth for the "
            "science. Omit to use the study's declared default_tier (if any; "
            "see StudyValidation.default_tier), otherwise the base config."
        ),
    )
    parser.add_argument(
        "--network-atlas",
        nargs="?",
        const="cabnp",
        default=None,
        choices=["yeo17", "cabnp"],
        dest="network_atlas",
        help=(
            "Select the fMRI encoding network breakdown (score bars and surface "
            "map). Schaefer encoding enables CAB-NP by default; other "
            "routes leave it off unless selected. Bare '--network-atlas' uses "
            "CAB-NP; '--network-atlas yeo17' selects Yeo-2011's seventeen "
            "networks. Ignored for non-fMRI studies."
        ),
    )
    parser.add_argument(
        "--mesh",
        default=None,
        dest="mesh",
        help=(
            "Auto-routing only: select the curated fMRI surface mesh the report "
            "projects onto (e.g. 'fsaverage3', 'fsaverage5'). Must be a mesh "
            "declared in router/defaults/fmri.toml; unknown names are rejected. "
            "Ignored for non-fMRI studies. Does not apply with --config."
        ),
    )
    parser.add_argument(
        "--projection",
        default=None,
        choices=_FMRI_PROJECTIONS,
        help=(
            "Auto-routing only: fMRI projection, independent of --tier. "
            "Default: Schaefer-1000 for volumetric sources; native surfaces "
            "are capped at fsaverage5. 'fs5' aliases 'fsaverage5'; other "
            "curated fsaverage meshes are accepted. Schaefer needs a volume. "
            "--mesh remains a surface-only override. Not valid with --config."
        ),
    )
    parser.add_argument(
        "--embedding",
        default=None,
        dest="embedding",
        help=(
            "Auto-routing only: select which neuralset-registered embedding the "
            "stimulus-embedding route uses. Pass a model_name string (e.g. "
            "'facebook/dinov2-base') to swap the model/size on the default "
            "extractor. Ignored for non-embedding studies. Does not apply with "
            "--config."
        ),
    )
    parser.add_argument(
        "--speech-encoding",
        default="stepwise_mapper",
        choices=("stepwise_mapper", "trf"),
        dest="speech_encoding",
        help=(
            "Auto-routing only: select the encoding step for continuous "
            "heard-audio routes -- the default 'stepwise_mapper' or the curated "
            "'trf' temporal response function. Ignored for non-audio studies."
        ),
    )
    parser.add_argument(
        "--all-event-types",
        action="store_true",
        dest="all_event_types",
        help=(
            "Auto-routing only: inspect the full requested cohort and route "
            "each supported usable event type to its own task. This can load "
            "more timelines before analysis; --query narrows discovery and "
            "analysis together. A single usable type stays flat; multiple "
            "tasks additionally get a tabbed report from the completed "
            "individual reports. Ignored with --config."
        ),
    )
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        dest="config",
        help=(
            "Path to a standalone validation TOML (containing a top-level "
            "study_name plus the config). Runs that config directly, bypassing "
            "auto-routing. Repeatable; mutually exclusive with study names."
        ),
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help=(
            "Number of studies to validate concurrently. With the default of 1 "
            "the batch runs in-process and sequentially; with >1 each study runs "
            "as its own 'neuralreport validate' subprocess (so one crash never "
            "aborts the batch and compute fans out), with per-study logs under "
            "--log-dir and an ok/empty/failed roll-up at the end. Cannot be "
            "combined with --config."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help=(
            "Print a fast plan preview -- per study: whether the name resolves "
            "to a study class, the effective tier + query, the resolved "
            "infra/compute (cluster, partition, GPUs, mem, walltime), and the "
            "report/config output paths -- then exit. Builds no events (no "
            "media probe), so it is instant. When a routed configs/<slug>.toml "
            "already exists from a prior run it is echoed verbatim; otherwise "
            "the science route is resolved at run time and not shown here."
        ),
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        dest="log_dir",
        help=(
            "Parallel mode (--jobs > 1) only: directory for per-study logs "
            "(default: <output-dir>/logs)."
        ),
    )
    parser.add_argument(
        "--log-file",
        default=None,
        dest="log_file",
        help=(
            "Path for the run log capturing all warnings/errors of the batch. "
            "Defaults to <output-dir>/logs/validate-<timestamp>.log. File "
            "logging is on by default; use --no-log-file to disable it."
        ),
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        dest="no_log_file",
        help=("Disable writing the run log file (console logging still applies)."),
    )
    parser.add_argument(
        "--build-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="build_index",
        help=(
            "Rebuild index.html once at the end of the batch (on by default). "
            "Use --no-build-index to skip it; the per-report manifests are still "
            "written, so the index can be regenerated later with "
            "'neuralreport index'."
        ),
    )


def _cli_infra_overrides(args: argparse.Namespace) -> dict[str, tp.Any]:
    """Collect the ``[infra]`` keys explicitly set on the CLI (empty when none).

    Shared by ``--dry-run`` (to preview the resolved compute plan) and the real
    sequential run, so the two never drift.  ``cluster`` defaults from the
    environment (see ``_add_validate_arguments``); the rest are ``None`` unless
    passed.  The site partition / QOS / account defaults are deliberately *not*
    applied here: they are a per-job fallback (CPU vs GPU, see
    :func:`neuralreport._placement.site_slurm_defaults`), not a run-wide override.
    """
    infra: dict[str, tp.Any] = {}
    if args.cluster is not None:
        infra["cluster"] = args.cluster
    if args.slurm_partition is not None:
        infra["slurm_partition"] = args.slurm_partition
    if args.slurm_qos is not None:
        infra["slurm_qos"] = args.slurm_qos
    if args.slurm_account is not None:
        infra["slurm_account"] = args.slurm_account
    if args.slurm_gpu_partition is not None:
        infra["slurm_gpu_partition"] = args.slurm_gpu_partition
    if args.slurm_gpu_qos is not None:
        infra["slurm_gpu_qos"] = args.slurm_gpu_qos
    if args.slurm_time_min is not None:
        infra["timeout_min"] = args.slurm_time_min
    if args.slurm_gpus_per_node is not None:
        infra["gpus_per_node"] = args.slurm_gpus_per_node
    if args.slurm_constraint is not None:
        infra["slurm_constraint"] = args.slurm_constraint
    if args.mode is not None:
        infra["mode"] = args.mode
    return infra


def _print_study_dry_run(
    name: str,
    preloaded: tp.Any,
    args: argparse.Namespace,
    output_dir: str,
    cli_infra: dict[str, tp.Any],
) -> None:
    """Print the fast, events-free plan preview for one study.

    Resolves the study class, the effective tier / query / infra, and the
    output paths purely from metadata -- it never builds events, so it does not
    trigger the per-clip moviepy/soundfile probe that makes video/audio studies
    slow.  For ``--config`` jobs the loaded config gives the exact tier/infra;
    for auto-routed jobs the router's default tier overlay (``light``/``full``
    on SLURM) is shown, and the concrete science route (device/task/decoding
    head) is resolved at run time -- so it is only shown here when a routed
    ``configs/<slug>.toml`` already exists on disk from a prior run.
    """
    from .._snapshots import report_filename
    from ..config import _and_queries, _resolve_study_class, resolve_tier
    from ..report import _fmri_projection_slug
    from ..router.build import _ROUTER_DEFAULT_TIER, _default_tiers
    from ..runner import _snapshot_key

    slug = name.lower()
    print(f"# ===================== {name} =====================")

    # 1. Does the name resolve to a registered study class?
    try:
        _resolve_study_class(name)
        print("  study class:  OK")
    except Exception as exc:  # noqa: BLE001 - surface the resolution error inline
        print(f"  study class:  UNKNOWN -- {exc}")

    # 2. Effective tier + tier overlay (query / infra), without building events.
    study_infra: dict[str, tp.Any] = {}
    tier_query: str | None = None
    tier_infra: dict[str, tp.Any] = {}
    if preloaded is not None:
        study_infra = dict(getattr(preloaded, "infra", None) or {})
        effective_tier = args.tier or getattr(preloaded, "default_tier", None)
        try:
            overlay = resolve_tier(preloaded, args.tier)
            tier_query = overlay.query
            tier_infra = dict(overlay.infra or {})
        except ValueError as exc:
            print(f"  tier:         ERROR -- {exc}")
            effective_tier = None
    else:
        effective_tier = args.tier or _ROUTER_DEFAULT_TIER
        tiers = _default_tiers(3)  # router default light_n_subjects (may cap at run time)
        default_overlay = tiers.get(effective_tier) if effective_tier else None
        if effective_tier and default_overlay is None:
            print(
                f"  tier:         {effective_tier!r} not a router default "
                f"(known: {', '.join(sorted(tiers))})"
            )
        elif default_overlay is not None:
            tier_query = default_overlay.get("query")
            tier_infra = dict(default_overlay.get("infra") or {})

    if effective_tier:
        suffix = f" (query: {tier_query})" if tier_query else ""
        print(f"  tier:         {effective_tier}{suffix}")
    else:
        print("  tier:         (base config, no tier overlay)")

    # 3. Effective query = base (--query) AND tier query.
    effective_query = _and_queries(args.query, tier_query)
    print(f"  query:        {effective_query or '(all timelines)'}")

    # 4. Effective infra: study-level < tier overlay < CLI (mirrors validate_study).
    effective_infra = {**study_infra, **tier_infra, **cli_infra}
    if effective_infra:
        keys = (
            "cluster",
            "slurm_partition",
            "slurm_qos",
            "slurm_account",
            "slurm_gpu_partition",
            "slurm_gpu_qos",
            "gpus_per_node",
            "slurm_constraint",
            "mem_gb",
            "timeout_min",
            "cpus_per_task",
            "mode",
        )
        parts = [f"{k}={effective_infra[k]}" for k in keys if k in effective_infra]
        extra = [f"{k}={v}" for k, v in effective_infra.items() if k not in keys]
        print(f"  infra:        {' '.join(parts + extra) or '(defaults)'}")
        from .. import _placement

        cluster = effective_infra.get("cluster")
        if cluster == "auto" and _placement._resolve_cluster(cluster) == "processpool":
            print(
                "  placement:    no SLURM here; auto runs locally "
                "(CPU work on a process pool, GPU work one job at a time)"
            )
        elif cluster in ("slurm", "auto"):
            # The placement each kind of job will get (explicit config / tier / CLI
            # values over the per-job site defaults; GPU-only values for GPU jobs).
            for label, gpu in (("cpu jobs", False), ("gpu jobs", True)):
                placement = _placement.resolve_slurm_placement(effective_infra, gpu=gpu)
                shown = " ".join(f"{k}={v}" for k, v in placement.items())
                print(f"  {label}:     {shown or '(SLURM cluster defaults)'}")
    else:
        print("  infra:        (local, in-process; no [infra] set)")

    # 5. Output paths.  Each run writes its own snapshot, stamped with the UTC
    # instant it starts, so the exact filename only exists once it does.
    projection_slug = _fmri_projection_slug(preloaded) if preloaded is not None else None
    if preloaded is not None and preloaded.tasks:
        from ..config import _merge_task_config

        if args.task is not None and args.task not in preloaded.tasks:
            available = ", ".join(sorted(preloaded.tasks))
            raise ValueError(
                f"Task {args.task!r} not found in validation config for {name!r}. Available tasks: {available}"
            )
        selected_tasks = (
            {args.task: preloaded.tasks[args.task]}
            if args.task is not None
            else preloaded.tasks
        )
        projections = {
            name: _fmri_projection_slug(_merge_task_config(preloaded, task))
            for name, task in selected_tasks.items()
        }
        print(f"  task projections: {projections}")
        reports = [
            report_filename(
                _snapshot_key(slug, name, effective_tier, projection), "<stamp>"
            )
            for name, projection in projections.items()
        ]
    elif preloaded is not None:
        print(f"  projection:   {projection_slug or '(unprojected/non-fMRI)'}")
        reports = [
            report_filename(
                _snapshot_key(slug, tier=effective_tier, projection=projection_slug),
                "<stamp>",
            )
        ]
    else:
        selection = args.projection or args.mesh
        print(f"  projection:   {selection or '(determined during routing)'}")
        reports = [report_filename("<resolved-key>", "<stamp>")]
    for report in reports:
        print(
            f"  report:       {Path(output_dir) / slug / report}  (<stamp>: this run's UTC time)"
        )
    config_path = Path(output_dir) / "configs" / f"{slug}.toml"
    if config_path.exists():
        print(f"  config:       {config_path}")
        print("  routed TOML (from a prior run):")
        try:
            body = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"    <unreadable: {exc}>")
        else:
            for line in body.splitlines():
                print(f"    {line}")
    else:
        print(
            f"  config:       {config_path} "
            "(not yet materialized -- route resolved at run time)"
        )


def _run_validate(args: argparse.Namespace) -> None:
    # Resolve the jobs to run.  Two sources, in precedence order:
    #   --config FILE...  -> run those standalone TOMLs directly (no routing)
    #   study names       -> auto-routed
    # Each job is a (study_name, preloaded_validation_or_None) pair.
    config_paths = list(args.config or [])
    if config_paths and args.projection is not None:
        raise SystemExit(
            "error: --projection is for auto-routing; do not combine with --config"
        )
    if args.projection is not None and args.mesh is not None:
        selected_mesh = "fsaverage5" if args.projection == "fs5" else args.projection
        if selected_mesh != args.mesh:
            raise SystemExit("error: conflicting --projection and --mesh selections")
    if config_paths and args.jobs > 1:
        raise SystemExit(
            "error: --config cannot be combined with --jobs > 1 "
            "(run standalone configs sequentially)"
        )
    if config_paths:
        if args.study:
            raise SystemExit("error: --config cannot be combined with study names")
        job_specs: list[tuple[str, tp.Any]] = [
            load_validation_file(path) for path in config_paths
        ]
        names = [name for name, _ in job_specs]
    else:
        names = _canonicalize_study_names(list(args.study))
        if not names:
            raise SystemExit("error: provide one or more study names, or --config")
        job_specs = [(name, None) for name in names]

    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    # Task targeting only makes sense for a single multi-task study.
    if args.task is not None and len(names) > 1:
        raise SystemExit(
            "error: --task is only valid when running a single study "
            "(got multiple studies)"
        )

    receipt_path: Path | None = args._batch_receipt
    if receipt_path is not None and (args.jobs != 1 or len(names) != 1):
        raise SystemExit("Internal validation receipts require one study per subprocess")
    resolved_output_dir = str(Path(args.output_dir).expanduser())

    infra: dict[str, tp.Any] | None = _cli_infra_overrides(args) or None

    # --dry-run: fast, events-free plan preview (no media probe) + exit.  For
    # each study it resolves the class, the effective tier/query/infra, and the
    # output paths from metadata only -- it never builds a one-subject slice, so
    # video/audio studies no longer stall on per-clip moviepy/soundfile probes.
    # A routed configs/<slug>.toml from a prior run is echoed verbatim; the
    # concrete science route is otherwise resolved at run time (not here).  In
    # --jobs>1 mode the exact per-study subprocess command is also printed.
    if args.dry_run:
        cli_infra = infra or {}
        print(f"output-dir: {resolved_output_dir}")
        print(f"jobs:       {args.jobs}")
        if args.jobs > 1 and not config_paths:
            base_flags = _child_validate_flags(args, resolved_output_dir)
            for name in names:
                cmd = [
                    sys.executable,
                    "-m",
                    "neuralreport",
                    "validate",
                    name,
                    *base_flags,
                ]
                print("  " + " ".join(cmd))
        print(f"{len(names)} studies:")
        for name, preloaded in job_specs:
            _print_study_dry_run(name, preloaded, args, resolved_output_dir, cli_infra)
        return

    # Parallel batch: fan studies out as concurrent subprocesses (config +
    # --jobs>1 was already rejected up front).
    if args.jobs > 1:
        log_dir = (
            Path(args.log_dir).expanduser()
            if args.log_dir
            else Path(resolved_output_dir) / "logs"
        )
        _run_validate_parallel(names, args, resolved_output_dir, log_dir)
        return

    # File logging is on by default: capture the whole batch (warnings + errors)
    # to <output-dir>/logs/validate-<timestamp>.log.
    log_path, log_handler = _setup_run_logging(
        args.output_dir, args.log_file, enabled=not args.no_log_file
    )

    # Run sequentially (foreground) with a progress bar over the studies.
    # Keep going on failure so one bad study does not abort the whole batch;
    # collect failures and report them at the end.
    failures: list[tuple[str, str]] = []
    succeeded: list[str] = []
    summary_path: Path | None = None
    try:
        bar = tqdm(job_specs, desc="validating", unit="study")
        for name, preloaded in bar:
            bar.set_postfix_str(name)
            try:
                validation = preloaded
                # Default behaviour: auto-route the study (which also dumps the
                # generated TOML next to the report).  --config preloads a
                # config already, so validation is only None here for
                # positionally-named studies.  Time routing (Stage 0) here so it
                # can be folded into the report's phase breakdown as "routing";
                # ``None`` for a preloaded --config (no routing happened).
                route_seconds: float | None = None
                if validation is None:
                    route_start = time.perf_counter()
                    validation = route_study(
                        name,
                        output_dir=args.output_dir,
                        study_folder=args.study_folder,
                        cache_dir=args.cache_dir,
                        query=args.query,
                        infra=infra,
                        mesh=args.mesh,
                        fmri_projection=args.projection,
                        embedding=args.embedding,
                        speech_encoding=args.speech_encoding,
                        route_all=args.all_event_types,
                    )
                    route_seconds = time.perf_counter() - route_start
                # CLI override: force the functional-network atlas for the
                # network-breakdown figure.  Only meaningful for fMRI studies
                # (which carry an fmri_meta); a no-op otherwise.
                if (
                    args.network_atlas is not None
                    and getattr(validation, "fmri_meta", None) is not None
                ):
                    validation.fmri_meta.network_atlas = args.network_atlas
                outputs: list[Path] = []
                receipt_args: dict[str, tp.Any] = (
                    {"report_outputs": outputs, "_invocation_id": receipt_path.stem}
                    if receipt_path is not None
                    else {}
                )
                validate_study(
                    name=name,
                    study_folder=args.study_folder,
                    output_dir=args.output_dir,
                    cache_dir=args.cache_dir,
                    query=args.query,
                    infra=infra,
                    task=args.task,
                    tier=args.tier,
                    validation=validation,
                    route_seconds=route_seconds,
                    tabbed_report=args.all_event_types and preloaded is None,
                    **receipt_args,
                )
                if receipt_path is not None:
                    _write_study_receipt(
                        receipt_path, name, validation, args.task, args.tier, outputs
                    )
                succeeded.append(name)
            except Exception as e:  # noqa: BLE001 - batch must survive one bad study
                logger.error("validation failed for %s: %s", name, e, exc_info=True)
                failures.append((name, str(e)))

        # Regenerate the index landing page once for the whole batch so it always
        # reflects the reports in the output dir (on by default; --no-build-index
        # skips it).  Building once here rather than per-study avoids redundant
        # rebuilds.  Never let an index failure fail the validation batch.
        if args.build_index:
            try:
                from ..index import build_index

                build_index(args.output_dir, args.cache_dir)
            except Exception as exc:  # noqa: BLE001 - index is best-effort
                logger.warning("Index generation failed: %s", exc)

        if receipt_path is None:
            summary_path = _write_run_summary(
                args.output_dir, succeeded=succeeded, failures=failures, log_path=log_path
            )
    finally:
        if log_handler is not None:
            logging.getLogger().removeHandler(log_handler)
            log_handler.close()

    print(f"\nValidation summary: {len(succeeded)}/{len(names)} succeeded.")
    if log_path is not None:
        print(f"Run log: {log_path}")
    if summary_path is not None:
        print(f"Summary: {summary_path}")
    if failures:
        print(f"{len(failures)} failed:")
        for name, err in failures:
            print(f"  {name}: {err}")
        raise SystemExit(1)


def _add_index_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help=(
            "Directory holding the generated reports; index.html is written "
            "here. Defaults to the NEURALREPORT_OUTPUT_DIR environment variable "
            "when set."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Colocated cache root (skipped when scanning for reports). Defaults "
            "to the NEURALREPORT_CACHE_DIR environment variable when set, "
            "otherwise to <output-dir>/.cache."
        ),
    )
    parser.add_argument(
        "--prune-overview",
        action="store_true",
        help=(
            "After rebuilding, remove unreferenced generated overview figures "
            "older than 24 hours. Only use with other writers, servers and "
            "exporters for this output directory stopped."
        ),
    )


def _run_index(args: argparse.Namespace) -> None:
    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    from ..index import build_index

    path = build_index(
        args.output_dir, args.cache_dir, prune_overview=args.prune_overview
    )
    print(f"Index written to {path}")


def _add_treeshake_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help=(
            "Directory holding the generated reports (their manifests define "
            "what the cache must keep). Defaults to the NEURALREPORT_OUTPUT_DIR "
            "environment variable when set."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Colocated cache root to analyze. Defaults to the "
            "NEURALREPORT_CACHE_DIR environment variable when set, otherwise to "
            "<output-dir>/.cache."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help=(
            "Emit the machine-readable report as JSON instead of a table. When "
            "combined with --execute, the JSON gains a 'quarantined' key listing "
            "the moves performed (stdout stays pure JSON)."
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Move (never hard-delete) orphaned per-subject branches and "
            "superseded report snapshots into a quarantine folder under the "
            "cache root (default: dry run). Only "
            "branches neuralreport recorded as its own (cache_deps.owned in the "
            "per-report records) are ever moved, and dropped from that record "
            "once moved; study dirs and other projects' caches never are. "
            "Cache-branch moves also require --writers-stopped."
        ),
    )
    parser.add_argument(
        "--writers-stopped",
        action="store_true",
        help=(
            "Affirm that all writers sharing this cache are stopped and remain "
            "stopped for the entire quarantine operation. Required for cache-branch "
            "moves with --execute; this is offline maintenance, not atomic writer exclusion."
        ),
    )
    parser.add_argument(
        "--quarantine-dir",
        default=None,
        help=(
            "Where to move candidates. Defaults to "
            "<cache-dir>/_quarantined. Only used with --execute."
        ),
    )


def _run_treeshake(args: argparse.Namespace) -> None:
    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    from .._utils import ReportRecordError, resolve_cache_dir
    from ..treeshake import (
        apply_quarantine,
        plan_quarantine,
        quarantine_root_for,
        quarantine_to_dict,
        render_quarantine_plan,
        render_treeshake_report,
        report_to_dict,
        run_treeshake,
    )

    try:
        report = run_treeshake(output_dir=args.output_dir, cache_dir=args.cache_dir)
    except ReportRecordError as error:
        raise SystemExit(f"error: {error}") from error

    applied = None
    if args.execute:
        cache_dir = resolve_cache_dir(args.output_dir, args.cache_dir)
        try:
            quarantine_dir = quarantine_root_for(cache_dir, args.quarantine_dir)
            moves = plan_quarantine(report, cache_dir, quarantine_dir)
            applied = apply_quarantine(
                moves,
                cache_dir,
                output_dir=args.output_dir,
                quarantine_dir=quarantine_dir,
                writers_stopped=args.writers_stopped,
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(f"error: {error}") from error

    if args.as_json:
        payload = report_to_dict(report)
        if applied is not None:
            payload["quarantined"] = quarantine_to_dict(applied)
        print(json.dumps(payload, indent=2))
    else:
        print(render_treeshake_report(report))
        if applied is not None:
            print()
            print(render_quarantine_plan(applied, applied=True))


def _add_publish_arguments(parser: argparse.ArgumentParser) -> None:
    from ..publish import DESTINATION_ENV

    parser.epilog = (
        "The local hash memo (~/.cache/neuralreport/publish-hashes.json, or "
        "NEURALREPORT_PUBLISH_HASH_CACHE) only speeds hashing. Destination "
        "publish-state.json records uploaded hashes/sizes for incremental "
        "publishing and pruning; neither is analysis data. "
        "Source checkout guide: PUBLISHING.md."
    )
    parser.add_argument(
        "--to",
        default=os.environ.get(DESTINATION_ENV),
        dest="to",
        help=(
            "Destination URI: file:///dir, s3://bucket/prefix[?profile=NAME], "
            "or a plugged-in scheme. A {stamp} in it "
            "expands to the UTC publish time. Defaults to the "
            f"{DESTINATION_ENV} environment variable."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help="Report output dir to publish. Defaults to NEURALREPORT_OUTPUT_DIR.",
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Default analysis cache for referenced report figures/events; "
            "download/model caches are not collected. Defaults to "
            "NEURALREPORT_CACHE_DIR, otherwise <output-dir>/.cache."
        ),
    )
    parser.add_argument(
        "--resource-root",
        action="append",
        metavar="ROOT_ID=PATH",
        help=(
            "Bind a recorded cache_deps.cache_root ID (16 lowercase hex) to an "
            "additional or relocated analysis cache (repeatable). Supplements "
            "or overrides that ID, not the default computation cache."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Show what would be uploaded or pruned. The index is rendered in "
            "memory; nothing is written (output dir, destination or hash memo)."
        ),
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "Delete objects a previous publish wrote that the current reports no "
            "longer need (objects publish did not write are never touched)."
        ),
    )
    parser.add_argument(
        "--no-build-index",
        action="store_true",
        dest="no_build_index",
        help=(
            "Publish the output dir's existing index.html instead of rendering "
            "it; its report links must all be in the publication."
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="Parallel hashing/upload workers (default 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help=(
            "Files per upload batch; progress is saved after each, so an "
            "interrupted publish resumes (default 2000)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the publish summary as JSON.",
    )


def _run_publish(args: argparse.Namespace) -> None:
    from ..publish import DESTINATION_ENV, publish, render_result

    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    if not args.to:
        raise SystemExit(f"error: --to is required (or set {DESTINATION_ENV})")
    try:
        resource_roots = _resource_roots.parse_resource_roots(args.resource_root)
        result = publish(
            args.output_dir,
            args.to,
            args.cache_dir,
            resource_roots=resource_roots,
            dry_run=args.dry_run,
            prune=args.prune,
            build_index=not args.no_build_index,
            jobs=args.jobs,
            batch_size=args.batch_size,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: publish failed: {exc}") from exc
    if args.as_json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(render_result(result))


def _run_combine(args: argparse.Namespace) -> None:
    from ..combine import combine_reports

    path = combine_reports(
        args.reports, args.output, served_root=args.served_root, cache_dir=args.cache_dir
    )
    print(f"Tabbed report: {path}")
    print("Reused existing task reports and figures; no extraction or model fitting.")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if argv is None:
        argv = sys.argv[1:]
    # Bare ``neuralreport`` (no arguments) defaults to ``serve`` so the common
    # "just show me the reports" invocation works without typing the
    # subcommand.  Any explicit args still route as below.
    if not argv:
        argv = ["serve"]
    # Implicit ``validate``: when the first token is not a known subcommand (or a
    # help flag), treat the whole invocation as a validate run so the everyday
    # form ``neuralreport <study> [--tier ...]`` and ``neuralreport --config
    # FILE`` work without the ``validate`` word.  ``neuralreport index ...``,
    # ``neuralreport serve ...`` and the explicit ``neuralreport validate ...``
    # keep working (every registered subcommand must be listed here).
    known_subcommands = {
        "validate",
        "index",
        "serve",
        "treeshake",
        "export",
        "publish",
        "combine",
    }
    if argv and argv[0] not in known_subcommands and argv[0] not in ("-h", "--help"):
        argv = ["validate", *argv]

    parser = argparse.ArgumentParser(prog="neuralreport")
    subs = parser.add_subparsers(dest="command", required=True)

    p_validate = subs.add_parser(
        "validate",
        help="Run study validation and generate an HTML report.",
    )
    _add_validate_arguments(p_validate)
    p_validate.set_defaults(func=_run_validate)

    p_index = subs.add_parser(
        "index",
        help="(Re)generate the index.html landing page from cached manifests.",
    )
    _add_index_arguments(p_index)
    p_index.set_defaults(func=_run_index)

    p_serve = subs.add_parser(
        "serve",
        help="Launch an HTTP server for the report output directory.",
    )
    _add_serve_arguments(p_serve)
    p_serve.set_defaults(func=_run_serve)

    p_treeshake = subs.add_parser(
        "treeshake",
        help=(
            "Analyze stale owned cache branches no report references, plus "
            "report snapshots a newer run replaced; dry-run by default, "
            "--execute quarantines (never hard-deletes) them."
        ),
    )
    _add_treeshake_arguments(p_treeshake)
    p_treeshake.set_defaults(func=_run_treeshake)

    p_export = subs.add_parser(
        "export",
        help=(
            "Rebuild index.html (on by default) then determine every file "
            "needed to serve the reports (report HTML, figures, events "
            "parquet) with sizes (no copying)."
        ),
    )
    _export.add_arguments(p_export)
    p_export.set_defaults(func=_export.run)

    p_publish = subs.add_parser(
        "publish",
        help=(
            "Rebuild index.html, then upload the new/changed files the latest "
            "reports need to a file://, s3:// or plugged-in destination "
            "(index.html last)."
        ),
    )
    _add_publish_arguments(p_publish)
    p_publish.set_defaults(func=_run_publish)

    p_combine = subs.add_parser(
        "combine",
        help="Combine existing same-snapshot task reports into tabs; never extract or fit.",
    )
    p_combine.add_argument(
        "reports",
        nargs="+",
        help="Existing per-task report HTML files, with summary sidecars.",
    )
    p_combine.add_argument(
        "--output",
        required=True,
        help="Combined <study>/*_validation.html under the served root (indexed/exportable).",
    )
    p_combine.add_argument(
        "--served-root",
        help="Root serving reports and caches; defaults to the study folder’s parent.",
    )
    p_combine.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help="Explicit external cache behind _cache/ URLs; defaults to NEURALREPORT_CACHE_DIR.",
    )
    p_combine.set_defaults(func=_run_combine)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
