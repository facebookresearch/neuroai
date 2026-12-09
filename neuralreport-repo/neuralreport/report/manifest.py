# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Index fields of the per-report record (preview metadata + cache graph)."""

from __future__ import annotations

import logging
import typing as tp
from pathlib import Path

from .._snapshots import parse_report_stem
from ..config import StudyValidation, _task_label
from ..figures import (
    SECTION_CONNECTIVITY,
    SECTION_DECODING,
    SECTION_ENCODING,
    SECTION_EVOKED,
    SPATIAL_FILE,
)
from ._common import _figure_section_url, _is_fmri, _modality_label

if tp.TYPE_CHECKING:
    from neuralset.events import study

logger = logging.getLogger(__name__)


def _figure_file_url(
    report_figures: tp.Any | None,
    section: str,
    output_dir: Path,
    candidates: tuple[str, ...],
    served_root: Path | None = None,
) -> tuple[str | None, str | None]:
    """Resolve *section* and return ``(relative_url, filename)`` for the first
    of *candidates* present in the cached section directory, else ``(None, None)``.

    Re-resolving a section is a cache hit (the report already rendered it), so
    this is cheap to call when assembling the record's index fields.
    """
    try:
        dir_path, base_url = _figure_section_url(
            report_figures, section, output_dir, served_root
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not resolve figure section %r: %s", section, exc)
        return None, None
    if dir_path is None or base_url is None:
        return None, None
    for fname in candidates:
        if (dir_path / fname).is_file():
            return f"{base_url}/{fname}", fname
    return None, None


def _index_record(
    study_cls: type[study.Study],
    validation: StudyValidation,
    report_path: Path,
    cache_path: Path | None,
    report_figures: tp.Any | None,
    tier: str | None = None,
    tier_description: str | None = None,
    tier_query: str | None = None,
    served_root: Path | None = None,
) -> dict[str, tp.Any]:
    """The index fields of the report's record (``<stem>.summary.json``).

    Returns ``{"index": {...}, "cache_deps": {...}}``, which the runner merges
    into the per-report record it writes next to the HTML (see
    :func:`neuralreport.runner._run_single_task`).  ``index`` holds the report's
    study, device and task labels, the output-dir-relative report path, its
    snapshot key, the resolved figure URLs, a device/task-selected *primary*
    figure used as the landing-page preview, and the tier.  ``cache_deps`` is the dependency graph
    (``top_level`` / ``branches``) plus ``owned``: the items this run computed
    in the branches it references, which the runner merges with the previous
    record's (see :func:`neuralreport.cache_graph.merge_owned`).  Best-effort:
    any failure is logged and an empty dict returned, so a record problem never
    fails report generation.

    ``report_figures`` may be ``None`` (e.g. events failed to load, so no
    figures were built) -- the index fields are still returned, just with no
    figures/primary preview, so the report doesn't silently vanish from the
    index as an unlisted orphan.  Every ``report_figures`` use below already
    tolerates ``None`` (see :func:`_figure_section_url`).
    """
    try:
        import os

        # ``output_dir`` here is the report's own dir (the URL base for the
        # recorded figure URLs); ``served_root`` is where ``.cache`` +
        # ``index.html`` live -- the parent of the report's ``<slug>/`` folder,
        # so callers pass it; it falls back to the report dir when they cannot.
        output_dir = report_path.parent
        served_root = Path(served_root) if served_root is not None else output_dir
        fmri = _is_fmri(validation)

        # section -> ordered candidate filenames to record in the manifest.
        # The QC drop grid is deliberately excluded: it is a quality-control
        # figure (and ``_drop_grid_files`` always returns one), never a headline
        # result, so it must not be an index preview.
        section_files: dict[str, tuple[str, ...]] = {
            SECTION_DECODING: ("decoding.html", "decoding.svg"),
            SECTION_ENCODING: ("grand_average.html", "grand_average.svg"),
            SECTION_EVOKED: ("grand_average.svg",),
            SECTION_CONNECTIVITY: (
                "confusion.svg",
                "regression.svg",
                "grand_average.svg",
            ),
        }
        figures: dict[str, str] = {}
        for section, candidates in section_files.items():
            url, _ = _figure_file_url(
                report_figures, section, output_dir, candidates, served_root
            )
            if url is not None:
                figures[section] = url

        # Grand-average spatial scores the index averages across a cell's
        # studies.  Not a figure: only the index reads it, so exports skip it.
        spatial_url, _ = _figure_file_url(
            report_figures, SECTION_ENCODING, output_dir, (SPATIAL_FILE,), served_root
        )

        # Primary figure: the headline result that best fits the study type.
        primary_url: str | None = None
        primary_kind: str | None = None
        conn = validation.connectivity
        if not validation.event_type and conn is not None and conn.target_type:
            # Connectivity prediction: confusion (categorical) / scatter (continuous).
            fname = (
                "confusion.svg" if conn.target_type == "categorical" else "regression.svg"
            )
            primary_url, _ = _figure_file_url(
                report_figures, SECTION_CONNECTIVITY, output_dir, (fname,), served_root
            )
            primary_kind = "image" if primary_url else None
        elif fmri:
            # fMRI event-locked: interactive encoding brain surface.
            primary_url, _ = _figure_file_url(
                report_figures,
                SECTION_ENCODING,
                output_dir,
                ("grand_average.html",),
                served_root,
            )
            if primary_url:
                primary_kind = "html"
        else:
            # Electrophysiology event-locked: interactive decoding time-course
            # (static SVG fallback), then encoding topomap, then evoked grand
            # average.  (The QC drop grid is never a headline preview.)
            for section, candidates in (
                (SECTION_DECODING, ("decoding.html", "decoding.svg")),
                (SECTION_ENCODING, ("grand_average.svg",)),
                (SECTION_EVOKED, ("grand_average.svg",)),
            ):
                primary_url, _ = _figure_file_url(
                    report_figures, section, output_dir, candidates, served_root
                )
                if primary_url:
                    primary_kind = "html" if primary_url.endswith(".html") else "image"
                    break

        # Fallback: any resolved figure, so a cell always has a preview if one
        # exists.
        if primary_url is None and figures:
            _section, url = next(iter(figures.items()))
            primary_url = url
            primary_kind = "html" if url.endswith(".html") else "image"

        # Forward dependency graph: the concrete cache artifacts this report was
        # built from (study/chain folder, per-subject scatter branches, figure
        # sections, parquet loader), recorded by observing every exca CacheDict
        # folder the build touched (see :func:`cache_graph.record_cache_usage`,
        # opened around the build in ``runner._run_single_task``).  This runs at
        # the tail of ``generate_report`` -- after figures rendered and still
        # inside that scope -- so the snapshot is complete.  The tree-shaker
        # trusts this over name heuristics.  ``cache_root`` scopes the record's
        # cache-relative paths to this cache; ``owned[cache_root]``: the items
        # this run computed per step folder of the branches it references (the
        # runner carries the previous record's forward).  ``complete`` is
        # cleared when the snapshot failed (the runner also clears it when the
        # branch lookup failed), so the tree-shaker never trusts a partial
        # graph.  Best-effort.
        cache_deps: dict[str, tp.Any] = {"top_level": [], "branches": [], "owned": {}}
        if cache_path is not None:
            from .. import cache_graph

            root = cache_graph.cache_root_id(cache_path)
            cache_deps["cache_root"] = root
            cache_deps["complete"] = True
            try:
                cache_deps.update(cache_graph.snapshot_dependencies(cache_path))
            except Exception as exc:  # pragma: no cover - graph is best-effort
                cache_deps["complete"] = False
                logger.warning("Could not snapshot cache dependency graph: %s", exc)
            try:
                refs = set(cache_deps["branches"])
                claimed = cache_graph.claim_written_branches(cache_path)
                cache_deps["owned"] = {
                    root: {
                        b: {step: sorted(items) for step, items in steps.items()}
                        for b, steps in claimed.items()
                        if b in refs
                    }
                }
            except Exception as exc:  # pragma: no cover - record is best-effort
                logger.warning("Could not record owned cache branches: %s", exc)

        index = {
            "study": study_cls.__name__,
            "task": _task_label(validation),
            "device": _modality_label(study_cls, validation),
            # Output-dir-relative so the index (at the served root) can locate
            # the HTML in the study's ``<slug>/`` folder.
            "report": Path(os.path.relpath(report_path, served_root)).as_posix(),
            # The study/task/tier this run is a snapshot of, so a reader that
            # has the record but not its filename can still tell which reports
            # supersede each other (see :mod:`neuralreport._snapshots`).
            "snapshot_key": parse_report_stem(report_path.stem)[0],
            "figures": figures,
            "primary": primary_url,
            "primary_kind": primary_kind,
            "spatial": spatial_url,
            "tier": tier,
            "tier_description": tier_description,
            "tier_query": tier_query,
        }
        return {"index": index, "cache_deps": cache_deps}
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not build the report record's index fields: %s", exc)
        return {}
