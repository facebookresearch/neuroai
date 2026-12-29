# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate the ``index.html`` landing page that ties the per-study reports together.

The runner writes one JSON record per report next to its HTML
(``<output>/<slug>/<stem>.summary.json``; see
:func:`neuralreport.runner._run_single_task`), whose ``index`` block holds the
landing-page fields.  This module reads those records back and renders ``index.html`` in the output dir (its interactive JS
served as ES modules from a colocated ``_static/`` dir): an interactive
**device x task matrix** and a **collapsible index of all reports** grouped by
device.  A clicked cell opens a modal whose Overview tab plots every study's
decoding time course and the cell's spatial scores averaged across studies
(:mod:`neuralreport._overview`), and whose Studies tab embeds each study's cached
preview figure plus an "Open full report" link.

The averaged spatial maps are the only figures the index draws itself, into
``<output>/_overview/``; everything else links to (and embeds) the figures exca
already cached and the report HTML files already written, using validated URLs
relative to the directory containing ``index.html``.
"""

import json
import logging
import math
import os
import posixpath
import re
import typing as tp
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

from jinja2.utils import htmlsafe_json_dumps

from . import _overview, _resource_roots, cache_graph, cache_urls
from ._analysis.metrics import metric_identity
from ._assets import (
    ALPINE_CDN,
    STATIC_DIR_NAME,
    favicon_links,
    neuralreport_icon_uri,
    read_static,
    write_static_bundle,
)
from ._output import open_existing_directory, read_text_at, stage_text_at, write_text_at
from ._snapshots import REPORT_SUFFIX, SnapshotSelection, split_snapshots
from ._utils import (
    INDEX_MANIFEST_NAME,
    contained_path,
    format_utc_stamp,
    metric_label,
    resolve_cache_dir,
    writes_shared_outputs,
)
from .template import _STYLE, fragment_template, verdict_label
from .verdict import _VERDICT_SEVERITY

logger = logging.getLogger(__name__)

# Row order for the matrix (recording devices).  Every canonical device is
# always rendered as a row (even with no reports yet) so the grid is visually
# complete; any device present in the reports but not in this list is appended
# afterwards in sorted order.
DEVICE_ORDER = ["MEG", "EEG", "iEEG", "fNIRS", "EMG", "fMRI"]

# Canonical event-type task columns, always rendered in this order at the left
# of the matrix (even when empty).  Each is a neuralset event ``type`` (the
# value ``config._task_label`` reads off ``validation.event_type``): "Stimulus"
# for cued contrasts, "Action" for participant-performed / self-paced motor
# contrasts.
_EVENT_TASKS = ["Image", "Word", "Audio", "Video", "Stimulus", "Action"]

# Task labels folded into another canonical column rather than getting their
# own: read "Text" / "Sentence" units are the same language task as "Word" at a
# coarser grain (the router retypes Text to Sentence), so they share the "Word"
# matrix column instead of splitting reports for one task across columns.
_TASK_ALIASES: dict[str, str] = {"Sentence": "Word", "Text": "Word"}


def _normalize_task(task: str) -> str:
    """Fold a raw record ``task`` value onto its canonical column label.

    A recording modality (e.g. ``"Eeg"``) maps to ``"Other"``: the modality
    names the row, not a task column.
    """
    from .config import _is_recording_type

    if _is_recording_type(task):
        return "Other"
    return _TASK_ALIASES.get(task, task)


# Connectivity / catch-all task columns come after the event-type columns, in
# this fixed order, and are likewise always rendered.
_TRAILING_TASKS = ["Classification", "Regression", "Connectivity", "Other"]

# Tier ranking, best first: a study validated at several tiers is represented in
# the matrix by its best tier, and its modal card's tier toggle opens there.
# "full" covers every subject, "light" a fast subset, "controls" only the
# negative-control checks -- so a "full" verdict supersedes the others.  Tiers
# outside this list sort after it (alphabetically), untiered reports last.
_TIER_RANK = ["full", "light", "controls"]

# Tiers that are a variant of another tier rather than a category of their own.
# "controls" is a light run narrowed to a study's control recordings, so it
# belongs under Light in the header switch instead of adding a third category
# for the one study that has it.  A study's card toggle still labels the report
# by its own tier, so the variant stays reachable and distinguishable.
_TIER_FAMILY = {"controls": "light"}


def _tier_key(tier: str | None) -> str:
    """Canonical lookup form of a tier name.

    Tier *resolution* is case-insensitive (see :func:`config.resolve_tier`), but
    the runner records the spelling the caller passed, so ``--tier LIGHT``
    reaches a manifest as ``"LIGHT"``.  Ranking and family lookup fold every
    spelling onto one key, so such a report still sorts with -- and filters
    under -- the tier it actually ran.
    """
    return (tier or "").strip().lower()


def _tier_family(tier: str | None) -> str | None:
    """The header-switch category *tier* belongs to (itself, by default)."""
    key = _tier_key(tier)
    if not key:
        return tier
    return _TIER_FAMILY.get(key, key)


@dataclass
class Entry:
    """One generated report (a single (device, task) cell member)."""

    study: str
    task: str
    device: str
    report: str
    primary: str | None = None
    primary_kind: str | None = None
    figures: dict = field(default_factory=dict)
    verdict: str | None = None
    tier: str | None = None
    tier_description: str | None = None
    task_name: str | None = None
    projection: str | None = None
    #: When this snapshot was rendered, ``YYYY-MM-DD HH:MM UTC`` for display
    #: (empty when the record predates ``generated_at``).
    generated: str = ""
    #: Across-subject decoding time course and metric metadata.
    decoding: dict | None = None
    #: Report-relative URL of the encoding section's spatial scores.
    spatial: str | None = None
    encoding_scorer: str | None = None
    resource_root_id: str | None = None
    resource_namespaces: frozenset[str] = frozenset()


def _finite_number(value: int | float | None) -> int | float | None:
    """Use a JSON null for a missing or non-finite sample."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _analysis_block(record: dict, direction: str) -> dict:
    analyses = record.get("analyses")
    block = analyses.get(direction) if isinstance(analyses, dict) else None
    return block if isinstance(block, dict) else {}


def _decoding_curve(record: dict) -> dict | None:
    """The record's grand-average decoding curve for the overview plot, if any."""
    block = _analysis_block(record, "decoding")
    curve = block.get("curve")
    if not isinstance(curve, dict) or not curve.get("times"):
        return None
    metric = str(block.get("metric") or "Score")
    # Older records do not prove their chance applies to every plotted point.
    chance = (
        curve.get("chance")
        if metric_identity(metric) == "balancedaccuracy"
        else block.get("chance")
    )
    return {
        "times": [_finite_number(value) for value in curve["times"]],
        "values": [_finite_number(value) for value in curve.get("values") or []],
        "chance": _finite_number(chance),
        "class_counts": block.get("class_counts"),
        "metric": metric_label(metric),
    }


def _rebase_report_url(report: str, url: str | None) -> str | None:
    """Rebase a report-relative *url* to be relative to the output dir.

    Manifest figure/preview URLs are relative to the report's own directory
    (e.g. ``../.cache/...`` for a report nested in ``<slug>/``).  ``index.html``
    lives at the output dir, so each URL is rejoined onto the report's dir and
    normalized: ``<slug>`` + ``../.cache/x`` collapses back to ``.cache/x``.
    Flat reports (no dir) and absolute/external URLs pass through unchanged.
    """
    if not url or url.startswith(("http://", "https://", "/")):
        return url
    report_dir = posixpath.dirname(report or "")
    if not report_dir:
        return url
    return posixpath.normpath(posixpath.join(report_dir, url))


_UNSAFE_INDEX_PATH = re.compile(r"[\\\x00-\x1f\x7f]|%[a-f0-9]{2}", re.IGNORECASE)
_PREVIEW_HTML = {"decoding.html", "grand_average.html"}
_NONREPORT_ROOTS = {".cache", "_cache", "_overview", "_static"}


def _report_navigation_url(path: str) -> str | None:
    """Encode the recorded filesystem path, not a pre-encoded URL."""
    parts = path.split("/")
    if (
        any(part in {"", ".", ".."} for part in parts)
        or _UNSAFE_INDEX_PATH.search(path)
        or parts[0] in _NONREPORT_ROOTS
        or parts[-1] in {"index.html", EXPLORER_FRAGMENT}
        or not path.endswith(".html")
    ):
        return None
    try:
        return quote(path, safe="/=")
    except UnicodeError:
        return None


def _primary_preview(report: str, value: object) -> tuple[str | None, str | None]:
    """Resolve an authored figure URL before publishing it at the index root."""
    if (
        not isinstance(value, str)
        or value != value.strip()
        or re.search(r"[?#\\\x00-\x1f\x7f]|%(?![0-9a-f]{2})", value, re.IGNORECASE)
        or ":" in value.split("/", 1)[0]
    ):
        return None, None
    parts = report.split("/")[:-1]
    try:
        for segment in value.split("/"):
            decoded = unquote(segment, errors="strict")
            if not decoded or "/" in decoded or _UNSAFE_INDEX_PATH.search(decoded):
                return None, None
            if decoded in {".", ".."}:
                if segment != decoded or (decoded == ".." and not parts):
                    return None, None
                if decoded == "..":
                    parts.pop()
            else:
                parts.append(decoded)
    except UnicodeError:
        return None, None
    if not parts or parts[0] in {"_overview", "_static"}:
        return None, None
    name = parts[-1]
    if name in _PREVIEW_HTML and len(parts) > 1:
        kind = "html"
    elif name.endswith(".svg"):
        kind = "image"
    else:
        return None, None
    try:
        return quote("/".join(parts), safe="/="), kind
    except UnicodeError:
        return None, None


def _tier_sort_key(tier: str | None) -> tuple[int, str]:
    """Sort key placing *tier* in :data:`_TIER_RANK` order, unknowns after."""
    key = _tier_key(tier)
    if not key:
        return (len(_TIER_RANK) + 1, "")
    if key in _TIER_RANK:
        return (_TIER_RANK.index(key), "")
    return (len(_TIER_RANK), key)


def discover_reports(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    *,
    selection: SnapshotSelection | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> list[Entry]:
    """Collect report :class:`Entry` objects from the latest snapshot of each key.

    Reads the ``<stem>.summary.json`` record written next to each report at
    validate time (in its ``<slug>/`` folder of *output_dir*) and keeps the
    newest snapshot of every study/task/tier/projection (see
    :func:`neuralreport._snapshots.split_snapshots`), so the page shows each
    study's current state and not every run of it.  Superseded snapshots stay on
    disk; they are simply not listed.  Records with no resolved device (or no
    index fields), and report HTML files that have no record at all, are logged
    and skipped so the index never shows an unknown device -- those reports
    should be re-run.

    Parameters
    ----------
    output_dir : str or Path
        Directory holding the generated reports in their ``<slug>/`` folders;
        the index is written here too.
    cache_dir : str or Path or None
        Default analysis cache, excluded from report scans. Defaults to
        ``output_dir/.cache``.
    selection : (latest, superseded) or None
        A snapshot selection already made with
        :func:`neuralreport._snapshots.split_snapshots`, so a caller that also
        exports can list exactly the reports it exports.  ``None`` selects now.
    resource_roots : mapping of str to str or Path, optional
        Recorded cache-root IDs bound to additional or relocated analysis
        directories; these roots are also excluded from report scans.

    Returns
    -------
    list[Entry]
    """
    output_dir = Path(output_dir).expanduser().resolve()
    cache_dir = resolve_cache_dir(output_dir, cache_dir).resolve()
    roots = _resource_roots.resolve_resource_roots(output_dir, cache_dir, resource_roots)
    excluded_roots = {cache_dir, output_dir / ".cache", *roots.values()}

    entries: list[Entry] = []
    seen_reports: set[str] = set()
    latest, superseded = (
        selection
        if selection is not None
        else split_snapshots(output_dir, exclude=excluded_roots)
    )
    # A superseded snapshot's HTML is a report with a record, just not the
    # current one: account for it so it is never reported as a record-less
    # orphan below.
    seen_reports.update(s.report for s in superseded)
    for snapshot in latest:
        data = snapshot.index
        device = data.get("device")
        if not device:
            # A record with no resolved modality is incomplete; skip it
            # (and its report) so the index never shows an unknown device.
            logger.warning(
                "Skipping report with no device in record %s; re-run it",
                snapshot.record_path.name,
            )
            seen_reports.add(snapshot.report)
            continue
        scorer = _analysis_block(snapshot.record, "encoding").get("metric")
        deps = snapshot.record.get("cache_deps")
        tops = deps.get("top_level") if isinstance(deps, dict) else None
        entries.append(
            Entry(
                study=data.get("study") or snapshot.key,
                task=_normalize_task(data.get("task") or "Other"),
                device=device,
                report=snapshot.report,
                primary=data.get("primary"),
                primary_kind=data.get("primary_kind"),
                figures=data.get("figures") or {},
                verdict=data.get("verdict"),
                tier=data.get("tier"),
                tier_description=data.get("tier_description"),
                task_name=data.get("task_name"),
                projection=data.get("projection"),
                generated=format_utc_stamp(snapshot.generated_at) or "",
                decoding=_decoding_curve(snapshot.record),
                spatial=data.get("spatial"),
                encoding_scorer=metric_identity(scorer)
                if isinstance(scorer, str) and scorer
                else None,
                resource_root_id=cache_graph.record_cache_root(snapshot.record),
                resource_namespaces=frozenset(top for top in tops if isinstance(top, str))
                if isinstance(tops, list)
                else frozenset(),
            )
        )
        seen_reports.add(snapshot.report)

    # Warn on record-less reports, pruning all known analysis caches before traversal.
    orphans: list[str] = []
    for dirpath, dirnames, filenames in os.walk(output_dir):
        dirnames[:] = [
            d
            for d in dirnames
            if d != ".cache"
            and Path(dirpath, d) not in excluded_roots
            and not Path(dirpath, d).is_symlink()
        ]
        for fname in filenames:
            if not fname.endswith(f"{REPORT_SUFFIX}.html"):
                continue
            rel = Path(dirpath, fname).relative_to(output_dir).as_posix()
            if rel not in seen_reports:
                orphans.append(rel)
    for rel in sorted(orphans):
        logger.warning("Skipping report with no record %s; re-run it", rel)
    return entries


def build_cells(entries: list[Entry]) -> dict[tuple[str, str], list[Entry]]:
    """Group *entries* into ``{(device, task): [Entry, ...]}`` matrix cells."""
    cells: dict[tuple[str, str], list[Entry]] = {}
    for entry in entries:
        cells.setdefault((entry.device, entry.task), []).append(entry)
    return cells


def _group_by_study(items: list[Entry]) -> list[dict]:
    """Group tiers within each study's task/projection variant.

    Event-type matrix columns can contain several actual tasks and projections
    from one study. Only tiers of the same variant belong on one card; otherwise
    picking the best tier arbitrarily hides same-tier tasks or projections.
    """
    grouped: dict[tuple[str, str, str, str | None, str | None], list[Entry]] = {}
    for entry in items:
        key = (entry.study, entry.device, entry.task, entry.task_name, entry.projection)
        grouped.setdefault(key, []).append(entry)

    studies: list[dict] = []
    for (study, device, task, task_name, projection), members in grouped.items():
        # ``report`` breaks ties so a study with two reports at the same tier
        # (e.g. two task labels folded onto one column) still orders stably.
        members = sorted(members, key=lambda e: (_tier_sort_key(e.tier), e.report))
        reports = []
        for e in members:
            report_url = _report_navigation_url(e.report)
            if report_url is None:
                continue
            primary, primary_kind = _primary_preview(e.report, e.primary)
            reports.append(
                {
                    "tier": e.tier,
                    "task_name": e.task_name,
                    "projection": e.projection,
                    "tier_description": e.tier_description,
                    "report": report_url,
                    "primary": primary,
                    "primary_kind": primary_kind,
                    "verdict": e.verdict,
                    "verdict_label": verdict_label(e.verdict),
                    "generated": e.generated,
                    "decoding": e.decoding,
                }
            )
        if not reports:
            continue
        studies.append(
            {
                "study": study,
                "key": json.dumps([study, device, task, task_name, projection]),
                "device": device,
                "task": task,
                "task_name": task_name,
                "projection": projection,
                "default_tier": reports[0]["tier"],
                "reports": reports,
            }
        )
    return studies


def _cell_spatial(
    items: list[Entry],
    output_dir: Path,
    cache_root: Path | None,
    *,
    overview_dir: Path | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> dict[str, dict]:
    """Averaged spatial-score figures of one cell, keyed by header tier option.

    ``""`` (Any) averages each study variant at its best tier, as the matrix
    counts it; every tier family present gets its own figure, so the overview
    follows the header switch.  The verdict filter does not narrow it.
    """
    output_dir = output_dir.resolve()
    default_root = resolve_cache_dir(output_dir, cache_root).resolve()
    roots = _resource_roots.resolve_resource_roots(
        output_dir, default_root, resource_roots
    )
    known_roots = {default_root, output_dir / ".cache", *roots.values()}
    variants: dict[tuple, list[Entry]] = {}
    for entry in items:
        key = (entry.study, entry.task_name, entry.projection)
        variants.setdefault(key, []).append(entry)
    ranked = [
        sorted(members, key=lambda e: (_tier_sort_key(e.tier), e.report))
        for members in variants.values()
    ]
    families = {_tier_family(e.tier) for e in items}
    options = [""] + sorted((f for f in families if f), key=_tier_sort_key)
    figures: dict[str, dict] = {}
    for option in options:
        sources = []
        for members in ranked:
            picked = next(
                (e for e in members if not option or _tier_family(e.tier) == option),
                None,
            )
            if picked is None:
                continue
            decoded = (
                cache_urls._asset_url_path(picked.spatial) if picked.spatial else None
            )
            url = _rebase_report_url(picked.report, decoded)
            if not url:
                continue
            relative = Path(url)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                continue
            root_id = picked.resource_root_id
            source_root = roots.get(root_id) if root_id is not None else default_root
            if root_id is None and default_root.is_relative_to(output_dir):
                source_root = output_dir / cache_urls.CACHE_URL_PREFIX
            if source_root is None:
                continue
            relocate = root_id in (
                resource_roots or {}
            ) and root_id != cache_graph.cache_root_id(source_root)
            path, target_root, cached = _resource_roots.source_path(
                relative, output_dir, source_root, default_root, known_roots, relocate
            )
            cache_relative = path.relative_to(target_root)
            if cached and root_id is not None:
                if target_root != source_root:
                    continue
                if not target_root.is_relative_to(output_dir) and (
                    not cache_relative.parts
                    or cache_relative.parts[0] not in picked.resource_namespaces
                ):
                    continue
            resolved = contained_path(target_root, cache_relative.as_posix())
            if resolved == path and not path.is_symlink() and path.is_file():
                sources.append((picked.study, path, picked.encoding_scorer))
        figure = (
            _overview.spatial_figure(output_dir, sources, write_dir=overview_dir)
            if sources
            else None
        )
        if figure is not None:
            figures[option] = figure
    return figures


def _ordered_devices(present: set[str]) -> list[str]:
    """Full device scaffold: every canonical device row, then extras present.

    The matrix always renders all of :data:`DEVICE_ORDER` (even devices with no
    reports yet) so the grid is visually complete; any *present* device not in
    the canonical list is appended in sorted order.
    """
    extra = sorted(d for d in present if d not in DEVICE_ORDER)
    return list(DEVICE_ORDER) + extra


def _ordered_tasks(present: set[str]) -> list[str]:
    """Full task scaffold: every canonical task column, then extras present.

    Mirrors :func:`_ordered_devices`: the canonical event-type columns
    (:data:`_EVENT_TASKS`) and trailing connectivity/catch-all columns
    (:data:`_TRAILING_TASKS`) are always rendered (even when empty); any
    *present* task in neither list (e.g. a study-specific ``event_type`` such as
    ``Hfo``) is inserted in sorted order between them.
    """
    known = set(_EVENT_TASKS) | set(_TRAILING_TASKS)
    extra = sorted(t for t in present if t not in known)
    return list(_EVENT_TASKS) + extra + list(_TRAILING_TASKS)


# ``index.css`` lives in ``neuralreport/static`` as a real ``.css`` file and is
# inlined into the page's ``<style>`` tag below.  The interactive ``indexApp``
# component ships as an ES module served from a colocated ``_static/`` dir (the
# ``index.js`` entry, written by :func:`neuralreport._assets.write_static_bundle`)
# and registered with Alpine via ``Alpine.data()``; it renders the
# matrix/legend/modal/list from the JSON data baked into the
# ``window.__INDEX_CELLS__`` / ``window.__INDEX_META__`` /
# ``window.__VERDICT_SEVERITY__`` globals (and re-fetched from
# ``index.manifest.json`` for live refresh).
_EXTRA_STYLE = read_static("index.css")
EXPLORER_FRAGMENT = "_study_explorer.html"

#: Default client-side poll interval (ms) baked into the index JSON ``meta`` so
#: the browser's ``index.manifest.json`` poll is tunable alongside the server's
#: ``neuralreport serve --refresh-interval``.
_INDEX_POLL_INTERVAL_MS = 5000

# Fixed legend order (worst-first-ish) for the verdicts that can appear; the
# per-cell tally ordering itself is driven client-side by ``severity``.
_LEGEND_ORDER = [
    "ok",
    "leakage_suspect",
    "latency_suspect",
    "alignment_suspect",
    "fail",
    "no_signal_check",
]


def _build_index_data(
    cells: dict[tuple[str, str], list[Entry]],
    entries: list[Entry],
    *,
    title: str,
    generated: str,
    spatial: dict[tuple[str, str], dict[str, dict]] | None = None,
) -> dict:
    """Shape the discovered reports into the JSON payload the page renders from.

    Returns ``{"cells": [...], "meta": {...}, "severity": {...}}`` -- the single
    schema shared by the embedded ``window.__INDEX_*`` globals in ``index.html``
    and the ``index.manifest.json`` sidecar the page polls for live refresh.
    The client (``index.js``) renders the matrix/legend/tier-switch/modal/list
    from this data; Python bakes no rendered rows.

    Each cell's ``studies`` holds one entry per study/task/projection variant.
    Tiers of the same variant stay together in ``reports`` (see
    :func:`_group_by_study`), so each variant is counted once and its modal card
    toggles only between its own tiers.  *spatial* maps a cell to its averaged
    spatial-score figures (:func:`_cell_spatial`).
    """
    present_devices = {device for (device, _task) in cells}
    present_tasks = {task for (_device, task) in cells}
    devices = _ordered_devices(present_devices)
    tasks = _ordered_tasks(present_tasks)

    # Per-cell study payloads, in a stable device-major / task-minor order.
    cell_payloads: list[dict] = []
    for device in devices:
        for task in tasks:
            items = cells.get((device, task))
            if not items:
                continue
            cell_payloads.append(
                {
                    "device": device,
                    "task": task,
                    "studies": _group_by_study(items),
                    "spatial": (spatial or {}).get((device, task), {}),
                }
            )

    # Legend entries only when at least one report carries a verdict.
    legend: list[dict] = []
    if any(e.verdict for e in entries):
        legend = [{"verdict": v, "label": verdict_label(v)} for v in _LEGEND_ORDER]

    # The header switch offers one button per tier *family*, so a variant tier
    # (e.g. "controls") narrows under its parent instead of adding a category.
    tiers_present = sorted(
        {_tier_family(e.tier) for e in entries if e.tier}, key=_tier_sort_key
    )
    tier_descriptions = {
        e.tier: e.tier_description for e in entries if e.tier and e.tier_description
    }

    meta = {
        "title": title,
        "generated": generated,
        "devices": devices,
        "tasks": tasks,
        "tiers": tiers_present,
        "tier_order": list(_TIER_RANK),
        "tier_families": dict(_TIER_FAMILY),
        "tier_descriptions": tier_descriptions,
        "legend": legend,
        "poll_interval_ms": _INDEX_POLL_INTERVAL_MS,
    }
    return {"cells": cell_payloads, "meta": meta, "severity": dict(_VERDICT_SEVERITY)}


_INDEX_TEMPLATE = fragment_template(read_static("index.html"))


def study_preview_actions() -> str:
    """Render report actions with the same control as the index header."""
    return str(
        getattr(_INDEX_TEMPLATE.module, "preview_actions")(neuralreport_icon_uri())
    )


def _render_index_html(data: dict, *, explorer_html: str = "") -> str:
    """Render the index payload and optional trusted catalogue fragment."""
    return _INDEX_TEMPLATE.render(
        title=data["meta"].get("title") or "NeuralReport Index",
        favicon_links=favicon_links(),
        style=_STYLE + _EXTRA_STYLE,
        static_url=STATIC_DIR_NAME,
        alpine_cdn=ALPINE_CDN,
        explorer_html=explorer_html,
        cells_json=htmlsafe_json_dumps(data["cells"], allow_nan=False),
        meta_json=htmlsafe_json_dumps(data["meta"], allow_nan=False),
        severity_json=htmlsafe_json_dumps(data["severity"], allow_nan=False),
    )


def write_index_html(
    cells: dict[tuple[str, str], list[Entry]],
    entries: list[Entry],
    out_file: str | Path,
    *,
    title: str = "NeuralReport Index",
    generated: str = "",
) -> Path:
    """Render the device x task matrix + collapsible index to *out_file*.

    Emits ``index.html`` whose interactive matrix/legend/tier
    switch/modal/all-reports list are rendered client-side by the Alpine
    ``indexApp`` component from the JSON payload baked into the page (and polled
    from ``index.manifest.json``); see :func:`write_index_manifest`.

    Parameters
    ----------
    cells : dict
        ``{(device, task): [Entry, ...]}`` from :func:`build_cells`.
    entries : list[Entry]
        All discovered reports (used for the collapsible all-reports index).
    out_file : str or Path
        Destination ``index.html`` path.
    title : str
        Page title.
    generated : str
        Optional human-readable generation timestamp shown under the title.

    Returns
    -------
    Path
        The written file path.
    """
    data = _build_index_data(cells, entries, title=title, generated=generated)
    return _write_index_html_from_data(data, out_file)


def write_index_manifest(
    cells: dict[tuple[str, str], list[Entry]],
    entries: list[Entry],
    out_file: str | Path,
    *,
    title: str = "NeuralReport Index",
    generated: str = "",
) -> Path:
    """Write the ``index.manifest.json`` sidecar the index page polls.

    Contains the exact JSON payload embedded in ``index.html`` (see
    :func:`_build_index_data`), so an already-open tab can re-fetch it on an
    interval and re-render the matrix without a full page reload.  Static file
    servers expose no directory glob, so this single aggregate file is the
    poll target rather than the per-report ``<stem>.summary.json`` records.
    """
    data = _build_index_data(cells, entries, title=title, generated=generated)
    return _write_index_manifest_from_data(data, out_file)


def _write_index_file(out_file: str | Path, text: str) -> Path:
    path = Path(os.path.abspath(Path(out_file).expanduser()))
    with open_existing_directory(Path(path.anchor), path.parent) as fd:
        write_text_at(fd, path.name, text)
    return path


def _render_index_from_directory(
    data: dict, directory_fd: int, trusted_explorer_html: str | None
) -> str:
    if (
        trusted_explorer_html is None
        and os.environ.get("NEURALREPORT_TRUST_EXPLORER_FRAGMENT") == "1"
    ):
        try:
            trusted_explorer_html = read_text_at(directory_fd, EXPLORER_FRAGMENT)
        except FileNotFoundError:
            pass
    return _render_index_html(data, explorer_html=trusted_explorer_html or "")


def _write_index_html_from_data(
    data: dict,
    out_file: str | Path,
    *,
    trusted_explorer_html: str | None = None,
) -> Path:
    """Write the index; any supplied explorer HTML is trusted application code."""
    path = Path(os.path.abspath(Path(out_file).expanduser()))
    with open_existing_directory(Path(path.anchor), path.parent) as fd:
        text = _render_index_from_directory(data, fd, trusted_explorer_html)
        write_text_at(fd, path.name, text)
    return path


def _write_index_manifest_from_data(data: dict, out_file: str | Path) -> Path:
    """Write the JSON *data* payload to the manifest at *out_file*."""
    return _write_index_file(out_file, json.dumps(data, indent=2, allow_nan=False))


def _render_index_parts(
    output_dir: Path,
    cache_dir: str | Path | None = None,
    *,
    selection: SnapshotSelection | None = None,
    overview_dir: Path | None = None,
    trusted_explorer_html: str | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> tuple[str, str, int, dict[tuple[str, str], dict[str, dict]], bool]:
    """Render index HTML, manifest JSON, report count, spatial maps and failure flag."""
    import datetime

    entries = discover_reports(
        output_dir, cache_dir, selection=selection, resource_roots=resource_roots
    )
    cells = build_cells(entries)
    generated = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")
    cache_root = resolve_cache_dir(output_dir, cache_dir).resolve()
    spatial: dict[tuple[str, str], dict[str, dict]] = {}
    spatial_failed = False
    for key, items in cells.items():
        try:
            spatial[key] = _cell_spatial(
                items,
                output_dir,
                cache_root,
                overview_dir=overview_dir,
                resource_roots=resource_roots,
            )
        except Exception:
            # One cell's figure must not block the index; the overview then
            # shows no map for that cell.
            spatial_failed = True
            logger.exception("Could not draw the averaged spatial map for %s", key)
    data = _build_index_data(
        cells,
        entries,
        title="NeuralReport Index",
        generated=generated,
        spatial=spatial,
    )
    data["meta"]["publication_id"] = uuid.uuid4().hex
    manifest = json.dumps(data, indent=2, allow_nan=False)
    directory = Path(os.path.abspath(output_dir))
    if directory.is_dir():
        with open_existing_directory(Path(directory.anchor), directory) as fd:
            page = _render_index_from_directory(data, fd, trusted_explorer_html)
    else:
        page = _render_index_html(data, explorer_html=trusted_explorer_html or "")
    return page, manifest, len(entries), spatial, spatial_failed


def render_index(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    *,
    selection: SnapshotSelection | None = None,
    overview_dir: Path | None = None,
    trusted_explorer_html: str | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> tuple[str, str, int]:
    """Render ``index.html`` and its ``index.manifest.json`` without writing them.

    Returns ``(html, manifest_json, n_reports)``.  *selection* pins the
    snapshots listed (see :func:`discover_reports`).  Pass *overview_dir* to
    stage any uncached ``_overview/`` spatial figures outside *output_dir*.
    """
    page, manifest, n_reports, _, _ = _render_index_parts(
        Path(output_dir).expanduser(),
        cache_dir,
        selection=selection,
        overview_dir=overview_dir,
        trusted_explorer_html=trusted_explorer_html,
        resource_roots=resource_roots,
    )
    return page, manifest, n_reports


@writes_shared_outputs
def write_rendered_index(
    output_dir: str | Path, html_text: str, manifest_json: str
) -> Path:
    """Write a :func:`render_index` result (and the ``_static/`` bundle) to *output_dir*."""
    output_dir = Path(output_dir).expanduser()
    # The index page's interactivity ships as ES modules from ``_static/`` next
    # to index.html; ensure the bundle exists (idempotent) before writing.
    write_static_bundle(output_dir)
    out_file = output_dir / "index.html"
    path = Path(os.path.abspath(out_file))
    # Stage both outputs before publication; publish the manifest last (not transactional)
    with open_existing_directory(Path(path.anchor), path.parent) as fd:
        with (
            stage_text_at(fd, path.name, html_text) as staged_page,
            stage_text_at(fd, INDEX_MANIFEST_NAME, manifest_json) as staged_manifest,
        ):
            os.replace(staged_page, path.name, src_dir_fd=fd, dst_dir_fd=fd)
            os.replace(staged_manifest, INDEX_MANIFEST_NAME, src_dir_fd=fd, dst_dir_fd=fd)
    return out_file


@writes_shared_outputs
def build_index(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    *,
    prune_overview: bool = False,
    trusted_explorer_html: str | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> Path:
    """Discover the generated reports and write ``output_dir/index.html``.

    Parameters
    ----------
    output_dir : str or Path
        Directory holding the generated reports; the index is written here.
    cache_dir : str or Path or None
        Default analysis cache (excluded from report scans). Defaults to
        ``output_dir/.cache``.
    prune_overview : bool
        After publishing both index files, prune unreferenced generated figures
        older than 24 hours. Only use with all other index writers, servers and
        exporters for this output directory stopped.
    trusted_explorer_html : str or None
        Application HTML from the trusted study explorer renderer, never report
        metadata. With no explicit HTML, only trusted-root deployments that set
        ``NEURALREPORT_TRUST_EXPLORER_FRAGMENT=1`` read the on-disk fragment.
    resource_roots : mapping of str to str or Path, optional
        Additional or relocated analysis directories keyed by recorded cache-root
        ID (see :func:`discover_reports`).

    Returns
    -------
    Path
        Path to the written ``index.html``.
    """
    output_dir = Path(output_dir).expanduser()
    # Ensure ``output_dir`` and its ``_static/`` bundle exist before writing
    # overview figures or reading any explorer fragment from ``output_dir``.
    write_static_bundle(output_dir)
    page, manifest, n_reports, spatial, spatial_failed = _render_index_parts(
        output_dir,
        cache_dir,
        trusted_explorer_html=trusted_explorer_html,
        resource_roots=resource_roots,
    )
    out_file = write_rendered_index(output_dir, page, manifest)
    if prune_overview:
        if spatial_failed:
            logger.warning("Skipping overview cleanup because a map failed to render")
        else:
            _overview.prune_spatial_figures(
                output_dir,
                {figure["url"] for maps in spatial.values() for figure in maps.values()},
            )
    logger.info("Index written to %s (%d reports)", out_file, n_reports)
    return out_file
