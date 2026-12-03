# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Determine every file needed to *serve* the generated reports.

Where :mod:`neuralreport.treeshake` decides what the cache must *keep*, this
module decides what must be *exported* (later synced to e.g. an S3 bucket) so
the reports are servable from a copy: the report HTML files, the ``index.html``
landing page, the ``_static/`` ES modules the shells load, and the concrete
cache files each report links to by URL.  Like the landing page, it covers the
latest snapshot of each study/task/tier (see :mod:`neuralreport._snapshots`)
plus the exact source snapshots linked by live presentations, unless asked for
every one.

The report's explicit figure, event, module and stylesheet references determine
its serving dependencies. ``cache_deps`` binds outside-output cache namespaces;
files in the trusted output tree are discovered from their actual references,
even when the recorded graph omitted them. Intermediate cache directories are
never walked.

This module is **read-only**: it copies nothing.  Every embedded link in a
report (report -> figure/parquet, ``index.html`` -> report) is a *relative* path
(``os.path.relpath``), so a synced copy keeps working as long as the destination
mirrors each file's path relative to the output dir.  Each :class:`ExportFile`
therefore carries both its absolute source ``path`` and its ``rel_path``
(relative to the output dir) -- the latter is the destination key a sync step
must reproduce, with no URL rewriting.  A cache living outside the output dir
is linked to through the virtual ``_cache/`` prefix, so its files get
``_cache/...`` rel paths and the synced tree needs no special server.
"""

import collections
import dataclasses
import json
import logging
import os
import posixpath
import re
import typing as tp
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import _export_dependencies
from ._assets import STATIC_DIR_NAME, static_bundle_contents
from ._output import open_existing_directory, read_text_at
from ._overview import OVERVIEW_DIR_NAME
from ._snapshots import (
    Snapshot,
    presentation_companion_path,
    source_snapshot_closure,
    split_snapshots,
)
from ._utils import contained_path, human_bytes, resolve_cache_dir
from .cache_graph import cache_root_id, record_cache_root
from .cache_urls import CACHE_URL_PREFIX

logger = logging.getLogger(__name__)

# Suffix -> served-file kind.  These are the only extensions any report links to
# by URL (figure SVG/HTML from the FileDir cache, per-timeline events parquet
# from the ValidatedParquet cache); every other cache file is build-only data.
_SERVED_EXTENSIONS: dict[str, str] = {
    ".svg": "figure",
    ".html": "figure",
    ".parquet": "events",
}


@dataclasses.dataclass
class ExportFile:
    """One file that must be exported for the reports to be servable.

    ``path`` is the absolute on-disk source; ``rel_path`` is the posix path
    relative to the output dir (the offset a synced copy must preserve so the
    report's relative URLs keep resolving).  ``section`` is the owning top-level
    cache dir name for ``figure`` / ``events`` files (``None`` for ``report``).
    """

    path: Path
    rel_path: str
    size_bytes: int
    kind: str  # "report" | "record" | "single_file" | "figure" | "events" | "asset"
    study: str | None = None
    task: str | None = None
    device: str | None = None
    section: str | None = None


@dataclasses.dataclass
class ExportManifest:
    """The full set of files to export, plus the paths that could not be."""

    files: list[ExportFile] = dataclasses.field(default_factory=list)
    # Studies whose report record was built against another cache root
    # (``cache_deps.cache_root``): their cache-relative dependencies say nothing
    # about the cache being exported, so only their report HTML is exported.
    # Export with that cache (``--cache-dir``) to include their files.
    other_cache_root: list[str] = dataclasses.field(default_factory=list)
    # Paths a record named that resolve outside the output dir (reports) or the
    # cache dir (dependencies, or a served file symlinked out of it): never
    # exported, listed here for inspection.
    unsafe_paths: list[str] = dataclasses.field(default_factory=list)

    def total_bytes(self) -> int:
        """Total size in bytes across every file to export."""
        return sum(f.size_bytes for f in self.files)


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _rel_to(path: Path, root: Path) -> str:
    """Posix path of *path* relative to *root* (may contain ``..``)."""
    return Path(os.path.relpath(path, root)).as_posix()


def _index_dependencies(index_file: Path) -> tuple[set[str], str | None]:
    """Read the overview dependencies and build ID from one index artifact."""
    with open_existing_directory(index_file.parent, index_file.parent) as fd:
        text = read_text_at(fd, index_file.name)
    if index_file.suffix == ".html":
        match = re.search(
            r"(?m)^ *<script>window\.__INDEX_CELLS__ = (.*);</script>$", text
        )
        cells = json.loads(match[1]) if match else []
        meta_match = re.search(
            r"(?m)^ *<script>window\.__INDEX_META__ = (.*);</script>$", text
        )
        meta = json.loads(meta_match[1]) if meta_match else {}
    else:
        data = json.loads(text)
        cells, meta = data.get("cells", []), data.get("meta", {})
    publication_id = meta.get("publication_id") if isinstance(meta, dict) else None
    return {
        figure["url"]
        for cell in cells
        for figure in (cell.get("spatial") or {}).values()
        if isinstance(figure, dict) and isinstance(figure.get("url"), str)
    }, publication_id if isinstance(publication_id, str) else None


def collect_export_files(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    *,
    studies: tp.Iterable[str] | None = None,
    include_reports: bool = True,
    include_index: bool = True,
    all_snapshots: bool = False,
) -> ExportManifest:
    """Determine every file needed to serve the generated reports.

    Reads the per-report records (``<stem>.summary.json`` next to each report
    in *output_dir*, the same ones :func:`neuralreport.index.discover_reports`
    uses), dropping any whose report HTML no longer exists.  For each kept
    report, records the report HTML (when *include_reports*) and its explicit
    serving dependencies. External cache references remain root/namespace bound;
    output-contained resources do not require a complete recorded graph. The
    optional ``index.html`` and polling sidecar are index-scoped.

    The latest snapshot of each study/task/tier is exported by default, plus
    exact source snapshots reachable from live derived presentations (including
    their records, assets and cache dependencies). Unrelated superseded snapshots
    remain excluded; retained sources do not become current index entries.
    Missing or invalid required sources, presentation assets, or recorded
    single-file HTML raise ``ValueError`` rather than produce an incomplete export.
    Single-file HTML is tracked only by ``single_file_report``; filenames are never inferred.

    Parameters
    ----------
    output_dir : str or Path
        Directory holding the generated reports and ``index.html``.
    cache_dir : str or Path or None
        Colocated cache root holding the cache dirs the reports link to.
        Defaults to ``output_dir/.cache``.
    studies : iterable of str or None
        Optional case-insensitive filter on the record's ``study`` name; when
        given, only matching reports are exported (the "selective" export).
    include_reports : bool
        Include each report's HTML file (default ``True``).
    include_index : bool
        Include an existing ``output_dir/index.html`` and its polling manifest
        when present (default ``True``).
    all_snapshots : bool
        Export every snapshot still on disk instead of only the latest of each
        key (default ``False``).  The extra reports are not linked from
        ``index.html``; this is for archiving a study's history.

    Returns
    -------
    ExportManifest
    """
    output_dir = Path(output_dir).expanduser().resolve()
    cache_dir = resolve_cache_dir(output_dir, cache_dir)
    manifest = ExportManifest()
    wanted: set[str] | None = (
        {s.lower() for s in studies} if studies is not None else None
    )
    seen: set[Path] = set()
    other_root: set[str] = set()
    unsafe: set[str] = set()
    cache_root = cache_root_id(cache_dir)
    real_cache = cache_dir.resolve()
    historical_cache = output_dir / ".cache"
    pending: collections.deque[tuple[ExportFile, Path | None, frozenset[str]]] = (
        collections.deque()
    )
    asset_extensions = {
        ".css",
        ".ico",
        ".jpeg",
        ".jpg",
        ".js",
        ".json",
        ".mjs",
        ".png",
        ".ttf",
        ".wasm",
        ".webp",
        ".woff",
        ".woff2",
    }

    def add_reference(
        source: ExportFile,
        root: Path | None,
        tops: frozenset[str],
        url: str,
        role: str = "resource",
    ) -> None:
        parts = urlsplit(url)
        if parts.scheme or parts.netloc or not parts.path:
            return
        if (
            parts.path.startswith("/")
            or re.search(r"%(?:2f|5c)", parts.path, re.IGNORECASE)
            or "\\" in url
            or any(ord(char) < 32 for char in url)
        ):
            unsafe.add(url)
            return
        decoded = unquote(parts.path)
        if (
            decoded.startswith("/")
            or "\\" in decoded
            or any(ord(char) < 32 or ord(char) == 127 for char in decoded)
        ):
            unsafe.add(url)
            return
        relative = posixpath.normpath(
            posixpath.join(posixpath.dirname(source.rel_path), decoded)
        )
        rel = Path(relative)
        if relative in ("", ".", "..") or rel.is_absolute() or ".." in rel.parts:
            unsafe.add(url)
            return
        if not include_index and relative in ("index.html", "index.manifest.json"):
            return
        if role == "index-navigation":
            # The landing page is collected independently and may not exist yet.
            if relative == "index.html":
                return
            role = "navigation"
        target = output_dir / rel
        target_root = output_dir
        cached = False
        if rel.parts[0] == CACHE_URL_PREFIX:
            target_root = real_cache
            target = real_cache / Path(*rel.parts[1:])
            cached = True
        else:
            for candidate in (real_cache, historical_cache):
                if target.is_relative_to(candidate):
                    target_root = candidate
                    cached = True
                    break
        top: str | None = None
        if cached:
            if root != target_root:
                if root is not None or source.study not in other_root:
                    unsafe.add(str(target))
                return
            cache_relative = target.relative_to(target_root)
            if not cache_relative.parts:
                unsafe.add(url)
                return
            top = cache_relative.parts[0]
            if top not in tops and not target_root.is_relative_to(output_dir):
                unsafe.add(str(target))
                return
        else:
            top = None
            if (
                source.kind == "report"
                and not include_reports
                and source.rel_path != "index.html"
            ):
                return
            if role == "navigation" and target in available_report_paths:
                return
        suffix = target.suffix.lower()
        if suffix not in _SERVED_EXTENSIONS and suffix not in asset_extensions:
            if role != "navigation":
                unsafe.add(str(target))
            return
        resolved = contained_path(target_root, _rel_to(target, target_root))
        if resolved is None or resolved != target or target.is_symlink():
            unsafe.add(str(target))
            return
        if not resolved.is_file():
            raise ValueError(
                f"Required serving dependency {url!r} in {source.path} is missing or not a file"
            )
        kind = _SERVED_EXTENSIONS.get(suffix, "asset")
        if not cached and suffix == ".html":
            kind = "report"
        file = ExportFile(
            resolved,
            relative,
            _file_size(resolved),
            kind,
            source.study,
            source.task,
            source.device,
            top,
        )
        if resolved not in seen:
            seen.add(resolved)
            manifest.files.append(file)
        pending.append((file, root, tops))

    def add_snapshot_artifacts(snapshot: Snapshot, *, retain_record: bool) -> None:
        data = snapshot.index
        report = snapshot.report
        report_path = snapshot.report_path
        study = data.get("study")
        task = data.get("task")
        device = data.get("device")

        if include_reports:
            if report_path not in seen:
                seen.add(report_path)
                manifest.files.append(
                    ExportFile(
                        path=report_path,
                        rel_path=Path(report).as_posix(),
                        size_bytes=_file_size(report_path),
                        kind="report",
                        study=study,
                        task=task,
                        device=device,
                    )
                )

        if include_reports and retain_record:
            record_path = snapshot.record_path.resolve()
            if record_path not in seen:
                seen.add(record_path)
                manifest.files.append(
                    ExportFile(
                        path=record_path,
                        rel_path=_rel_to(record_path, output_dir),
                        size_bytes=_file_size(record_path),
                        kind="record",
                        study=study,
                        task=task,
                        device=device,
                    )
                )

        single_file = (
            presentation_companion_path(output_dir, snapshot, "single_file_report")
            if include_reports
            else None
        )
        if single_file is not None:
            if not single_file.is_file():
                raise ValueError(
                    f"Required single file report {single_file} in {snapshot.record_path} "
                    "is missing or not a file"
                )
            if single_file not in seen:
                seen.add(single_file)
                manifest.files.append(
                    ExportFile(
                        path=single_file,
                        rel_path=_rel_to(single_file, output_dir),
                        size_bytes=_file_size(single_file),
                        kind="single_file",
                        study=study,
                        task=task,
                        device=device,
                    )
                )

        asset_dir = (
            presentation_companion_path(output_dir, snapshot, "presentation_assets")
            if include_reports
            else None
        )
        if asset_dir is not None:
            if not asset_dir.is_dir():
                raise ValueError(
                    f"Required presentation assets directory {asset_dir} in "
                    f"{snapshot.record_path} is missing or not a directory"
                )
            for name in static_bundle_contents():
                try:
                    module = contained_path(asset_dir, name)
                except (OSError, RuntimeError, ValueError):
                    module = None
                if module is None or module != asset_dir / name or not module.is_file():
                    raise ValueError(
                        f"Required presentation asset {name!r} in {asset_dir} "
                        "is missing, not a file, or unsafe"
                    )
            for js in sorted(asset_dir.glob("*.js")):
                resolved = js.resolve()
                if not resolved.is_relative_to(output_dir):
                    unsafe.add(str(js))
                    continue
                if resolved not in seen:
                    seen.add(resolved)
                    manifest.files.append(
                        ExportFile(
                            path=resolved,
                            rel_path=_rel_to(resolved, output_dir),
                            size_bytes=_file_size(resolved),
                            kind="asset",
                            study=study,
                            task=task,
                        )
                    )

    def snapshot_cache_scope(snapshot: Snapshot) -> tuple[Path | None, frozenset[str]]:
        data = snapshot.index
        study = data.get("study")
        root = record_cache_root(snapshot.record)
        source_cache: Path | None = real_cache
        if root is not None and root != cache_root:
            legacy = contained_path(output_dir, ".cache")
            if legacy == historical_cache and root == cache_root_id(historical_cache):
                source_cache = historical_cache
            else:
                if isinstance(study, str) and study:
                    other_root.add(study)
                source_cache = None
        deps = data.get("cache_deps")
        tops = deps.get("top_level") if isinstance(deps, dict) else None
        if not tops:
            logger.warning(
                "No dependency graph in %s; exporting its report HTML only",
                snapshot.record_path,
            )
        allowed = set()
        if source_cache is not None and isinstance(tops, list):
            for top in tops:
                if not isinstance(top, str) or not top or "/" in top or "\\" in top:
                    unsafe.add(str(top))
                    continue
                top_dir = contained_path(source_cache, top)
                if top_dir is None or top_dir != source_cache / top:
                    unsafe.add(top)
                    continue
                allowed.add(top)
        return source_cache, frozenset(allowed)

    latest, superseded = split_snapshots(output_dir, exclude=cache_dir)
    available = [*latest, *superseded]
    available_report_paths = {snapshot.report_path for snapshot in available}
    snapshots = available if all_snapshots else latest
    snapshots = [
        s
        for s in snapshots
        if wanted is None
        or (isinstance(s.index.get("study"), str) and s.index["study"].lower() in wanted)
    ]
    snapshots, source_records = source_snapshot_closure(output_dir, snapshots, available)
    for snapshot in snapshots:
        add_snapshot_artifacts(
            snapshot, retain_record=snapshot.record_path in source_records
        )
        source_cache, allowed = snapshot_cache_scope(snapshot)
        data = snapshot.index
        report, report_path = snapshot.report, snapshot.report_path
        study, task, device = data.get("study"), data.get("task"), data.get("device")
        report_file = ExportFile(
            report_path, report, _file_size(report_path), "report", study, task, device
        )
        pending.append((report_file, source_cache, allowed))
        figures = data.get("figures", {})
        if not isinstance(figures, dict):
            raise ValueError(f"Invalid figures mapping in {snapshot.record_path}")
        for url in [data.get("primary"), *figures.values()]:
            if isinstance(url, str):
                add_reference(report_file, source_cache, allowed, url)

    index_html = None
    if include_index:
        index_html = contained_path(output_dir, "index.html")
        if index_html is None:
            unsafe.add("index.html")
        elif index_html.is_file() and index_html not in seen:
            seen.add(index_html)
            manifest.files.append(
                ExportFile(
                    path=index_html,
                    rel_path="index.html",
                    size_bytes=_file_size(index_html),
                    kind="report",
                )
            )

    # The report/index shells load their interactive JS as ES modules from a
    # colocated ``_static/`` dir; include those files whenever any HTML is being
    # exported (every report and index.html references them via ``<script src>``).
    if any(f.kind == "report" for f in manifest.files):
        static_dir = contained_path(output_dir, STATIC_DIR_NAME)
        if static_dir is None:
            unsafe.add(STATIC_DIR_NAME)
        elif static_dir.is_dir():
            for js in sorted(static_dir.glob("*.js")):
                static_js = contained_path(output_dir, _rel_to(js, output_dir))
                if static_js is None:
                    unsafe.add(str(js))
                    continue
                if static_js in seen:
                    continue
                seen.add(static_js)
                manifest.files.append(
                    ExportFile(
                        path=static_js,
                        rel_path=_rel_to(static_js, output_dir),
                        size_bytes=_file_size(static_js),
                        kind="asset",
                    )
                )

    if index_html is not None and any(
        file.rel_path == "index.html" for file in manifest.files
    ):
        overview_urls, publication_id = _index_dependencies(index_html)
        overview_sources = dict.fromkeys(overview_urls, index_html)
        sidecar = contained_path(output_dir, "index.manifest.json")
        if sidecar is None:
            unsafe.add("index.manifest.json")
        elif sidecar.is_file():
            manifest.files.append(
                ExportFile(sidecar, "index.manifest.json", _file_size(sidecar), "asset")
            )
            seen.add(sidecar)
            sidecar_urls, sidecar_id = _index_dependencies(sidecar)
            if publication_id != sidecar_id:
                raise ValueError(
                    "index.html and index.manifest.json are from different builds; "
                    "wait for the index rebuild to finish or rebuild it before exporting"
                )
            overview_sources.update(dict.fromkeys(sidecar_urls, sidecar))
        for rel, index_source in sorted(overview_sources.items()):
            folder, _, name = rel.partition("/")
            figure = (
                contained_path(output_dir, rel)
                if folder == OVERVIEW_DIR_NAME
                and name.endswith((".svg", ".html"))
                and not set("/\\") & set(name)
                else None
            )
            # Exactly the named file in ``_overview/``: no symlink out of it.
            if figure is None or figure != output_dir / OVERVIEW_DIR_NAME / name:
                unsafe.add(rel)
                continue
            if not figure.is_file():
                raise ValueError(
                    f"Required overview figure {rel} in {index_source} is missing "
                    "or not a file"
                )
            if figure not in seen:
                seen.add(figure)
                manifest.files.append(
                    ExportFile(figure, rel, _file_size(figure), "asset")
                )
    for file in list(manifest.files):
        if (
            file.kind == "asset"
            or file.rel_path == "index.html"
            or file.kind == "single_file"
        ):
            pending.append((file, None, frozenset()))
    scanned = set()
    extracted: dict[Path, tuple[tuple[str, str], ...]] = {}
    while pending:
        source, dependency_root, dependency_tops = pending.popleft()
        key = (source.path, dependency_root, dependency_tops)
        if key in scanned:
            continue
        scanned.add(key)
        read_root = output_dir if source.path.is_relative_to(output_dir) else real_cache
        try:
            if source.path not in extracted:
                extracted[source.path] = tuple(
                    _export_dependencies.iter_urls(source.path, read_root)
                )
            for url, role in extracted[source.path]:
                add_reference(source, dependency_root, dependency_tops, url, role)
        except (OSError, RuntimeError):
            unsafe.add(str(source.path))
            manifest.files = [file for file in manifest.files if file.path != source.path]
    manifest.other_cache_root = sorted(other_root)
    manifest.unsafe_paths = sorted(unsafe)
    return manifest


def manifest_to_dict(manifest: ExportManifest) -> dict[str, tp.Any]:
    """A JSON-serializable view of *manifest* (for ``--json``).

    A later sync step consumes this directly: for each entry, read ``path``
    locally and write it to ``<dest_prefix>/<rel_path>``, preserving the tree
    the reports' relative URLs resolve against.
    """

    def _file(f: ExportFile) -> dict[str, tp.Any]:
        return {
            "path": str(f.path),
            "rel_path": f.rel_path,
            "size_bytes": f.size_bytes,
            "kind": f.kind,
            "study": f.study,
            "task": f.task,
            "device": f.device,
            "section": f.section,
        }

    counts: dict[str, int] = {}
    for f in manifest.files:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    return {
        "files": [_file(f) for f in manifest.files],
        "other_cache_root": manifest.other_cache_root,
        "unsafe_paths": manifest.unsafe_paths,
        "summary": {
            "total_bytes": manifest.total_bytes(),
            "n_files": len(manifest.files),
            "n_single_file": counts.get("single_file", 0),
            "n_record": counts.get("record", 0),
            "n_report": counts.get("report", 0),
            "n_figure": counts.get("figure", 0),
            "n_events": counts.get("events", 0),
            "n_asset": counts.get("asset", 0),
            "n_other_cache_root": len(manifest.other_cache_root),
            "n_unsafe_paths": len(manifest.unsafe_paths),
        },
    }


def render_export_report(manifest: ExportManifest) -> str:
    """Render a human-readable listing of the files to export, grouped by study."""
    lines: list[str] = []

    # Group by study (report-file and index entries with no study fall under a
    # sentinel bucket rendered last).
    groups: dict[str, list[ExportFile]] = {}
    for f in manifest.files:
        groups.setdefault(f.study or "(index)", []).append(f)

    for study in sorted(groups):
        files = groups[study]
        subtotal = sum(f.size_bytes for f in files)
        lines.append(f"{study}  ({human_bytes(subtotal)}, {len(files)} file(s)):")
        for f in sorted(files, key=lambda e: (e.kind, e.rel_path)):
            label = f.kind if f.section is None else f"{f.kind}:{f.section}"
            lines.append(f"  {human_bytes(f.size_bytes):>10}  [{label}]  {f.rel_path}")
        lines.append("")

    if manifest.other_cache_root:
        lines.append(
            "Studies built against another cache root (only their report HTML "
            "is exported; export with that --cache-dir to include their figures "
            "and events data): " + ", ".join(manifest.other_cache_root)
        )
        lines.append("")

    if manifest.unsafe_paths:
        lines.append(
            "Skipped paths outside the output/cache dir (not exported): "
            + ", ".join(manifest.unsafe_paths)
        )
        lines.append("")

    counts = {"report": 0, "figure": 0, "events": 0, "asset": 0}
    for f in manifest.files:
        counts[f.kind] = counts.get(f.kind, 0) + 1
    lines.append("Summary:")
    lines.append(f"  single_file: {counts.get('single_file', 0)}")
    lines.append(f"  records: {counts.get('record', 0)}")
    lines.append(f"  reports: {counts['report']}")
    lines.append(f"  figures: {counts['figure']}")
    lines.append(f"  events:  {counts['events']}")
    lines.append(f"  assets:  {counts['asset']}")
    lines.append(f"  TOTAL to export: {human_bytes(manifest.total_bytes())}")
    return "\n".join(lines)
