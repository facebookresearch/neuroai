# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tree-shake the exca cache: find stale per-subject entries no report needs.

The cache under ``NEURALREPORT_CACHE_DIR`` is a per-study tree that is meant to
be keyed **by subject, not by tier** (see
``builders._is_cohort_independent`` /
``ScatterDataset.inherit_upstream_branch_excludes``): a subject scored under one
tier (``tier.light``'s subset query) is reused under another (``tier.full``) at
one canonical, query-stripped path.

That cache root may be **shared with other projects** writing the same exca
shapes (``name=<Study>-<hash>`` study caches, ``neuralset.extractors.*``
extractor caches, their own scatter branches), so a folder's name cannot prove
neuralreport owns it.  The tree-shaker therefore only ever proposes what
neuralreport itself recorded as its own: per-subject scatter branches listed in
the ownership record carried forward in the per-report records
(``cache_deps.owned`` in every ``<stem>.summary.json`` under the output dir,
including records whose report is gone, for this cache root only; see
:func:`neuralreport.cache_graph.read_owned_branches`) in which every exca
step folder has its own claim holding all its current entries
(:func:`neuralreport.cache_graph.is_owned_branch`).  The recorded items are
those a run computed after winning exca's in-flight claim on them, never
inferred from a folder's name or appearance.  Top-level dirs are never
candidates.

A "branch" is the outermost per-subject scatter step folder on a path (see
:func:`neuralreport.cache_graph.is_branch_dir`): under current exca, the
config-keyed folder holding a scatter's gathered result or its body's
per-subject ``CacheDict`` (recognised by its ``uid.yaml``).  Entries inside a ``CacheDict`` share index
files and are never reclaimed individually.

This module is **read-only** (dry run).  It cross-references what the generated
reports actually need against what is on disk and partitions the top-level cache
folders (and the per-subject scatter branches inside them) into:

* ``referenced``            -- a report's record links into it (keep);
* ``not_owned``             -- a study dir no live report references; it may be
  another project's cache, so it is listed but never a candidate;
* ``orphaned_branch``       -- a stale per-subject scatter branch (inside a
  referenced study, or left under a study dir no live report references any
  more) that no live report references and whose every entry the ownership
  record lists (candidate: the classic tree-shaking payoff -- a subject cache
  left behind by an older extractor/model/CV config version);
* ``unowned_stale_branch``  -- the same, but absent from the record or holding
  entries it does not list (another project's branch, one written before the
  record existed, or one another writer added to): never a candidate;
* ``needs_migration``       -- a query-bearing folder that still coexists with
  its canonical sibling; the parent and its branches are excluded because an
  idle snapshot cannot prevent new claims during a quarantine move;
* ``shared_excluded``       -- cross-study caches
  (``neuralset.extractors.*`` / ``neuralyze.*``) that are never study-owned
  (never a candidate);
* ``skipped``               -- any folder this tool cannot confidently
  attribute to a study (never a candidate).

One bucket lives in the output dir rather than the cache:

* ``superseded_snapshot``   -- a report snapshot (HTML + record) a newer run of
  the same study/task/tier replaced (candidate), unless a live presentation
  still references it as an exact source. Those sources and their dependencies
  stay live without becoming current index entries.

The authoritative signal is the **dependency graph** each report records at
build time into its record's ``cache_deps`` (see
:func:`neuralreport.cache_graph.record_cache_usage` /
:func:`neuralreport.cache_graph.snapshot_dependencies`): the concrete study/chain
folder, per-subject scatter branch folders, figure-section folders and parquet
loader the report actually touched.  The tree-shaker trusts that graph --
a per-subject branch inside a referenced study that no current report's
``cache_deps`` lists, and that the ownership record covers, is an
``orphaned_branch``.  For a report whose record carries no ``cache_deps``,
branch-level shaking is skipped for that study and only the name heuristics
guide study-level keep -- so a missing graph is never a false positive, it just
means less is reclaimable until the report is regenerated.

By default this module is read-only (dry run); it prints a plan (and, with
``--json``, a machine-readable report).  :func:`plan_quarantine` /
:func:`apply_quarantine` (wired to ``neuralreport treeshake --execute``) turn
the plan into action -- but only ever *quarantine* (move aside), never
hard-delete: every ``orphaned_branch`` folder is moved, structure-preserving,
under ``<cache_dir>/_quarantined/`` (or an explicit ``--quarantine-dir``), and
every ``superseded_snapshot``'s files under its ``_reports/`` subfolder, where
they stay fully recoverable (``mv`` them back) until someone deletes them for
good.  Every other bucket is never quarantined.

Cache-branch moves require explicit offline maintenance: all writers sharing
that cache must remain stopped throughout the operation. Idleness and ownership
rechecks do not prevent new claims; concurrent use can strand active workers or
prune newly recorded ownership. The acknowledgment is not atomic writer exclusion.
"""

import contextlib
import dataclasses
import io
import json
import logging
import os
import posixpath
import re
import sqlite3
import stat
import typing as tp
from pathlib import Path

from exca.cachedict import DumpContext

from . import _output, _quarantine, cache_graph
from ._snapshots import (
    presentation_companion_path,
    source_snapshot_closure,
    split_snapshots,
)
from ._utils import (
    contained_path,
    dir_size,
    human_bytes,
    resolve_cache_dir,
    writes_shared_outputs,
)
from .cache_graph import (
    cache_root_id,
    is_branch_dir,
    is_owned_branch,
    prune_owned_branches,
    read_owned_branches,
    record_cache_root,
    reduce_folder,
)
from .cache_urls import resolve_cache_url

logger = logging.getLogger(__name__)

# Cache prefixes shared across studies -- never study-owned, never a candidate.
# Kept in sync with ``scripts/migrate_neuralreports.py``'s ``SHARED_PREFIXES``.
SHARED_PREFIXES: tuple[str, ...] = ("neuralset.extractors", "neuralyze.")

# Study-class name embedded in a top-level cache dir name.  Three shapes occur
# live: a wrapper-step namespace (``pkg.mod.ClassName._method,version``), a
# direct ``[study.]name=ClassName`` config uid, and a render-step
# ``...,study=ClassName,...`` uid.
_CLASSNAME_WRAPPER_RE = re.compile(r"^(?:[a-zA-Z0-9_]+\.)+([A-Za-z0-9]+)\._[a-zA-Z_]+,")
_CLASSNAME_NAME_RE = re.compile(r"(?:^|,)(?:study\.)?name=([A-Za-z0-9]+)")
_CLASSNAME_STUDY_RE = re.compile(r"(?:^|,)study=([A-Za-z0-9]+)")

# The ``,query=...`` marker distinguishing a tier-subset folder from canonical.
_QUERY_MARKER = re.compile(r"(?:^|,)query=")


def study_name_for(entry: str) -> str | None:
    """Return the lowercased study-class name encoded in a cache dir name.

    Recognises the three live naming shapes (wrapper-step, ``name=`` config uid,
    and ``study=`` render-step uid); returns ``None`` when none match, so an
    unattributable folder is never mistaken for a study.
    """
    m = _CLASSNAME_WRAPPER_RE.match(entry)
    if m:
        return m.group(1).lower()
    m = _CLASSNAME_NAME_RE.search(entry)
    if m:
        return m.group(1).lower()
    m = _CLASSNAME_STUDY_RE.search(entry)
    if m:
        return m.group(1).lower()
    return None


def is_shared_prefix(entry: str) -> bool:
    """Whether *entry* is a cross-study shared cache (never a candidate)."""
    return any(entry.startswith(p) for p in SHARED_PREFIXES)


def query_suffix(entry: str) -> str | None:
    """Return the ``query=...`` clause of a tier-subset folder, else ``None``.

    A canonical (query-stripped) folder has no ``,query=`` marker; a tier-subset
    folder embeds the pandas query (up to the trailing ``-<hash>``).  The raw
    substring is enough to tell canonical from subset and to group siblings.
    """
    marker = _QUERY_MARKER.search(entry)
    return entry[marker.end() :] if marker is not None else None


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# ---------------------------------------------------------------------------
# data model
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class CacheDirInfo:
    """One top-level entry directly under the cache root.

    ``size_bytes`` is measured lazily: :func:`enumerate_cache_dirs` leaves it
    ``None`` and :meth:`size` walks the tree only on first access (memoising the
    result).  This avoids the recursive :func:`dir_size` walk for entries that
    are classified into non-deletion buckets (``shared`` / ``other`` /
    ``skipped``) and whose size the dry-run text report never renders -- only
    ``--json`` (which reads every bucket's size) or the candidate/referenced
    tallies pay for the walk, and only for the entries they actually report.
    Callers pass an explicit ``size_bytes`` only when the value is already known
    (e.g. tests); otherwise read via :meth:`size`, never the raw field.
    """

    name: str
    path: Path
    mtime: float
    kind: str  # "study" | "shared" | "other"
    study: str | None = None
    query: str | None = None  # None -> canonical; else the query clause
    size_bytes: int | None = None  # None -> measured lazily by ``size()``

    def size(self) -> int:
        """Recursive size in bytes, measured (and memoised) on first access."""
        if self.size_bytes is None:
            self.size_bytes = dir_size(self.path)
        return self.size_bytes

    @property
    def is_canonical(self) -> bool:
        return self.kind == "study" and self.query is None


@dataclasses.dataclass
class BranchDirInfo:
    """A per-subject ``ScatterDataset`` branch folder inside a study folder."""

    name: str
    path: Path
    size_bytes: int
    mtime: float


@dataclasses.dataclass
class SupersededSnapshot:
    """A report snapshot a newer run of the same key has replaced.

    ``files`` includes its HTML, record, and any uniquely referenced native
    presentation asset directory and any tracked single-file HTML, so quarantine
    retires the snapshot whole. Its ownership
    claims are not lost with it: every run merges the previous snapshot's into
    its own (:func:`neuralreport.cache_graph.merge_owned`), so the latest
    record already carries them.
    """

    key: str
    stamp: str
    record_path: Path
    files: list[Path]
    size_bytes: int


@dataclasses.dataclass
class ReferencedSet:
    """What the generated reports actually link to / describe."""

    # Top-level cache dir names any record's figure/report URL resolves into,
    # unioned with the ``cache_deps.top_level`` graph entries.
    top_level_dirs: set[str] = dataclasses.field(default_factory=set)
    # Lowercased study names that have at least one generated report.
    study_names: set[str] = dataclasses.field(default_factory=set)
    # Cache-relative posix paths of per-subject scatter branches the reports'
    # ``cache_deps`` graphs list (the branches to keep).
    branch_paths: set[str] = dataclasses.field(default_factory=set)
    # Top-level study dir names that have at least one observed branch in a
    # ``cache_deps`` graph (so branch-level shaking is trustworthy there).
    graph_covered_dirs: set[str] = dataclasses.field(default_factory=set)
    # Lowercased study names whose report emitted a ``cache_deps`` dependency
    # graph; these are judged authoritatively (no name heuristics).  A reported
    # study *not* here emitted no graph and is kept best-effort.
    graph_studies: set[str] = dataclasses.field(default_factory=set)
    # Top-level dir names a live report references whose dependency graph is
    # not known complete (``cache_deps.complete`` unset: the branch lookup or
    # snapshot failed, or the run failed).  Its branch references may be
    # missing, so no branch under these dirs is ever judged.
    partial_graph_dirs: set[str] = dataclasses.field(default_factory=set)
    # Lowercased study names of those reports (their own ``study`` plus the
    # study every dir they reference is attributed to): a failed lookup may
    # have missed branches under *any* of the study's dirs, not only the ones
    # it observed, so no branch in a dir attributed to these studies is judged.
    partial_studies: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class TreeShakeReport:
    """The partition of the cache into keep / candidate / excluded buckets."""

    referenced: list[CacheDirInfo] = dataclasses.field(default_factory=list)
    # Study dirs no live report references.  The cache may be shared, so these
    # can be another project's: listed, never a candidate.
    not_owned: list[CacheDirInfo] = dataclasses.field(default_factory=list)
    needs_migration: list[CacheDirInfo] = dataclasses.field(default_factory=list)
    shared_excluded: list[CacheDirInfo] = dataclasses.field(default_factory=list)
    skipped: list[CacheDirInfo] = dataclasses.field(default_factory=list)
    # Stale per-subject branch folders inside referenced studies that the
    # ownership record covers (the only candidates).
    orphaned_branches: list[BranchDirInfo] = dataclasses.field(default_factory=list)
    # Stale branches the record does not cover: never a candidate.
    unowned_stale_branches: list[BranchDirInfo] = dataclasses.field(default_factory=list)
    # Report snapshots a newer run of the same key replaced (candidates): their
    # HTML and record, in the output dir rather than the cache.
    superseded_snapshots: list[SupersededSnapshot] = dataclasses.field(
        default_factory=list
    )
    # Where those snapshots live, set alongside them: quarantine destinations
    # mirror the path each one has under it.
    output_dir: Path | None = None

    def candidate_bytes(self) -> int:
        """Total reclaimable bytes across the candidate buckets."""
        return sum(b.size_bytes for b in self.orphaned_branches) + sum(
            s.size_bytes for s in self.superseded_snapshots
        )


# ---------------------------------------------------------------------------
# enumeration
# ---------------------------------------------------------------------------


def enumerate_cache_dirs(cache_dir: str | Path) -> list[CacheDirInfo]:
    """List and classify every top-level entry directly under *cache_dir*."""
    cache_dir = Path(cache_dir).expanduser()
    out: list[CacheDirInfo] = []
    if not cache_dir.is_dir():
        return out
    for child in sorted(cache_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if is_shared_prefix(name):
            kind, study, query = "shared", None, None
        else:
            study = study_name_for(name)
            if study is None:
                kind, query = "other", None
            else:
                kind = "study"
                query = query_suffix(name)
        out.append(
            CacheDirInfo(
                name=name,
                path=child,
                mtime=_mtime(child),
                kind=kind,
                study=study,
                query=query,
                # size_bytes left unset -> measured lazily via CacheDirInfo.size()
                # only if/when this entry's size is actually reported.
            )
        )
    return out


def enumerate_subject_branches(study_dir: str | Path) -> list[BranchDirInfo]:
    """Find the per-subject ``ScatterDataset`` branch folders inside a study dir.

    A branch folder is what :func:`neuralreport.cache_graph.is_branch_dir`
    recognises: an exca step folder (its own ``cache/`` plus a ``uid.yaml``
    listing the scatter step) holding a scatter's gathered result or its body's
    per-subject results.  Branches do not nest,
    so the first one found on any path is the reclaim unit; each is returned
    once.  ``cache/`` payload folders are not walked, and *study_dir* itself
    (a top-level dir) is never a branch.
    """
    study_dir = Path(study_dir).expanduser()
    if not study_dir.is_dir():
        return []
    seen: dict[Path, BranchDirInfo] = {}
    for dirpath, dirnames, _filenames in os.walk(study_dir, followlinks=False):
        p = Path(dirpath)
        # A step's ``cache/`` holds payloads, never another step: skip the walk.
        dirnames[:] = [d for d in dirnames if d != "cache"]
        if p == study_dir or p in seen:
            continue
        if is_branch_dir(p):
            seen[p] = BranchDirInfo(
                name=p.name,
                path=p,
                size_bytes=dir_size(p),
                mtime=_mtime(p),
            )
            # Don't descend into a branch we've already accounted for.
            dirnames[:] = []
    return sorted(seen.values(), key=lambda b: b.path.as_posix())


# ---------------------------------------------------------------------------
# referenced set (per-report records)
# ---------------------------------------------------------------------------


def collect_referenced(
    output_dir: str | Path, cache_dir: str | Path | None = None
) -> ReferencedSet:
    """Collect the cache entries the generated reports reference, from records.

    Reads the latest snapshot of each study/task/tier under *output_dir* and
    exact source snapshots reachable from live presentations. Records built
    against another cache root (``cache_deps.cache_root``) are skipped.
    Cache that only an unreferenced superseded snapshot depended on becomes
    reclaimable, the same as cache left behind by a config change.
    For every live snapshot, records:

    * the lowercased ``study`` name (a study with a live report is referenced);
    * the top-level cache dir every ``figures``/``primary`` URL resolves into
      (each URL is report-relative, e.g. ``.cache/<topdir>/.../decoding.svg``;
      resolving it against *output_dir* and taking the first path component
      under *cache_dir* yields the owning top-level dir, robust to the cache
      living outside *output_dir*);
    * the authoritative ``cache_deps`` dependency graph the build recorded
      (:func:`neuralreport.cache_graph.snapshot_dependencies`): its ``top_level``
      entries are added to the referenced dirs, its ``branches`` become the
      per-subject scatter branches to keep, the study is marked ``graph_studies``
      (judged authoritatively, no heuristics), and each observed branch's study
      dir is flagged ``graph_covered`` so branch-level shaking runs only there;
      a record whose graph is not marked ``complete`` instead flags every dir
      it references as ``partial_graph_dirs`` and its study (plus the study of
      each such dir) as ``partial_studies``, where no branch is judged.
    """
    output_dir = Path(output_dir).expanduser()
    cache_dir = resolve_cache_dir(output_dir, cache_dir)
    ref = ReferencedSet()
    cache_root = cache_dir.resolve()
    latest, superseded = split_snapshots(
        output_dir, exclude=cache_dir, strict_records=True
    )
    snapshots, _records = source_snapshot_closure(
        output_dir, latest, [*latest, *superseded]
    )
    for snapshot in snapshots:
        data = snapshot.index
        record = snapshot.record
        report = snapshot.report
        root = record_cache_root(record)
        if root is not None and root != cache_root_id(cache_root):
            # Built against another cache root: its cache-relative paths say
            # nothing about this one.  (A record with no recorded root is kept:
            # extra references only ever keep more.)
            continue
        # A report path escaping the output dir is never probed; its record is
        # kept as live (extra references only ever keep more).
        study = data.get("study")
        if isinstance(study, str) and study:
            ref.study_names.add(study.lower())
        urls: list[str] = []
        figures = data.get("figures") or {}
        if isinstance(figures, dict):
            urls.extend(u for u in figures.values() if isinstance(u, str))
        primary = data.get("primary")
        if isinstance(primary, str):
            urls.append(primary)
        # Figure URLs are relative to the report's own dir (a per-study
        # ``<slug>/`` subfolder makes them ``../.cache/...``), so resolve them
        # against that dir, not the output root.
        report_dir = output_dir / posixpath.dirname(report)
        record_tops: set[str] = set()
        for url in urls:
            top = _top_level_dir_for_url(url, report_dir, cache_root, output_dir)
            if top is not None:
                record_tops.add(top)

        # Authoritative dependency graph emitted by the build.  A study that
        # emitted one is judged by the graph alone; a study without one is kept
        # best-effort via the name heuristics below.
        deps = data.get("cache_deps")
        if isinstance(deps, dict):
            tops = deps.get("top_level") or []
            branches = deps.get("branches") or []
        else:
            tops, branches = [], []
        if tops or branches:
            if isinstance(study, str) and study:
                ref.graph_studies.add(study.lower())
            for top in tops:
                if isinstance(top, str) and top:
                    record_tops.add(top)
            for branch in branches:
                if isinstance(branch, str) and branch:
                    ref.branch_paths.add(branch)
                    head = branch.split("/", 1)[0]
                    if head:
                        record_tops.add(head)
                        ref.graph_covered_dirs.add(head)
        ref.top_level_dirs |= record_tops
        if not (isinstance(deps, dict) and deps.get("complete") is True):
            # A partial snapshot (e.g. a failed branch lookup) may omit
            # branches this live report uses, in any of its study's dirs:
            # never judge any under its dirs or its study's.
            ref.partial_graph_dirs |= record_tops
            if isinstance(study, str) and study:
                ref.partial_studies.add(study.lower())
            ref.partial_studies |= {
                name for top in record_tops if (name := study_name_for(top))
            }
    return ref


def collect_superseded_snapshots(
    output_dir: str | Path, cache_dir: str | Path | None = None
) -> list[SupersededSnapshot]:
    """The report snapshots under *output_dir* a newer run has replaced.

    One entry per superseded snapshot (see
    :func:`neuralreport._snapshots.split_snapshots`), carrying the report HTML,
    record, tracked single-file HTML, and uniquely referenced native presentation
    asset directory. These live in the output dir, not the cache, and
    are the only candidates outside it. Latest snapshots and exact sources
    reachable from live presentations are never candidates.
    """
    output_dir = Path(output_dir).expanduser()
    cache_dir = resolve_cache_dir(output_dir, cache_dir)
    latest, superseded = split_snapshots(
        output_dir, exclude=cache_dir, strict_records=True
    )
    available = [*latest, *superseded]
    _snapshots, protected = source_snapshot_closure(output_dir, latest, available)
    asset_paths: dict[Path, Path] = {}
    single_file_paths: dict[Path, Path] = {}
    companions_known = True
    for snapshot in available:
        try:
            assets = presentation_companion_path(
                output_dir, snapshot, "presentation_assets"
            )
            single_file = presentation_companion_path(
                output_dir, snapshot, "single_file_report"
            )
        except ValueError as exc:
            logger.warning(
                "Skipping presentation asset cleanup and single file report cleanup: %s",
                exc,
            )
            companions_known = False
            continue
        if assets is not None:
            asset_paths[snapshot.record_path] = assets
        if single_file is not None:
            single_file_paths[snapshot.record_path] = single_file
    out: list[SupersededSnapshot] = []
    for snapshot in superseded:
        if snapshot.record_path in protected:
            continue
        files = [snapshot.report_path, snapshot.record_path]
        other_paths = [
            path
            for other in available
            if other.record_path != snapshot.record_path
            for path in (
                other.report_path,
                other.record_path.resolve(),
                asset_paths.get(other.record_path),
                single_file_paths.get(other.record_path),
            )
            if path is not None
        ]
        single_file = single_file_paths.get(snapshot.record_path)
        if (
            companions_known
            and single_file is not None
            and not single_file.is_symlink()
            and single_file.is_file()
            and not any(
                single_file == path or single_file.is_relative_to(path)
                for path in other_paths
            )
        ):
            files.append(single_file)
        asset_root = snapshot.report_path.with_name(snapshot.report_path.stem + ".assets")
        assets = asset_paths.get(snapshot.record_path)
        if (
            companions_known
            and assets == asset_root / "_static"
            and not asset_root.is_symlink()
            and asset_root.is_dir()
            and not any(
                path.is_relative_to(asset_root) or asset_root.is_relative_to(path)
                for path in other_paths
            )
        ):
            files.append(asset_root)
        out.append(
            SupersededSnapshot(
                key=snapshot.key,
                stamp=snapshot.stamp,
                record_path=snapshot.record_path,
                files=files,
                size_bytes=sum(dir_size(f) for f in files),
            )
        )
    return out


def _top_level_dir_for_url(
    url: str, report_dir: Path, cache_root: Path, output_dir: Path
) -> str | None:
    """Map a report-relative figure URL to its top-level cache dir name.

    *report_dir* is the directory the report HTML lives in (the base the URL is
    relative to; a per-study ``<slug>/`` subfolder of the output dir, or the
    output dir itself for flat reports).  A URL under the virtual ``_cache/``
    prefix of *output_dir* stands for *cache_root* (see
    :func:`neuralreport.cache_urls.served_path`).  Returns ``None`` when the URL
    does not resolve to something under *cache_root* (e.g. an absolute http URL
    or a figure written outside the cache), so only genuine cache references
    contribute.
    """
    if not url or "://" in url:
        return None
    try:
        target = resolve_cache_url(url, report_dir, output_dir, cache_root)
        if target is None:
            return None
        rel = target.relative_to(cache_root)
    except (ValueError, OSError, RuntimeError):
        return None
    parts = rel.parts
    return parts[0] if parts else None


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------


def _judgeable_tops(
    cache_dirs: list[CacheDirInfo], referenced: ReferencedSet
) -> set[str]:
    """Top-level study dirs under which an owned branch may be judged at all.

    The study-level gates of :func:`diff_cache`'s owned-branch rule exclude
    migration-marked parents, graph-less studies and partial live graphs.
    """
    groups: dict[str, list[CacheDirInfo]] = {}
    for info in cache_dirs:
        if info.kind == "study" and info.study is not None:
            groups.setdefault(info.study, []).append(info)
    tops: set[str] = set()
    for study, infos in groups.items():
        referenced_study = study in referenced.study_names or any(
            i.name in referenced.top_level_dirs for i in infos
        )
        if referenced_study and study not in referenced.graph_studies:
            continue  # no graph: references unknown
        if study in referenced.partial_studies:
            continue
        has_canonical = any(info.is_canonical for info in infos)
        for info in infos:
            if info.query is not None and has_canonical:
                continue
            if info.name in referenced.partial_graph_dirs:
                continue
            tops.add(info.name)
    return tops


def _owned_branch_path(rel: str, cache_root: Path) -> Path | None:
    """The branch dir for *rel* if it exists inside the cache (no symlink
    escape or alias) and is still its own outermost unit, else ``None``."""
    path = contained_path(cache_root, rel)
    if (
        path is None
        or path != cache_root / rel
        or not path.is_dir()
        or reduce_folder(path / "cache", cache_root)[1] != rel
    ):
        return None
    try:
        with _output.open_existing_directory(cache_root, path) as fd:
            _output.read_bytes_at(
                fd, "uid.yaml", max_bytes=_output._CACHE_METADATA_MAX_BYTES
            )
    except (OSError, ValueError):
        return None
    return path


def _indexed_paths_are_safe(cache: Path, cache_fd: int) -> bool:
    json_budget = _output._CACHE_METADATA_MAX_BYTES

    def decode_json(data: bytes) -> tp.Any:
        def reject_constant(value: str) -> tp.NoReturn:
            raise ValueError(f"Invalid JSON metadata constant: {value}")

        return json.loads(data.decode("utf8"), parse_constant=reject_constant)

    def check(value: tp.Any, *, entry: bool = False) -> bool:
        nonlocal json_budget
        if isinstance(value, dict):
            type_name = value.get("#type")
            if "#type" in value:
                if (
                    not isinstance(type_name, str)
                    or type_name not in DumpContext.HANDLERS
                ):
                    return False
                if type_name == "Json" and "content" in value:
                    return True
                if type_name in {"Auto", "AutoPickle"}:
                    content = value.get("content")
                    if isinstance(content, dict) and "#type" in content:
                        if content.get("#type") != "Json":
                            return False
                        if "content" in content:
                            return check(content["content"])
                        offset, length = content.get("offset"), content.get("length")
                        name = content.get("filename")
                        if (
                            type(offset) is not int
                            or offset < 0
                            or type(length) is not int
                            or length <= 0
                        ):
                            return False
                        if length > json_budget:
                            raise ValueError(
                                "Auto JSON metadata exceeds the 8 MiB inspection limit"
                            )
                        if not isinstance(name, str) or not name.endswith(".data.jsonl"):
                            return False
                        relative = Path(name)
                        if (
                            len(relative.parts) != 2
                            or relative.parts[0] != DumpContext.DATA_DIR
                            or not check(content)
                        ):
                            return False
                        json_budget -= length
                        with _output.open_existing_directory(
                            cache_fd, relative.parent
                        ) as parent_fd:
                            data = _output.read_bytes_at(
                                parent_fd, relative.name, offset=offset, length=length
                            )
                        return check(decode_json(data))
            if "filename" in value and (entry or type_name is not None):
                name = value["filename"]
                if not isinstance(name, str) or not name or "\x00" in name:
                    return False
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    return False
                with _output.open_existing_directory(
                    cache_fd, relative.parent
                ) as parent_fd:
                    mode = os.stat(
                        relative.name, dir_fd=parent_fd, follow_symlinks=False
                    ).st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    return False
            return all(check(item) for item in value.values())
        if isinstance(value, list):
            return all(check(item) for item in value)
        return True

    with os.scandir(cache_fd) as entries:
        names = [entry.name for entry in entries if entry.name.endswith("-info.jsonl")]
    for name in names:
        data = _output.read_bytes_at(cache_fd, name, max_bytes=json_budget)
        json_budget -= len(data)
        for line in io.BytesIO(data):
            if line[:1] == b" " or not line.strip():
                continue
            record = decode_json(line)
            if (
                not isinstance(record, dict)
                or "#key" not in record
                or not check(record, entry=True)
            ):
                return False
    return os.path.samestat(os.fstat(cache_fd), cache.lstat())


def _branch_is_idle(branch: Path) -> bool:
    """Require claim-free metadata; a missing registry does not block older branches."""
    try:
        for directory, children, _files in os.walk(
            branch, followlinks=False, onerror=cache_graph._raise
        ):
            path = Path(directory)
            with _output.open_existing_directory(branch, path) as fd:
                with os.scandir(fd) as scan:
                    entries = list(scan)
                if any(entry.is_symlink() for entry in entries):
                    return False
                names = {entry.name for entry in entries}
                if names & {"inflight.db-journal", "inflight.db-shm", "inflight.db-wal"}:
                    return False
                if "cache" in children:
                    with _output.open_existing_directory(
                        branch, path / "cache"
                    ) as cache_fd:
                        with os.scandir(cache_fd) as indexes:
                            if any(
                                entry.is_symlink()
                                or (
                                    entry.name.endswith("-info.jsonl")
                                    and not stat.S_ISREG(
                                        entry.stat(follow_symlinks=False).st_mode
                                    )
                                )
                                for entry in indexes
                            ):
                                return False
                        if not _indexed_paths_are_safe(path / "cache", cache_fd):
                            return False
                if "inflight.db" in names:
                    data = _output.read_bytes_at(
                        fd, "inflight.db", max_bytes=_output._CACHE_METADATA_MAX_BYTES
                    )
                    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
                        conn.deserialize(data)
                        if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                            return False
                        if conn.execute(
                            "SELECT type FROM sqlite_schema WHERE name='inflight'"
                        ).fetchall() != [("table",)]:
                            return False
                        columns = [
                            tuple(row[1:])
                            for row in conn.execute("PRAGMA table_info(inflight)")
                        ]
                        if columns != [
                            ("item_uid", "TEXT", 0, None, 1),
                            ("token", "TEXT", 1, None, 0),
                            ("liveness", "TEXT", 1, None, 0),
                            ("claimed_at", "REAL", 1, None, 0),
                        ]:
                            return False
                        if (
                            conn.execute(
                                "SELECT item_uid, token, liveness, claimed_at FROM inflight LIMIT 1"
                            ).fetchone()
                            is not None
                        ):
                            return False
            children[:] = [name for name in children if name not in {"cache", "logs"}]
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.warning("Cannot verify idle branch %s: %s", branch, exc)
        return False
    return True


def diff_cache(
    cache_dirs: list[CacheDirInfo],
    referenced: ReferencedSet,
    *,
    cache_dir: str | Path | None = None,
    owned_branches: tp.Mapping[str, tp.Mapping[str, tp.AbstractSet[str]]] | None = None,
) -> TreeShakeReport:
    """Partition enumerated cache dirs into keep/candidate/excluded buckets.

    Study-level rule (grouping every top-level ``study`` dir by study name):

    * a study with **no** report at all (neither its name nor any of its
      folders referenced) -> all its folders are ``not_owned`` (never a
      candidate: in a shared cache they may be another project's);
    * a referenced study's ``,query=...`` folder that still has a canonical
      sibling -> ``needs_migration`` (skip; reconcile the per-subject caches
      first);
    * everything else for a referenced study -> ``referenced`` (kept).

    Subject-level rule (graph-driven, authoritative): inside a kept study dir
    that a report's ``cache_deps`` graph covers (its name in
    ``referenced.graph_covered_dirs``, i.e. the graph observed a branch there),
    any branch folder (:func:`enumerate_subject_branches`) whose cache-relative
    path is **not** in ``referenced.branch_paths`` is stale.  It is an
    ``orphaned_branch`` candidate (a stale config-version per-subject cache)
    only if *owned_branches* (the ownership record, see
    :func:`neuralreport.cache_graph.read_owned_branches`) lists it and every
    cache folder in it has its own claim holding all its current entries
    (:func:`neuralreport.cache_graph.is_owned_branch`); otherwise it is
    ``unowned_stale_branch`` and kept.  The default (empty) owns nothing, so no
    branch is a candidate.

    Owned-branch rule: every other recorded branch on disk that no live report
    references is judged the same way, wherever it sits -- including under a
    study dir no live report references any more, whose top-level dir stays
    ``not_owned`` (never a parent candidate). Branches under migration-marked
    parents, shared/unattributable dirs, studies still used by a graph-less
    report, or any dir a live report with a partial dependency graph
    references (``cache_deps.complete`` not set, e.g. its branch lookup
    failed; ``referenced.partial_graph_dirs``), or any dir attributed to that
    report's study (``referenced.partial_studies``: the lookup may have missed
    branches under dirs it never observed) are not judged -- by either rule.

    Best-effort rule: a referenced study whose report emitted **no**
    ``cache_deps`` graph (``study not in referenced.graph_studies``) is kept via
    name heuristics only, never shaken at branch level, and warned about --
    every run records a graph, so one missing means less is reclaimable until
    that report is re-run.  *cache_dir* is required to turn enumerated branch
    paths into the cache-relative form the graph records; without it branch
    shaking is skipped.
    """
    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else None
    owned_branches = owned_branches or {}
    report = TreeShakeReport()

    # Bucket the non-study kinds outright.
    study_dirs: list[CacheDirInfo] = []
    for info in cache_dirs:
        if info.kind == "shared":
            report.shared_excluded.append(info)
        elif info.kind == "other":
            report.skipped.append(info)
        else:
            study_dirs.append(info)

    # Group study dirs by study name so canonical + tier-subset siblings are
    # judged together.
    groups: dict[str, list[CacheDirInfo]] = {}
    for info in study_dirs:
        assert info.study is not None
        groups.setdefault(info.study, []).append(info)

    for study, infos in groups.items():
        referenced_study = study in referenced.study_names or any(
            i.name in referenced.top_level_dirs for i in infos
        )
        has_canonical = any(i.is_canonical for i in infos)
        if not referenced_study:
            # No report references this study at all.  Its dirs may be another
            # project's (same ``name=<Study>-<hash>`` shape), so never a
            # candidate.
            report.not_owned.extend(infos)
            continue

        # A referenced study with no dependency graph is kept best-effort by the
        # name heuristics; it is never shaken at branch level.
        if study not in referenced.graph_studies:
            logger.warning(
                "No dependency graph for %s; keeping its cache whole "
                "(re-run the report to shake it at branch level)",
                study,
            )

        kept: list[CacheDirInfo] = []
        for info in infos:
            if info.query is not None and has_canonical:
                # Leftover tier-subset folder that still shadows a canonical
                # sibling: migration's job, not ours.
                report.needs_migration.append(info)
            else:
                report.referenced.append(info)
                kept.append(info)

        # Subject-level shake, driven by the dependency graph.  Only shake
        # branches inside a kept dir the graph actually observed a branch for.
        if cache_root is None:
            continue
        for info in kept:
            if (
                info.name not in referenced.graph_covered_dirs
                or info.name in referenced.partial_graph_dirs
                or info.study in referenced.partial_studies
            ):
                continue
            for branch in enumerate_subject_branches(info.path):
                rel = _rel_posix(branch.path, cache_root)
                if rel is None or rel in referenced.branch_paths:
                    continue
                # Recorded, and every current entry is one we computed: a
                # branch another writer added entries to is not ours.
                if (
                    rel in owned_branches
                    and _branch_is_idle(branch.path)
                    and is_owned_branch(branch.path, owned_branches[rel])
                ):
                    report.orphaned_branches.append(branch)
                else:
                    report.unowned_stale_branches.append(branch)

    # Owned-branch shake, driven by the ownership record: a recorded branch no
    # live report references is stale wherever it sits, including under a study
    # dir no live report references any more (e.g. a study-level config change
    # moved the report to a new top-level dir).  The top-level dir itself is
    # never a candidate. Migration parents, shared/unattributable dirs,
    # graph-less studies and partial live graphs remain protected.
    if cache_root is not None:
        judgeable = _judgeable_tops(study_dirs, referenced)
        judged = {
            _rel_posix(b.path, cache_root)
            for b in (*report.orphaned_branches, *report.unowned_stale_branches)
        }
        for rel in sorted(owned_branches):
            if (
                rel in judged
                or rel in referenced.branch_paths
                or rel.split("/", 1)[0] not in judgeable
            ):
                continue
            # Only an existing branch inside the cache (no symlink escape) that
            # is still its own outermost unit.
            path = _owned_branch_path(rel, cache_root)
            if path is None:
                continue
            branch = BranchDirInfo(
                name=path.name, path=path, size_bytes=dir_size(path), mtime=_mtime(path)
            )
            if _branch_is_idle(path) and is_owned_branch(path, owned_branches[rel]):
                report.orphaned_branches.append(branch)
            else:
                report.unowned_stale_branches.append(branch)

    return report


def _rel_posix(path: Path, cache_root: Path) -> str | None:
    """Cache-relative posix path for *path*, or ``None`` when not under root."""
    try:
        return path.resolve().relative_to(cache_root).as_posix()
    except (ValueError, OSError, RuntimeError):
        return None


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def report_to_dict(report: TreeShakeReport) -> dict[str, tp.Any]:
    """A JSON-serializable view of *report* (for ``--json``)."""

    def _dir(info: CacheDirInfo) -> dict[str, tp.Any]:
        return {
            "name": info.name,
            "path": str(info.path),
            "size_bytes": info.size(),
            "study": info.study,
            "query": info.query,
        }

    def _branch(b: BranchDirInfo) -> dict[str, tp.Any]:
        return {"name": b.name, "path": str(b.path), "size_bytes": b.size_bytes}

    def _snapshot(s: SupersededSnapshot) -> dict[str, tp.Any]:
        return {
            "key": s.key,
            "stamp": s.stamp,
            "files": [str(f) for f in s.files],
            "size_bytes": s.size_bytes,
        }

    return {
        "referenced": [_dir(i) for i in report.referenced],
        "not_owned": [_dir(i) for i in report.not_owned],
        "orphaned_branches": [_branch(b) for b in report.orphaned_branches],
        "unowned_stale_branches": [_branch(b) for b in report.unowned_stale_branches],
        "superseded_snapshots": [_snapshot(s) for s in report.superseded_snapshots],
        "needs_migration": [_dir(i) for i in report.needs_migration],
        "shared_excluded": [_dir(i) for i in report.shared_excluded],
        "skipped": [_dir(i) for i in report.skipped],
        "summary": {
            "candidate_bytes": report.candidate_bytes(),
            "n_not_owned": len(report.not_owned),
            "n_orphaned_branches": len(report.orphaned_branches),
            "n_unowned_stale_branches": len(report.unowned_stale_branches),
            "n_superseded_snapshots": len(report.superseded_snapshots),
            "n_needs_migration": len(report.needs_migration),
            "n_referenced": len(report.referenced),
            "n_shared_excluded": len(report.shared_excluded),
            "n_skipped": len(report.skipped),
        },
    }


def render_treeshake_report(report: TreeShakeReport) -> str:
    """Render a human-readable dry-run report."""
    lines: list[str] = []
    total_ref = sum(i.size() for i in report.referenced)

    if report.orphaned_branches:
        lines.append(
            "Orphaned per-subject branches (stale config version, owned) -- candidates:"
        )
        for b in sorted(
            report.orphaned_branches, key=lambda b: b.size_bytes, reverse=True
        ):
            lines.append(f"  {human_bytes(b.size_bytes):>10}  {b.path}")
        lines.append("")

    if report.unowned_stale_branches:
        lines.append(
            "Stale per-subject branches not covered by the ownership record "
            "(another project's, or written before the record existed) -- kept:"
        )
        for b in sorted(report.unowned_stale_branches, key=lambda b: b.path.as_posix()):
            lines.append(f"  {human_bytes(b.size_bytes):>10}  {b.path}")
        lines.append("")

    if report.superseded_snapshots:
        lines.append(
            "Superseded report snapshots (a newer run of the same study/task/tier "
            "replaced them) -- candidates:"
        )
        for s in sorted(
            report.superseded_snapshots, key=lambda s: (s.key, s.stamp), reverse=True
        ):
            lines.append(
                f"  {human_bytes(s.size_bytes):>10}  {s.key} @ {s.stamp or 'unstamped'}"
            )
        lines.append("")

    if report.not_owned:
        # Names only: these may be other projects' (large) caches, and walking
        # them for a size nobody can reclaim here is wasted I/O.
        lines.append(
            "Not owned (study dirs no report references; may be another "
            "project's) -- never candidates:"
        )
        for info in sorted(report.not_owned, key=lambda i: i.name):
            lines.append(f"  {info.name}")
        lines.append("")

    if report.needs_migration:
        lines.append(
            "Needs migration (tier-subset folder shadowing a canonical sibling); "
            "reconcile the per-subject caches first:"
        )
        for info in sorted(report.needs_migration, key=lambda i: i.name):
            lines.append(f"  {human_bytes(info.size()):>10}  {info.name}")
        lines.append("")

    lines.append("Summary:")
    lines.append(
        f"  referenced:          {len(report.referenced)} dir(s), "
        f"{human_bytes(total_ref)}"
    )
    lines.append(
        f"  orphaned branches:   {len(report.orphaned_branches)} branch(es), "
        f"{human_bytes(sum(b.size_bytes for b in report.orphaned_branches))}"
    )
    lines.append(
        f"  unowned stale:       {len(report.unowned_stale_branches)} branch(es)"
    )
    lines.append(
        f"  superseded reports:  {len(report.superseded_snapshots)} snapshot(s), "
        f"{human_bytes(sum(s.size_bytes for s in report.superseded_snapshots))}"
    )
    lines.append(f"  not owned:           {len(report.not_owned)} dir(s)")
    lines.append(f"  needs migration:     {len(report.needs_migration)} dir(s)")
    lines.append(f"  shared (excluded):   {len(report.shared_excluded)} dir(s)")
    lines.append(f"  skipped:             {len(report.skipped)} dir(s)")
    lines.append("")
    lines.append(
        f"  TOTAL reclaimable (dry run): {human_bytes(report.candidate_bytes())} "
        "-- nothing was deleted."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# quarantine (move aside, never hard-delete)
# ---------------------------------------------------------------------------

# Name of the quarantine folder created directly under the cache root by
# default.  Its name never matches ``study_name_for`` (no ``name=``/``study=``
# clause, no wrapper-step shape), so a re-run of :func:`enumerate_cache_dirs`
# classifies it ``kind="other"`` -> bucketed ``skipped`` -> never a candidate,
# and it recurses no further than that top-level entry.
DEFAULT_QUARANTINE_DIRNAME = "_quarantined"


@dataclasses.dataclass
class QuarantineMove:
    """One planned (or applied) move of a candidate out of the live cache."""

    src: Path
    dest: Path
    kind: str  # "orphaned_branch" | "superseded_snapshot"
    size_bytes: int


def quarantine_root_for(
    cache_dir: str | Path, quarantine_dir: str | Path | None = None
) -> Path:
    """Resolve the configured parent, but do not follow a quarantine-root link."""
    if quarantine_dir is None:
        return Path(cache_dir).expanduser().resolve() / DEFAULT_QUARANTINE_DIRNAME
    path = Path(os.path.abspath(Path(quarantine_dir).expanduser()))
    return path.parent.resolve() / path.name


def plan_quarantine(
    report: TreeShakeReport,
    cache_dir: str | Path,
    quarantine_dir: str | Path | None = None,
) -> list[QuarantineMove]:
    """Turn a :class:`TreeShakeReport`'s candidates into concrete move plans.

    Only the two candidate buckets :meth:`TreeShakeReport.candidate_bytes`
    counts are ever planned: ``orphaned_branches`` (stale branches the
    ownership record covers) and ``superseded_snapshots`` (reports a newer run
    of the same key replaced).  ``not_owned`` / ``unowned_stale_branches`` may
    be another project's caches and are never moved; ``needs_migration`` parents
    and their branches are excluded too.

    Each orphaned branch is moved to
    ``<quarantine_root>/<cache-relative-path>``, preserving the
    ``<study-dir>/<branch>`` nesting so branches from same-named studies never
    collide and the original location is obvious if it needs restoring.  A
    superseded snapshot's files go under ``<quarantine_root>/_reports/`` at
    their output-relative path, keeping them clear of the cache mirror.

    Branches move before snapshots, so a snapshot is only retired once the
    cache it alone held has gone with it.

    Does not touch the filesystem; pair with :func:`apply_quarantine` to
    actually move anything.
    """
    cache_root = Path(cache_dir).expanduser().resolve()
    quarantine_root = quarantine_root_for(cache_root, quarantine_dir)
    moves: list[QuarantineMove] = []
    for branch in report.orphaned_branches:
        rel = _rel_posix(branch.path, cache_root)
        dest = quarantine_root / rel if rel is not None else quarantine_root / branch.name
        moves.append(
            QuarantineMove(
                src=branch.path,
                dest=dest,
                kind="orphaned_branch",
                size_bytes=branch.size_bytes,
            )
        )
    moves.extend(_plan_snapshot_moves(report, quarantine_root / "_reports"))
    return moves


def _plan_snapshot_moves(
    report: TreeShakeReport, reports_root: Path
) -> list[QuarantineMove]:
    """Plan one move per file of each superseded snapshot, under *reports_root*.

    Needs ``report.output_dir`` to mirror the layout (``<slug>/<file>``); a
    report built without one (a bare :func:`diff_cache` result) has no
    snapshots to plan anyway.
    """
    if report.output_dir is None:
        return []
    output_root = report.output_dir.expanduser().resolve()
    moves: list[QuarantineMove] = []
    for snapshot in report.superseded_snapshots:
        for path in snapshot.files:
            rel = _rel_posix(path, output_root)
            moves.append(
                QuarantineMove(
                    src=path,
                    dest=reports_root / (rel if rel is not None else path.name),
                    kind="superseded_snapshot",
                    size_bytes=dir_size(path),
                )
            )
    return moves


@writes_shared_outputs
def apply_quarantine(
    moves: list[QuarantineMove],
    cache_dir: str | Path,
    *,
    output_dir: str | Path,
    quarantine_dir: str | Path,
    writers_stopped: bool = False,
) -> list[QuarantineMove]:
    """Move candidates into the designated quarantine, preserving their paths.

    All three roots are required. Reject a plan with invalid paths before any
    moves; recheck source eligibility and destination paths during execution.
    Missing or no longer eligible sources and occupied destinations are skipped.

    Branch moves require ``writers_stopped=True``. This is an operator
    acknowledgment, not a lock. Keep the quarantine tree under operator control
    and don't modify it while executing the plan.
    """
    if (
        any(move.kind == "orphaned_branch" for move in moves)
        and writers_stopped is not True
    ):
        raise PermissionError(
            "Cache-branch quarantine requires --writers-stopped (writers_stopped=True): "
            "stop all writers sharing this cache for the entire operation. "
            "This acknowledgment does not provide atomic writer exclusion."
        )
    cache_root = Path(cache_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve(strict=True)
    quarantine_root = quarantine_root_for(cache_root, Path(quarantine_dir))
    if (
        quarantine_root.is_symlink()
        or cache_root.is_relative_to(quarantine_root)
        or output_root.is_relative_to(quarantine_root)
    ):
        raise ValueError("Quarantine root must not be a symlink or contain a live root")

    for move in moves:
        _quarantine.destination_path(move, cache_root, output_root, quarantine_root)
    kinds = {move.kind for move in moves}
    checks: dict[str, tp.Callable[[Path], bool]] = {}
    if "orphaned_branch" in kinds:
        checks["orphaned_branch"] = _reclaimable_checker(cache_root, output_root)
    if "superseded_snapshot" in kinds:
        checks["superseded_snapshot"] = _superseded_checker(output_root, cache_root)

    applied = _quarantine.move_candidates(
        moves,
        checks=checks,
        cache_root=cache_root,
        output_root=output_root,
        quarantine_root=quarantine_root,
    )
    moved = [
        rel
        for move in applied
        if move.kind == "orphaned_branch"
        and (rel := _rel_posix(move.src, cache_root)) is not None
    ]
    if moved:
        prune_owned_branches(output_root, cache_root, moved)
    return applied


def _reclaimable_checker(
    cache_dir: str | Path, output_dir: str | Path
) -> tp.Callable[[Path], bool]:
    """Build the execute-time recheck for one :func:`apply_quarantine` call.

    Once per call, from fresh state: the records are read (references and
    ownership) and the study-level gates of :func:`diff_cache` recomputed from
    a fresh cache scan (:func:`_judgeable_tops`: study references,
    graph-less studies, partial graphs). The
    returned check then re-validates only the target branch, right before its
    move: still inside a judgeable dir, still an existing outermost branch, not
    referenced, idle, and owned (:func:`neuralreport.cache_graph.is_owned_branch`
    against its current contents).
    """
    cache_root = Path(cache_dir).expanduser().resolve()
    referenced = collect_referenced(output_dir, cache_root)
    owned = read_owned_branches(output_dir, cache_root)
    judgeable = _judgeable_tops(enumerate_cache_dirs(cache_root), referenced)

    def _check(branch: Path) -> bool:
        rel = _rel_posix(branch, cache_root)
        if (
            rel is None
            or rel.split("/", 1)[0] not in judgeable
            or rel in referenced.branch_paths
            or rel not in owned
        ):
            return False
        path = _owned_branch_path(rel, cache_root)
        return (
            path is not None
            and _branch_is_idle(path)
            and is_owned_branch(path, owned[rel])
        )

    return _check


def _superseded_checker(
    output_dir: str | Path, cache_dir: str | Path
) -> tp.Callable[[Path], bool]:
    """Build the execute-time recheck for superseded-snapshot moves.

    The set of snapshots still superseded is read once, before anything moves:
    a snapshot loses its own files as the plan is applied, and
    :func:`collect_superseded_snapshots` would then no longer see it.  A path
    missing from that set was either never superseded or has become the latest
    (its successor was deleted since the plan), and is left alone.
    """
    live = {
        path.resolve()
        for snapshot in collect_superseded_snapshots(output_dir, cache_dir)
        for path in snapshot.files
    }

    def _check(path: Path) -> bool:
        return path.resolve() in live

    return _check


def quarantine_to_dict(moves: list[QuarantineMove]) -> list[dict[str, tp.Any]]:
    """JSON-serializable view of quarantine moves (for ``--json --execute``)."""
    return [
        {
            "src": str(m.src),
            "dest": str(m.dest),
            "kind": m.kind,
            "size_bytes": m.size_bytes,
        }
        for m in moves
    ]


def render_quarantine_plan(moves: list[QuarantineMove], *, applied: bool) -> str:
    """Human-readable summary of a quarantine plan (or its execution)."""
    if not moves:
        return "Nothing to quarantine."
    verb = "Moved" if applied else "Would move"
    total = sum(m.size_bytes for m in moves)
    lines = [f"{verb} {len(moves)} candidate(s), {human_bytes(total)}:"]
    for m in sorted(moves, key=lambda m: m.size_bytes, reverse=True):
        lines.append(f"  {human_bytes(m.size_bytes):>10}  [{m.kind}] {m.src} -> {m.dest}")
    if not applied:
        lines.append("\nDry run -- pass --execute to actually quarantine these.")
    return "\n".join(lines)


@writes_shared_outputs
def run_treeshake(
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
) -> TreeShakeReport:
    """Build the full dry-run :class:`TreeShakeReport` for a cache root.

    Enumerates the cache, collects the referenced set (the latest snapshot of
    each key plus exact presentation sources and their dependency graphs) and
    the ownership record (over all records under *output_dir*), and diffs them.
    Branch-level shaking is driven entirely by the graph and the record: no
    chain re-execution, no dependency on any one-off migration script.  The
    superseded report snapshots under *output_dir* are collected alongside, the
    one candidate bucket that is not cache.
    """
    output_dir = Path(output_dir).expanduser()
    cache_dir = resolve_cache_dir(output_dir, cache_dir)
    cache_dirs = enumerate_cache_dirs(cache_dir)
    referenced = collect_referenced(output_dir, cache_dir)
    report = diff_cache(
        cache_dirs,
        referenced,
        cache_dir=cache_dir,
        owned_branches=read_owned_branches(output_dir, cache_dir),
    )
    report.superseded_snapshots = collect_superseded_snapshots(output_dir, cache_dir)
    report.output_dir = output_dir
    return report
