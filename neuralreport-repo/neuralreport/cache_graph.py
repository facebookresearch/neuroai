# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Record the concrete cache artifacts a report build depends on, by observation.

A validation run touches many exca caches (the study events + per-subject
scatter branches of the decoding/encoding chains, the per-timeline parquet
loader, and the rendered figure/section directories).  Their on-disk paths are
config-hash UIDs, so *reverse*-engineering "which report needs which cache dir"
from directory names is lossy (see :mod:`neuralreport.treeshake`'s name
heuristics), and *forward*-resolving them from the built objects couples to
private, fast-moving ``exca`` branch-keying internals.

Instead this module records the dependency graph by **observing the cache**:
every exca cache folder is created and accessed through
:class:`exca.cachedict.CacheDict` (which carries ``self.folder``).
:func:`record_cache_usage` installs a scoped observer on that class for the
duration of a build; every folder a ``CacheDict`` is constructed for or reads /
writes / checks is collected.  :func:`snapshot_dependencies` then reduces the
collected folders to cache-relative paths, which
:func:`neuralreport.runner._run_single_task` stores in the report's record
(``<stem>.summary.json`` next to it) under ``cache_deps``.  The tree-shaker trusts
that graph (authoritative) and falls back to name heuristics only for reports
that predate it.

The cache may be shared with other projects, so ownership is recorded from a
writer-specific signal, never inferred from names or folder appearance: the
items this process **dispatched for computation** after winning exca's
in-flight claim for them (:func:`claim_written_branches`).  Those of them now
present are recorded, per enclosing branch, in the report's own record under
``cache_deps.owned`` and carried forward across rewrites (:func:`merge_owned`);
nothing is written into exca's folders.  The tree-shaker proposes a branch
only if some record lists it and every cache entry currently in it is among
the items recorded for it (:func:`read_owned_branches`,
:func:`is_owned_branch`), so a branch another writer added entries to is never
owned.

This has no coupling to branch-keying internals and stays complete as artifact
types evolve (a new cache type is captured for free).  It is best-effort: any
observation failure is swallowed so it never breaks report generation, and a
folder that cannot be recorded is simply omitted (never fabricated).
"""

import contextlib
import contextvars
import hashlib
import logging
import os
import re
import threading
import typing as tp
from pathlib import Path

from . import _output
from ._utils import iter_report_records, rewrite_record

logger = logging.getLogger(__name__)

# Per-subject ``ScatterDataset`` caches, the reclaim unit ("branch") of
# :mod:`neuralreport.treeshake`, are exca step folders: a config-keyed
# ``<step>/`` holding one ``cache/`` ``CacheDict`` (all subjects' entries, one
# shared ``*-info.jsonl`` index per writer) plus its identity files
# (``uid.yaml``, ...).  The scatter's gathered result and its body's
# per-subject results are such folders, nested under the upstream steps'
# folders.  Their *name* is a truncated uid, so they are recognised by their
# ``uid.yaml``, which lists a step with an ``over`` field (the scatter).
#
# The unit is always the *outermost* such folder on a path (exca may nest a
# scatter body's step folder under another branch-shaped folder): recording,
# the ownership record, enumeration and quarantine all use that one folder.  Entries
# inside a ``CacheDict`` share their index files, cannot be moved aside
# individually, and never go stale independently (a config change writes a new
# folder).
_CACHE_FOLDER = "cache"  # exca ``StepPaths.cache_folder`` = ``<step>/cache``
_IDENTITY_FILE = "uid.yaml"
_INDEX_SUFFIX = "-info.jsonl"  # exca ``DumpContext.INFO_SUFFIX``

# ``CacheDict`` methods wrapped so a reused (memoised) instance still records its
# folder on access, not only when freshly constructed.
_WRAPPED_METHODS = ("__getitem__", "__setitem__", "__contains__", "keys")

# Active recording sinks (one per live ``record_cache_usage`` scope) and the
# saved original ``CacheDict`` methods.  Guarded by ``_lock`` because exca reads
# cache info files from a thread pool, so folders are observed off-thread.
_lock = threading.Lock()
_active_collectors: list[set[Path]] = []
_orig_methods: dict[str, tp.Any] = {}
_orig_dispatch: dict[str, tp.Any] = {}
_patched = False

#: Writer signal for ownership: step folder -> item uids dispatched for
#: computation.  Recorded from ``CacheDispatch._recheck``, which returns the
#: items still missing *after* this process won exca's in-flight claim on them,
#: i.e. the items it alone is about to compute (inline, in a pool or as cluster
#: jobs).  Items another writer computed, or that were already cached, never
#: appear here.
DispatchSink = dict[Path, set[str]]

# The dispatch sink of the current execution context (thread / asyncio task),
# set by a ``record_cache_usage`` scope for its duration.  A dispatch is only
# recorded into the sink of the context that made it, so concurrent report
# tasks in one process never claim each other's items; a caller passes the
# same sink to every scope of one task (its scoring, events and report phases).
# Work dispatched from a thread that did not inherit the context (no sink) is
# recorded nowhere: never claimed.  Nothing outlives the scopes, so a batch
# process never accumulates claims.
_current_sink: contextvars.ContextVar[DispatchSink | None] = contextvars.ContextVar(
    "neuralreport_dispatch_sink", default=None
)


def is_branch_dir(path: Path) -> bool:
    """Whether *path* is a per-subject scatter branch folder (the reclaim unit).

    True for an exca step folder whose ``uid.yaml`` lists a step with an
    ``over`` field (the scatter itself, i.e. its gathered result, or a step of
    its per-subject body).  Unreadable or missing identity -> ``False``: never
    a branch we cannot vouch for.
    """
    try:
        import yaml

        with _output.open_existing_directory(path, path) as fd:
            data = _output.read_bytes_at(
                fd, _IDENTITY_FILE, max_bytes=_output._CACHE_METADATA_MAX_BYTES
            )
        steps = yaml.safe_load(data.decode("utf8"))
    except Exception:  # noqa: BLE001 - missing/unreadable/invalid -> not a branch
        return False
    if isinstance(steps, dict):
        steps = [steps]
    return isinstance(steps, list) and any(
        isinstance(step, dict) and "over" in step for step in steps
    )


def _record(folder: tp.Any) -> None:
    """Add an observed ``CacheDict.folder`` to every live recording sink."""
    if folder is None:
        return
    with _lock:
        if not _active_collectors:
            return
        try:
            path = Path(folder)
        except (TypeError, ValueError):
            return
        for collector in _active_collectors:
            collector.add(path)


def _record_dispatch(task: tp.Any) -> None:
    """Remember the items of a claimed, rechecked exca ``WriteTask``."""
    if task is None:
        return
    sink = _current_sink.get()
    if sink is None:
        return
    folder = Path(task.cache.paths.step_folder)
    uids = [str(uid) for uid in task.items.uids]
    if uids:
        with _lock:
            sink.setdefault(folder, set()).update(uids)


def _install_patches() -> None:
    """Wrap ``CacheDict.__init__`` + accessors to record their folder (once).

    Must be called with ``_lock`` held: the ``_patched`` check-and-set is not
    self-synchronised, so the caller owns the mutual exclusion (see
    :func:`record_cache_usage`, which installs on the first-scope transition).
    Does not acquire ``_lock`` itself, so it is safe to call while holding it.
    """
    global _patched
    if _patched:
        return
    from exca.cachedict import CacheDict

    orig_init = CacheDict.__init__

    def _wrapped_init(self: tp.Any, *args: tp.Any, **kwargs: tp.Any) -> None:
        orig_init(self, *args, **kwargs)
        try:
            _record(getattr(self, "folder", None))
        except Exception:  # noqa: BLE001 - observation must never break caching
            logger.debug("cache-usage init record failed", exc_info=True)

    _orig_methods["__init__"] = orig_init
    CacheDict.__init__ = _wrapped_init  # type: ignore[method-assign]

    for name in _WRAPPED_METHODS:
        orig = getattr(CacheDict, name)
        _orig_methods[name] = orig

        def _make(orig_method: tp.Any) -> tp.Any:
            def _wrapped(self: tp.Any, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
                try:
                    _record(getattr(self, "folder", None))
                except Exception:  # noqa: BLE001
                    logger.debug("cache-usage access record failed", exc_info=True)
                return orig_method(self, *args, **kwargs)

            return _wrapped

        setattr(CacheDict, name, _make(orig))

    # Writer signal (see ``DispatchSink``).  Optional: without it nothing is
    # ever claimed, which only makes the tree-shaker reclaim less.
    try:
        from exca.steps.backends import CacheDispatch

        orig_recheck = CacheDispatch._recheck

        def _wrapped_recheck(self: tp.Any, task: tp.Any) -> tp.Any:
            ready = orig_recheck(self, task)
            try:
                _record_dispatch(ready)
            except Exception:  # noqa: BLE001
                logger.debug("cache-usage dispatch record failed", exc_info=True)
            return ready

        _orig_dispatch["_recheck"] = orig_recheck
        CacheDispatch._recheck = _wrapped_recheck  # type: ignore[method-assign]
    except Exception:  # noqa: BLE001
        logger.debug("cache ownership signal unavailable", exc_info=True)
    _patched = True


def _uninstall_patches() -> None:
    """Restore the original ``CacheDict`` methods.

    Must be called with ``_lock`` held (mirrors :func:`_install_patches`): the
    ``_patched`` check-and-set relies on the caller's mutual exclusion, and it
    does not acquire ``_lock`` itself, so calling it while holding the lock is
    not re-entrant.
    """
    global _patched
    if not _patched:
        return
    from exca.cachedict import CacheDict

    for name, orig in _orig_methods.items():
        setattr(CacheDict, name, orig)
    _orig_methods.clear()
    if _orig_dispatch:
        from exca.steps.backends import CacheDispatch

        for name, orig in _orig_dispatch.items():
            setattr(CacheDispatch, name, orig)
        _orig_dispatch.clear()
    _patched = False


@contextlib.contextmanager
def record_cache_usage(
    cache_dir: str | Path | None = None, *, dispatches: DispatchSink | None = None
) -> tp.Iterator[set[Path]]:
    """Observe every exca ``CacheDict`` folder touched inside this scope.

    Yields the live ``set`` of observed folder paths (also readable via
    :func:`snapshot_dependencies`, which reduces them to cache-relative form).
    Items this execution context dispatches for computation inside the scope
    go to *dispatches* (when ``None``: the enclosing scope's sink, else a fresh
    one), which :func:`claim_written_branches` reads while the scope is live;
    pass one sink to every scope of a report task.
    Installs the ``CacheDict`` patch on first active scope and removes it when
    the last scope exits; nested scopes each receive their own sink and all
    observe.  Best-effort: if the patch cannot be installed (e.g. exca import
    fails) the scope still runs and simply records nothing.
    """
    collector: set[Path] = set()
    if dispatches is not None:
        sink: DispatchSink = dispatches
    else:
        enclosing = _current_sink.get()
        # Reuse the enclosing scope's sink whenever one is set, even empty.
        sink = enclosing if enclosing is not None else {}
    token = _current_sink.set(sink)
    # Install/uninstall are tied to the ``_active_collectors`` count transition
    # *while holding ``_lock``*, so the ``_patched`` check-and-set is atomic with
    # the append/remove.  Two threads opening the first scope concurrently can no
    # longer both pass the ``if _patched`` guard and double-patch (losing the
    # original ``CacheDict`` methods).  ``_install_patches`` / ``_uninstall_patches``
    # never take ``_lock`` themselves, so calling them here is not re-entrant.
    with _lock:
        if not _active_collectors:
            try:
                _install_patches()
            except Exception:  # noqa: BLE001 - never let recording break a build
                logger.warning("cache-usage recording unavailable", exc_info=True)
        _active_collectors.append(collector)
    try:
        yield collector
    finally:
        _current_sink.reset(token)
        with _lock:
            # By identity: two scopes' collectors may compare equal (e.g. empty).
            _remove_identical(_active_collectors, collector)
            if not _active_collectors:
                try:
                    _uninstall_patches()
                except Exception:  # noqa: BLE001
                    logger.debug("cache-usage unpatch failed", exc_info=True)


def _remove_identical(items: list[tp.Any], target: tp.Any) -> None:
    for i, item in enumerate(items):
        if item is target:
            del items[i]
            return


def _branch_rel(rel: Path, cache_root: Path) -> str | None:
    """Cache-relative path of the outermost branch enclosing cache-relative *rel*.

    Mirrors the reclaim unit :func:`neuralreport.treeshake` enumerates (see
    :func:`is_branch_dir`).  ``None`` when there is none; a top-level dir is
    never a branch (top-level dirs are never reclaimed).
    """
    parts = rel.parts
    if parts and parts[-1] == _CACHE_FOLDER:
        parts = parts[:-1]
    for end in range(2, len(parts) + 1):
        unit = Path(*parts[:end])
        if is_branch_dir(cache_root / unit):
            return unit.as_posix()
    return None


def reduce_folder(folder: str | Path, cache_root: Path) -> tuple[str | None, str | None]:
    """Reduce an observed cache folder to ``(top_level_dir, branch_path)``.

    ``top_level_dir`` is the first path component under *cache_root*;
    ``branch_path`` is the cache-relative path to its enclosing per-subject
    branch folder (or ``None``; see :func:`is_branch_dir`).  Both are ``None`` when *folder* is not under
    *cache_root* (e.g. an unrelated cache), so only genuine dependencies count.
    """
    try:
        rel = Path(folder).resolve().relative_to(cache_root)
    except (ValueError, OSError, RuntimeError):
        return (None, None)
    parts = rel.parts
    if not parts:
        return (None, None)
    return (parts[0], _branch_rel(rel, cache_root))


def snapshot_dependencies(cache_dir: str | Path) -> dict[str, list[str]]:
    """Reduce the currently-observed cache folders to a dependency graph.

    Returns ``{"top_level": [...], "branches": [...]}`` (sorted, cache-relative
    posix): the top-level cache dirs the build touched, and the per-subject
    scatter branch folders among them (:func:`is_branch_dir`; the precise
    reclaim unit for stale per-subject caches).  Reads the union of all live recording sinks, so
    it is meant to be called inside a :func:`record_cache_usage` scope.
    """
    cache_root = Path(cache_dir).expanduser().resolve()
    with _lock:
        folders: set[Path] = set()
        for collector in _active_collectors:
            folders |= collector
    top_level: set[str] = set()
    branches: set[str] = set()
    for folder in folders:
        top, branch = reduce_folder(folder, cache_root)
        if top:
            top_level.add(top)
        if branch:
            branches.add(branch)
    return {"top_level": sorted(top_level), "branches": sorted(branches)}


# ---------------------------------------------------------------------------
# ownership record (carried forward in each report's record)
# ---------------------------------------------------------------------------

# Each per-report record (``<stem>.summary.json`` next to the report) carries,
# under ``cache_deps``:
#
# * ``cache_root``: an opaque id (:func:`cache_root_id`, never the path: the
#   record is served) of the cache dir this run used.  The record's
#   ``top_level`` / ``branches`` references are for that cache only, so the
#   tree-shaker only reads references from records of the cache it shakes.
# * ``owned``: per cache root, per branch, per exca step folder inside it (path
#   relative to the branch, ``"."`` for the branch folder itself), the item
#   uids neuralreport computed there:
#   ``{root: {branch: {step: [item uid, ...]}}}``, sorted.  exca keeps the same
#   item uids through a scatter body's steps, so claims are never flattened
#   across step folders: each folder is judged on its own claim.  Other roots'
#   claims are kept: a report rerun against cache B still owns what it computed
#   in cache A, which stays reclaimable there (unreferenced for A).
#
# ``owned`` is carried forward like the record's ``timings`` block: a rewrite
# keeps the previous record's ``owned`` and merges this run's items under this
# run's root (see :func:`merge_owned`), so a settings change that leaves a
# branch stale keeps it recorded until the tree-shaker reclaims it
# (:func:`prune_owned_branches`).  Nothing is written into exca's folders.

#: ``branch -> step folder (relative to the branch) -> item uids``.
OwnedMap = dict[str, dict[str, set[str]]]


#: Shape of :func:`cache_root_id` (16 lowercase hex digits).
_ROOT_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def cache_root_id(cache_dir: str | Path) -> str:
    """The opaque cache-root identity stored in records.

    The first 16 hex digits of the sha256 of the resolved absolute cache path:
    records sit next to the served reports, so they never publish the path
    itself.  Matching recomputes the id from the cache dir in use.
    """
    resolved = str(Path(cache_dir).expanduser().resolve())
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def is_cache_root_id(value: tp.Any) -> bool:
    """Whether *value* has the shape of a :func:`cache_root_id`."""
    return isinstance(value, str) and bool(_ROOT_ID_RE.match(value))


def _is_branch_path(entry: tp.Any) -> bool:
    """Whether *entry* looks like a cache-relative ``<top>/.../<branch>`` path."""
    if not isinstance(entry, str):
        return False
    parts = entry.split("/")
    return len(parts) >= 2 and all(p and p not in (".", "..") for p in parts)


def _is_step_path(entry: tp.Any) -> bool:
    """Whether *entry* is a branch-relative step path (``"."`` or ``a/b``)."""
    if entry == ".":
        return True
    if not isinstance(entry, str):
        return False
    parts = entry.split("/")
    return all(p and p not in (".", "..") for p in parts)


def record_cache_root(record: tp.Any) -> str | None:
    """The ``cache_deps.cache_root`` a parsed record belongs to (else ``None``)."""
    deps = record.get("cache_deps") if isinstance(record, dict) else None
    root = deps.get("cache_root") if isinstance(deps, dict) else None
    return root if isinstance(root, str) and root else None


def _parse_owned(owned: tp.Any) -> OwnedMap:
    """Validate one root's ``{branch: {step: [items]}}`` mapping."""
    out: OwnedMap = {}
    if not isinstance(owned, dict):
        return out
    for branch, steps in owned.items():
        if not _is_branch_path(branch) or not isinstance(steps, dict):
            continue
        for step, items in steps.items():
            if _is_step_path(step) and isinstance(items, list):
                valid = {item for item in items if isinstance(item, str)}
                if valid:
                    out.setdefault(branch, {}).setdefault(step, set()).update(valid)
    return out


def _owned_by_root(record: tp.Any) -> dict[str, OwnedMap]:
    """The valid ``cache_deps.owned`` of a parsed record, per cache root.

    Keys must be cache-root ids (:func:`cache_root_id`); anything else -- e.g.
    a flat ``{branch: ...}`` mapping without root keys -- is dropped.
    """
    deps = record.get("cache_deps") if isinstance(record, dict) else None
    owned = deps.get("owned") if isinstance(deps, dict) else None
    if not isinstance(owned, dict):
        return {}
    out: dict[str, OwnedMap] = {}
    for root, per_root in owned.items():
        if is_cache_root_id(root):
            parsed = _parse_owned(per_root)
            if parsed:
                out[root] = parsed
    return out


def _union(
    into: OwnedMap, other: tp.Mapping[str, tp.Mapping[str, tp.Iterable[str]]]
) -> None:
    for branch, steps in other.items():
        for step, items in steps.items():
            into.setdefault(branch, {}).setdefault(step, set()).update(items)


def _sorted_owned(owned: OwnedMap) -> dict[str, dict[str, list[str]]]:
    return {
        branch: {step: sorted(owned[branch][step]) for step in sorted(owned[branch])}
        for branch in sorted(owned)
        if owned[branch]
    }


def merge_owned(
    previous_record: tp.Any,
    computed: tp.Mapping[str, tp.Mapping[str, tp.Iterable[str]]],
    cache_root: str | None,
) -> dict[str, dict[str, dict[str, list[str]]]]:
    """``owned`` for a record rewrite: the previous one plus *computed*.

    *previous_record* is the parsed record being replaced (or ``None``); its
    ``owned`` is kept for every cache root.  *computed* maps branch -> step ->
    items this run computed in *cache_root* (see
    :func:`claim_written_branches`) and is merged under that root (dropped when
    the root is unknown).  Returns root -> branch -> step -> sorted items.
    """
    owned = _owned_by_root(previous_record)
    if cache_root is not None:
        _union(
            owned.setdefault(cache_root, {}),
            {b: s for b, s in computed.items() if _is_branch_path(b)},
        )
    return {root: _sorted_owned(owned[root]) for root in sorted(owned) if owned[root]}


def read_owned_branches(output_dir: str | Path, cache_dir: str | Path) -> OwnedMap:
    """Branch -> step -> item uids neuralreport computed in *cache_dir*.

    The union of ``owned[<cache_dir root>]`` over every per-report record under
    *output_dir* -- whatever cache root the record's latest run used (a report
    rerun against another cache still owns what it computed here), and
    including records whose report HTML is gone: those caches are still
    neuralreport's.  Malformed records or entries are skipped, so damage only
    ever shrinks what the tree-shaker may propose.
    """
    root = cache_root_id(cache_dir)
    owned: OwnedMap = {}
    for _path, record in iter_report_records(output_dir, exclude=cache_dir):
        _union(owned, _owned_by_root(record).get(root, {}))
    return owned


def _drop_owned(record: dict[str, tp.Any], root: str, gone: set[str]) -> bool:
    """Remove *gone* branches from ``record``'s ``owned[root]``; whether it did."""
    deps = record.get("cache_deps")
    owned = deps.get("owned") if isinstance(deps, dict) else None
    if not isinstance(owned, dict):
        return False
    per_root = owned.get(root)
    if not isinstance(per_root, dict) or not gone & set(per_root):
        return False
    kept = {b: steps for b, steps in per_root.items() if b not in gone}
    if kept:
        owned[root] = kept
    else:
        del owned[root]
    return True


def prune_owned_branches(
    output_dir: str | Path, cache_dir: str | Path, branches: tp.Iterable[str]
) -> None:
    """Drop *branches* from every record's ``owned[<cache_dir root>]``.

    Called after a quarantine, so the carried-forward record does not grow
    forever.  Other roots' claims are never touched.  Each affected record
    under *output_dir* is re-read and rewritten atomically under its record
    lock (:func:`neuralreport._utils.rewrite_record`), so a report rewriting
    the same record concurrently is not clobbered; a record whose lock cannot
    be taken is skipped with a warning (its stale claim is harmless: the
    branch folder is already moved), and unreadable ones are left
    alone.
    """
    gone = set(branches)
    if not gone:
        return
    root = cache_root_id(cache_dir)
    for path, record in iter_report_records(output_dir, exclude=cache_dir):
        if not _drop_owned(record, root, gone):
            continue  # nothing of ours to prune here (cheap pre-check)
        try:
            rewrite_record(path, lambda data: _drop_owned(data, root, gone))
        except OSError as exc:
            logger.warning("Could not prune owned branches in %s: %s", path, exc)


def cache_entry_keys(step_folder: Path) -> set[str] | None:
    """The keys currently stored in *step_folder*'s exca ``cache/`` index.

    Read-only (the index files are parsed with exca's own reader; nothing is
    swept or rewritten).  ``None`` when the index cannot be read, which callers
    treat as "not ours".
    """
    cache = step_folder / _CACHE_FOLDER
    try:
        from exca.cachedict.core import JsonlReader

        keys: set[str] = set()
        # ``os.scandir`` (unlike ``Path.glob``) raises on an unreadable folder,
        # so a listing error can never hide an index file.
        with os.scandir(cache) as entries:
            indexes = [e.path for e in entries if e.name.endswith(_INDEX_SUFFIX)]
        for index in indexes:
            keys |= set(JsonlReader(index).read())
        return keys
    except FileNotFoundError:
        return set()  # no cache folder yet: no entries
    except Exception:  # noqa: BLE001 - unreadable -> unknown
        return None


def _raise(error: OSError) -> None:
    raise error


def _step_folders(branch: Path) -> tp.Iterator[Path]:
    """Every exca step folder (one with a ``cache/``) at or under *branch*.

    Any traversal error (e.g. an unreadable nested folder) is raised, never
    skipped: a folder that cannot be listed may hold another writer's step.
    """
    for dirpath, dirnames, _filenames in os.walk(
        branch, followlinks=False, onerror=_raise
    ):
        if _CACHE_FOLDER in dirnames:
            yield Path(dirpath)
        dirnames[:] = [d for d in dirnames if d != _CACHE_FOLDER]


def _step_rel(step: Path, branch: Path) -> str:
    """*step*'s path relative to *branch* (``"."`` for the branch itself)."""
    return Path(os.path.relpath(step, branch)).as_posix()


def is_owned_branch(
    branch: str | Path, steps: tp.Mapping[str, tp.AbstractSet[str]]
) -> bool:
    """Whether every cache folder in *branch* holds only entries we computed.

    *steps* maps each step folder (relative to the branch) to the item uids
    recorded for it (:func:`read_owned_branches`).  Every exca step folder at
    or under *branch* must have its own claim, and its current entries must all
    be among that claim's items; at least one entry must exist.  A step folder
    with no claim (e.g. another writer's nested step with the same item uids),
    an entry another writer added, or an unreadable index -> ``False``.
    """
    branch = Path(branch)
    any_entry = False
    try:
        for step in _step_folders(branch):
            claim = steps.get(_step_rel(step, branch))
            keys = cache_entry_keys(step)
            if claim is None or keys is None or not keys <= claim:
                return False
            any_entry = any_entry or bool(keys)
    except OSError:
        return False
    return any_entry


def claim_written_branches(cache_dir: str | Path) -> OwnedMap:
    """Branch -> step -> items this process computed there (cache-relative).

    For every step folder under *cache_dir* the current context's live scope
    dispatched items into (its dispatch sink), the dispatched items now present
    in its cache are attributed to that step folder of the enclosing branch.  A pre-existing
    branch the run merely read is never listed.  Feed the result to
    :func:`merge_owned`.
    """
    cache_root = Path(cache_dir).expanduser().resolve()
    sink = _current_sink.get() or {}
    with _lock:
        dispatched: DispatchSink = {folder: set(uids) for folder, uids in sink.items()}
    claimed: OwnedMap = {}
    for step, uids in dispatched.items():
        _top, rel = reduce_folder(step, cache_root)
        if rel is None:
            continue
        present = (cache_entry_keys(step) or set()) & uids
        if present:
            step_rel = _step_rel(step.resolve(), cache_root / rel)
            claimed.setdefault(rel, {}).setdefault(step_rel, set()).update(present)
    return claimed
