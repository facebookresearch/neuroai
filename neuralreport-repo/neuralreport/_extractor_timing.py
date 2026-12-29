# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in driver-side extractor timing.

``collect_extractor_timings`` observes inline ``BaseExtractor.extract`` only;
workers, overrides, and overlapping nested calls make it an incomplete diagnostic.
``collect_prepare_stats`` records exclusive MapInfra preparation time and cache
provenance. Observer failures log errors; scientific/backend failures propagate.
"""

import contextlib
import contextvars
import dataclasses
import functools
import inspect
import logging
import os
import threading
import time
import typing as tp
from pathlib import Path

import exca

from neuralset.extractors.base import BaseExtractor

logger = logging.getLogger(__name__)

# When set, the active collector's per-extractor-class second totals. Unset
# (the default) means "not collecting", so the wrapped extract is a no-op.
_active: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "neuralreport_extractor_timings", default=None
)


def install_hook() -> None:
    """Wrap ``BaseExtractor.extract`` to record per-class wall time (idempotent).

    Safe to call repeatedly; the wrapper is tagged so a second call is a no-op.
    :func:`collect_extractor_timings` installs it lazily, so callers normally
    never invoke this directly.
    """
    original = BaseExtractor.extract
    if getattr(original, "_nr_timed", False):
        return

    @functools.wraps(original)
    def _timed_call(self: BaseExtractor, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        timings = _active.get()
        if timings is None:  # fast path: not collecting -> single ContextVar read
            return original(self, *args, **kwargs)
        start = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            name = type(self).__name__
            timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start)

    _timed_call._nr_timed = True  # type: ignore[attr-defined]
    BaseExtractor.extract = _timed_call  # type: ignore[method-assign]


@contextlib.contextmanager
def collect_extractor_timings() -> tp.Iterator[dict[str, float]]:
    """Accumulate per-extractor-class wall time for the duration of the block.

    Installs the ``BaseExtractor.extract`` hook on first use, then yields the
    ``{extractor_class_name: seconds}`` dict that is filled in place as
    extractors run; read it after the block exits. Collectors nest via a
    token-restored ``ContextVar``: an inner block gets its own fresh accumulator
    and restores the outer one on exit.
    """
    install_hook()
    timings: dict[str, float] = {}
    token = _active.set(timings)
    try:
        yield timings
    finally:
        _active.reset(token)


_ItemKey = tuple[str | int, str, str]


@dataclasses.dataclass
class _PrepareRecord:
    """One class's accounting; cache namespaces stay internal, never in output."""

    seconds: float = 0.0
    wait_s: float = 0.0
    needed: set[_ItemKey] = dataclasses.field(default_factory=set)
    cached: set[_ItemKey] = dataclasses.field(default_factory=set)
    from_concurrent: set[_ItemKey] = dataclasses.field(default_factory=set)
    computed: set[_ItemKey] = dataclasses.field(default_factory=set)
    jobs: set[str] = dataclasses.field(default_factory=set)
    cache_observed: bool = False

    def as_dict(self) -> dict[str, tp.Any]:
        if not self.cache_observed and not self.needed:
            return {"seconds": self.seconds}
        # Disjoint buckets: an item found in the cache on a later lookup (e.g. the
        # encoding chain re-preparing what decoding computed) keeps its first origin.
        from_concurrent = self.from_concurrent - self.computed
        out: dict[str, tp.Any] = {
            "seconds": self.seconds,
            "items": len(self.needed),
            "cached": len(self.cached - self.computed - from_concurrent),
            "from_concurrent_run": len(from_concurrent),
            "computed": len(self.computed),
            "wait_s": self.wait_s,
        }
        if self.jobs:
            out["slurm_jobs"] = sorted(self.jobs)
        return out


class _PrepareCollector:
    def __init__(self) -> None:
        self.pid = os.getpid()
        self.owner_thread = threading.get_ident()
        self.provenance_available = False
        self.records: dict[str, _PrepareRecord] = {}
        self.computed: set[_ItemKey] = set()
        self.claims: dict[int, tuple[tp.Any, str, set[str]]] = {}
        # Hold RAM caches strongly so a discarded extractor cannot reuse an id.
        self.ram_caches: dict[int, tp.Any] = {}

    def record(self, name: str) -> _PrepareRecord:
        return self.records.setdefault(name, _PrepareRecord())

    def namespace(self, infra: exca.MapInfra) -> str | int:
        cache = infra.cache_dict
        if cache.folder is not None:
            return str(Path(cache.folder).resolve())
        with _prep_lock:
            self.ram_caches[id(cache)] = cache
        return id(cache)

    def unavailable(self, operation: str, error: Exception) -> None:
        logger.error(
            "Extractor prepare cache provenance unavailable: %s (%s); collecting timing only",
            operation,
            type(error).__name__,
        )
        with _prep_lock:
            self.provenance_available = False


# Process-wide: neuralset's prepare ThreadPoolExecutor does not inherit context.
# Frames and lookups are thread-local; claims belong to their collector.
_prep_lock = threading.Lock()
_prep_active: _PrepareCollector | None = None
_prep_local = threading.local()


@dataclasses.dataclass
class _PrepareFrame:
    collector: _PrepareCollector
    extractor: BaseExtractor
    started: float
    nested_s: float = 0.0
    lookups: dict[int, tuple[tp.Any, tuple[str | int, str], float]] = dataclasses.field(
        default_factory=dict
    )
    claims: set[int] = dataclasses.field(default_factory=set)


def _has_infra(obj: tp.Any) -> bool:
    return isinstance(getattr(obj, "infra", None), exca.MapInfra)


def _prepare_frame() -> _PrepareFrame | None:
    collector = _prep_active
    if (
        collector is None
        or collector.pid != os.getpid()
        or not collector.provenance_available
    ):
        return None
    frames = getattr(_prep_local, "frames", ())
    return frames[-1] if frames and frames[-1].collector is collector else None


def _run_prepare(
    original: tp.Callable[..., tp.Any],
    self: BaseExtractor,
    args: tuple[tp.Any, ...],
    kwargs: dict[str, tp.Any],
) -> tp.Any:
    collector = _prep_active
    if collector is None or collector.pid != os.getpid():
        return original(self, *args, **kwargs)
    try:
        observed = _has_infra(self)
        frames: list[_PrepareFrame] = _prep_local.__dict__.setdefault("frames", [])
        # super().prepare belongs to the same concrete call.
        same_call = (
            bool(frames)
            and frames[-1].extractor is self
            and frames[-1].collector is collector
        )
        if observed and not same_call:
            frame = _PrepareFrame(collector, self, time.perf_counter())
            frames.append(frame)
    except Exception as error:
        collector.unavailable("cannot start prepare observation", error)
        return original(self, *args, **kwargs)
    if not observed or same_call:
        return original(self, *args, **kwargs)
    try:
        return original(self, *args, **kwargs)
    finally:
        frames.pop()
        if collector.pid == os.getpid():
            try:
                elapsed = time.perf_counter() - frame.started
                if frames and frames[-1].collector is collector:
                    frames[-1].nested_s += elapsed
                with _prep_lock:
                    collector.record(type(self).__name__).seconds += (
                        elapsed - frame.nested_s
                    )
            except Exception as error:
                collector.unavailable("cannot finalize prepare timing", error)
            finally:
                with _prep_lock:
                    for claim_id in frame.claims:
                        collector.claims.pop(claim_id, None)


def _wrap_prepare(cls: type[BaseExtractor]) -> None:
    original = cls.__dict__.get("prepare")
    if original is None or getattr(original, "_nr_prepare_stats", False):
        return
    if not inspect.isfunction(original):
        logger.warning(
            "Cannot instrument %s.prepare: expected a method; timing unavailable",
            cls.__name__,
        )
        return

    @functools.wraps(original)
    def _timed_prepare(self: BaseExtractor, *args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        return _run_prepare(original, self, args, kwargs)

    _timed_prepare._nr_prepare_stats = True  # type: ignore[attr-defined]
    setattr(cls, "prepare", _timed_prepare)


def _owner_name(infra: tp.Any) -> str | None:
    owner = infra._obj
    return type(owner).__name__ if isinstance(owner, BaseExtractor) else None


def _call_find_missing(original: tp.Any, self: tp.Any, items: tp.Any) -> tp.Any:
    frame = _prepare_frame()
    if frame is not None:
        frame.lookups.pop(id(self), None)
    missing = original(self, items)
    if frame is None or frame.collector.pid != os.getpid():
        return missing
    try:
        name = _owner_name(self)
        if name is None:
            return missing
        namespace = frame.collector.namespace(self)
        uid = self.uid()
        needed = {(namespace, uid, k) for k in items}
        absent = {(namespace, uid, k) for k in missing}
        if not absent <= needed:
            raise ValueError("missing items outside the lookup")
        with _prep_lock:
            rec = frame.collector.record(name)
            rec.cache_observed = True
            rec.needed |= needed
            rec.cached |= (needed - absent) - frame.collector.computed
        if absent:
            frame.lookups[id(self)] = (self, (namespace, uid), time.perf_counter())
    except Exception as error:
        frame.collector.unavailable("cannot account for prepare cache lookup", error)
    return missing


def _call_recheck(
    original: tp.Any, self: tp.Any, missing: tp.Any, claim: tp.Any
) -> tp.Any:
    frame = _prepare_frame()
    lookup = None
    before: set[_ItemKey] = set()
    if frame is not None:
        try:
            lookup = frame.lookups.pop(id(self), None)
            if lookup is not None:
                namespace, uid = lookup[1]
                before = {(namespace, uid, k) for k, _ in missing}
        except Exception as error:
            frame.collector.unavailable("cannot observe prepare cache recheck", error)
    remaining = original(self, missing, claim)
    if (
        frame is None
        or frame.collector.pid != os.getpid()
        or not frame.collector.provenance_available
    ):
        return remaining
    try:
        name = _owner_name(self)
        if name is None:
            return remaining
        if lookup is None or lookup[0] is not self:
            raise ValueError("no matching cache lookup")
        namespace, uid = lookup[1]
        after = {(namespace, uid, k) for k, _ in remaining}
        if not after <= before:
            raise ValueError("remaining items outside the lookup")
        waited = claim.waited
        with _prep_lock:
            rec = frame.collector.record(name)
            rec.from_concurrent |= before - after
            rec.computed |= after
            frame.collector.computed |= after
            if waited:
                rec.wait_s += time.perf_counter() - lookup[2]
            if after:
                # Strong references prevent equal claims or reused ids becoming owners.
                frame.collector.claims[id(claim)] = (
                    claim,
                    name,
                    {k for _, _, k in after},
                )
                frame.claims.add(id(claim))
    except Exception as error:
        frame.collector.unavailable("cannot account for prepare cache recheck", error)
    return remaining


def _call_record_liveness(
    original: tp.Any, self: tp.Any, args: tuple[tp.Any, ...], kwargs: dict[str, tp.Any]
) -> None:
    original(self, *args, **kwargs)
    collector = _prep_active
    if (
        collector is None
        or collector.pid != os.getpid()
        or not collector.provenance_available
    ):
        return
    try:
        from exca.cachedict.inflight import Slurm  # importable: the hook is installed

        liveness = args[0] if args else kwargs.get("liveness")
        uids = args[1] if len(args) > 1 else kwargs.get("uids")
        if not isinstance(liveness, Slurm):
            return
        with _prep_lock:
            attribution = collector.claims.get(id(self))
            if attribution is None or attribution[0] is not self:
                return
            _, name, claimed = attribution
            if not uids or not set(uids) <= claimed:
                raise ValueError("job items outside its claim")
            collector.record(name).jobs.add(liveness.job_id.split("_", 1)[0])
    except Exception as error:
        collector.unavailable("cannot account for prepare job", error)


def _install_prepare_hooks() -> bool:
    """Instrument loaded prepare methods; return whether provenance is available.

    There is no public exca cache-provenance observer. We depend on
    ``MapInfra._obj``, ``_find_missing(items)``, ``_recheck_after_wait(missing,
    claim)`` and ``InflightClaim.record_liveness(liveness, uids)``. Unavailable
    hooks are logged and leave timing enabled, without inventing item counts.
    """
    classes = [BaseExtractor]
    seen: set[type[BaseExtractor]] = set()
    while classes:
        cls = classes.pop()
        if cls in seen:
            continue
        seen.add(cls)
        classes.extend(cls.__subclasses__())
        _wrap_prepare(cls)

    try:
        from exca.cachedict.inflight import InflightClaim

        _ = exca.MapInfra._obj
        original_find: tp.Any = exca.MapInfra._find_missing
        original_recheck: tp.Any = exca.MapInfra._recheck_after_wait
        original_record: tp.Any = InflightClaim.record_liveness
    except (ImportError, AttributeError):
        logger.error(
            "Extractor prepare cache provenance unavailable: missing exca hooks; collecting timing only",
            exc_info=True,
        )
        return False
    for method, params in (
        (original_find, ["self", "items"]),
        (original_recheck, ["self", "missing", "claim"]),
        (original_record, ["self", "liveness", "uids"]),
    ):
        try:
            actual = list(inspect.signature(method).parameters)
        except (TypeError, ValueError):
            logger.error(
                "Extractor prepare cache provenance unavailable: cannot inspect exca hook; collecting timing only",
                exc_info=True,
            )
            return False
        if actual != params:
            logger.error(
                "Extractor prepare cache provenance unavailable: incompatible exca hook signature %s (expected %s); collecting timing only",
                actual,
                params,
            )
            return False

    methods = (original_find, original_recheck, original_record)
    if all(getattr(method, "_nr_prepare_stats", False) for method in methods):
        return True
    original_find, original_recheck, original_record = (
        method.__wrapped__ if getattr(method, "_nr_prepare_stats", False) else method
        for method in methods
    )

    # Dynamic wrappers serialize their originals and module-level helpers only.
    @functools.wraps(original_find)
    def _find_missing(self: tp.Any, items: dict[str, tp.Any]) -> dict[str, tp.Any]:
        return _call_find_missing(original_find, self, items)

    @functools.wraps(original_recheck)
    def _recheck_after_wait(self: tp.Any, missing: tp.Any, claim: tp.Any) -> tp.Any:
        return _call_recheck(original_recheck, self, missing, claim)

    @functools.wraps(original_record)
    def _record_liveness(self: tp.Any, *args: tp.Any, **kwargs: tp.Any) -> None:
        _call_record_liveness(original_record, self, args, kwargs)

    for method in (_find_missing, _recheck_after_wait, _record_liveness):
        setattr(method, "_nr_prepare_stats", True)
    exca.MapInfra._find_missing = _find_missing  # type: ignore[method-assign]
    exca.MapInfra._recheck_after_wait = _recheck_after_wait  # type: ignore[method-assign]
    InflightClaim.record_liveness = _record_liveness  # type: ignore[method-assign]
    return True


@contextlib.contextmanager
def collect_prepare_stats() -> tp.Iterator[dict[str, dict[str, tp.Any]]]:
    """Collect exclusive driver ``prepare`` time and MapInfra cache provenance.

    The yielded dict is filled on exit, keyed by extractor class. ``seconds``
    excludes nested extractors but includes queueing and waits. ``items`` counts
    unique items; ``cached``, ``from_concurrent_run``, and ``computed`` distinguish
    their first origin (already cached, completed while waiting, or scheduled here).
    ``wait_s`` spans missing lookup to recheck when the claim waited; ``slurm_jobs``
    lists attributed job IDs. Disk paths and RAM cache identities separate items
    internally and never appear in output.

    Only MapInfra-backed classes loaded on entry are hooked. Missing lookups warn
    and omit counts; unfinished accounting logs errors and adds ``unaccounted``.
    Missing/incompatible hooks or observer errors log errors and leave timing only
    with ``provenance_available=False``. Scientific/backend exceptions propagate.

    Driver threads share the collector. Owner-thread nesting is allowed; collectors
    in other threads cannot overlap. Finish prepare futures before exit. Forked
    workers ignore inherited collectors without acquiring the driver's lock.
    """
    global _prep_active
    out: dict[str, dict[str, tp.Any]] = {}
    collector = _PrepareCollector()
    if _prep_active is not None and _prep_active.pid != os.getpid():
        raise RuntimeError("Extractor prepare collection cannot start in a forked worker")
    with _prep_lock:
        if (
            _prep_active is not None
            and _prep_active.owner_thread != collector.owner_thread
        ):
            raise RuntimeError(
                "Extractor prepare collectors cannot overlap across threads"
            )
        try:
            collector.provenance_available = _install_prepare_hooks()
        except Exception:
            logger.error(
                "Extractor prepare cache provenance unavailable: cannot install observer; collecting timing only",
                exc_info=True,
            )
        previous = _prep_active
        _prep_active = collector
    try:
        yield out
    finally:
        if collector.pid == os.getpid():
            with _prep_lock:
                _prep_active = previous
                collector.claims.clear()
            try:
                for name, rec in collector.records.items():
                    if not rec.cache_observed:
                        logger.warning(
                            "%s.prepare cache provenance unavailable: no MapInfra lookup observed; counts omitted",
                            name,
                        )
                    unknown = rec.needed - rec.cached - rec.computed - rec.from_concurrent
                    out[name] = rec.as_dict()
                    if not rec.cache_observed:
                        out[name]["provenance_available"] = False
                    if unknown:
                        logger.error(
                            "%s.prepare cache accounting incomplete for %d items",
                            name,
                            len(unknown),
                        )
                        out[name]["unaccounted"] = len(unknown)
            except Exception as error:
                collector.unavailable("cannot finalize prepare provenance", error)
            if not collector.provenance_available:
                out.clear()
                out.update(
                    (name, {"seconds": rec.seconds, "provenance_available": False})
                    for name, rec in collector.records.items()
                )
