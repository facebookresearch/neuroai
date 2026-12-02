# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic prepare timing/provenance tests: no studies, downloads or jobs."""

import inspect
import json
import logging
import sys
import threading
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cloudpickle
import exca
import numpy as np
import pydantic
import pytest
import torch
from exca.cachedict import inflight

from neuralreport import _extractor_timing as timing
from neuralset.dataloader import prepare_extractors
from neuralset.events import Event
from neuralset.extractors import BaseExtractor, BaseStatic, neuro, text


class PrepareToy(BaseStatic):
    event_types: str = "Event"
    infra: exca.MapInfra = exca.MapInfra()
    scale: int = 1

    @infra.apply(item_uid=lambda event: str(event.start))
    def _get_data(self, events: list[Event]) -> tp.Iterator[np.ndarray]:
        for event in events:
            yield np.array([event.start * self.scale], dtype=np.float32)

    def get_static(self, event: Event) -> torch.Tensor:
        return torch.from_numpy(next(self._get_data([event])).copy())


class CallbackToy(PrepareToy):
    _callback: tp.Any = pydantic.PrivateAttr()

    def prepare(self, obj: tp.Any) -> None:
        _ = self._get_data  # Bind the real MapInfra descriptor to this owner.
        self._callback(self)


@pytest.fixture(autouse=True)
def no_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: tp.Any, **kwargs: tp.Any) -> tp.NoReturn:
        raise AssertionError("Synthetic prepare tests must not submit jobs")

    monkeypatch.setattr(exca.MapInfra, "executor", forbidden)
    # Claims need no registry for these isolated cache/decision tests.
    monkeypatch.setattr(exca.MapInfra, "_inflight_registry", lambda self: None)


@pytest.fixture
def events() -> list[Event]:
    return [Event(start=i, duration=1, timeline="toy") for i in range(2)]


@pytest.fixture
def scripted_cache(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    cached: set[str] = set()

    def find(self: exca.MapInfra, items: dict[str, tp.Any]) -> dict[str, tp.Any]:
        if "fail" in items:
            raise ValueError("synthetic cache lookup failure")
        return {k: v for k, v in items.items() if k not in cached}

    def recheck(
        self: exca.MapInfra, missing: tp.Any, claim: inflight.InflightClaim
    ) -> tp.Any:
        return [(k, v) for k, v in missing if k in claim.uids and k not in cached]

    monkeypatch.setattr(exca.MapInfra, "_find_missing", find)
    monkeypatch.setattr(exca.MapInfra, "_recheck_after_wait", recheck)
    return cached


def _liveness(job_id: str, *, slurm: bool = True) -> inflight.Liveness:
    if slurm:  # no sacct lookup: only job_id is read
        return inflight.Slurm.model_construct(job_id=job_id, folder="")
    return inflight.Pid(host="localhost", pid=int(job_id))


def test_cold_warm_and_config_buckets(tmp_path: Path, events: list[Event]) -> None:
    def extractor(scale: int = 1) -> PrepareToy:
        return PrepareToy(scale=scale, infra={"folder": tmp_path / "cache"})

    with timing.collect_prepare_stats() as cold:
        extractor().prepare(events)
        extractor().prepare(events)
        extractor(2).prepare(events)
    rec = cold["PrepareToy"]
    assert rec["seconds"] > 0
    assert (rec["items"], rec["cached"], rec["computed"]) == (4, 0, 4)
    assert rec["from_concurrent_run"] == rec["wait_s"] == 0
    assert "slurm_jobs" not in rec

    with timing.collect_prepare_stats() as warm:
        extractor().prepare(events)
        extractor(2).prepare(events)
    assert (warm["PrepareToy"]["items"], warm["PrepareToy"]["cached"]) == (4, 4)
    assert warm["PrepareToy"]["computed"] == 0
    before = dict(warm)
    extractor().prepare(events)
    assert warm == before


@pytest.mark.parametrize("cluster", [None, "threadpool"])
def test_in_memory_cache(cluster: str | None, events: list[Event]) -> None:
    extractor = PrepareToy(infra={"cluster": cluster, "max_jobs": 2})
    with timing.collect_prepare_stats() as stats:
        extractor.prepare(events)
        extractor.prepare(events)
    rec = stats["PrepareToy"]
    assert (rec["items"], rec["cached"], rec["computed"]) == (2, 0, 2)


@pytest.mark.parametrize(
    "cls,expected",
    [
        (neuro.MneRaw, 6),
        (neuro.FmriExtractor, 5),
        (neuro.SpikesExtractor, 6),
        (text.SpacyEmbedding, 10),
    ],
)
def test_real_concrete_prepare_overrides(
    cls: type[BaseExtractor],
    expected: float,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = [0.0]

    def advance(seconds: float) -> None:
        now[0] += seconds

    extractor = cls.model_construct(
        frequency=1, padding=None, projection=None, model_name="toy"
    )
    extractor._event_types_helper = SimpleNamespace(extract=lambda obj: obj)
    array = SimpleNamespace(ch_names=["toy"], header={"ch_names": "toy"})

    def get_data(self: BaseExtractor, obj: tp.Any) -> list[tp.Any]:
        advance(3)
        return [array]

    monkeypatch.setattr(cls, "_get_data", get_data)
    monkeypatch.setattr(BaseExtractor, "extract", lambda *a, **k: advance(2))
    if cls in (neuro.MneRaw, neuro.SpikesExtractor):
        monkeypatch.setattr(cls, "_update_channels", lambda *a: advance(1))
    if cls is neuro.FmriExtractor:
        monkeypatch.setattr(cls, "_filter_fmri_events", lambda self, obj: obj)
    if cls is text.SpacyEmbedding:
        monkeypatch.setattr(cls, "_uncached", lambda self, obj: obj)
        monkeypatch.setattr(text.utils, "install_spacy_model", lambda model: advance(5))
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])

    with caplog.at_level(logging.WARNING), timing.collect_prepare_stats() as stats:
        extractor.prepare([SimpleNamespace(start=0)])
    assert stats[cls.__name__] == {"seconds": expected, "provenance_available": False}
    assert f"{cls.__name__}.prepare cache provenance unavailable" in caplog.text


def test_nested_exclusive_and_super_calls(
    tmp_path: Path,
    events: list[Event],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class ChildToy(PrepareToy):
        def prepare(self, obj: tp.Any) -> None:
            now[0] += 7
            super().prepare(obj)

    class ParentToy(PrepareToy):
        child: BaseExtractor

        def prepare(self, obj: tp.Any) -> None:
            now[0] += 2
            self.child.prepare(obj)
            now[0] += 3
            super().prepare(obj)

    child = ChildToy(infra={"folder": tmp_path / "cache"})
    parent = ParentToy(child=child, infra={"folder": tmp_path / "cache"})
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    with timing.collect_prepare_stats() as stats:
        parent.prepare(events)
    assert stats["ParentToy"]["seconds"] == 5
    assert stats["ChildToy"]["seconds"] == 7
    assert sum(rec["seconds"] for rec in stats.values()) == now[0] == 12
    assert stats["ParentToy"]["computed"] == stats["ChildToy"]["computed"] == 2


def test_nested_independent_collectors_do_not_subtract_each_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    parent, child = CallbackToy(), CallbackToy(scale=2)
    inner_stats: dict[str, dict[str, tp.Any]] = {}

    def child_prepare(self: CallbackToy) -> None:
        now[0] += 2

    def parent_prepare(self: CallbackToy) -> None:
        now[0] += 1
        with timing.collect_prepare_stats() as inner:
            child.prepare([])
        inner_stats.update(inner)
        now[0] += 1

    child._callback = child_prepare
    parent._callback = parent_prepare
    with timing.collect_prepare_stats() as outer:
        parent.prepare([])
    assert outer["CallbackToy"]["seconds"] == now[0] == 4
    assert inner_stats["CallbackToy"]["seconds"] == 2
    assert timing._prep_active is None
    assert not timing._prep_local.frames


def test_same_class_fmri_clone_is_not_double_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    cls = neuro.FmriExtractor
    extractor = cls.model_construct(frequency=1, padding="auto", projection=None)
    child = cls.model_construct(frequency=1, padding=None, projection=None)
    for obj in (extractor, child):
        obj._event_types_helper = SimpleNamespace(extract=lambda obj: obj)

    def get_data(self: BaseExtractor, obj: tp.Any) -> list[tp.Any]:
        now[0] += 3
        return [SimpleNamespace(data=np.ones((4, 1)))]

    def call(*args: tp.Any, **kwargs: tp.Any) -> None:
        now[0] += 2

    monkeypatch.setattr(exca.MapInfra, "clone_obj", lambda *a, **k: child)
    monkeypatch.setattr(cls, "_get_data", get_data)
    monkeypatch.setattr(cls, "_filter_fmri_events", lambda self, obj: obj)
    monkeypatch.setattr(BaseExtractor, "extract", call)
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    with timing.collect_prepare_stats() as stats:
        extractor.prepare([SimpleNamespace(start=0)])
    assert extractor._padding == 4
    assert stats["FmriExtractor"]["seconds"] == now[0] == 13


def test_prepare_extractors_driver_threads(
    tmp_path: Path,
    events: list[Event],
) -> None:
    threads: list[int] = []

    class ThreadToy(PrepareToy):
        def prepare(self, obj: tp.Any) -> None:
            threads.append(threading.get_ident())
            super().prepare(obj)

    extractors = [
        ThreadToy(scale=i + 1, infra={"folder": tmp_path / "cache"}) for i in range(2)
    ]
    for extractor in extractors:
        extractor.prepare(events)
    extractors = [
        ThreadToy(scale=i + 1, infra={"folder": tmp_path / "cache", "cluster": "slurm"})
        for i in range(2)
    ]
    threads.clear()
    with timing.collect_prepare_stats() as stats:
        prepare_extractors(extractors, events)
    assert threads and threading.get_ident() not in threads
    assert (stats["ThreadToy"]["items"], stats["ThreadToy"]["cached"]) == (4, 4)
    assert stats["ThreadToy"]["seconds"] > 0
    assert "slurm_jobs" not in stats["ThreadToy"]


def test_claim_identity_jobs_and_cleanup(scripted_cache: set[str]) -> None:
    extractor = CallbackToy()
    claims: list[inflight.InflightClaim] = []

    def prepare(self: CallbackToy) -> None:
        missing = self.infra._find_missing({"a": None})
        claim = inflight.InflightClaim(("a",))
        claims.append(claim)
        self.infra._recheck_after_wait(list(missing.items()), claim)
        assert claim == inflight.InflightClaim(("a",))
        inflight.InflightClaim(("a",)).record_liveness(_liveness("999_1"), ["a"])
        claim.record_liveness(_liveness("123_4"), ["a"])
        claim.record_liveness(_liveness("777", slurm=False), ["a"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(claim.record_liveness, _liveness("123_5"), ["a"]).result()

    extractor._callback = prepare
    with timing.collect_prepare_stats() as stats:
        extractor.prepare([])
        claims[0].record_liveness(_liveness("888"), ["a"])
        inflight.InflightClaim(("score",)).record_liveness(_liveness("456"), ["score"])
    assert stats["CallbackToy"]["slurm_jobs"] == ["123"]
    assert timing._prep_active is None


def test_claim_jobs_remain_with_their_extractor(scripted_cache: set[str]) -> None:
    class OtherToy(CallbackToy):
        pass

    first, second = CallbackToy(), OtherToy()

    def prepare(self: CallbackToy) -> None:
        missing = self.infra._find_missing({"a": None})
        claim = inflight.InflightClaim(("a",))
        self.infra._recheck_after_wait(list(missing.items()), claim)
        if self is first:
            second.prepare([])
            claim.record_liveness(_liveness("100_1"), ["a"])
        else:
            claim.record_liveness(_liveness("200_1"), ["a"])

    first._callback = second._callback = prepare
    with timing.collect_prepare_stats() as stats:
        first.prepare([])
    assert stats["CallbackToy"]["slurm_jobs"] == ["100"]
    assert stats["OtherToy"]["slurm_jobs"] == ["200"]


def test_nested_collectors_isolate_same_claim_identity(scripted_cache: set[str]) -> None:
    first, second = CallbackToy(), CallbackToy(scale=2)
    claim = inflight.InflightClaim(("a",))
    collectors: list[timing._PrepareCollector] = []
    inner_stats: dict[str, tp.Any] = {}

    def prepare(self: CallbackToy) -> None:
        collector = timing._prep_active
        assert collector is not None
        collectors.append(collector)
        missing = self.infra._find_missing({"a": None})
        self.infra._recheck_after_wait(list(missing.items()), claim)
        assert set(collector.claims) == {id(claim)}
        if self is first:
            with timing.collect_prepare_stats() as inner:
                second.prepare([])
                assert not collectors[1].claims
                assert set(collector.claims) == {id(claim)}
                claim.record_liveness(_liveness("999"), ["a"])
            inner_stats.update(inner)
            assert timing._prep_active is collector
            assert collector.owner_thread == threading.get_ident()
            claim.record_liveness(_liveness("100"), ["a"])
        else:
            claim.record_liveness(_liveness("200"), ["a"])

    first._callback = second._callback = prepare
    with timing.collect_prepare_stats() as outer:
        first.prepare([])
        assert not collectors[0].claims
    assert outer["CallbackToy"]["slurm_jobs"] == ["100"]
    assert inner_stats["CallbackToy"]["slurm_jobs"] == ["200"]
    assert all(not collector.claims for collector in collectors)
    assert timing._prep_active is None


def test_concurrent_origin_then_warm_is_disjoint(
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]
    monkeypatch.setattr(timing.time, "perf_counter", lambda: now[0])
    extractor = CallbackToy()
    scripted_cache.add("cached")

    def prepare(self: CallbackToy) -> None:
        missing = self.infra._find_missing(dict.fromkeys(("cached", "concurrent", "own")))
        scripted_cache.add("concurrent")
        now[0] += 4
        remaining = self.infra._recheck_after_wait(
            list(missing.items()), inflight.InflightClaim(tuple(missing), waited=True)
        )
        assert [k for k, _ in remaining] == ["own"]
        scripted_cache.add("own")
        self.infra._find_missing(dict.fromkeys(("cached", "concurrent", "own")))

    extractor._callback = prepare
    with timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    rec = stats["CallbackToy"]
    assert (rec["items"], rec["cached"], rec["from_concurrent_run"], rec["computed"]) == (
        3,
        1,
        1,
        1,
    )
    assert rec["wait_s"] == rec["seconds"] == 4


def test_lookup_identity_and_failures_do_not_leave_stale_state(
    scripted_cache: set[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    extractor, other = CallbackToy(), CallbackToy(scale=2)
    _ = other._get_data

    def prepare(self: CallbackToy) -> None:
        self.infra._find_missing({"a": None})
        other.infra._find_missing({"b": None})
        self.infra._recheck_after_wait([("a", None)], inflight.InflightClaim(("a",)))
        other.infra._recheck_after_wait([("b", None)], inflight.InflightClaim(("b",)))
        self.infra._find_missing({"a": None})
        with pytest.raises(ValueError, match="synthetic cache lookup failure"):
            self.infra._find_missing({"fail": None})
        assert self.infra._recheck_after_wait(
            [("a", None)], inflight.InflightClaim(("a",))
        ) == [("a", None)]
        self.infra._find_missing({"a": None})
        scripted_cache.add("a")
        self.infra._find_missing({"a": None})
        assert (
            self.infra._recheck_after_wait([("a", None)], inflight.InflightClaim(("a",)))
            == []
        )

    extractor._callback = prepare
    with timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert stats["CallbackToy"]["provenance_available"] is False
    assert "items" not in stats["CallbackToy"]
    assert "cannot account for prepare cache recheck" in caplog.text
    assert any(record.levelno == logging.ERROR for record in caplog.records)
    assert timing._prep_active is None


def test_lookup_accounting_error_is_explicit(
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    extractor = CallbackToy()

    def fail_uid(self: exca.MapInfra) -> tp.NoReturn:
        raise ValueError("synthetic uid failure")

    extractor._callback = lambda self: self.infra._find_missing({"a": None})
    monkeypatch.setattr(exca.MapInfra, "uid", fail_uid)
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert stats["CallbackToy"]["seconds"] >= 0
    assert stats["CallbackToy"]["provenance_available"] is False
    assert "items" not in stats["CallbackToy"]
    assert "cannot account for prepare cache lookup" in caplog.text


def test_prepare_error_cleans_frames_and_claims(scripted_cache: set[str]) -> None:
    extractor = CallbackToy()
    claim = inflight.InflightClaim(("a",))

    def prepare(self: CallbackToy) -> tp.NoReturn:
        self.infra._find_missing({"a": None})
        self.infra._recheck_after_wait([("a", None)], claim)
        raise ValueError("synthetic prepare failure")

    extractor._callback = prepare
    with (
        pytest.raises(ValueError, match="synthetic prepare failure"),
        timing.collect_prepare_stats() as stats,
    ):
        collector = timing._prep_active
        assert collector is not None
        extractor.prepare([])
    assert stats["CallbackToy"]["seconds"] >= 0
    assert collector is not None and not collector.claims
    assert not timing._prep_local.frames
    assert timing._prep_active is None
    claim.record_liveness(_liveness("123"), ["a"])
    assert "slurm_jobs" not in stats["CallbackToy"]


def test_wrong_job_items_are_optional_telemetry(
    scripted_cache: set[str], caplog: pytest.LogCaptureFixture
) -> None:
    extractor = CallbackToy()

    def prepare(self: CallbackToy) -> None:
        self.infra._find_missing({"a": None})
        claim = inflight.InflightClaim(("a",))
        self.infra._recheck_after_wait([("a", None)], claim)
        claim.record_liveness(_liveness("123"), ["not-a"])

    extractor._callback = prepare
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert stats["CallbackToy"]["provenance_available"] is False
    assert "items" not in stats["CallbackToy"]
    assert "cannot account for prepare job" in caplog.text
    assert timing._prep_active is None


@pytest.mark.parametrize(
    "hook", ["_find_missing", "_recheck_after_wait", "record_liveness"]
)
def test_missing_cache_hooks_are_nonfatal(
    hook: str,
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with timing.collect_prepare_stats():
        pass
    find, recheck = exca.MapInfra._find_missing, exca.MapInfra._recheck_after_wait
    record = inflight.InflightClaim.record_liveness
    owner = inflight.InflightClaim if hook == "record_liveness" else exca.MapInfra
    monkeypatch.delattr(owner, hook)
    extractor = CallbackToy()
    calls: list[str] = []

    def prepare(self: CallbackToy) -> None:
        missing = find(self.infra, {"a": None})
        claim = inflight.InflightClaim(("a",))
        assert recheck(self.infra, list(missing.items()), claim) == [("a", None)]
        record(claim, _liveness("123"), ["a"])
        calls.append("prepared")

    extractor._callback = prepare
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        assert timing._prep_active is not None
        assert not timing._prep_active.provenance_available
        extractor.prepare([])
        calls.append("scoring")
    assert calls == ["prepared", "scoring"]
    assert set(stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert "missing exca hooks; collecting timing only" in caplog.text
    assert timing._prep_active is None


def test_missing_inflight_module_is_nonfatal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setitem(sys.modules, "exca.cachedict.inflight", None)
    extractor = CallbackToy()
    calls: list[str] = []
    extractor._callback = lambda self: calls.append("prepared")
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
        calls.append("scoring")
    assert calls == ["prepared", "scoring"]
    assert set(stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert "missing exca hooks; collecting timing only" in caplog.text
    assert timing._prep_active is None


@pytest.mark.parametrize("replacement", [lambda self: {}, None])
def test_changed_hook_signature_is_nonfatal(
    replacement: tp.Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(exca.MapInfra, "_find_missing", replacement)
    extractor = CallbackToy()
    calls: list[str] = []
    extractor._callback = lambda self: calls.append("prepared")
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
        calls.append("scoring")
    assert calls == ["prepared", "scoring"]
    assert set(stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert "cache provenance unavailable" in caplog.text
    assert "collecting timing only" in caplog.text
    assert timing._prep_active is None


def test_nested_collectors_and_idempotent_inert_hooks(events: list[Event]) -> None:
    extractor = PrepareToy()
    with timing.collect_prepare_stats() as outer:
        hooked = PrepareToy.prepare
        extractor.prepare(events)
        with timing.collect_prepare_stats() as inner:
            assert PrepareToy.prepare is hooked
            extractor.prepare(events)
        extractor.prepare(events)
    assert outer["PrepareToy"]["computed"] == 2
    assert inner["PrepareToy"]["cached"] == 2
    assert inspect.signature(hooked) == inspect.signature(inspect.unwrap(hooked))
    before = dict(outer["PrepareToy"])
    extractor.prepare(events)
    assert outer["PrepareToy"] == before
    assert timing._prep_active is None


def test_overlapping_thread_collectors_are_rejected() -> None:
    def collect() -> None:
        with timing.collect_prepare_stats():
            pass

    with timing.collect_prepare_stats(), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="cannot overlap across threads"):
            pool.submit(collect).result()


def test_unfinished_accounting_warns_instead_of_silent_zero(
    scripted_cache: set[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    extractor = CallbackToy()
    extractor._callback = lambda self: self.infra._find_missing({"a": None})
    with caplog.at_level(logging.WARNING), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert stats["CallbackToy"]["unaccounted"] == 1
    assert "cache accounting incomplete for 1 items" in caplog.text


def test_forked_pid_hooks_never_acquire_driver_lock(
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = CallbackToy()
    claim = inflight.InflightClaim(("a",))
    collector_pid = timing.os.getpid()

    class ForbiddenLock:
        def __enter__(self) -> tp.NoReturn:
            raise AssertionError("A forked worker must not acquire the driver lock")

        def __exit__(self, *args: tp.Any) -> None:
            pass

    def prepare(self: CallbackToy) -> None:
        self.infra._find_missing({"a": None})
        self.infra._recheck_after_wait([("a", None)], claim)
        with monkeypatch.context() as child:
            child.setattr(timing.os, "getpid", lambda: collector_pid + 1)
            child.setattr(timing, "_prep_lock", ForbiddenLock())
            assert timing._prepare_frame() is None
            assert self.infra._find_missing({"a": None}) == {"a": None}
            assert self.infra._recheck_after_wait([("a", None)], claim) == [("a", None)]
            claim.record_liveness(_liveness("999"), ["a"])
            worker = CallbackToy(scale=2)
            worker._callback = lambda self: self.infra._find_missing({"worker": None})
            worker.prepare([])
            with (
                pytest.raises(RuntimeError, match="forked worker"),
                timing.collect_prepare_stats(),
            ):
                pytest.fail("Must reject inherited collection without taking its lock")
        claim.record_liveness(_liveness("123"), ["a"])

    extractor._callback = prepare
    with timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert stats["CallbackToy"]["items"] == stats["CallbackToy"]["computed"] == 1
    assert stats["CallbackToy"]["slurm_jobs"] == ["123"]
    assert timing._prep_active is None


def test_inactive_worker_info_preserves_optional_delegation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tp.Any, tp.Any, tp.Any]] = []

    def record(
        self: inflight.InflightClaim, liveness: tp.Any = None, uids: tp.Any = None
    ) -> None:
        calls.append((self, liveness, uids))

    monkeypatch.setattr(inflight.InflightClaim, "record_liveness", record)
    # Reinstall all cache hooks together so the record hook wraps this stub.
    monkeypatch.setattr(
        exca.MapInfra, "_find_missing", inspect.unwrap(exca.MapInfra._find_missing)
    )
    with timing.collect_prepare_stats():
        pass
    claim = inflight.InflightClaim(("a",))
    claim.record_liveness()
    liveness, uids = _liveness("123"), ["a"]
    claim.record_liveness(liveness=liveness, uids=uids)
    assert calls == [(claim, None, None), (claim, liveness, uids)]


def test_fork_during_prepare_and_collection_finalizers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector_pid = timing.os.getpid()

    class ForbiddenLock:
        def __enter__(self) -> tp.NoReturn:
            raise AssertionError("Forked finalizers must not acquire the driver lock")

        def __exit__(self, *args: tp.Any) -> None:
            pass

    with monkeypatch.context() as child:
        child.setattr(timing, "_prep_active", None)
        extractor = CallbackToy()

        def prepare(self: CallbackToy) -> None:
            child.setattr(timing.os, "getpid", lambda: collector_pid + 1)
            child.setattr(timing, "_prep_lock", ForbiddenLock())

        extractor._callback = prepare
        with timing.collect_prepare_stats() as stats:
            extractor.prepare([])
        assert stats == {}
    assert timing._prep_active is None


@pytest.mark.parametrize(
    "hook", ["_find_missing", "_recheck_after_wait", "record_liveness"]
)
def test_replaced_hook_disables_stale_siblings(
    hook: str,
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with timing.collect_prepare_stats():
        pass
    find, recheck = exca.MapInfra._find_missing, exca.MapInfra._recheck_after_wait
    record = inflight.InflightClaim.record_liveness
    owner = inflight.InflightClaim if hook == "record_liveness" else exca.MapInfra
    monkeypatch.setattr(owner, hook, lambda self: {})
    extractor = CallbackToy()

    def prepare(self: CallbackToy) -> None:
        missing = find(self.infra, {"a": None})
        claim = inflight.InflightClaim(("a",))
        assert recheck(self.infra, list(missing.items()), claim) == [("a", None)]
        record(claim, _liveness("123"), ["a"])

    extractor._callback = prepare
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert set(stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert "incompatible exca hook signature" in caplog.text
    assert timing._prep_active is None


def test_disabled_nested_collector_restores_outer_provenance(
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = CallbackToy(), CallbackToy(scale=2)

    def prepare(self: CallbackToy) -> None:
        missing = self.infra._find_missing({"a": None})
        self.infra._recheck_after_wait(
            list(missing.items()), inflight.InflightClaim(("a",))
        )

    second._callback = prepare
    inner_stats: dict[str, tp.Any] = {}

    def outer_prepare(self: CallbackToy) -> None:
        missing = self.infra._find_missing({"a": None})
        claim = inflight.InflightClaim(("a",))
        self.infra._recheck_after_wait(list(missing.items()), claim)
        outer = timing._prep_active
        with monkeypatch.context() as patch:
            patch.setattr(
                exca.MapInfra, "_find_missing", lambda self, items, extra=None: items
            )
            with timing.collect_prepare_stats() as inner:
                assert timing._prep_active is not None
                assert not timing._prep_active.provenance_available
                second.prepare([])
                claim.record_liveness(_liveness("999"), ["a"])
                assert not timing._prep_active.claims
                assert outer is not None and set(outer.claims) == {id(claim)}
            inner_stats.update(inner)
        assert timing._prep_active is outer
        assert outer is not None and outer.provenance_available
        claim.record_liveness(_liveness("123"), ["a"])
        self.infra._find_missing({"b": None})
        self.infra._recheck_after_wait([("b", None)], inflight.InflightClaim(("b",)))

    first._callback = outer_prepare
    with timing.collect_prepare_stats() as stats:
        first.prepare([])
    assert set(inner_stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert stats["CallbackToy"]["computed"] == 2
    assert stats["CallbackToy"]["slurm_jobs"] == ["123"]
    assert timing._prep_active is None


@pytest.mark.parametrize("operation", ["prepare", "find", "recheck", "record"])
def test_disabled_provenance_preserves_real_failures(
    operation: str,
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = ValueError("synthetic scientific/backend failure")

    def find(self: exca.MapInfra, items: tp.Any) -> tp.NoReturn:
        raise failure

    def recheck(self: exca.MapInfra, missing: tp.Any, claim: tp.Any) -> tp.NoReturn:
        raise failure

    def record(
        self: inflight.InflightClaim, liveness: tp.Any, uids: tp.Any
    ) -> tp.NoReturn:
        raise failure

    if operation == "find":
        monkeypatch.setattr(exca.MapInfra, "_find_missing", find)
    elif operation == "recheck":
        monkeypatch.setattr(exca.MapInfra, "_recheck_after_wait", recheck)
    elif operation == "record":
        monkeypatch.setattr(inflight.InflightClaim, "record_liveness", record)
    with timing.collect_prepare_stats():
        pass
    saved_find = exca.MapInfra._find_missing
    saved_recheck = exca.MapInfra._recheck_after_wait
    saved_record = inflight.InflightClaim.record_liveness
    monkeypatch.delattr(
        exca.MapInfra,
        "_find_missing" if operation == "recheck" else "_recheck_after_wait",
    )
    extractor = CallbackToy()

    def prepare(self: CallbackToy) -> None:
        if operation == "find":
            saved_find(self.infra, {"a": None})
        elif operation == "recheck":
            saved_recheck(self.infra, [("a", None)], inflight.InflightClaim(("a",)))
        elif operation == "record":
            saved_record(inflight.InflightClaim(("a",)), _liveness("123"), ["a"])
        else:
            raise failure

    extractor._callback = prepare
    with pytest.raises(ValueError) as caught, timing.collect_prepare_stats() as stats:
        extractor.prepare([])
    assert caught.value is failure
    assert set(stats["CallbackToy"]) == {"seconds", "provenance_available"}
    assert timing._prep_active is None and not timing._prep_local.frames


@pytest.mark.parametrize("concurrent", [False, True])
def test_independent_ram_namespaces(concurrent: bool, events: list[Event]) -> None:
    extractors = [PrepareToy(), PrepareToy()]
    assert extractors[0].infra.uid() == extractors[1].infra.uid()
    with timing.collect_prepare_stats() as stats:
        if concurrent:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda extractor: extractor.prepare(events), extractors))
        else:
            for extractor in extractors:
                extractor.prepare(events)
        for extractor in extractors:
            extractor.prepare(events)
    assert stats["PrepareToy"]["items"] == stats["PrepareToy"]["computed"] == 4
    assert stats["PrepareToy"]["cached"] == 0


def test_independent_disk_namespaces_and_alias(
    tmp_path: Path, events: list[Event]
) -> None:
    root = tmp_path / "first"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    extractors = [
        PrepareToy(infra={"folder": folder})
        for folder in (root, tmp_path / "second", alias)
    ]
    assert len({extractor.infra.uid() for extractor in extractors}) == 1
    with timing.collect_prepare_stats() as stats:
        for extractor in extractors:
            extractor.prepare(events)
    assert stats["PrepareToy"]["items"] == stats["PrepareToy"]["computed"] == 4
    assert stats["PrepareToy"]["cached"] == 0
    assert str(tmp_path) not in json.dumps(stats)


def test_uncached_prepare_remains_valid(
    events: list[Event], caplog: pytest.LogCaptureFixture
) -> None:
    extractor = PrepareToy(infra={"keep_in_ram": False})
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare(events)
        assert extractor.get_static(events[1]).item() == 1
    assert stats["PrepareToy"]["provenance_available"] is False
    assert "items" not in stats["PrepareToy"]
    assert "cache provenance unavailable" in caplog.text


@pytest.mark.parametrize("stage", ["owner", "namespace", "waited", "job_id", "finalize"])
def test_optional_observer_exceptions_do_not_break_prepare(
    stage: str,
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail(*args: tp.Any, **kwargs: tp.Any) -> tp.NoReturn:
        raise ValueError("synthetic optional telemetry failure")

    extractor = CallbackToy()
    calls: list[str] = []
    claim = inflight.InflightClaim(("a",))
    liveness = _liveness("123")
    if stage == "owner":
        monkeypatch.setattr(timing, "_owner_name", fail)
    elif stage == "namespace":
        monkeypatch.setattr(timing._PrepareCollector, "namespace", fail)
    elif stage == "waited":
        claim = SimpleNamespace(uids=("a",))
    elif stage == "job_id":
        vars(liveness).pop("job_id")  # frozen model: unreadable job_id
    else:
        monkeypatch.setattr(timing._PrepareRecord, "as_dict", fail)

    def prepare(self: CallbackToy) -> None:
        assert self.infra._find_missing({"a": None}) == {"a": None}
        assert self.infra._recheck_after_wait([("a", None)], claim) == [("a", None)]
        if stage != "waited":
            claim.record_liveness(liveness, ["a"])
        calls.append("prepared")

    extractor._callback = prepare
    with caplog.at_level(logging.ERROR), timing.collect_prepare_stats() as stats:
        extractor.prepare([])
        calls.append("scoring")
    assert calls == ["prepared", "scoring"]
    assert stats["CallbackToy"]["provenance_available"] is False
    assert "items" not in stats["CallbackToy"]
    assert "cache provenance unavailable" in caplog.text
    assert timing._prep_active is None and not timing._prep_local.frames


@pytest.mark.parametrize("operation", ["find", "recheck", "record"])
def test_enabled_observer_preserves_native_failure_once(
    operation: str,
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = ValueError("native backend failure")
    calls: list[str] = []

    def find(self: tp.Any, items: tp.Any) -> tp.NoReturn:
        calls.append("find")
        raise failure

    def recheck(self: tp.Any, missing: tp.Any, claim: tp.Any) -> tp.NoReturn:
        calls.append("recheck")
        raise failure

    def record(self: tp.Any, liveness: tp.Any, uids: tp.Any) -> tp.NoReturn:
        calls.append("record")
        raise failure

    owner = inflight.InflightClaim if operation == "record" else exca.MapInfra
    method = {
        "find": "_find_missing",
        "recheck": "_recheck_after_wait",
        "record": "record_liveness",
    }[operation]
    monkeypatch.setattr(
        owner, method, {"find": find, "recheck": recheck, "record": record}[operation]
    )
    extractor = CallbackToy()

    def prepare(self: CallbackToy) -> None:
        if operation == "find":
            self.infra._find_missing({"a": None})
        elif operation == "recheck":
            # No observed lookup: even then the native failure wins.
            self.infra._recheck_after_wait([("a", None)], inflight.InflightClaim(("a",)))
        else:
            inflight.InflightClaim(("a",)).record_liveness(_liveness("123"), ["a"])

    extractor._callback = prepare
    with pytest.raises(ValueError) as caught, timing.collect_prepare_stats():
        extractor.prepare([])
    assert caught.value is failure
    assert calls == [operation]
    assert timing._prep_active is None and not timing._prep_local.frames


def test_observer_finalization_never_masks_scientific_failure(
    scripted_cache: set[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    failure = ValueError("scientific prepare failure")

    def fail(self: tp.Any) -> tp.NoReturn:
        raise RuntimeError("optional accounting failure")

    monkeypatch.setattr(timing._PrepareRecord, "as_dict", fail)
    extractor = CallbackToy()

    def prepare(self: CallbackToy) -> tp.NoReturn:
        self.infra._find_missing({"a": None})
        raise failure

    extractor._callback = prepare
    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ValueError) as caught,
        timing.collect_prepare_stats() as stats,
    ):
        extractor.prepare([])
    assert caught.value is failure
    assert stats["CallbackToy"]["provenance_available"] is False
    assert "cannot finalize prepare provenance" in caplog.text
    assert timing._prep_active is None and not timing._prep_local.frames


def test_dynamic_prepare_serialization_before_during_and_after(
    events: list[Event],
) -> None:
    class DynamicToy(PrepareToy):
        def prepare(self, obj: tp.Any) -> None:
            super().prepare(obj)

    extractor = DynamicToy()
    cloudpickle.dumps(extractor)
    with timing.collect_prepare_stats() as stats:
        restored = cloudpickle.loads(cloudpickle.dumps(extractor))
        restored.prepare(events)
        for method in (
            exca.MapInfra._find_missing,
            exca.MapInfra._recheck_after_wait,
            inflight.InflightClaim.record_liveness,
        ):
            cloudpickle.dumps(method)
    assert stats["DynamicToy"]["computed"] == 2
    restored = cloudpickle.loads(cloudpickle.dumps(extractor))
    restored.prepare(events)
    assert timing._prep_active is None and not timing._prep_local.frames
