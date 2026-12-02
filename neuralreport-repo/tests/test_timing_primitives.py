# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Deterministic primitive, serialization, and collector-lifetime regressions."""

import gc
import threading
import typing as tp
import weakref
from concurrent.futures import ThreadPoolExecutor

import cloudpickle  # type: ignore[import-untyped]
import pytest

from neuralreport import _timing
from neuralreport._timing import Channel, stopwatch


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    values = [0.0]
    monkeypatch.setattr(_timing.time, "perf_counter", lambda: values[0])
    return values


def test_stopwatch_finalizes_on_error(clock: list[float]) -> None:
    with pytest.raises(ValueError, match="work failed"), stopwatch() as timer:
        clock[0] = 3.0
        raise ValueError("work failed")
    assert timer.seconds == 3.0


@pytest.mark.parametrize("exclusive", [False, True])
def test_nested_spans_and_none_label(clock: list[float], exclusive: bool) -> None:
    channel = Channel("nested spans", exclusive=exclusive)
    with channel.collect() as out:
        with channel.span("outer") as outer:
            clock[0] += 1.0
            with channel.span(None):
                clock[0] += 2.0
            with pytest.raises(ValueError), channel.span("inner") as inner:
                clock[0] += 3.0
                raise ValueError
            clock[0] += 1.0
    assert inner.seconds == 3.0 and outer.seconds == 7.0
    assert out == {"inner": 3.0, "outer": 4.0 if exclusive else 7.0}
    assert channel._active is None
    assert channel._local.frames == []


@pytest.mark.parametrize("exclusive", [False, True])
def test_nested_collectors_restore_outer_on_error(
    clock: list[float], exclusive: bool
) -> None:
    channel = Channel("nested collectors", exclusive=exclusive)
    into: dict[str, float] = {}
    with channel.collect(into) as outer:
        assert outer is into
        with channel.span("outer"):
            clock[0] += 1.0
            with pytest.raises(ValueError):
                with channel.collect(driver_only=True) as inner:
                    with channel.span("inner"):
                        clock[0] += 2.0
                        raise ValueError
            assert channel._active is outer and channel._owner is None
            clock[0] += 1.0
    assert outer == {"outer": 4.0}
    assert inner == {"inner": 2.0}
    assert channel._active is channel._owner is channel._collector_owner is None
    assert channel._local.frames == []


def test_nested_collectors_can_share_accumulator(clock: list[float]) -> None:
    channel = Channel("shared accumulator", exclusive=True)
    with channel.collect() as out:
        with channel.span("outer"):
            clock[0] += 1.0
            with channel.collect(out):
                with channel.span("inner"):
                    clock[0] += 2.0
            clock[0] += 1.0
    assert out == {"inner": 2.0, "outer": 2.0}


@pytest.mark.parametrize("exclusive", [False, True])
def test_reused_accumulator_skips_distinct_enclosing_frames(
    clock: list[float], exclusive: bool
) -> None:
    channel = Channel("interleaved accumulators", exclusive=exclusive)
    with channel.collect() as first:
        with channel.span("outer") as outer:
            clock[0] += 1.0
            with channel.collect() as second:
                with channel.span("middle"):
                    clock[0] += 1.0
                    with channel.collect(first):
                        with pytest.raises(ValueError), channel.span("inner"):
                            clock[0] += 2.0
                            raise ValueError
    assert outer.seconds == 4.0
    assert first == {"inner": 2.0, "outer": 2.0 if exclusive else 4.0}
    assert sum(first.values()) == (4.0 if exclusive else 6.0)
    assert second == {"middle": 3.0}
    assert channel._active is channel._owner is channel._collector_owner is None
    assert channel._local.frames == []


@pytest.mark.parametrize("driver_only", [False, True])
@pytest.mark.parametrize("exclusive", [False, True])
def test_cross_thread_collectors_rejected_without_state_leak(
    driver_only: bool, exclusive: bool
) -> None:
    channel = Channel("overlap", exclusive=exclusive)

    def overlap() -> None:
        with pytest.raises(RuntimeError, match="cannot overlap across threads"):
            with channel.collect(driver_only=not driver_only):
                pytest.fail("overlapping collector entered")
        with channel.span("worker"):
            pass
        assert getattr(channel._local, "frames", []) == []

    def later() -> dict[str, float]:
        with channel.collect() as out:
            with channel.span("later"):
                pass
        assert channel._local.frames == []
        return out

    with ThreadPoolExecutor(max_workers=1) as pool:
        with channel.collect(driver_only=driver_only) as timings:
            pool.submit(overlap).result(timeout=5)
            assert channel._active is timings
            with channel.span("driver"):
                pass
        assert channel._active is channel._owner is channel._collector_owner is None
        assert set(pool.submit(later).result(timeout=5)) == {"later"}
    assert set(timings) == ({"driver"} if driver_only else {"driver", "worker"})
    assert channel._local.frames == []


def test_collector_owned_by_worker_rejects_main_thread() -> None:
    channel = Channel("worker collector", exclusive=True)
    entered, release = threading.Event(), threading.Event()

    def collect() -> dict[str, float]:
        with channel.collect() as out:
            entered.set()
            assert release.wait(timeout=5)
            with channel.span("owner"):
                pass
        return out

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(collect)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(RuntimeError, match="cannot overlap across threads"):
                with channel.collect():
                    pytest.fail("overlapping collector entered")
        finally:
            release.set()
        assert set(future.result(timeout=5)) == {"owner"}
    assert channel._active is channel._owner is channel._collector_owner is None


def test_inherited_collector_never_touches_lock(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = Channel("fork guard", exclusive=True)
    pid = _timing.os.getpid()

    class ForbiddenLock:
        def __enter__(self) -> tp.NoReturn:
            pytest.fail("forked worker touched inherited lock")

        def __exit__(self, *args: object) -> None:
            pass

    with channel.collect(driver_only=True) as out:
        with monkeypatch.context() as patch:
            with channel.span("forked span"):
                patch.setattr(_timing.os, "getpid", lambda: pid + 1)
                patch.setattr(channel, "_lock", ForbiddenLock())
                with channel.span("worker"):
                    clock[0] += 1.0
                with pytest.raises(RuntimeError, match="forked worker"):
                    with channel.collect():
                        pytest.fail("inherited collector replaced")
            assert channel._local.frames == []
        with channel.span("driver"):
            clock[0] += 2.0
    assert out == {"driver": 2.0}
    assert channel._active is None


@pytest.mark.parametrize("iterates", [False, True])
def test_instance_channel_wrappers_cloudpickle_before_during_after(
    iterates: bool,
) -> None:
    channel = Channel("dynamic instance channel", exclusive=True)

    class DynamicWork:
        def run(self, value: int) -> int:
            return value + 1

        def items(self, value: int) -> tp.Iterator[int]:
            yield value + 1

    name = "items" if iterates else "run"

    def execute(work: DynamicWork) -> tp.Any:
        value = getattr(work, name)(41)
        return list(value) if iterates else value

    work = DynamicWork()
    expected = [42] if iterates else 42
    assert execute(cloudpickle.loads(cloudpickle.dumps(work))) == expected
    assert channel.instrument(DynamicWork, name, "dynamic", iterates=iterates)
    assert not channel.instrument(DynamicWork, name, "dynamic", iterates=iterates)
    wrapped = getattr(DynamicWork, name)
    marks = wrapped._nr_channels
    with channel.collect() as out:
        assert execute(cloudpickle.loads(cloudpickle.dumps(work))) == expected
    assert set(out) == {"dynamic"} and out["dynamic"] > 0.0
    snapshot = dict(out)
    assert execute(cloudpickle.loads(cloudpickle.dumps(work))) == expected
    assert out == snapshot
    restored = getattr(DynamicWork, name)
    assert restored._nr_channels == marks
    assert not channel.instrument(DynamicWork, name, "dynamic", iterates=iterates)
    assert getattr(DynamicWork, name) is restored


def test_same_named_channels_remain_independent(clock: list[float]) -> None:
    first = Channel("same name", exclusive=True)
    second = Channel("same name", exclusive=True)

    class Work:
        def run(self) -> int:
            clock[0] += 2.0
            return 42

    assert first.instrument(Work, "run", "first")
    assert second.instrument(Work, "run", "second")
    assert not first.instrument(Work, "run", "first")
    with first.collect() as one, second.collect() as two:
        assert Work().run() == 42
    assert one == {"first": 2.0} and two == {"second": 2.0}


def test_wrapper_does_not_keep_channel_alive() -> None:
    channel = Channel("short lived", exclusive=True)
    reference = weakref.ref(channel)

    @channel.timed("work")
    def work() -> int:
        return 42

    del channel
    gc.collect()
    assert reference() is None
    assert work() == 42
    assert cloudpickle.loads(cloudpickle.dumps(work))() == 42


@pytest.mark.parametrize("driver_only", [False, True])
def test_inactive_iterator_never_allocates_stopwatch(
    monkeypatch: pytest.MonkeyPatch, driver_only: bool
) -> None:
    channel = Channel("inactive iterator", exclusive=True)

    @channel.timed("items", iterates=True)
    def items() -> tp.Iterator[int]:
        yield from range(100)

    def forbidden() -> tp.NoReturn:
        pytest.fail("inactive iterator allocated Stopwatch")

    with monkeypatch.context() as patch:
        patch.setattr(_timing, "Stopwatch", forbidden)
        assert list(items()) == list(range(100))
        if driver_only:
            with channel.collect(driver_only=True) as out:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    assert pool.submit(lambda: list(items())).result(timeout=5) == list(
                        range(100)
                    )
            assert out == {}


def test_iterator_finishes_without_timers_after_collection(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = Channel("partial iterator", exclusive=True)

    @channel.timed("items", iterates=True)
    def items() -> tp.Iterator[int]:
        for i in range(3):
            clock[0] += 1.0
            yield i

    iterator = items()
    with channel.collect() as out:
        assert next(iterator) == 0
    assert out == {"items": 1.0}

    def forbidden() -> tp.NoReturn:
        pytest.fail("inactive iterator allocated Stopwatch")

    monkeypatch.setattr(_timing, "Stopwatch", forbidden)
    assert list(iterator) == [1, 2]
    assert out == {"items": 1.0}
    assert channel._local.frames == []


@pytest.mark.parametrize("iterates", [False, True])
def test_wrapper_exception_finalizes_and_clears_frames(
    clock: list[float], iterates: bool
) -> None:
    channel = Channel("exception", exclusive=True)

    def call() -> tp.NoReturn:
        clock[0] += 3.0
        raise ValueError("work failed")

    def items() -> tp.Iterator[int]:
        clock[0] += 1.0
        yield 42
        call()

    work = channel.timed("work", iterates=iterates)(items if iterates else call)
    with channel.collect() as out:
        with pytest.raises(ValueError, match="work failed"):
            if iterates:
                iterator = work()
                assert next(iterator) == 42
                next(iterator)
            else:
                work()
    assert out == {"work": 4.0 if iterates else 3.0}
    assert channel._active is None
    assert channel._local.frames == []
