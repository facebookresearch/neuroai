# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
import textwrap
import typing as tp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cloudpickle  # type: ignore[import-untyped]
import pytest
from exca.steps import identity, patterns, utils

import neuralset as ns
from neuralreport import _step_timing, _timing
from neuralreport._analysis import ScatterDataset


class Work(ns.Step):
    def _run(self, value: int) -> int:
        return value


@pytest.fixture(autouse=True)
def _no_collector_leak() -> tp.Iterator[None]:
    yield
    assert (
        _step_timing.STEPS._active
        is _step_timing.STEPS._owner
        is _step_timing.STEPS._collector_owner
        is None
    )
    assert getattr(_step_timing.STEPS._local, "frames", []) == []


def test_walk_visits_nested_step_values() -> None:
    chain = ns.Chain(steps=[Work(), Work()])
    assert [type(step) for step in _step_timing._walk(chain)] == [type(chain), Work, Work]
    work = Work()
    chain = ns.Chain(steps=[work, work])
    msg = "shared children are not cycles"
    assert list(_step_timing._walk(chain)) == [chain, work], msg


def test_driver_channel_excludes_worker_threads() -> None:
    channel = _timing.Channel("driver test", exclusive=True)

    def worker() -> None:
        with channel.span("worker"):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        with channel.collect(driver_only=True) as timings:
            with channel.span("dispatch + wait"):
                for future in (pool.submit(worker), pool.submit(worker)):
                    future.result()
    assert set(timings) == {"dispatch + wait"}


def test_driver_channel_excludes_inherited_process_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = _timing.Channel("process test", exclusive=True)
    pid = _timing.os.getpid()
    with channel.collect(driver_only=True) as timings:
        with monkeypatch.context() as patch:
            patch.setattr(_timing.os, "getpid", lambda: pid + 1)
            with channel.span("worker"):
                pass
        with channel.span("driver"):
            pass
    assert set(timings) == {"driver"}


def _timed_gather(
    monkeypatch: pytest.MonkeyPatch, failure: str | None = None
) -> tuple[ScatterDataset, tp.Any]:
    """A scatter's lazy gather carrier: reading takes 5s and gathering 1s on a fake
    clock; *failure* names the phase that raises."""
    clock = [0.0]
    monkeypatch.setattr(_timing.time, "perf_counter", lambda: clock[0])

    class Results:
        def read(self, keys: list[str]) -> list[int]:
            clock[0] += 5.0
            if failure == "read":
                raise ValueError("read failed")
            return [42]

    class TimedScatter(ScatterDataset):
        def gather(self, results: list[patterns.BranchResult]) -> tp.Any:
            clock[0] += 1.0
            if failure == "gather":
                raise ValueError("gather failed")
            return results[0].result

    scatter = TimedScatter(body=Work(), over="subject")
    carrier = patterns._Gather(
        tp.cast(tp.Any, Results()), {"input": {"branch": "subject"}}, scatter.gather
    )
    return scatter, carrier


def test_lazy_scatter_wait_is_attributed_to_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scatter, carrier = _timed_gather(monkeypatch)
    with _step_timing.collect_step_timings(scatter) as timings:
        assert carrier["input"] == 42
    assert timings == {"scoring (dispatch + wait)": 6.0}
    assert carrier["input"] == 42
    assert timings == {"scoring (dispatch + wait)": 6.0}


def test_resolved_composite_is_observed_and_resolution_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    calls: list[int] = []
    monkeypatch.setattr(_timing.time, "perf_counter", lambda: clock[0])

    class ResolvedWork(ns.Step):
        increment: int = 1

        def _run(self, value: int) -> int:
            clock[0] += 2.0
            return value + self.increment

    class ResolvedComposite(ns.Step):
        def _resolve_step(self) -> ns.Step:
            calls.append(1)
            return ns.Chain(steps=[ResolvedWork(), ResolvedWork(increment=2)])

    composite = ResolvedComposite()
    flags = ResolvedWork._step_flags
    with _step_timing.collect_step_timings(composite) as timings:
        resolved = utils.resolved_step(composite)
        assert composite.run(39) == 42
    assert timings == {"ResolvedWork": 4.0}
    assert len(calls) == 1
    wrapped = ResolvedWork._run
    uid = identity.step_uid(resolved._uid_steps())
    with _step_timing.collect_step_timings(composite) as again:
        assert utils.resolved_step(composite) is resolved
        assert composite.run(39) == 42
    assert again == timings
    assert len(calls) == 1
    assert ResolvedWork._run is wrapped and ResolvedWork._step_flags == flags
    assert identity.step_uid(resolved._uid_steps()) == uid


def test_walk_rejects_declared_cycle_without_collector_leak() -> None:
    chain = ns.Chain(steps=[Work()])
    chain.steps = [chain]
    with pytest.raises(RuntimeError, match="Cycle in executable step graph"):
        with _step_timing.collect_step_timings(chain):
            pytest.fail("cyclic graph accepted")
    with _step_timing.collect_step_timings(Work()) as timings:
        assert Work().run(42) == 42
    assert set(timings) == {"Work"}


@pytest.mark.parametrize("resolution", ["circular", "self-containing", "self"])
def test_resolution_contract_matches_exca(resolution: str) -> None:
    class ResolutionWork(ns.Step):
        def _run(self, value: int) -> int:
            return value

        def _resolve_step(self) -> ns.Step:
            if resolution == "self":
                return self
            if resolution == "self-containing":
                return ns.Chain(steps=[self])
            return type(self)()

    work = ResolutionWork()
    if resolution == "self":
        assert list(_step_timing._walk(work)) == [work]
        with _step_timing.collect_step_timings(work) as timings:
            assert work.run(42) == 42
        assert set(timings) == {"ResolutionWork"}
    else:
        message = "did not converge" if resolution == "circular" else "containing itself"
        with pytest.raises(RuntimeError, match=message):
            with _step_timing.collect_step_timings(work):
                pytest.fail("invalid resolution accepted")
        with _step_timing.collect_step_timings(Work()) as timings:
            assert Work().run(42) == 42
        assert set(timings) == {"Work"}


@pytest.mark.parametrize("batched", [False, True])
def test_dynamic_steps_cloudpickle_and_flags_before_during_after(batched: bool) -> None:
    class DynamicCall(ns.Step):
        def _run(self, value: int) -> int:
            return value + 1

    class DynamicBatch(ns.Step):
        def _run_batch(self, values: tp.Iterable[int]) -> tp.Iterator[int]:
            for value in values:
                yield value + 1

    cls = DynamicBatch if batched else DynamicCall
    work = cls()
    flags = cls._step_flags
    uid = identity.step_uid([work])
    base_methods = ns.Step._run, ns.Step._run_batch, ns.Step._run_items
    assert cloudpickle.loads(cloudpickle.dumps(work)).run(41) == 42
    with _step_timing.collect_step_timings(work) as timings:
        assert cloudpickle.loads(cloudpickle.dumps(work)).run(41) == 42
        with _step_timing.collect_step_timings(work) as nested:
            assert work.run(41) == 42
    assert set(timings) == set(nested) == {cls.__name__}
    snapshot = dict(timings)
    assert cloudpickle.loads(cloudpickle.dumps(work)).run(41) == 42
    assert timings == snapshot
    assert identity.step_uid([work]) == uid and cls._step_flags == flags
    assert (ns.Step._run, ns.Step._run_batch, ns.Step._run_items) == base_methods

    class InheritedCall(DynamicCall):
        pass

    class InheritedBatch(DynamicBatch):
        pass

    inherited = InheritedBatch if batched else InheritedCall
    assert inherited._step_flags == flags
    assert inherited().run(41) == 42


def test_main_dynamic_step_local_process_backend(tmp_path: Path) -> None:
    # notebook-style class through a real cloudpickle / submitit boundary; tmp_path only
    script = textwrap.dedent(
        """
        import os
        import sys
        import cloudpickle
        import neuralset as ns
        from exca.steps import identity
        from neuralreport._step_timing import collect_step_timings

        class NotebookWork(ns.Step):
            def _run(self, value: int) -> tuple[int, int]:
                return value + 1, os.getpid()

        work = NotebookWork(infra={
            "backend": "LocalProcess", "folder": sys.argv[1],
            "cpus_per_task": 1, "max_jobs": 1, "timeout_min": 1,
        })
        flags = NotebookWork._step_flags
        uid = identity.step_uid([work])
        cloudpickle.loads(cloudpickle.dumps(work))
        with collect_step_timings(work) as timings:
            copy = cloudpickle.loads(cloudpickle.dumps(work))
            results = list(copy.run_many([40, 41]))
        assert [v for v, _ in results] == [41, 42], results
        assert all(pid != os.getpid() for _, pid in results), results
        assert timings == {}, timings
        after = cloudpickle.loads(cloudpickle.dumps(work))
        assert list(after.run_many([40, 41])) == results
        assert identity.step_uid([after]) == uid
        assert NotebookWork._step_flags == flags
        print("dynamic __main__ LocalProcess cold/warm execution passed")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "synthetic-process-cache")],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cold/warm execution passed" in result.stdout


@pytest.mark.parametrize("failure", ["read", "gather"])
def test_lazy_scatter_exceptions_record_wait_and_clear_frames(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    scatter, carrier = _timed_gather(monkeypatch, failure)
    with pytest.raises(ValueError, match=f"{failure} failed"):
        with _step_timing.collect_step_timings(scatter) as timings:
            carrier["input"]
    assert timings == {"scoring (dispatch + wait)": 5.0 if failure == "read" else 6.0}
    with _step_timing.collect_step_timings(Work()) as recovered:
        assert Work().run(42) == 42
    assert recovered == {"Work": 0.0}
