# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Subject timing boundaries and cached/gathered attrs, without a real GPU."""

import datetime
import json
import typing as tp
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from exca import ConfDict
from exca.cachedict import CacheDict
from exca.steps.patterns import BranchResult

import neuralset as ns
from neuralreport import _timing
from neuralreport._analysis import analysis, models
from neuralreport._analysis.analysis import (
    Analysis,
    Prepare,
    ScatterDataset,
    subject_timings,
)
from neuralreport._analysis.estimators import Mapper
from neuralreport._analysis.metrics import Correlation
from neuralreport._analysis.splitters import Cv


@pytest.fixture
def timed_subject(monkeypatch: pytest.MonkeyPatch) -> tuple[Analysis, tp.Any, tp.Any]:
    clock = SimpleNamespace(
        now=0.0, pending=7.0, gpu=True, initialized=True, resolved=None, trace=[]
    )

    def synchronize(device: str | torch.device | None = None) -> None:
        clock.trace.append(("sync", str(device)))
        clock.now += clock.pending
        clock.pending = 0.0

    def work(est: Mapper, stage: str, seconds: float) -> None:
        clock.trace.append(stage)
        clock.now += 1.0
        if est._device is not None and torch.device(est._device).type == "cuda":
            clock.pending += seconds
        else:
            clock.now += seconds

    def load(est: Mapper, dset: tp.Any) -> None:
        est._device = clock.resolved or models._resolve_device(est.device)
        est._loaded = True
        work(est, "load", 2.0)

    def fit(est: Mapper, train: np.ndarray, events: pd.DataFrame) -> None:
        assert est._loaded
        est._fitted = float(train.sum())
        work(est, "fit", 3.0)

    def score(est: Mapper, test: np.ndarray, events: pd.DataFrame) -> xr.DataArray:
        work(est, "score", 5.0)
        return xr.DataArray(
            [est._fitted, float(test.sum())],
            dims="dim",
            coords={"dim": [0, 1]},
            attrs={"units": "score"},
            name="score",
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: clock.gpu)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: clock.initialized)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(_timing.time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(analysis, "progress", lambda iterable, **kwargs: iterable)
    monkeypatch.setattr(Mapper, "load", load)
    monkeypatch.setattr(Mapper, "fit", fit)
    monkeypatch.setattr(Mapper, "score", score)
    step = Analysis(estimator=Mapper(device="auto"), splitter=Cv(n_splits=2))
    dset = SimpleNamespace(
        triggers=pd.DataFrame({"subject": ["a"] * 4}, index=[4, 8, 12, 16])
    )
    return step, dset, clock


@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_cuda_timings_include_async_work_at_each_boundary(
    timed_subject: tuple[Analysis, tp.Any, tp.Any], device: tp.Any
) -> None:
    step, dset, clock = timed_subject
    step.estimator.device = device
    result = step._run(dset)
    assert clock.trace == [
        ("sync", "cuda"),
        "load",
        ("sync", "cuda"),
        ("sync", "cuda"),
        "fit",
        ("sync", "cuda"),
        ("sync", "cuda"),
        "score",
        ("sync", "cuda"),
        ("sync", "cuda"),
        "fit",
        ("sync", "cuda"),
        ("sync", "cuda"),
        "score",
        ("sync", "cuda"),
    ]
    assert result.attrs["nr_load_s"] == 3.0
    assert result.attrs["nr_fit_s"] == 8.0
    assert result.attrs["nr_score_s"] == 12.0
    assert clock.pending == 0.0
    assert clock.now == 30.0  # seven seconds of earlier work are not charged
    assert step.estimator._loaded is None  # subject's learned state is a copy
    stamp = datetime.datetime.fromisoformat(result.attrs["nr_computed_at"])
    assert stamp.utcoffset() == datetime.timedelta(0)
    assert result.attrs["units"] == "score"


@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_timing_does_not_initialize_cuda_before_loader_workers(
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
    monkeypatch: pytest.MonkeyPatch,
    device: tp.Literal["auto", "cuda"],
) -> None:
    step, dset, clock = timed_subject
    step.estimator.device = device
    step.estimator.num_workers = 2
    clock.initialized = False
    clock.pending = 0.0
    original_load = Mapper.load

    def load(est: Mapper, data: tp.Any) -> None:
        assert not clock.trace, "Timing initialized CUDA before the loader workers"
        assert est.num_workers == 2
        clock.initialized = True
        original_load(est, data)

    monkeypatch.setattr(Mapper, "load", load)
    result = step._run(dset)
    assert clock.trace[0] == "load"
    assert result.attrs["nr_load_s"] == 3.0
    assert result.attrs["nr_fit_s"] == 8.0
    assert result.attrs["nr_score_s"] == 12.0
    assert clock.pending == 0.0


@pytest.mark.parametrize("device, gpu", [(None, True), ("cpu", True), ("auto", False)])
def test_cpu_subjects_never_synchronize_cuda(
    timed_subject: tuple[Analysis, tp.Any, tp.Any], device: tp.Any, gpu: bool
) -> None:
    step, dset, clock = timed_subject
    step.estimator.device = device
    clock.gpu = gpu
    result = step._run(dset)
    assert result.attrs["nr_load_s"] == 3.0
    assert result.attrs["nr_fit_s"] == 8.0
    assert result.attrs["nr_score_s"] == 12.0
    assert result.attrs["nr_device"] == "cpu"
    assert clock.trace == ["load", "fit", "score", "fit", "score"]


def test_boundaries_use_the_device_resolved_by_load(
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
) -> None:
    step, dset, clock = timed_subject
    clock.resolved = "cuda:2"
    result = step._run(dset)
    syncs = [entry for entry in clock.trace if isinstance(entry, tuple)]
    assert syncs == [("sync", "cuda")] + [("sync", "cuda:2")] * 9
    assert result.attrs["nr_fit_s"] == 8.0
    assert result.attrs["nr_device"] == "cuda:2"


def test_cpu_resolution_is_not_replaced_by_auto_at_later_boundaries(
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
) -> None:
    step, dset, clock = timed_subject
    clock.resolved = "cpu"
    step._run(dset)
    assert [entry for entry in clock.trace if isinstance(entry, tuple)] == [
        ("sync", "cuda")
    ]


@pytest.mark.parametrize("device", [None, "cpu", "cuda", "auto", torch.device("cuda:2")])
def test_synchronize_without_gpu_is_inert(
    monkeypatch: pytest.MonkeyPatch, device: str | torch.device | None
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected(*args: tp.Any, **kwargs: tp.Any) -> None:
        pytest.fail("CUDA synchronization must not run without a GPU")

    monkeypatch.setattr(torch.cuda, "synchronize", unexpected)
    analysis._synchronize_cuda(device)


def test_timing_does_not_change_scores(
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
) -> None:
    step, dset, _ = timed_subject
    cuda = step._run(dset)
    step.estimator.device = None
    cpu = step._run(dset)
    xr.testing.assert_equal(cuda, cpu)


def test_cached_subject_attrs_and_gather_are_preserved(
    tmp_path: Path, timed_subject: tuple[Analysis, tp.Any, tp.Any]
) -> None:
    step, dset, _ = timed_subject
    computed = step._run(dset)
    computed.attrs["nr_computed_at"] = "2026-10-02T17:38:10+00:00"
    cache: CacheDict[xr.DataArray] = CacheDict(tmp_path, cache_type="Hdf5DataArray")
    with cache.write():
        cache["a"] = computed
    paths = list(tmp_path.glob("data/*.h5"))
    assert len(paths) == 1
    before = {path: path.stat().st_mtime_ns for path in paths}
    cached = CacheDict[xr.DataArray](tmp_path)["a"]
    xr.testing.assert_identical(cached, computed)

    old = computed.isel(split=[0]).copy(deep=True)
    old.attrs = {"units": "score"}
    scatter = ScatterDataset(over="subject", body=Prepare())
    gathered = scatter.gather(
        [BranchResult(branch="a", result=cached), BranchResult(branch="old", result=old)]
    )
    assert subject_timings(gathered) == {
        "a": {
            "load_s": 3.0,
            "fit_s": 8.0,
            "score_s": 12.0,
            "computed_at": "2026-10-02T17:38:10+00:00",
            "device": "cuda",
            "measurement_id": computed.attrs["nr_measurement_id"],
            "num_workers": 0,
        }
    }
    assert gathered.attrs["units"] == "score"
    assert not analysis._WORKER_ATTRS.intersection(gathered.attrs)
    assert np.isnan(gathered.sel(subject="old", split=1)).all()
    assert cached.attrs == computed.attrs
    assert old.attrs == {"units": "score"}
    assert {path: path.stat().st_mtime_ns for path in paths} == before
    with cache.write():
        cache["gathered"] = gathered
    restored = CacheDict[xr.DataArray](tmp_path)["gathered"]
    xr.testing.assert_identical(restored, gathered)
    assert subject_timings(restored) == subject_timings(gathered)


@pytest.mark.parametrize("raw", [None, "", "broken", "[]", "null", 123])
def test_subject_timings_without_valid_attrs_is_empty(raw: tp.Any) -> None:
    scores = xr.DataArray([1], attrs={analysis.SUBJECT_TIMINGS_ATTR: raw})
    assert subject_timings(scores) == {}
    assert subject_timings(None) == {}


def test_each_actual_subject_run_has_its_own_measurement(
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
) -> None:
    step, dset, _ = timed_subject
    step.estimator.num_workers = 2
    first = step._run(dset)
    second = step._run(dset)
    identity = first.attrs["nr_measurement_id"]
    assert str(uuid.UUID(identity)) == identity
    assert identity != second.attrs["nr_measurement_id"]
    assert first.attrs["nr_device"] == "cuda"
    assert first.attrs["nr_num_workers"] == 2
    assert step.estimator._loaded is None


def test_subject_execution_settings_do_not_change_scientific_cache_identity() -> None:
    first = Analysis(estimator=Mapper(device=None, num_workers=0))
    second = Analysis(estimator=Mapper(device="auto", num_workers=4))
    assert (
        ConfDict.from_model(first, uid=True).to_uid()
        == ConfDict.from_model(second, uid=True).to_uid()
    )
    changed = Analysis(estimator=Mapper(scoring=Correlation(mean=True)))
    assert (
        ConfDict.from_model(first, uid=True).to_uid()
        != ConfDict.from_model(changed, uid=True).to_uid()
    )


class SubjectTimingDataset(ns.Step):
    def _run(self) -> tp.Any:
        return SimpleNamespace(triggers=pd.DataFrame({"subject": ["a"] * 4}))


def test_cache_hit_keeps_original_measurement_and_execution_metadata(
    tmp_path: Path,
    timed_subject: tuple[Analysis, tp.Any, tp.Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step, _, clock = timed_subject

    def build(device: tp.Any, workers: int) -> ns.Chain:
        infra: tp.Any = {"backend": "Cached", "folder": tmp_path}
        return ns.Chain(
            steps=[
                SubjectTimingDataset(),
                Analysis(
                    estimator=Mapper(device=device, num_workers=workers),
                    splitter=step.splitter,
                    infra=infra,
                ),
            ]
        )

    original = build("auto", 2).run()
    trace = list(clock.trace)

    def unexpected(*args: tp.Any, **kwargs: tp.Any) -> None:
        pytest.fail("A scientific cache hit must not load or recompute the subject")

    monkeypatch.setattr(Mapper, "load", unexpected)
    cached = build("cpu", 4).run()
    xr.testing.assert_identical(original, cached)
    assert cached.attrs["nr_measurement_id"] == original.attrs["nr_measurement_id"]
    assert cached.attrs["nr_device"] == "cuda"
    assert cached.attrs["nr_num_workers"] == 2
    assert clock.trace == trace


def test_nested_subject_timings_validate_before_use_and_serialization() -> None:
    raw = {
        "a": {"load_s": 0, "fit_s": "bad", "score_s": float("nan"), "num_workers": 2},
        "b": None,
        "c": {"load_s": -1, "fit_s": 3, "device": "cpu", "measurement_id": "id-c"},
    }
    scores = xr.DataArray([1], attrs={analysis.SUBJECT_TIMINGS_ATTR: json.dumps(raw)})
    assert subject_timings(scores) == {
        "a": {"load_s": 0.0, "num_workers": 2},
        "c": {"fit_s": 3.0, "device": "cpu", "measurement_id": "id-c"},
    }
    assert subject_timings(SimpleNamespace(attrs=None)) == {}
    scatter = ScatterDataset(over="subject", body=Prepare())
    gathered = scatter.gather(
        [
            BranchResult(
                branch="a",
                result=xr.DataArray(
                    [1],
                    attrs={"nr_load_s": 0, "nr_fit_s": float("inf"), "nr_device": "cpu"},
                ),
            ),
            BranchResult(
                branch="b", result=xr.DataArray([2], attrs={"nr_score_s": None})
            ),
        ]
    )
    assert subject_timings(gathered) == {"a": {"load_s": 0.0, "device": "cpu"}}
    assert "Infinity" not in gathered.attrs[analysis.SUBJECT_TIMINGS_ATTR]
    assert not analysis._WORKER_ATTRS.intersection(gathered.attrs)
