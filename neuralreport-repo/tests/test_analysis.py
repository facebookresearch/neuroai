# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Config-dict test style; pydantic coerces dicts to typed fields at runtime.
# mypy: disable-error-code="arg-type,dict-item"

import glob
import importlib
import os
import subprocess
import sys
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import exca
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from exca.steps import identity, patterns
from helpers_analysis import FakeMultiChapter, RandomWord
from mne.decoding import ReceptiveField  # type: ignore[import-untyped]
from sklearn.linear_model import RidgeCV

import neuralset as ns
from neuralreport._analysis import Analysis, Prepare, ScatterDataset, models
from neuralreport._analysis.estimators import (
    Estimator,
    Mapper,
    SlidingWindow,
    StepwiseMapper,
    TimeGen,
    Trf,
)
from neuralreport._analysis.metrics import Correlation, Metric

FREQ = 100.0


def _continuous_study(tmp_path: Path) -> list[ns.Step]:
    # build the study/transform step instances via the ns discriminated bases
    study = ns.events.Study.model_validate(
        {"name": "Test2023Meg", "path": str(tmp_path / "data")}
    )
    fake = FakeMultiChapter(path=tmp_path)
    chunk = ns.events.EventsTransform.model_validate(
        {"name": "ChunkEvents", "event_type_to_chunk": "Audio", "max_duration": 5}
    )
    return [study, fake, chunk]


def _epoch_study(tmp_path: Path) -> list[ns.Step]:
    study = ns.events.Study.model_validate(
        {"name": "Test2023Meg", "path": str(tmp_path / "data")}
    )
    # RandomWord adds many word lengths + extra words (variability for CV)
    return [study, RandomWord()]


def _continuous_segmenter() -> ns.Segmenter:
    return ns.Segmenter(
        trigger_query='type=="Audio"',
        start=0.0,
        duration=None,
        drop_incomplete=True,
        extractors={
            "x": {"name": "WordLength", "aggregation": "sum", "frequency": FREQ},
            "y": {"name": "MegExtractor", "picks": "meg", "frequency": FREQ},
        },
    )


def _epoch_segmenter() -> ns.Segmenter:
    # trigger on Words, fixed 0.6s epoch; x = neuro (3-D), y = word length (2-D static)
    return ns.Segmenter(
        trigger_query='type=="Word"',
        start=-0.1,
        duration=0.6,
        drop_incomplete=True,
        extractors={
            "x": {"name": "MegExtractor", "picks": "meg"},
            "y": {"name": "WordLength", "aggregation": "trigger"},
        },
    )


SCORING = {"name": "corr", "mean": False}


def _continuous_chain(tmp_path: Path, estimator: Estimator) -> ns.Chain:
    return ns.Chain(
        steps=[
            *_continuous_study(tmp_path),
            _continuous_segmenter(),
            Prepare(),
            ScatterDataset(
                over="subject",
                body=Analysis(
                    estimator=estimator,
                    splitter={"name": "Cv", "n_splits": 2, "group": "filepath"},
                ),
            ),
        ]
    )


def _epoch_chain(tmp_path: Path, estimator: Estimator) -> ns.Chain:
    return ns.Chain(
        steps=[
            *_epoch_study(tmp_path),
            _epoch_segmenter(),
            Prepare(),
            ScatterDataset(
                over="subject",
                body=Analysis(
                    estimator=estimator,
                    splitter={"name": "Cv", "n_splits": 3},
                ),
            ),
        ]
    )


def test_continuous_estimators(tmp_path: Path):
    lags = [-0.05, 0.0, 0.1, 0.2]
    estimators = {
        "Mapper": Mapper(scoring=SCORING),
        "Trf": Trf(tmin=0.0, tmax=0.0, scoring=SCORING),
        "StepwiseMapper": StepwiseMapper(lags=lags, scoring=SCORING),
    }
    scores = {
        name: _continuous_chain(tmp_path, estimator).run()
        for name, estimator in estimators.items()
    }
    for name, score in scores.items():
        assert score.sizes["subject"] == 3, name
        assert score.sizes["split"] == 2, name
        assert score.sizes["dim"] == 21, f"{name}: the MegExtractor channels (y)"
    assert scores["Mapper"].sizes["test_query"] == 1
    stepwise = scores["StepwiseMapper"]
    assert stepwise.sizes["lag"] == len(lags), "one fit per lag: a curve in the report"
    assert list(stepwise.coords["lag"].values) == lags


def test_stepwise_pairs_within_segments_and_reports_sampled_lags(monkeypatch):
    class PairRecorder:
        def fit(self, x, y):
            self.train = (x, y)

        def predict(self, x):
            self.test_x = x
            return x

    monkeypatch.setattr(
        models.LinearPipelineConfig, "build", lambda *a, **kw: PairRecorder()
    )
    estimator = StepwiseMapper(
        lags=[-0.6, 0.1, 0.6, 1.2], test_query=["index >= 0", "index < 0"]
    )
    segments = [np.array([1.0, 2.0, 3.0])[:, None], np.array([10.0, 20.0, 30.0])[:, None]]
    estimator._loaded = {"frequency": 1.0, "segs": {"x": segments, "y": segments}}
    indices, events = np.arange(2), pd.DataFrame(index=range(2))
    estimator.fit(indices, events)
    scores = estimator.score(indices, events)
    np.testing.assert_array_equal(scores.lag, [-1, 0, 1])
    assert scores.sel(test_query="index < 0").isnull().all()
    score = scores.sel(test_query="index >= 0")
    pairs = {
        -1: ([2, 3, 20, 30], [1, 2, 10, 20]),
        0: ([1, 2, 3, 10, 20, 30], [1, 2, 3, 10, 20, 30]),
        1: ([1, 2, 10, 20], [2, 3, 20, 30]),
    }
    for _, shift, model in estimator._fitted:
        np.testing.assert_array_equal(
            np.column_stack(model.train), np.array(pairs[shift]).T
        )
        np.testing.assert_array_equal(model.test_x[:, 0], pairs[shift][0])
        np.testing.assert_allclose(score.sel(lag=shift), estimator.scoring(*model.train))


def test_sliding_window_encoding_matches_independent_time_fits():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(20, 3))
    y = x @ rng.normal(size=(3, 8)) + rng.normal(size=(20, 8)) * 0.5
    y = y.reshape(20, 2, 4)
    times = 0.05 + np.arange(4) / 4
    train, test = np.arange(12), np.arange(12, 20)
    events = pd.DataFrame(index=range(20))
    for per_target in (False, True):
        window = SlidingWindow(
            train_slice=[1, None, 2],
            model={"estimator": {"name": "RidgeCV", "alpha_per_target": per_target}},
        )
        window._loaded = dict(time_resolved=y, static=x, target_tr=True, times=times)
        window.fit(train, events)
        score = window.score(test, events).isel(train_shift=0, test_query=0, test_shift=0)
        np.testing.assert_array_equal(score.time, times[[1, 3]])
        for t in (1, 3):
            reference = window.model.build().fit(x[train], y[train, :, t])
            expected = window.scoring(reference.predict(x[test]), y[test, :, t])
            np.testing.assert_allclose(score.sel(time=times[t]), expected, atol=1e-10)


def test_classifier_requires_two_classes_after_train_query():
    estimator = SlidingWindow(
        train_query="choose", model={"estimator": {"name": "RidgeClassifierCV"}}
    )
    estimator._loaded = dict(
        time_resolved=np.arange(12.0).reshape(4, 3, 1),
        static=np.array([[0], [0], [1], [1]]),
        target_tr=False,
        times=np.array([0.0]),
    )
    indices = np.arange(4)
    events = pd.DataFrame({"choose": [False, False, False, False]})
    with pytest.raises(ValueError, match="Training fold selected no segments"):
        estimator.fit(indices, events)
    events.loc[:1, "choose"] = True
    with pytest.raises(ValueError, match="at least two classes"):
        estimator.fit(indices, events)
    events.loc[2, "choose"] = True
    estimator.fit(indices, events)


def test_epoch_estimators(tmp_path: Path):
    expected = -0.1 + np.arange(60) / FREQ
    scores = _epoch_chain(tmp_path, SlidingWindow(scoring=SCORING)).run()
    assert scores.sizes["subject"] == 3
    assert not {"train_time", "test_time"} & set(scores.dims)
    np.testing.assert_allclose(scores["time"], expected, rtol=0, atol=1e-12)
    scores = _epoch_chain(tmp_path, TimeGen(scoring=SCORING)).run()
    for dim in ("train_time", "test_time"):
        np.testing.assert_allclose(scores[dim], expected, rtol=0, atol=1e-12)


def test_epoch_grid_checks_selected_native_rates_and_padding() -> None:
    rows = []
    for index, rate in enumerate((2.0, 2.2)):
        timeline = f"run-{index}"
        rows.extend(
            [
                dict(
                    type="Fmri",
                    timeline=timeline,
                    subject="s1",
                    start=0.0,
                    duration=5.0,
                    frequency=rate,
                    filepath=f"/synthetic/{index}.nii",
                ),
                dict(
                    type="Word", timeline=timeline, start=1.0, duration=0.2, text="test"
                ),
            ]
        )
    events = ns.events.standardize_events(pd.DataFrame(rows))
    segments = ns.segments.list_segments(
        events, events["type"] == "Word", start=0.05, duration=1.0
    )
    estimator = TimeGen()
    native = ns.extractors.FmriExtractor()
    np.testing.assert_allclose(
        estimator._sample_grid(native, segments[:1], 2), [0.05, 0.55]
    )
    with pytest.raises(ValueError, match="Epochs require one sample rate"):
        estimator._sample_grid(native, segments, 2)
    numeric = ns.extractors.FmriExtractor(frequency=4.0)
    np.testing.assert_allclose(
        estimator._sample_grid(numeric, segments, 4), [0.05, 0.3, 0.55, 0.8]
    )
    with pytest.raises(ValueError, match="unpadded sample counts"):
        estimator._sample_grid(numeric, segments, 5)


def test_sliding_window_assembles_diagonal_without_timegen_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = SlidingWindow(
        train_shift=2, test_shifts=[1, -1], test_query=["label == 2", "label == 1"]
    )
    cells = {
        (0.3, 0.3, -1, "label == 1"): np.array([3.0, np.nan]),
        (0.1, 0.1, 1, "label == 2"): np.array([1.0, 2.0]),
        (0.3, 0.3, 1, "label == 1"): np.array([4.0, 5.0]),
    }
    grid = TimeGen._cells_to_dataarray(window, cells)
    times = grid["train_time"].values
    expected = xr.concat(
        [grid.sel(train_time=t, test_time=t, drop=True) for t in times], dim="time"
    ).assign_coords(time=("time", times))

    def no_grid(*args):
        pytest.fail("SlidingWindow must not construct the full time-generalization grid")

    monkeypatch.setattr(TimeGen, "_cells_to_dataarray", no_grid)
    xr.testing.assert_identical(window._cells_to_dataarray(cells), expected)

    cells[(0.1, 0.3, 1, "label == 2")] = np.array([6.0, 7.0])
    with pytest.raises(ValueError, match="off-diagonal score cell"):
        window._cells_to_dataarray(cells)


def test_process_backend_matches_inline(tmp_path: Path):
    # exca ships only the chain recipe: the unpicklable dataset is rebuilt in workers
    def build(body_infra) -> ns.Chain:
        return ns.Chain(
            steps=[
                *_continuous_study(tmp_path),
                _continuous_segmenter(),
                Prepare(),
                ScatterDataset(
                    over="subject",
                    body=Analysis(
                        estimator=Mapper(scoring=SCORING),
                        splitter={"name": "Cv", "n_splits": 2, "group": "filepath"},
                        infra=body_infra,
                    ),
                ),
            ]
        )

    inline = build(None).run()  # generates the synthetic study on disk first
    parallel = build(
        {"backend": "ProcessPool", "folder": str(tmp_path / "scatter")}
    ).run()
    assert set(parallel.subject.values.tolist()) == set(inline.subject.values.tolist())
    xr.testing.assert_allclose(inline.sortby("subject"), parallel.sortby("subject"))


def test_chain_from_config(tmp_path: Path):
    config = {
        "steps": [
            {"name": "Test2023Meg", "path": str(tmp_path / "data")},
            {"name": "RandomWord"},
            {
                "name": "Segmenter",
                "trigger_query": 'type=="Word"',
                "start": -0.1,
                "duration": 0.6,
                "drop_incomplete": True,
                "extractors": {
                    "x": {"name": "MegExtractor", "picks": "meg"},
                    "y": {"name": "WordLength", "aggregation": "trigger"},
                },
            },
            {"name": "Prepare"},
            {
                "name": "ScatterDataset",
                "over": "subject",
                "body": {
                    "name": "Analysis",
                    "estimator": {"name": "SlidingWindow", "scoring": SCORING},
                    "splitter": {"name": "Cv", "n_splits": 3},
                },
            },
        ],
    }
    from_config = ns.Chain.model_validate(config)
    assert [type(s).__name__ for s in from_config._step_sequence()] == [
        "Test2023Meg",
        "RandomWord",
        "Segmenter",
        "Prepare",
        "ScatterDataset",
    ]

    reference = _epoch_chain(tmp_path, SlidingWindow(scoring=SCORING))
    xr.testing.assert_allclose(
        from_config.run().sortby("subject"), reference.run().sortby("subject")
    )


# numpy LAPACK and torch agree to fp noise only
_PARITY_ATOL = 5e-4

# name -> (estimator factory taking the device, chain builder)
_PARITY_CASES = {
    "Mapper": (lambda d: Mapper(scoring=SCORING, device=d), _continuous_chain),
    "Trf": (
        lambda d: Trf(tmin=-0.2, tmax=0.5, scoring=SCORING, device=d),
        _continuous_chain,
    ),
    "SlidingWindow": (lambda d: SlidingWindow(scoring=SCORING, device=d), _epoch_chain),
    "TimeGen": (lambda d: TimeGen(scoring=SCORING, device=d), _epoch_chain),
}


@pytest.mark.parametrize("name", list(_PARITY_CASES))
def test_device_parity(tmp_path: Path, name: str):
    # no infra: every run recomputes, the device-free uid shares no cache
    factory, build_chain = _PARITY_CASES[name]
    reference = build_chain(tmp_path, factory(None)).run().sortby("subject")
    cpu = build_chain(tmp_path, factory("cpu")).run().sortby("subject")
    xr.testing.assert_allclose(cpu, reference, atol=_PARITY_ATOL)  # numpy vs torch-cpu


def test_device_excluded_from_uid():
    def uid(model) -> str:
        return exca.ConfDict.from_model(model, uid=True, exclude_defaults=True).to_uid()

    base = uid(Mapper(scoring=SCORING, device=None))
    msg = "the device only swaps the backend, not the cache uid"
    for device in ("cpu", "cuda", "auto"):
        assert base == uid(Mapper(scoring=SCORING, device=device)), msg
    a_none = uid(Analysis(estimator=Mapper(scoring=SCORING, device=None)))
    a_cuda = uid(Analysis(estimator=Mapper(scoring=SCORING, device="cuda")))
    assert a_none == a_cuda, "nested in Analysis too"
    assert base != uid(Mapper(scoring={"name": "corr", "mean": True})), "a real parameter"


def test_resolve_device_auto(monkeypatch: pytest.MonkeyPatch, caplog: tp.Any) -> None:
    assert models._resolve_device(None) is None
    assert models._resolve_device("cpu") == "cpu"
    assert models._resolve_device("cuda") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert models._resolve_device("auto") == "cuda", "auto: cuda with a GPU"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with caplog.at_level("WARNING"):
        assert models._resolve_device("auto") is None, "else the numpy path"
    assert "no CUDA GPU" in caplog.text, "with a warning"


@pytest.mark.parametrize("name", list(_PARITY_CASES))
def test_device_auto_without_gpu_matches_numpy(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    factory, build_chain = _PARITY_CASES[name]
    reference = build_chain(tmp_path, factory(None)).run().sortby("subject")
    auto = build_chain(tmp_path, factory("auto")).run().sortby("subject")
    xr.testing.assert_allclose(auto, reference, atol=_PARITY_ATOL)


@pytest.mark.parametrize("tmin, tmax", [(-0.2, 0.5), (0.1, 0.3), (-0.3, -0.1)])
@pytest.mark.parametrize("to_backend", [np.asarray, torch.from_numpy])
def test_delayed_regressor_matches_mne(tmin: float, tmax: float, to_backend: tp.Any):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3)) + 1.0  # nonzero mean: edges are mean-filled
    Y = rng.normal(size=(200, 2))
    rf = ReceptiveField(tmin, tmax, sfreq=10.0, estimator=RidgeCV())
    expected = rf.fit(X, Y).predict(X)
    model = models._DelayedRegressor(RidgeCV(), tmin, tmax, frequency=10.0)
    pred = model.fit(to_backend(X), to_backend(Y)).predict(to_backend(X))
    msg = "the Array API TRF reproduces mne's ReceptiveField"
    np.testing.assert_allclose(np.asarray(pred), expected, atol=1e-8, err_msg=msg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("name", ["Mapper", "Trf"])
def test_continuous_device_parity_cuda(tmp_path: Path, name: str):
    # continuous estimators only: n_samples >> n_features selects RidgeCV's 'svd' GCV;
    # this fixture's ~21 channels and few trials per fold push SlidingWindow/TimeGen
    # to 'eigen', which has a CUDA device bug in sklearn 1.8 (real decoding: 'svd')
    factory, build_chain = _PARITY_CASES[name]
    ref = build_chain(tmp_path, factory("cpu")).run().sortby("subject")
    gpu = build_chain(tmp_path, factory("cuda")).run().sortby("subject")
    assert np.isfinite(gpu.values).any()
    xr.testing.assert_allclose(gpu, ref, atol=_PARITY_ATOL)


def test_custom_metric_open_union(tmp_path: Path):
    class CountChannels(Metric):
        def __call__(self, x, y):
            return np.zeros(np.atleast_2d(y).shape[1])

    assert isinstance(Mapper(scoring=CountChannels()).scoring, CountChannels)
    by_name = Mapper(scoring={"name": "CountChannels"}).scoring
    assert isinstance(by_name, CountChannels), "Metric must be an open union"
    alias = Mapper(scoring={"name": "corr"}).scoring
    assert isinstance(alias, Correlation), "the legacy short name"
    scores = _continuous_chain(tmp_path, Mapper(scoring=CountChannels())).run()
    assert scores.sizes["subject"] == 3, "a custom metric runs through a chain"


def _branch_uid(tmp_path: Path, query: str | None, flag: bool) -> str:
    """The per-branch step uid, as ``Scatter._run_items`` resolves it (exca
    internals: see "exca API surface" in ``docs/architecture.md``)."""
    study = ns.events.Study.model_validate(
        {
            "name": "Test2023Meg",
            "path": str(tmp_path / "data"),
            **({"query": query} if query else {}),
        }
    )
    scatter = ScatterDataset(
        over="subject",
        inherit_upstream_branch_excludes=flag,
        body=Analysis(
            estimator=SlidingWindow(scoring=SCORING),
            splitter={"name": "Cv", "n_splits": 3},
        ),
    )
    upstream = tuple(study._uid_steps())
    branch_steps = patterns._BranchKeyer.from_scatter(scatter, upstream).steps
    return identity.step_uid(branch_steps + tuple(scatter._body()._uid_steps()))


def test_scatter_branch_uid_ignores_upstream_query(tmp_path: Path) -> None:
    assert _branch_uid(tmp_path, "subject_index < 2", flag=False) != _branch_uid(
        tmp_path, None, flag=False
    ), "without the flag, the query forks the key"
    with_query = _branch_uid(tmp_path, "subject_index < 2", flag=True)
    no_query = _branch_uid(tmp_path, None, flag=True)
    assert with_query == no_query, "a branch depends on its subject, not on the cohort"
    msg = "the shared location is the plain no-query path"
    assert with_query == _branch_uid(tmp_path, None, flag=False), msg


def test_inherit_upstream_branch_excludes_reuses_subjects_across_queries(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"

    def build(query: str | None) -> ns.Chain:
        study = ns.events.Study.model_validate(
            {
                "name": "Test2023Meg",
                "path": str(tmp_path / "data"),
                **({"query": query} if query else {}),
            }
        )
        return ns.Chain(
            steps=[
                study,
                RandomWord(),
                _epoch_segmenter(),
                Prepare(),
                ScatterDataset(
                    over="subject",
                    inherit_upstream_branch_excludes=True,
                    body=Analysis(
                        estimator=SlidingWindow(scoring=SCORING),
                        splitter={"name": "Cv", "n_splits": 3},
                        infra={"backend": "Cached", "folder": str(cache)},
                    ),
                ),
            ],
        )

    light = build("subject_index < 2").run()
    assert light.sizes["subject"] == 2
    light_h5 = glob.glob(str(cache / "**" / "*.h5"), recursive=True)
    assert len(light_h5) == 2, "light should write one .h5 per subject"
    before = {p: os.path.getmtime(p) for p in light_h5}

    full = build(None).run()
    assert full.sizes["subject"] == 3

    for path, mtime in before.items():
        assert os.path.exists(path), f"light .h5 vanished (recomputed elsewhere): {path}"
        assert os.path.getmtime(path) == mtime, f"light .h5 was rewritten: {path}"
    n_blobs = len(glob.glob(str(cache / "**" / "*.h5"), recursive=True))
    assert n_blobs == 3, "the subset's subjects are reused: only the third is new"

    shared = sorted(set(light.subject.values) & set(full.subject.values))
    assert len(shared) == 2
    xr.testing.assert_allclose(
        light.sel(subject=shared).sortby("subject"),
        full.sel(subject=shared).sortby("subject"),
    )


def test_building_a_chain_does_not_import_neuralyze() -> None:
    # both register Hdf5DataArray and the same NamedModel names: one process only
    script = """
import sys
from neuralreport._analysis import Analysis, ScatterDataset
from neuralreport._analysis.estimators import SlidingWindow
ScatterDataset(over="subject", body=Analysis(estimator=SlidingWindow()))
assert "neuralyze" not in sys.modules, sorted(
    m for m in sys.modules if m.startswith("neuralyze")
)
"""
    # the parent's sys.path: the checkout under test, not an installed neuralreport
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    subprocess.run([sys.executable, "-c", script], check=True, env=env)


def test_importing_after_neuralyze_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "neuralyze.chains", object())
    monkeypatch.delitem(sys.modules, "neuralreport._analysis")
    # not exca's bare "Name collision: 'Hdf5DataArray'", which names neither package
    with pytest.raises(ImportError, match="cannot share a process"):
        importlib.import_module("neuralreport._analysis")


# Cache identities include the public model field, including explicit sklearn.
_RECORDED_UIDS = {
    "SlidingWindow": (
        SlidingWindow(scoring=SCORING),
        "name=Analysis,splitter={name=Cv,n_splits=3},"
        "estimator={score_validity=1,name=SlidingWindow,epoch_sample_grid=1,model.estimator.n...12-8f2c46d8",
    ),
    "Trf": (
        Trf(tmin=-0.2, tmax=0.5, scoring=SCORING),
        "name=Analysis,splitter={name=Cv,n_splits=3},"
        "estimator={name=Trf,tmax=0.50,tmin=-0.20,score_validity=1,segment_boundaries=1,model...24-71405340",
    ),
    "StepwiseMapper": (
        StepwiseMapper(lags=[-0.05, 0.0, 0.1], scoring=SCORING),
        "name=Analysis,splitter={name=Cv,n_splits=3},"
        "estimator={score_validity=1,lags=(-0.05,0,0.10),name=StepwiseMapper,segment_boundari...34-03c3b12f",
    ),
    "Mapper": (
        Mapper(scoring=SCORING),
        "name=Analysis,splitter={name=Cv,n_splits=3},"
        "estimator={name=Mapper,score_validity=1,model.estimator.name=RidgeCV}-df2598e1",
    ),
}


@pytest.mark.parametrize("name", list(_RECORDED_UIDS))
def test_analysis_uid_is_stable(name: str) -> None:
    estimator, expected = _RECORDED_UIDS[name]
    estimator = type(estimator).model_validate(
        {
            **estimator.model_dump(),
            "model": {"estimator": {"name": "RidgeCV", "backend": "sklearn"}},
        }
    )
    analysis = Analysis(estimator=estimator, splitter={"name": "Cv", "n_splits": 3})
    conf = exca.ConfDict.from_model(analysis, uid=True, exclude_defaults=True)
    msg = "a changed uid silently orphans every cached result under it"
    assert conf.to_uid() == expected, msg


def test_scatter_gather_pads_uneven_splits() -> None:
    # Cv caps folds per subject: branches can carry different split counts
    def scores(n: int, clock: tuple[float, float]) -> xr.DataArray:
        return xr.DataArray(
            np.ones((n, 2)),
            dims=("split", "time"),
            coords={"split": range(n), "time": list(clock)},
        )

    scatter = ScatterDataset(body=Prepare(), over="subject")
    first = patterns.BranchResult(branch="a", result=scores(5, (0.0, 0.1)))
    near = patterns.BranchResult(branch="b", result=scores(3, (1e-14, 0.1)))
    out = scatter.gather([first, near])
    assert out.sizes == {"subject": 2, "split": 5, "time": 2}
    np.testing.assert_array_equal(out["time"], [0.0, 0.1])
    assert np.isnan(out.sel(subject="b", split=[3, 4])).all()
    assert out.mean("split").notnull().all()

    different = patterns.BranchResult(branch="b", result=scores(3, (0.0, 0.12)))
    with pytest.raises(ValueError, match="Incompatible 'time' grid.*'b'"):
        scatter.gather([first, different])
    unlabeled = patterns.BranchResult(branch="a", result=first.result.drop_vars("time"))
    with pytest.raises(
        ValueError, match="Missing or invalid 'time' grid for subject 'a'"
    ):
        scatter.gather([unlabeled, near])


@pytest.mark.parametrize("backend", ["sklearn", "blockwise"])
@pytest.mark.parametrize(
    "to_backend,dtype,y_scaler,alpha_per_target,fit_intercept",
    [
        (np.asarray, np.float64, None, False, False),
        (np.asarray, np.float32, "StandardScaler", False, True),
        (np.asarray, np.float64, "StandardScaler", True, True),
        (np.asarray, np.float32, None, True, True),
        (torch.from_numpy, np.float32, None, False, False),
        (torch.from_numpy, np.float64, "StandardScaler", False, False),
        (torch.from_numpy, np.float64, None, False, True),
        (torch.from_numpy, np.float32, "StandardScaler", True, True),
    ],
)
def test_ridge_cpu_numerical_parity(
    backend, to_backend, dtype, y_scaler, alpha_per_target, fit_intercept
):
    rng = np.random.default_rng(83)
    x = (rng.normal(size=(64, 7)) + 2).astype(dtype)
    y = (
        x @ rng.normal(size=(7, 3)) + rng.normal(size=(64, 3)) * [0.1, 2, 10] + 5
    ).astype(dtype)
    test = (rng.normal(size=(11, 7)) - 3).astype(dtype)
    original_x, original_y = x.copy(), y.copy()
    config = dict(
        alphas=[0.1, 1, 10, 100],
        fit_intercept=fit_intercept,
        alpha_per_target=alpha_per_target,
        y_scaler=y_scaler,
    )
    expected = models.RidgeCVConfig(backend="sklearn", **config).build().fit(x, y)
    actual = models.RidgeCVConfig(backend=backend, block_size=9, **config).build(
        device="cpu"
    )
    with models._array_api_setup_context(to_backend(x)):
        actual.fit(to_backend(x), to_backend(y))
        pred = actual.predict(to_backend(test))
    np.testing.assert_allclose(
        np.asarray(pred), expected.predict(test), atol=2e-4, rtol=2e-4
    )
    regressor = expected.regressor_ if y_scaler else expected
    actual_regressor = actual.regressor_ if backend == "sklearn" and y_scaler else actual
    np.testing.assert_allclose(
        np.asarray(actual_regressor.alpha_), regressor.alpha_, rtol=2e-7, atol=0
    )
    np.testing.assert_allclose(
        np.asarray(actual_regressor.coef_), regressor.coef_, atol=2e-4, rtol=2e-4
    )
    np.testing.assert_allclose(
        np.asarray(actual_regressor.intercept_),
        regressor.intercept_,
        atol=2e-4,
        rtol=2e-4,
    )
    if to_backend is torch.from_numpy:
        assert isinstance(pred, torch.Tensor) and pred.device.type == "cpu"
    else:
        assert isinstance(pred, np.ndarray)
    np.testing.assert_array_equal(x, original_x)
    np.testing.assert_array_equal(y, original_y)


@pytest.mark.parametrize("n_targets", [None, 1, 3])
@pytest.mark.parametrize("y_scaler", [None, "StandardScaler", "RobustScaler"])
def test_blockwise_robust_target_and_single_target_shapes(n_targets, y_scaler):
    rng = np.random.default_rng(90)
    x = rng.normal(size=(40, 5))
    y = rng.normal(size=(40, n_targets or 1)) + 3
    if n_targets is None:
        y = y[:, 0]
    cfg = dict(alphas=[0.1, 1, 10], y_scaler=y_scaler)
    expected = models.RidgeCVConfig(backend="sklearn", **cfg).build().fit(x, y).predict(x)
    actual = models.RidgeCVConfig(**cfg).build().fit(x, y).predict(x)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-9)


@pytest.mark.parametrize("alpha_per_target", [False, True])
@pytest.mark.parametrize("fit_intercept", [False, True])
def test_blockwise_exact_loo_statistics(alpha_per_target, fit_intercept):
    rng = np.random.default_rng(61)
    x = rng.normal(size=(17, 23)) + 1
    y = rng.normal(size=(17, 3))
    alphas = [10, 0.1, 1, 10]
    reference = RidgeCV(
        alphas=alphas,
        alpha_per_target=alpha_per_target,
        fit_intercept=fit_intercept,
        store_cv_results=True,
    ).fit(x, y)
    actual = models.BlockwiseRidgeCV(
        alphas=alphas,
        alpha_per_target=alpha_per_target,
        fit_intercept=fit_intercept,
        device="cpu",
        block_size=4,
    ).fit(x, y)
    expected_mse = reference.cv_results_.mean(axis=0).T
    np.testing.assert_allclose(actual.cv_mse_, expected_mse, rtol=1e-8, atol=1e-8)
    np.testing.assert_array_equal(actual.alpha_, reference.alpha_)
    np.testing.assert_allclose(
        actual.best_score_, reference.best_score_, rtol=1e-8, atol=1e-8
    )
    np.testing.assert_allclose(actual.predict(x), reference.predict(x), atol=1e-8)


@pytest.mark.parametrize("backend", ["sklearn", "blockwise"])
@pytest.mark.parametrize("name", ["Mapper", "StepwiseMapper", "TimeGen", "SlidingWindow"])
@pytest.mark.parametrize("device", [None, "cpu"])
def test_estimator_ridge_device_and_nonlag_dispatch(backend, name, device, monkeypatch):
    rng = np.random.default_rng(93)
    x = rng.normal(size=(24, 3)).astype(np.float32)
    y = (x[:, :2] + rng.normal(size=(24, 2)) * 0.1).astype(np.float32)
    convert = torch.from_numpy if device == "cpu" else np.asarray

    def forbidden(*args, **kwargs):
        pytest.fail("Non-TRF estimators must not allocate a delayed design")

    monkeypatch.setattr(models._DelayedRegressor, "_delay", forbidden)
    config = {"estimator": {"name": "RidgeCV", "backend": backend, "block_size": 5}}
    estimator_cls = {
        "Mapper": Mapper,
        "StepwiseMapper": StepwiseMapper,
        "TimeGen": TimeGen,
        "SlidingWindow": SlidingWindow,
    }[name]
    est = estimator_cls(model=config, device=device)
    events = pd.DataFrame({"label": range(24)})
    if name in ("Mapper", "StepwiseMapper"):
        est._loaded = {
            "segs": {
                "x": [convert(x[:12]), convert(x[12:])],
                "y": [convert(y[:12]), convert(y[12:])],
            },
            "frequency": 10.0,
        }
        events = events.iloc[:2]
        est.fit(np.array([0]), events)
        scores = est.score(np.array([1]), events)
        fitted = est._fitted[0][2] if name == "StepwiseMapper" else est._fitted
    else:
        est._loaded = {
            "time_resolved": convert(np.stack([x, x], axis=-1)),
            "static": convert(y),
            "target_tr": False,
            "times": np.array([0.0, 0.1]),
        }
        est.fit(np.arange(12), events)
        scores = est.score(np.arange(12, 24), events)
        fitted = est._fitted[0][2]
    assert np.isfinite(scores.values).all()
    if backend == "blockwise":
        regressor = fitted.steps[-1][1]
        assert (
            isinstance(regressor, models.BlockwiseRidgeCV) and regressor.device == "cpu"
        )


@pytest.mark.parametrize(
    "kwargs", [{"cv_alpha": True}, {"solver": "svd"}, {"solver": "cholesky"}]
)
def test_blockwise_unsupported_selection_is_not_fallback(kwargs):
    with pytest.raises(ValueError, match="exact training LOO"):
        models.RidgeCVConfig(**kwargs).build()


@pytest.mark.parametrize("model_name", ["RidgeClassifierCV", "DummyClassifier"])
def test_nonregression_pipeline_build_accepts_inherited_device(model_name):
    model = models.LinearPipelineConfig(estimator={"name": model_name}).build(
        device="cpu"
    )
    x = np.arange(40.0).reshape(20, 2)
    model.fit(x, np.arange(20) % 2)
    assert model.predict(x).shape == (20,)


def test_blockwise_cuda_unavailable_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = models.RidgeCVConfig().build(device="cuda")
    assert model.device == "cuda"
    with pytest.raises(RuntimeError, match="available CUDA"):
        model.fit(np.ones((4, 2)), np.ones((4, 1)))


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_blockwise_block_size_validation(value):
    with pytest.raises(ValueError, match="block_size"):
        models.BlockwiseRidgeCV(device="cpu", block_size=value).fit(
            np.ones((4, 2)), np.ones(4)
        )
    if value in (0, -1, 2.5):
        with pytest.raises(ValueError):
            models.RidgeCVConfig(block_size=value)


@pytest.mark.parametrize(
    "problem",
    ["nonfinite_x", "nonfinite_y", "integer_x", "shape", "weights", "one_sample"],
)
def test_blockwise_input_guards(problem):
    x = np.ones((4, 2))
    y = np.arange(4.0)
    kwargs = {}
    if problem == "nonfinite_x":
        x[0, 0] = np.nan
    elif problem == "nonfinite_y":
        y[0] = np.inf
    elif problem == "integer_x":
        x = x.astype(int)
    elif problem == "shape":
        y = y[:-1]
    elif problem == "weights":
        kwargs["sample_weight"] = np.ones(4)
    else:
        x, y = x[:1], y[:1]
    model = models.BlockwiseRidgeCV(device="cpu")
    with pytest.raises(ValueError):
        model.fit(x, y, **kwargs)
    assert not hasattr(model, "coef_")


def test_blockwise_fitted_state_prediction_and_failure_guards(monkeypatch):
    rng = np.random.default_rng(76)
    x = rng.normal(size=(10, 3))
    y = rng.normal(size=(10, 2))
    model = models.BlockwiseRidgeCV(device="cpu", alphas=[1.0])
    with pytest.raises(ValueError):
        model.predict(x)
    model.fit(x, y)
    with pytest.raises(ValueError, match="features/delays"):
        model.predict(np.ones((4, 2)))
    with pytest.raises(ValueError, match="dtype"):
        model.predict(torch.from_numpy(x.astype(np.float32)))

    def failed(*args, **kwargs):
        raise RuntimeError("synthetic eigen failure")

    monkeypatch.setattr(torch.linalg, "eigh", failed)
    fresh = models.BlockwiseRidgeCV(device="cpu")
    with pytest.raises(RuntimeError, match="synthetic eigen failure"):
        fresh.fit(x, y)
    assert not hasattr(fresh, "coef_")


@pytest.mark.parametrize("to_backend", [np.asarray, torch.from_numpy])
@pytest.mark.parametrize("delays", [None, (-5, -2, 0, 1, 5), (0,)])
def test_blockwise_replay_kernel_matches_eager_and_owns_storage(to_backend, delays):
    x = np.arange(30, dtype=np.float64).reshape(10, 3)
    original = x.copy()
    actual_x = to_backend(x)
    factory = models._DelayedRegressor._block_factory(
        actual_x, 3, delays, host_stage=True
    )
    blocks = list(factory())
    assert [stop - start for start, stop, _ in blocks] == [3, 3, 3, 1]
    if delays is None:
        expected = x
    else:
        delayed = models._DelayedRegressor(
            RidgeCV(), min(delays), max(delays), frequency=1
        )
        delayed.delays = delays
        expected = np.asarray(delayed._delay(actual_x))
    actual = np.concatenate([np.asarray(block) for _, _, block in blocks])
    np.testing.assert_allclose(actual, expected)
    blocks[0][2][0, 0] = -999
    np.testing.assert_array_equal(x, original)
    np.testing.assert_allclose(
        np.concatenate([np.asarray(block) for _, _, block in factory()]), expected
    )


@pytest.mark.parametrize("delay", [(-20,), (), (1.5,)])
def test_blockwise_delayed_shape_guard(delay):
    model = models.BlockwiseRidgeCV(device="cpu")
    with pytest.raises(ValueError):
        model.fit_delayed(np.ones((10, 2)), np.ones((10, 1)), delay)
    assert not hasattr(model, "coef_")


def test_blockwise_covariance_resolution_guard():
    rng = np.random.default_rng(38)
    x = rng.normal(size=(20, 3)) * 1e12
    model = models.BlockwiseRidgeCV(device="cpu", alphas=[1.0])
    with pytest.raises(RuntimeError, match="round-off resolution"):
        model.fit(x, np.ones((20, 1)))
    assert not hasattr(model, "coef_")


@pytest.mark.parametrize("resolved", [None, "cpu", "cuda"])
@pytest.mark.parametrize("visible_after_load", [False, True])
def test_auto_model_build_retains_loaded_device(
    resolved, visible_after_load, monkeypatch
):
    seen = []

    def build(config, device=None):
        seen.append(device)
        return SimpleNamespace(fit=lambda *a, **k: None)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: visible_after_load)
    monkeypatch.setattr(models.LinearPipelineConfig, "build", build)
    monkeypatch.setattr(models.RidgeCVConfig, "build", build)
    x = np.ones((4, 2))
    y = np.ones((4, 1))
    estimators = [
        Mapper(device="auto"),
        Trf(tmin=0, tmax=0, device="auto"),
        StepwiseMapper(lags=[0.0], device="auto"),
        TimeGen(device="auto"),
        SlidingWindow(device="auto"),
    ]
    for estimator in estimators:
        estimator._device = resolved
        estimator._loaded = {"segs": {"x": [x], "y": [y]}, "frequency": 10.0}
        if isinstance(estimator, StepwiseMapper):
            estimator.fit(np.array([0]), pd.DataFrame({"value": [0]}))
        elif isinstance(estimator, TimeGen):
            estimator._fit_one(np.stack([x, x], axis=-1), y, np.arange(4), 0, False)
        else:
            estimator._fit_model(x, y, 10.0)
    assert seen == [resolved] * 5


@pytest.mark.parametrize("x_scaler", ["StandardScaler", "RobustScaler"])
@pytest.mark.parametrize("y_scaler", [None, "StandardScaler", "RobustScaler"])
def test_blockwise_pipeline_scalers_match_sklearn(x_scaler, y_scaler):
    rng = np.random.default_rng(94)
    x = rng.normal(size=(48, 5)) + 3
    y = rng.normal(size=(48, 2)) * 4 + 9
    test = rng.normal(size=(9, 5))
    predictions = []
    for backend in ("sklearn", "blockwise"):
        pipeline = models.LinearPipelineConfig(
            x_scaler=x_scaler,
            estimator={"name": "RidgeCV", "backend": backend, "y_scaler": y_scaler},
        ).build()
        predictions.append(pipeline.fit(x, y).predict(test))
    np.testing.assert_allclose(*predictions, atol=1e-9)


@pytest.mark.parametrize("alphas", [[], [0], [-1], [np.nan], [np.inf], [[1.0]]])
def test_blockwise_alpha_options_are_nonempty_positive_finite(alphas):
    model = models.BlockwiseRidgeCV(device="cpu", alphas=alphas)
    with pytest.raises(ValueError, match="finite positive"):
        model.fit(np.ones((4, 2)), np.ones(4))
    assert not hasattr(model, "coef_")
