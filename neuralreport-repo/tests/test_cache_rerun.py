# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from unittest import mock

import exca
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from exca.steps import backends, identity, patterns
from helpers import DISCOVERED

import neuralset as ns
from neuralreport import _analysis, builders, compute, config, runner
from neuralreport._analysis import analysis


def _chain(tmp_path, infra, query=None, validation=None):
    validation = DISCOVERED["Test2023Meg"] if validation is None else validation
    return builders._build_sliding_window(
        "Test2023Meg",
        validation,
        step_cfg=validation.decoding,
        mode="decod",
        study_folder=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        query=query,
        infra=infra,
    )


def _uids(chain):
    scatter = chain[-1]
    keyer = patterns._BranchKeyer.from_scatter(scatter, tuple(chain.steps[:-1]))
    return identity.step_uid(tuple(chain.steps)), identity.step_uid(
        (*keyer.steps, scatter.body)
    )


def test_query_composition_drops_only_identical_clauses():
    query = 'description == "a  and b"'
    assert config._and_queries(None, query, "", query) == query
    other = 'description == "a and b"'
    assert config._and_queries(query, other, query) == f"({query}) and ({other})"


@pytest.mark.parametrize(
    "run_mode,scoring_mode,body_mode,gather_mode",
    [
        ("cached", "read-only", "read-only", "cached"),
        ("force", "read-only", "read-only", "cached"),
        ("retry", "read-only", "read-only", "retry"),
        ("read-only", "force", "read-only", "read-only"),
        ("read-only", None, "read-only", "read-only"),
        ("cached", "force", "force", "force"),
        ("force", "cached", "cached", "cached"),
    ],
)
def test_scoring_modes_preserve_global_readonly_and_inputs(
    tmp_path, monkeypatch, run_mode, scoring_mode, body_mode, gather_mode
):
    monkeypatch.setenv("NEURALREPORT_TIMELINES_CLUSTER", "local")
    infra = {"mode": run_mode}
    if scoring_mode is not None:
        infra["scoring_mode"] = scoring_mode
    original_infra = dict(infra)
    v = DISCOVERED["Test2023Meg"]
    validation = type(v).model_validate(
        v.model_dump() | {"neuro": dict(v.neuro) | {"infra": {"mode": "force"}}}
    )
    original = validation.model_dump()
    chain = _chain(tmp_path, infra, validation=validation)
    assert chain[-1].body.infra.mode == body_mode
    assert chain[-1].infra.mode == gather_mode
    assert validation.model_dump() == original
    assert infra == original_infra
    if run_mode == "force" and scoring_mode == "read-only":
        scoring = builders.forced_fanout_scoring_infra(
            {"cluster": "slurm", **infra}, chain
        )
        assert scoring["mode"] == "cached" and scoring["scoring_mode"] == "read-only"
    if run_mode == "read-only":
        assert chain[1].extractors["x"].infra.mode == "read-only"
        forced = _chain(tmp_path, {"mode": "force"})
        assert (
            builders.forced_fanout_scoring_infra(
                {"cluster": "slurm", "mode": "read-only"}, forced
            )
            is None
        )


@pytest.mark.parametrize("backend", ["Cached", "ProcessPool", "Slurm"])
def test_execution_resources_do_not_rekey_scientific_caches(
    tmp_path, monkeypatch, backend
):
    monkeypatch.setenv("NEURALREPORT_TIMELINES_CLUSTER", "local")
    reference = _uids(_chain(tmp_path, {"mode": "cached"}, query="subject_index < 3"))
    original = builders._build_study_config

    def study_config(*args, **kwargs):
        study, infra = original(*args, **kwargs)
        loader = {
            "backend": backend,
            "folder": str(tmp_path / "cache"),
            "mode": "read-only",
        }
        if backend == "ProcessPool":
            loader["max_jobs"] = 1
        elif backend == "Slurm":
            loader.update(cpus_per_task=2, mem_gb=16, max_jobs=4)
        study["timelines"]["infra"] = loader
        return study, infra

    monkeypatch.setattr(builders, "_build_study_config", study_config)
    varied = _chain(
        tmp_path,
        {
            "cluster": "slurm",
            "mode": "cached",
            "scoring_mode": "read-only",
            "cpus_per_task": 8,
            "mem_gb": 512,
            "max_jobs": 128,
        },
        query="subject_index < 3",
    )
    assert _uids(varied) == reference
    changed = _uids(_chain(tmp_path, {"mode": "cached"}, query="subject_index < 2"))
    assert changed[0] != reference[0]


def test_source_version_and_scientific_configuration_remain_in_identity(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("NEURALREPORT_TIMELINES_CLUSTER", "local")
    original = _chain(tmp_path, {"mode": "cached"})
    reference = _uids(original)
    recipe = original.model_dump()
    recipe["steps"][0]["version"] = "different-source-version"
    assert _uids(type(original).model_validate(recipe)) != reference
    validation = DISCOVERED["Test2023Meg"]
    changed = type(validation).model_validate(
        validation.model_dump() | {"stop": validation.stop + 1}
    )
    assert _uids(_chain(tmp_path, {"mode": "cached"}, validation=changed)) != reference
    pooled = type(validation).model_validate(
        validation.model_dump()
        | {
            "extractor": {
                "name": "LabelEncoder",
                "event_field": "description",
                "aggregation": "trigger",
            }
        }
    )
    a = _chain(tmp_path, {"mode": "cached"}, query="subject_index < 3", validation=pooled)
    b = _chain(tmp_path, {"mode": "cached"}, query="subject_index < 2", validation=pooled)
    assert not a[-1].inherit_upstream_branch_excludes
    assert _uids(a)[1] != _uids(b)[1]


@pytest.fixture
def cached_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALREPORT_TIMELINES_CLUSTER", "local")
    frame = pd.DataFrame({"subject": ["one", "two"]})
    monkeypatch.setattr(
        _analysis.ScatterDataset, "item_uid", lambda self, value: "synthetic-input"
    )
    monkeypatch.setattr(
        _analysis.ScatterDataset, "branches", lambda self, value: list(value.subject)
    )
    monkeypatch.setattr(
        _analysis.ScatterDataset,
        "take",
        lambda self, value, key: value.loc[value.subject == key],
    )
    forbidden = mock.Mock(
        side_effect=AssertionError(
            "No model load/fit/score or worker submission permitted"
        )
    )
    for name in ("fit", "load", "score"):
        monkeypatch.setattr(_analysis.SlidingWindow, name, forbidden)
    for backend in (
        backends.LocalProcess,
        backends.ProcessPool,
        backends.Slurm,
        backends.SubmititDebug,
    ):
        monkeypatch.setattr(backend, "_submit", forbidden)
    originals = {}

    def scores(self, value):
        subject = value.subject.iloc[0]
        index = 1 if subject == "one" else 2
        array = xr.DataArray(
            np.array([[index, index + 0.5]]),
            dims=("split", "time"),
            coords={"split": [0], "time": [0.0, 1.0]},
            name="score",
            attrs={
                "nr_computed_at": "2026-11-12T00:00:00+00:00",
                "nr_device": "cpu",
                "nr_fit_s": index + 10.0,
                "nr_load_s": index + 20.0,
                "nr_measurement_id": "original-" + subject,
                "nr_num_workers": index,
                "nr_score_s": index + 30.0,
            },
        )
        originals[subject] = dict(array.attrs)
        return array

    monkeypatch.setattr(_analysis.Analysis, "_run", scores)
    scatter = _chain(tmp_path, {"mode": "cached"})[-1]
    expected = scatter.run(frame)
    scatter.lookup(frame).clear_cache(recursive=False)
    monkeypatch.setattr(_analysis.Analysis, "_run", forbidden)
    return frame, expected, originals, forbidden, scores


@pytest.mark.parametrize("run_mode", ["cached", "force"])
def test_cache_only_rerun_refuses_missing_data_and_preserves_timings(
    tmp_path, cached_scores, run_mode
):
    frame, expected, originals, forbidden, _ = cached_scores
    with pytest.raises(RuntimeError, match="No cache in read-only mode"):
        _chain(tmp_path, {"mode": "read-only"})[-1].run(frame)
    scatter = _chain(tmp_path, {"mode": run_mode, "scoring_mode": "read-only"})[-1]
    result = scatter.run(frame)
    xr.testing.assert_identical(result, expected)
    timings = analysis.subject_timings(result)
    assert timings == {
        subject: {key[3:]: value for key, value in attrs.items()}
        for subject, attrs in originals.items()
    }
    assert json.loads(result.attrs[analysis.SUBJECT_TIMINGS_ATTR]) == timings
    scatter.lookup(frame).clear_cache(recursive=False)
    scatter = _chain(tmp_path, {"mode": run_mode, "scoring_mode": "read-only"})[-1]
    keyer = patterns._BranchKeyer.from_scatter(scatter, ())
    folder = (
        tmp_path / "cache" / identity.step_uid((*keyer.steps, scatter.body)) / "cache"
    )
    cached = exca.cachedict.CacheDict(folder=folder, cache_type="Hdf5DataArray")
    key = next(iter(cached.keys()))
    with cached.write():
        del cached[key]
    with pytest.raises(RuntimeError, match="No cache in read-only mode") as error:
        scatter.run(frame)
    assert f"[{key}]" in str(error.value)
    forbidden.assert_not_called()


def test_force_runner_rebuilds_only_warm_aggregate(tmp_path, cached_scores, monkeypatch):
    frame, _expected, _originals, forbidden, scores = cached_scores

    class Inputs(ns.Step):
        def _run(self):
            return frame

    root = tmp_path / "runner"
    root.mkdir()

    def build(*args, infra, **kwargs):
        return exca.steps.Chain(steps=[Inputs(), _chain(root, infra)[-1]])

    monkeypatch.setattr(_analysis.Analysis, "_run", scores)
    saved = build(infra={"mode": "cached"})
    expected = saved.run()

    def unavailable_scores(*args, **kwargs):
        return forbidden(*args, **kwargs)

    monkeypatch.setattr(_analysis.Analysis, "_run", unavailable_scores)
    handle = saved.lookup()
    body_files = {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in (root / "cache").rglob("*.h5")
        if not path.is_relative_to(handle.paths.step_folder)
    }
    assert body_files
    handle.clear_cache(recursive=False)
    stale = expected * 0
    with handle.cache_dict.write():
        handle.cache_dict[handle.uid] = stale
    infra = {"mode": "force", "scoring_mode": "read-only"}
    inspected = build(infra=infra)
    xr.testing.assert_identical(inspected.lookup().result(), stale)
    failures = []
    validation = DISCOVERED["Test2023Meg"]
    execution = {
        "name": "Test2023Meg",
        "validation": validation,
        "study_folder": root / "data",
        "cache_path": root / "cache",
        "query": None,
        "timings": compute.PhaseTimings(),
        "failures": failures,
    }
    _chain_obj, result = runner._build_and_score(
        "decoding", validation.decoding, build, infra=infra, **execution
    )
    assert failures == []
    xr.testing.assert_identical(result, expected)
    _chain_obj, readonly = runner._build_and_score(
        "decoding",
        validation.decoding,
        build,
        infra={"mode": "read-only", "scoring_mode": "force"},
        **execution,
    )
    assert failures == []
    xr.testing.assert_identical(readonly, expected)
    assert body_files == {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in body_files
    }
    forbidden.assert_not_called()
