# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import inspect
import typing as tp
from pathlib import Path

import pytest
from exca.cachedict import CacheDict
from exca.cachedict.core import JsonlReader
from exca.cachedict.inflight import InflightClaim
from exca.map import MapInfra
from exca.steps import backends, base, identity, patterns, utils

from neuralreport import cache_graph

# each name is listed under "exca API surface" in docs/architecture.md
_DOCS = "exca internals changed; see 'exca API surface' in docs/architecture.md"


def _params(func: tp.Any) -> list[str]:
    return list(inspect.signature(func).parameters)


def test_per_branch_lookup_internals() -> None:
    msg = f"_timeline_cache.lookup: {_DOCS}"
    assert hasattr(patterns, "_BranchKeyer"), msg
    assert _params(patterns._BranchKeyer.from_scatter)[-2:] == ["scatter", "prefix"], msg
    assert {"_runner", "_uid"} <= set(_params(base.Step.lookup)), msg
    assert "prefix" in _params(base.Runner), msg
    assert callable(identity.materialize_uid) and hasattr(identity, "NoValue"), msg
    assert hasattr(patterns._BranchKeyer, "branch_uid"), msg


def test_scatter_hooks() -> None:
    for name in ("_branch_excludes", "_body", "_UPSTREAM", "_INPUT"):
        msg = f"Scatter.{name}, overridden by Study and ScatterDataset: {_DOCS}"
        assert hasattr(patterns.Scatter, name), msg


def test_cachedict_internals(tmp_path: Path) -> None:
    cd: CacheDict[tp.Any] = CacheDict(folder=tmp_path)
    msg = f"cache_urls reads _key_info: {_DOCS}"
    assert isinstance(getattr(cd, "_key_info", None), dict), msg
    for name in cache_graph._WRAPPED_METHODS:
        msg = f"CacheDict.{name}, wrapped by cache_graph: {_DOCS}"
        assert callable(getattr(CacheDict, name, None)), msg


@pytest.mark.parametrize(
    "module,name",
    [("exca.steps.identity", "ModeType"), ("exca.utils", "temporary_save_path")],
)
def test_unexported_module_names(module: str, name: str) -> None:
    assert hasattr(importlib.import_module(module), name), f"{module}.{name}: {_DOCS}"


def test_cache_ownership_internals(tmp_path: Path) -> None:
    msg = f"cache_graph's writer signal and branch/ownership layout: {_DOCS}"
    assert _params(backends.CacheDispatch._recheck)[-1] == "task", msg
    for name in ("cache", "items"):
        assert name in backends.WriteTask.__dataclass_fields__, f"WriteTask.{name}"
    assert "step_folder" in backends.StepPaths.__dataclass_fields__ or hasattr(
        backends.StepPaths, "step_folder"
    ), msg
    paths = backends.StepPaths(tmp_path, "a/b")
    msg = f"<step>/cache holds the CacheDict, indexed by *-info.jsonl files: {_DOCS}"
    assert paths.cache_folder == paths.step_folder / "cache", msg
    cd: CacheDict[tp.Any] = CacheDict(folder=paths.cache_folder)
    with cd.write():
        cd["key"] = 1
    (index,) = paths.cache_folder.glob("*-info.jsonl")
    assert set(JsonlReader(index).read()) == {"key"}, msg


def test_lazy_scatter_timing_internals() -> None:
    msg = f"the driver timing hook includes the wait before a gather: {_DOCS}"
    assert callable(utils.nested_steps), msg
    assert _params(patterns._Gather.__init__) == [
        "self",
        "dispatched",
        "plan",
        "gather",
    ], msg
    assert _params(patterns._Gather.__getitem__) == ["self", "uid"], msg


def test_extractor_provenance_internals() -> None:
    msg = f"prepare accounting observes MapInfra lookups and claims: {_DOCS}"
    assert _params(MapInfra._find_missing) == ["self", "items"], msg
    assert _params(MapInfra._recheck_after_wait) == ["self", "missing", "claim"], msg
    assert _params(InflightClaim.record_liveness) == ["self", "liveness", "uids"], msg
