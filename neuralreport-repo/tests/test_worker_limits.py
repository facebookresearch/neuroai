# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import pytest

from neuralreport import _placement, builders


@pytest.mark.parametrize(
    "cluster,gpu,backend,limit",
    [
        ("slurm", False, "Slurm", 4),
        ("auto", True, "LocalProcess", 1),
        ("auto", False, "ProcessPool", 4),
    ],
)
def test_scoring_worker_limit(monkeypatch, cluster, gpu, backend, limit):
    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: False)
    monkeypatch.setattr(_placement, "_local_pool_jobs", lambda *a: 8)
    result = _placement._make_analysis_infra(
        {"cluster": cluster, "max_jobs": 4, "gpus_per_node": 1}, wants_gpu=gpu
    )
    assert result["backend"] == backend
    assert result["max_jobs"] == limit


@pytest.mark.parametrize(
    "own,study_limit,expected",
    [
        ({}, 4, 4),
        ({"max_jobs": 2}, 4, 2),
        ({"max_jobs": 128}, 4, 4),
        ({"max_jobs": 2}, None, 2),
        ({"max_jobs": None}, None, None),
        ({}, None, None),
    ],
)
def test_extractor_worker_limit(own, study_limit, expected):
    extractor: dict[str, tp.Any] = {
        "name": "MegExtractor",
        "infra": {"cluster": "slurm", **own},
    }
    _placement._inject_infra(extractor, {"cluster": "slurm", "max_jobs": study_limit})
    if not own and study_limit is None:
        assert "max_jobs" not in extractor["infra"]
    else:
        assert extractor["infra"]["max_jobs"] == expected


@pytest.mark.parametrize("backend", ["local", "slurm"])
def test_timeline_worker_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setattr(_placement, "_timeline_workers", lambda: 32)
    monkeypatch.setattr(_placement, "_timelines_cluster", lambda *_args: backend)
    config, _ = builders._build_study_config(
        "Test2023Meg",
        tmp_path / "study",
        tmp_path / "cache",
        None,
        {"cluster": "slurm", "max_jobs": 4},
    )
    assert config["timelines"]["infra"]["max_jobs"] == 4
