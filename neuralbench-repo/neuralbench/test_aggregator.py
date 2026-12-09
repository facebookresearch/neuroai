# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for :mod:`neuralbench.aggregator`."""

import typing as tp
from types import SimpleNamespace

import pytest

from . import aggregator, registry
from .modules import DownstreamWrapper


def _eval_mode(wrapper: DownstreamWrapper | None) -> str:
    return aggregator._infer_eval_mode(
        tp.cast(tp.Any, SimpleNamespace(downstream_model_wrapper=wrapper))
    )


def test_infer_eval_mode_tags_each_shipped_preset_distinctly():
    modes = {
        name: _eval_mode(DownstreamWrapper(**preset["downstream_model_wrapper"]))
        for name, preset in registry.ALL_DOWNSTREAM_WRAPPERS.items()
    }
    # presets sharing a tag would merge everywhere downstream: plots, tables, folders
    assert modes == {name: name for name in registry.ALL_DOWNSTREAM_WRAPPERS}
    assert _eval_mode(None) == "ft"


def test_job_arrays_split_by_resources() -> None:
    # an array takes its first job's resources: the 400 GB sklearn baselines get their own
    def experiment(name: str, mem_gb: float, uid: str = "") -> SimpleNamespace:
        infra = SimpleNamespace(
            mem_gb=mem_gb, cpus_per_task=10, gpus_per_node=1, uid=lambda: uid or name
        )
        return SimpleNamespace(name=name, infra=infra)

    experiments = [
        experiment("eegnet", 64),
        experiment("cov_ts_lr", 400),
        experiment("ctnet", 64),
        experiment("cov_ts_ridge", 400),
        # a sensitivity level with its default point's config: submitted once
        experiment("ctnet shared EEG", 64, uid="ctnet"),
    ]
    groups = [
        [e.name for e in g] for g in aggregator._by_submission(experiments).values()
    ]
    assert groups == [["eegnet", "ctnet"], ["cov_ts_lr", "cov_ts_ridge"]]


def test_job_arrays_share_the_worker_limit() -> None:
    # splitting one array into several must not multiply the concurrency limit
    assert aggregator._worker_budgets([300, 100], 256) == [192, 64]
    assert sum(aggregator._worker_budgets([1000, 84, 6], 256)) == 256
    assert aggregator._worker_budgets([4, 1, 1], 3) == [1, 1, 1]
    with pytest.raises(ValueError, match="raise max_workers"):
        aggregator._worker_budgets([1, 1], 1)


@pytest.mark.parametrize(
    "mode,status,submits",
    [
        ("cached", "not submitted", True),
        ("cached", "failed", False),  # kept until retried
        ("cached", "completed", False),
        ("retry", "failed", True),
        ("retry", "running", False),
        ("force", "completed", True),
    ],
)
def test_budgets_count_what_exca_submits(mode: str, status: str, submits: bool) -> None:
    assert aggregator._resubmits(mode, status) is submits
