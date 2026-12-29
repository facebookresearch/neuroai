# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuralbench.plots import capability

SPECS: dict[str, dict[str, tp.Any]] = {
    "train_qty": {"x": "f", "f": [0.01, 0.1, 1.0], "log_x": True}
}


def _per_seed(
    model: str, scores: list[float], seed: int, **item: str
) -> list[dict[str, tp.Any]]:
    base = {"task": "t", "dataset": "d", "space": "", "variant": ""} | item
    return [
        {"axis": "train_qty", "model": model, "seed": seed, "x": x, "norm_score": s}
        | base
        for x, s in zip(SPECS["train_qty"]["f"], scores, strict=True)
    ]


def test_capability_scores(tmp_path: Path) -> None:
    eegnet = [
        _per_seed("EEGNet", [0.2, 0.4, s], seed, dataset=d)
        for seed, s in ((33, 0.6), (34, 0.8))
        for d in ("d", "d2")  # one task
    ]
    per_seed = pd.DataFrame(
        sum(eegnet, [])
        + _per_seed("EEGNet", [np.nan] * 3, 33, task="t2")  # no Dummy floor
        + _per_seed("EEGNet", [0.0] * 3, 33, task="t3")[2:]  # incomplete
        + _per_seed("EEGNet", [0.1] * 3, 33, variant="lr=0.1")
        + _per_seed("ShallowFBCSPNet", [-0.2, 0.3, 0.5], 33)
        + _per_seed("ShallowFBCSPNet", [0.2, 0.3, 0.5], 34)
        + _per_seed("NtReve", [0.1, 0.4, 0.5], 33)[:2]  # missing its anchor: skipped
    )
    expected: dict[capability.Subscore, float] = {
        "auc": (0.4 + 0.45) / 2,
        "degraded": 0.3,
        "worst": 0.2,
    }
    for subscore, value in expected.items():
        summary = capability.compute_capability_scores(per_seed, SPECS, subscore)
        assert summary.loc[("EEGNet", "Clean"), "mean"] == pytest.approx(0.7)
        assert summary.loc[("EEGNet", "Few-shot"), "mean"] == pytest.approx(value)
        assert summary.loc[("EEGNet", "Few-shot"), "anchor"] == pytest.approx(0.7)
    assert summary.loc[("EEGNet [lr=0.1]", "Clean"), "mean"] == pytest.approx(0.1)
    assert summary.loc[("ShallowFBCSPNet", "Few-shot"), "mean"] == 0.0, "clip last"
    assert set(summary[["n_tasks", "n_tasks_total"]].stack()) == {1}
    assert "REVE" not in summary.index.get_level_values("model_name")
    capability.save_capability_leaderboard(summary, tmp_path, "worst")
    assert "| EEGNet | **70.0**" in (
        tmp_path / "capability_leaderboard_worst.md"
    ).read_text("utf8")
    capability.plot_capability_dotplot(summary, tmp_path, "worst")


def test_capability_levels() -> None:
    specs: dict[str, dict[str, tp.Any]] = {
        "train_qty": {"x": "f", "f": [0.01, 0.03, 0.1, 1.0], "log_x": True},
        "snr": {"x": "db", "db": [-6, 24]},  # no -18 dB table level: no column
    }
    assert capability.table_levels("train_qty") == {0.01, 0.1}
    rows = [
        {"axis": "train_qty", "model": model, "seed": 33, "x": x, "norm_score": s}
        | {"task": "t", "dataset": "d", "space": "", "variant": ""}
        for model, curve in (
            ("EEGNet", {0.01: 0.1, 0.03: 0.5, 0.1: 0.3, 1.0: 0.8}),
            ("CTNet", {0.01: 0.2, 0.1: 0.4, 1.0: 0.6}),  # no 0.03: scored all the same
            ("ShallowFBCSPNet", {0.01: 0.2, 0.03: 0.3, 0.1: 0.4}),  # no anchor: skipped
        )
        for x, s in curve.items()
    ]
    rows += [
        {"axis": "snr", "model": "EEGNet", "seed": 33, "x": x, "norm_score": 0.5}
        | {"task": "t", "dataset": "d", "space": "", "variant": ""}
        for x in (-6, 24)
    ]
    per_seed = pd.DataFrame(rows)
    summary = capability.compute_capability_scores(per_seed, specs, "levels")
    assert summary.loc[("EEGNet", "Few-shot"), "mean"] == pytest.approx(0.2)
    assert summary.loc[("CTNet", "Few-shot"), "mean"] == pytest.approx(0.3)
    assert summary.loc[("CTNet", "Clean"), "mean"] == pytest.approx(0.6)
    assert "ShallowFBCSPNet" not in summary.index.get_level_values("model_name")
    assert "Noise" not in summary.index.get_level_values("category")
    # fNIRS: 3% and 10%
    fnirs = capability.compute_capability_scores(per_seed, specs, "levels", "fnirs")
    assert fnirs.loc[("EEGNet", "Few-shot"), "mean"] == pytest.approx(0.4)
    assert "CTNet" not in fnirs.index.get_level_values("model_name")
    degraded = capability.compute_capability_scores(per_seed, specs, "degraded")
    assert degraded.loc[("EEGNet", "Few-shot"), "mean"] == pytest.approx(0.3)
    assert "CTNet" not in degraded.index.get_level_values("model_name")
