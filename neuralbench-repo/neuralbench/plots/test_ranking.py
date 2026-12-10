# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for :mod:`neuralbench.plots.ranking`."""

import numpy as np
import pandas as pd
import pytest

from neuralbench.plots import _style, rank_chart
from neuralbench.plots.ranking import compute_row_rank_stats, compute_task_ranks


def test_row_rank_stats_skip_a_task_no_model_scored():
    df = pd.DataFrame(
        {
            "task_name": ["a", "a", "b", "b"],
            "model_name": ["M1", "M2", "M1", "M2"],
            "metric_name": "test/bal_acc",
            "metric_value": [1.0, 2.0, np.nan, np.nan],
        }
    )
    stats = compute_row_rank_stats(df, ["a", "b"], ["M1", "M2"])
    assert stats["mean"].tolist() == [1.0, 0.0]  # worst, best


def test_row_rank_stats_a_lone_model_is_the_best():
    df = pd.DataFrame(
        {"task_name": "a", "model_name": ["M1"], "metric_name": "test/bal_acc"}
    ).assign(metric_value=0.4)
    stats = compute_row_rank_stats(df, ["a"], ["M1"])
    assert stats["mean"].tolist() == [0.0]


def test_row_rank_stats_flag_models_missing_a_cell():
    df = pd.DataFrame(
        {
            "task_name": ["a", "a", "b"],
            "model_name": ["M1", "M2", "M1"],
            "metric_name": "test/bal_acc",
            "metric_value": [1.0, 2.0, 3.0],
        }
    )
    with pytest.warns(UserWarning, match="M2"):
        stats = compute_row_rank_stats(df, ["a", "b"], ["M1", "M2", "M3"])
    assert stats["n_cells"].tolist() == [2, 1, 0]
    assert (stats["n_cells_total"] == 2).all()


def test_rank_boxplot_rows_follow_the_mean_rank(tmp_path, monkeypatch):
    rows: list[str] = []
    render = rank_chart._render_rank_boxplot
    monkeypatch.setattr(
        rank_chart,
        "_render_rank_boxplot",
        lambda df, order, *args: rows.extend(order) or render(df, order, *args),
    )
    models = ["BIOT", "Chance", "ShallowFBCSPNet", "BENDR", "EEGNet", "BENDR (LoRA r8)"]
    df = pd.DataFrame(
        {
            "task_name": "a",
            "model_name": models,
            "metric_name": "test/bal_acc",
            "metric_value": [5.0, 1.0, 2.0, 4.0, 3.0, 6.0],
        }
    )
    legend: list[str] = []
    stack = _style.build_grouped_legend_stacked
    monkeypatch.setattr(
        rank_chart._style,
        "build_grouped_legend_stacked",
        lambda colors, models: legend.extend(models) or stack(colors, models),
    )
    rank_chart.plot_core_rank_boxplot(df, tmp_path)
    # one legend entry per model, at its best variant
    assert [_style.base_name(m) for m in legend] == [
        "BENDR",
        "BIOT",
        "EEGNet",
        "ShallowFBCSPNet",
        "Chance",
    ]
    # best mean rank first (one task: highest score first)
    assert [_style.base_name(m) for m in rows] == [
        "BENDR",
        "BIOT",
        "BENDR",
        "EEGNet",
        "ShallowFBCSPNet",
        "Chance",
    ]


def test_task_ranks_by_dataset() -> None:
    rows = [
        dict(task_name=task, dataset_name=ds, model_name=model, metric_value=value)
        for task, pairs in (
            ("p_stable", [("d1", 0.9, 0.6), ("d2", 0.9, 0.6), ("d3", 0.9, 0.6)]),
            ("p_unstable", [("d1", 0.9, 0.6), ("d2", 0.6, 0.9), ("d3", 0.9, 0.6)]),
        )
        for ds, a, b in pairs
        for model, value in (("EEGNet", a), ("Dummy", b))
    ]
    df = pd.DataFrame(rows).assign(metric_name="test/bal_acc")
    ranks = compute_task_ranks(df, by_dataset=True)
    assert list(ranks.index.names) == ["task_name", "dataset_name"]
    assert ranks.shape == (6, 2)
    assert ranks.loc[("p_stable", "d1"), "EEGNet"] == 1.0
    assert ranks.loc[("p_unstable", "d2"), "EEGNet"] == 2.0
