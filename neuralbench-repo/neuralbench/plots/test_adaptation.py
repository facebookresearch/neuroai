# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for :mod:`neuralbench.plots.adaptation`."""

from pathlib import Path

import numpy as np
import pandas as pd

from neuralbench.plots import adaptation
from neuralbench.plots._constants import EEG_FM_DISPLAY
from neuralbench.plots._models import MODELS
from neuralbench.plots.tables import eval_mode_suffix


def test_summary_scores_fms_on_tasks_every_strategy_ran(tmp_path: Path) -> None:
    modes = ["frozen_mean_linear", "lpft_no-agg_attentive"]
    # iEEG FM next to an EEG one: every device counts
    fm_a = EEG_FM_DISPLAY[0]
    fm_b = next(m.name for m in MODELS if m.family == "foundation" and m.device == "ieeg")
    rows = []
    for task in ("p3", "sleep_stage"):
        rows.append(("Dummy", "Dummy", "default", task, 50.0))
        for fm in (fm_a, fm_b):
            for mode, value in zip(modes, (60.0, 80.0)):
                if (fm, task, mode) != (fm_b, "sleep_stage", modes[1]):
                    rows.append((fm + eval_mode_suffix(mode), fm, mode, task, value))
    df = pd.DataFrame(
        rows,
        columns=[
            "model_name",
            "base_model_name",
            "eval_mode",
            "task_name",
            "metric_value",
        ],
    ).assign(metric_name="test/bal_acc", seed=0)

    path = adaptation.plot_adaptation_comparison(df, tmp_path)
    assert path is not None and path.name == "adaptation_summary.png"

    scores = adaptation.paired_fm_scores(
        df.assign(display_name=df.base_model_name), modes
    )
    assert sorted(scores.index) == sorted(
        [(fm_a, "p3"), (fm_a, "sleep_stage"), (fm_b, "p3")]
    ), "a task missing one strategy must be dropped for that FM only"
    np.testing.assert_allclose(scores.to_numpy(), [[0.2, 0.6]] * 3)


def test_paired_scores_clip_after_averaging_seeds() -> None:
    fm = EEG_FM_DISPLAY[0]
    mode = "frozen_mean_linear"
    # normalized seeds -0.2 and +0.2: the seed mean is 0, not 0.1
    rows = [("Dummy", "Dummy", "default", 50.0, 0)] + [
        (fm + eval_mode_suffix(mode), fm, mode, value, seed)
        for seed, value in enumerate((40.0, 60.0))
    ]
    df = pd.DataFrame(
        rows,
        columns=["model_name", "base_model_name", "eval_mode", "metric_value", "seed"],
    ).assign(task_name="p3", metric_name="test/bal_acc")
    scores = adaptation.paired_fm_scores(
        df.assign(display_name=df.base_model_name), [mode]
    )
    assert list(scores.index) == [(fm, "p3")]
    np.testing.assert_allclose(scores[mode].to_numpy(), [0.0], atol=1e-12)


def test_summary_survives_tasks_without_a_category(tmp_path: Path) -> None:
    modes = ["frozen_mean_linear", "lpft_no-agg_attentive"]
    fm = EEG_FM_DISPLAY[0]
    rows = [("Dummy", "Dummy", "default", 50.0)] + [
        (fm + eval_mode_suffix(mode), fm, mode, value)
        for mode, value in zip(modes, (60.0, 80.0))
    ]
    df = pd.DataFrame(
        rows, columns=["model_name", "base_model_name", "eval_mode", "metric_value"]
    ).assign(task_name="not_a_task", metric_name="test/bal_acc", seed=0)
    path = adaptation.plot_adaptation_comparison(df, tmp_path)
    assert path is not None and path.name == "adaptation_summary.png"


def test_best_mode_share_counts_ties_apart() -> None:
    index = pd.MultiIndex.from_tuples(
        [("FM", "p3"), ("FM", "sleep_stage"), ("FM", "age"), ("FM", "seizure")],
        names=["display_name", "task_name"],
    )
    # two tasks where every mode clips to the Dummy floor
    pct = pd.DataFrame(
        {"lp": [0.0, 0.0, 10.0, 30.0], "ft": [0.0, 0.0, 20.0, 5.0]}, index=index
    )
    share = adaptation.best_mode_share(pct)
    assert share.loc["FM"].to_dict() == {"lp": 0.25, "ft": 0.25, "tie": 0.5}
