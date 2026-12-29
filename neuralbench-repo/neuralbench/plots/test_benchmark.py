# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import typing as tp
from pathlib import Path

import pandas as pd
import pytest

from neuralbench.aggregator import BenchmarkAggregator
from neuralbench.plots import benchmark

_MAPPING: dict[str, str] = BenchmarkAggregator.model_fields[
    "loss_to_metric_mapping"
].default


def test_dataset_exposure_keeps_observed_scores_in_aggregates(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "model_name": model,
            "task_name": task,
            "dataset_name": dataset,
            "metric_name": "test/bal_acc",
            "metric_value": value,
            "seed": 0,
        }
        for task, dataset, values in [
            ("pathology", "Lopez2017Tuab", [50.0, 95.0, 70.0]),
            ("seizure", "Shoeb2009Chbmit", [50.0, 60.0, 70.0]),
        ]
        for model, value in zip(["Dummy", "BIOT", "EEGNet"], values, strict=True)
    )
    steps = benchmark._core_full_steps(df, df, tmp_path, tmp_path)
    for label in ("core_category_leaderboard", "core_rank_table"):
        steps[label]()
    scores = pd.read_csv(tmp_path / "category_scores_perfect.csv", index_col=[0, 1])
    assert scores.loc[("BIOT", "Clinical"), "mean"] == pytest.approx(0.55)
    assert scores.loc[("BIOT", "Clinical"), "n_tasks"] == 2
    ranks = pd.read_csv(tmp_path / "core_rank_table.csv", index_col=0)
    assert ranks.loc["pathology", "BIOT"] == 1.0
    assert ranks.loc["average", "BIOT"] == pytest.approx(1.5)


def _row(model: str, eval_mode: str) -> dict[str, tp.Any]:
    return {
        "loss": {"name": "MultiLoss"},
        "brain_model_name": model,
        "task_name": "sleep_onset",
        "dataset_name": "Test2024Eeg",
        "seed": 0,
        "eval_mode": eval_mode,
        "test/bmae": 1.0,
    }


@pytest.mark.parametrize(
    ("fm_modes", "expected"),
    [
        ((), {"core/default", "full/default"}),
        (
            ("ft_mean_linear", "lora-r32_flatten_linear"),
            {
                "core/ft_mean_linear",
                "full/ft_mean_linear",
                "core/lora-r32_flatten_linear",
                "full/lora-r32_flatten_linear",
                "core/all_strategies",
                "lite/all_strategies",
            },
        ),
    ],
)
def test_every_run_writes_one_folder_per_strategy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fm_modes: tuple[str, ...],
    expected: set[str],
) -> None:
    written: set[str] = set()

    def record(*dirs: Path) -> None:
        written.update(d.relative_to(tmp_path).as_posix() for d in dirs)

    def fake_steps(core_df, full_df, core_dir, full_dir):
        record(core_dir, full_dir)
        return {}

    monkeypatch.setattr(benchmark, "_core_full_steps", fake_steps)
    monkeypatch.setattr(benchmark, "plot_core_rank_boxplot", lambda df, d, **_: record(d))
    monkeypatch.setattr(
        benchmark, "plot_adaptation_comparison", lambda df, d, **_: record(d)
    )
    monkeypatch.setattr(benchmark, "_plugin_scaling_modules", list)

    results = [_row("EEGNet", "default")] + [_row("NtReve", m) for m in fm_modes]
    benchmark.plot_all_results(results, _MAPPING, tmp_path, device="eeg")
    assert written == expected
    assert "category_leaderboard_perfect.md" in (tmp_path / "README.md").read_text("utf8")
