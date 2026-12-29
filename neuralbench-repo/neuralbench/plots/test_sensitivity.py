# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import pandas as pd
import pytest

from neuralbench.plots import sensitivity

MAPPING = {"CrossEntropyLoss": "test/bal_acc"}
# two items in two categories (chance 0.5): the global score is the mean of their scores
TASKS = ("p3", "sleep_stage")


def _runs(
    model: str,
    score: float,
    seeds: tp.Sequence[int],
    axis: str | None = None,
    level: str | None = None,
    tasks: tp.Sequence[str] = TASKS,
) -> list[dict[str, tp.Any]]:
    return [
        {
            "task_name": task,
            "dataset_name": "d",
            "brain_model_name": model,
            "loss": {"name": "CrossEntropyLoss"},
            "test/bal_acc": score
            + (0.0 if model == "DummyPredictor" else 0.001 * (seed - 33)),
            "seed": seed,
            "sweep_axis": axis,
            "sweep_level": level,
            "perturb_axis": None,
        }
        for task in tasks
        for seed in seeds
    ]


def _results() -> list[dict[str, tp.Any]]:
    seeds = (33, 34, 35)
    results = _runs("DummyPredictor", 0.5, seeds)
    # default ranking: EEGNet > ShallowFBCSPNet > Deep4Net
    for model, score in (("EEGNet", 0.9), ("ShallowFBCSPNet", 0.8), ("Deep4Net", 0.7)):
        results += _runs(model, score, seeds)
    # lr x3 reverses the two first models; x0.3 changes nothing but Deep4Net, which gains
    results += _runs("EEGNet", 0.75, [33], "lr", "x3")
    results += _runs("ShallowFBCSPNet", 0.8, [33], "lr", "x3")
    results += _runs("Deep4Net", 0.7, [33], "lr", "x3")
    results += _runs("EEGNet", 0.9, [33], "lr", "x0.3")
    results += _runs("ShallowFBCSPNet", 0.8, [33], "lr", "x0.3")
    results += _runs("Deep4Net", 0.75, [33], "lr", "x0.3")
    return results


def test_aggregate_sensitivity(tmp_path: Path) -> None:
    table = sensitivity.aggregate_sensitivity(_results(), MAPPING, tmp_path)
    table = table.set_index(["level", "model_name"])
    # global score = (score - 0.5) / 0.5, at seed 33
    assert table.loc[("default", "EEGNet"), "score"] == pytest.approx(0.8)
    assert table.loc[("x3", "EEGNet"), "delta"] == pytest.approx(-0.3)
    assert table.loc[("x0.3", "Deep4Net"), "delta"] == pytest.approx(0.1)
    assert "Dummy" not in table.index.get_level_values("model_name")
    out = tmp_path / "sensitivity"
    summary = json.loads((out / "sensitivity_summary.json").read_text("utf8"))["lr"]
    assert summary["seeds"] == [33]
    assert summary["tau_vs_default"]["x0.3"] == pytest.approx(1.0)
    assert summary["tau_vs_default"]["x3"] == pytest.approx(
        1 / 3
    )  # one swap of three pairs
    assert summary["best"]["Deep4Net"]["level"] == "x0.3"
    assert summary["best"]["EEGNet"]["level"] == "default"
    assert summary["seed_reference"]["tau_seed_vs_seed"] == pytest.approx(1.0)
    assert pd.read_csv(out / "sensitivity_lr.csv").shape[0] == 9


def test_undefined_statistics_are_null(tmp_path: Path) -> None:
    # one model and one seed: no ranking, no spread over seeds
    results = _runs("DummyPredictor", 0.5, [33]) + _runs("EEGNet", 0.9, [33])
    results += _runs("EEGNet", 0.8, [33], "lr", "x3")
    sensitivity.aggregate_sensitivity(results, MAPPING, tmp_path)
    text = (tmp_path / "sensitivity" / "sensitivity_summary.json").read_text("utf8")
    summary = json.loads(text, parse_constant=pytest.fail)["lr"]
    assert summary["tau_vs_default"]["x3"] is None
    assert summary["seed_reference"]["seed_sd_mean"] is None


def test_incomplete_level_and_untouched_models(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    results = _results()
    # Deep4Net misses an item at x3: no score there, its default score in the ranking
    results = [
        r
        for r in results
        if not (
            r["brain_model_name"] == "Deep4Net"
            and r["sweep_level"] == "x3"
            and r["task_name"] == "p3"
        )
    ]
    long = sensitivity.sensitivity_long(results, MAPPING)
    with caplog.at_level("WARNING"):
        table, summary = sensitivity.axis_sensitivity(long, "lr")
    assert "lr x3: no score for Deep4Net" in caplog.text
    x3 = table[table["level"] == "x3"].set_index("model_name")
    assert "Deep4Net" not in x3.index
    assert summary["tau_vs_default"]["x3"] == pytest.approx(1 / 3)


def test_failed_level_and_undefined_floor(caplog: pytest.LogCaptureFixture) -> None:
    results = _results()
    # every Deep4Net run failed at x3: warned, not taken for a model x3 leaves out
    results = [
        r
        for r in results
        if not (r["brain_model_name"] == "Deep4Net" and r["sweep_level"] == "x3")
    ]
    long = sensitivity.sensitivity_long(results, MAPPING)
    with caplog.at_level("WARNING"):
        sensitivity.axis_sensitivity(long, "lr")
    assert "lr x3: no score for Deep4Net" in caplog.text
    # a split level is normalized on its own Dummy; p3 has none there: the default's
    results = _results()
    results += _runs(
        "DummyPredictor", 0.6, [33], "split_state", "1", tasks=["sleep_stage"]
    )
    results += _runs("EEGNet", 0.9, [33], "split_state", "1")
    long = sensitivity.sensitivity_long(results, MAPPING)
    table, _ = sensitivity.axis_sensitivity(long, "split_state")
    level = table[table["level"] == "1"].set_index("model_name")
    assert level.loc["EEGNet", "score"] == pytest.approx((0.8 + 0.75) / 2)


def test_selection_out_of_the_global_score(tmp_path: Path) -> None:
    results = _runs("DummyPredictor", 0.5, [33], tasks=["artifact"])  # Signal
    results += _runs("EEGNet", 0.9, [33], tasks=["artifact"])
    results += _runs("EEGNet", 0.8, [33], "lr", "x3", tasks=["artifact"])
    assert sensitivity.aggregate_sensitivity(results, MAPPING, tmp_path).empty
