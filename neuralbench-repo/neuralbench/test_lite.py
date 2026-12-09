# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from neuralbench import lite
from neuralbench.plots import category_summary

# (task, dataset) -> weight of the shared model ability in its score (0: noise)
ITEMS = {
    ("motor_imagery", "Good"): 1.0,
    ("motor_imagery", "Noise"): 0.0,
    ("ern", "Slow"): 1.0,
    ("p3", "Good"): 1.0,
    ("p3", "Partial"): 1.0,
    ("n2pc", "Good"): 1.0,
    ("go_nogo", "Noise"): 0.1,
    ("artifact", "Signal"): 1.0,
    ("_motor_imagery_stream", "Unvalidated"): 1.0,
}


@pytest.fixture
def results(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    rows = []
    for (task, dataset), weight in ITEMS.items():
        noise = rng.random(8)
        for seed in range(3):
            for m, ability in enumerate(np.linspace(0, 1, 8)):
                if (dataset, m) == ("Partial", 0):
                    continue
                value = 50 + 40 * (weight * ability + (1 - weight) * noise[m])
                rows.append((f"m{m}", task, dataset, seed, value + rng.normal(0, 0.5)))
            rows.append(("Dummy", task, dataset, seed, 50.0))
    df = pd.DataFrame(
        rows, columns=["model_name", "task_name", "dataset_name", "seed", "metric_value"]
    )
    df["metric_name"] = "test/bal_acc"
    df.to_csv(tmp_path / "full_results_long.csv", index=False)
    runs = [
        {
            "task_name": t,
            "dataset_name": d,
            "training_time_s": 7200 if d == "Slow" else 60,
        }
        for t, d in ITEMS
    ]
    (tmp_path / "stats.json").write_text(json.dumps(runs), "utf8")
    return tmp_path / "full_results_long.csv", tmp_path / "stats.json"


def test_select_picks_the_candidate_closest_to_its_category(
    results: tuple[Path, Path],
) -> None:
    with pytest.warns(UserWarning) as warned:
        data = lite.load(results[0], "eeg", stats_file=results[1], max_minutes=60)
    messages = " ".join(str(w.message) for w in warned)
    assert "('p3', 'Partial')" in messages and "('ern', 'Slow')" in messages
    assert (
        "Signal" not in set(data.category) and "_motor_imagery_stream" not in data.scores
    )
    complete = pd.read_csv(results[0]).query(
        "dataset_name not in ['Partial', 'Unvalidated']"
    )
    board = category_summary.compute_category_scores(complete)
    published = board.xs(category_summary.GLOBAL_LABEL, level="category")["mean"]
    lite_full = lite.lite_score(data, data.scores.columns)
    assert np.allclose(lite_full, published[lite_full.index])
    suite = lite.select(data)
    assert suite[0] == ("motor_imagery", "Good") and suite[1][1] == "Good", suite
    # one item per category: the clipped item mean, as compare scores its random suites
    clipped = data.scores[suite].clip(0, 1).mean(axis=1)
    assert np.allclose(lite.lite_score(data, suite), clipped)
    information = lite.irt_information(data.scores, n_factors=1)
    assert information["motor_imagery", "Good"] > information["motor_imagery", "Noise"]
    report = lite.validate(
        data, lite.criterion_selector("closeness"), n_splits=5, n_boot=5
    )
    assert report["spearman"] > 0.9


def test_cli_writes_a_suite_and_the_comparison(
    results: tuple[Path, Path], tmp_path: Path
) -> None:
    args = [
        str(results[0]),
        "--device",
        "eeg",
        "--version",
        "1.0",
        "--out",
        str(tmp_path),
    ]
    with pytest.raises(ValueError, match="m9"):
        lite.main(args + ["--exclude", "m9"])
    lite.main(
        args
        + ["--stats", str(results[1]), "--compare", "--n-splits", "3", "--n-boot", "3"]
    )
    suite = yaml.safe_load((tmp_path / "eeg_lite.yaml").read_text("utf8"))
    assert suite["name"] == "NeuralBench-EEG-Lite"
    assert [e["category"] for e in suite["evals"]] == ["Motor", "Executive function"]
    table = pd.read_csv(tmp_path / "eeg_lite_comparison.csv", index_col=0)
    assert {"category_correlation", "irt_2factor", "coordinate_search", "random"} <= set(
        table.index
    )


def test_default_datasets_limit_the_candidates(
    results: tuple[Path, Path], tmp_path: Path
) -> None:
    defaults = tmp_path / "core_results_long.csv"
    pd.DataFrame(
        {
            "task_name": ["motor_imagery", "p3", "ern"],
            "dataset_name": ["Noise", "Good", "Slow"],
        }
    ).to_csv(defaults, index=False)
    with pytest.warns(UserWarning):
        data = lite.load(results[0], "eeg", default_datasets=defaults)
    assert list(data.candidate[data.candidate].index) == [
        ("ern", "Slow"),
        ("motor_imagery", "Noise"),
        ("p3", "Good"),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deprecated = lite.load(results[0], "eeg", core=defaults)
    assert any(w.category is DeprecationWarning for w in caught)
    assert deprecated.candidate.equals(data.candidate)
    assert lite.select(data)[0] == ("motor_imagery", "Noise")


def test_load_rejects_a_category_without_a_known_cheap_candidate(
    results: tuple[Path, Path], tmp_path: Path
) -> None:
    runs = json.loads(results[1].read_text("utf8"))
    stats = tmp_path / "no_motor_imagery.json"
    kept = [r for r in runs if r["task_name"] != "motor_imagery"]
    stats.write_text(json.dumps(kept), "utf8")
    with pytest.raises(ValueError, match=r"\['Motor'\]"):
        lite.load(results[0], "eeg", stats_file=stats, max_minutes=60)


def test_excluded_models_are_never_reference_models(
    results: tuple[Path, Path], tmp_path: Path
) -> None:
    df = pd.read_csv(results[0])
    ours = df[df["model_name"] == "m7"]
    path = tmp_path / "with_ours.csv"
    copies = (ours.assign(model_name=n) for n in ("Ours-EEG", "Ours-v2-EEG"))
    pd.concat([df, *copies]).to_csv(path, index=False)
    data = lite.load(path, "eeg", exclude=["Ours*"])
    assert data.excluded == ["Ours-EEG", "Ours-v2-EEG"]
    assert len(data.scores) == 8
    lite.main(
        [str(path), "--device", "eeg", "--version", "1.0", "--out", str(tmp_path)]
        + ["--exclude", "Ours*", "--n-splits", "3", "--n-boot", "3"]
    )
    suite = yaml.safe_load((tmp_path / "eeg_lite.yaml").read_text("utf8"))
    assert suite["selection"]["excluded_models"] == ["Ours-EEG", "Ours-v2-EEG"]
    assert suite["selection"]["reference_models"] == 8
