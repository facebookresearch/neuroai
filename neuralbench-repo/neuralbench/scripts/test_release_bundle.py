# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

import pandas as pd
import pytest
import release_bundle  # type: ignore[import-not-found]  # a script, beside this test

from neuralbench import registry, transforms
from neuralbench.plots import normalized_summary


def test_released_items() -> None:
    eeg = release_bundle.released_items("eeg")
    assert {i.task for i in eeg if "core" in i.suites} == set(registry.TASKS["eeg"])
    assert sum("lite" in i.suites for i in eeg) == len(
        registry.load_suite("eeg", "lite")["evals"]
    )
    assert len({i.key for i in eeg}) == len(eeg)
    fmri = release_bundle.released_items("fmri")
    assert not any("full" in i.suites for i in fmri)
    folds = {i.key for i in fmri if i.fold_of is not None}
    assert folds and folds <= {i.key for i in fmri if i.fold_of is None}


def _events(split_by: str) -> pd.DataFrame:
    rows = []
    for subject in range(5):
        timeline = f"Fake:subject={subject}"
        for image in range(10):
            split = subject if split_by == "subject" else image // 2
            rows.append(
                {
                    "type": "Image",
                    "start": 1.0 + image,
                    "timeline": timeline,
                    "subject": f"Fake/{subject}",
                    "filepath": f"/data/Fake/img{image}.png",
                    "split": ["train", "train", "train", "val", "test"][split],
                }
            )
    eeg = [
        {"type": "Eeg", "start": 0.0, "timeline": t}
        for t in {r["timeline"] for r in rows}
    ]
    return pd.DataFrame(eeg + rows)


@pytest.mark.parametrize(
    "split_by,files",
    [
        ("subject", ["recordings.csv"]),
        ("filepath", ["recordings.csv", "stimuli.csv", "triggers.csv.gz"]),
    ],
)
def test_membership(split_by: str, files: list[str]) -> None:
    split = transforms.SklearnSplit(split_by=split_by)
    tables = release_bundle.membership(_events(split_by), ["Image"], split, "Fake")
    assert sorted(tables) == files
    assert tables["recordings.csv"]["n_triggers"].sum() == 50
    if split_by == "filepath":
        stimuli = set(tables["stimuli.csv"]["filepath"])
        assert stimuli == {f"Fake/img{i}.png" for i in range(10)}
        with pytest.raises(ValueError, match="Local path"):
            release_bundle.membership(_events(split_by), ["Image"], split, "Other")
        renamed = release_bundle.membership(
            _events(split_by), ["Image"], split, "Other", ["Fake"]
        )
        assert set(renamed["stimuli.csv"]["filepath"]) == {
            f"Other/img{i}.png" for i in range(10)
        }
    for table in tables.values():
        shuffled = table.sample(frac=1, random_state=0)
        assert release_bundle.canonical_csv(shuffled) == release_bundle.canonical_csv(
            table
        )


def test_export_results(tmp_path: Path) -> None:
    eeg = release_bundle.released_items("eeg")
    items = [i for i in eeg if "core" in i.suites and "lite" not in i.suites]
    rows = [
        {
            "model_name": model,
            "model_group": "baseline" if model == "Dummy" else "classic",
            "task_name": item.task,
            "category": "Motor",
            "dataset_name": item.dataset,
            "metric_name": "test/bal_acc",
            "higher_is_better": True,
            "perfect_score": 100.0,
            "seed": seed,
            "metric_value": score + seed - 34,
        }
        for item in items[:2]
        for model, score in [("Dummy", 50.0), ("EEGNet", 70.0)]
        for seed in (33, 34, 35)
    ]
    for preset in ("lpft_no-agg_attentive", "frozen_mean_linear"):
        (tmp_path / "core" / preset).mkdir(parents=True)
        path = tmp_path / "core" / preset / "core_results_long.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
    summary = release_bundle.export_results(tmp_path / "bundle", "eeg", tmp_path / "core")
    assert list(summary) == ["core"]
    assert summary["core"]["items_with_results"] == 2
    floors = (tmp_path / "bundle" / "results" / "eeg" / "core" / "floors.json").read_text(
        "utf8"
    )
    df = pd.read_csv(
        tmp_path / "bundle" / "results" / "eeg" / "core" / "frozen_mean_linear.csv"
    )
    expected = normalized_summary.compute_item_bounds(df)
    assert json.loads(floors) == {key: list(bounds) for key, bounds in expected.items()}
    assert set(expected) == {i.key for i in items[:2]}
    assert set(map(tuple, json.loads(floors).values())) == {(50.0, 100.0)}
