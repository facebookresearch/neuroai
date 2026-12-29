# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pandas as pd
import pytest

from neuralreport._analysis import splitters
from neuralreport._analysis.splitters import Cv, PresetSplit, SingleSplit


def test_kfold_no_group():
    df = pd.DataFrame({"x": range(20)})
    cv = Cv(n_splits=4, shuffle=True)
    splits = list(cv.build(df))
    assert len(splits) == 4
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(test_idx)


def test_groupkfold_valid():
    df = pd.DataFrame({"x": range(30), "group": [i // 3 for i in range(30)]})
    cv = Cv(n_splits=3, shuffle=False, group="group")
    splits = list(cv.build(df))
    assert len(splits) == 3
    for train_idx, test_idx in splits:
        train_groups = set(df.iloc[train_idx]["group"])
        test_groups = set(df.iloc[test_idx]["group"])
        assert train_groups.isdisjoint(test_groups), "no group split across train / test"


def test_shuffle_with_group_raises():
    with pytest.raises(ValueError, match="Cannot shuffle with group k-fold"):
        Cv(n_splits=3, shuffle=True, group="group")


def test_missing_group_column():
    df = pd.DataFrame({"x": range(10)})
    cv = Cv(n_splits=2, shuffle=False, group="missing")
    with pytest.raises(KeyError):
        list(cv.build(df))


def test_n_splits_capped_to_groups():
    df = pd.DataFrame(
        {"x": range(10), "group": [0] * 5 + [1] * 5}  # only 2 unique groups
    )
    cv = Cv(n_splits=3, shuffle=False, group="group")
    assert len(list(cv.build(df))) == 2
    with pytest.raises(ValueError, match="at least 2 groups"):
        list(cv.build(df.assign(group=0)))


def test_n_splits_capped_to_segments():
    # the router sizes n_splits from one subject; a sparser subject must still split
    df = pd.DataFrame({"x": range(3), "subject": "s1"})
    assert len(list(Cv(n_splits=5).build(df))) == 3
    with pytest.raises(ValueError, match="at least 2 segments.*'s1'"):
        list(Cv(n_splits=5).build(df.iloc[:1]))


def test_preset_split():
    events = pd.DataFrame(
        {"split": ["train", "train", "test", "test"], "extractor": [1, 2, 3, 4]}
    )
    splitter = PresetSplit()
    result = splitter.build(events)
    train_idx, test_idx = result[0]
    assert np.array_equal(train_idx, np.array([0, 1]))
    assert np.array_equal(test_idx, np.array([2, 3]))

    events.loc[0, "split"] = "oddball"
    train_idx, test_idx = splitter.build(events)[0]
    msg = "an extra category is ignored, not rejected: in neither train nor test"
    assert np.array_equal(train_idx, np.array([1])), msg
    assert np.array_equal(test_idx, np.array([2, 3])), msg
    missing = pd.DataFrame({"split": ["train", "train"], "extractor": [1, 2]})
    with pytest.raises(ValueError, match="to contain both 'train' and 'test'"):
        splitter.build(missing)


@pytest.mark.parametrize(
    "split,subject,match",
    [
        (["train", "train"], ["S03", "S03"], "for subject 'S03'.*wants Cv"),  # what to do
        (["test", "test"], ["S01", "S02"], r"for subjects \['S01', 'S02'\]"),
        (["train"], None, r"'test', got \['train'\]"),  # no subject, no scope clause
        (
            None,
            ["S01"],
            r"needs a 'split' column.*Present columns: \['extractor', 'subject'\]",
        ),
    ],
)
def test_preset_split_errors_name_the_scope(
    split: list[str] | None, subject: list[str] | None, match: str
) -> None:
    columns = {
        "split": split,
        "subject": subject,
        "extractor": range(len(split or subject or [])),
    }
    events = pd.DataFrame({k: v for k, v in columns.items() if v is not None})
    with pytest.raises(ValueError, match=match):  # built per subject: say which
        PresetSplit().build(events)


def test_splitters_skip_the_scope_scan_when_they_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # naming subjects is O(rows), and build runs per subject per fold
    monkeypatch.setattr(
        splitters, "_scope", lambda _events: pytest.fail("_scope ran on the happy path")
    )
    events = pd.DataFrame(
        {"split": ["train", "test"], "subject": ["S01", "S01"], "extractor": [1, 2]}
    )
    assert PresetSplit().build(events)
    assert list(Cv(n_splits=5).build(events))


def test_preset_split_custom_column():
    events = pd.DataFrame(
        {
            "dataset_split": ["train", "test", "oddball", "test"],
            "extractor": [1, 2, 3, 4],
        }
    )
    splitter = PresetSplit(split_column="dataset_split")
    train_idx, test_idx = splitter.build(events)[0]
    assert np.array_equal(train_idx, np.array([0]))
    assert np.array_equal(test_idx, np.array([1, 3]))


def test_preset_split_train_labels_fold_val_into_train():
    events = pd.DataFrame(
        {"split": ["train", "val", "test", "val"], "extractor": [1, 2, 3, 4]}
    )
    train_idx, test_idx = PresetSplit(train_labels=("train", "val")).build(events)[0]
    assert np.array_equal(train_idx, np.array([0, 1, 3]))
    assert np.array_equal(test_idx, np.array([2]))
    train_idx, _ = PresetSplit().build(events)[0]
    assert np.array_equal(train_idx, np.array([0])), "val is ignored by default"


def test_preset_split_train_labels_need_only_one_present():
    events = pd.DataFrame(
        {"split": ["val", "val", "test"], "subject": ["S01"] * 3, "extractor": [1, 2, 3]}
    )
    train_idx, test_idx = PresetSplit(train_labels=("train", "val")).build(events)[0]
    msg = "val and test without train still scores"
    assert np.array_equal(train_idx, np.array([0, 1])), msg
    assert np.array_equal(test_idx, np.array([2])), msg
    with pytest.raises(ValueError, match="to contain both 'train' and 'test'"):
        PresetSplit().build(events)


def test_preset_split_train_labels_error_names_every_label():
    events = pd.DataFrame({"split": ["test", "oddball"], "extractor": [1, 2]})
    with pytest.raises(ValueError, match=r"'test' and one of \['train', 'val'\]"):
        PresetSplit(train_labels=("train", "val")).build(events)


@pytest.mark.parametrize("train_labels", [(), ("train", "test")])
def test_preset_split_rejects_bad_train_labels(train_labels: tuple[str, ...]):
    with pytest.raises(ValueError, match="train_labels"):
        PresetSplit(train_labels=train_labels)


def test_single_split():
    events = pd.DataFrame({"extractor": np.arange(100)})
    train, test = SingleSplit(test_size=0.30).build(events)[0]
    assert len(train) == 70
    assert len(test) == 30

    events = pd.DataFrame(
        {"extractor": np.arange(10), "group": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]}
    )
    train, test = SingleSplit(test_size=0.5, group="group").build(events)[0]
    assert set(train.tolist()) | set(test.tolist()) == set(range(len(events)))
