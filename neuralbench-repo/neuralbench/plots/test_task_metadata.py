# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for :mod:`neuralbench.plots._task_metadata`."""

import json
from pathlib import Path

import pandas as pd
import pytest

from neuralbench import registry
from neuralbench.plots import _task_metadata
from neuralbench.plots._filters import filter_core_dataset

_CONFIG = """data:
  study:
    source:
      name: {study}
"""


def _write_task(root: Path, device: str, task: str, study: str) -> None:
    config = root / device / task / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(_CONFIG.format(study=study), "utf8")


@pytest.fixture
def two_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    shipped, extension = tmp_path / "shipped", tmp_path / "extension"
    _write_task(shipped, "eeg", "age", "Shirazi2024Hbn")
    _write_task(extension, "meg", "age", "McNabb2025Wand")
    roots = [shipped, extension]
    monkeypatch.setattr(registry, "_all_task_roots", lambda: roots)
    # split labels from these configs alone, not from the repo's stats JSON
    monkeypatch.setattr(_task_metadata, "_find_neuralbench_stats_path", lambda: None)
    return roots


def test_default_studies_keep_one_entry_per_root(two_roots: list[Path]):
    assert _task_metadata.default_studies_per_task() == {
        "age": ["Shirazi2024Hbn", "McNabb2025Wand"]
    }
    assert _task_metadata.default_studies_per_task(device="meg") == {
        "age": ["McNabb2025Wand"]
    }


def test_fields_before_study_still_name_the_default(two_roots: list[Path]):
    config = two_roots[0] / "fnirs" / "hold" / "config.yaml"
    config.parent.mkdir(parents=True)
    study = _CONFIG.format(study="Fnirs2026Hold").removeprefix("data:\n")
    split = "    split:\n      split_by: subject\n"
    config.write_text("data:\n  neuro:\n    apply_tddr: false\n" + study + split, "utf8")
    assert _task_metadata.default_studies_per_task(device="fnirs") == {
        "hold": ["Fnirs2026Hold"]
    }
    split_map = _task_metadata.build_task_split_map()
    assert split_map[("hold", "Fnirs2026Hold")] == "cross_subject"
    # no study after many comment lines: no match, without exponential backtracking
    other = two_roots[0] / "fnirs" / "none" / "config.yaml"
    other.parent.mkdir(parents=True)
    other.write_text("data:\n" + "  # note\n" * 40 + "  neuro: {}\n", "utf8")
    assert "none" not in _task_metadata.default_studies_per_task(device="fnirs")


def test_plugin_dataset_inherits_split_of_its_own_task(two_roots: list[Path]):
    shipped, extension = two_roots
    other = extension / "eeg" / "aaa" / "config.yaml"
    other.parent.mkdir(parents=True)
    other.write_text(
        _CONFIG.format(study="Other2026Eeg") + "    split:\n      split_by: subject\n",
        encoding="utf8",
    )
    dataset = extension / "eeg" / "age" / "datasets" / "plugin2026.yaml"
    dataset.parent.mkdir(parents=True)
    dataset.write_text(_CONFIG.format(study="Plugin2026Eeg"), encoding="utf8")
    split_map = _task_metadata.build_task_split_map()
    assert split_map[("aaa", "Other2026Eeg")] == "cross_subject"
    assert split_map[("age", "Plugin2026Eeg")] == split_map[("age", "Shirazi2024Hbn")]


def test_stats_decide_cross_subject(
    two_roots: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # the configs say within-subject (no split); the data says otherwise
    stats = tmp_path / "stats.json"
    rows = [("Shirazi2024Hbn", "_primary", 0), ("McNabb2025Wand", "_primary", 2)]
    rows += [("Shirazi2024Hbn", "other", 3)]  # a variant on the Core's study
    variants = [
        dict(task="age", study=s, variant=v, test_subjects_seen=n) for s, v, n in rows
    ]
    stats.write_text(json.dumps({"variants": variants}), "utf8")
    monkeypatch.setattr(_task_metadata, "_find_neuralbench_stats_path", lambda: stats)
    split_map = _task_metadata.build_task_split_map()
    assert split_map[("age", "Shirazi2024Hbn")] == "cross_subject"
    assert split_map[("age", "McNabb2025Wand")] == "within_subject"


def test_chronological_dataset_overrides_split_of_its_task(two_roots: list[Path]):
    shipped, _ = two_roots
    config = shipped / "eeg" / "age" / "config.yaml"
    by_subject = "    split:\n      split_by: subject\n"
    config.write_text(config.read_text("utf8") + by_subject, "utf8")
    dataset = shipped / "eeg" / "age" / "datasets" / "chrono2026.yaml"
    dataset.parent.mkdir(parents=True)
    split = "    split:\n      name: ChronologicalSplit\n      group_by: timeline\n"
    dataset.write_text(_CONFIG.format(study="Chrono2026Eeg") + split, "utf8")
    split_map = _task_metadata.build_task_split_map()
    assert split_map[("age", "Shirazi2024Hbn")] == "cross_subject"
    assert split_map[("age", "Chrono2026Eeg")] == "within_subject"


def test_core_filter_keeps_the_device_default_only(two_roots: list[Path]):
    df = pd.DataFrame(
        {
            "task_name": ["age", "age", "other"],
            "dataset_name": ["Shirazi2024Hbn", "McNabb2025Wand", "Unknown2026"],
        }
    )
    assert filter_core_dataset(df, device="eeg").dataset_name.tolist() == [
        "Shirazi2024Hbn",
        "Unknown2026",
    ]
    # no device: every device's default
    assert len(filter_core_dataset(df)) == 3
    only_other = df.iloc[[1]]  # results on another dataset than the eeg default
    with pytest.warns(UserWarning, match="left out of NeuralBench"):
        assert filter_core_dataset(only_other, device="eeg").empty


_POOLED = """data:
  study:
    source:
      name: ConcatStudies
      steps:
        McNabb2025Wand: {name: McNabb2025Wand}
        Nugent2022NimhRest: {name: Nugent2022NimhRest}
    split:
      name: PredefinedSplit
      test_split_query: "subject.str.split('/').str[1] in ['01']"
      valid_split_by: subject
"""


def test_pooled_task_is_named_by_its_studies(two_roots: list[Path]):
    config = two_roots[1] / "meg" / "sex" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(_POOLED, "utf8")
    label = "McNabb2025Wand+Nugent2022NimhRest"
    assert _task_metadata.default_studies_per_task(device="meg")["sex"] == [label]
    assert _task_metadata.build_task_split_map()[("sex", label)] == "cross_subject"
    df = pd.DataFrame(
        {"task_name": ["sex", "sex"], "dataset_name": [label, "McNabb2025Wand"]}
    )
    assert filter_core_dataset(df, device="meg").dataset_name.tolist() == [label]
