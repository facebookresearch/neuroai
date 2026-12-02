# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Routing and light sampling respect the per-subject scoring unit."""

import pandas as pd
import pytest

from neuralreport import config, runner
from neuralreport.router import build
from neuralreport.router.classify import RouteError, classify_all
from neuralset.events.transforms.basic import QueryEvents


def _events(
    classes: dict[str, list[int]], *, late_image: str | None = None
) -> pd.DataFrame:
    rows = []
    for subject, codes in classes.items():
        rows.append(
            {
                "type": "Eeg",
                "subject": subject,
                "timeline": subject,
                "start": 0.0,
                "duration": 100.0,
            }
        )
        for i in range(12):
            rows.append(
                {
                    "type": "Word",
                    "subject": subject,
                    "timeline": subject,
                    "start": float(i),
                    "duration": 0.1,
                    "word": "word" + str(i),
                }
            )
        for i, code in enumerate(codes):
            rows.append(
                {
                    "type": "Action",
                    "subject": subject,
                    "timeline": subject,
                    "start": float(20 + i),
                    "duration": 0.1,
                    "code": code,
                }
            )
        if subject == late_image:
            for i in range(12):
                rows.append(
                    {
                        "type": "Image",
                        "subject": subject,
                        "timeline": subject,
                        "start": float(40 + i),
                        "duration": 0.1,
                        "filepath": "unused.jpg",
                    }
                )
    return pd.DataFrame(rows)


def _transform(events, cfg):
    out = events.copy()
    for transform in cfg.get("events_transforms", []):
        if transform["name"] == "QueryEvents":
            out = QueryEvents(query=transform["query"])(out)
    return out


def test_subject_constant_codes_do_not_form_a_cohort_contrast():
    events = _events({"s0": [0] * 12, "s1": [1] * 12})
    assert [r.stimulus_type for r in classify_all(events)] == ["Word"]
    result = build.select_all_data_config(events, "Synthetic")
    assert "tasks" not in result and result["event_type"] == "Word"


def test_only_subjects_with_usable_contrasts_enter_task():
    events = _events({"s0": [0] * 12, "s1": [0, 1] * 6})
    result = build.select_all_data_config(events, "Synthetic", light_n_subjects=1)
    action = result["tasks"]["action"]
    selected = _transform(events, action)
    assert set(selected["subject"]) == {"s1"}
    assert action["decoding"]["chance_level"] == 0.5
    light = events.query(result["tier"]["light"]["query"])
    assert {"s0", "s1"} == set(light["subject"])
    assert not _transform(light, action).empty


def test_chance_uses_within_subject_class_count_not_union():
    events = _events({"s0": [0, 1] * 6, "s1": [2, 3] * 6})
    action = next(r for r in classify_all(events) if r.stimulus_type == "Action")
    assert action.n_classes == 2
    cfg = build.select_all_data_config(events, "Synthetic")
    assert cfg["tasks"]["action"]["decoding"]["chance_level"] == 0.5


def test_mixed_subject_class_counts_require_explicit_scoring_policy():
    events = _events({"s0": [0, 1] * 6, "s1": [0, 1, 2] * 4})
    with pytest.raises(RouteError, match="different categorical class counts"):
        classify_all(events)


def test_late_only_type_survives_light_tier():
    events = _events({f"s{i}": [0, 1] * 6 for i in range(8)}, late_image="s7")
    result = build.select_all_data_config(events, "Synthetic", light_n_subjects=3)
    light = events.query(result["tier"]["light"]["query"])
    assert set(light["subject"]) == {"s0", "s1", "s2", "s7"}
    for task in result["tasks"].values():
        usable = _transform(light, task)
        assert not usable.loc[usable["type"] == task["event_type"]].empty


def test_description_labels_need_within_subject_variation():
    events = _events({"s0": [], "s1": [], "s2": []})
    rows = []
    for subject, label in zip(("s0", "s1", "s2"), ("left hand", "right hand", "rest")):
        for i in range(12):
            rows.append(
                {
                    "type": "Stimulus",
                    "subject": subject,
                    "timeline": subject,
                    "start": float(20 + i),
                    "duration": 0.1,
                    "description": label,
                }
            )
    events = pd.concat([events, pd.DataFrame(rows)], ignore_index=True)
    assert [r.stimulus_type for r in classify_all(events)] == ["Word"]


def test_cv_fold_cap_is_not_inflated_by_cohort_size():
    events = _events({"s0": [0, 1] * 2, "s1": [0, 1] * 6})
    assert build._max_cv_splits(events, "Action", 5) == 4


def test_target_in_a_subject_without_recording_is_not_routable():
    events = pd.DataFrame(
        [
            {"type": "Word", "subject": "no_recording", "start": 1.0, "duration": 0.1},
            {"type": "Eeg", "subject": "no_target", "start": 0.0, "duration": 100.0},
        ]
    )
    assert classify_all(events) == []


def test_narrow_single_route_sniff_preserves_light_and_full_defaults():
    events = _events({"s0": [0, 1] * 6})
    result = build.select_data_config(events, "Synthetic", light_n_subjects=3)
    assert result["tier"]["light"]["query"] == "subject_index < 3"
    assert not any(
        t["name"] == "QueryEvents" for t in result.get("events_transforms", [])
    )
    assert "query" not in result["tier"]["full"]


def test_recording_free_timeline_cannot_add_target_or_classes():
    events = _events({"s0": [0, 1] * 6})
    missing = pd.DataFrame(
        [
            {
                "type": "Action",
                "subject": "s0",
                "timeline": "no-recording",
                "start": float(i),
                "duration": 0.1,
                "code": i + 2,
            }
            for i in range(12)
        ]
        + [
            {
                "type": "Image",
                "subject": "s0",
                "timeline": "no-recording",
                "start": 0.0,
                "duration": 0.1,
                "filepath": "missing.jpg",
            }
        ]
    )
    events = pd.concat([events, missing], ignore_index=True)
    routes = classify_all(events)
    assert [r.stimulus_type for r in routes] == ["Word", "Action"]
    assert routes[1].n_classes == 2
    cfg = build.select_all_data_config(events, "Synthetic")
    parent = config.StudyValidation.model_validate(
        {k: v for k, v in cfg.items() if k != "study_name"}
    )
    effective = config._merge_task_config(parent, parent.tasks["action"])
    updated, scored_events = runner._with_scored_chance(effective, events)
    assert updated.decoding.chance_level == 0.5
    assert "no-recording" not in set(scored_events["timeline"])


def test_timeline_identifiers_do_not_cross_subjects():
    events = _events({"s0": [], "s1": []})
    events.loc[events["subject"] == "s1", "timeline"] = "other"
    missing = pd.DataFrame(
        [
            {
                "type": "Action",
                "subject": "s1",
                "timeline": "s0",
                "start": float(i),
                "duration": 0.1,
                "code": i % 2,
            }
            for i in range(12)
        ]
    )
    events = pd.concat([events, missing], ignore_index=True)
    assert [r.stimulus_type for r in classify_all(events)] == ["Word"]


def test_without_subject_column_remains_a_single_scoring_unit():
    events = _events({"s0": [0, 1] * 6}).drop(columns="subject")
    assert any(
        r.stimulus_type == "Action" and r.n_classes == 2 for r in classify_all(events)
    )
