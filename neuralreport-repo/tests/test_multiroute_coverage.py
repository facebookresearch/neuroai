# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Full-cohort routing coverage using synthetic events, never real study loads."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from neuralreport import runner


def _events(modality: str, *, late_types: bool = True) -> pd.DataFrame:
    rows = []
    for participant in (0, 1):
        shared = {
            "subject": f"p{participant}",
            "subject_index": participant,
            "timeline": participant,
        }
        rows.append(
            {
                **shared,
                "type": modality,
                "start": 0.0,
                "duration": 100.0,
                "space": "MNI152NLin2009cAsym",
                "frequency": 1.0 if participant == 0 else 0.5,
            }
        )
        for index in range(4):
            rows.append(
                {
                    **shared,
                    "type": "Word",
                    "start": float(index + 1),
                    "duration": 0.1,
                    "word": "hello",
                }
            )
            if late_types and participant == 1:
                rows.append(
                    {
                        **shared,
                        "type": "Image",
                        "start": float(index + 10),
                        "duration": 0.1,
                        "filepath": "unused.png",
                    }
                )
                rows.append(
                    {
                        **shared,
                        "type": "Action",
                        "start": float(index + 20),
                        "duration": 0.1,
                        "code": 7 + index % 2,
                    }
                )
    return pd.DataFrame(rows)


def _install(monkeypatch: pytest.MonkeyPatch, events: pd.DataFrame):
    builds: list[str | None] = []
    loaded: list[pd.DataFrame] = []

    def build(name, study_folder, cache_path, query, infra):
        builds.append(query)
        return {"query": query}, Path(study_folder)

    class SyntheticStudy:
        def __init__(self, config):
            self.query = config["query"]

        def run(self):
            selected = (
                events.copy() if self.query is None else events.query(self.query).copy()
            )
            loaded.append(selected)
            return selected

    monkeypatch.setattr(runner, "canonical_study_name", lambda name: name)
    monkeypatch.setattr(runner, "_build_study_config", build)
    monkeypatch.setattr(
        runner.ns.Study, "model_validate", lambda config: SyntheticStudy(config)
    )
    summary = Mock(
        side_effect=AssertionError(
            "Routing must not guess event inventory from study_summary"
        )
    )
    monkeypatch.setattr(runner, "_study_summary", summary)
    fmri_probe = Mock(wraps=runner._has_fmri_events)
    monkeypatch.setattr(runner, "_has_fmri_events", fmri_probe)
    return builds, loaded, summary, fmri_probe


@pytest.mark.parametrize("modality", ["Eeg", "Fmri"])
@pytest.mark.parametrize("query", [None, "subject_index == 1"])
def test_all_routes_include_late_participant_types(
    monkeypatch, tmp_path, modality, query
):
    builds, loaded, summary, probe = _install(monkeypatch, _events(modality))
    result = runner.route_study_config(
        "SyntheticStudy", study_folder=tmp_path, query=query, route_all=True
    )
    assert builds == [query]
    assert len(loaded) == 1
    assert set(loaded[0]["subject_index"]) == ({0, 1} if query is None else {1})
    assert set(result["tasks"]) == {"word", "image", "action"}
    assert result["tasks"]["action"]["scoring"]["name"] == "BalancedAccuracy"
    assert not summary.called and not probe.called
    if modality == "Fmri":
        frequency = 0.5 if query is None else "native"
        assert all(
            task["neuro"]["frequency"] == frequency for task in result["tasks"].values()
        )


@pytest.mark.parametrize("modality", ["Eeg", "Meg", "Ieeg", "Emg", "Fmri"])
def test_default_sniff_does_not_replace_validation_cohort(
    monkeypatch, tmp_path, modality
):
    _install(monkeypatch, _events(modality))
    result = runner.route_study_config("SyntheticStudy", study_folder=tmp_path)
    assert result["tier"]["light"]["query"] == "subject_index < 3"
    assert "query" not in result["tier"]["full"]
    assert not any(
        t["name"] == "QueryEvents" for t in result.get("events_transforms", [])
    )


def test_first_participant_degenerate_contrast_does_not_hide_route(monkeypatch, tmp_path):
    rows = []
    for participant in (0, 1):
        shared = {
            "subject": f"p{participant}",
            "subject_index": participant,
            "timeline": participant,
        }
        rows.append({**shared, "type": "Eeg", "start": 0.0, "duration": 100.0})
        for index in range(4):
            rows.append(
                {
                    **shared,
                    "type": "Action",
                    "start": float(index + 1),
                    "duration": 0.1,
                    "code": 7 if participant == 0 else 7 + index % 2,
                }
            )
    builds, loaded, summary, _probe = _install(monkeypatch, pd.DataFrame(rows))
    result = runner.route_study_config(
        "SyntheticStudy", study_folder=tmp_path, route_all=True
    )
    assert builds == [None] and len(loaded) == 1
    assert "tasks" not in result
    assert result["event_type"] == "Action"
    assert result["scoring"]["name"] == "BalancedAccuracy"
    assert result["decoding"]["chance_level"] == 0.5
    assert not summary.called


@pytest.mark.parametrize("modality", ["Eeg", "Fmri"])
def test_explicit_first_participant_query_is_not_widened(monkeypatch, tmp_path, modality):
    builds, loaded, summary, probe = _install(monkeypatch, _events(modality))
    query = "subject_index == 0"
    result = runner.route_study_config(
        "SyntheticStudy", study_folder=tmp_path, query=query, route_all=True
    )
    assert builds == [query] and len(loaded) == 1
    assert "tasks" not in result
    assert result["event_type"] == "Word"
    assert set(loaded[0]["subject_index"]) == {0}
    assert not summary.called and not probe.called


@pytest.mark.parametrize("modality", ["Eeg", "Fmri"])
def test_all_route_metadata_does_not_resniff_or_consult_summary(
    monkeypatch, tmp_path, modality
):
    events = _events(modality)
    events = events.loc[events["type"] == modality].copy()
    builds, loaded, summary, probe = _install(monkeypatch, events)
    result = runner.route_study_config(
        "SyntheticStudy", study_folder=tmp_path, route_all=True
    )
    assert result["data_quality"]
    assert builds == [None] and len(loaded) == 1
    assert not summary.called and not probe.called


@pytest.mark.parametrize("modality", ["Eeg", "Fmri"])
def test_default_route_retains_sniff_and_precedence(monkeypatch, tmp_path, modality):
    builds, loaded, summary, probe = _install(monkeypatch, _events(modality))
    result = runner.route_study_config("SyntheticStudy", study_folder=tmp_path)
    expected = ["subject_index < 1"]
    if modality == "Fmri":
        expected.append(runner._FMRI_ROUTING_QUERY)
    assert builds == expected
    assert len(loaded) == len(expected)
    assert "tasks" not in result
    assert result["event_type"] == "Word"
    assert not summary.called and probe.called
