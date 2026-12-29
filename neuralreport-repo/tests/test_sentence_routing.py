# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline Text/Sentence routing, task isolation and static extraction."""

import copy
import tomllib
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import neuralset as ns
from neuralreport import runner
from neuralreport._placement import _inject_infra
from neuralreport.builders import _build_events_transforms
from neuralreport.config import StudyValidation, _merge_task_config
from neuralreport.index import _normalize_task
from neuralreport.router import (
    RouteError,
    build_validation,
    build_validation_data_config,
    classify,
    classify_all,
    defaults,
    select_all_data_config,
    select_data_config,
    to_validation_toml,
)
from neuralset.events import etypes
from neuralset.extractors.hf import HuggingFaceMixin
from neuralset.extractors.text import HuggingFaceSentence


@pytest.fixture
def events():
    rows = []
    for i in range(2):
        shared = {"subject": f"s{i}", "subject_index": i, "timeline": f"t{i}"}
        rows.append({**shared, "type": "Eeg", "start": 0.0, "duration": 100.0})
        for j in range(6):
            trial = {**shared, "start": float(j + 1), "duration": 0.5}
            rows.append({**trial, "type": "Action", "code": j % 3})
            if i == 1:
                rows.extend(
                    [
                        {
                            **trial,
                            "type": "Text",
                            "text": f"你好 世界 {j}",
                            "language": "zh",
                        },
                        {
                            **trial,
                            "type": "Sentence",
                            "text": f"bonjour {j}",
                            "language": "fr",
                        },
                    ]
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("higher", ["Word", "Image", "Video", "Audio"])
def test_ordinary_precedence_and_all_type_enumeration(events, event_type, higher):
    selected = events.loc[events.type.isin(["Eeg", event_type, "Action"])].copy()
    selected.loc[len(selected)] = {
        "type": higher,
        "subject": "s1",
        "timeline": "t1",
        "start": 9.0,
    }
    assert classify(selected).stimulus_type == higher
    assert [r.stimulus_type for r in classify_all(selected)] == [
        higher,
        event_type,
        "Action",
    ]


def test_sentence_precedes_text_but_all_routes_retain_both(events):
    assert classify(events).stimulus_type == "Sentence"
    assert [r.stimulus_type for r in classify_all(events)] == [
        "Sentence",
        "Text",
        "Action",
    ]
    config = select_all_data_config(events, "SyntheticStudy")
    assert set(config["tasks"]) == {"action", "sentence", "text"}
    assert config["tasks"]["action"]["decoding"]["chance_level"] == 1 / 3
    assert config["tasks"]["sentence"]["scoring"]["name"] == "corr"
    assert "chance_level" not in config["tasks"]["sentence"]["decoding"]
    assert config["tier"]["light"]["query"] == "subject in ['s0', 's1']"
    assert "query" not in config["tier"]["full"]


@pytest.mark.parametrize("event_type", ["Text", "Sentence"])
def test_reading_targets_need_recording_coverage(events, event_type):
    selected = events.loc[events.type.isin(["Eeg", event_type])].copy()
    selected.loc[selected.type == event_type, "timeline"] = "unrecorded"
    assert classify(selected).family == "none"
    assert classify_all(selected) == []


@pytest.mark.parametrize("event_type", ["Text", "Sentence"])
def test_single_reading_route_remains_flat_and_default_light(events, event_type):
    selected = events.loc[events.type.isin(["Eeg", event_type])].copy()
    ordinary = select_data_config(selected, "SyntheticStudy")
    assert "tasks" not in ordinary
    assert ordinary["default_tier"] == "light"
    assert ordinary["tier"]["light"]["query"] == "subject_index < 3"
    assert "query" not in ordinary["tier"]["full"]
    multi = select_all_data_config(selected, "SyntheticStudy")
    assert "tasks" not in multi
    assert multi["tier"]["light"]["query"] == "subject in ['s1']"
    assert multi["cv"]["n_splits"] == 5
    assert multi["events_transforms"][0] == {
        "name": "QueryEvents",
        "query": "subject in ['s1']",
    }


def test_text_and_sentence_task_transforms_are_isolated(events):
    original = events.copy(deep=True)
    config = select_all_data_config(events, "SyntheticStudy")
    before = copy.deepcopy(config)
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    transformed = {}
    for name in ("sentence", "text", "action"):
        effective = _merge_task_config(validation, validation.tasks[name])
        transformed[name] = events.copy(deep=True)
        for step in _build_events_transforms(effective):
            transformed[name] = step.run(transformed[name])
    for name, source in (("text", "Text"), ("sentence", "Sentence")):
        target = transformed[name].loc[transformed[name].type == "Sentence"]
        expected = events.loc[events.type == source].copy()
        expected["type"] = "Sentence"
        pd.testing.assert_frame_equal(
            target.loc[:, expected.columns].reset_index(drop=True),
            expected.reset_index(drop=True),
        )
        assert (
            len(target) == 6
        )  # Same-onset source annotations never enter the other task.
        assert transformed[name].loc[
            transformed[name].type == "Eeg", "duration"
        ].tolist() == [100.0]
    assert set(transformed["action"].type) == {"Eeg", "Action", "Text", "Sentence"}
    pd.testing.assert_frame_equal(events, original)
    assert config == before


@pytest.mark.parametrize("event_type", ["Action", "Eeg", "Word"])
def test_sentence_route_rejects_unrelated_retyping(event_type):
    with pytest.raises(RouteError, match="Text or Sentence"):
        build_validation("SyntheticStudy", "eeg", "sentence", event_type=event_type)


@pytest.mark.parametrize("task", ["sentence", "text"])
@HuggingFaceMixin.no_snapshot_download()
def test_route_local_extractor_roundtrips_and_instantiates_without_download(task):
    config = build_validation_data_config("SyntheticStudy", "eeg", task)
    assert tomllib.loads(to_validation_toml("SyntheticStudy", "eeg", task)) == config
    assert "presets" not in defaults.event("sentence")
    extractor = ns.extractors.BaseExtractor.model_validate(config["extractor"])
    assert isinstance(extractor, HuggingFaceSentence)
    assert extractor.model_name == "google-bert/bert-base-multilingual-cased"
    assert extractor.event_types == "Sentence"
    assert extractor.token_aggregation == "mean"
    assert extractor.frequency == 0
    assert extractor.aggregation == "trigger"
    assert "contextualized" not in config["extractor"]
    assert "context" not in config["extractor"]


@pytest.mark.parametrize("tier", ["light", "full"])
def test_shared_reading_gpu_tier_keeps_cpu_tasks_off_gpu(events, tier):
    config = select_all_data_config(events, "SyntheticStudy")
    infra = {**config["tier"][tier]["infra"], "cluster": "slurm"}
    assert infra["gpus_per_node"] == 1
    for name in ("sentence", "text", "action"):
        task = config["tasks"][name]
        neuro, feature = copy.deepcopy(task["neuro"]), copy.deepcopy(task["extractor"])
        _inject_infra(neuro, infra)
        _inject_infra(feature, infra)
        assert neuro["infra"]["gpus_per_node"] == 0
        if name == "action":
            assert "infra" not in feature  # LabelEncoder has no worker infra.
        else:
            assert feature["infra"]["gpus_per_node"] == 1


@pytest.mark.parametrize("label", ["Sentence", "Text"])
def test_reading_index_labels_share_word_column(label):
    assert _normalize_task(label) == "Word"


@pytest.mark.parametrize("query", [None, "subject_index == 0", "subject_index == 1"])
def test_full_cohort_reader_discovers_late_reading_types(
    monkeypatch, tmp_path, events, query
):
    builds = []

    def build(name, study_folder, cache_path, query, infra):
        builds.append(query)
        return {"query": query}, study_folder

    def study(config):
        selected = events if config["query"] is None else events.query(config["query"])
        return SimpleNamespace(run=lambda: selected.copy())

    monkeypatch.setattr(runner, "canonical_study_name", lambda name: name)
    monkeypatch.setattr(runner, "_build_study_config", build)
    monkeypatch.setattr(runner.ns.Study, "model_validate", study)
    result = runner.route_study_config(
        "SyntheticStudy", study_folder=tmp_path, route_all=True, query=query
    )
    assert builds == [query]
    if query == "subject_index == 0":
        assert "tasks" not in result
        assert result["event_type"] == "Action"
    else:
        assert set(result["tasks"]) == {"action", "sentence", "text"}


@HuggingFaceMixin.no_snapshot_download()
def test_multilingual_static_vector_uses_each_whole_unit_and_only_text_tokens(
    monkeypatch,
):
    seen = []

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token = "[PAD]"
        model_max_length = 512

        def __call__(self, texts, **kwargs):
            seen.extend(texts)
            assert kwargs["return_special_tokens_mask"]
            assert kwargs["padding"] and kwargs["truncation"]
            return Batch(
                input_ids=torch.tensor([[100, 2, 4, 200, 300] for _ in texts]),
                attention_mask=torch.tensor([[1, 1, 1, 1, 0] for _ in texts]),
                special_tokens_mask=torch.tensor([[1, 0, 0, 1, 1] for _ in texts]),
            )

    class Output(dict):
        def __getattr__(self, key):
            return self[key]

    class Model(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            state = input_ids.float().unsqueeze(-1)
            return Output(hidden_states=(state, state))

    monkeypatch.setattr(
        HuggingFaceSentence, "processor", property(lambda self: Tokenizer())
    )
    monkeypatch.setattr(HuggingFaceSentence, "model", property(lambda self: Model()))
    extractor = ns.extractors.BaseExtractor.model_validate(
        {
            **defaults.event("sentence")["extractor"],
            "aggregation": "trigger",
            "device": "cpu",
            "infra": {"cluster": None},
        }
    )
    assert extractor.infra.folder is None
    for text in ("你好 世界", "bonjour le monde"):
        event = etypes.Sentence(text=text, start=1.0, duration=0.5, timeline="t0")
        result = extractor(event, start=0.8, duration=1.2, trigger=event)
        torch.testing.assert_close(result, torch.tensor([3.0]))
    assert seen == ["你好 世界", "bonjour le monde"]


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize(
    "modality", ["caption", "heard", "imagined", "spoken", "typed", "written"]
)
def test_nonreading_annotations_do_not_create_static_tasks(events, event_type, modality):
    selected = events.loc[events.type.isin(["Eeg", event_type])].copy()
    selected["modality"] = modality
    assert classify(selected).family == "none"
    assert classify_all(selected) == []
    config = select_all_data_config(selected, "SyntheticStudy")
    assert config["data_quality"]
    assert "extractor" not in config
    assert "gpus_per_node" not in config["tier"]["light"]["infra"]


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("modality", ["read", None, pd.NA, "absent"])
def test_read_or_unspecified_annotations_keep_the_reading_route(
    events, event_type, modality
):
    selected = events.loc[events.type.isin(["Eeg", event_type])].copy()
    if modality is not pd.NA and modality == "absent":
        pass  # Deliberately omit the entire optional column.
    else:
        selected["modality"] = modality
    original = selected.copy(deep=True)
    assert classify(selected).stimulus_type == event_type
    config = select_data_config(selected, "SyntheticStudy")
    assert config["tier"]["light"]["query"] == "subject_index < 3"
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    transformed = selected.copy()
    for step in _build_events_transforms(validation):
        transformed = step.run(transformed)
    assert len(transformed.loc[transformed.type == "Sentence"]) == 6
    pd.testing.assert_frame_equal(selected, original)


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
def test_mixed_reading_targets_filter_cohorts_folds_splits_and_emitted_events(
    events, event_type
):
    selected = events.loc[events.type.isin(["Eeg", "Action", event_type])].copy()
    selected["modality"] = "heard"
    targets = selected.index[selected.type == event_type]
    selected.loc[targets[:2], "modality"] = "read"
    selected["split"] = None
    selected.loc[targets[2:], "split"] = ["train", "train", "test", "test"]
    selected = pd.concat(
        [
            selected,
            pd.DataFrame(
                [
                    {
                        "subject": "s0",
                        "timeline": "t0",
                        "type": event_type,
                        "start": 12.0,
                        "duration": 0.5,
                        "text": "heard only subject",
                        "modality": "heard",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    original = selected.copy(deep=True)
    config = select_all_data_config(selected, "SyntheticStudy")
    assert set(config["tasks"]) == {event_type.lower(), "action"}
    task = config["tasks"][event_type.lower()]
    assert (
        task["cv"]["name"] == "Cv"
    )  # Heard transcript split labels cannot select PresetSplit.
    assert task["cv"]["n_splits"] == 2
    assert task["events_transforms"][0] == {
        "name": "QueryEvents",
        "query": "subject in ['s1']",
    }
    assert task["events_transforms"][1] == {"name": "FilterReadingEvents"}
    assert config["tasks"]["action"]["decoding"]["chance_level"] == 1 / 3
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    effective = _merge_task_config(validation, validation.tasks[event_type.lower()])
    transformed = selected.copy()
    for step in _build_events_transforms(effective):
        transformed = step.run(transformed)
    targets = transformed.loc[transformed.type == "Sentence"]
    assert targets.subject.tolist() == ["s1", "s1"]
    assert targets.modality.tolist() == ["read", "read"]
    assert (
        targets.text.tolist()
        == original.loc[
            (original.type == event_type) & original.modality.eq("read"), "text"
        ].tolist()
    )
    assert len(transformed.loc[transformed.type == "Action"]) == 6
    action = _merge_task_config(validation, validation.tasks["action"])
    action_events = selected.copy()
    for step in _build_events_transforms(action):
        action_events = step.run(action_events)
    assert len(action_events.loc[action_events.type == event_type]) == 7
    pd.testing.assert_frame_equal(selected, original)


def test_heard_sentence_does_not_suppress_read_text(events):
    selected = events.loc[events.type.isin(["Eeg", "Sentence", "Text"])].copy()
    selected["modality"] = "heard"
    selected.loc[selected.type == "Text", "modality"] = "read"
    assert classify(selected).stimulus_type == "Text"
    assert [route.stimulus_type for route in classify_all(selected)] == ["Text"]


def test_listening_transcripts_do_not_add_tasks_to_word_audio_routes(events):
    selected = events.loc[events.type != "Action"].copy()
    selected["modality"] = "heard"
    for event_type in ("Word", "Audio"):
        selected = pd.concat(
            [
                selected,
                pd.DataFrame(
                    [
                        {
                            "subject": "s1",
                            "timeline": "t1",
                            "type": event_type,
                            "start": 9.0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    assert classify(selected).stimulus_type == "Word"
    assert [route.stimulus_type for route in classify_all(selected)] == ["Word", "Audio"]


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("extra", ["none", "duplicate", "heard", "uncovered"])
def test_single_scoreable_reading_target_never_emits_cv(events, event_type, extra):
    selected = events.loc[
        (events.type == "Eeg") | ((events.type == event_type) & events.start.eq(1.0))
    ].copy()
    if extra != "none":
        second = selected.loc[selected.type == event_type].copy()
        if extra != "duplicate":
            second["start"] = 2.0
        if extra == "heard":
            second["modality"] = "heard"
        if extra == "uncovered":
            second["timeline"] = "unrecorded"
        selected = pd.concat([selected, second], ignore_index=True)
    assert classify(selected).family == "none"
    assert classify_all(selected) == []
    for config in (
        select_data_config(selected, "SyntheticStudy"),
        select_all_data_config(selected, "SyntheticStudy"),
    ):
        assert config["data_quality"]
        assert "cv" not in config and "extractor" not in config
        assert "gpus_per_node" not in config["tier"]["light"]["infra"]


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
def test_singletons_across_subjects_are_not_pooled_into_two_targets(events, event_type):
    selected = events.loc[
        (events.type == "Eeg") | ((events.type == event_type) & events.start.eq(1.0))
    ].copy()
    second = selected.loc[selected.type == event_type].copy()
    second["subject"], second["timeline"] = "s0", "t0"
    selected = pd.concat([selected, second], ignore_index=True)
    assert len(selected.loc[selected.type == event_type]) == 2
    assert classify(selected).family == "none"
    assert classify_all(selected) == []
    assert "cv" not in select_all_data_config(selected, "SyntheticStudy")


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("multi", [False, True])
def test_mixed_reading_eligibility_and_fold_cap_use_unique_targets(
    events, event_type, multi
):
    selected = events.loc[
        (events.type.isin(["Eeg", "Action"]))
        | ((events.type == event_type) & events.start.le(3.0))
    ].copy()
    duplicate = selected.loc[
        (selected.type == event_type) & selected.start.eq(1.0)
    ].copy()
    singleton = duplicate.copy()
    singleton["subject"], singleton["timeline"] = "s0", "t0"
    selected = pd.concat([selected, duplicate, singleton], ignore_index=True)
    original = selected.copy(deep=True)
    assert classify(selected).stimulus_type == event_type
    config = (select_all_data_config if multi else select_data_config)(
        selected, "SyntheticStudy"
    )
    if multi:
        task = config["tasks"][event_type.lower()]
        assert task["events_transforms"][0] == {
            "name": "QueryEvents",
            "query": "subject in ['s1']",
        }
        assert config["tasks"]["action"]["decoding"]["chance_level"] == 1 / 3
    else:
        task = config
        assert config["tier"]["light"]["query"] == "subject_index < 3"
        assert "query" not in config["tier"]["full"]
        assert not any(
            t["name"] == "QueryEvents" and "subject" in t["query"]
            for t in task["events_transforms"]
        )
    assert task["cv"]["n_splits"] == 3
    assert task["events_transforms"][-1] == {
        "name": "KeepUsableReadingSubjects",
        "device": "eeg",
        "event_type": "Sentence",
        "min_targets": 3,
    }
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    if multi:
        validation = _merge_task_config(validation, validation.tasks[event_type.lower()])
    transformed = selected.copy()
    for step in _build_events_transforms(validation):
        transformed = step.run(transformed)
    targets = transformed.loc[transformed.type == "Sentence"]
    assert targets.subject.tolist() == ["s1"] * 3
    assert targets.start.tolist() == [1.0, 2.0, 3.0]
    assert len(transformed.loc[transformed.type == "Action"]) == 6
    pd.testing.assert_frame_equal(selected, original)


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("sniff_count", [2, 5])
def test_runtime_reading_guard_handles_unseen_subjects_without_freezing_sniff(
    events, event_type, sniff_count
):
    sniff = events.loc[
        events.subject.eq("s1")
        & (
            (events.type == "Eeg")
            | ((events.type == event_type) & events.start.le(sniff_count))
        )
    ].copy()
    config = select_data_config(sniff, "SyntheticStudy")
    assert config["cv"]["n_splits"] == sniff_count
    assert config["tier"]["light"]["query"] == "subject_index < 3"
    assert "query" not in config["tier"]["full"]
    future = [sniff]
    for name, count in (("single", 1), ("two", 2), ("five", 5)):
        recording = sniff.loc[sniff.type == "Eeg"].copy()
        recording["subject"], recording["timeline"] = name, name
        targets = events.loc[(events.type == event_type) & events.start.le(count)].copy()
        targets["subject"], targets["timeline"] = name, name
        future.extend([recording, targets])
    future = pd.concat(future, ignore_index=True)
    original = future.copy(deep=True)
    validation = StudyValidation.model_validate(
        {k: v for k, v in config.items() if k != "study_name"}
    )
    transformed = future.copy()
    for step in _build_events_transforms(validation):
        transformed = step.run(transformed)
    expected = {"s1", "two", "five"} if sniff_count == 2 else {"s1", "five"}
    assert set(transformed.subject) == expected
    counts = transformed.loc[transformed.type == "Sentence"].groupby("subject").size()
    assert counts.min() >= config["cv"]["n_splits"]
    pd.testing.assert_frame_equal(future, original)


@pytest.mark.parametrize("event_type", ["Sentence", "Text"])
@pytest.mark.parametrize("count", [1, 2])
def test_reading_guard_without_subject_column(events, event_type, count):
    selected = (
        events.loc[
            events.subject.eq("s1")
            & (
                (events.type == "Eeg")
                | ((events.type == event_type) & events.start.le(count))
            )
        ]
        .drop(columns=["subject", "subject_index"])
        .copy()
    )
    assert (classify(selected).family == "embedding") == (count == 2)
    config = build_validation("SyntheticStudy", "eeg", event_type.lower(), n_splits=2)
    transformed = selected.copy()
    for step in _build_events_transforms(config):
        transformed = step.run(transformed)
    assert len(transformed.loc[transformed.type == "Sentence"]) == (
        2 if count == 2 else 0
    )
