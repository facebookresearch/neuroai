# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pandas as pd
import pytest

import neuralset as ns
from neuralreport import (
    builders,  # noqa: F401  registers the steps by name
    transforms,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("left_hand", "left hand"),
        ("NonTarget", "Non Target"),
        ("palmar-grasp", "palmar grasp"),
        ("rightHand", "right Hand"),
        ("a/b", "a b"),
        ("already normal", "already normal"),
        ("  spaced   out  ", "spaced out"),
    ],
)
def test_normalize_label(raw: str, expected: str) -> None:
    assert transforms.normalize_label(raw) == expected


def _ev(type_: str, start: float, duration: float = 0.5, **kwargs: object) -> dict:
    return dict(type=type_, start=start, duration=duration, timeline="tl", **kwargs)


_EEG = _ev("Eeg", 0.0, 10.0, filepath="x.fif")


def test_description_to_word() -> None:
    # categorical triggers with a free-text description: non-naturalistic decoding
    df = pd.DataFrame(
        [
            _EEG,
            _ev("Stimulus", 1.0, code=1, description="left_hand"),
            _ev("Stimulus", 3.0, code=2, description="right_hand"),
        ]
    )
    out = transforms.DescriptionToWord()(df)
    words = out[out.type == "Word"]
    assert set(words.text) == {"left hand", "right hand"}, "a normalized Word each"
    assert (words.language == "en").all()
    assert set(words.start) == {1.0, 3.0}, "co-located with their triggers"
    assert (out.type == "Stimulus").sum() == 2, "triggers kept"
    out = transforms.DescriptionToWord(keep_trigger=False)(df)
    assert (out.type == "Stimulus").sum() == 0
    assert (out.type == "Word").sum() == 2
    df = pd.DataFrame(
        [_EEG, _ev("Stimulus", 1.0, code=3, description="", state="rest_state")]
    )
    words = transforms.DescriptionToWord()(df).query("type == 'Word'")
    assert list(words.text) == ["rest state"], "an empty description falls to state"
    df = pd.DataFrame([_EEG, _ev("Action", 1.0, code=1, description="button_press")])
    out = transforms.DescriptionToWord(trigger_event="Action", normalize=False)(df)
    assert list(out.query("type == 'Word'").text) == ["button_press"], "not normalized"
    df = pd.DataFrame(
        [
            _ev("Word", 0.0, 0.3, text="hello", language="en"),
            _ev("Word", 1.0, 0.3, text="world", language="en"),
        ]
    )
    out = transforms.DescriptionToWord(trigger_event="Stimulus")(df)
    msg = "no trigger: events pass through, no synthetic Words"
    assert len(out) == len(df) and set(out.type) == {"Word"}, msg


@pytest.mark.parametrize(
    "config, cls, field",
    [
        ({"trigger_event": "Action"}, transforms.DescriptionToWord, "trigger_event"),
        ({"event_type": "Word"}, transforms.DropDuplicateOnsets, "event_type"),
    ],
)
def test_transforms_resolve_via_step_registry(
    config: dict[str, str], cls: type, field: str
) -> None:
    step = ns.Step.model_validate({"name": cls.__name__, **config})
    assert isinstance(step, cls)
    assert getattr(step, field) == config[field]


@pytest.mark.parametrize(
    "ignored", [-100, "-100", None, pd.NA, float("nan"), float("inf")]
)
def test_filter_categorical_events_preserves_other_rows_and_zero(ignored: object) -> None:
    events = pd.DataFrame(
        [_EEG, _ev("Action", 0.5, code="not numeric")]
        + [
            _ev("Stimulus", float(i + 1), code=c)
            for i, c in enumerate([False, True, "0", "1", ignored])
        ]
    )
    before = events.copy(deep=True)
    kept = transforms.FilterCategoricalEvents.filter(events, "Stimulus")
    pd.testing.assert_frame_equal(events, before)
    pd.testing.assert_frame_equal(
        kept.loc[kept.type != "Stimulus"], events.loc[events.type != "Stimulus"]
    )
    assert kept.loc[kept.type == "Stimulus", "code"].tolist() == [False, True, "0", "1"]


def test_filter_categorical_events_requires_code_only_for_triggers() -> None:
    recordings = pd.DataFrame([_EEG])
    pd.testing.assert_frame_equal(
        transforms.FilterCategoricalEvents.filter(recordings, "Stimulus"), recordings
    )
    missing = pd.DataFrame([_EEG, _ev("Stimulus", 1.0)])
    with pytest.raises(ValueError, match="Categorical triggers require a code column"):
        transforms.FilterCategoricalEvents.filter(missing, "Stimulus")


def test_drop_duplicate_onsets() -> None:
    df = pd.DataFrame(
        [
            _EEG,
            _ev("Word", 1.0, 0.3, text="a"),
            _ev("Word", 1.0, 0.3, text="b"),  # collides with "a"
            _ev("Word", 2.0, 0.3, text="c"),
        ]
    )
    out = transforms.DropDuplicateOnsets(event_type="Word")(df)
    words = out[out.type == "Word"]
    assert list(words.start) == [1.0, 2.0]
    assert list(words.text) == ["a", "c"], "the first of each onset is kept"
    msg = "no collision left for the Segmenter's (type, timeline, start) guard"
    assert not words.duplicated(subset=["type", "timeline", "start"]).any(), msg
    assert (out.type == "Eeg").sum() == 1, "non-trigger rows are untouched"
    df = df.iloc[[0, 1, 3]].reset_index(drop=True)
    msg = "no collision: events pass through"
    assert len(transforms.DropDuplicateOnsets(event_type="Word")(df)) == len(df), msg
    df = pd.DataFrame(
        [_ev("Audio", 1.0, 2.0), _ev("Audio", 1.0, 2.0), _ev("Word", 1.0, 0.3, text="a")]
    )
    out = transforms.DropDuplicateOnsets(event_type="Word")(df)
    assert (out.type == "Audio").sum() == 2, "only the selected type is touched"
    out = transforms.DropDuplicateOnsets(event_type="Audio")(df)
    assert (out.type == "Audio").sum() == 1
    assert (out.type == "Word").sum() == 1
