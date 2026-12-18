# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path
from types import SimpleNamespace

import exca
import mne
import numpy as np
import pandas as pd
import pytest
import torch
from exca.cachedict import CacheDict

import neuralset as ns
from neuralset.events import standardize_events

from . import transforms
from .data import CHANNEL_FEATURES
from .extractors import TriggerChannelIeeg
from .main import Data


@pytest.fixture
def events():
    return standardize_events(
        pd.DataFrame(
            [
                dict(
                    type="Eeg",
                    start=0.0,
                    duration=60.0,
                    subject="1",
                    frequency=100.0,
                    filepath=":.fif",
                    study="Test2025",
                    timeline="blu",
                ),
                dict(type="Word", start=42.0, duration=1, text="table", timeline="blu"),
                dict(type="Phoneme", start=42.0, duration=1, text="t", timeline="blu"),
                dict(
                    type="Eeg",
                    start=43.0,
                    duration=2.0,
                    subject="1",
                    frequency=100.0,
                    filepath=":.fif",
                    study="Test2025",
                    timeline="blublu",
                ),
                dict(type="Phoneme", start=43.0, duration=1, text="t", timeline="blublu"),
                dict(type="Phoneme", start=44.0, duration=1, text="u", timeline="blublu"),
                dict(
                    type="Eeg",
                    start=44.5,
                    duration=10.0,
                    subject="1",
                    frequency=100.0,
                    filepath=":.fif",
                    study="Test2025",
                    timeline="blublublu",
                ),
                dict(
                    type="Phoneme",
                    start=45.0,
                    duration=1,
                    text="v",
                    timeline="blublublu",
                ),
            ]
        )
    )


@pytest.fixture
def text_events():
    return pd.DataFrame(
        [
            dict(
                type="Word",
                text="Hello!!",
                start=1.0,
                duration=-0.5,
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Word",
                text="Hi!!",
                start=1.1,
                duration=0.5,
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Word",
                text="This is... fine.",
                start=5.0,
                duration=1.0,
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Eeg",
                text=None,
                start=0.0,
                duration=60.0,
                filepath="test.fif",
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Audio",
                text="BEEP",
                start=0.5,
                duration=0.3,
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Word",
                text=" ",
                start=10.0,
                duration=0.6,
                study="Test2025",
                timeline="blu",
            ),
            dict(
                type="Word",
                text="not_valid",
                start=12.0,
                duration=-1.0,
                study="Test2025",
                timeline="blu",
            ),
        ]
    )


@pytest.fixture
def sentence_events():
    return standardize_events(
        pd.DataFrame(
            [
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=5.0,
                    study="Test2025",
                    text="The quick brown fox jumps over the lazy dog",
                    timeline="blu",
                ),
                dict(
                    type="Word",
                    start=0.0,
                    duration=1.0,
                    study="Test2025",
                    text="quick",
                    timeline="blu",
                ),
                dict(
                    type="Word",
                    start=1.0,
                    duration=1.0,
                    study="Test2025",
                    text="brown",
                    timeline="blu",
                ),
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=10.0,
                    study="Test2025",
                    text="The quick brown fox jumps over the lazy dog",
                    timeline="blu",
                ),
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=15.0,
                    study="Test2025",
                    text="The birch canoe slid on the smooth planks",
                    timeline="blu",
                ),
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=20.0,
                    study="Test2025",
                    text="The birch canoe slid on the smooth planks",
                    timeline="blu",
                ),
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=25.0,
                    study="Test2025",
                    text="Glue the sheet to the dark blue background",
                    timeline="blu",
                ),
                dict(
                    type="Sentence",
                    start=0.0,
                    duration=30.0,
                    study="Test2025",
                    text="Glue the sheet to the dark blue background",
                    timeline="blu",
                ),
            ]
        )
    )


@pytest.fixture
def sleep_events():
    return standardize_events(
        pd.DataFrame(
            [
                dict(
                    type="SleepStage",
                    start=0.0,
                    duration=3600.0,
                    stage="W",
                    timeline="blu",
                ),
                dict(
                    type="SleepStage",
                    start=3600.0,
                    duration=30.0,
                    stage="N1",
                    timeline="blu",
                ),
                dict(
                    type="SleepStage",
                    start=3630.0,
                    duration=30.0,
                    stage="W",
                    timeline="blu",
                ),
                dict(
                    type="SleepStage",
                    start=3660.0,
                    duration=30.0,
                    stage="R",
                    timeline="blu",
                ),
                dict(
                    type="SleepStage",
                    start=3690.0,
                    duration=3600.0,
                    stage="W",
                    timeline="blu",
                ),
            ]
        )
    )


@pytest.fixture
def sleep_onset_events():
    rows: list[dict[str, tp.Any]] = []
    # N2 onset at 60 s, recording over [0, 120]
    rows.append(
        dict(
            type="Eeg",
            start=0.0,
            duration=120.0,
            subject="1",
            frequency=100.0,
            filepath=":.fif",
            study="Test2025",
            timeline="tl_n2",
        )
    )
    for k, stage in enumerate(["W", "N1", "N2", "N2"]):
        rows.append(
            dict(
                type="SleepStage",
                start=30.0 * k,
                duration=30.0,
                stage=stage,
                timeline="tl_n2",
            )
        )
    # no N2 (W and R only), recording over [0, 90]
    rows.append(
        dict(
            type="Eeg",
            start=0.0,
            duration=90.0,
            subject="2",
            frequency=100.0,
            filepath=":.fif",
            study="Test2025",
            timeline="tl_no_n2",
        )
    )
    for k, stage in enumerate(["W", "W", "R"]):
        rows.append(
            dict(
                type="SleepStage",
                start=30.0 * k,
                duration=30.0,
                stage=stage,
                timeline="tl_no_n2",
            )
        )
    return standardize_events(pd.DataFrame(rows))


@pytest.fixture
def eeg_events(tmp_path):
    return ns.Study(
        name="Test2023Meg",
        path=tmp_path / "data",
        query="timeline_index<3",
    ).run()


def test_predefined_train_test_split(events):
    transform = transforms.PredefinedSplit(
        event_type="Phoneme",
        test_split_query="(type == 'Phoneme') & (text == 't')",
        col_name="split",
        valid_split_by="timeline",
        valid_split_ratio=0.5,
        valid_random_state=33,
    )
    new_events = transform(events.assign(split="existing"))
    assert len(new_events) == len(events)
    phonemes = new_events[new_events.type == "Phoneme"]
    assert phonemes.loc[phonemes.split == "test", "text"].tolist() == ["t", "t"]
    assert phonemes.loc[phonemes.split == "val", "timeline"].tolist() == ["blublublu"]
    assert set(phonemes.split) == {"train", "val", "test"}
    others = new_events[new_events.type != "Phoneme"]
    assert (others.split == "existing").all(), "only event_type is split"


def test_predefined_split_valid_query_overrides_the_random_draw(events):
    transform = transforms.PredefinedSplit(
        event_type="Phoneme",
        test_split_query="text == 't'",
        valid_split_query="timeline == 'blublublu'",
    )
    new_events = transform(events)
    phonemes = new_events[new_events.type == "Phoneme"]
    assert (phonemes.loc[phonemes.split == "test", "text"] == "t").all()
    held = phonemes[phonemes.text != "t"]
    assert (held.split == "val").eq(held.timeline == "blublublu").all()
    with pytest.raises(ValueError, match="selects no training events"):
        transforms.PredefinedSplit(
            test_split_query="text == 't'", valid_split_query="text == 't'"
        )(events)


@pytest.fixture
def chronological_events():
    """Two timelines of 100 Word events at 1 Hz, plus one spanning Ieeg row, shuffled
    against splits reading the row order rather than ``start``."""
    rows = []
    for timeline in ("tl_a", "tl_b"):
        rows.append(
            dict(
                type="Ieeg",
                start=0.0,
                duration=100.0,
                frequency=100.0,
                filepath=":.fif",
                subject=timeline,
                timeline=timeline,
            )
        )
        rows += [
            dict(
                type="Word",
                start=float(i),
                duration=0.3,
                text=f"w{i}",
                timeline=timeline,
            )
            for i in range(100)
        ]
    events = pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)
    return standardize_events(events)


@pytest.mark.parametrize("fold,train_after", [(0, 0), (2, 40)])
def test_chronological_split_layout(chronological_events, fold, train_after):
    new_events = transforms.ChronologicalSplit(fold=fold)(chronological_events)
    held_out = ["val"] * 5 + ["test"] * 10 + ["val"] * 5
    expected = ["train"] * (80 - train_after) + held_out + ["train"] * train_after
    words = new_events[new_events.type == "Word"]
    for _, group in words.groupby("timeline"):
        assert list(group.sort_values("start").split) == expected


def test_chronological_split_rejections(chronological_events):
    with pytest.raises(ValueError, match="too few to cut"):
        transforms.ChronologicalSplit()(
            chronological_events[chronological_events.start < 5.0]
        )
    words = chronological_events.type == "Word"
    silent = words & chronological_events.start.between(38.0, 62.0)
    chronological_events["code"] = None
    chronological_events.loc[words, "code"] = "speech"
    chronological_events.loc[silent, "code"] = "pause"
    # fold 2 holds out 40-60%, inside the pause
    with pytest.raises(
        ValueError, match=r"fold 2's held-out window lacks code \['speech'\]"
    ):
        transforms.ChronologicalSplit(fold=2, stratify_by="code")(chronological_events)


def test_chronological_split_val_only_per_block(chronological_events):
    # labels in two blocks of 50 per timeline; tl_b already held out as test
    words = chronological_events.type == "Word"
    chronological_events.loc[words, "code"] = chronological_events.start[words] // 50
    events = transforms.PredefinedSplit(
        event_type="Word", test_split_query="timeline == 'tl_b'", valid_split_by=None
    )(chronological_events)
    new_events = transforms.ChronologicalSplit(
        group_by=["timeline", "code"],
        query="split == 'train'",
        valid_split_ratio=0.2,
        test_split_ratio=0.0,
        stratify_by="code",
    )(events)
    words = new_events[new_events.type == "Word"]
    assert (words.loc[words.timeline == "tl_b", "split"] == "test").all()
    for _, block in words[words.timeline == "tl_a"].groupby("code"):
        assert list(block.sort_values("start").split) == ["train"] * 40 + ["val"] * 10


@pytest.fixture
def colliding_events():
    """Two timelines whose ``gonna`` is two Word rows on one onset, as are two
    Phonemes."""
    rows = []
    for timeline in ("tl_a", "tl_b"):
        rows += [
            dict(
                type="Ieeg",
                start=0.0,
                duration=10.0,
                frequency=100.0,
                filepath=":.fif",
                subject=timeline,
                timeline=timeline,
            ),
            dict(type="Word", start=1.0, duration=0.3, text="gon", timeline=timeline),
            dict(type="Word", start=1.0, duration=0.3, text="na", timeline=timeline),
            dict(type="Word", start=2.0, duration=0.3, text="go", timeline=timeline),
            dict(type="Phoneme", start=1.0, duration=0.1, text="g", timeline=timeline),
            dict(type="Phoneme", start=1.0, duration=0.1, text="ah", timeline=timeline),
        ]
    return standardize_events(pd.DataFrame(rows))


def test_split_timelines_by_event_gives_each_collision_its_own_recording(
    colliding_events,
):
    new_events = transforms.SplitTimelinesByEvent(event_types="Word")(colliding_events)

    words = new_events[new_events.type == "Word"]
    assert len(words) == 6 and words.timeline.is_unique
    for timeline, group in new_events.groupby("timeline"):
        assert sorted(group.type) == ["Ieeg", "Phoneme", "Phoneme", "Word"], timeline
        origin = timeline.rsplit(":", 1)[0]
        assert (group.subject.dropna() == origin).all()


def test_center_windows_centres_the_event_and_keeps_the_recording_s_edges():
    rows = [
        dict(type="Ieeg", start=0.0, duration=10.0, frequency=100.0, filepath=":.fif"),
        dict(type="Word", start=4.0, duration=2.0, text="middle"),
        dict(type="Word", start=0.0, duration=0.1, text="first"),
        dict(type="Word", start=9.9, duration=0.5, text="overrun"),
    ]
    events = standardize_events(pd.DataFrame(rows).assign(timeline="tl", subject="s"))

    new_events = transforms.CenterWindows(
        event_types="Word", duration=0.57, within="Ieeg"
    )(events)

    words = new_events[new_events.type == "Word"].set_index("text")
    assert (words.duration == 0.57).all()
    assert words.start["middle"] == pytest.approx(5.0 - 0.285)
    assert words.start["first"] == 0.0
    assert words.start["overrun"] == pytest.approx(10.0 - 0.57)
    ieeg = new_events[new_events.type == "Ieeg"].iloc[0]
    assert (ieeg.start, ieeg.duration) == (0.0, 10.0)


def test_crop_sleep_recordings(sleep_events):
    max_wake_duration_min = 30.0
    transform = transforms.CropSleepRecordings(
        max_wake_duration_min=max_wake_duration_min
    )
    new_events = transform(sleep_events)

    assert new_events.iloc[0].duration == max_wake_duration_min * 60.0
    assert new_events.iloc[-1].duration == max_wake_duration_min * 60.0


def test_add_sleep_onset_targets(sleep_onset_events):
    def markers(**kwargs: tp.Any) -> pd.DataFrame:
        out = transforms.AddSleepOnsetTargets(**kwargs)(sleep_onset_events)
        return out[out.type == "SleepOnsetMarker"].reset_index(drop=True)

    marker = markers()
    assert marker.timeline.tolist() == ["tl_n2"], "no marker without N2"
    span = marker.loc[0, ["start", "duration", "stop", "n2_onset"]].tolist()
    assert span == pytest.approx([0.0, 60.0, 60.0, 60.0])
    assert (marker.loc[0, "subject"], marker.loc[0, "study"]) == ("1", "Test2025")
    capped = markers(max_pre_n2_s=20.0)
    span = capped.loc[0, ["start", "duration", "stop", "n2_onset"]].tolist()
    assert span == pytest.approx([40.0, 20.0, 60.0, 60.0])
    pd.testing.assert_frame_equal(markers(max_pre_n2_s=10_000.0), marker)
    out = transforms.AddSleepOnsetTargets(max_pre_n2_s=0.0)(sleep_onset_events)
    pd.testing.assert_frame_equal(
        out, sleep_onset_events, obj="an empty pre-onset window"
    )


def test_add_sleep_onset_targets_random_start(sleep_onset_events):
    transform = transforms.AddSleepOnsetTargets(
        random_start_splits=("test",), min_pre_n2_s=5.0
    )
    with pytest.raises(ValueError, match="after the split step"):
        transform(sleep_onset_events)
    events = pd.concat(
        [
            sleep_onset_events.assign(split="train"),
            sleep_onset_events.assign(
                split="test", timeline=sleep_onset_events.timeline + "_test"
            ),
        ],
        ignore_index=True,
    )
    markers = transform(events).query("type == 'SleepOnsetMarker'").set_index("timeline")
    assert markers.split.to_dict() == {"tl_n2": "train", "tl_n2_test": "test"}
    assert markers.loc["tl_n2", "start"] == 0.0
    assert 0.0 < markers.loc["tl_n2_test", "start"] <= 55.0
    assert markers.loc["tl_n2_test", "stop"] == 60.0
    reversed_markers = (
        transform(events.iloc[::-1])
        .query("type == 'SleepOnsetMarker'")
        .set_index("timeline")
    )
    assert (
        reversed_markers.loc["tl_n2_test", "start"] == markers.loc["tl_n2_test", "start"]
    ), "random starts must not depend on row order"


@pytest.mark.parametrize("max_duration_s", [None, 10.0, 110.0])
def test_crop_timelines(eeg_events, max_duration_s: float | None):
    start_offset_s = 10.0
    transform = transforms.CropTimelines(
        event_type="Meg",
        start_offset_s=start_offset_s,
        max_duration_s=max_duration_s,
    )
    new_events = transform(eeg_events)
    assert new_events.shape == eeg_events.shape
    meg = new_events[new_events.type == "Meg"]
    assert (meg.start == start_offset_s).all()
    # the file read does not move (documented): changing it would change the data
    # behind existing results without changing their uids
    if "offset" in eeg_events.columns:
        orig = eeg_events[eeg_events.type == "Meg"]
        assert meg.offset.fillna(0).tolist() == orig.offset.fillna(0).tolist()
    if max_duration_s is not None:
        assert (meg.duration <= max_duration_s).all()
    for offset in (100.0, 200.0):
        with pytest.raises(ValueError, match="non-positive duration"):
            transforms.CropTimelines(event_type="Meg", start_offset_s=offset)(eeg_events)


def test_text_preprocessor(text_events):
    transform = transforms.TextPreprocessor(neuro_event_type="Eeg")
    output = transform(text_events)

    assert all(output["duration"] >= 0)
    assert set(output["type"]) == {"Word", "Eeg", "Audio"}
    assert not output["text"].isin(["", " "]).any()
    assert output.loc[output.type == "Word", "text"].str.islower().all()


@pytest.mark.parametrize(
    "use_sklearn_split,valid_random_state,test_random_state",
    [(False, 33, 33), (True, 11, 31)],
)
def test_similarity_split_sentence(
    sentence_events,
    use_sklearn_split: bool,
    valid_random_state: int,
    test_random_state: int,
) -> None:
    transform = transforms.SimilaritySplit(
        stim_event_type="Sentence",
        valid_split_ratio=0.33,
        test_split_ratio=0.33,
        valid_random_state=valid_random_state,
        test_random_state=test_random_state,
        threshold=0.2,
        use_sklearn_split=use_sklearn_split,
    )
    output = transform(sentence_events)
    if use_sklearn_split:
        assert set(output["split"].dropna()) == {"train", "val", "test"}
    else:
        splits = set(output["split"])
        assert splits == {"train", "val", "test", ""}, "the other events keep ''"
    assert (output[output.type == "Sentence"].groupby("split").text.nunique() == 1).all()


def test_similarity_split_cluster_cache(sentence_events, tmp_path: Path) -> None:
    kwargs: dict[str, tp.Any] = dict(
        stim_event_type="Sentence",
        valid_split_ratio=0.33,
        test_split_ratio=0.33,
        threshold=0.2,
        use_sklearn_split=True,
    )
    plain = transforms.SimilaritySplit(**kwargs)
    cached = transforms.SimilaritySplit(**kwargs, cluster_cache=str(tmp_path))
    uid = lambda s: exca.ConfDict.from_model(s, uid=True, exclude_defaults=True).to_uid()
    assert uid(cached) == uid(plain), "the cache folder must keep the uid"
    split = cached(sentence_events.copy())["split"]
    assert split.equals(plain(sentence_events.copy())["split"]), "same split, cached"
    stored: CacheDict[tp.Any] = CacheDict(folder=tmp_path / "SimilaritySplit")
    assert len(list(stored.keys())) == 1, "the clusters must be stored"


def test_similarity_split_keystrokes(sentence_events) -> None:
    # Levy2026Noninvasive: each keystroke takes its sentence's split
    sentences = sentence_events.loc[sentence_events.type == "Sentence", "text"].tolist()
    keys = pd.DataFrame(
        [
            dict(
                type="Keystroke",
                start=float(i),
                duration=0.1,
                timeline="tl",
                sentence=text,
            )
            for i, text in enumerate(sentences * 2)
        ]
    )
    transform = transforms.SimilaritySplit(
        stim_event_type="Keystroke",
        valid_split_ratio=0.33,
        test_split_ratio=0.33,
        threshold=0.2,
        use_sklearn_split=True,
    )
    output = transform(keys)
    assert set(output["split"]) == {"train", "val", "test"}
    assert (output.groupby("sentence").split.nunique() == 1).all()


def test_add_onset_events():
    eeg = dict(type="Eeg", start=0.0, duration=60.0, frequency=100.0, filepath=":.fif")
    labels = [
        ("Artifact", 10.0, 2.0, "eyem"),
        ("Artifact", 10.0, 5.0, "artf"),
        ("Seizure", 10.0, 3.0, "seiz"),
        ("Artifact", 20.0, 1.0, "artf"),
    ]
    rows = [eeg] + [
        dict(type=t, start=s, duration=d, state=state) for t, s, d, state in labels
    ]
    events = standardize_events(
        pd.DataFrame(rows).assign(subject="1", timeline="tl", split="train")
    )

    output = transforms.AddOnsetEvents(event_types=["Artifact", "Seizure"])(events)

    onsets = output[output.type == "Event"].sort_values("start")
    assert list(zip(onsets.start, onsets.duration)) == [(10.0, 5.0), (20.0, 1.0)]
    assert (onsets.split == "train").all()
    assert len(output) == len(events) + 2


def test_offset_events(events):
    transform = transforms.OffsetEvents(
        query="type == 'Phoneme'",
        start_offset=-2.0,
        end_offset=1.0,
    )
    output = transform(events)

    actual = output[["type", "timeline", "start", "duration"]].sort_values(
        ["timeline", "start"], ignore_index=True
    )
    expected_starts = [0.0, 40.0, 42.0, 43.0, 43.0, 43.0, 44.5, 44.5]
    expected_durations = [60.0, 4.0, 1.0, 2.0, 2.0, 2.0, 10.0, 2.5]
    assert list(actual.start) == expected_starts
    assert list(actual.duration) == expected_durations
    shrink = transforms.OffsetEvents(
        query="type == 'Phoneme'", start_offset=10.0, end_offset=-10.0
    )
    with pytest.raises(ValueError, match="negative or zero duration"):
        shrink(events)


@pytest.fixture
def split_events_with_labels():
    n_train, n_val, n_test = 40, 10, 10
    n = n_train + n_val + n_test
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    return standardize_events(
        pd.DataFrame(
            {
                "type": ["Stimulus"] * n,
                "start": [float(i) for i in range(n)],
                "duration": [1.0] * n,
                "split": splits,
                "subject": [f"S{i % 5}" for i in range(n)],
                "timeline": [f"tl_{i % 5}" for i in range(n)],
                "code": [str(i % 4) for i in range(n)],
            }
        )
    )


def test_subsample_train_val(split_events_with_labels):
    events = split_events_with_labels
    kept = transforms.SubsampleTrainVal(fraction=0.2, stratify_by="code")(events)
    train = kept[kept.split == "train"]
    assert train.code.value_counts().tolist() == [2] * 4, "not stratified"
    assert (kept.split == "unused").sum() == 32
    assert kept[events.split != "train"].equals(events[events.split != "train"]), (
        "a validation split under min_val_units is not kept whole"
    )
    # a label missing on the triggers falls back to an unstratified draw
    unlabelled = events.assign(code=None)
    kept = transforms.SubsampleTrainVal(fraction=0.2, stratify_by="code")(unlabelled)
    assert (kept.split == "train").sum() == 8
    kept = transforms.SubsampleTrainVal(fraction=0.4, split_by="subject")(events)
    assert kept.loc[kept.split == "train", "subject"].nunique() == 2
    # validation loses the same fraction, down to min_val_units; test is untouched
    kept = transforms.SubsampleTrainVal(fraction=0.2, min_val_units=3)(events)
    assert kept.split.value_counts().to_dict() == {
        "unused": 39,
        "test": 10,
        "train": 8,
        "val": 3,
    }
    kept = transforms.SubsampleTrainVal(fraction=0.5, min_val_units=1)(events)
    assert (kept.split == "val").sum() == 5
    events = pd.concat([events, events.assign(type="Word")], ignore_index=True)
    kept = transforms.SubsampleTrainVal(fraction=0.25)(events)
    train = kept[kept.split == "train"]
    assert train.type.value_counts().to_dict() == {"Stimulus": 10, "Word": 10}


def test_noise_injection_is_frozen_per_sample() -> None:
    x = torch.randn(4, 3, 50, generator=torch.Generator().manual_seed(0))
    noise = transforms.NoiseInjection(target_snr_db=0.0)
    out = noise.run({"": x})[""]
    torch.testing.assert_close(noise.run({"": list(x)})[""], out)
    msg = "the noise depends on the batch"
    torch.testing.assert_close(noise.run({"": x[[2, 0]]})[""], out[[2, 0]], msg=msg)
    other = transforms.NoiseInjection(target_snr_db=0.0, seed=1).run({"": x})[""]
    assert not torch.allclose(out - x, other - x)
    fresh = transforms.NoiseInjection(target_snr_db=0.0, seed=None)
    assert not torch.allclose(fresh.run({"": x})[""], fresh.run({"": x})[""])
    snr = 10 * torch.log10(x.pow(2).mean() / (out - x).pow(2).mean())
    assert abs(snr.item()) < 0.5


def test_noise_injection_skips_silent_channels() -> None:
    x = torch.randn(4, 3, 500)
    padded = torch.cat([x, torch.zeros(4, 2, 500)], dim=1)  # e.g. per-recording padding
    out = transforms.NoiseInjection(target_snr_db=6.0).run({"": padded})[""]
    assert (out[:, 3:] == 0).all(), "padding got noise"
    diff = out[:, :3] - x
    snr = 10 * torch.log10(x.pow(2).mean() / diff.pow(2).mean())
    assert abs(snr.item() - 6.0) < 0.3, "padding diluted the noise level"


def test_noise_injection_keeps_non_finite_values() -> None:
    x = torch.randn(4, 3, 500)
    x[:, 1, :100] = torch.nan  # e.g. the background of a flat map
    out = transforms.NoiseInjection(target_snr_db=6.0).run({"": x})[""]
    finite = torch.isfinite(x)
    assert torch.equal(torch.isfinite(out), finite), "NaN kept, nothing else"
    diff = (out - x)[finite]
    snr = 10 * torch.log10(x[finite].pow(2).mean() / diff.pow(2).mean())
    assert abs(snr.item() - 6.0) < 0.3


def test_noise_injection_rescale_keeps_the_amplitude() -> None:
    x = torch.randn(4, 3, 500, generator=torch.Generator().manual_seed(0))
    x[:, 1, :100] = torch.nan  # e.g. the background of a flat map
    padded = torch.cat([x, torch.zeros(4, 2, 500)], dim=1)  # e.g. per-recording padding
    plain = transforms.NoiseInjection(target_snr_db=-18.0).run({"": padded})[""]
    noise = transforms.NoiseInjection(target_snr_db=-18.0, rescale=True)
    out = noise.run({"": padded})[""]
    finite = torch.isfinite(padded)
    assert torch.equal(torch.isfinite(out), finite)
    assert (out[:, 3:] == 0).all(), "padding stays silent"
    for i in range(len(x)):
        clean, noisy, scaled = (t[i][finite[i]] for t in (padded, plain, out))
        n = finite[i, :3].sum()
        assert noisy.pow(2).sum() / n > 50 * clean.pow(2).sum() / n, "x8 at -18 dB"
        torch.testing.assert_close(scaled.pow(2).sum(), clean.pow(2).sum())
        ratio = scaled[noisy != 0] / noisy[noisy != 0]
        assert ratio.std() < 1e-5 * ratio.mean(), "the noisy sample, scaled"


def test_noise_injection_band_keeps_the_density() -> None:
    def in_band(x: torch.Tensor, rate: float, band: float) -> torch.Tensor:
        spectrum = torch.fft.rfft(x, dim=-1)
        freqs = torch.fft.rfftfreq(x.shape[-1], d=1 / rate)
        return torch.fft.irfft(spectrum * (freqs <= band), n=x.shape[-1], dim=-1)

    for rate in (120.0, 200.0, 512.0):  # the same 10 s at each rate
        t = torch.arange(int(10 * rate)) / rate
        x = torch.sin(2 * torch.pi * 7 * t).expand(8, 3, -1).contiguous()
        noise = transforms.NoiseInjection(target_snr_db=0.0, band=60.0, frequency=rate)
        diff = noise.run({"": x})[""] - x
        ratio = in_band(diff, rate, 60.0).pow(2).mean() / x.pow(2).mean()
        assert abs(10 * torch.log10(ratio).item()) < 0.3, rate  # 0 dB in [0, 60] Hz
        total = diff.pow(2).mean() / x.pow(2).mean()
        assert total.item() == pytest.approx(rate / 2 / 60.0, rel=0.05), rate
    x = torch.randn(4, 3, 200)
    plain = transforms.NoiseInjection(target_snr_db=6.0)
    above = transforms.NoiseInjection(target_snr_db=6.0, band=80.0, frequency=120.0)
    torch.testing.assert_close(
        above.run({"": x})[""], plain.run({"": x})[""], msg="band above Nyquist"
    )


def _sites(locs: tp.Any, n: int, projection: str = "azimuthal") -> list[int]:
    locs = np.asarray(locs, dtype=np.float64)
    return list(transforms._uniform_sites(locs.tobytes(), locs.shape[1], n, projection))


def test_uniform_sites_keep_whole_sites() -> None:
    # a Neuromag-like triplet per site, plus a sensor without a position
    sites = np.array(
        [[0.05, 0, 0.05], [-0.05, 0, 0.05], [0, 0.05, 0.05], [0, -0.05, 0.05]]
    )
    locs = np.concatenate([np.repeat(sites, 3, axis=0), np.full((1, 3), np.nan)])
    kept = _sites(locs, 2)
    assert len(kept) == 6 and len({i // 3 for i in kept}) == 2, "whole triplets"
    assert _sites(locs, 99) == list(range(12)), "all positioned sensors"
    with pytest.raises(ValueError, match="No channel position"):
        _sites(np.full((3, 3), np.nan), 2)


def _head(n_rings: int = 8, n_azimuths: int = 12) -> np.ndarray:
    """Rings of sensors on a unit sphere, from near the top to below the equator."""
    polar, azimuth = np.meshgrid(
        np.linspace(0.2, 1.6, n_rings),
        np.linspace(0, 2 * np.pi, n_azimuths, endpoint=False),
    )
    xyz = [
        np.sin(polar) * np.cos(azimuth),
        np.sin(polar) * np.sin(azimuth),
        np.cos(polar),
    ]
    return np.stack(xyz, axis=-1).reshape(-1, 3)


def _covering_radius(locs: np.ndarray, kept: tp.Any) -> float:
    """Largest distance from a sensor to its nearest kept sensor."""
    return float(np.linalg.norm(locs[:, None] - locs[kept][None], axis=-1).min(1).max())


@pytest.mark.parametrize("projection", ["azimuthal", "3d"])
def test_uniform_sites_cover_the_head(projection: str) -> None:
    locs = _head()
    rng = np.random.default_rng(0)
    random = [_covering_radius(locs, rng.choice(len(locs), 8, False)) for _ in range(100)]
    kept = _sites(locs, 8, projection)
    assert _covering_radius(locs, kept) < 0.8 * np.mean(random)


def test_uniform_sites_azimuthal_ignores_the_scale_and_origin() -> None:
    # e.g. normalized positions: the projection is about the fitted sphere's center
    rng = np.random.default_rng(0)
    polar, azimuth = rng.uniform(0.2, 1.6, 60), rng.uniform(0, 2 * np.pi, 60)
    locs = np.stack(
        [np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)],
        axis=1,
    )
    assert _sites(0.1 * locs + 0.3, 8) == _sites(locs, 8)


def test_uniform_sites_azimuthal_ring() -> None:
    # on the projection, 4 sites sit on one ring, 90 degrees apart, where 3D
    # k-means spends a site on the top of the head
    kept = _head()[_sites(_head(), 4)]
    np.testing.assert_allclose(kept[:, 2], kept[0, 2])
    azimuths = np.sort(np.degrees(np.arctan2(kept[:, 1], kept[:, 0])))
    np.testing.assert_allclose(np.diff(azimuths), 90.0, atol=1e-6)


def test_channel_subset_is_applied_by_the_dataset_only() -> None:
    assert set(transforms.CHANNEL_FIELDS) == {
        "neuro",
        "channel_positions",
        *CHANNEL_FEATURES,
    }
    with pytest.raises(RuntimeError, match="with_channel_subset"):
        transforms.ChannelSubset(n=4).run({"": [torch.zeros(3, 3)]})
    head = torch.tensor(_head(), dtype=torch.float32)
    invalid = ns.extractors.ChannelPositions.INVALID_VALUE
    padded = torch.cat([head, torch.full((2, 3), invalid)])
    assert transforms.ChannelSubset(n=4).pick(padded) == _sites(_head(), 4)


def test_channel_subset_rejects_trigger_channel_extractors() -> None:
    positions = ns.extractors.ChannelPositions(
        batch_transform=transforms.ChannelSubset(n=2)
    )
    neuro = TriggerChannelIeeg(channel_order="per_recording")
    dataset = SimpleNamespace(extractors={"neuro": neuro, "channel_positions": positions})
    with pytest.raises(ValueError, match="one channel per segment"):
        transforms.with_channel_subset(dataset)  # type: ignore[arg-type]


@pytest.mark.parametrize("channel_order", ["per_recording", "unique"])
def test_channel_subset_per_implant(
    tmp_path: Path, channel_order: tp.Literal["unique", "per_recording"]
) -> None:
    rng = np.random.default_rng(0)
    raws, locs = {}, {}
    for prefix in ("LA", "RH"):
        names = [f"{prefix}{i}" for i in range(10)]
        info = mne.create_info(names, 100.0, "seeg")
        for ch in info["chs"]:
            ch["loc"][:3] = rng.uniform(-0.05, 0.05, 3)
        locs[prefix] = np.array([ch["loc"][:3] for ch in info["chs"]])
        signal = rng.normal(size=(10, 500))
        signal[0] = 0.0  # e.g. a reference contact, never kept
        raws[prefix] = mne.io.RawArray(signal, info)
    neuro = ns.extractors.IeegExtractor(
        frequency=100.0, baseline=None, channel_order=channel_order
    )
    dataset = _subset_dataset(
        _recording_events(tmp_path, "Ieeg", raws),
        neuro,
        normalize=None,
        batch_transform=transforms.ChannelSubset(n=3, projection="3d"),
    )
    if channel_order == "unique":  # no contact is shared by the two implants
        with pytest.raises(ValueError, match="per_recording"):
            transforms.with_channel_subset(dataset)
        return
    subset = transforms.with_channel_subset(dataset)
    assert isinstance(subset, transforms.ChannelSubsetDataset)
    assert (subset.width, subset.ch_names) == (3, None), "slots are positional"
    kept = tp.cast(dict[str, list[int]], subset.kept)
    assert all(0 not in rows for rows in kept.values()), "flat contact kept"
    batch = next(iter(subset.build_dataloader(batch_size=2)))
    assert batch.data["neuro"].shape == (2, 3, 100)
    for segment, row in zip(batch.segments, batch.data["channel_positions"]):
        own = locs[segment.timeline]
        # every kept position is one of the implant's own contacts
        dist = np.linalg.norm(row.numpy()[:, None] - own[None], axis=-1).min(axis=1)
        np.testing.assert_allclose(dist, 0.0, atol=1e-6)


def _eeg_recordings(
    tmp_path: Path, montage_name: str, positions: bool = True, silent: float = 0.0
) -> pd.DataFrame:
    """Two 30 s EEG recordings with the channels of a standard montage, and its
    positions if ``positions``: channel 0 is zeros (e.g. a reference) and channel 1
    a constant offset; every channel is zeros over the first ``silent`` seconds."""
    rng = np.random.default_rng(0)
    montage = mne.channels.make_standard_montage(montage_name)
    raws = {}
    for rec in range(2):
        signal = rng.normal(size=(len(montage.ch_names), 3000)) * 1e-5
        signal[0], signal[1] = 0.0, 3e-5
        signal[:, : int(silent * 100)] = 0.0
        raw = mne.io.RawArray(signal, mne.create_info(montage.ch_names, 100.0, "eeg"))
        if positions:
            raw.set_montage(montage)
        raws[f"{montage_name}{rec}"] = raw
    return _recording_events(tmp_path, "Eeg", raws)


def _recording_events(
    tmp_path: Path, event_type: str, raws: dict[str, mne.io.BaseRaw]
) -> pd.DataFrame:
    """One event per recording of *raws* (keyed by timeline), saved as fif."""
    events = []
    for subject, (timeline, raw) in enumerate(raws.items()):
        fif = tmp_path / f"{timeline}_raw.fif"
        raw.save(fif)
        events.append(
            dict(
                type=event_type,
                start=0.0,
                duration=raw.duration,
                timeline=timeline,
                filepath=str(fif),
                subject=str(subject),
            )
        )
    return ns.events.standardize_events(pd.DataFrame(events))


def _subset_dataset(
    events: pd.DataFrame, neuro: ns.extractors.MneRaw, **positions_kwargs: tp.Any
) -> ns.dataloader.SegmentDataset:
    """1 s segments of *events* with *neuro* and its 3D positions (*positions_kwargs*)."""
    neuro.prepare(events)
    positions = ns.extractors.ChannelPositions(n_spatial_dims=3, **positions_kwargs)
    extractors = {"neuro": neuro, "channel_positions": positions.build(neuro)}
    (event_type,) = events.type.unique()
    segmenter = ns.dataloader.Segmenter(
        start=0.0,
        duration=1.0,
        trigger_query=f"type == '{event_type}'",
        extractors=extractors,
    )
    dataset = segmenter.apply(events)
    dataset.prepare()
    return dataset


def _kept_names(
    events: pd.DataFrame,
    n: int,
    layout_or_montage_name: str | None = None,
    **neuro_kwargs: tp.Any,
) -> list[str] | None:
    neuro = ns.extractors.EegExtractor(frequency=100.0, baseline=None, **neuro_kwargs)
    dataset = _subset_dataset(
        events,
        neuro,
        layout_or_montage_name=layout_or_montage_name,
        batch_transform=transforms.ChannelSubset(n=n),
    )
    return tp.cast(
        transforms.ChannelSubsetDataset, transforms.with_channel_subset(dataset)
    ).ch_names


@pytest.mark.parametrize("montage_name", ["biosemi64", "GSN-HydroCel-129"])
def test_channel_subset_ignores_the_model_montage(
    tmp_path: Path, montage_name: str
) -> None:
    # e.g. MAE's standard_1020, which names none of the EGI net's E* channels
    events = _eeg_recordings(tmp_path, montage_name)
    names = [_kept_names(events, 8, montage) for montage in (None, "standard_1020")]
    assert names[0] is not None and len(names[0]) == 8
    assert names[0] == names[1], "the model's montage changed the channels"


def test_channel_subset_montage_stands_in_for_missing_positions(tmp_path: Path) -> None:
    events = _eeg_recordings(tmp_path, "standard_1020", positions=False)
    names = _kept_names(events, 4, "standard_1020")
    assert names is not None and len(names) == 4


@pytest.mark.parametrize(
    "neuro_kwargs",
    [
        {},
        {"filter": (0.5, 40.0), "scaler": "RobustScaler", "clamp": 20.0},
        {"filter": (0.5, 40.0), "scaler": "StandardScaler", "clamp": 15.0},
    ],
)
def test_channel_subset_never_keeps_flat_channels(
    tmp_path: Path, neuro_kwargs: dict[str, tp.Any]
) -> None:
    # the high-pass leaves rounding errors of the constant channel, which the
    # scalers blow up: it must still be flat for every model
    events = _eeg_recordings(tmp_path, "biosemi32")
    channels = mne.channels.make_standard_montage("biosemi32").ch_names
    assert _kept_names(events, 1024, **neuro_kwargs) == channels[2:]


def test_channel_subset_keeps_every_channel_when_all_are_flat(tmp_path: Path) -> None:
    # e.g. recordings starting with a silent stretch
    events = _eeg_recordings(tmp_path, "biosemi32", silent=20.0)
    channels = mne.channels.make_standard_montage("biosemi32").ch_names
    assert _kept_names(events, 1024) == channels


@pytest.fixture
def speech_events():
    """A 60 s recording whose speech is two sentences around one long pause."""
    rows = [
        dict(type="Ieeg", start=0.0, duration=60.0),
        dict(type="Word", start=10.0, duration=0.4, is_onset=1.0),
        dict(type="Word", start=10.5, duration=0.4, is_onset=0.0),
        dict(type="Word", start=14.0, duration=0.5, is_onset=0.0),
        dict(type="Word", start=40.0, duration=0.4, is_onset=1.0),
    ]
    events = pd.DataFrame(rows).assign(timeline="blu")
    return events.assign(stop=events.start + events.duration)


def test_speech_segments_centre_positives_and_tile_only_the_silence(speech_events):
    segments = transforms.AddSpeechSegments(codes=("no_speech", "onset"))(speech_events)
    segments = segments[segments.type == "SpeechSegment"].sort_values("start")

    positives = segments[segments.code == "onset"]
    assert (positives.start + 1.5).tolist() == [10.0, 40.0], "centered on the word"
    assert (segments.duration == 3.0).all()

    negatives = segments[segments.code == "no_speech"]
    msg = "8 windows fit the 14.5 -> 40.0 pause; a 9th would hit the positive centered at 40"
    assert negatives.start.tolist() == [14.5 + 3.0 * k for k in range(8)], msg


@pytest.fixture
def reach_events() -> pd.DataFrame:
    """Two recordings whose reaches are measured on scales 10x apart."""
    rows = []
    for timeline, scale in (("rec_a", 10.0), ("rec_b", 100.0)):
        for i in range(10):
            rows.append(
                dict(
                    type="Action",
                    start=float(10 * i),
                    duration=1.0,
                    reach_magnitude_px=scale * (1.0 + i),
                    timeline=timeline,
                    # the last two reaches of each recording are held out
                    split="test" if i >= 8 else "train",
                )
            )
    rows.append(dict(type="Ieeg", start=0.0, duration=1e4, timeline="rec_a", split=None))
    return pd.DataFrame(rows)


def test_normalize_event_field_leaves_the_recording_nothing_to_give_away(reach_events):
    out = transforms.NormalizeEventField(event_field="reach_magnitude_px")(reach_events)
    actions = out[out.type == "Action"]
    train = actions[actions.split == "train"]

    # the two scales are 10x apart raw, and on one scale once centered
    raw = train.groupby("timeline").reach_magnitude_px.mean()
    assert raw["rec_b"] == pytest.approx(10 * raw["rec_a"])
    centred = train.groupby("timeline").reach_magnitude_px_z
    assert centred.mean().abs().max() == pytest.approx(0.0, abs=1e-12)
    assert centred.std().sub(1.0).abs().max() == pytest.approx(0.0, abs=1e-12)

    # held-out reaches are scaled by the training statistics, not their own
    held = actions[actions.split == "test"]
    assert (held.groupby("timeline").reach_magnitude_px_z.mean() > 1.0).all(), (
        "the last reaches are the largest, so centring on train has to leave "
        "them above the mean rather than on it"
    )
    # the raw column survives for inspection, and the recording row is untouched
    before = reach_events[reach_events.type == "Action"].reach_magnitude_px
    assert actions.reach_magnitude_px.tolist() == before.tolist()
    assert out[out.type == "Ieeg"].reach_magnitude_px_z.isna().all()


@pytest.fixture
def scaled_word_events():
    """Two recordings whose loudness is 100x apart, eight words each, in sentences of
    four."""
    rows = []
    for timeline, scale in (("tl_a", 1.0), ("tl_b", 100.0)):
        rows.append(
            dict(
                type="Ieeg",
                start=0.0,
                duration=100.0,
                frequency=100.0,
                filepath=":.fif",
                subject=timeline,
                timeline=timeline,
            )
        )
        for i in range(8):
            rows.append(
                dict(
                    type="Word",
                    start=float(i),
                    duration=0.5,
                    text=f"w{i}",
                    rms=scale * (i + 1),
                    pos="noun" if i % 2 else "verb",
                    sentence_idx=i // 4,
                    timeline=timeline,
                )
            )
    return standardize_events(pd.DataFrame(rows))


def test_binarize_event_field_cuts_each_recording_on_its_own_scale(scaled_word_events):
    out = transforms.BinarizeEventField(event_field="rms", codes=("quiet", "loud"))(
        scaled_word_events
    )

    words = out[out.type == "Word"]
    # 8 words rank 0..7/8 in their recording; Neuroprobe's strict ends: only 7/8 tops 3/4
    assert words.groupby(["timeline", "code"]).size().to_dict() == {
        ("tl_a", "loud"): 1,
        ("tl_a", "quiet"): 2,
        ("tl_b", "loud"): 1,
        ("tl_b", "quiet"): 2,
    }, "ranked on the pooled column: the recording's gain decides the class"
    assert (out.type == "Ieeg").sum() == 2, "only the middle of the column goes"


def test_binarize_event_field_symmetric_splits_at_the_median(scaled_word_events):
    def halves(events: pd.DataFrame, symmetric: bool) -> dict[tp.Hashable, int]:
        out = transforms.BinarizeEventField(
            event_field="rms", quantile=0.5, symmetric=symmetric
        )(events)
        return out[out.type == "Word"].groupby("code").size().to_dict()

    assert halves(scaled_word_events, symmetric=False) == {"low": 8, "high": 6}, (
        "Neuroprobe's rule leaves the upper half a word short per recording"
    )
    assert halves(scaled_word_events, symmetric=True) == {"low": 8, "high": 8}
    first_word_a = scaled_word_events.query(
        "type == 'Word' and timeline == 'tl_a'"
    ).index[0]
    odd = scaled_word_events.drop(index=first_word_a)
    assert halves(odd, symmetric=True) == {"low": 7, "high": 7}, (
        "only the median of the 7-word recording goes"
    )


def test_add_inter_word_gap_measures_from_the_previous_offset(scaled_word_events):
    out = transforms.AddInterWordGap()(scaled_word_events)

    words = out[out.type == "Word"]
    gaps = words[words.word_gap.notna()].word_gap.unique().tolist()
    assert gaps == [0.5], "words 1 s apart and 0.5 s long"
    assert words.word_gap.isna().sum() == 4, "one per sentence, over two recordings"
    assert out[out.type == "Ieeg"].word_gap.isna().all()


def test_data_instantiation(tmp_path: Path) -> None:
    common: tp.Any = dict(
        neuro={"name": "MneRaw"},
        target={"name": "LabelEncoder", "event_field": "text"},
        channel_positions={"name": "ChannelPositions"},
        trigger_event_type="Word",
        study={"name": "Test2023Meg", "path": tmp_path / "data"},
    )
    _ = Data(**common)


def _kept_units(out: torch.Tensor) -> torch.Tensor:
    """Units of ``(batch, *units, time)`` that are not zeroed in every sample."""
    kept = (out != 0).any(dim=-1)
    assert (kept == kept[0]).all(), "every sample keeps the same units"
    return kept[0]


def test_spatial_subset_keeps_icosphere_vertices() -> None:
    n_hemi = 10242  # fsaverage5, hemispheres stacked
    x = torch.randn(2, 2 * n_hemi, 3)
    out = transforms.SpatialSubset(fraction=0.25).run({"": [*x]})[""]
    expected = torch.zeros(2 * n_hemi, dtype=torch.bool)
    expected[:2562] = expected[n_hemi : n_hemi + 2562] = True  # fsaverage4
    assert torch.equal(_kept_units(out), expected)
    torch.testing.assert_close(out[:, expected], x[:, expected])
    torch.testing.assert_close(
        transforms.SpatialSubset(fraction=1.0).run({"": [*x]})[""], x
    )


def test_spatial_subset_picks_regions_on_their_centres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("nilearn")
    import nibabel as nib

    # 8 regions along x, labeled 10, 20... 80: centers (i, 0.5, 0.5)
    labels = np.repeat(10 * np.arange(1, 9), 4).reshape(8, 2, 2).astype(float)
    atlas = SimpleNamespace(maps=nib.Nifti1Image(labels, np.eye(4)))
    monkeypatch.setattr(ns.extractors.AtlasProjector, "get_atlas", lambda self: atlas)
    projection = ns.extractors.AtlasProjector(atlas="difumo")
    np.testing.assert_allclose(
        transforms._atlas_centres(projection), [[i, 0.5, 0.5] for i in range(8)]
    )
    subset = transforms.SpatialSubset(fraction=0.25, projection=projection)
    out = subset.run({"": [*torch.ones(2, 8, 3)]})[""]
    kept = _kept_units(out).nonzero().flatten().tolist()
    assert len(kept) == 2 and kept[0] < 4 <= kept[1], "one region in each half"
    # probabilistic maps: centers weighted by each map
    maps = np.zeros((8, 2, 2, 2))
    maps[1, 0, 0, 0] = maps[3, 1, 1, 0] = 1.0
    maps[5:7, 0, 0, 1] = 0.5
    atlas.maps = nib.Nifti1Image(maps, np.eye(4))
    np.testing.assert_allclose(
        transforms._atlas_centres(projection), [[2, 0.5, 0.5], [5.5, 0, 0]]
    )


def test_spatial_subset_draws_other_units_at_random() -> None:
    x = torch.randn(2, 100, 3)  # e.g. regions without known centers
    seeded = [transforms.SpatialSubset(fraction=0.25, seed=1) for _ in range(2)]
    kept, again = (_kept_units(subset.run({"": [*x]})[""]) for subset in seeded)
    assert kept.sum() == 25
    assert torch.equal(kept, again)
    volume = torch.randn(2, 4, 4, 4, 3)
    out = transforms.SpatialSubset(fraction=0.25).run({"": [*volume]})[""]
    assert _kept_units(out).sum() == 16


def test_balance_classes_within_groups():
    rows = [
        {
            "type": "Fmri",
            "start": 0.0,
            "duration": 10.0,
            "frequency": 1.0,
            "filepath": f"{site}-{sub}-{run}.nii.gz",
            "timeline": f"{site}-{sub}-{run}",
            "subject": f"{site}-{sub}",
            "site": site,
            "split": "train",
            "label": label,
        }
        for site, subjects in (
            ("a", {"s1": ("x", 2), "s2": ("x", 1), "s3": ("y", 1)}),
            ("b", {"s4": ("x", 1)}),
        )
        for sub, (label, n_runs) in subjects.items()
        for run in range(n_runs)
    ]
    events = transforms.BalanceClassesWithinGroups(label_field="label")(
        standardize_events(pd.DataFrame(rows))
    )
    # site a: one run per class, s1's later run trimmed first; site b lacks class y
    assert sorted(events.timeline) == ["a-s1-0", "a-s3-0"]


def test_drop_windows_beyond_recording():
    rec = dict(type="Eeg", start=0.0, duration=100.0, frequency=100.0, filepath=":.fif")
    rows = [
        dict(rec, timeline="a"),
        dict(type="Phoneme", start=90.0, text="p", timeline="a"),
    ]
    words = [("a", 70.0), ("a", 84.0), ("a", 90.0), ("b", 90.0)]  # "b": no recording
    rows += [dict(type="Word", start=s, text="w", timeline=tl) for tl, s in words]
    events = pd.DataFrame(rows).fillna({"duration": 1.0}).assign(subject="1")
    events = standardize_events(events)

    output = transforms.DropWindowsBeyondRecording(
        event_type="Word", recording_type="Eeg", window_start=4.0, window_duration=12.0
    )(events)

    # only the Word window ending past the recording (90 + 4 + 12 > 100 s) is dropped
    words = output[output.type == "Word"]
    assert words[["timeline", "start"]].values.tolist() == [
        ["a", 70.0],
        ["a", 84.0],
        ["b", 90.0],
    ]
    assert "Phoneme" in set(output.type)
