# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stimulus and Action label summaries describe the actual task, safely."""

import copy
import types

import pandas as pd
import pytest
from lxml import html

from neuralreport import config
from neuralreport.report.overview import _build_overview_html
from neuralreport.report.task_events import task_event_summary_html
from neuralreport.transforms import DescriptionToWord


def description_task(event="Action", **transform):
    return config.StudyValidation.model_validate(
        {
            "neuro": {"name": "FmriExtractor"},
            "event_type": "Word",
            "extractor": {"name": "SpacyEmbedding"},
            "encoding": {},
            "scoring": {"name": "corr", "metric_name": "Pearson r"},
            "events_transforms": [
                {"name": "DescriptionToWord", "trigger_event": event, **transform}
            ],
        }
    )


def classifier(event="Stimulus", field="code"):
    return config.StudyValidation.model_validate(
        {
            "neuro": {"name": "EegExtractor"},
            "event_type": event,
            "extractor": {"name": "LabelEncoder", "event_field": field},
            "decoding": {},
            "scoring": {"name": "BalancedAccuracy", "metric_name": "Balanced accuracy"},
        }
    )


def field_rows(page):
    tree = html.fromstring(page)
    return {
        r[0].text_content(): r[1].text_content()
        for r in tree.xpath(".//tr")
        if len(r) == 2
    }


@pytest.mark.parametrize("event", ["Stimulus", "Action"])
def test_small_label_list_source_type_and_purpose(event):
    frame = pd.DataFrame(
        {
            "type": [event, event, event, "Video"],
            "description": ["left_hand", "rightHand", "left_hand", "not the task"],
        }
    )
    page = task_event_summary_html(description_task(event), frame)
    rows = field_rows(page)
    assert rows["Source event type"] == event
    assert rows["Source event occurrences"] == "3"
    assert rows["Distinct label categories"] == "2"
    assert (
        "left hand" in rows["Labels (most frequent first)"]
        and "right Hand" in rows["Labels (most frequent first)"]
    )
    assert "not the task" not in page
    assert rows["Analysis purpose"] == (
        f"Encoding of synthetic text embeddings of the {event} descriptions "
        "(i.e., not presented word stimuli or label classification)."
    )
    assert "before task transforms" in page
    assert "not presented word stimuli" in page


@pytest.mark.parametrize(
    "encoding,decoding,prefix",
    [
        (True, False, "Encoding"),
        (False, True, "Decoding"),
        (True, True, "Encoding/decoding"),
        (False, False, "Analysis"),
    ],
)
def test_description_purpose_reflects_enabled_directions(encoding, decoding, prefix):
    v = description_task()
    if not encoding:
        v.encoding = None
    if decoding:
        v.decoding = config.DecodingConfig()
    frame = pd.DataFrame({"type": ["Action"], "description": ["jump"]})
    assert field_rows(task_event_summary_html(v, frame))["Analysis purpose"].startswith(
        prefix + " of synthetic text embeddings of the Action descriptions"
    )


@pytest.mark.parametrize("count", [1, 10, 11, 20])
def test_top_labels_count_is_complete(count):
    frame = pd.DataFrame(
        {
            "type": ["Action"] * count,
            "description": [f"category-{i}" for i in range(count)],
        }
    )
    page = task_event_summary_html(description_task(), frame)
    rows = field_rows(page)
    assert rows["Distinct label categories"] == str(count)
    assert len(
        html.fromstring(page).xpath('.//ul[@class="task-event-labels"]/li')
    ) == min(count, 10)
    if count > 10:
        assert f"Top 10 of {count} labels" in rows
        assert f"{count - 10} categories" in rows["Remaining labels"]
    else:
        assert "Labels (most frequent first)" in rows
        assert "Remaining labels" not in rows


def test_rank_top_labels_by_frequency_with_deterministic_ties():
    labels = ["z"] * 5 + ["b"] * 3 + ["a"] * 3 + [f"other {i:02d}" for i in range(12)]
    frame = pd.DataFrame({"type": ["Stimulus"] * len(labels), "description": labels})

    def shown(events):
        page = task_event_summary_html(description_task("Stimulus"), events)
        return html.fromstring(page).xpath(
            './/ul[@class="task-event-labels"]/li/code/text()'
        ), field_rows(page)

    top, rows = shown(frame)
    assert rows["Distinct label categories"] == "15"
    assert top == ["z", "a", "b", *[f"other {i:02d}" for i in range(7)]]
    assert "z — 5 events" in rows["Top 10 of 15 labels"]
    assert shown(frame.sample(frac=1, random_state=7))[0] == top


def test_fallback_fields_and_normalization_match_transform():
    frame = pd.DataFrame(
        {
            "type": ["Action"] * 5,
            "custom": ["", "jump", None, "", None],
            "description": ["left_hand", None, None, None, None],
            "state": [None, None, "rightHand", None, None],
            "code": [None, None, None, 3, None],
            "label": [None, None, None, None, "run"],
        }
    )
    v = description_task(description_field="custom")
    page = task_event_summary_html(v, frame)
    transform = DescriptionToWord(trigger_event="Action", description_field="custom")
    expected = {transform._text_of(row) for _, row in frame.iterrows()}
    labels = {
        x.text_content()
        for x in html.fromstring(page).xpath('.//ul[@class="task-event-labels"]/li/code')
    }
    assert labels == expected
    assert (
        field_rows(page)["Fields used in this cohort"]
        == "custom, description, state, code, label"
    )


def test_normalize_can_be_disabled_and_missing_labels_counted():
    frame = pd.DataFrame(
        {"type": ["Action"] * 4, "description": ["left_hand", "left_hand", None, "   "]}
    )
    page = task_event_summary_html(description_task(normalize=False), frame)
    rows = field_rows(page)
    assert rows["Missing/empty labels"] == "2 source events"
    assert rows["Distinct label categories"] == "1"
    assert "left_hand" in rows["Labels (most frequent first)"]
    assert "configured text normalization" not in page


def test_classifier_uses_encoded_field_not_display_description():
    frame = pd.DataFrame(
        {
            "type": ["Stimulus"] * 3,
            "code": [1, 2, 1],
            "description": ["foo", "bar", "foo"],
        }
    )
    page = task_event_summary_html(classifier(), frame)
    rows = field_rows(page)
    assert rows["Distinct label categories"] == "2"
    assert rows["Label field"] == "code"
    assert "Label classification" in rows["Analysis purpose"]
    assert "Balanced accuracy" in rows["Analysis purpose"]
    assert "foo" not in page and "bar" not in page


def test_multifield_classifier_counts_combinations():
    frame = pd.DataFrame(
        {"type": ["Action"] * 4, "code": [1, 1, 2, 2], "condition": ["a", "b", "a", "a"]}
    )
    rows = field_rows(
        task_event_summary_html(classifier("Action", ["code", "condition"]), frame)
    )
    assert rows["Distinct label categories"] == "3"
    assert rows["Label field"] == "code + condition"


def test_hostile_labels_are_escaped_and_inputs_unchanged():
    frame = pd.DataFrame(
        {
            "type": ["Action", "Action"],
            "description": ["<script>alert(1)</script>", "jump"],
        }
    )
    v = description_task(normalize=False)
    before = frame.copy(deep=True)
    dumped = copy.deepcopy(v.model_dump())
    page = task_event_summary_html(v, frame)
    assert "<script>" not in page and "&lt;script&gt;" in page
    pd.testing.assert_frame_equal(frame, before)
    assert dumped == v.model_dump()


def test_no_labels_does_not_invent_categories():
    frame = pd.DataFrame({"type": ["Action", "Action"]})
    rows = field_rows(task_event_summary_html(description_task(), frame))
    assert rows["Distinct label categories"] == "0"
    assert rows["Missing/empty labels"] == "2 source events"


@pytest.mark.parametrize(
    "frame", [None, pd.DataFrame({"other": [1]}), pd.DataFrame({"type": ["Video"]})]
)
def test_no_relevant_events_no_summary(frame):
    assert task_event_summary_html(description_task(), frame) == ""


def test_summary_in_task_overview_not_fmri_only():
    cls = types.SimpleNamespace(
        _info=None,
        aliases=(),
        url="",
        licence="",
        description="",
        neuro_types=lambda: {"Eeg"},
    )
    frame = pd.DataFrame({"type": ["Stimulus", "Stimulus"], "code": [0, 1]})
    page = _build_overview_html(cls, classifier(), frame)
    assert "Event labels and analysis" in page and "Distinct label categories" in page
    assert "fMRI TR" not in page
