# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
from unittest import mock

import helpers
import pytest
from lxml import html

import neuralreport
from neuralreport import verdict
from neuralreport.report import _results
from neuralset.events import study


def _validation(neuro_name="IeegExtractor"):
    return neuralreport.StudyValidation(
        event_type="Word",
        neuro={"name": neuro_name, "frequency": 100.0},
        extractor={"name": "SpacyEmbedding"},
        decoding={},
        encoding={},
        evoked=None,
    )


def _summary():
    return {
        "analyses": {
            "encoding": {
                "per_subject": [
                    {"subject": "0", "peak_r": 0.1234, "peak_time": 0.2},
                    {"subject": "1", "peak_r": 0.2345, "peak_time": 0.3},
                ],
                "grand_peak_r": 0.1678,
                "grand_peak_time": 0.25,
            }
        }
    }


@pytest.fixture
def render(tmp_path, monkeypatch):
    monkeypatch.setattr(_results, "_comparison_widget", lambda *a, **k: None)
    path = tmp_path / "report.html"

    def build(validation=None, **options):
        defaults = {
            "encoding_scores": helpers._make_synthetic_scores(n_subjects=2),
            "summary": _summary(),
        }
        neuralreport.generate_report(
            study.STUDIES["Test2023Meg"],
            _validation() if validation is None else validation,
            path,
            **(defaults | options),
        )
        return html.fromstring(path.read_bytes())

    return build


def test_encoding_scores_survive_missing_spatial_widget(render):
    scores = helpers._make_synthetic_scores(n_subjects=2, n_times=3)
    summary = _summary()
    original = copy.deepcopy(summary)
    tree = render(
        decoding_scores=scores,
        encoding_scores=scores,
        summary=summary,
    )
    section = tree.xpath('//*[@id="encoding"]')
    assert len(section) == 1 and tree.xpath('//*[@id="decoding"]')
    content = section[0].text_content()
    assert "spatial" in content.lower() and "unavailable" in content.lower()
    assert not section[0].xpath(".//img|.//iframe")
    assert "Peak Score" in content
    assert [
        [cell.text_content() for cell in row.xpath("./td")]
        for row in section[0].xpath(".//table/tbody/tr")
    ] == [
        ["0", "0.1234", "0.200"],
        ["1", "0.2345", "0.300"],
        ["Grand Average", "0.1678", "0.250"],
    ]
    assert summary == original


@pytest.mark.parametrize("summary", [None, {"analyses": {}}])
def test_encoding_without_summary_analysis_stays_visible(render, summary):
    section = render(summary=summary).xpath('//*[@id="encoding"]')[0]
    assert "unavailable" in section.text_content().lower()
    assert not section.xpath(".//table")


def test_encoding_widget_requires_scores_and_propagates_errors(render, monkeypatch):
    widget = mock.Mock(return_value='<div id="real-comparison">map</div>')
    monkeypatch.setattr(_results, "_comparison_widget", widget)
    section = render().xpath('//*[@id="encoding"]')[0]
    assert section.xpath('.//*[@id="real-comparison"]')
    assert "unavailable" not in section.text_content().lower()
    assert not section.xpath(".//table")
    widget.side_effect = RuntimeError("Invalid spatial cache authority")
    with pytest.raises(RuntimeError, match="Invalid spatial cache authority"):
        render()
    widget.reset_mock()
    assert not render(encoding_scores=None, summary=None).xpath('//*[@id="encoding"]')
    widget.assert_not_called()


def test_encoding_present_malformed_summary_is_not_silently_dropped(render):
    summary = _summary()
    del summary["analyses"]["encoding"]["per_subject"][0]["peak_r"]
    with pytest.raises(KeyError, match="peak_r"):
        render(summary=summary)


@pytest.mark.parametrize("with_summary", [False, True])
def test_encoding_parcel_note_preserved(render, monkeypatch, with_summary):
    def unexpected(*args, **kwargs):
        pytest.fail("No surface widget for fMRI without a mesh")

    monkeypatch.setattr(_results, "_comparison_widget", unexpected)
    validation = _validation("FmriExtractor")
    validation = type(validation).model_validate(
        validation.model_dump() | {"fmri_meta": {"space": "MNI152NLin2009cAsym"}}
    )
    summary = _summary() if with_summary else None
    original = copy.deepcopy(summary)
    section = render(validation, summary=summary).xpath('//*[@id="encoding"]')[0]
    assert "atlas parcels or" in section.text_content()
    assert not section.xpath(".//img|.//iframe")
    assert bool(section.xpath(".//table")) is with_summary
    if with_summary:
        assert all(
            value in section.text_content() for value in ("0.1234", "0.2345", "0.1678")
        )
    assert summary == original


@pytest.mark.parametrize("core_summary", [True, False])
def test_encoding_optional_peak_times_are_unavailable(render, core_summary):
    scores = helpers._make_synthetic_scores(n_subjects=2).isel(train_time=0, drop=True)
    if core_summary:
        summary = verdict.build_summary(
            study_name="Test2023Meg", validation=_validation(), encoding_scores=scores
        )
        assert all(
            "peak_time" not in row
            for row in summary["analyses"]["encoding"]["per_subject"]
        )
        assert summary["analyses"]["encoding"]["grand_peak_time"] is None
    else:
        summary = _summary()
        for row in summary["analyses"]["encoding"]["per_subject"]:
            row["peak_time"] = None
        del summary["analyses"]["encoding"]["grand_peak_time"]
    original = copy.deepcopy(summary)
    section = render(encoding_scores=scores, summary=summary).xpath(
        '//*[@id="encoding"]'
    )[0]
    assert len(section.xpath('.//td[text()="—"]')) == 3
    assert "Peak Score" in section.text_content()
    assert summary == original


@pytest.mark.parametrize("field", ["subject", "peak_r", "peak_time"])
def test_encoding_fallback_escapes_summary_cells(render, field):
    payload = '<img src="x" onerror="alert(1)">&'
    summary = _summary()
    summary["analyses"]["encoding"]["per_subject"][0][field] = payload
    original = copy.deepcopy(summary)
    section = render(summary=summary).xpath('//*[@id="encoding"]')[0]
    assert not section.xpath(".//img|.//script|.//*[@onerror]")
    assert payload in section.text_content()
    assert summary == original
