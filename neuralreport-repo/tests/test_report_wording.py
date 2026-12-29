# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plain report text is packaged; dynamic templates remain in Python."""

import copy
import tomllib
from importlib import resources
from pathlib import Path

import pytest
from lxml import html

from neuralreport import _wording
from neuralreport.config import StudyValidation
from neuralreport.report import _common
from neuralreport.report._common import _analysis_caption
from neuralreport.report.verdict import _build_verdict_html
from neuralreport.template import VERDICT_LABELS, verdict_pill_html
from neuralreport.verdict import _verdict_from_flags


@pytest.mark.parametrize("name", ["descriptions", "verdict", "export"])
def test_plain_wording_is_packaged_separately_from_criteria(name):
    text = (
        resources.files("neuralreport")
        .joinpath("report", f"{name}.toml")
        .read_text(encoding="utf-8")
    )
    data = tomllib.loads(text)
    assert data and "templates" not in data
    assert all(
        isinstance(table, dict) and all(isinstance(v, str) for v in table.values())
        for key, table in data.items()
        if key != "criteria"
    )
    config = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert "report/*.toml" in config["tool"]["setuptools"]["package-data"]["neuralreport"]


def test_wording_tables_are_copies_not_mutable_cached_defaults():
    first = _wording.wording("verdict", "labels")
    first["ok"] = "Changed"
    assert _wording.wording("verdict", "labels")["ok"] == "OK"
    assert VERDICT_LABELS == _wording.wording("verdict", "labels")


@pytest.mark.parametrize("key", list(VERDICT_LABELS))
def test_verdict_descriptions_and_labels_match_toml_without_affecting_summary(key):
    summary = {
        "verdict": key,
        "verdict_reasons": ["actual scored reason"],
        "analyses": {},
    }
    before = copy.deepcopy(summary)
    doc = html.fromstring(_build_verdict_html(summary))
    (description,) = doc.xpath('//p[@class="verdict-description"]')
    assert description.text_content() == _wording.wording("verdict", "descriptions")[key]
    assert (
        html.fromstring(verdict_pill_html(key)).text_content()
        == _wording.wording("verdict", "labels")[key]
    )
    assert "actual scored reason" in doc.text_content() and summary == before


def test_unknown_verdict_uses_packaged_fallback():
    doc = html.fromstring(_build_verdict_html({"verdict": "not_known"}))
    assert (
        doc.xpath('//p[@class="verdict-description"]')[0].text_content()
        == _wording.wording("verdict", "fallback")["description"]
    )


def test_python_analysis_template_escapes_dynamic_values():
    config = StudyValidation(event_type='<img src="evil"> & target')
    doc = html.fromstring(_analysis_caption("decoding", "MEG", config, "Pearson r"))
    assert '<img src="evil"> & target' in doc.text_content()
    assert not doc.xpath(".//img")


def test_section_descriptions_are_plain_title_text_pairs(monkeypatch):
    descriptions = _wording.wording("descriptions", "sections")
    assert _common._SECTION_DESCRIPTIONS == descriptions
    descriptions["Overview"] = "Study <name> & selected cohort."
    monkeypatch.setattr(_common, "_SECTION_DESCRIPTIONS", descriptions)
    doc = html.fromstring(
        _common._make_section("Overview", "Overview", "<div>results</div>")["html"]
    )
    assert (
        doc.xpath('p[@class="section-description"]')[0].text_content()
        == "Study <name> & selected cohort."
    )
    assert not doc.xpath(".//name")


def test_criteria_are_not_accepted_as_plain_wording():
    with pytest.raises(ValueError, match="must contain text values"):
        _wording.wording("verdict", "criteria")


def test_verdict_decision_defaults_remain_unchanged():
    assert _verdict_from_flags(["negative"]) == "fail"
    assert _verdict_from_flags([]) == "ok"
    assert set(_wording.wording("verdict", "descriptions")) == set(VERDICT_LABELS)
