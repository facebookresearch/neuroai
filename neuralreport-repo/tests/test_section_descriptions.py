# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Approved descriptions remain concise, config-derived, and safe to render."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from lxml import html
from test_combine import source

from neuralreport.combine import combine_reports
from neuralreport.config import StudyValidation
from neuralreport.report import _common, connectivity
from neuralreport.report._common import _analysis_caption, _description_html
from neuralreport.single_file import build_single_file_html
from neuralreport.template import render_report


@pytest.mark.parametrize("title,description", list(_common._SECTION_DESCRIPTIONS.items()))
def test_fixed_section_descriptions_precede_content_once(title: str, description: str):
    section = _common._make_section(title, "Overview", '<div id="result">result</div>')
    doc = html.fromstring(section["html"])
    captions = doc.xpath('p[@class="section-description"]')
    assert len(captions) == 1
    assert captions[0].text_content() == description
    assert doc[0] is captions[0]
    assert doc.get_element_by_id("result").text_content() == "result"


def test_description_text_cannot_inject_markup():
    doc = html.fromstring(_description_html('<script>bad()</script> & "words"'))
    assert doc.text_content() == '<script>bad()</script> & "words"'
    assert not doc.xpath(".//script")


@pytest.mark.parametrize("mean", [True, False])
def test_decoding_correlation_explains_the_actual_axes(mean: bool):
    cfg = StudyValidation.model_validate(
        {
            "event_type": "Image",
            "extractor": {"model_name": "facebook/dinov2-small"},
            "model": {"estimator": {"name": "RidgeCV"}},
            "scoring": {"name": "Correlation", "metric_name": "Pearson r", "mean": mean},
            "decoding": {},
        }
    )
    doc = html.fromstring(_analysis_caption("decoding", "fMRI", cfg, "Pearson r"))
    text = doc.text_content()
    assert (
        "Predict facebook/dinov2-small Image features from the fMRI signal (Pearson r) using RidgeCV."
        in text
    )
    assert (
        "Pearson r compares predicted and actual feature values across held-out examples"
        in text
    )
    if mean:
        assert "averaged over feature dimensions" in text
    else:
        assert "separately for each feature dimension" in text
        assert "averaged over feature dimensions" not in text
    assert doc.get("class") == "section-description"


@pytest.mark.parametrize("metric", ["BalancedAccuracy", "Accuracy", "SpearmanR"])
def test_non_pearson_metric_does_not_get_pearson_description(metric: str):
    cfg = StudyValidation.model_validate(
        {
            "event_type": "Action",
            "extractor": {"name": "LabelEncoder", "event_field": "code"},
            "scoring": {"name": metric, "metric_name": metric},
            "decoding": {},
        }
    )
    text = html.fromstring(
        _analysis_caption("decoding", "EEG", cfg, metric)
    ).text_content()
    assert "Predict Action labels" in text
    assert "Pearson r compares" not in text
    assert "LabelEncoder Action features" not in text


def test_step_metric_override_controls_correlation_description():
    cfg = StudyValidation.model_validate(
        {
            "event_type": "Image",
            "scoring": {"name": "Correlation", "mean": False},
            "decoding": {
                "scoring": {"name": "BalancedAccuracy"},
                "extractor": {"name": "LabelEncoder"},
            },
        }
    )
    text = html.fromstring(
        _analysis_caption("decoding", "EEG", cfg, "Balanced accuracy")
    ).text_content()
    assert "Predict Image labels" in text
    assert "Pearson" not in text


def test_fixed_captions_survive_served_and_offline_rendering(tmp_path: Path):
    sections = [
        _common._make_section(title, "Overview", "<div>data</div>")
        for title in _common._SECTION_DESCRIPTIONS
    ]
    path = tmp_path / "report_validation.html"
    path.write_text(render_report("Caption test", sections), encoding="utf-8")
    for markup in (
        path.read_text(encoding="utf-8"),
        build_single_file_html(path, served_root=tmp_path),
    ):
        doc = html.fromstring(markup)
        captions = doc.xpath('//p[@class="section-description"]')
        assert len(captions) == len(sections)
        assert [p.text_content() for p in captions] == list(
            _common._SECTION_DESCRIPTIONS.values()
        )


@pytest.mark.parametrize("target_type", ["categorical", "continuous"])
def test_conditional_connectivity_sections_each_have_a_description(
    tmp_path, monkeypatch, target_type
):
    matrix = np.eye(4)
    pred = {
        "score": 0.7,
        "score_std": 0.1,
        "subjects": ["s0", "s1", "s2"],
        "feature_importance": np.zeros(6),
    }
    if target_type == "categorical":
        pred.update(
            class_names=["a", "b"],
            confusion_matrix=np.eye(2),
            balanced_accuracy=0.7,
            per_class_accuracy=[0.7, 0.7],
        )
    else:
        pred["actual_vs_predicted"] = {"actual": [1, 2], "predicted": [1, 2]}
    figures = SimpleNamespace(
        load_connectivity_matrices=lambda subjects: dict.fromkeys(
            pred["subjects"], matrix
        ),
        connectivity_prediction=lambda matrices: pred,
    )
    for name in ("grand_average.svg", "weights.svg"):
        (tmp_path / name).write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(
        connectivity,
        "_figure_section_url",
        lambda *args: (tmp_path, ".cache/connectivity"),
    )
    monkeypatch.setattr(
        "neuralreport.analysis.resolve_sort_order",
        lambda *args, **kwargs: (
            np.arange(4),
            [(0, "A"), (2, "B")],
            np.array([1, 1, 2, 2]),
        ),
    )
    monkeypatch.setattr(
        "neuralreport.analysis.connectivity_targets",
        lambda *args: {"s0": 0, "s1": 1, "s2": 0},
    )
    monkeypatch.setattr(
        connectivity, "_plot_connectivity_html", lambda *args, **kwargs: "matrix plot"
    )
    monkeypatch.setattr(
        connectivity, "_plot_confusion_html", lambda *args, **kwargs: "confusion plot"
    )
    monkeypatch.setattr(
        connectivity,
        "_plot_actual_vs_predicted_html",
        lambda *args, **kwargs: "prediction plot",
    )
    cfg = StudyValidation.model_validate(
        {"connectivity": {"target_field": "target<&>", "target_type": target_type}}
    )
    sections = {}
    connectivity._run_connectivity_section(
        cfg,
        pd.DataFrame({"subject": pred["subjects"]}),
        lambda title, group, fragment: sections.update({title: fragment}),
        tmp_path,
        figures,
        True,
        "fsaverage5",
        [],
    )
    assert len(sections) == 7
    for fragment in sections.values():
        doc = html.fromstring(fragment)
        captions = doc.xpath(
            'self::p[@class="section-description"] | p[@class="section-description"]'
        )
        assert len(captions) == 1
        assert doc is captions[0] or doc[0] is captions[0]
        assert "How to read" not in captions[0].text_content()
    prediction_plot = (
        "Confusion Matrix (target<&>)"
        if target_type == "categorical"
        else "Actual vs Predicted (target<&>)"
    )
    assert (
        "Held-out predictions"
        in html.fromstring(sections[prediction_plot]).text_content()
    )
    assert (
        "out-of-distribution"
        not in html.fromstring(sections[prediction_plot]).text_content().lower()
    )
    assert "target&lt;&amp;&gt;" in sections["Connectivity Prediction (target<&>)"]
    assert "0.700 ± 0.100" in sections["Connectivity Prediction (target<&>)"]
    assert (
        "Model weights averaged by network pair"
        in sections["Connectivity Weights by Network (target<&>)"]
    )


def test_combined_results_caption_and_task_captions_survive(tmp_path: Path):
    paths = [source(tmp_path, "video"), source(tmp_path, "action")]
    phrase = _description_html("Predict configured features from the fMRI signal.")
    originals = {}
    for path in paths:
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "<p>" + ("video" if "video" in path.name else "action") + " metric</p>",
                phrase,
            ),
            encoding="utf-8",
        )
        originals[path] = path.read_bytes()
    output = tmp_path / "study" / "combined_validation.html"
    combine_reports(paths, output, served_root=tmp_path)
    doc = html.fromstring(output.read_text(encoding="utf-8"))
    assert (
        doc.xpath('//section[@id="results"]/p[@class="section-description"]')[
            0
        ].text_content()
        == "Cached analysis results grouped by task."
    )
    assert len(doc.xpath('//*[@data-task-panel]//p[@class="section-description"]')) == 2
    assert all(path.read_bytes() == content for path, content in originals.items())
