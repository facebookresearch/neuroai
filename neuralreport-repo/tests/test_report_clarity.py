# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Presentation-only regressions for shared headings and verdict explanations."""

import copy
import html
import re

import pandas as pd
import pytest

from neuralreport.config import FmriMetaConfig, StudyValidation
from neuralreport.report.data_volume import _build_data_volume_html
from neuralreport.report.verdict import _build_verdict_html
from neuralreport.verdict import _verdict_from_flags, build_summary


def _description(rendered: str) -> str:
    match = re.search(r'<p class="verdict-description"[^>]*>(.*?)</p>', rendered)
    assert match is not None
    return html.unescape(match.group(1))


@pytest.mark.parametrize(
    "flags, verdict, phrases",
    [
        ([], "ok", ["No diagnostic flags", "could be applied", "not a guarantee"]),
        (
            ["leakage_suspect"],
            "leakage_suspect",
            [
                "high scores",
                "automated heuristic",
                "suspected",
                "train/test contamination or filepath ambiguity",
                "Valid strong signals",
                "not proof of leakage",
            ],
        ),
        (
            ["latency_out_of_band"],
            "latency_suspect",
            ["peak", "outside the expected latency band", "possible timing"],
        ),
        (
            ["flat"],
            "alignment_suspect",
            ["weak", "not statistically significant", "inconsistent across participants"],
        ),
        (
            ["not_significant"],
            "alignment_suspect",
            ["not statistically significant"],
        ),
        (["inconsistent"], "alignment_suspect", ["inconsistent across participants"]),
        (["negative"], "fail", ["below chance", "possible sign error", "sub-chance"]),
        (
            ["chance_unknown"],
            "no_signal_check",
            ["could not be completed", "analyses are missing", "chance level is unknown"],
        ),
    ],
)
def test_verdict_description_matches_machine_labels(
    flags: list[str], verdict: str, phrases: list[str]
) -> None:
    assert _verdict_from_flags(flags) == verdict
    summary = {
        "verdict": verdict,
        "tier": "light",
        "analyses": {"decoding": {"verdict": verdict, "flags": flags}},
    }
    before = copy.deepcopy(summary)
    rendered = _build_verdict_html(summary)
    description = _description(rendered)
    for phrase in phrases:
        assert phrase in description
    # The explanation is the next paragraph, before metadata and analysis results.
    overall_end = rendered.index("</p>") + len("</p>")
    assert rendered[overall_end:].lstrip().startswith('<p class="verdict-description"')
    assert rendered.index(description) < rendered.index("tier <code>")
    assert rendered.index(description) < rendered.index('<table class="verdict-table">')
    assert summary == before


def test_unknown_verdict_and_user_values_are_html_escaped() -> None:
    value = "<script>alert(\"x\")</script>&'bad'"
    summary = {
        "verdict": value,
        "tier": value,
        "modality": value,
        "epoch_window": [value, value],
        "analyses": {
            value: {
                "verdict": value,
                "metric": value,
                "chance": value,
                "grand_peak_r": value,
                "grand_peak_time": value,
                "grand_mean_r": value,
                "p_value": value,
                "flags": [value],
            }
        },
        "verdict_reasons": [value],
    }
    rendered = _build_verdict_html(summary)
    assert value not in rendered
    assert "<script>" not in rendered
    assert html.escape(value) in rendered
    assert _description(rendered) == (
        "No diagnostic description is available for this verdict. "
        "See any per-analysis results and reasons below."
    )
    assert rendered.count(html.escape(value)) >= 10


def test_no_analysis_summary_describes_missing_signal_check() -> None:
    validation = StudyValidation(event_type="Word", start=0, stop=1)
    summary = build_summary(study_name="Synthetic", validation=validation)
    assert summary["verdict"] == "no_signal_check"
    rendered = _build_verdict_html(summary)
    assert "analyses are missing" in _description(rendered)
    assert '<table class="verdict-table">' not in rendered
    assert "Reasons</p>" not in rendered
    assert _description(_build_verdict_html({})) == _description(rendered)


def test_verdict_keeps_existing_reasons_and_analysis_table() -> None:
    reasons = ["decoding: weak <effect> & inconsistent", "encoding: check timing"]
    summary = {
        "verdict": "alignment_suspect",
        "verdict_reasons": reasons,
        "analyses": {
            "decoding": {
                "verdict": "alignment_suspect",
                "metric": "corr",
                "chance": 0.0,
                "grand_peak_r": 0.1,
                "grand_peak_time": 0.12,
                "grand_mean_r": 0.02,
                "p_value": 0.3,
                "frac_subjects_above_chance": 0.5,
                "flags": ["not_significant", "inconsistent"],
            }
        },
    }
    before = copy.deepcopy(summary)
    rendered = _build_verdict_html(summary)
    for heading in (
        "Analysis",
        "Verdict",
        "Metric",
        "Chance",
        "Peak (r @ t)",
        "Mean r",
        "p",
        "% part &gt; chance",
        "Flags",
    ):
        assert f"<th>{heading}</th>" in rendered
    for cell in ("decoding", "corr", "0.00", "0.100 @ 0.12s", "0.020", "0.300", "50%"):
        assert f"<td>{cell}</td>" in rendered
    assert "<td>not_significant, inconsistent</td>" in rendered
    assert (
        "<ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in reasons) + "</ul>"
        in rendered
    )
    assert summary == before


@pytest.mark.parametrize(
    "neuro_name", ["Eeg", "Meg", "IEeg", "Emg", "Spikes", "Fmri", "Fnirs"]
)
def test_data_volume_has_no_inner_heading_and_preserves_modality_counts(
    neuro_name: str,
) -> None:
    validation = StudyValidation(
        event_type="Word",
        start=0,
        stop=1,
        neuro={"name": neuro_name},
        fmri_meta=FmriMetaConfig(n_vertices=1234) if neuro_name == "Fmri" else None,
    )
    events = pd.DataFrame(
        {
            "type": ["Word", "Word", "Word", "Word", "Other"],
            "subject": ["s1", "s1", "s1", "s2", "s1"],
            "timeline": ["t1", "t1", "t2", "t3", "t1"],
            "start": [0.0, 2.0, 0.0, 0.0, 10.0],
            "duration": [0.5, 0.5, 1.0, 1.0, 2.0],
        }
    )
    rendered = _build_data_volume_html(validation, events)
    assert rendered.startswith("<ul>")
    assert "<h3>" not in rendered
    assert "Data Volume" not in rendered
    assert "Target event (example unit):</strong> Word" in rendered
    assert "Total examples:</strong> 4 across 2 participant(s)" in rendered
    assert "Total duration:</strong> 14s" in rendered
    compact = re.sub(r"\s+", "", rendered)
    assert "<td>s1</td><td>2</td><td>3</td>" in compact
    assert "<td>s2</td><td>1</td><td>1</td>" in compact
    if neuro_name == "Fmri":
        assert "Features per example (voxels):</strong> 1,234" in rendered
        assert "~2 examples &times; 1,234 voxels" in rendered
    else:
        assert "Features per example" not in rendered
    assert _build_data_volume_html(validation, events.iloc[0:0]) == ""


@pytest.mark.parametrize(
    "projection, units",
    [("AtlasProjector", "regions"), ("SurfaceProjector", "vertices")],
)
def test_data_volume_preserves_projected_feature_content(
    projection: str, units: str
) -> None:
    validation = StudyValidation(
        event_type="Word",
        start=0,
        stop=1,
        neuro={"name": "Fmri", "projection": {"name": projection}},
        fmri_meta=FmriMetaConfig(n_vertices=1000),
    )
    rendered = _build_data_volume_html(validation, pd.DataFrame({"type": ["Word"]}))
    assert "Total examples:</strong> 1 across 1 participant(s)" in rendered
    assert f"Features per example ({units}):</strong> 1,000" in rendered
    assert f"~1 examples &times; 1,000 {units}" in rendered
    assert "<h3>" not in rendered


def test_data_volume_keeps_target_and_participant_escaping() -> None:
    target = "<Word>&"
    participant = "<participant>&"
    validation = StudyValidation(event_type=target, start=0, stop=1)
    rendered = _build_data_volume_html(
        validation, pd.DataFrame({"type": [target], "subject": [participant]})
    )
    assert target not in rendered
    assert participant not in rendered
    assert html.escape(target) in rendered
    assert html.escape(participant) in rendered
