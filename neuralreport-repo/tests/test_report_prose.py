# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic regressions for concise, config-derived report prose."""

import html
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import _make_synthetic_scores

from neuralreport.config import ConnectivityConfig, StudyValidation
from neuralreport.report import _assemble, _common, _results, connectivity, widgets
from neuralreport.report._common import (
    _analysis_caption,
    _fmri_mesh,
    _resolve_metric,
    _study_design_html,
)
from neuralset.events import study


class _SyntheticStudy:
    @classmethod
    def neuro_types(cls) -> frozenset[str]:
        return frozenset()


def _context(validation: StudyValidation, output_dir: Path) -> _assemble.ReportContext:
    return _assemble.ReportContext.build(
        study_cls=tp.cast(type[study.Study], _SyntheticStudy),
        validation=validation,
        decoding_scores=None,
        encoding_scores=_make_synthetic_scores(n_subjects=2),
        events=pd.DataFrame({"subject": ["s1", "s2"]}),
        study_path=None,
        events_url_map={},
        report_figures=None,
        summary=None,
        output_dir=output_dir,
        served_root=output_dir,
    )


@pytest.mark.parametrize("kind", ["decoding", "encoding"])
@pytest.mark.parametrize("override", [False, True])
def test_analysis_caption_uses_effective_config_and_escapes(
    kind: str, override: bool
) -> None:
    step = (
        {
            "extractor": {"model_name": "facebook/dinov2-small<&>"},
            "model": {"estimator": {"name": "RidgeCV<&>"}},
            "scoring": {"metric_name": "Spearman<&>"},
        }
        if override
        else {}
    )
    validation = StudyValidation.model_validate(
        {
            "event_type": "Image<&>",
            "extractor": {"name": "DefaultFeature"},
            "model": {"estimator": {"name": "DefaultEstimator"}},
            "scoring": {"metric_name": "Pearson r"},
            kind: step,
        }
    )
    caption = _analysis_caption(
        kind,
        "fMRI<&>",
        validation,
        _resolve_metric(getattr(validation, kind), validation),
    )
    feature = "facebook/dinov2-small<&>" if override else "DefaultFeature"
    estimator = "RidgeCV<&>" if override else "DefaultEstimator"
    metric = "Spearman<&>" if override else "Pearson r"
    assert f"<code>{html.escape(feature)}</code>" in caption
    assert f"using <code>{html.escape(estimator)}</code>" in caption
    assert html.escape(metric) in caption
    assert "fMRI&lt;&amp;&gt;" in caption
    assert "Image&lt;&amp;&gt;" in caption
    assert caption.count("<p") == 1
    assert "How to read" not in caption
    if override:
        assert "DefaultFeature" not in caption
        assert "DefaultEstimator" not in caption
        assert "Pearson r" not in caption


def test_encoding_caption_matches_short_description_and_retains_exclusions() -> None:
    validation = StudyValidation.model_validate(
        {
            "event_type": "Image",
            "extractor": {"model_name": "facebook/dinov2-small"},
            "model": {"estimator": {"name": "RidgeCV"}},
            "encoding": {"exclude": "subject == '<subject>'"},
        }
    )
    caption = _analysis_caption("encoding", "fMRI", validation, "Pearson r")
    assert (
        "Predict the fMRI response from <code>facebook/dinov2-small</code> "
        "Image features (Pearson r) using <code>RidgeCV</code>."
    ) in caption
    assert "subject == '<subject>'" in html.unescape(caption)
    assert "decoding and events are unaffected" in caption


@pytest.mark.parametrize("fmri", [False, True])
@pytest.mark.parametrize("matrix_kind", [None, "correlation", "covariance"])
def test_connectivity_section_withholds_fmri_and_keeps_sensor_measure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmri: bool,
    matrix_kind: str | None,
) -> None:
    validation = StudyValidation.model_validate(
        {
            "neuro": {"name": "FmriExtractor" if fmri else "MegExtractor"},
            "connectivity": {"matrix_kind": matrix_kind},
        }
    )
    ctx = _context(validation, tmp_path)

    def add_setup(
        *, add: tp.Any, validation: StudyValidation, fmri: bool, **kwargs: tp.Any
    ) -> None:
        add(
            "Connectivity Setup",
            "Summary",
            connectivity._connectivity_setup_html(
                projection=validation.neuro.get("projection"),
                mesh=None,
                n_dim=4,
                matrix_kind=validation.connectivity.matrix_kind
                or ("correlation" if fmri else "covariance"),
            ),
        )

    monkeypatch.setattr(_results, "_run_connectivity_section", add_setup)
    (section,) = _results._connectivity_section(ctx)
    if fmri:
        assert section["title"] == "Connectivity unavailable"
        assert "node identities cannot be verified" in section["html"]
        return
    effective = matrix_kind or "covariance"
    label = "Pearson correlation" if effective == "correlation" else "Covariance"
    assert label in section["html"]
    assert "4 sensors/channels" in section["html"]
    assert section["html"].count('class="section-description"') == 1


@pytest.mark.parametrize("fmri", [False, True])
@pytest.mark.parametrize("n_participants", [1, 2])
def test_comparison_widget_keeps_panels_without_interpretive_caption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmri: bool,
    n_participants: int,
) -> None:
    extension = ".html" if fmri else ".svg"
    short_ids = ["grand_average", *[f"{i + 1:02d}" for i in range(n_participants)]]
    if n_participants == 2:
        short_ids.append("Raw%20label")
    for short_id in short_ids:
        (tmp_path / f"{short_id}{extension}").write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(
        widgets, "_figure_section_url", lambda *args: (tmp_path, ".cache/encoding")
    )
    fragment = widgets._comparison_widget(
        None,
        "encoding",
        tmp_path,
        fmri=fmri,
        section_title="Encoding",
        n_participants=n_participants,
    )
    assert fragment is not None
    assert "Participant 01" in fragment
    assert f".cache/encoding/01{extension}" in fragment
    assert "Raw%20label" not in fragment
    assert ("unsupported filenames: 1" in fragment) == (n_participants == 2)
    assert "How to read" not in fragment
    assert "Higher values mean" not in fragment
    assert (
        "Grand average" not in fragment
        if n_participants == 1
        else "Grand average" in fragment
    )


@pytest.mark.parametrize("n_participants", [1, 2])
def test_evoked_caption_includes_gfp_and_keeps_widget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_participants: int
) -> None:
    validation = StudyValidation.model_validate({"event_type": "Image<&>", "evoked": {}})
    ctx = _context(validation, tmp_path)
    for short_id in ["grand_average", *[f"{i + 1:02d}" for i in range(n_participants)]]:
        (tmp_path / f"{short_id}.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(
        _common, "_figure_section_url", lambda *args: (tmp_path, ".cache/evoked")
    )
    (section,) = _results._evoked_section(ctx)
    fragment = section["html"]
    assert (
        "Trial-averaged sensor responses time-locked to <code>Image&lt;&amp;&gt;</code> onset. "
        "Global field power (GFP) summarizes field strength across sensors over time.</p>"
        in fragment
    )
    assert fragment.count("Global field power (GFP)") == 1
    assert "extractor's scaling" not in fragment
    assert ".cache/evoked/01.svg" in fragment


@pytest.mark.parametrize("atlas", ["cabnp", "yeo17"])
def test_encoding_network_prose_is_compact_and_keeps_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, atlas: str
) -> None:
    validation = StudyValidation.model_validate(
        {
            "event_type": "Image",
            "neuro": {"name": "FmriExtractor"},
            "encoding": {},
            "fmri_meta": {"space": "fsaverage5", "network_atlas": atlas},
            "scoring": {"metric_name": "Pearson<&>"},
        }
    )
    ctx = _context(validation, tmp_path)
    (tmp_path / "networks.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(_results, "_comparison_widget", lambda *args, **kwargs: "panels")
    monkeypatch.setattr(
        _common, "_figure_section_url", lambda *args: (tmp_path, ".cache/encoding")
    )
    encoding_section, network_section = _results._encoding_section(ctx)
    assert "Predict the fMRI response" in encoding_section["html"]
    assert "panels" in encoding_section["html"]
    fragment = network_section["html"]
    assert "Mean <strong>Pearson&lt;&amp;&gt;</strong>" in fragment
    assert "CAB-NP" in fragment if atlas == "cabnp" else "Yeo-17" in fragment
    assert "pooled over both hemispheres" in fragment
    assert ".cache/encoding/networks.svg" in fragment
    assert "Network key" not in fragment
    assert "chance" not in fragment


def test_study_design_keeps_user_supplied_facts_without_generic_advice() -> None:
    fragment = _study_design_html("Images last <2> seconds.\n\nTwo runs per participant.")
    assert "Images last &lt;2&gt; seconds." in fragment
    assert "Two runs per participant." in fragment
    assert "Expected study design" in fragment
    assert "Use this to check" not in fragment


@pytest.mark.parametrize("matrix_kind", ["correlation", "covariance"])
def test_connectivity_keeps_numeric_network_summary_without_physiological_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matrix_kind: str
) -> None:
    validation = StudyValidation.model_validate(
        {"connectivity": {"matrix_kind": matrix_kind}}
    )
    matrix = np.array(
        [[1, 0.9, 0.1, 0.1], [0.9, 1, 0.1, 0.1], [0.1, 0.1, 1, 0.9], [0.1, 0.1, 0.9, 1]]
    )
    figures = type(
        "SyntheticFigures",
        (),
        {"load_connectivity_matrices": lambda self, subjects: {"s1": matrix}},
    )()
    monkeypatch.setattr(
        "neuralreport.analysis.resolve_sort_order",
        lambda *args, **kwargs: (
            np.arange(4),
            [(0, "A"), (2, "B")],
            np.array([1, 1, 2, 2]),
        ),
    )
    monkeypatch.setattr(connectivity, "_figure_section_url", lambda *args: (None, None))
    monkeypatch.setattr(
        connectivity, "_plot_connectivity_html", lambda *args, **kwargs: "matrix"
    )
    sections: dict[str, str] = {}
    connectivity._run_connectivity_section(
        validation,
        pd.DataFrame({"subject": ["s1"]}),
        lambda title, group, fragment: sections.update({title: fragment}),
        tmp_path,
        figures,
        True,
        "fsaverage5",
        [],
    )
    assert sections["Connectivity Matrix (interactive)"].endswith("matrix")
    assert (
        "Interactive view of the participant-averaged connectivity matrix."
        in sections["Connectivity Matrix (interactive)"]
    )
    fragment = sections["Connectivity: within/between networks"]
    label = "Pearson r" if matrix_kind == "correlation" else "Covariance"
    assert f"Mean within-network {label}" in fragment
    assert "<strong>0.900</strong>" in fragment
    assert "<strong>0.100</strong>" in fragment
    assert "<strong>0.800</strong>" in fragment
    assert "2 networks" in fragment
    combined = "".join(sections.values())
    for claim in [
        "physiologically",
        "block-diagonal",
        "canonical",
        "confirms",
        "How to read",
    ]:
        assert claim not in combined


@pytest.mark.parametrize("target_type", ["categorical", "continuous"])
def test_connectivity_prediction_keeps_method_score_and_cohort_without_advice(
    target_type: str,
) -> None:
    conn_cfg = ConnectivityConfig.model_validate(
        {"target_field": "target<&>", "target_type": target_type}
    )
    pred = {
        "score": 0.7,
        "score_std": 0.1,
        "subjects": ["s1", "s2", "s3"],
        "class_names": ["a<&>", "b"],
    }
    fragment = connectivity._prediction_summary_html(conn_cfg, pred, 4)
    assert "target&lt;&amp;&gt;" in fragment
    assert "6 unique edges" in fragment
    assert "4×4 functional-connectivity matrix" in fragment
    assert "<strong>0.700 ± 0.100</strong>" in fragment
    assert "n = 3 participants" in fragment
    if target_type == "categorical":
        assert "logistic regression" in fragment
        assert "Balanced accuracy" in fragment
        assert "chance = 0.500" in fragment
        assert "a&lt;&amp;&gt;" in fragment
    else:
        assert "ridge regression" in fragment
        assert "R²" in fragment
    for claim in [
        "carries information",
        "separate the groups",
        "guessing",
        "no predictive signal",
    ]:
        assert claim not in fragment


def test_connectivity_prediction_retains_nonfinite_diagnostic() -> None:
    config = ConnectivityConfig(target_field="group", target_type="categorical")
    pred = {"score": np.nan, "score_std": np.nan, "subjects": ["s1", "s2"]}
    fragment = connectivity._prediction_summary_html(config, pred, 4)
    assert "could not be computed for the 2 available participants" in fragment
    assert "No score is reported" in fragment
    assert "nan ± nan" not in fragment


@pytest.mark.parametrize("metadata", [None, {"space": "MNI152NLin2009cAsym"}])
def test_hand_authored_schaefer_uses_fine_mesh_without_downloads(
    metadata: dict[str, str] | None,
) -> None:
    validation = StudyValidation.model_validate(
        {
            "neuro": {
                "name": "FmriExtractor",
                "projection": {
                    "name": "AtlasProjector",
                    "atlas": "schaefer_2018",
                    "atlas_kwargs": {"n_rois": 1000},
                },
            },
            "fmri_meta": metadata,
        }
    )
    assert _fmri_mesh(validation) == "fsaverage5"


@pytest.mark.parametrize(
    "neuro,metadata,mesh",
    [
        ({"name": "MegExtractor"}, None, None),
        ({"name": "FmriExtractor"}, None, None),
        ({"name": "FmriExtractor"}, {"space": "custom"}, None),
        (
            {
                "name": "FmriExtractor",
                "projection": {"name": "SurfaceProjector", "mesh": "fsaverage6"},
            },
            {"space": "fsaverage6"},
            "fsaverage6",
        ),
    ],
)
def test_schaefer_fix_preserves_other_mesh_routes(
    neuro: dict[str, tp.Any], metadata: dict[str, str] | None, mesh: str | None
) -> None:
    validation = StudyValidation.model_validate({"neuro": neuro, "fmri_meta": metadata})
    assert _fmri_mesh(validation) == mesh
