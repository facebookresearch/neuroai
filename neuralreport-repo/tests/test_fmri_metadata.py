# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Acquisition TR and scientific projection must not be confused with stimuli."""

import copy
import types

import pandas as pd
import pytest

from neuralreport.config import StudyValidation
from neuralreport.report.fmri_metadata import fmri_metadata_rows
from neuralreport.report.overview import _build_overview_html


def validation(projection=None, **neuro):
    config = {"name": "FmriExtractor", "frequency": "native", **neuro}
    if projection is not None:
        config["projection"] = projection
    return StudyValidation.model_validate(
        {"neuro": config, "fmri_meta": {"space": "MNI", "n_vertices": 1000}}
    )


def atlas(n=1000):
    return {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": n},
    }


@pytest.mark.parametrize("n", [100, 1000])
def test_schaefer_labels_scientific_parcels_and_display(n):
    v = validation(atlas(n))
    rows = dict(fmri_metadata_rows(v, fallback_frequency=1 / 1.49))
    assert rows["Projection"] == f"Schaefer-2018 ({n} cortical parcels)"
    assert "fsaverage5 (20,484 vertices)" in rows["Display surface"]
    assert "display only" in rows["Display surface"]
    assert rows["fMRI TR"] == "1.49 s (BOLD sampling: 0.671 Hz)"
    assert "Analysis sampling rate" not in rows


def test_surface_is_labelled_with_bilateral_vertex_count():
    v = validation({"name": "SurfaceProjector", "mesh": "fsaverage5"})
    v.fmri_meta.space = "fsaverage5"
    rows = dict(fmri_metadata_rows(v, fallback_frequency=1 / 1.49))
    assert rows["Projection"] == "fsaverage5 (20,484 vertices)"
    assert "Display surface" not in rows


def test_TR_uses_selected_bold_not_video_audio_or_declared_override():
    v = validation(atlas(), query="space == 'MNI'", frequency=0.5)
    v.fmri_meta.tr = 999.0
    events = pd.DataFrame(
        {
            "type": ["Fmri", "Fmri", "Video", "Audio"],
            "space": ["MNI", "fsaverage5", "MNI", "MNI"],
            "frequency": [1 / 1.49, 0.4, 60, 48000],
        }
    )
    rows = dict(fmri_metadata_rows(v, events))
    assert rows["fMRI TR"].startswith("1.49 s")
    assert rows["BOLD source space"] == "MNI"
    assert rows["Analysis sampling rate"].startswith("0.5 Hz")
    assert "acquisition TR" in rows["Analysis sampling rate"]


def test_multiple_TRs_are_not_hidden_as_one_rate():
    events = pd.DataFrame(
        {"type": ["Fmri"] * 4, "frequency": [1 / 1.49, 0.5, 0.5, float("nan")]}
    )
    rows = dict(fmri_metadata_rows(validation(atlas()), events))
    assert rows["fMRI TR"] == "1.49 s, 2 s (varies across recordings)"


def test_missing_invalid_rates_are_not_invented():
    events = pd.DataFrame(
        {"type": ["Fmri"] * 4, "frequency": [0, -1, float("nan"), "bad"]}
    )
    assert dict(fmri_metadata_rows(validation(), events))["fMRI TR"] == "Not available"
    assert "Display surface" not in dict(fmri_metadata_rows(validation(), events))


def test_video_acquisition_and_feature_rates_are_separate_from_TR():
    v = validation(atlas())
    v.event_type = "Video"
    v.extractor = {
        "name": "ToStatic",
        "extractor": {"name": "HuggingFaceVideo", "frequency": 2.0},
    }
    frame = pd.DataFrame(
        {"type": ["Fmri", "Video", "Audio"], "frequency": [1 / 1.49, 60, 48000]}
    )
    rows = dict(fmri_metadata_rows(v, frame))
    assert rows["fMRI TR"].startswith("1.49 s")
    assert rows["Video frame rate"] == "60 fps"
    assert rows["Feature sampling rate"] == "2 Hz (before clip pooling)"
    assert "Audio sample rate" not in rows


def test_audio_rate_is_task_local():
    v = validation(atlas())
    v.event_type = "Audio"
    frame = pd.DataFrame(
        {"type": ["Fmri", "Audio", "Video"], "frequency": [0.5, 48000, 60]}
    )
    rows = dict(fmri_metadata_rows(v, frame))
    assert rows["Audio sample rate"] == "48000 Hz"
    assert "Video frame rate" not in rows


def test_metadata_TR_fallback_and_no_mutation():
    v = validation(atlas())
    v.fmri_meta.tr = 2.0
    before = copy.deepcopy(v.model_dump())
    assert dict(fmri_metadata_rows(v))["fMRI TR"] == "2 s (BOLD sampling: 0.5 Hz)"
    assert v.model_dump() == before


def test_non_fmri_gets_no_new_metadata_fields():
    v = StudyValidation.model_validate({"neuro": {"name": "MegExtractor"}})
    assert fmri_metadata_rows(v, fallback_frequency=1000) == []


def _study():
    info = types.SimpleNamespace(
        frequency=1 / 1.49, num_subjects=3, num_timelines=10, data_shape=(1000, 100)
    )
    return types.SimpleNamespace(
        _info=info,
        aliases=(),
        url="",
        licence="",
        description="Synthetic fMRI",
        neuro_types=lambda: {"Fmri"},
    )


def test_overview_exposes_projection_and_TR_not_ambiguous_sampling():
    page = _build_overview_html(_study(), validation(atlas()), events=None)
    assert "fMRI TR" in page and "1.49 s" in page
    assert "Schaefer-2018 (1000 cortical parcels)" in page
    assert "Display surface" in page
    assert "Sampling rate" not in page


def test_unknown_atlas_count_not_assumed_and_labels_escaped():
    v = validation({"name": "AtlasProjector", "atlas": "schaefer_2018"})
    v.fmri_meta.n_vertices = None
    assert "count not specified" in dict(fmri_metadata_rows(v))["Projection"]
    v.neuro["projection"]["atlas"] = "<script>alert(1)</script>"
    page = _build_overview_html(_study(), v, events=None)
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
