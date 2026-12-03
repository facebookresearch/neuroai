# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json

import exca
import numpy as np
import pandas as pd
import pydantic
import pytest
import xarray as xr
from test_router import _fmri_events, _subject_label_events

from neuralreport import config, connectivity_analysis, plots, router
from neuralreport.figures import model
from neuralreport.figures._panels import _fmri_brain_panel_files, _surface_spatial
from neuralreport.report import _fmri_mesh
from neuralreport.report.data_volume import _build_data_volume_html
from neuralreport.report.fmri_metadata import fmri_metadata_rows
from neuralreport.router.build import _available_fmri_spaces
from neuralset.events.etypes import Fmri


def test_full_resolution_fsaverage_overview_coarsens_both_hemispheres() -> None:
    n_hemi = 163842
    values = np.repeat([0.2, 0.8], n_hemi)
    full = _surface_spatial(values, "fsaverage7", "Pearson r")
    assert full is not None and full == _surface_spatial(values, "fsaverage", "Pearson r")
    payload = json.loads(full)
    assert payload["mesh"] == "fsaverage5"
    assert payload["values"] == [0.2] * 10242 + [0.8] * 10242


@pytest.mark.parametrize("yeo_networks", [7, 17])
@pytest.mark.parametrize("mapping", [False, True])
def test_source_parcellation_follows_events_not_study_name(yeo_networks, mapping):
    spec = {"atlas": "Schaefer18", "parcel": f"100Par{yeo_networks}Net"}
    if not mapping:
        spec = "&".join(f"{key}={value}" for key, value in spec.items())
    events = _fmri_events(["MNI152NLin2009cAsym"])
    events["spec"] = pd.Series([spec, None], dtype=object)
    for route in (router.select, router.select_all):
        validation = route(events, "UnlistedParcelStudy")
        assert "projection" not in validation.neuro
        assert validation.neuro["padding"] == "auto"
        assert validation.fmri_meta.parcellation == config.FmriParcellation(
            n_rois=100, yeo_networks=yeo_networks
        )
        assert validation.fmri_meta.n_vertices == 100
        assert _fmri_mesh(validation) == "fsaverage5"


def test_source_parcellation_stays_out_of_sibling_volume():
    events = _fmri_events(["MNI152NLin2009cAsym"])
    validation = router.select(events, "Gifford2025AlgonautsBold")
    assert validation.neuro["projection"]["name"] == "AtlasProjector"
    assert validation.fmri_meta.parcellation is None
    assert _fmri_mesh(validation) == "fsaverage5"


@pytest.mark.parametrize(
    "spec",
    [
        "atlas=other&parcel=1000Par7Net",
        {"atlas": "other", "parcel": "1000Par7Net"},
        "atlas=Schaefer%31%38&parcel=1000Par7Net",
    ],
)
def test_unknown_source_atlas_is_not_assumed_to_be_gifford(spec):
    events = _fmri_events(["MNI152NLin2009cAsym"])
    events["spec"] = pd.Series([spec, None], dtype=object)
    validation = router.select(events, "Gifford2025Algonauts")
    assert validation.fmri_meta.parcellation is None
    assert _fmri_mesh(validation) is None


@pytest.mark.parametrize("parcel", ["3Par7Net", "100Par9Net", "reversed", ""])
def test_unsupported_source_order_fails_before_rendering(parcel):
    events = _fmri_events(["MNI152NLin2009cAsym"]).assign(
        spec=f"atlas=Schaefer18&parcel={parcel}"
    )
    with pytest.raises(router.RouteError, match="source parcel order"):
        router.select(events, "UnlistedParcelStudy")


def test_inconsistent_source_orders_are_not_averaged():
    events = _fmri_events(["MNI152NLin2009cAsym", "MNI152NLin2009cAsym"])
    events["spec"] = None
    idx = events.index[events.type == "Fmri"]
    events.loc[idx, "spec"] = [
        "atlas=Schaefer18&parcel=100Par7Net",
        "atlas=Schaefer18&parcel=100Par17Net",
    ]
    with pytest.raises(router.RouteError, match="inconsistent source parcellations"):
        router.select(events, "UnlistedParcelStudy")


@pytest.mark.parametrize(
    "selection",
    [
        {"mesh": "fsaverage5"},
        {"fmri_projection": "fs5"},
        {"fmri_projection": "schaefer1000"},
    ],
)
def test_source_parcels_cannot_be_reprojected(selection):
    events = _fmri_events(["MNI152NLin2009cAsym"]).assign(
        spec="atlas=Schaefer18&parcel=100Par7Net"
    )
    with pytest.raises(router.RouteError, match="already has reduced fMRI features"):
        router.select(events, "UnlistedParcelStudy", **selection)


@pytest.mark.parametrize("yeo_networks", [7, 17])
@pytest.mark.parametrize("projected", [False, True])
def test_source_and_projected_parcels_share_rendering_api(
    monkeypatch, yeo_networks, projected
):
    labels = np.resize([0, 1, 100, 100, 2, 0], 2 * 10242)
    calls = []
    rendered = []

    def label_map(mesh, n_rois, yeo_networks):
        calls.append((mesh, n_rois, yeo_networks))
        return labels

    def surface(vec, **kwargs):
        rendered.append(vec.copy())
        return "<svg>synthetic test map</svg>"

    monkeypatch.setattr(
        connectivity_analysis, "get_schaefer_parcel_vertex_map", label_map
    )
    monkeypatch.setattr(plots, "_fmri_surface_stat_html", surface)
    monkeypatch.setattr(
        plots, "_fmri_network_bar_brain_svg", lambda vec, **kwargs: "<svg/>"
    )
    data = np.arange(200, dtype=float).reshape(2, 100) / 1000
    scores = xr.DataArray(data, dims=("subject", "dim"), coords={"subject": ["a", "b"]})
    # Two lags that average back to ``data``; a peak-lag read would double it.
    scores = xr.concat([scores * 0, scores * 2], dim="lag")
    projection = (
        {
            "name": "AtlasProjector",
            "atlas": "schaefer_2018",
            "atlas_kwargs": {"n_rois": 100, "yeo_networks": yeo_networks},
        }
        if projected
        else None
    )
    files = _fmri_brain_panel_files(
        scores,
        mesh="fsaverage5",
        all_participants=["a", "b"],
        participant_short_id={"a": "01", "b": "02"},
        metric="Pearson r",
        section_title="Encoding",
        network_atlas="yeo17",
        projection=projection,
        parcellation=None
        if projected
        else config.FmriParcellation(n_rois=100, yeo_networks=yeo_networks),
    )
    assert calls == [("fsaverage5", 100, yeo_networks)]
    assert set(files) == {
        "grand_average.html",
        "01.html",
        "02.html",
        "networks.svg",
        "spatial.json",
    }
    for actual, original in zip(rendered, [data.mean(axis=0), data[0], data[1]]):
        np.testing.assert_array_equal(actual, np.r_[0, original][labels])
    with pytest.raises(ValueError, match="100 parcels expected"):
        _fmri_brain_panel_files(
            scores.isel(dim=slice(0, 99)),
            mesh="fsaverage5",
            all_participants=["a", "b"],
            participant_short_id={"a": "01", "b": "02"},
            metric="r",
            section_title="Encoding",
            projection=projection,
            parcellation=None if projected else config.FmriParcellation(n_rois=100),
        )


def test_source_parcel_counts_render_as_regions():
    validation = router.select(_fmri_events(["custom"]), "Gifford2025Algonauts")
    rendered = _build_data_volume_html(
        validation, pd.DataFrame({"type": [validation.event_type]})
    )
    assert "Features per example (regions):</strong> 1,000" in rendered
    assert "~1 examples &times; 1,000 regions" in rendered
    assert "voxels" not in rendered


@pytest.mark.parametrize("n_rois", [0, -100, 3, 1100])
def test_parcellation_only_accepts_available_schaefer_resolutions(n_rois):
    with pytest.raises(pydantic.ValidationError):
        config.FmriParcellation(n_rois=n_rois)


def test_parcellation_metadata_survives_json_roundtrip():
    validation = router.select(_fmri_events(["custom"]), "Gifford2025Algonauts")
    restored = config.StudyValidation.model_validate_json(validation.model_dump_json())
    assert restored.fmri_meta.parcellation == validation.fmri_meta.parcellation
    assert _fmri_mesh(restored) == "fsaverage5"


def test_source_parcels_cannot_reenter_connectivity_projection():
    events = _subject_label_events(["control", "clinical"] * 3).assign(
        spec="atlas=Schaefer18&parcel=1000Par7Net"
    )
    with pytest.raises(router.RouteError, match="cannot reproject reduced source"):
        router.select(events, "UnlistedParcelStudy")


@pytest.mark.parametrize("spec", ["atlas", "atlas=", {"atlas": ""}])
def test_empty_atlas_tokens_do_not_claim_reduced_source(spec):
    events = _fmri_events(["MNI152NLin2009cAsym"])
    events["spec"] = pd.Series([spec, None], dtype=object)
    validation = router.select(events, "UnlistedParcelStudy")
    assert validation.neuro["projection"]["name"] == "AtlasProjector"
    assert validation.fmri_meta.parcellation is None


def test_report_figures_requires_declared_source_parcel_order(monkeypatch):
    from neuralset.extractors import FmriExtractor

    validation = router.select(_fmri_events(["custom"]), "Gifford2025Algonauts")
    rf = model.ReportFigures(
        validation=validation,
        fmri=True,
        mesh=_fmri_mesh(validation),
        neuro_extractor=FmriExtractor(query="space == 'custom'"),
    )
    scores = xr.DataArray(
        np.zeros((1, 1000)), dims=("subject", "dim"), coords={"subject": ["a"]}
    )
    monkeypatch.setattr(model.ReportFigures, "_scores", lambda self, section: scores)
    monkeypatch.setattr(model.ReportFigures, "_union_participants", lambda self: ["a"])
    event = Fmri(
        filepath="synthetic.hdf5",
        timeline="a",
        subject="a",
        start=0,
        duration=1,
        frequency=1,
    )
    events = pd.DataFrame([event.to_dict()])
    monkeypatch.setattr(
        model.ReportFigures, "_encoding_source_events", lambda self: (events, set())
    )
    captured = {}

    def panel(scores, **kwargs):
        captured.update(kwargs)
        return {"grand_average.html": "synthetic fixture"}

    monkeypatch.setattr(model, "_fmri_brain_panel_files", panel)
    assert rf._comparison_files("encoding") == {}, (
        "correct width alone does not establish order"
    )
    events["spec"] = "atlas=Schaefer18&parcel=1000Par7Net"
    assert rf._comparison_files("encoding") == {"grand_average.html": "synthetic fixture"}
    assert captured["projection"] is None
    assert captured["parcellation"] == validation.fmri_meta.parcellation
    assert captured["mesh"] == "fsaverage5"


@pytest.mark.parametrize("yeo_networks", [7, 17])
def test_source_parcellation_is_named_separately_from_display_mesh(yeo_networks):
    validation = config.StudyValidation(
        neuro={"name": "FmriExtractor"},
        event_type="Image",
        fmri_meta=config.FmriMetaConfig(
            space="MNI152NLin2009cAsym",
            parcellation=config.FmriParcellation(n_rois=1000, yeo_networks=yeo_networks),
        ),
    )
    rows = dict(fmri_metadata_rows(validation))
    assert rows["Projection"] == "Native feature space (unprojected)"
    assert (
        rows["Source parcellation"]
        == f"Schaefer-2018 (1,000 cortical parcels; Yeo-{yeo_networks} order)"
    )
    assert (
        rows["Display surface"]
        == "fsaverage5 (20,484 vertices) — display only; parcel scores unchanged"
    )
    rendered = _build_data_volume_html(validation, pd.DataFrame({"type": ["Image"]}))
    assert "Features per example (regions):</strong> 1,000" in rendered


@pytest.mark.parametrize("space", ["fsaverage", "fsaverage5", "fsaverage6"])
def test_unknown_source_atlas_on_surface_reference_fails_closed(space):
    events = _fmri_events([space]).assign(spec="atlas=other&parcel=100Par7Net")
    with pytest.raises(router.RouteError, match="cannot be rendered as surface vertices"):
        router.select(events, "UnlistedParcelStudy")
    parcels = router.select(
        _fmri_events([space]).assign(spec="atlas=Schaefer18&parcel=100Par7Net"),
        "UnlistedParcelStudy",
    )
    assert parcels.fmri_meta.n_vertices == 100
    assert _fmri_mesh(parcels) == "fsaverage5"


def test_source_parcellation_variant_changes_figure_cache_identity():
    identities = []
    for yeo_networks in (7, 17):
        validation = router.select(
            _fmri_events(["MNI152NLin2009cAsym"]).assign(
                spec=f"atlas=Schaefer18&parcel=100Par{yeo_networks}Net"
            ),
            "UnlistedParcelStudy",
        )
        step = model.ReportFigures(
            validation=validation, fmri=True, mesh=_fmri_mesh(validation)
        )._render_step("encoding")
        identities.append(
            exca.ConfDict.from_model(step, uid=True, exclude_defaults=True).to_uid()
        )
    assert identities[0] != identities[1]


@pytest.mark.parametrize("atlas", ["Schaefer%31%38", "Schaefer18+"])
def test_opaque_source_atlas_cannot_claim_a_known_parcellation(atlas):
    events = _fmri_events(["MNI152NLin2009cAsym"]).assign(
        spec=f"atlas={atlas}&parcel=1000Par7Net"
    )
    validation = router.select(events, "UnlistedParcelStudy")
    assert validation.fmri_meta.parcellation is None
    assert _fmri_mesh(validation) is None


@pytest.mark.parametrize("declared", [False, True], ids=["inferred", "declared"])
@pytest.mark.parametrize("normalized", [False, True], ids=["raw", "normalized"])
def test_parcellated_recording_rows_activate_source_parcel_rendering(
    tmp_path, monkeypatch, declared, normalized
):
    filename = tmp_path / "synthetic_bold.nii.gz"
    filename.touch()
    values = np.arange(1000, dtype=np.float32)
    row = dict(
        type="Fmri",
        filepath=str(filename),
        timeline="synthetic",
        subject="synthetic",
        start=0.0,
        duration=4.0,
        frequency=0.5,
    )
    if declared:
        row.update(
            space="MNI152NLin2009cAsym",
            spec={"atlas": "Schaefer18", "parcel": "1000Par7Net"},
        )
    parsed = Fmri.from_dict(row).to_dict()
    assert parsed["space"] == ("MNI152NLin2009cAsym" if declared else "custom")
    assert parsed["spec"] == ("atlas=Schaefer18&parcel=1000Par7Net" if declared else None)
    if normalized:
        row = parsed
    recordings = pd.DataFrame([parsed])
    events = pd.DataFrame(
        [row, dict(type="Image", timeline="synthetic", subject="synthetic", start=1.0)]
    )
    spaces = ["MNI152NLin2009cAsym"] if declared else ["custom"] if normalized else []
    assert _available_fmri_spaces(events) == spaces
    labels = np.resize([0, 1, 1000, 2, 0], 2 * 10242)
    rendered = []

    def label_map(mesh, n_rois, yeo_networks):
        assert (mesh, n_rois, yeo_networks) == ("fsaverage5", 1000, 7)
        return labels

    def surface(vec, **kwargs):
        rendered.append(vec.copy())
        return "<svg>synthetic loader fixture</svg>"

    monkeypatch.setattr(
        connectivity_analysis, "get_schaefer_parcel_vertex_map", label_map
    )
    monkeypatch.setattr(plots, "_fmri_surface_stat_html", surface)
    scores = xr.DataArray(
        values[None, :], dims=("subject", "dim"), coords={"subject": ["synthetic"]}
    )
    for route in (router.select, router.select_all):
        validation = route(events, "Gifford2025Algonauts")
        assert recordings.query(validation.neuro["query"])["filepath"].tolist() == [
            parsed["filepath"]
        ]
        assert validation.fmri_meta.parcellation == config.FmriParcellation(
            n_rois=1000, yeo_networks=7
        )
        assert validation.fmri_meta.n_vertices == 1000
        assert "projection" not in validation.neuro
        assert _fmri_mesh(validation) == "fsaverage5"
        files = _fmri_brain_panel_files(
            scores,
            mesh=_fmri_mesh(validation),
            all_participants=["synthetic"],
            participant_short_id={"synthetic": "01"},
            metric="r",
            section_title="Encoding",
            parcellation=validation.fmri_meta.parcellation,
        )
        assert set(files) == {"grand_average.html", "01.html", "spatial.json"}
    for vec in rendered:
        np.testing.assert_array_equal(vec, np.r_[0, values][labels])


@pytest.mark.parametrize("parcel", ["reversed", "1000Par9Net"])
def test_gifford_fallback_never_overrides_explicit_wrong_source_order(parcel):
    events = _fmri_events(["MNI152NLin2009cAsym"]).assign(
        spec=f"atlas=Schaefer18&parcel={parcel}"
    )
    with pytest.raises(router.RouteError, match="source parcel order"):
        router.select(events, "Gifford2025Algonauts")


def test_gifford_declared_source_variant_wins_over_fallback():
    events = _fmri_events(["MNI152NLin2009cAsym"]).assign(
        spec="atlas=Schaefer18&parcel=1000Par17Net"
    )
    validation = router.select(events, "Gifford2025Algonauts")
    assert validation.fmri_meta.parcellation == config.FmriParcellation(
        n_rois=1000, yeo_networks=17
    )


def test_gifford_fallback_is_exact_study_only():
    events = _fmri_events(["MNI152NLin2009cAsym"])
    validation = router.select(events, "Gifford2025AlgonautsOther")
    assert validation.fmri_meta.parcellation is None
    assert validation.neuro["projection"]["name"] == "AtlasProjector"


@pytest.mark.parametrize("space", ["MNI152NLin2009cAsym", "fsaverage5", "T1w"])
def test_gifford_declared_space_is_not_replaced_by_default(space):
    validation = router.select(_fmri_events([space]), "Gifford2025Algonauts")
    assert validation.neuro["query"] == f"space == {space!r}"


def test_gifford_explicit_space_override_remains_authoritative():
    events = _fmri_events(["MNI152NLin2009cAsym", "custom"])
    validation = router.select(events, "Gifford2025Algonauts", from_space="custom")
    assert validation.neuro["query"] == "space == 'custom'"


def test_gifford_missing_space_preserves_declared_atlas_and_order():
    events = _fmri_events(["custom"]).assign(
        space=None, spec="atlas=Schaefer18&parcel=1000Par17Net"
    )
    validation = router.select(events, "Gifford2025Algonauts")
    assert validation.neuro["query"] == "space == 'custom'"
    assert validation.fmri_meta.parcellation == config.FmriParcellation(
        n_rois=1000, yeo_networks=17
    )
    unknown = router.select(
        events.assign(spec="atlas=other&parcel=1000Par7Net"), "Gifford2025Algonauts"
    )
    assert unknown.fmri_meta.parcellation is None
    assert _fmri_mesh(unknown) is None
    with pytest.raises(router.RouteError, match="source parcel order"):
        router.select(
            events.assign(spec="atlas=Schaefer18&parcel=reversed"), "Gifford2025Algonauts"
        )
