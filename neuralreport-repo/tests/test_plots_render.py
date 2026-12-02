# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt
from plotly import graph_objects as go

from neuralreport import config
from neuralreport.plots import _common, connectivity, diagnostics, fmri
from neuralreport.plots.events import _events_browser_html
from neuralreport.report._common import _fmri_mesh


def test_symmetric_limit_robust_and_fallbacks() -> None:
    assert connectivity._symmetric_limit(np.array([])) == 1.0
    assert connectivity._symmetric_limit(np.zeros(10)) == 1.0
    arr = np.concatenate([np.full(99, 0.5), np.array([100.0])])
    msg = "a percentile resists the single large outlier"
    assert connectivity._symmetric_limit(arr, percentile=90.0) == 0.5, msg


def test_plot_connectivity() -> None:
    m = np.random.default_rng(0).standard_normal((6, 6))
    m = (m + m.T) / 2.0
    ticks = [(0, "LH"), (3, "RH")]
    fig = connectivity._plot_connectivity_matrix(
        m, np.arange(6), ticks, title="conn", vmin=-1, vmax=1
    )
    assert isinstance(fig, plt.Figure)
    assert fig.axes, "a heatmap axis"
    plt.close(fig)
    html = connectivity._plot_connectivity_html(
        m, np.arange(6), ticks, title="c", vmin=-1, vmax=1
    )
    assert "<div" in html and "plotly" in html.lower(), "embeddable"
    assert '"autosize":true' in html and "max-width:680px" in html
    assert "var(--responsive-plot-height, 680px)" in html


def test_responsive_plot_html_does_not_mutate_figure() -> None:
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))
    fig.update_layout(width=400, height=300, autosize=False)
    original = fig.to_json()
    text = _common._responsive_plot_html(fig, max_size=(560, 520))
    assert fig.to_json() == original
    assert "max-width:560px" in text
    assert "<style>" not in text


def test_split_hemi_halves() -> None:
    lh, rh = fmri._split_hemi(np.arange(10))
    np.testing.assert_array_equal(lh, np.arange(5))
    np.testing.assert_array_equal(rh, np.arange(5, 10))


def test_expand_parcels_to_vertices_scatters_and_zeros_background() -> None:
    parcel_scores = np.array([10.0, 20.0, 30.0])
    vertex_parcels = np.array([0, 1, 2, 2, 3, 0])
    out = fmri._expand_parcels_to_vertices(parcel_scores, vertex_parcels)
    msg = "1-based parcel indices, 0 the background"
    np.testing.assert_array_equal(out, [0.0, 10.0, 20.0, 20.0, 30.0, 0.0], err_msg=msg)
    oob = fmri._expand_parcels_to_vertices(parcel_scores, np.array([5, -1, 1]))
    msg = "out-of-range indices stay background, without raising"
    np.testing.assert_array_equal(oob, [0.0, 0.0, 10.0], err_msg=msg)


def _fmri_validation(space: str, projection: dict) -> config.StudyValidation:
    return config.StudyValidation(
        event_type="Word",
        start=0.0,
        stop=12.0,
        neuro={"name": "FmriExtractor", "projection": projection},
        fmri_meta=config.FmriMetaConfig(space=space),
    )


def test_fmri_mesh_schaefer_targets_fine_surface() -> None:
    schaefer = {
        "name": "AtlasProjector",
        "atlas": "schaefer_2018",
        "atlas_kwargs": {"n_rois": 1000},
    }
    surface = {"name": "SurfaceProjector", "mesh": "fsaverage5"}
    msg = "a Schaefer atlas renders its parcels on the fine fsaverage5"
    assert _fmri_mesh(_fmri_validation("MNI / schaefer_2018", schaefer)) == (
        "fsaverage5"
    ), msg
    msg = "the actual SurfaceProjector mesh wins over the source template"
    assert _fmri_mesh(_fmri_validation("MNI152NLin2009cAsym", surface)) == (
        "fsaverage5"
    ), msg
    msg = "a native surface space is kept"
    assert _fmri_mesh(_fmri_validation("fsaverage5", surface)) == "fsaverage5", msg


def test_resolve_surface_scale() -> None:
    scores = np.linspace(-1.0, 1.0, 101)
    vmax, thr = fmri._resolve_surface_scale(scores, threshold="75%", vmax_percentile=99.0)
    assert vmax > 0
    assert thr is not None and 0 < thr < vmax
    assert fmri._resolve_surface_scale(scores, threshold=None)[1] is None
    assert fmri._resolve_surface_scale(np.array([]), threshold="50%") == (1.0, None)
    _, thr = fmri._resolve_surface_scale(np.array([0.1, 0.2, 0.3]), threshold=10.0)
    assert thr is None, "a threshold at or above vmax would blank the map"


def test_events_browser_html_embeds_manifest_and_options() -> None:
    manifest = {
        "01": [{"i": 0, "label": "ses-01", "url": ".cache/a.parquet"}],
        "02": [{"i": 0, "label": "ses-01", "url": ".cache/b.parquet"}],
    }
    html = _events_browser_html(manifest, scored_type="Word", neural_types=["Meg"])
    assert 'value="01"' in html and 'value="02"' in html
    msg = "the config travels in the Alpine mount, not an inline global"
    assert 'x-data="eventsBrowser(' in html, msg
    assert "__EVENTS_BROWSER_CONFIG__" not in html, msg
    assert "data-events-browser=" not in html, msg
    msg = "elements are reached by x-ref, not per-instance ids"
    assert 'x-ref="table"' in html and 'x-ref="slider"' in html, msg
    assert ".cache/a.parquet" in html
    assert "Word" in html
    assert 'value="01" selected' in html, "the first participant by default"


def test_plot_drop_grid_marks_bads_and_excluded() -> None:
    fig = diagnostics._plot_drop_grid(
        participant_channels={"s1": ["C1", "C2"], "s2": ["C1", "C2"]},
        participant_bads={"s1": ["C2"]},
        excluded_participants=["s2"],
        all_participants=["s1", "s2"],
    )
    assert isinstance(fig, plt.Figure)
    img = fig.axes[0].images[0].get_array()
    assert img is not None
    assert img.shape == (2, 2), "2 participants x 2 channels"
    assert (img[1, :] == 1.0).all(), "the excluded s2 (sorted second): a full row"
    plt.close(fig)


def test_plot_confusion_html_reports_balanced_accuracy() -> None:
    cm = np.array([[5, 1], [2, 4]])
    html = diagnostics._plot_confusion_html(
        cm, ["A & B", "C < D"], balanced_accuracy=0.75, per_class_accuracy=[0.83, 0.67]
    )
    assert "A &amp; B" in html and "C &lt; D" in html
    assert "<div" in html
    assert "balanced accuracy = 75.0%" in html
    assert '"autosize":true' in html and "max-width:560px" in html
    assert "var(--responsive-plot-height, 520px)" in html


def test_plot_actual_vs_predicted_html_reports_r2() -> None:
    avp = {
        "actual": [0.0, 1.0, 2.0, 3.0],
        "predicted": [0.1, 0.9, 2.1, 2.8],
        "subjects": ["s0", "s1", "s2", "s3"],
        "r2": 0.95,
    }
    html = diagnostics._plot_actual_vs_predicted_html(avp, value_name="age")
    assert "<div" in html
    assert "R" in html and "0.95" in html
    assert "Actual age" in html
    assert '"autosize":true' in html and "max-width:600px" in html
    assert "var(--responsive-plot-height, 560px)" in html


def test_surface_failure_does_not_render_exception_details(monkeypatch, caplog) -> None:
    def unconfigured_mesh(_mesh):
        raise ValueError("Configuration & mesh unavailable")

    monkeypatch.setattr("nilearn.datasets.load_fsaverage", unconfigured_mesh)
    fragment = fmri._fmri_surface_stat_html(np.ones(6))
    assert fragment == "<p><em>Surface stat map unavailable.</em></p>"
    assert "Configuration & mesh unavailable" in caplog.text
