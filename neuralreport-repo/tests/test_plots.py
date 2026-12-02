# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import types
import typing as tp
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from helpers import (
    DISCOVERED,
    _device_frame_opm_info,
    _make_synthetic_scores,
    _triaxial_opm_info,
)
from lxml import html as lxml_html
from mne.channels.layout import _find_topomap_coords
from mne.defaults import HEAD_SIZE_DEFAULT

import neuralreport
from neuralreport import StudyValidation, plots
from neuralreport import evoked as evoked_mod
from neuralreport.builders import _build_neuro_extractor
from neuralreport.config import DecodingConfig
from neuralreport.figures import _panels
from neuralreport.plots import encoding
from neuralreport.plots.decoding import _chance_label
from neuralreport.plots.fmri import _expand_parcels_to_vertices
from neuralset.events import study


def test_expand_parcels_to_vertices_spreads_and_masks() -> None:
    parcel_scores = np.array([0.1, 0.2, 0.3])
    vertex_labels = np.array([1, 2, 2, 0, 3, 9])
    out = _expand_parcels_to_vertices(parcel_scores, vertex_labels)
    assert out[0] == pytest.approx(0.1)
    assert out[1] == pytest.approx(0.2)
    assert out[2] == pytest.approx(0.2)
    assert out[3] == 0, "the medial wall is zero"
    assert out[4] == pytest.approx(0.3)
    assert out[5] == 0, "an out-of-range label is zero"
    assert out.shape == vertex_labels.shape


def test_evoked_kind_label_meg_vs_eeg() -> None:
    eeg_info = mne.create_info(
        ch_names=["E1", "E2"], sfreq=100.0, ch_types=["eeg", "eeg"]
    )
    meg_info = mne.create_info(
        ch_names=["M1", "M2"], sfreq=100.0, ch_types=["mag", "grad"]
    )

    assert evoked_mod._evoked_kind_label("Meg", eeg_info) == "ERF"
    assert evoked_mod._evoked_kind_label("Eeg", eeg_info) == "ERP"
    assert evoked_mod._evoked_kind_label("Ieeg", eeg_info) == "ERP"
    assert evoked_mod._evoked_kind_label("", meg_info) == "ERF"
    assert evoked_mod._evoked_kind_label("", eeg_info) == "ERP"
    misc_info = mne.create_info(ch_names=["x"], sfreq=100.0, ch_types=["misc"])
    assert evoked_mod._evoked_kind_label("Something", misc_info) == "Evoked"


def test_build_subject_evoked_returns_evoked(tmp_path: Path) -> None:
    study_cls = study.STUDIES["Test2023Meg"]
    study_instance = study_cls(path=tmp_path / "study")
    events = study_instance.run()
    v = DISCOVERED["Test2023Meg"]

    extractor = _build_neuro_extractor(v, cache_dir=tmp_path / "cache", infra=None)
    extractor.prepare(events)

    result = evoked_mod._build_subject_evoked(
        extractor, events, v, subject_id="Test2023Meg/0"
    )
    assert result is not None
    evoked, label, native = result
    assert isinstance(evoked, mne.EvokedArray)
    assert evoked.nave > 0
    assert abs(evoked.tmin - v.start) < 1e-6
    assert label == "ERF"
    assert native, "no scaler: the cache is already in native units"

    # The extractor's global slots may have a different order, even at equal width.
    slots = extractor._extractor._channels
    first, second = evoked.ch_names[:2]
    slots[first], slots[second] = slots[second], slots[first]
    reordered = evoked_mod._build_subject_evoked(
        extractor, events, v, subject_id="Test2023Meg/0"
    )
    assert reordered is not None
    np.testing.assert_array_equal(reordered[0].data, evoked.data)

    duplicate = events.loc[
        (events.subject == "Test2023Meg/0") & (events.type == v.event_type)
    ].iloc[:1]
    assert len(duplicate) == 1
    ambiguous = pd.concat([events, duplicate], ignore_index=True)
    assert (
        evoked_mod._build_subject_evoked(extractor, ambiguous, v, "Test2023Meg/0") is None
    )
    assert len(ambiguous) == len(events) + 1, "plot guard does not rewrite scored events"


def _evoked_with_neuro(tmp_path: Path, name: str, **neuro: tp.Any) -> tp.Any:
    """Build Test2023Meg's subject-0 evoked with extra ``[neuro]`` settings."""
    events = study.STUDIES["Test2023Meg"](path=tmp_path / "study").run()
    base = DISCOVERED["Test2023Meg"]
    v = base.model_copy(update={"neuro": {**dict(base.neuro), **neuro}})
    extractor = _build_neuro_extractor(v, cache_dir=tmp_path / name, infra=None)
    extractor.prepare(events)
    return evoked_mod._build_subject_evoked(
        extractor, events, v, subject_id="Test2023Meg/0"
    )


@pytest.mark.parametrize(
    ("scaler", "clamp"),
    [("RobustScaler", None), ("StandardScaler", None), ("RobustScaler", 1e6)],
)
def test_build_subject_evoked_undoes_scaler(
    tmp_path: Path, scaler: str, clamp: float | None
) -> None:
    ref, _, ref_native = _evoked_with_neuro(tmp_path, "raw", scaler=None)
    evoked, _, native = _evoked_with_neuro(tmp_path, "scaled", scaler=scaler, clamp=clamp)
    assert ref_native and native
    peak = np.abs(ref.data).max()
    msg = (
        "a scaled cache maps back to the unscaled evoked in T (a clamp clipping nothing)"
    )
    np.testing.assert_allclose(evoked.data, ref.data, atol=1e-4 * peak, err_msg=msg)


def test_build_subject_evoked_undoes_scale_factor_without_scaler(
    tmp_path: Path,
) -> None:
    ref, _, _ = _evoked_with_neuro(tmp_path, "raw", scaler=None)
    evoked, _, native = _evoked_with_neuro(
        tmp_path, "scaled", scaler=None, scale_factor=1e6
    )
    assert native
    msg = "without scaler, a post-load scale_factor is still divided out: T, not µT"
    atol = 1e-6 * np.abs(ref.data).max()
    np.testing.assert_allclose(evoked.data, ref.data, atol=atol, err_msg=msg)


def test_build_subject_evoked_keeps_arbitrary_units_without_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evoked_mod, "_scaler_stats", lambda *a, **k: None)
    result = _evoked_with_neuro(tmp_path, "scaled", scaler="RobustScaler")
    assert result is not None
    assert result[2] is False, "a cache predating the scaler statistics: arbitrary units"


@pytest.mark.parametrize(
    ("config", "blocked"),
    [
        ({"scaler": None, "apply_proj": True}, False),  # native, projected
        ({"scaler": None, "baseline": (0.0, 0.1), "baseline_mode": "zscore"}, True),
        ({"scaler": "RobustScaler"}, False),
        ({"scaler": "RobustScaler", "baseline": (0.0, 0.1)}, False),
        ({"scaler": "RobustScaler", "apply_proj": True}, True),
        (
            {"scaler": "RobustScaler", "clamp": 5.0},
            False,
        ),  # clipped samples stay at the bound
        (
            {"scaler": "RobustScaler", "baseline": (0.0, 0.1), "baseline_mode": "zscore"},
            True,
        ),
    ],
)
def test_native_units_blocker(config: dict, blocked: bool) -> None:
    defaults = {"apply_proj": False, "clamp": None, "baseline": None}
    extractor = types.SimpleNamespace(**{**defaults, **config})
    msg = "only what an affine per-channel map cannot reverse blocks the inversion"
    assert (evoked_mod._native_units_blocker(extractor) is not None) is blocked, msg


def test_evoked_panels_never_average_mixed_units(
    caplog: pytest.LogCaptureFixture,
) -> None:
    info = mne.create_info(["M1", "M2"], sfreq=100.0, ch_types="mag")
    native = mne.EvokedArray(np.array([[1e-13, -2e-13], [0.0, 5e-14]]), info, tmin=0.0)
    scaled = mne.EvokedArray(np.array([[3.0, -1.0], [0.5, 2.0]]), info, tmin=0.0)
    figs = {"s/0": (native, "ERF", True), "s/1": (scaled, "ERF", False)}
    with caplog.at_level(logging.WARNING, logger="neuralreport"):
        files = _panels._evoked_panel_files(
            figs,
            all_participants=["s/0", "s/1"],
            participant_short_id={"s/0": "00", "s/1": "01"},
        )
    assert "pooled response withheld" in caplog.text
    assert "grand_average.svg" not in files
    assert "fT" in files["00.svg"], "each panel keeps its own units"
    assert "Arbitrary Units" in files["01.svg"], "each panel keeps its own units"


def test_evoked_butterfly_units() -> None:
    info = mne.create_info(["M1", "M2"], sfreq=100.0, ch_types="mag")
    evoked = mne.EvokedArray(np.array([[1e-13, -2e-13], [0.0, 5e-14]]), info, tmin=0.0)
    assert _panels._shared_evoked_ylim([evoked])["mag"] == pytest.approx(
        [-210.0, 210.0]
    )  # fT

    for native, unit in ((True, "fT"), (False, "Arbitrary Units")):
        fig = plots._evoked_butterfly_figure(evoked, native=native)
        assert any(unit in ax.get_ylabel() for ax in fig.axes)
        plt.close(fig)


def test_evoked_butterfly_puts_registered_opm_in_head_coordinates() -> None:
    info, _ = _device_frame_opm_info()
    data = np.random.default_rng(0).normal(size=(len(info.ch_names), 20)) * 1e-13
    evoked = mne.EvokedArray(data, info, tmin=0.0)
    fig = plots._evoked_butterfly_figure(evoked, native=True)
    (xy,) = [
        np.asarray(c.get_offsets())
        for ax in fig.axes
        for c in ax.collections
        if len(np.asarray(c.get_offsets())) == len(info.ch_names)
    ]
    head_info, sphere = encoding._topomap_head_frame(info)
    expected = _find_topomap_coords(
        head_info, None, ignore_overlap=True, sphere=np.array(sphere)
    )
    msg = "the inset uses the topomap's head frame: in the device frame, a ring"
    np.testing.assert_allclose(xy, expected, atol=1e-9, err_msg=msg)
    assert np.median(xy[: 40 * 3, 1]) < 0, "the back-of-head cluster at the back"
    np.testing.assert_array_equal(
        evoked.info["dev_head_t"]["trans"],
        info["dev_head_t"]["trans"],
        err_msg="the caller's evoked keeps its device-frame positions",
    )
    plt.close(fig)


def test_plot_drop_grid_marks_excluded_subject() -> None:
    participant_channels = {
        "sub-A": ["C1", "C2", "C3"],
        "sub-B": ["C1", "C2", "C3"],
    }
    participant_bads = {"sub-A": ["C2"], "sub-B": []}
    fig = plots._plot_drop_grid(
        participant_channels=participant_channels,
        participant_bads=participant_bads,
        excluded_participants={"sub-X"},
        all_participants={"sub-A", "sub-B", "sub-X"},
    )
    axes = fig.axes
    assert axes, "expected at least one axis on the drop grid figure"
    images = axes[0].get_images()
    assert images, "expected an AxesImage on the drop grid"
    matrix = np.asarray(images[0].get_array())
    ylabels = [t.get_text() for t in axes[0].get_yticklabels()]
    xlabels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert ylabels == ["sub-A", "sub-B", "sub-X"]
    assert xlabels == ["C1", "C2", "C3"]
    msg = "an excluded participant's whole row is bad"
    assert matrix[ylabels.index("sub-X")].tolist() == [1.0, 1.0, 1.0], msg
    assert matrix[ylabels.index("sub-A")].tolist() == [0.0, 1.0, 0.0], "sub-A's bad C2"
    plt.close(fig)


def test_group_plot_html_contains_plotly(mocker) -> None:
    from plotly import graph_objects as go

    serialize = mocker.spy(go.Figure, "to_html")
    v = DISCOVERED["Test2023Meg"]
    assert v.decoding is not None
    scores = _make_synthetic_scores(n_subjects=2, n_times=5)
    reordered = scores.isel(subject=[1, 0], train_time=slice(None, None, -1))
    html = plots._plot_group_grand_average_html(
        reordered, v.scoring.get("metric_name", "Score"), v.decoding
    )
    figure = serialize.call_args.args[0]
    for position, (trace, subject) in enumerate(zip(figure.data, scores.subject.values)):
        assert trace.name == f"{position:02d}"
        np.testing.assert_array_equal(trace.x, scores.train_time.values)
        np.testing.assert_allclose(trace.y, scores.sel(subject=subject).values.ravel())
    assert "Plotly" in html
    assert "Grand Average" in html
    assert "Hide participants" in html
    assert 'id="ga-plotly-' in html
    assert 'class="ga-toggle" data-ga-div="ga-plotly-' in html
    assert 'class="ga-toggle-btn"' in html
    assert "Show participants" in html, "the toggled label, set by its script"
    msg = (
        "the toggle ships inside the figure: it works standalone (a report iframe "
        "panel, the index modal preview) with no Alpine"
    )
    assert "x-data" not in html, msg
    assert "plotly_hover" in html


def test_short_participant_labels_strips_study_prefix_and_zero_pads() -> None:
    ids = [f"Grootswagers2022Human/{i}" for i in range(12)]
    short = plots._short_participant_labels(ids)
    msg = "the study prefix stripped, numeric suffixes zero-padded"
    assert (short[0], short[9], short[10]) == ("00", "09", "10"), msg
    ids_nn = ["SomeStudy/sub-A01", "SomeStudy/sub-B02"]
    msg = "a non-numeric suffix is only stripped of its prefix"
    assert plots._short_participant_labels(ids_nn) == ["sub-A01", "sub-B02"], msg
    msg = "IDs without a slash are only zero-padded"
    assert plots._short_participant_labels(["1", "2", "10"]) == ["01", "02", "10"], msg


def _triaxial_evoked(values_by_axis):
    """An evoked of three colocated triaxial channels, one sample each from
    *values_by_axis*, and a fourth channel at its own location."""
    ch_names = ["S1_x", "S1_y", "S1_z", "S2"]
    info = mne.create_info(ch_names=ch_names, sfreq=100.0, ch_types=["mag"] * 4)
    # Three channels share one position; orientations along x/y/z.
    locs = {
        "S1_x": [0.01, 0.02, 0.03, 1, 0, 0],
        "S1_y": [0.01, 0.02, 0.03, 0, 1, 0],
        "S1_z": [0.01, 0.02, 0.03, 0, 0, 1],
        "S2": [-0.04, 0.0, 0.05, 0, 0, 1],
    }
    for ch in info["chs"]:
        ch["loc"][:6] = locs[ch["ch_name"]]
    data = np.array([[v] for v in [*values_by_axis, 0.42]], dtype=float)
    return mne.EvokedArray(data, info, tmin=0.0)


def test_project_encoding_scores_aligns_by_name() -> None:
    evoked = _triaxial_evoked([3.0, 4.0, 12.0])
    info = evoked.info
    global_names = ["EXTRA0", *info["ch_names"], "EXTRA1"]
    global_scores = np.array([99.0, 3.0, 4.0, 12.0, 0.42, 99.0])
    values, proj_info = plots._project_encoding_scores(global_scores, info, global_names)
    assert values is not None and proj_info is not None
    msg = "remapped by name onto the info, one per channel: MNE merges colocated ones"
    assert list(values) == pytest.approx([3.0, 4.0, 12.0, 0.42]), msg
    assert proj_info["ch_names"] == info["ch_names"]
    reverse = list(reversed(info.ch_names))
    reverse_scores = np.array([0.42, 12.0, 4.0, 3.0])
    values, _ = plots._project_encoding_scores(reverse_scores, info, reverse)
    np.testing.assert_array_equal(values, [3.0, 4.0, 12.0, 0.42])
    for invalid in (
        None,
        reverse[:1],
        [reverse[0]] * len(reverse),
        [*reverse[:-1], "unknown"],
    ):
        assert plots._project_encoding_scores(reverse_scores, info, invalid) == (
            None,
            None,
        )


def test_project_encoding_scores_returns_none_without_info() -> None:
    values, proj_info = plots._project_encoding_scores(np.zeros(4), None)
    assert values is None and proj_info is None


def test_encoding_topomap_figure_handles_missing_info() -> None:
    fig = plots._encoding_topomap_figure(np.zeros(4), None, title="x")
    assert fig is not None, "a placeholder, not an exception"


def test_encoding_topomap_renders_for_megin_grad_pairs(caplog) -> None:
    # real Vectorview names: MNE places Neuromag planar gradiometers by name
    n_loc = 12
    names = mne.channels.read_layout("Vectorview-grad").names[: 2 * n_loc]
    info = mne.create_info(names, sfreq=100.0, ch_types=["grad"] * len(names))
    info["dev_head_t"] = mne.transforms.Transform("meg", "head")
    rng = np.random.default_rng(0)
    locs = rng.normal(size=(n_loc, 3)) * 0.05
    for i in range(n_loc):
        for j in (0, 1):
            info["chs"][2 * i + j]["loc"][:3] = locs[i]

    scores = rng.normal(size=len(names))
    with caplog.at_level(logging.WARNING, logger="neuralreport.plots"):
        fig = plots._encoding_topomap_figure(
            scores, info, title="Participant 03 — Encoding", ch_names=names
        )
    assert "topomap failed" not in caplog.text
    msg = "colocated planar gradiometers render one merged (RMS) topomap"
    assert any(len(ax.images) > 0 for ax in fig.axes), msg


def test_encoding_topomap_megin_shows_mag_only_and_stays_bounded() -> None:
    n_loc = 8
    names, types = [], []
    for i in range(n_loc):
        names += [f"MEG{i:04d}1", f"MEG{i:04d}2", f"MEG{i:04d}3"]
        types += ["mag", "grad", "grad"]
    info = mne.create_info(names, sfreq=100.0, ch_types=types)
    info["dev_head_t"] = mne.transforms.Transform("meg", "head")
    rng = np.random.default_rng(1)
    locs = rng.normal(size=(n_loc, 3)) * 0.05
    for i in range(n_loc):
        for j in range(3):
            info["chs"][3 * i + j]["loc"][:3] = locs[i]

    scores = np.tile([0.5, 0.9, 0.9], n_loc)  # mag, grad, grad
    fig = plots._encoding_topomap_figure(
        scores, info, metric_name="Pearson r", ch_names=names
    )
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(images) == 1, "one map: MNE plots the magnetometers only"
    assert np.nanmax(np.abs(np.asarray(images[0].get_array()))) <= 0.5 + 1e-6, (
        "a cross-type norm of 2 grads and a mag exceeds 1: "
        "sqrt(0.9**2 + 0.9**2 + 0.5**2) = 1.39"
    )
    plt.close(fig)


def test_topomap_head_frame_puts_registered_opm_in_head_coordinates() -> None:
    info, head = _device_frame_opm_info()
    head_info, sphere = encoding._topomap_head_frame(info)
    assert sphere is not None and head_info is not info
    np.testing.assert_allclose(head_info["dev_head_t"]["trans"], np.eye(4))
    pos = np.array([ch["loc"][:3] for ch in head_info["chs"]])
    msg = "dev_head_t moves the positions"
    np.testing.assert_allclose(pos[::3], head, atol=1e-12, err_msg=msg)
    radial = np.array([ch["loc"][9:12] for ch in head_info["chs"][::3]])
    msg = "and the orientations: radial coil axes point away from the head centre"
    assert (np.einsum("ij,ij->i", radial, head - [0, 0, 0.04]) > 0).all(), msg
    msg = "MNE's default sphere, on the fiducial plane: its radius is the head outline"
    assert sphere == (0.0, 0.0, 0.0, HEAD_SIZE_DEFAULT), msg
    xy = _find_topomap_coords(
        head_info, None, ignore_overlap=True, sphere=np.array(sphere)
    )
    assert xy[: 40 * 3, 1].mean() < 0, "the back-of-head cluster stays at the back"


def test_topomap_head_frame_leaves_head_frame_channels() -> None:
    opm, _ = _device_frame_opm_info()
    eeg = mne.create_info(["Cz"], opm["sfreq"], "eeg")
    eeg["chs"][0]["loc"][:3] = [0.0, 0.0, 0.1]
    merged = mne.io.RawArray(np.zeros((len(opm.ch_names), 1)), opm, verbose="error")
    merged.add_channels(
        [mne.io.RawArray(np.zeros((1, 1)), eeg, verbose="error")], force_update_info=True
    )
    head_info, sphere = encoding._topomap_head_frame(merged.info)
    assert sphere is not None
    msg = "only device-frame MEG channels move: EEG is already in head coordinates"
    np.testing.assert_allclose(
        head_info["chs"][-1]["loc"][:3], [0.0, 0.0, 0.1], err_msg=msg
    )


def test_topomap_head_frame_leaves_unregistered_or_squid_layouts() -> None:
    for info in (
        _device_frame_opm_info(registered=False)[0],
        _device_frame_opm_info(opm_coil=False)[0],
    ):
        out, sphere = encoding._topomap_head_frame(info)
        msg = "no registration, or no OPM coils: MNE's default rendering"
        assert out is info and sphere is None, msg


@pytest.mark.parametrize("low", [-0.6, 0.1], ids=["signed", "all-positive"])
def test_encoding_topomap_triaxial_opm_radial_and_tangential(low: float) -> None:
    info = _triaxial_opm_info(opm_coil=True)
    info["dev_head_t"] = mne.transforms.Transform("meg", "head")
    scores = np.random.default_rng(1).uniform(low, 0.6, len(info.ch_names))
    fig = plots._encoding_topomap_figure(
        scores,
        info,
        title="Participant 01",
        metric_name="Pearson r",
        ch_names=info.ch_names,
    )
    maps = {ax.get_title().split("\n")[0]: ax for ax in fig.axes if ax.images}
    assert set(maps) == {"radial", "tangential"}
    vmin, vmax = maps["radial"].images[0].get_clim()
    msg = "MNE's radial limits are symmetric about zero, even for all-positive scores"
    assert vmin == pytest.approx(-vmax) and vmax > 0, msg
    vmin, vmax = maps["tangential"].images[0].get_clim()
    assert vmin == 0.0 and vmax > 0, "the tangential RMS map starts at zero"
    colorbars = [ax.get_title() for ax in fig.axes if not ax.images]
    assert colorbars == ["Pearson r"] * 2, "both colorbars carry the metric"
    plt.close(fig)


@pytest.mark.parametrize("registered", [True, False])
def test_encoding_topomap_requires_registered_opm(registered: bool) -> None:
    info, _ = _device_frame_opm_info(registered=registered)
    scores = np.random.default_rng(1).uniform(-0.1, 0.1, len(info.ch_names))
    fig = plots._encoding_topomap_figure(
        scores, info, metric_name="Pearson r", ch_names=info.ch_names
    )
    assert bool(any(ax.images for ax in fig.axes)) is registered
    dots = [
        line
        for ax in fig.axes
        for line in ax.get_lines()
        if line.get_marker() == "." and np.size(line.get_xdata()) > 1
    ]
    msg = "registered OPM sensors get solid dots on both maps, others MNE's rings"
    assert len(dots) == (2 if registered else 0), msg
    plt.close(fig)


def test_encoding_comparison_html() -> None:
    entries = [
        {"short_id": "00", "label": "Participant 00"},
        {"short_id": "01", "label": "Participant 01"},
    ]
    html_frag = plots._encoding_comparison_html("00", entries, base_url=".cache/enc-abc")
    assert "enc-select-" in html_frag
    assert ".cache/enc-abc/grand_average.svg" in html_frag
    assert ".cache/enc-abc/00.svg" in html_frag
    assert "Participant 01" in html_frag
    assert "download-img-btn" in html_frag
    assert "copy-img-btn" in html_frag
    msg = "the grand-average toolbar points at the static SVG"
    assert 'data-src=".cache/enc-abc/grand_average.svg"' in html_frag, msg
    msg = "the participant toolbar starts on the default participant"
    assert 'data-src=".cache/enc-abc/00.svg"' in html_frag, msg
    msg = "an Alpine figureSwitch with an escaped JSON config, not inline onchange JS"
    assert "onchange=" not in html_frag, msg
    assert "figure-switch" in html_frag
    assert 'x-data="figureSwitch(' in html_frag
    assert '@change="swap($event.target.value)"' in html_frag
    assert "&quot;base&quot;: &quot;.cache/enc-abc&quot;" in html_frag
    assert "&quot;dlBtn&quot;" in html_frag and "&quot;copyBtn&quot;" in html_frag


def test_figure_toolbar_html_markup() -> None:
    bar = plots._figure_toolbar_html(".cache/x/decoding.svg", "decoding.svg")
    assert 'class="figure-toolbar"' in bar
    assert 'class="download-img-btn"' in bar
    assert 'class="copy-img-btn"' in bar
    assert 'data-src=".cache/x/decoding.svg"' in bar
    assert 'data-filename="decoding.svg"' in bar
    no_copy = plots._figure_toolbar_html(".cache/x/a.svg", "a.svg", copyable=False)
    assert 'class="download-img-btn"' in no_copy
    assert "copy-img-btn" not in no_copy, "copyable=False drops the copy button"
    ided = plots._figure_toolbar_html(
        ".cache/x/a.svg", "a.svg", button_id_suffix="abc123"
    )
    msg = "a button id suffix lets a dropdown re-target the buttons"
    assert 'id="dl-btn-abc123"' in ided, msg
    assert 'id="copy-btn-abc123"' in ided, msg


def test_comparison_widgets_show_one_panel_for_one_participant() -> None:
    entries = [{"short_id": "01", "label": "Participant 01"}]
    topo = plots._encoding_comparison_html(
        "01", entries, base_url=".cache/enc-abc", n_participants=1
    )
    brain = plots._brain_comparison_html(
        "01", entries, base_url=".cache/brain-abc", n_participants=1
    )
    s3d = plots._sensor3d_widget_html("01", entries, base_url=".cache/s3d-abc")
    for frag in (topo, brain, s3d):
        assert "<select" not in frag and "Select:" not in frag
        msg = "one participant: the grand average equals it"
        assert "grand_average" not in frag and "Grand Average" not in frag, msg
        assert "Participant 01" in frag
    assert ".cache/enc-abc/01.svg" in topo
    assert 'data-src=".cache/enc-abc/01.svg"' in topo, "the toolbar is kept"
    assert ".cache/brain-abc/01.html" in brain
    assert ".cache/s3d-abc/01.html" in s3d
    for frag in (
        plots._encoding_comparison_html(
            "01", entries, base_url=".cache/enc-abc", n_participants=3
        ),
        plots._brain_comparison_html(
            "01", entries, base_url=".cache/brain-abc", n_participants=3
        ),
    ):
        msg = "one rendered panel of several participants: the grand average stays"
        assert "Grand Average" in frag, msg


def test_sensor3d_widget_html_markup() -> None:
    entries = [
        {"short_id": "01", "label": "01"},
        {"short_id": "02", "label": "02"},
    ]
    frag = plots._sensor3d_widget_html("01", entries, base_url=".cache/s3d-abc")
    assert "s3d-select-" in frag
    assert "grand_average" not in frag, "no grand-average companion for a 3D layout"
    assert ".cache/s3d-abc/01.html" in frag, "the default participant's iframe"
    assert 'data-src=".cache/s3d-abc/01.svg"' in frag, "and its static twin's toolbar"
    assert "download-img-btn" in frag
    assert "copy-img-btn" in frag
    msg = "swap data travels as the Alpine figureSwitch JSON config"
    assert "onchange=" not in frag, msg
    assert "figure-switch" in frag
    assert 'x-data="figureSwitch(' in frag
    assert "&quot;base&quot;: &quot;.cache/s3d-abc&quot;" in frag
    assert "&quot;filePrefix&quot;: &quot;sensor_3d_&quot;" in frag


def test_brain_comparison_html_isolates_frames_and_keeps_switching() -> None:
    entries = [{"short_id": "00", "label": "P00"}, {"short_id": "01", "label": "P01"}]
    frag = plots._brain_comparison_html(
        "00", entries, base_url=".cache/enc-abc", label="Word"
    )
    assert frag.index('x-data="figureSwitch(') < frag.index("<select")
    assert '@change="swap($event.target.value)"' in frag
    frames = lxml_html.fromstring(frag).xpath(".//iframe")
    assert len(frames) == 2
    assert all(frame.get("sandbox") == "" for frame in frames)
    assert all(frame.get("src").endswith(".html") for frame in frames)
    assert "fit($el)" not in frag


def test_figure_switch_widgets_encode_paths_and_escape_labels() -> None:
    short_id = "Pôle #1"
    label = 'Pôle & "notes"'
    entries = [{"short_id": short_id, "label": label}]
    base_url = "../_cache/map%20set"
    for fragment, extension in (
        (plots._encoding_comparison_html(short_id, entries, base_url=base_url), "svg"),
        (plots._brain_comparison_html(short_id, entries, base_url=base_url), "html"),
        (plots._sensor3d_widget_html(short_id, entries, base_url=base_url), "html"),
    ):
        root = lxml_html.fromstring(fragment)
        assert not root.xpath("//*[@onchange]")
        assert root.xpath("//img/@src | //iframe/@src")[-1] == (
            f"{base_url}/P%C3%B4le%20%231.{extension}"
        )
        assert label in root.text_content()
        for src in root.xpath("//*[@data-src]/@data-src"):
            assert src.startswith(f"{base_url}/") and src.endswith(".svg")


def test_chance_level_line_in_plots() -> None:
    step_cfg = DecodingConfig(chance_level=0.25)  # 4-class SSVEP
    scores = _make_synthetic_scores(n_subjects=2, n_times=5)

    html = plots._plot_group_grand_average_html(scores, "Balanced accuracy", step_cfg)
    msg = "the line at 0.25, not the binary 0.5: Plotly escapes Chance (1/4 = 0.250)"
    assert "1\\u002f4 = 0.250" in html, msg


def test_chance_label_spells_out_one_over_c() -> None:
    assert _chance_label(0.25) == "Chance (1/4 = 0.250)"  # 4-class SSVEP
    assert _chance_label(0.5) == "Chance (1/2 = 0.500)"  # binary
    assert _chance_label(1 / 3) == "Chance (1/3 = 0.333)"  # 3-class
    msg = "a hand-set baseline is not mislabelled as a class fraction"
    assert _chance_label(0.4) == "Chance (0.400)", msg


def test_events_browser_ships_code_and_description_columns() -> None:
    js = (Path(neuralreport.__file__).parent / "static" / "events_browser.js").read_text(
        "utf-8"
    )
    msg = "SSVEP frequency labels and class ids in buildPayload's display set"
    assert '"description"' in js and '"code"' in js, msg
    msg = "code stays a filterable categorical label, never numeric"
    assert "numericCols = { start: 1, duration: 1 }" in js, msg


def test_decoding_class_balance_html_counts_and_splits() -> None:
    # two subjects, Target vs NonTarget 1:4, and Eeg rows to ignore
    rows = []
    for subj in ("S/0", "S/1"):
        rows += [{"subject": subj, "type": "Stimulus", "description": "Target"}] * 5
        rows += [{"subject": subj, "type": "Stimulus", "description": "NonTarget"}] * 20
        rows += [{"subject": subj, "type": "Eeg", "description": ""}]
    events = pd.DataFrame(rows)

    v = StudyValidation(
        event_type="Stimulus",
        extractor={
            "name": "LabelEncoder",
            "event_field": "description",
            "aggregation": "trigger",
        },
        cv={"name": "Cv", "n_splits": 5, "shuffle": True},
        decoding=DecodingConfig(
            train_query="description in ('Target', 'NonTarget')", chance_level=0.5
        ),
    )
    html = plots._decoding_class_balance_html(events, v)
    assert html is not None
    assert "Examples per class" in html
    assert "4.0:1" in html, "per participant: 5 Target / 20 NonTarget"
    assert "All participants" in html
    assert ">40<" in html and ">10<" in html, "totals: 10 Target / 40 NonTarget"
    assert (
        plots._decoding_class_balance_html(
            events, v.model_copy(update={"decoding": None})
        )
        is None
    ), "no decoding step"


def test_spatial_scores_require_shared_geometry() -> None:
    montage = mne.channels.make_standard_montage("standard_1020")
    info = mne.create_info(montage.ch_names[:60], 100.0, "eeg")
    info.set_montage(montage)
    pos = np.array([ch["loc"][:3] for ch in info["chs"]])
    for axis, (lo, hi) in {0: ((32, 8), (32, 56)), 1: ((8, 32), (56, 32))}.items():
        grid = plots._encoding_head_grid(pos[:, axis], info, info.ch_names)
        assert grid is not None and grid.shape == (64, 64)
        assert grid[lo] < 0 < grid[hi], "head-normalized, nose up"
        assert np.isnan(grid[0, 0]), "outside the head"

    scores = xr.DataArray(
        np.stack([pos[:, 0], pos[:, 0]]),
        dims=("subject", "dim"),
        coords={"subject": ["a", "b"]},
    )
    ev = mne.EvokedArray(pos[:, :1], info)
    moved = ev.copy()
    moved.info["chs"][0]["loc"][0] += 0.001
    args = dict(
        score_names={"a": info.ch_names, "b": info.ch_names},
        all_participants=["a", "b"],
        participant_short_id={"a": "01", "b": "02"},
        section_title="Encoding",
    )
    shared = _panels._encoding_panel_files(
        scores, "r", per_participant_figs={"a": (ev,), "b": (ev,)}, **args
    )
    independent = _panels._encoding_panel_files(
        scores, "r", per_participant_figs={"a": (ev,), "b": (moved,)}, **args
    )
    assert set(independent) == {"01.svg", "02.svg"}
    assert set(shared) == {*independent, "grand_average.svg", "spatial.json"}
    assert json.loads(shared["spatial.json"])["kind"] == "topomap"
