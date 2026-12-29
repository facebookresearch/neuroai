# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import tomllib

import mne
import numpy as np
import plotly.graph_objects as go
import pytest
from helpers import _device_frame_opm_info
from matplotlib.figure import Figure
from mne.channels.layout import Layout
from mne.defaults import _handle_default

from neuralreport import Sensor3dConfig, StudyValidation, figures
from neuralreport.plots import sensor3d


def _eeg_info():
    """A small EEG ``mne.Info`` with a standard montage applied."""
    montage = mne.channels.make_standard_montage("standard_1020")
    ch_names = ["Fp1", "Fp2", "Cz", "O1", "O2"]
    info = mne.create_info(ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _eeg_evoked(bads=None):
    """A small EEG :class:`mne.Evoked` with a standard montage and optional bads."""
    info = _eeg_info()
    evoked = mne.EvokedArray(np.zeros((len(info["ch_names"]), 10)), info, tmin=0.0)
    if bads:
        evoked.info["bads"] = list(bads)
    return evoked


def test_sensor3d_enabled_by_presence():
    data = tomllib.loads(
        """
        event_type = "Image"
        [sensor_3d]
        """
    )
    validation = StudyValidation.model_validate(data)
    assert validation.sensor_3d is not None, "an empty section enables the step"
    assert validation.sensor_3d.layout_or_montage_name is None
    assert validation.sensor_3d.color_by == "channel_type"
    validation = StudyValidation.model_validate({"event_type": "Image"})
    assert validation.sensor_3d is None


def test_sensor3d_fields_and_extra_forbidden():
    cfg = Sensor3dConfig.model_validate(
        {"layout_or_montage_name": "standard_1005", "color_by": "none"}
    )
    assert cfg.layout_or_montage_name == "standard_1005"
    assert cfg.color_by == "none"
    with pytest.raises(Exception):
        Sensor3dConfig.model_validate({"unknown_field": 1})


def test_get_channel_positions_and_types_from_info():
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    assert set(positions) == set(info["ch_names"])
    for pos in positions.values():
        assert pos.shape == (3,)
        assert np.all(np.isfinite(pos))
        assert not np.all(pos == 0)
    ch_types = sensor3d.get_channel_types(info)
    assert set(ch_types) == set(info["ch_names"])
    assert all(t == "eeg" for t in ch_types.values())


def test_get_channel_positions_from_montage():
    positions = sensor3d.get_channel_positions(
        _eeg_info(), layout_or_montage_name="standard_1020"
    )
    assert positions
    msg = "the channels asked for, of the many the montage carries"
    assert {"Cz", "O1"}.issubset(set(positions)), msg
    for pos in positions.values():
        assert pos.shape == (3,)
        assert np.all(np.isfinite(pos))


def test_get_channel_positions_skips_zero_positions():
    info = mne.create_info(["A", "B"], sfreq=100.0, ch_types="eeg")
    positions = sensor3d.get_channel_positions(info)
    assert positions == {}, "no montage: zero (unknown) locations are filtered out"


def test_build_sensor3d_figure_reports_centimeters():
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    fig = sensor3d.build_sensor3d_figure(positions)
    scene = fig.layout.scene
    assert scene.xaxis.title.text == "x (cm)"
    assert scene.yaxis.title.text == "y (cm)"
    assert scene.zaxis.title.text == "z (cm)"
    assert "cm" in fig.data[0].hovertemplate
    first = next(iter(positions))
    idx = list(fig.data[0].text).index(first)
    msg = "positions stay in meters, the figure scales them to cm"
    np.testing.assert_allclose(
        fig.data[0].x[idx], positions[first][0] * 100.0, err_msg=msg
    )


def test_build_sensor3d_figure_traces():
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    for ch_types in (None, sensor3d.get_channel_types(info)):
        fig = sensor3d.build_sensor3d_figure(positions, ch_types=ch_types)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1, "one channel type, eeg: one trace"
        assert len(fig.data[0].x) == len(positions)


def test_build_sensor3d_figure_bad_channels_separate_trace():
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    fig = sensor3d.build_sensor3d_figure(positions, bad_channels={"O1"})
    names = [t.name for t in fig.data]
    assert "Bad / excluded" in names, "bad channels get their own labelled trace"
    bad_trace = next(t for t in fig.data if t.name == "Bad / excluded")
    assert list(bad_trace.text) == ["O1"]
    msg = "every channel plotted exactly once"
    assert sum(len(t.x) for t in fig.data) == len(positions), msg


def test_build_sensor3d_static_figure_returns_matplotlib():
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    fig = sensor3d.build_sensor3d_static_figure(positions, bad_channels={"O1"})
    assert isinstance(fig, Figure)
    msg = "no positions: an empty axis, no crash"
    assert isinstance(sensor3d.build_sensor3d_static_figure({}), Figure), msg


def test_build_sensor_layout_figure_is_two_dimensional():
    positions = sensor3d.get_channel_positions(_eeg_info())
    fig = sensor3d.build_sensor_layout_figure(positions, bad_channels={"O1"})
    assert isinstance(fig, Figure)
    assert fig.axes, "expected a drawn axis"
    msg = "an exported figure cannot be rotated: the scalp layout is flat, no z"
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), msg
    assert isinstance(sensor3d.build_sensor_layout_figure({}), Figure)


def test_build_sensor_layout_figure_keeps_3d_for_depth_electrodes():
    positions = sensor3d.get_channel_positions(_eeg_info())
    depth = dict.fromkeys(positions, "seeg")
    fig = sensor3d.build_sensor_layout_figure(positions, ch_types=depth)
    msg = "sEEG sits inside the skull: a head outline would misplace it"
    assert any(hasattr(ax, "get_zlim") for ax in fig.axes), msg


def test_build_sensor_layout_figure_draws_fnirs_on_the_head():
    positions = sensor3d.get_channel_positions(_eeg_info())
    types = dict.fromkeys(positions, "fnirs_cw_amplitude")
    fig = sensor3d.build_sensor_layout_figure(positions, ch_types=types)
    msg = "a DigMontage rejected names off MNE's S#_D# <freq>: no static twin at all"
    assert isinstance(fig, Figure), msg
    msg = "optodes sit on the scalp: the head projection"
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), msg


def _mixed_info(ch_types):
    """An ``mne.Info`` of *ch_types*, each channel at an arbitrary non-zero position."""
    names = [f"CH{i}" for i in range(len(ch_types))]
    info = mne.create_info(names, sfreq=100.0, ch_types=list(ch_types))
    for i, ch in enumerate(info["chs"]):
        ch["loc"][:3] = [0.01 * (i + 1), 0.02, 0.03]
    return info


def test_auxiliary_channels_are_not_sensors():
    # MNE's own picks='data' decides, so the list stays in step with it
    info = _mixed_info(["eeg", "eeg", "eog", "stim", "misc", "seeg"])
    everything = sensor3d.get_channel_types(info)
    sensors = sensor3d.get_channel_types(info, data_only=True)

    assert set(everything.values()) >= {"eog", "stim", "misc"}
    assert set(sensors.values()) == {"eeg", "seeg"}, (
        "a digitised EOG has a position: only its type rules it out, else an "
        "ordinary cap reverts to the 3D fallback; seeg must stay or depth is flattened"
    )


def test_a_stray_stim_channel_does_not_cost_the_2d_layout(monkeypatch):
    montage = mne.channels.make_standard_montage("standard_1020")
    info = mne.create_info(
        ["Fp1", "Fp2", "Cz", "STI101"],
        sfreq=100.0,
        ch_types=["eeg", "eeg", "eeg", "stim"],
    )
    info.set_montage(montage, on_missing="ignore")
    evoked = mne.EvokedArray(np.zeros((len(info["ch_names"]), 10)), info, tmin=0.0)

    validation = StudyValidation.model_validate({"event_type": "Image", "sensor_3d": {}})
    rf = figures.ReportFigures(validation=validation)
    monkeypatch.setattr(
        rf, "_prewalk", lambda: ({"Study/1": (evoked, "01")}, {}, {}, set())
    )
    monkeypatch.setattr(rf, "_prepared", lambda: (None, []))
    monkeypatch.setattr(rf, "_union_participants", lambda: ["Study/1"])

    svg = rf._sensor_3d_files()["01.svg"]
    msg = "every recording has an unpositioned stim channel: it must not decide geometry"
    assert "Sensor Locations (2D)" in svg, msg
    assert "Sensor Locations (3D)" not in svg


def test_every_fnirs_type_is_a_scalp_montage():
    # MNE's own types: a new one breaks this rather than regressing the layout
    known = set(_handle_default("scalings"))
    fnirs = {t for t in known if t.startswith("fnirs") or t in ("hbo", "hbr")}

    assert fnirs, "MNE's channel-type registry moved"
    msg = "processed hbo / hbr, the commonest case, sit on the scalp too"
    assert fnirs <= sensor3d._SCALP_CH_TYPES, msg
    msg = "intracranial types stay out, or they would be flattened"
    assert not {"seeg", "ecog", "dbs"} & sensor3d._SCALP_CH_TYPES, msg


def test_processed_fnirs_gets_the_2d_layout():
    names = [f"S{i}_D{i} {kind}" for i in range(1, 5) for kind in ("hbo", "hbr")]
    positions = {
        name: np.array([0.07 * np.cos(i), 0.07 * np.sin(i), 0.05])
        for i, name in enumerate(names)
    }
    types = {n: ("hbo" if n.endswith("hbo") else "hbr") for n in names}

    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=types, geometry_types=types, fallback_title="3D"
    )
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), "expected the 2D layout"
    labels = {text.get_text() for text in fig.axes[0].texts}
    assert set(names) <= labels, "MNE's default must not drop the second fNIRS type"


def test_csd_gets_the_2d_scalp_layout():
    names = ["CSD1", "CSD2", "CSD3", "CSD4"]
    positions = {
        name: np.array([0.07 * np.cos(i), 0.07 * np.sin(i), 0.05])
        for i, name in enumerate(names)
    }
    types = dict.fromkeys(names, "csd")

    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=types, geometry_types=types, fallback_title="3D"
    )

    msg = "a current-source-density transform changes values, not geometry"
    assert "csd" in sensor3d._SCALP_CH_TYPES, msg
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), "expected the 2D layout"


def test_meg_paired_with_eeg_keeps_the_3d_layout(monkeypatch):
    def explode(info):
        msg = "a mixed array must not reach the device layout: it drops the EEG"
        raise AssertionError(msg)

    monkeypatch.setattr(mne, "find_layout", explode)

    info = _mixed_info(["mag", "grad", "eeg", "eeg"])
    positions = sensor3d.get_channel_positions(info)
    geometry = sensor3d.get_channel_types(info, data_only=True)

    fig = sensor3d.build_sensor_layout_figure(
        positions,
        ch_types=geometry,
        title="2D",
        geometry_types=geometry,
        fallback_title="3D",
        info=info,
    )
    msg = "a head outline misplaces the MEG array: the 3D scatter shows every sensor"
    assert any(hasattr(ax, "get_zlim") for ax in fig.axes), msg
    assert sum(len(ax.collections) for ax in fig.axes) or fig.data


def test_meg_uses_the_device_layout(monkeypatch):
    # a helmet plan, keyed by channel name: coordinates are never consulted
    positions = sensor3d.get_channel_positions(_eeg_info())
    names = list(positions)
    fake = Layout(
        box=(0, 1, 0, 1),
        pos=np.column_stack(
            [
                np.linspace(0.1, 0.9, len(names)),
                np.linspace(0.1, 0.9, len(names)),
                np.full(len(names), 0.04),
                np.full(len(names), 0.03),
            ]
        ),
        names=names,
        ids=list(range(len(names))),
        kind="TEST-MEG",
    )
    monkeypatch.setattr(mne, "find_layout", lambda *a, **k: fake)

    fig = sensor3d.build_sensor_layout_figure(
        positions,
        ch_types=dict.fromkeys(positions, "mag"),
        bad_channels={names[0]},
        info=_eeg_info(),
    )
    msg = "helmet sensors are not on the scalp: the manufacturer's plan"
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), msg
    caption = " ".join(t.get_text() for t in fig.texts)
    msg = "sensor-plane coordinates: else read as the head frame of other figures"
    assert "TEST-MEG" in caption and "not head coordinates" in caption, msg
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert sensor3d._BAD_CHANNEL_LABEL in labels


def test_bad_meg_sensors_stay_on_the_device_layout(monkeypatch):
    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    names = list(positions)
    bad = names[0]
    info["bads"] = [bad]

    def fake_find_layout(info, ch_type=None, exclude="bads"):
        # as MNE: the default masks out the recording's bad channels
        dropped = set(info["bads"]) if exclude == "bads" else set(exclude)
        kept = [n for n in names if n not in dropped]
        return Layout(
            box=(0, 1, 0, 1),
            pos=np.column_stack(
                [
                    np.linspace(0.1, 0.9, len(kept)),
                    np.linspace(0.1, 0.9, len(kept)),
                    np.full(len(kept), 0.04),
                    np.full(len(kept), 0.03),
                ]
            ),
            names=kept,
            ids=list(range(len(kept))),
            kind="TEST-MEG",
        )

    monkeypatch.setattr(mne, "find_layout", fake_find_layout)

    fig = sensor3d.build_sensor_layout_figure(
        positions,
        ch_types=dict.fromkeys(positions, "mag"),
        bad_channels={bad},
        info=info,
    )
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    msg = "find_layout drops info['bads'] by default: the red sensors would vanish"
    assert sensor3d._BAD_CHANNEL_LABEL in labels, msg


def test_registered_opm_is_drawn_in_head_coordinates(monkeypatch):
    def _no_device_layout(*a, **k):
        raise AssertionError("OPM has no helmet plan: registered, it goes on the head")

    monkeypatch.setattr(mne, "find_layout", _no_device_layout)
    info, _ = _device_frame_opm_info()
    positions = sensor3d.get_channel_positions(info)
    types = sensor3d.get_channel_types(info)
    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=types, bad_channels={"Z0"}, info=info
    )
    assert not any(hasattr(ax, "get_zlim") for ax in fig.axes), "expected a flat layout"
    caption = " ".join(t.get_text() for t in fig.texts)
    assert "head coordinates" in caption and sensor3d._BAD_CHANNEL_LABEL in caption
    xy = np.concatenate([np.asarray(c.get_offsets()) for c in fig.axes[0].collections])
    assert len(xy) == len(positions)
    msg = "the encoding topomap's projection: the back-of-head cluster at -y"
    assert np.median(xy[:, 1]) < 0, msg


@pytest.mark.parametrize("registered", [False, True], ids=["unregistered", "squid"])
def test_unregistered_opm_and_squid_keep_the_device_layout(monkeypatch, registered):
    calls = []
    monkeypatch.setattr(mne, "find_layout", lambda *a, **k: calls.append(1))
    info, _ = _device_frame_opm_info(registered=registered, opm_coil=not registered)
    if registered:  # distinct positions: conventional mags are never colocated
        info = mne.pick_info(info, list(range(0, len(info["ch_names"]), 3)))
    positions = sensor3d.get_channel_positions(info)
    types = sensor3d.get_channel_types(info)
    sensor3d.build_sensor_layout_figure(
        positions, ch_types=types, geometry_types=types, info=info
    )
    assert calls, "no registration or no OPM coils: no head frame, the device layout"


def test_a_missing_meg_layout_falls_back_instead_of_raising(monkeypatch):
    monkeypatch.setattr(mne, "find_layout", lambda *a, **k: None)  # documented

    info = _eeg_info()
    positions = sensor3d.get_channel_positions(info)
    types = dict.fromkeys(positions, "mag")
    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=types, geometry_types=types, fallback_title="3D", info=info
    )
    msg = "an escaped error writes no SVG: download and export lose the figure"
    assert any(hasattr(ax, "get_zlim") for ax in fig.axes), msg


def test_meg_without_an_info_takes_the_3d_fallback():
    positions = sensor3d.get_channel_positions(_eeg_info())
    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=dict.fromkeys(positions, "mag"), info=None
    )
    msg = "the device layout needs the Info; a head outline misplaces helmet sensors"
    assert any(hasattr(ax, "get_zlim") for ax in fig.axes), msg


def test_geometry_is_decided_independently_of_colouring():
    positions = sensor3d.get_channel_positions(_eeg_info())
    depth = dict.fromkeys(positions, "seeg")
    fig = sensor3d.build_sensor_layout_figure(
        positions, ch_types=None, geometry_types=depth
    )
    msg = "color_by='none' (ch_types=None) must not flatten depth electrodes"
    assert any(hasattr(ax, "get_zlim") for ax in fig.axes), msg


def test_the_3d_fallback_is_not_labelled_2d():
    positions = sensor3d.get_channel_positions(_eeg_info())
    depth = dict.fromkeys(positions, "seeg")
    fig = sensor3d.build_sensor_layout_figure(
        positions,
        ch_types=depth,
        title="Sensor Locations (2D)",
        fallback_title="Sensor Locations (3D)",
    )
    assert "3D" in fig.axes[0].get_title(), "a fallback inheriting the 2D title"


def test_meg_positions_go_through_dev_head_t():
    info = mne.create_info(["MEG0111", "MEG0112"], sfreq=1.0, ch_types="mag")
    device = np.array([[0.01, 0.02, 0.03], [-0.01, 0.02, 0.03]])
    for ch, loc in zip(info["chs"], device):
        ch["loc"][:3] = loc
    shift = np.array([0.0, 0.0, 0.05])
    trans = np.eye(4)
    trans[:3, 3] = shift
    info["dev_head_t"] = mne.transforms.Transform("meg", "head", trans)

    positions = sensor3d.get_channel_positions(info)
    msg = "device-frame locs through dev_head_t: head coordinates, as labelled"
    for name, loc in zip(["MEG0111", "MEG0112"], device):
        np.testing.assert_allclose(positions[name], loc + shift, err_msg=msg)


def test_meg_positions_survive_a_missing_dev_head_t(caplog):
    info = mne.create_info(["MEG0111"], sfreq=1.0, ch_types="mag")
    info["chs"][0]["loc"][:3] = [0.01, 0.02, 0.03]
    info["dev_head_t"] = None

    with caplog.at_level("WARNING"):
        positions = sensor3d.get_channel_positions(info)
    msg = "no transform: the device frame, rather than dropping sensors"
    np.testing.assert_allclose(positions["MEG0111"], [0.01, 0.02, 0.03], err_msg=msg)
    assert "dev_head_t" in caplog.text


def test_sensor_3d_files_skipped_when_unconfigured_or_fmri():
    validation = StudyValidation.model_validate({"event_type": "Image"})
    rf = figures.ReportFigures(validation=validation)
    assert rf._render_section(figures.SECTION_SENSOR_3D) == {}
    validation = StudyValidation.model_validate({"event_type": "Image", "sensor_3d": {}})
    rf = figures.ReportFigures(validation=validation, fmri=True)
    assert rf._render_section(figures.SECTION_SENSOR_3D) == {}


def test_sensor_3d_files_per_participant(monkeypatch):
    validation = StudyValidation.model_validate({"event_type": "Image", "sensor_3d": {}})
    rf = figures.ReportFigures(validation=validation)

    per_subject_figs = {
        "Study/1": (_eeg_evoked(bads=["O1"]), "01"),
        "Study/2": (_eeg_evoked(), "02"),
    }
    subject_bads = {"Study/1": ["O1"], "Study/2": []}
    monkeypatch.setattr(
        rf, "_prewalk", lambda: (per_subject_figs, {}, subject_bads, set())
    )
    monkeypatch.setattr(rf, "_prepared", lambda: (None, []))
    monkeypatch.setattr(rf, "_union_participants", lambda: ["Study/1", "Study/2"])

    files = rf._sensor_3d_files()
    msg = "an interactive and a static file per participant"
    assert set(files) == {"01.html", "01.svg", "02.html", "02.svg"}, msg
    msg = "a bad-channel trace only for the participant with bads (Plotly escapes its /)"
    assert "excluded" in files["01.html"], msg
    assert "excluded" not in files["02.html"], msg
