# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pytest

from neuralfetch.utils.montage import (
    set_bipolar_montage,
    set_head_frame_from_scalp,
    set_kit_digitization,
    set_template_montage,
)


@pytest.mark.parametrize("montage", ["standard_1020", "standard_1005"])
def test_bipolar_channels_sit_at_their_first_electrode(montage: str) -> None:
    names = ["Fp1-F7", "Fp1-F3", "Cz", "ECG", "XX-F7"]
    types = ["eeg", "eeg", "eeg", "ecg", "eeg"]
    raw = mne.io.RawArray(
        np.zeros((len(names), 10)), mne.create_info(names, 256.0, types), verbose=False
    )
    set_bipolar_montage(raw, montage)
    # the electrodes in the same (head) frame
    ref = mne.io.RawArray(
        np.zeros((2, 10)), mne.create_info(["Fp1", "Cz"], 256.0, "eeg"), verbose=False
    )
    ref.set_montage(montage)
    locs = {ch["ch_name"]: ch["loc"][:3] for ch in raw.info["chs"]}
    expected = {ch["ch_name"]: ch["loc"][:3] for ch in ref.info["chs"]}
    np.testing.assert_allclose(locs["Fp1-F7"], expected["Fp1"])
    np.testing.assert_allclose(locs["Fp1-F3"], expected["Fp1"])
    np.testing.assert_allclose(locs["Cz"], expected["Cz"])
    # no known first electrode: no position
    assert np.isnan(locs["XX-F7"]).all()


def test_template_montage_replaces_positions_without_fiducials() -> None:
    names = ["FP1", "cz", "Oz", "cb1", "CB2", "O9", "T5"]
    raw = mne.io.RawArray(
        np.zeros((len(names), 10)), mne.create_info(names, 256.0, "eeg"), verbose=False
    )
    # an idealized cap layout as MNE reads it: a sphere taken as the head frame
    sphere = mne.channels.make_dig_montage(
        ch_pos={n: 0.095 * np.eye(3)[i % 3] for i, n in enumerate(names)},
        coord_frame="head",
    )
    raw.set_montage(sphere)
    set_template_montage(raw)
    template = mne.channels.make_standard_montage("colin27_1005")
    to_head = mne.channels.compute_native_head_t(template)
    expected = template.get_positions()["ch_pos"]
    locs = {ch["ch_name"]: ch["loc"][:3] for ch in raw.info["chs"]}
    # T5: the template's own (old name of P7), not MNE's alias T9
    pairs = {
        "FP1": "Fp1",
        "cz": "Cz",
        "Oz": "Oz",
        "cb1": "POO7",
        "CB2": "POO8",
        "T5": "T5",
    }
    for name, ref in pairs.items():
        head = mne.transforms.apply_trans(to_head, expected[ref])
        np.testing.assert_allclose(locs[name], head, atol=1e-9, err_msg=name)
    assert np.isnan(locs["O9"]).all(), "not in the template: unknown, not the sphere"


def test_head_frame_from_scalp_translates_a_digitization_onto_fsaverage() -> None:
    template = mne.channels.make_standard_montage("colin27_1005")
    to_head = mne.channels.compute_native_head_t(template)
    positions = template.get_positions()["ch_pos"]
    names = list(positions)
    head = mne.transforms.apply_trans(to_head, np.array(list(positions.values())))
    rotation = mne.transforms.rotation(0.0, 0.0, 0.2)[:3, :3]  # a digitizer's own axes
    fitted = []
    for offset in ([0.0, 0.0, 0.0], [0.01, -0.02, 0.04]):
        points = head @ rotation.T + offset
        raw = mne.io.RawArray(
            np.zeros((len(names) + 2, 10)),
            mne.create_info(
                [*names, "X1", "ECG"], 256.0, ["eeg"] * (len(names) + 1) + ["ecg"]
            ),
            verbose=False,
        )
        layout = mne.channels.make_dig_montage(
            ch_pos=dict(zip(names, points)), coord_frame="head"
        )
        raw.set_montage(layout, on_missing="ignore")
        set_head_frame_from_scalp(raw)
        locs = {ch["ch_name"]: ch["loc"][:3] for ch in raw.info["chs"]}
        moved = np.array([locs[n] for n in names])
        # rigid: a single translation, the digitizer's rotation kept
        shift = moved - points
        np.testing.assert_allclose(
            shift, np.broadcast_to(shift[0], shift.shape), atol=1e-9
        )
        assert np.isnan(locs["X1"]).all(), "no position stays none"
        fiducials = {d["ident"]: d["r"] for d in raw.info["dig"] if d["kind"] == 1}
        assert set(fiducials) == {1, 2, 3}
        np.testing.assert_allclose([fiducials[1][1], fiducials[3][1]], 0.0, atol=1e-6)
        fitted.append(moved)
    # the same placement whatever the digitizer's origin
    np.testing.assert_allclose(fitted[0], fitted[1], atol=1e-3)


@pytest.mark.parametrize(
    "markers", ["sub-01_ses-0_task-a_markers.mrk", "sub-01_ses-0_markers.mrk"]
)
def test_kit_digitization_from_the_most_specific_bids_sidecars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, markers: str
) -> None:
    fpath = tmp_path / "sub-01_ses-0_task-a_meg.con"
    for name in (markers, "sub-01_markers.mrk"):
        (tmp_path / name).touch()
    elp_mm = np.arange(24.0).reshape(8, 3)
    for acq, points in (("ELP", elp_mm), ("HSP", elp_mm + 100)):
        np.savetxt(
            tmp_path / f"sub-01_ses-0_acq-{acq}_headshape.pos",
            points,
            header="Ascii stylus data file created by FastSCAN\nx y z",
            comments="% ",
        )
    info = mne.create_info(["MEG 001"], 1000.0, "mag")
    with info._unlock():
        info["dig"] = mne.channels.make_dig_montage(nasion=[0.0, 0.1, 0.0]).dig
    info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.diag([1, -1, -1, 1]))
    calls: dict[str, tp.Any] = {}

    def read_raw_kit(input_fname: Path, **kwargs: tp.Any) -> mne.io.RawArray:
        calls.update(input_fname=input_fname, **kwargs)
        return mne.io.RawArray(np.zeros((1, 10)), info)

    monkeypatch.setattr(mne.io, "read_raw_kit", read_raw_kit)
    raw = mne.io.RawArray(np.zeros((1, 10)), mne.create_info(["MEG 001"], 1000.0, "mag"))
    set_kit_digitization(raw, fpath)
    assert calls["input_fname"] == fpath
    assert calls["mrk"] == tmp_path / markers
    np.testing.assert_allclose(calls["elp"], elp_mm / 1000)
    np.testing.assert_allclose(calls["hsp"], (elp_mm + 100) / 1000)
    assert raw.info["dig"] == info["dig"]
    np.testing.assert_array_equal(
        raw.info["dev_head_t"]["trans"], np.diag([1, -1, -1, 1])
    )


def test_kit_digitization_without_sidecars_keeps_the_device_frame(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fpath = tmp_path / "sub-01_task-a_meg.con"
    (tmp_path / "sub-01_markers.mrk").touch()
    raw = mne.io.RawArray(np.zeros((1, 10)), mne.create_info(["MEG 001"], 1000.0, "mag"))
    with caplog.at_level(logging.WARNING, logger="neuralfetch.utils.montage"):
        set_kit_digitization(raw, fpath)
    assert raw.info["dev_head_t"] is None
    assert "acq-ELP_headshape.pos" in caplog.text
