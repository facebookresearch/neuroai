# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import types
import typing as tp

import mne
import numpy as np
import pytest

from neuralfetch.utils import fnirs_mat as _fnirs_mat


def _one_pair_optical_density(n_times: int) -> mne.io.Raw:
    """Optical density of one source-detector pair 3 cm apart, at 760 and 850 nm."""
    intensity = _fnirs_mat.cw_raw(
        np.ones((n_times, 2)),
        10.0,
        [1, 1],
        [1, 1],
        [760.0, 850.0],
        {1: np.zeros(3)},
        {1: np.array([0.03, 0, 0])},
    )
    return mne.preprocessing.nirs.optical_density(intensity)


def test_cw_raw_pairs_wavelengths_and_positions() -> None:
    # measurements as a HOMER MeasList orders them: every pair at 760 nm, then at 850 nm
    sources, detectors = [1, 2, 1, 2], [1, 1, 1, 1]
    wavelengths = [760.0, 760.0, 850.0, 850.0]
    data = np.arange(4.0)[None] + np.ones((50, 1))
    pos = {1: np.array([0.0, 0.0, 0.0]), 2: np.array([0.03, 0.0, 0.0])}
    det = {1: np.array([0.0, 0.03, 0.0])}
    raw = _fnirs_mat.cw_raw(data, 10.0, sources, detectors, wavelengths, pos, det)
    assert raw.ch_names == ["S1_D1 760", "S1_D1 850", "S2_D1 760", "S2_D1 850"]
    np.testing.assert_allclose(raw.get_data()[:, 0], [1.0, 3.0, 2.0, 4.0])
    distances = mne.preprocessing.nirs.source_detector_distances(raw.info)
    np.testing.assert_allclose(distances, [0.03, 0.03, 0.03 * 2**0.5, 0.03 * 2**0.5])
    od = mne.preprocessing.nirs.optical_density(raw)
    hb = mne.preprocessing.nirs.beer_lambert_law(od, ppf=0.1)
    assert hb.get_channel_types() == ["hbo", "hbr"] * 2


def test_hb_raw_names_channels_as_mne_requires() -> None:
    rng = np.random.default_rng(0)
    hbo, hbr = rng.normal(size=(100, 3)), rng.normal(size=(100, 3))
    raw = _fnirs_mat.hb_raw(hbo, hbr, 10.0, np.full((3, 3), np.nan))
    assert raw.ch_names[:3] == ["S1_D1 hbo", "S1_D1 hbr", "S2_D2 hbo"]
    np.testing.assert_allclose(raw.get_data()[1], hbr[:, 0])
    tddr = mne.preprocessing.nirs.temporal_derivative_distribution_repair(raw)
    assert np.isfinite(tddr.get_data()).all()


@pytest.mark.parametrize("y", [np.array([[1, 0, 1], [0, 1, 0]]), np.array([1, 1, 1])])
def test_bbci_events(y: np.ndarray) -> None:
    classes = np.array(["LMI", "RMI"]) if y.ndim == 2 else "session"
    mrk = types.SimpleNamespace(time=np.array([1000, 2500, 4000]), y=y, className=classes)
    events = _fnirs_mat.bbci_events(mrk, {"LMI": "left_hand", "RMI": "right_hand"}, 10.0)
    np.testing.assert_allclose(events.start, [1.0, 2.5, 4.0])
    expected = (
        ["left_hand", "right_hand", "left_hand"] if y.ndim == 2 else ["session"] * 3
    )
    assert list(events.description) == expected
    assert (events.duration == 10.0).all()


def test_od_as_cw_recovers_optical_density() -> None:
    rng = np.random.default_rng(0)
    od = _one_pair_optical_density(200)
    od._data[:] = rng.normal(scale=0.01, size=od._data.shape)
    raw = _fnirs_mat.od_as_cw(od)
    assert raw.get_channel_types() == ["fnirs_cw_amplitude"] * 2
    recovered = mne.preprocessing.nirs.optical_density(raw).get_data()
    offset = recovered - od.get_data()
    np.testing.assert_allclose(offset, offset[:, :1] * np.ones_like(offset), atol=1e-12)


def test_bbci_hb_raw_keeps_channel_numbers() -> None:
    labels = ["Ch1oxy", "Ch3oxy", "Ch1deoxy", "Ch3deoxy"]
    mat = {
        "nfo": types.SimpleNamespace(clab=np.array(labels), fs=10.0),
        "dat": types.SimpleNamespace(yUnit="mmol/L"),
        **{f"ch{k}": np.full(50, float(k)) for k in range(1, 5)},
    }
    raw = _fnirs_mat.bbci_hb_raw(mat, "test")
    assert raw.ch_names == ["S1_D1 hbo", "S1_D1 hbr", "S3_D3 hbo", "S3_D3 hbr"]
    np.testing.assert_allclose(raw.get_data()[:, 0], [1e-3, 3e-3, 2e-3, 4e-3])
    with pytest.raises(ValueError, match="unexpected channels"):
        _fnirs_mat.bbci_hb_raw(
            {**mat, "nfo": types.SimpleNamespace(clab=np.array(labels[::-1]), fs=10.0)},
            "test",
        )


def _homer_file(tmp_path: tp.Any, unit: str | None = "cm") -> tp.Any:
    """A Homer ``.nirs`` (MATLAB v5) of one pair at 760 / 850 nm, 10 Hz from t = 2 s,
    two conditions (the second unnamed) and an empty one."""
    import scipy.io

    time = 2.0 + np.arange(100) / 10.0
    marks = np.zeros((100, 3))
    marks[[10, 50], 0] = 1
    marks[30, 1] = 2
    sd: dict[str, tp.Any] = {
        "Lambda": np.array([760.5, 850.0]),  # truncated, as MNE's SNIRF reader does
        "MeasList": np.array([[1, 1, 1, 1], [1, 1, 1, 2]]),
        "SrcPos": np.array([[0.0, 0.0, 0.0]]),
        "DetPos": np.array([[3.0, 0.0, 0.0]]),
    }
    if unit is not None:
        sd["SpatialUnit"] = unit
    path = tmp_path / "sub.nirs"
    names = np.array(["Left", "", "Empty"], dtype=object)
    data = {
        "d": np.ones((100, 2)),
        "t": time[:, None],
        "s": marks,
        "SD": sd,
        "CondNames": names,
    }
    scipy.io.savemat(path, data)
    return path


def test_homer_nirs(tmp_path: tp.Any) -> None:
    raw, events = _fnirs_mat.homer_nirs(_homer_file(tmp_path))
    assert raw.ch_names == ["S1_D1 760", "S1_D1 850"]
    assert raw.info["chs"][0]["loc"][9] == 760
    assert raw.info["sfreq"] == pytest.approx(10.0)
    np.testing.assert_allclose(raw.info["chs"][0]["loc"][6:9], [0.03, 0, 0])  # cm
    # onsets from the first sample, sorted; the unnamed column by its number
    assert events.start.tolist() == pytest.approx([1.0, 3.0, 5.0])
    assert events.description.tolist() == ["Left", "2", "Left"]
    assert events.value.tolist() == [1.0, 2.0, 1.0]


def test_homer_nirs_unit(tmp_path: tp.Any) -> None:
    with pytest.raises(ValueError, match="SpatialUnit"):
        _fnirs_mat.homer_nirs(_homer_file(tmp_path, unit=None))
    raw, _ = _fnirs_mat.homer_nirs(_homer_file(tmp_path, unit=None), unit="mm")
    np.testing.assert_allclose(raw.info["chs"][0]["loc"][6:9], [0.003, 0, 0])


def test_snirf_stimuli(tmp_path: tp.Any) -> None:
    import h5py

    path = tmp_path / "sub.snirf"
    with h5py.File(path, "w") as snirf:
        snirf["nirs/data1/time"] = 2.0 + np.arange(100) / 10.0
        snirf["nirs/metaDataTags/TimeUnit"] = np.array([b"s"])
        snirf["nirs/stim2/name"] = np.array([b"rest"])
        snirf["nirs/stim2/data"] = np.array([5.0, 3.0, 1.0])  # one stimulus: a vector
        snirf["nirs/stim10/name"] = b"1"  # scalar name
        snirf["nirs/stim10/data"] = np.array([[3.0, 10.0, 1.0], [7.0, 10.0, 2.0]])
        snirf["nirs/stim01/name"] = b"1"  # Homer3's copy of a group
        snirf["nirs/stim01/data"] = np.array([[3.0, 10.0, 1.0], [7.0, 10.0, 2.0]])
        snirf["nirs/stim3/name"] = b"empty"
        snirf["nirs/stim3/data"] = np.zeros(0)
    events = _fnirs_mat.snirf_stimuli(path)
    # from the first sample, sorted, each copied row once, durations as stored
    assert events.start.tolist() == pytest.approx([1.0, 3.0, 5.0])
    assert events.description.tolist() == ["1", "rest", "1"]
    assert events.duration.tolist() == [10.0, 3.0, 10.0]
    assert events.value.tolist() == [1.0, 1.0, 2.0]
    assert set(events.type) == {"Stimulus"}
