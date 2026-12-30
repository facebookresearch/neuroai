# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pytest

from neuralfetch.utils.hdf5 import H5Raw

N_CH, N_T = 6, 3000
CAL = 1e-6
LAYOUTS = ("time_major", "chan_major", "per_channel")


def _signal() -> np.ndarray:
    return np.random.default_rng(0).standard_normal((N_CH, N_T)).astype(np.float32)


def _info(ch_types: str | list[str] = "ecog") -> mne.Info:
    return mne.create_info([f"ch{i}" for i in range(N_CH)], 500.0, ch_types)


def _raw(tmp_path: Path, layout: str, signal: np.ndarray, **kwargs: tp.Any) -> H5Raw:
    path = tmp_path / f"{layout}.h5"
    with h5py.File(path, "w") as h5:
        if layout == "per_channel":
            for i, row in enumerate(signal):
                h5.create_dataset(f"e{i}", data=row)
            dataset: str | list[str] = [f"e{i}" for i in range(len(signal))]
        else:
            h5.create_dataset("d", data=signal.T if layout == "time_major" else signal)
            dataset = "d"
    kwargs.setdefault("info", _info())
    kwargs.setdefault("cal", CAL)
    return H5Raw(path, dataset=dataset, time_axis=int(layout == "chan_major"), **kwargs)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("block_samples", [1 << 21, 333], ids=["one_block", "blocked"])
def test_reads_match_source(tmp_path: Path, layout: str, block_samples: int) -> None:
    signal = _signal()
    raw = _raw(tmp_path, layout, signal, block_samples=block_samples)
    expect = signal * CAL
    assert raw.n_times == N_T
    assert np.allclose(raw.get_data(), expect)
    assert np.allclose(raw.get_data(start=17, stop=N_T - 3), expect[:, 17 : N_T - 3])
    assert np.allclose(raw.get_data(picks=[4, 1]), expect[[4, 1]])
    assert np.allclose(raw.get_data(picks=[2, 3, 4]), expect[[2, 3, 4]]), (
        "contiguous picks reach the reader as a slice rather than an index array"
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_reads_after_dropping_channels(tmp_path: Path, layout: str) -> None:
    signal = _signal()
    raw = _raw(tmp_path, layout, signal)
    raw.drop_channels(["ch0", "ch2"])
    assert np.allclose(raw.get_data(), (signal * CAL)[[1, 3, 4, 5]])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_projector_applied_on_read(tmp_path: Path, layout: str) -> None:
    signal = _signal()
    raw = _raw(tmp_path, layout, signal, info=_info("eeg"))
    raw.set_eeg_reference("average", projection=True, verbose=False)
    raw.apply_proj(verbose=False)
    assert raw._projector is not None, "no projector: the `mult` branch is untested"
    expect = raw._projector @ (signal * CAL)
    assert np.allclose(raw.get_data(), expect)
    assert np.allclose(raw.get_data(picks=[3, 0]), expect[[3, 0]])


@pytest.mark.parametrize("fill_nan", [True, False])
def test_fill_nan(tmp_path: Path, fill_nan: bool) -> None:
    signal = _signal()
    signal[:, 10:20] = [np.nan, np.inf, -np.inf, np.nan, np.nan] * 2
    gap = _raw(tmp_path, "time_major", signal, fill_nan=fill_nan).get_data()[:, 10:20]
    assert not gap.any() if fill_nan else not np.isfinite(gap).any()


def test_cal_scales_volt_channels_only(tmp_path: Path) -> None:
    signal = _signal()
    types = ["ecog"] * (N_CH - 1) + ["misc"]
    raw = _raw(tmp_path, "time_major", signal, info=_info(types))
    data = raw.get_data()
    assert np.allclose(data[:-1], signal[:-1] * CAL)
    assert np.allclose(data[-1], signal[-1])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("block_samples", [1 << 21, 333], ids=["one_block", "blocked"])
def test_window_exposes_one_stretch(
    tmp_path: Path, layout: str, block_samples: int
) -> None:
    signal = _signal()
    raw = _raw(tmp_path, layout, signal, window=(1000, 800), block_samples=block_samples)
    expect = signal[:, 1000:1800] * CAL
    assert raw.n_times == 800
    assert np.allclose(raw.get_data(), expect)
    assert np.allclose(raw.get_data(start=17, stop=760), expect[:, 17:760])
    assert np.allclose(raw.get_data(picks=[4, 1]), expect[[4, 1]])


@pytest.mark.parametrize("n_ch", [32, 64])
@pytest.mark.parametrize("block_samples", [1 << 21, 333], ids=["one_block", "blocked"])
def test_stored_dtype(tmp_path: Path, n_ch: int, block_samples: int) -> None:
    signal = np.random.default_rng(0).integers(-500, 500, (512, n_ch), dtype="<i2")
    path = tmp_path / "mistyped.h5"
    with h5py.File(path, "w") as h5:
        h5["d"] = np.frombuffer(signal.tobytes(), "<f8").reshape(-1, 32)
    info = mne.create_info(n_ch, 500.0, "seeg")
    kwargs: dict[str, tp.Any] = dict(cal=CAL, stored_dtype="<i2")
    kwargs["block_samples"] = block_samples
    raw = H5Raw(path, info.copy(), "d", **kwargs)
    expect = signal.T * CAL
    assert raw.n_times == 512
    assert np.allclose(raw.get_data(), expect)
    crop = raw.get_data(picks=[20, 3], start=7, stop=402)
    assert np.allclose(crop, expect[[20, 3], 7:402]), "from and to the middle of a row"
    raw = H5Raw(path, info.copy(), "d", window=(5, 400), **kwargs)
    assert np.allclose(raw.get_data(start=2), expect[:, 7:405])
    with pytest.raises(ValueError, match="do not hold whole samples"):
        H5Raw(path, mne.create_info(48, 500.0, "seeg"), "d", **kwargs)
    with pytest.raises(ValueError, match="time_axis=0"):
        H5Raw(path, info, "d", time_axis=1, **kwargs)


@pytest.mark.parametrize(
    "window", [(0, 0), (-1, 10), (N_T - 10, 11), (0, N_T + 1)], ids=range(4)
)
def test_rejects_window_outside_dataset(tmp_path: Path, window: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="falls outside the dataset"):
        _raw(tmp_path, "time_major", _signal(), window=window)


def test_rejects_inconsistent_layout(tmp_path: Path) -> None:
    signal = _signal()
    path = tmp_path / "per_channel.h5"
    with h5py.File(path, "w") as h5:
        for i, row in enumerate(signal):
            h5.create_dataset(f"e{i}", data=row)
        h5.create_dataset("short", data=signal[0, :5])
    names = [f"e{i}" for i in range(N_CH)]
    with pytest.raises(ValueError, match="must be 2-D"):
        H5Raw(path, _info(), "e0")
    with pytest.raises(ValueError, match="equal length"):
        H5Raw(path, _info(), names[:-1] + ["short"])
    with pytest.raises(ValueError, match="channels on disk"):
        H5Raw(path, mne.create_info(["one"], 500.0, "ecog"), names)
    with pytest.raises(ValueError, match="no dataset names"):
        H5Raw(path, _info(), [])
    with pytest.raises(ValueError, match="expected 0"):
        H5Raw(path, _info(), names, time_axis=2)
