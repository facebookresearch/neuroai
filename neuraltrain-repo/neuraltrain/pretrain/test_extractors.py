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

import neuralset as ns

from .extractors import FnirsHeadPositions, PairedFnirsExtractor

# NeuralBench-fNIRS preprocessing, as fnirs.yaml's extractor
PREPROCESSING: dict[str, tp.Any] = {
    "picks": ("fnirs",),
    "compute_optical_density": True,
    "apply_tddr": True,
    "compute_heamo_response": True,
    "filter": (0.01, 0.5),
    "on_filter_too_long": "drop",
    "frequency": 5.0,
    "baseline": None,
    "scaler": "RobustScaler",
    "clamp": 5.0,
    "fill_non_finite": 0.0,
}


def _raw(pairs: list[tuple[int, int]]) -> mne.io.RawArray:
    """Raw intensities of ``pairs``, every pair at one wavelength then at the other,
    as most deposits list them."""
    names = [f"S{s}_D{d} {w}" for w in (760, 850) for s, d in pairs]
    info = mne.create_info(names, 10.0, "fnirs_cw_amplitude")
    for ch, name in zip(info["chs"], names):
        s, d, wavelength = int(name[1]), int(name[4]), int(name.split()[1])
        source, detector = np.array([s, 0, 0]) * 0.03, np.array([0, d, 0]) * 0.03
        ch["loc"][:3] = (source + detector) / 2
        ch["loc"][3:6], ch["loc"][6:9], ch["loc"][9] = source, detector, wavelength
    data = 1 + 0.01 * np.random.default_rng(0).standard_normal((len(names), 600))
    return mne.io.RawArray(data, info, verbose=False)


def test_extractor_puts_each_pair_hbo_before_its_hbr() -> None:
    pairs = [(1, 1), (1, 2), (2, 1)]
    raw = _raw(pairs)
    extractor = PairedFnirsExtractor(
        compute_optical_density=True, compute_heamo_response=True
    )

    event = types.SimpleNamespace(frequency=10.0)
    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert ta.ch_names == [f"S{s}_D{d} {c}" for s, d in pairs for c in ("hbo", "hbr")]


def test_max_pairs_are_drawn_within_the_distance_band() -> None:
    # separations: (1, 1) 42 mm, (1, 2) and (2, 1) 67 mm, (2, 2) 85 mm, (3, 1) 95 mm
    raw = _raw([(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)])
    extractor = PairedFnirsExtractor(
        compute_optical_density=True,
        compute_heamo_response=True,
        distance_threshold=0.04,
        max_distance=0.07,
        max_pairs=2,
    )
    event = types.SimpleNamespace(frequency=10.0)

    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    pairs = {name.split()[0] for name in ta.ch_names}
    assert len(pairs) == 2 and pairs <= {"S1_D1", "S1_D2", "S2_D1"}


@pytest.mark.parametrize("by_name", [False, True])
def test_short_separations_go_and_unmeasured_pairs_stay(by_name: bool) -> None:
    # separations: (1, 1) 42 mm; (1, 2) 8 mm once moved; (2, 1) none (NaN); (3, 1)
    # none (source and detector at one point, as Shin2018SimultaneousFnirs)
    raw = _raw([(1, 1), (1, 2), (2, 1), (3, 1)])
    for ch in raw.info["chs"]:
        pair = ch["ch_name"].split()[0]
        if pair == "S1_D2":
            ch["loc"][6:9] = ch["loc"][3:6] + [0.0, 0.008, 0.0]
        elif pair == "S2_D1":
            ch["loc"][:9] = np.nan
        elif pair == "S3_D1":
            ch["loc"][6:9] = ch["loc"][3:6]
    picks: dict[str, tp.Any] = {"picks": tuple(raw.ch_names)} if by_name else {}
    extractor = PairedFnirsExtractor(
        compute_optical_density=True,
        compute_heamo_response=True,
        distance_threshold=0.015,
        **picks,
    )
    event = types.SimpleNamespace(frequency=10.0)

    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert {name.split()[0] for name in ta.ch_names} == {"S1_D1", "S2_D1", "S3_D1"}
    # neuralset's FnirsExtractor raises on the NaN separation
    with pytest.raises(ValueError, match="NaN"):
        ns.extractors.FnirsExtractor(
            compute_optical_density=True,
            compute_heamo_response=True,
            distance_threshold=0.015,
        )._preprocess_raw(raw.copy(), event)  # type: ignore[arg-type]


def test_extractor_takes_haemoglobin_recordings_as_they_are() -> None:
    # a deposit of HbO / HbR, not intensities (e.g. Shin2018SimultaneousFnirs)
    pairs = [(1, 1), (2, 1)]
    names = [f"S{s}_D{d} {c}" for c in ("hbr", "hbo") for s, d in pairs]
    info = mne.create_info(names, 10.0, [n.split()[1] for n in names])
    for ch, name in zip(info["chs"], names):
        ch["loc"][:3] = [int(name[1]) * 0.03, 0.03, 0.0]
    data = 1e-6 * np.random.default_rng(0).standard_normal((len(names), 600))
    raw = mne.io.RawArray(data, info, verbose=False)
    extractor = PairedFnirsExtractor(**PREPROCESSING)

    event = types.SimpleNamespace(frequency=10.0)
    ta = extractor._preprocess_raw(raw, event)  # type: ignore[arg-type]

    assert ta.ch_names == [f"S{s}_D{d} {c}" for s, d in pairs for c in ("hbo", "hbr")]
    assert np.isfinite(np.asarray(ta.data)).all()


def test_extractor_keeps_max_pairs_spread_over_the_montage() -> None:
    # pairs (s, 1) along a line: the two ends are the farthest apart
    raw = _raw([(s, 1) for s in range(1, 8)])
    raw = raw.reorder_channels(sorted(raw.ch_names))

    kept = PairedFnirsExtractor._spread_pairs(raw, 2).ch_names

    assert kept == ["S1_D1 760", "S1_D1 850", "S7_D1 760", "S7_D1 850"]
    assert PairedFnirsExtractor._spread_pairs(raw, 7).ch_names == raw.ch_names


def _fiducial_raw(nasion, lpa, rpa) -> mne.io.RawArray:
    info = mne.create_info(["S1_D1 hbo"], 10.0, "hbo")
    montage = mne.channels.make_dig_montage(
        nasion=nasion, lpa=lpa, rpa=rpa, coord_frame="unknown"
    )
    with info._unlock():
        info["dig"] = montage.dig
    return mne.io.RawArray(np.zeros((1, 10)), info, verbose=False)


def test_head_frame_transforms() -> None:
    # colin27_1005's native positions land on its head-frame ones
    montage = mne.channels.make_standard_montage("colin27_1005")
    native = np.array(list(montage.get_positions()["ch_pos"].values()))
    info = mne.create_info(montage.ch_names, 1.0, "eeg")
    info.set_montage(montage)
    head = np.array([ch["loc"][:3] for ch in info["chs"]])
    trans = FnirsHeadPositions._head_trans("colin27", None, native)  # type: ignore[arg-type]
    np.testing.assert_allclose(mne.transforms.apply_trans(trans, native), head, atol=1e-6)
    # MNI: fsaverage's fiducials go to the head axes
    fids = {int(f["ident"]): f["r"] for f in mne.coreg.get_mni_fiducials("fsaverage")}
    trans = FnirsHeadPositions._head_trans("mni", None, native)  # type: ignore[arg-type]
    lpa, nasion, rpa = (mne.transforms.apply_trans(trans, fids[i]) for i in (1, 2, 3))
    np.testing.assert_allclose([lpa[1:], rpa[1:], nasion[[0, 2]]], 0.0, atol=1e-6)
    # SNIRF landmarks read 1e6 x too large: the same transform as the right ones
    canonical = dict(nasion=[0.0, 0.1, 0.0], lpa=[-0.08, 0.0, 0.0], rpa=[0.08, 0.0, 0.0])
    points = np.array([[0.0, 0.09, 0.05], [0.05, 0.0, 0.09]])
    for factor in (1.0, 1e6):
        raw = _fiducial_raw(**{k: np.array(v) * factor for k, v in canonical.items()})
        event = types.SimpleNamespace(read=lambda raw=raw: raw)
        trans = FnirsHeadPositions._head_trans("landmarks", event, points)  # type: ignore[arg-type]
        np.testing.assert_allclose(trans, np.eye(4), atol=1e-9)


def test_head_positions_are_decimetres_and_checked(monkeypatch) -> None:
    raw = _fiducial_raw(
        nasion=[0.0, 0.1, 0.0], lpa=[-0.08, 0.0, 0.0], rpa=[0.08, 0.0, 0.0]
    )
    extractor = FnirsHeadPositions(
        event_types="Fnirs", head_frames={"Head2026": "landmarks"}
    )
    event = types.SimpleNamespace(read=lambda: raw, extra={"study": "Head2026"})
    points = np.array([[0.0, 0.09, 0.05], [0.05, 0.0, 0.09], [np.nan] * 3])
    monkeypatch.setattr(
        FnirsHeadPositions, "_named_positions", lambda self, ta, c: points.copy()
    )

    out = extractor._per_recording(event, None)  # type: ignore[arg-type]

    np.testing.assert_allclose(out[:2].numpy(), points[:2] * 10, atol=1e-6)
    assert (out[2] == FnirsHeadPositions.INVALID_VALUE).all()
    # a left-handed frame (x left): the same head positions, z up again
    mirrored = _fiducial_raw(
        nasion=[0.0, 0.1, 0.0], lpa=[0.08, 0.0, 0.0], rpa=[-0.08, 0.0, 0.0]
    )
    flipped = points * [-1, 1, 1]
    monkeypatch.setattr(
        FnirsHeadPositions, "_named_positions", lambda self, ta, c: flipped.copy()
    )
    left = types.SimpleNamespace(read=lambda: mirrored, extra={"study": "Head2026"})
    out = extractor._per_recording(left, None)  # type: ignore[arg-type]
    np.testing.assert_allclose(out[:2].numpy(), points[:2] * 10, atol=1e-6)
    far = points * 3  # 0.3 m from the head origin: a wrong unit or frame
    monkeypatch.setattr(
        FnirsHeadPositions, "_named_positions", lambda self, ta, c: far.copy()
    )
    # a recording without fiducials keeps relative positions
    bare = types.SimpleNamespace(
        read=lambda: _fiducial_raw(None, None, None), extra={"study": "Head2026"}
    )
    monkeypatch.setattr(
        ns.extractors.ChannelPositions,
        "_per_recording",
        lambda self, event, ta: "relative",
    )
    assert extractor._per_recording(bare, None) == "relative"  # type: ignore[arg-type]
    # a recording out of the usual radius (0.06 m) but not a unit error: relative too
    near = points * 0.6
    monkeypatch.setattr(
        FnirsHeadPositions, "_named_positions", lambda self, ta, c: near.copy()
    )
    assert extractor._per_recording(event, None) == "relative"  # type: ignore[arg-type]
    monkeypatch.setattr(
        FnirsHeadPositions, "_named_positions", lambda self, ta, c: far.copy()
    )
    mni = FnirsHeadPositions(event_types="Fnirs", head_frames={"Head2026": "mni"})
    with pytest.raises(ValueError, match="head origin"):
        mni._per_recording(event, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="times the channel positions"):
        extractor._per_recording(event, None)  # type: ignore[arg-type]
