# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import numpy as np
import pytest

from neuralset.events.etypes import Kinematics
from neuralset.extractors.kinematics import KinematicsExtractor

_NATIVE = 50.0
_SAMPLES = 200


def test_kinematics_cropping(tmp_path: Path) -> None:
    data = {
        "hand": np.arange(200 * 2, dtype=np.float32).reshape(200, 2),
    }
    fp = tmp_path / "kinematics.npz"
    np.savez(fp, hand=data["hand"])
    event = Kinematics.from_dict(
        dict(
            type="Kinematics",
            start=0.0,
            timeline="whatever",
            filepath=fp,
            offset=0.5,  # 0.5s * 50Hz = 25 samples
            duration=1.0,  # 1.0s * 50Hz = 50 samples
            frequency=50.0,
        )
    )
    out = event.read()
    assert isinstance(out, dict)
    out_hand = out["hand"]
    assert out_hand.shape == (50, 2)
    np.testing.assert_array_equal(out_hand[0], data["hand"][25])
    np.testing.assert_array_equal(out_hand[-1], data["hand"][25 + 49])


@pytest.mark.parametrize(
    "frequency, expected",
    [("native", _NATIVE), (_NATIVE, _NATIVE), (_NATIVE / 2, _NATIVE / 2)],
    ids=["native", "native_as_float", "resampled"],
)
def test_kinematics_extractor_frequency(
    tmp_path: Path, frequency: tp.Literal["native"] | float, expected: float
) -> None:
    hand = np.arange(_SAMPLES * 2, dtype=np.float32).reshape(_SAMPLES, 2)
    fp = tmp_path / "kinematics.npz"
    np.savez(fp, hand=hand)
    event = Kinematics.from_dict(
        dict(
            type="Kinematics",
            start=0.0,
            timeline="whatever",
            filepath=fp,
            offset=0.0,
            duration=_SAMPLES / _NATIVE,
            frequency=_NATIVE,
        )
    )

    (out,) = KinematicsExtractor(frequency=frequency)._get_data([event])

    assert out.frequency == expected
    assert out.data.dtype == np.float32, "float64 targets break MSELoss backward"
    assert out.data.shape[0] == 2, "xy, time-last for TimedArray"
    assert out.data.shape[1] == pytest.approx(_SAMPLES * expected / _NATIVE, abs=1)
    if expected == _NATIVE:
        np.testing.assert_array_equal(out.data, hand.T)


def test_missing_frames(tmp_path: Path) -> None:
    hand = np.random.default_rng(0).normal(3.0, 2.0, (200, 2)).astype(np.float32)
    hand[[7, 120], 0] = np.nan  # unresolved frames
    np.savez(tmp_path / "kinematics.npz", hand=hand)
    event = Kinematics.from_dict(
        dict(
            type="Kinematics",
            start=0.0,
            timeline="whatever",
            filepath=tmp_path / "kinematics.npz",
            duration=4.0,
            frequency=_NATIVE,
        )
    )
    out = KinematicsExtractor(standardize=True)._preprocess(event).data
    expected = (hand - np.nanmean(hand, axis=0)) / np.nanstd(hand, axis=0)
    np.testing.assert_allclose(out, expected.T, atol=1e-5)
    hand[120, 0] = np.inf
    np.savez(tmp_path / "kinematics.npz", hand=hand)
    filled = KinematicsExtractor(standardize=True, fill_non_finite=0.0)
    data = filled._preprocess(event).data
    np.testing.assert_array_equal(data[0, [7, 120]], 0.0)
    np.testing.assert_allclose(data[1], expected[:, 1], atol=1e-5)
    np.testing.assert_allclose(
        data[0, :7],
        expected[:7, 0],
        atol=1e-5,
        err_msg="filled frames must stay out of the statistics",
    )
    resampled = filled.model_copy(update={"frequency": _NATIVE / 2})
    assert np.isfinite(resampled._preprocess(event).data).all(), (
        "fill must happen before resampling, which spreads the NaNs"
    )


def test_query_and_degrees(tmp_path: Path) -> None:
    position = np.random.default_rng(0).normal(size=(200, 2)).astype(np.float32)
    direction = np.full((200, 1), 359.0, dtype=np.float32)
    direction[100:] = 1.0  # crossing 0 degrees
    np.savez(tmp_path / "kinematics.npz", position=position, direction=direction)
    events = [
        Kinematics.from_dict(
            dict(
                type="Kinematics",
                start=0.0,
                timeline="whatever",
                filepath=tmp_path / "kinematics.npz",
                duration=4.0,
                frequency=_NATIVE,
                study=study,
            )
        )
        for study in ("Nav", "Pose")
    ]
    extractor = KinematicsExtractor(
        standardize=True, degrees=["direction"], query="study == 'Nav'"
    )
    selected = extractor._get_relevant_events(events, None, start=0.0, duration=4.0)
    assert selected == events[:1]
    out = extractor._preprocess(events[0]).data
    assert out.shape == (4, 200), "x, y, cos, sin"
    radians = np.deg2rad(direction[:, 0])
    np.testing.assert_allclose(out[2:], [np.cos(radians), np.sin(radians)], atol=1e-6)
    np.savez(tmp_path / "angles.npz", direction=direction)
    alone = events[0].model_copy(update={"filepath": tmp_path / "angles.npz"})
    angles = KinematicsExtractor(degrees=["direction"])._preprocess(alone).data
    np.testing.assert_allclose(
        angles,
        out[2:],
        atol=1e-6,
        err_msg="a degrees-only recording must give the same cos/sin",
    )
