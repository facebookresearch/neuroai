# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import mne
import numpy as np
import pytest

from neuralfetch.utils import fnirs_placement as fp
from neuralset.extractors import channels

SITES = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]


def _drawing(shape: tuple[int, int], spacing: float = 0.03) -> np.ndarray:
    """A flat probe drawing: a grid of midpoints ``spacing`` apart (m), z = 0, off the
    origin (a [0, 0, 0] position is unknown)."""
    x, y = np.meshgrid(np.arange(1, shape[0] + 1), np.arange(1, shape[1] + 1))
    x, y = x * spacing, y * spacing  # type: ignore[assignment]
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def _locs(mids: np.ndarray, separation: float = 0.03) -> np.ndarray:
    """``(n, 12)`` ``loc`` rows: source and detector ``separation`` apart along x."""
    locs = np.zeros((len(mids), 12))
    locs[:, :3] = mids
    locs[:, 3:6] = mids - [separation / 2, 0.0, 0.0]
    locs[:, 6:9] = mids + [separation / 2, 0.0, 0.0]
    return locs


def _keys(n: int) -> list[str]:
    return [f"S{i + 1}_D{i + 1}" for i in range(n)]


def _near(points: np.ndarray, site: str, tolerance: float = 0.01) -> bool:
    """Whether the scalp point nearest the centroid of ``points`` lies within
    ``tolerance`` (m) of the scalp point nearest the 10-05 ``site``."""
    ends = fp.on_scalp(np.array([points.mean(0), SITES[site]]))
    return bool(np.linalg.norm(ends[0] - ends[1]) < tolerance)


def test_flat_drawings_at_their_anchors() -> None:
    drawing = _drawing((3, 4))
    mids, sources, detectors = fp.Placement(anchors=("Cz",)).positions(
        _locs(drawing), _keys(len(drawing))
    )
    assert channels.fsaverage_scalp().query(mids)[0].max() < 1e-6
    assert _near(mids, "Cz")
    # the drawing's geometry along the scalp: neighbors ~30 mm apart, x to the right
    assert 0.025 < np.linalg.norm(mids[1] - mids[0]) < 0.035 and mids[1, 0] > mids[0, 0]
    assert mids[3, 1] > mids[0, 1]  # y to the front
    # the optodes too: ~30 mm apart, around their midpoint
    np.testing.assert_allclose(
        np.linalg.norm(detectors - sources, axis=1), 0.03, atol=3e-3
    )
    assert np.linalg.norm((sources + detectors) / 2 - mids, axis=1).max() < 0.004
    # a drawing in cm read as mm (separations of 3 mm): the same placement
    small = fp.Placement(anchors=("Cz",)).positions(
        _locs(drawing / 10, 0.003), _keys(len(drawing))
    )
    np.testing.assert_allclose(small[0], mids, atol=1e-6)
    # as many patches as anchors: one patch per anchor, left to right
    patches = np.r_[_drawing((2, 2)), _drawing((2, 2)) + [0.0, 0.15, 0.0]]
    mids, _, _ = fp.Placement(anchors=("AF7", "AF8")).positions(_locs(patches), _keys(8))
    assert _near(mids[:4], "AF7") and _near(mids[4:], "AF8")


def test_one_drawing_over_both_sides() -> None:
    strip = _drawing((2, 6))  # 30 x 150 mm, long along the drawing's y
    mids, _, _ = fp.Placement(anchors=("C3", "C4")).positions(_locs(strip), _keys(12))
    # turned left-right, each half over one motor cortex
    left, right = mids[mids[:, 0] < 0], mids[mids[:, 0] > 0]
    assert len(left) == len(right) == 6 and _near(left, "C3") and _near(right, "C4")
    # a midline anchor too: the drawing stays whole, long axis left-right, on the midline
    placement = fp.Placement(anchors=("F3", "AFz", "F4"))
    mids, _, _ = placement.positions(_locs(strip), _keys(12))
    assert np.ptp(mids[:, 0]) > 0.1 and np.ptp(mids[:, 1]) < 0.06
    assert abs(mids[:, 0].mean()) < 0.01


def test_drawn_patches_at_their_anchors() -> None:
    # two 2 x 2 patches drawn from above (x right, y forward), stacked: S1/S2 + D1/D2
    # on top, S3/S4 + D3/D4 below; the paper puts the top one right, the bottom one left
    mids = np.r_[_drawing((2, 2)) + [0.0, 0.1, 0.0], _drawing((2, 2))]
    keys = [f"S{i // 2 + 1}_D{i % 2 + 1}" for i in range(4)]
    keys += [f"S{i // 2 + 3}_D{i % 2 + 3}" for i in range(4)]
    patches = {"C3": ("S3", "S4", "D3", "D4"), "C4": ("S1", "S2", "D1", "D2")}
    placement = fp.Placement(anchors=("C3", "C4"), patches=patches)
    placed, sources, detectors = placement.positions(_locs(mids), keys)
    assert _near(placed[:4], "C4") and _near(placed[4:], "C3")
    for patch in (placed[:4], placed[4:]):  # as drawn: x to the right, y to the front
        assert patch[1, 0] > patch[0, 0] and patch[2, 1] > patch[0, 1]
    # the optodes follow their channel's patch
    assert np.linalg.norm((sources + detectors) / 2 - placed, axis=1).max() < 0.004
    # the rule alone turns the strip and puts the top patch left
    rule, _, _ = fp.Placement(anchors=("C3", "C4")).positions(_locs(mids), keys)
    assert rule[:4, 0].mean() < 0
    # a channel outside the listed patches: no position
    keys[-1] = "S9_D9"
    placed, _, _ = placement.positions(_locs(mids), keys)
    assert np.isnan(placed[-1]).all() and np.isfinite(placed[:-1]).all()


def _tangent(points: np.ndarray, site: str, mirror: bool) -> np.ndarray:
    """2-D ``points`` (m, centered on their mean) on the scalp's tangent plane at
    ``site``, mirrored or not."""
    centre, _ = fp.scalp_sphere()
    anchor = fp.on_scalp(np.array([SITES[site]]))[0]
    normal = (anchor - centre) / np.linalg.norm(anchor - centre)
    first = np.cross(normal, [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    offsets = points - points.mean(0)
    return (
        anchor
        + np.outer(offsets[:, 0] * (-1 if mirror else 1), first)
        + np.outer(offsets[:, 1], second)
    )


def test_published_channel_coordinates_replace_a_drawing() -> None:
    # two patches drawn stacked (m, z = 0), each seen from its own side; the last
    # channel of each patch (S2_D2, S4_D4) is a short one the table does not list
    sources = np.array([[0.0, 0.0], [0.03, 0.03], [0.0, 0.1], [0.03, 0.13]])
    detectors = np.array([[0.03, 0.0], [0.0, 0.03], [0.03, 0.1], [0.0, 0.13]])
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)]
    keys = [f"S{s + 1}_D{d + 1}" for s, d in pairs]
    assert fp.probe_patches(keys) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    drawn_s = np.array([sources[s] for s, _ in pairs])
    drawn_d = np.array([detectors[d] for _, d in pairs])
    # the truth: each patch on the scalp's tangent plane at C4 / C3, the left one mirrored
    points = np.r_[drawn_s, drawn_d]
    true = np.empty((16, 3))
    for rows, site, mirror in (
        (np.r_[0:4, 8:12], "C4", False),
        (np.r_[4:8, 12:16], "C3", True),
    ):
        true[rows] = _tangent(points[rows], site, mirror)
    true_s, true_d = true[:8], true[8:]
    true_mids = (true_s + true_d) / 2
    listed = [0, 1, 2, 4, 5, 6]
    table = {keys[i]: tuple(true_mids[i] * 1000) for i in listed}
    locs = np.zeros((8, 12))
    locs[:, :2], locs[:, 3:5], locs[:, 6:8] = (drawn_s + drawn_d) / 2, drawn_s, drawn_d
    placement = fp.Placement(frame="mni", coordinates=table)
    mids, src, det = placement.positions(locs, keys)
    # the table's midpoints as they are (frame "mni"); the short ones from the drawing
    np.testing.assert_allclose(mids[listed], true_mids[listed], atol=1e-9)
    assert np.linalg.norm(mids - true_mids, axis=1).max() < 0.005  # the scalp's curve
    # source -> detector vectors: each patch's drawing (mirrored or not) onto the table
    vectors = det - src
    true_vectors = true_d - true_s
    cosine = (vectors * true_vectors).sum(1) / np.linalg.norm(vectors, axis=1) / 0.03
    assert cosine.min() > 0.99
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 0.03, atol=1e-3)
    # published optodes (mm, another frame: shifted and turned) win where both are listed
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    optodes = {
        f"S{i + 1}": tuple((true_s[pairs.index((i, i))] @ turn + 1) * 1000)
        for i in range(4)
    }
    optodes.update(
        {
            f"D{i + 1}": tuple((true_d[pairs.index((i, i))] @ turn + 1) * 1000)
            for i in range(3)
        }
    )
    with_optodes = fp.Placement(frame="mni", coordinates=table, optodes=optodes)
    _, src, det = with_optodes.positions(locs, keys)
    from_optodes = [i for i, (s, d) in enumerate(pairs) if d < 3]
    np.testing.assert_allclose(
        (det - src)[from_optodes], true_vectors[from_optodes], atol=1e-6
    )
    # a cortex frame: on the nearest scalp point
    cortex = fp.Placement(frame="mni_cortex", coordinates=table).positions(locs, keys)[0]
    assert channels.fsaverage_scalp().query(cortex)[0].max() < 1e-6


def test_mni152_coordinates_move_to_mni305() -> None:
    points = np.array([SITES[name] for name in ("C3", "C4", "Oz")])
    moved = np.linalg.norm(channels.mni152_to_mni305(points) - points, axis=1)
    assert ((0.001 < moved) & (moved < 0.004)).all()  # FreeSurfer's affine: a few mm


def _raw(locs: np.ndarray) -> mne.io.RawArray:
    names = [f"S{i + 1}_D{i + 1} {w}" for i in range(len(locs)) for w in (760, 850)]
    info = mne.create_info(names, 10.0, "fnirs_cw_amplitude")
    for i, ch in enumerate(info["chs"]):
        ch["loc"][:] = locs[i // 2]
        ch["loc"][9] = (760, 850)[i % 2]
    return mne.io.RawArray(np.ones((len(names), 5)), info, verbose=False)


def test_place_writes_the_head_frame_of_fsaverage() -> None:
    drawing = _drawing((3, 4))
    raw = fp.place(_raw(_locs(drawing)), fp.Placement(anchors=("Cz",)))
    expected = fp.Placement(anchors=("Cz",)).positions(_locs(drawing), _keys(12))
    locs = np.array([ch["loc"] for ch in raw.info["chs"]])[::2]  # one per pair
    to_mni = channels.fsaverage_head_to_mni()
    for column, points in zip((0, 3, 6), expected):
        mni = mne.transforms.apply_trans(to_mni, locs[:, column : column + 3])
        np.testing.assert_allclose(mni, points, atol=1e-9)
    assert {ch["coord_frame"] for ch in raw.info["chs"]} == {
        mne.io.constants.FIFF.FIFFV_COORD_HEAD
    }
    # fsaverage's fiducials in the head frame: the nasion on +y, the ears on x
    fiducials = {d["ident"]: d["r"] for d in raw.info["dig"]}
    assert abs(fiducials[2][0]) < 1e-6 and fiducials[2][1] > 0  # nasion
    assert fiducials[1][0] < 0 < fiducials[3][0] and abs(fiducials[1][1]) < 1e-6
    # a recording with depth keeps its MNI positions with recorded_frame "mni"
    mni = np.array([SITES[name] for name in ("C3", "C4", "Oz")])
    placement = fp.Placement(anchors=("Cz",), recorded_frame="mni")
    raw = fp.place(_raw(_locs(mni)), placement)
    head = np.array([ch["loc"][:3] for ch in raw.info["chs"]])[::2]
    np.testing.assert_allclose(mne.transforms.apply_trans(to_mni, head), mni, atol=1e-9)
    # and none without
    raw = fp.place(_raw(_locs(mni)), fp.Placement(anchors=("Cz",)))
    assert np.isnan([ch["loc"][:9] for ch in raw.info["chs"]]).all()


def test_the_studies_placements() -> None:
    from neuralfetch.studies import li2020brain
    from neuralfetch.studies import moralescervantes2025exploring as morales
    from neuralfetch.studies import openneuro_nemar_fnirs as nemar

    # no generic class is placed here: Ds005935's tables moved to Li2020Brain
    assert all(getattr(nemar, name).FNIRS_PLACEMENT is None for name in nemar.STUDIES)
    li = li2020brain.Li2020Brain.FNIRS_PLACEMENT
    table = morales.MoralesCervantes2025Exploring.FNIRS_PLACEMENT
    assert li is not None
    for study, placement in {"Li2020Brain": li, "Morales": table}.items():
        assert placement.frame == "mni152_cortex" and not placement.anchors, study
    assert len(li.coordinates) == 60 and len(li.optodes) == 40
    assert len(table.coordinates) == 20
    with pytest.raises(ValueError, match="anchors or coordinates"):
        fp.Placement().positions(_locs(_drawing((2, 2))), _keys(4))
