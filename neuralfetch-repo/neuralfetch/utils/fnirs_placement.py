# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper placements of fNIRS recordings whose deposits store flat probe drawings.

A study class whose ``FNIRS_PLACEMENT`` is set (its paper placement, next to the
class, with its sources) writes the placed 3-D positions into its recordings
(:func:`place`): each channel's midpoint, source and detector in
MNE's head frame of fsaverage (MNI305 moved by the inverse of
:func:`~neuralset.extractors.channels.fsaverage_head_to_mni`, the frame of digitized
recordings), with fsaverage's fiducials. So every reader takes the same positions:
``ChannelPositions(coord_frame="head")`` as they are, neuraltrain.pretrain's
``FnirsChannelFeatures`` through its ``"head"`` frame (back to MNI305).

Placements (:class:`Placement`): a drawing placed on fsaverage's scalp at the 10-05
sites its paper states (:func:`anchored`, optionally per patch), or the per-channel
MNI coordinates its paper or deposit publishes, moved to the nearest scalp point (with
the drawing's source -> detector vectors, or those of its published optodes).
A recording without any position (no drawing) takes the coordinates alone, its
sources and detectors at its midpoints.
"""

import copy
import dataclasses
import functools
import logging
import typing as tp
from pathlib import Path

import mne
import numpy as np
from scipy import spatial
from scipy.cluster import hierarchy

from neuralset.extractors.channels import fsaverage_head_to_mni

logger = logging.getLogger(__name__)

#: FreeSurfer's published MNI152 -> MNI305 (fsaverage) affine (mm)
MNI152_TO_MNI305 = np.array(
    [
        [1.0022, 0.0071, -0.0177, 0.0528],
        [-0.0146, 0.9990, 0.0027, -1.5519],
        [0.0129, 0.0094, 1.0027, -1.2012],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
#: frames of per-channel coordinates on the cortex (moved to the nearest scalp point)
CORTEX_FRAMES = ("mni_cortex", "mni152_cortex")
#: loader argument of a placed study's recordings (its events' cache key)
PLACEMENT_VERSION = "v1"
_FSAVERAGE = Path(mne.__file__).parent / "data" / "fsaverage"


@dataclasses.dataclass(frozen=True)
class Placement:
    """Where a study's flat drawing goes (its class's ``FNIRS_PLACEMENT``).

    ``anchors``: 10-05 sites (:func:`anchored`); ``patches``: anchor -> optodes of
    the patch placed there as drawn; ``coordinates``: pair (``S1_D2``) -> MNI
    coordinates (mm) in ``frame`` (``"mni"``, or a :data:`CORTEX_FRAMES` one);
    ``optodes``: published optode positions (mm, any frame), for the source ->
    detector vectors; ``recorded_frame``: ``"mni"`` for a study whose 3-D recordings
    are MNI305 already (its flat ones placed)."""

    anchors: tuple[str, ...] = ()
    patches: tp.Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    frame: str | None = None
    coordinates: tp.Mapping[str, tuple[float, float, float]] = dataclasses.field(
        default_factory=dict
    )
    optodes: tp.Mapping[str, tuple[float, float, float]] = dataclasses.field(
        default_factory=dict
    )
    recorded_frame: str | None = None

    def positions(
        self, locs: np.ndarray, keys: tp.Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(midpoints, sources, detectors)``, each ``(channels, 3)`` MNI305 (m), of
        the channels of ``(channels, 12)`` ``loc`` rows (``keys``: ``S1_D2``), NaN
        where unknown."""
        nan = np.full((len(keys), 3), np.nan)
        drawn = located(locs[:, :3])
        if self.coordinates and not drawn.any():  # no drawing: the table, no optodes
            mids = self._table_midpoints(keys)
            return mids, mids.copy(), mids.copy()
        if not is_flat(locs[:, :3], drawn):
            if self.recorded_frame == "mni":
                return locs[:, :3].copy(), locs[:, 3:6].copy(), locs[:, 6:9].copy()
            logger.warning("a recording with depth, not a drawing: no positions")
            return nan, nan.copy(), nan.copy()
        if self.coordinates:
            mids = self._table_midpoints(keys)
            vectors = drawing_vectors(locs, keys, mids)
            if self.optodes:  # the published optodes where both are listed
                listed = optode_vectors(self.optodes, keys, mids)
                known = (listed != 0).any(axis=1)
                vectors[known] = listed[known]
            _fill_from_drawing(mids, locs, keys)  # after the fits: on the table only
            return mids, mids - vectors / 2, mids + vectors / 2
        if not self.anchors:
            raise ValueError("a placement needs anchors or coordinates")
        anchors, patches = list(self.anchors), None
        if self.patches:  # each channel in its source's patch
            anchors = list(self.patches)
            patch_of = {n: p for p, a in enumerate(anchors) for n in self.patches[a]}
            patches = np.array([patch_of.get(k.partition("_")[0], -1) for k in keys])
            drawn &= patches >= 0
            patches = patches[drawn]
        unit, n = drawing_unit(locs[drawn]), int(drawn.sum())
        mids, ends = anchored(
            locs[drawn, :2] * unit,
            anchors,
            extra=np.r_[locs[drawn, 3:5], locs[drawn, 6:8]] * unit,
            owners=np.r_[np.arange(n), np.arange(n)],
            patches=patches,
        )
        out = nan.copy(), nan.copy(), nan.copy()
        out[0][drawn], out[1][drawn], out[2][drawn] = mids, ends[:n], ends[n:]
        return out

    def _table_midpoints(self, keys: tp.Sequence[str]) -> np.ndarray:
        """``(channels, 3)`` MNI305 midpoints (m) of :attr:`coordinates`, moved to the
        nearest scalp point for a cortex frame, NaN for a pair it lacks."""
        nan = (np.nan,) * 3
        mids = np.array([self.coordinates.get(k, nan) for k in keys], float) / 1000
        mids = mids.reshape(-1, 3)
        known = np.isfinite(mids).all(axis=1)
        if self.frame == "mni152_cortex":
            mids[known] = mni152_to_mni305(mids[known])
        if self.frame in CORTEX_FRAMES:
            mids[known] = on_scalp(mids[known])
        return mids


def place(raw: tp.Any, placement: Placement) -> tp.Any:
    """``raw`` with its fNIRS channels' midpoints, sources and detectors at
    ``placement``'s positions (:meth:`Placement.positions`), in MNE's head frame of
    fsaverage, and fsaverage's fiducials; in place. Its source-detector separations
    are then the placed ones (distances on fsaverage's scalp), not the probe's."""
    picks = mne.pick_types(raw.info, fnirs=True, exclude=[])
    if not len(picks):
        return raw
    chs = [raw.info["chs"][i] for i in picks]
    locs = np.array([ch["loc"] for ch in chs], dtype=np.float64)
    keys = [ch["ch_name"].split(" ")[0] for ch in chs]  # S1_D2 760: S1_D2
    to_head = np.linalg.inv(fsaverage_head_to_mni())
    points = [
        mne.transforms.apply_trans(to_head, p) for p in placement.positions(locs, keys)
    ]
    for ch, mid, source, detector in zip(chs, *points):
        ch["loc"][:3], ch["loc"][3:6], ch["loc"][6:9] = mid, source, detector
        ch["coord_frame"] = mne.io.constants.FIFF.FIFFV_COORD_HEAD
    with raw.info._unlock():
        raw.info["dig"] = copy.deepcopy(_fsaverage_fiducials())  # cached
    return raw


@functools.cache
def _fsaverage_fiducials() -> list:
    """fsaverage's nasion and preauricular points in MNE's head frame (dig points)."""
    fiducials, _ = mne.io.read_fiducials(_FSAVERAGE / "fsaverage-fiducials.fif")
    to_head = np.linalg.inv(fsaverage_head_to_mni())
    named = {
        {1: "lpa", 2: "nasion", 3: "rpa"}[point["ident"]]: mne.transforms.apply_trans(
            to_head, point["r"]
        )
        for point in fiducials
    }
    return mne.channels.make_dig_montage(coord_frame="head", **named).dig


@functools.cache
def fsaverage_scalp() -> spatial.cKDTree:
    """KD-tree of points about 1 mm apart on fsaverage's scalp (MNE's
    ``fsaverage-head.fif``, MNI305 in meters)."""
    surface = mne.read_bem_surfaces(_FSAVERAGE / "fsaverage-head.fif", verbose=False)[0]
    corners = surface["rr"][surface["tris"]]  # shape: (triangles, 3, 3)
    steps = 9  # edges of ~9 mm
    grid = [(i, j, steps - i - j) for i in range(steps + 1) for j in range(steps + 1 - i)]
    weights = np.array(grid) / steps  # barycentric
    return spatial.cKDTree(np.einsum("wk,tkd->twd", weights, corners).reshape(-1, 3))


@functools.cache
def scalp_sphere() -> tuple[np.ndarray, float]:
    """Center and radius (m) of the sphere fitted to fsaverage's scalp above its
    preauricular points (MNI z > -40 mm)."""
    points = fsaverage_scalp().data
    points = points[points[:, 2] > -0.04]
    # |p|^2 = 2 c.p + (r^2 - |c|^2), linear in c and the constant
    design = np.c_[2 * points, np.ones(len(points))]
    solution, *_ = np.linalg.lstsq(design, (points**2).sum(1), rcond=None)
    centre = solution[:3]
    return centre, float(np.sqrt(solution[3] + centre @ centre))


def on_scalp(points: np.ndarray) -> np.ndarray:
    """The points of fsaverage's scalp nearest to ``points`` (MNI305, m)."""
    tree = fsaverage_scalp()
    return tree.data[tree.query(points)[1]]


def mni152_to_mni305(points: np.ndarray) -> np.ndarray:
    """``(n, 3)`` MNI152 points (m) in MNI305 (:data:`MNI152_TO_MNI305`, in mm)."""
    return mne.transforms.apply_trans(MNI152_TO_MNI305, points * 1000) / 1000


def located(points: np.ndarray) -> np.ndarray:
    """Mask of the ``(n, 3)`` points with a position (finite, not all zero)."""
    return np.isfinite(points).all(axis=1) & (points != 0).any(axis=1)


def is_flat(points: np.ndarray, located: np.ndarray) -> bool:
    """Whether the ``located`` points form a flat drawing (no depth)."""
    return bool(located.any() and np.ptp(points[located, 2]) < 1e-6)


def drawing_unit(locs: np.ndarray) -> float:
    """Power of 10 putting the median source-detector separation of ``(n, 12)``
    ``loc`` rows nearest 30 mm (the unit of a flat drawing)."""
    separation = np.median(np.linalg.norm(locs[:, 3:6] - locs[:, 6:9], axis=1))
    return 10.0 ** round(float(np.log10(0.03 / separation))) if separation else 1.0


@tp.overload
def anchored(
    layout: np.ndarray,
    anchors: tp.Sequence[str],
    *,
    patches: np.ndarray | None = None,
) -> np.ndarray: ...
@tp.overload
def anchored(
    layout: np.ndarray,
    anchors: tp.Sequence[str],
    extra: np.ndarray,
    owners: np.ndarray | None = None,
    patches: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...
def anchored(
    layout: np.ndarray,
    anchors: tp.Sequence[str],
    extra: np.ndarray | None = None,
    owners: np.ndarray | None = None,
    patches: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """MNI305 points (m) of a flat probe drawing's ``(n, 2)`` points (m; x to the
    subject's right, y to the front) placed on fsaverage's scalp at the 10-05
    ``anchors`` (MNE's ``colin27_1005``, whose native frame is fsaverage's).

    An elongated drawing (long axis 1.5 times the short one) with anchors spread
    left-right turns its long axis left-right. It splits into patches 60 mm apart
    (single linkage), or, with one patch and one anchor on each side of the midline,
    into its left and right halves. As many patches as anchors: each patch goes to
    one anchor, in left-to-right order (patches ordered along the drawing's axis of
    widest spread). Otherwise the drawing stays whole, at the mean direction of the
    anchors. A patch keeps its geometry along the scalp: the exponential map of
    fsaverage's scalp sphere at the anchor, then the nearest point of the scalp.

    ``extra`` (``(m, 2)`` points of the same drawing, e.g. its optodes) are placed
    with the same turn and patches, each with the patch of its ``owners`` point of
    ``layout`` (default: its nearest), without changing the placement of ``layout``:
    then ``(placed layout, placed extra)``.

    ``patches`` (patch index of each ``layout`` point, its paper's) replaces the rule:
    patch ``g`` goes to ``anchors[g]`` as drawn (no turn).
    """
    positions = mne.channels.make_standard_montage("colin27_1005").get_positions()
    targets = on_scalp(np.array([positions["ch_pos"][name] for name in anchors]))
    others = np.zeros((0, 2)) if extra is None else np.asarray(extra)
    if owners is None and len(others):
        owners = spatial.cKDTree(layout).query(others)[1]
    if patches is not None:  # each patch at its anchor, as drawn
        out, other_out = np.empty((len(layout), 3)), np.empty((len(others), 3))
        other_patches = patches[owners] if len(others) else np.zeros(0, dtype=int)
        for patch, target in enumerate(targets):
            members, mine = patches == patch, other_patches == patch
            centroid = layout[members].mean(0)
            out[members] = exponential_map(layout[members] - centroid, target)
            if mine.any():
                other_out[mine] = exponential_map(others[mine] - centroid, target)
        return out if extra is None else (out, other_out)
    targets = targets[targets[:, 0].argsort()]  # left to right
    origin = layout.mean(0)
    points = layout - origin
    others = others - origin
    spread = np.ptp(targets, axis=0)
    _, values, axes = np.linalg.svd(points, full_matrices=False)
    if len(targets) > 1 and spread[0] > spread[1] and values[0] > 1.5 * values[-1]:
        angle = np.arctan2(axes[0, 1], axes[0, 0])
        angle -= np.pi * np.round(angle / np.pi)  # long axis on x, the turn under 90 deg
        cos, sin = np.cos(-angle), np.sin(-angle)
        turn = np.array([[cos, sin], [-sin, cos]])
        points, others = points @ turn, others @ turn
    groups = np.zeros(len(points), dtype=int)
    if len(points) > 1:
        link = hierarchy.linkage(points, "single")
        groups = hierarchy.fcluster(link, 0.06, "distance") - 1
    bilateral = len(targets) == 2 and targets[0, 0] < -0.01 < 0.01 < targets[1, 0]
    if groups.max() == 0 and bilateral:
        groups = (points[:, 0] > 0).astype(int)
    # each extra point in its owner's patch
    other_groups = groups[owners] if len(others) else np.zeros(0, dtype=int)
    n_patches = int(groups.max()) + 1
    out, other_out = np.empty((len(points), 3)), np.empty((len(others), 3))
    if n_patches == len(targets) > 1:
        centroids = np.array([points[groups == g].mean(0) for g in range(n_patches)])
        axis = int(np.ptp(centroids, axis=0).argmax())
        for patch, target in zip(centroids[:, axis].argsort(), targets):
            members = groups == patch
            out[members] = exponential_map(points[members] - centroids[patch], target)
            mine = other_groups == patch
            if mine.any():
                offsets = others[mine] - centroids[patch]
                other_out[mine] = exponential_map(offsets, target)
    else:
        centre, _ = scalp_sphere()
        target = on_scalp((centre + (targets - centre).mean(0))[None])[0]
        out = exponential_map(points, target)
        if len(others):
            other_out = exponential_map(others, target)
    return out if extra is None else (out, other_out)


def exponential_map(offsets: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Points of fsaverage's scalp at ``(n, 2)`` tangent ``offsets`` (m; x to the
    right, y to the front) from ``anchor``: along great circles of the scalp sphere
    (arc length = offset length), then the nearest scalp point."""
    centre, radius = scalp_sphere()
    normal = (anchor - centre) / np.linalg.norm(anchor - centre)
    front = np.array([0.0, 1.0, 0.0]) - normal[1] * normal
    if np.linalg.norm(front) < 0.1:  # at the nasion or inion: up instead
        front = np.array([0.0, 0.0, 1.0]) - normal[2] * normal
    front /= np.linalg.norm(front)
    right = np.cross(front, normal)
    length = np.linalg.norm(offsets, axis=1, keepdims=True)
    direction = (offsets[:, :1] * right + offsets[:, 1:] * front) / np.maximum(
        length, 1e-12
    )
    angle = length / radius
    sphere = centre + radius * (np.cos(angle) * normal + np.sin(angle) * direction)
    return on_scalp(sphere)


def orthogonal_fit(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Matrix with orthonormal rows (``(k, 3)`` for ``k``-D ``source`` rows: a rotation,
    or one with a reflection for a table in a mirrored frame or a drawing seen from
    either side) and scale best mapping centered ``source`` rows onto centered ``target``
    rows (``source @ matrix * scale``; Procrustes, least squares)."""
    a, b = source - source.mean(0), target - target.mean(0)
    left, singular, right = np.linalg.svd(a.T @ b, full_matrices=False)
    return left @ right, float(singular.sum() / (a**2).sum())


def probe_patches(keys: tp.Sequence[str]) -> list[list[int]]:
    """Indices of ``keys`` (``S1_D2``) per probe patch: the optodes linked by channels
    (connected components of the source-detector graph)."""
    parent: dict[str, str] = {}

    def root(name: str) -> str:
        while parent.setdefault(name, name) != name:
            name = parent[name]
        return name

    ends = [key.partition("_")[::2] for key in keys]
    for source, detector in ends:
        parent[root(source)] = root(detector)
    patches: dict[str, list[int]] = {}
    for i, (source, _) in enumerate(ends):
        patches.setdefault(root(source), []).append(i)
    return list(patches.values())


def _patch_fits(
    locs: np.ndarray, keys: tp.Sequence[str], mids: np.ndarray
) -> tp.Iterator[tuple[list[int], np.ndarray, float, np.ndarray, np.ndarray]]:
    """Per probe patch of a flat drawing with at least 3 placed channels: its
    channels, the orthogonal 2-D -> 3-D map and scale (:func:`orthogonal_fit`) best
    putting its drawn midpoints on its placed ``mids``, and both centroids."""
    drawn = located(locs[:, :3])
    for patch in probe_patches(keys):
        rows = [i for i in patch if drawn[i] and np.isfinite(mids[i]).all()]
        if len(rows) < 3:
            continue
        matrix, scale = orthogonal_fit(locs[rows, :2], mids[rows])
        yield patch, matrix, scale, locs[rows, :2].mean(0), mids[rows].mean(0)


def drawing_vectors(
    locs: np.ndarray, keys: tp.Sequence[str], mids: np.ndarray
) -> np.ndarray:
    """``(channels, 3)`` source -> detector vectors (m, MNI305) of a flat drawing's
    ``(channels, 12)`` ``locs``: per probe patch (:func:`probe_patches`), its drawn
    vectors through the map of :func:`_patch_fits`; zeros for a patch with fewer than
    3 placed channels."""
    vectors = np.zeros((len(keys), 3))
    for patch, matrix, scale, _, _ in _patch_fits(locs, keys, mids):
        for i in patch:
            vectors[i] = (locs[i, 6:8] - locs[i, 3:5]) @ matrix * scale
    return vectors


def _fill_from_drawing(
    mids: np.ndarray, locs: np.ndarray, keys: tp.Sequence[str]
) -> None:
    """Midpoints (in place) of the drawn channels a table lacks (e.g. short
    separations): their drawn midpoints through their patch's map
    (:func:`_patch_fits`), then the nearest scalp point."""
    drawn = located(locs[:, :3])
    for patch, matrix, scale, drawn_centre, placed_centre in _patch_fits(
        locs, keys, mids
    ):
        rows = [i for i in patch if drawn[i] and not np.isfinite(mids[i]).all()]
        if rows:
            mapped = (locs[rows, :2] - drawn_centre) @ matrix * scale + placed_centre
            mids[rows] = on_scalp(mapped)


def optode_vectors(
    optodes: tp.Mapping[str, tp.Sequence[float]],
    keys: tp.Sequence[str],
    mids: np.ndarray,
) -> np.ndarray:
    """``(channels, 3)`` source -> detector vectors (m, MNI305) of ``keys`` from
    published ``optodes`` (mm, any frame), moved into MNI305 by the orthogonal map and
    scale best putting their channel midpoints on the placed ``mids``; zeros where an
    optode is not listed."""
    table = {name: np.asarray(xyz, dtype=float) / 1000 for name, xyz in optodes.items()}
    ends = [key.partition("_")[::2] for key in keys]
    rows = [
        i
        for i, (s, d) in enumerate(ends)
        if s in table and d in table and np.isfinite(mids[i]).all()
    ]
    vectors = np.zeros((len(keys), 3))
    if len(rows) < 3:
        return vectors
    stored = np.array([(table[ends[i][0]] + table[ends[i][1]]) / 2 for i in rows])
    rotation, scale = orthogonal_fit(stored, mids[rows])
    for i in rows:
        s, d = ends[i]
        vectors[i] = (table[d] - table[s]) @ rotation * scale
    return vectors
