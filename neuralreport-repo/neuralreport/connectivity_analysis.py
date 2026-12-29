# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resting-state / event-free connectivity analysis.

Provides helpers for loading continuous neural timeseries from the neuro
extractor, computing Pearson correlation matrices, organising matrix axes
by functional network (Yeo 7/17, Schaefer), and optionally predicting
participant-level targets from vectorised connectivity features.

Loading goes through ``extractor._get_data``, so the timeseries are the
extractor's preprocessed representation — fsaverage surface vertices for
fMRI (after :class:`~neuralset.extractors.neuro.SurfaceProjector`),
filtered / picked sensors for EEG/MEG — read from the exca cache.  The
connectivity matrix axes therefore align with the network labels and the
surface plots.
"""

from __future__ import annotations

import functools
import logging
import typing as tp
import warnings

import numpy as np

if tp.TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Network name registries
# ---------------------------------------------------------------------------

_YEO7_NAMES: dict[int, str] = {
    0: "Unassigned",
    1: "Visual",
    2: "Somatomotor",
    3: "Dorsal Attention",
    4: "Salience / Ventral Attention",
    5: "Limbic",
    6: "Frontoparietal",
    7: "Default Mode",
}

_YEO17_NAMES: dict[int, str] = {
    0: "Unassigned",
    1: "Visual A",
    2: "Visual B",
    3: "Somatomotor A",
    4: "Somatomotor B",
    5: "Dorsal Attention A",
    6: "Dorsal Attention B",
    7: "Salience A",
    8: "Salience B",
    9: "Limbic A",
    10: "Limbic B",
    11: "Frontoparietal A",
    12: "Frontoparietal B",
    13: "Frontoparietal C",
    14: "Default A",
    15: "Default B",
    16: "Default C",
    17: "Temporal Parietal",
}

#: Cole-Anticevic Brain-wide Network Partition (CAB-NP; Ji et al. 2019) — the 12
#: cortical functional networks.  ``0`` is the unassigned / medial-wall label.
#: Order matches the ``network_labelfile.txt`` shipped with
#: ``ColeLab/ColeAnticevicNetPartition``.
_CABNP_NAMES: dict[int, str] = {
    0: "Unassigned",
    1: "Visual1",
    2: "Visual2",
    3: "Somatomotor",
    4: "Cingulo-Opercular",
    5: "Dorsal-attention",
    6: "Language",
    7: "Frontoparietal",
    8: "Auditory",
    9: "Default",
    10: "Posterior-Multimodal",
    11: "Ventral-Multimodal",
    12: "Orbito-Affective",
}


# ---------------------------------------------------------------------------
# Timeseries loading
# ---------------------------------------------------------------------------


def _timed_array_to_timeseries(ta: tp.Any) -> np.ndarray:
    """Reshape a :class:`~neuralset.base.TimedArray` to ``(n_timepoints, n_features)``.

    ``TimedArray`` stores time on the **last** axis (fsaverage surface is
    ``(n_vertices, T)``, MNE is ``(n_channels, T)``, unprojected volumetric
    is ``(X, Y, Z, T)``).  Move time to the front and flatten any remaining
    spatial axes so every modality returns a 2-D ``(T, features)`` array.
    """
    data = np.moveaxis(np.asarray(ta.data), -1, 0)
    if data.ndim == 1:
        return data[:, np.newaxis]
    return data.reshape(data.shape[0], -1)


def load_subject_timeseries(
    extractor: tp.Any,
    events: pd.DataFrame,
    subject_id: str,
    first_only: bool = False,
) -> np.ndarray | None:
    """Load and concatenate one participant's preprocessed neural timeseries.

    The neuro *extractor* returns its preprocessed representation —
    fsaverage surface vertices for fMRI, filtered/picked sensors for
    EEG/MEG — read from the exca cache.  The extractor's
    ``_event_types_helper`` selects this participant's neuro events (one
    continuous run each) and ``_get_data`` yields the per-run
    :class:`~neuralset.base.TimedArray`; runs are concatenated along time.

    Parameters
    ----------
    extractor : neuralset extractor (or ``_NeuroExtractorWithInfo`` wrapper)
        Neuro extractor built from the validation's ``[neuro]`` config.
    events : pd.DataFrame
        Full events DataFrame returned by ``study.run()``.
    subject_id : str
        Subject identifier (e.g. ``"Singer2023Spatiotemporal/sub-01"``).
    first_only : bool
        When ``True``, read only the first run/file for the participant
        instead of concatenating all of them.  Bounds I/O for lightweight
        data-quality checks.

    Returns
    -------
    np.ndarray, shape (n_timepoints, n_features), or None
        Concatenated timeseries, or ``None`` when the participant has no neuro
        events or all reads fail.
    """
    try:
        result = _load_subject_timeseries(extractor, events, subject_id, first_only)
    except _SensorIdentityError as exc:
        logger.warning("Failed to load timeseries for %r: %s", subject_id, exc)
        return None
    return result[0] if result is not None else None


type _SensorNodes = tuple[tuple[str, str], ...]


class _SensorIdentityError(ValueError):
    """A sensor recording's channel axis cannot be identified consistently."""


def _load_subject_timeseries(
    extractor: tp.Any, events: pd.DataFrame, subject_id: str, first_only: bool = False
) -> tuple[np.ndarray, _SensorNodes | None] | None:
    part_events = events[events["subject"] == subject_id]
    if part_events.empty:
        return None
    neuro_events = extractor._event_types_helper.extract(part_events)
    if not neuro_events:
        logger.warning("No neuro events for participant %r", subject_id)
        return None
    if first_only:
        neuro_events = neuro_events[:1]

    timeseries_list: list[np.ndarray] = []
    sensor_order: _SensorNodes | None = None
    try:
        for ta in extractor._get_data(neuro_events):
            values = _timed_array_to_timeseries(ta)
            try:
                names = getattr(ta, "ch_names", None)
                channel_types = (
                    getattr(ta, "ch_types", None) if names is not None else None
                )
            except (KeyError, TypeError, AttributeError) as exc:
                raise _SensorIdentityError("Cannot read cached channel header") from exc
            if names is not None:
                if (
                    channel_types is None
                    or len(names) != values.shape[1]
                    or len(channel_types) != len(names)
                    or any(
                        not isinstance(v, str) or not v.strip()
                        for v in (*names, *channel_types)
                    )
                    or len(set(names)) != len(names)
                ):
                    raise _SensorIdentityError(
                        "Cached channel header does not match the data"
                    )
                nodes = tuple(zip(names, channel_types, strict=True))
                if sensor_order is None:
                    if timeseries_list:
                        raise _SensorIdentityError(
                            "Missing channel identity in earlier recording"
                        )
                    sensor_order = nodes
                elif nodes != sensor_order:
                    positions = {node: i for i, node in enumerate(nodes)}
                    if positions.keys() != set(sensor_order):
                        raise _SensorIdentityError(
                            "Incompatible channel names or types across recordings"
                        )
                    values = values[:, [positions[node] for node in sensor_order]]
            elif sensor_order is not None:
                raise _SensorIdentityError(
                    "Missing channel identity in a later recording"
                )
            timeseries_list.append(values)
        if not timeseries_list:
            return None
        return np.concatenate(timeseries_list, axis=0), sensor_order
    except _SensorIdentityError:
        raise
    except Exception as exc:
        logger.warning("Failed to load timeseries for %r: %s", subject_id, exc)
        return None


# ---------------------------------------------------------------------------
# Connectivity matrix computation
# ---------------------------------------------------------------------------

# A full Pearson matrix is O(n_features^2) in memory; cap the feature count
# so the connectivity path stays feasible (fsaverage3 ~1284 verts is fine;
# fsaverage5 ~20k or raw voxels would blow up).  Above this, the matrix is
# skipped and only the matrix-free timeseries QC is reported.
MAX_CONNECTIVITY_FEATURES: int = 5000


def compute_connectivity_matrix(
    timeseries: np.ndarray, kind: str = "correlation"
) -> np.ndarray:
    """Compute a connectivity matrix from a ``(n_time, n_features)`` array.

    NaN entries are replaced with 0 before computation.

    Parameters
    ----------
    timeseries : np.ndarray, shape (n_time, n_features)
        Continuous neural timeseries.
    kind : {"correlation", "covariance"}
        ``"correlation"`` (default) returns a Pearson correlation matrix
        with values in ``[-1, 1]``; zero-variance (constant) features
        receive a correlation of 0 with all other features.
        ``"covariance"`` returns the (unbounded) covariance matrix, which
        preserves channel-power information — preferred as features for
        EEG/MEG resting-state participant-level prediction.

    Returns
    -------
    np.ndarray, shape (n_features, n_features)
        Symmetric connectivity matrix.
    """
    ts = np.nan_to_num(timeseries, nan=0.0)
    if kind == "covariance":
        cov = np.cov(ts, rowvar=False)
        return np.nan_to_num(cov, nan=0.0)
    # np.corrcoef yields NaN for zero-variance (constant) columns; replace
    # those with 0 so constant time-courses correlate 0 with everything.
    corr = np.corrcoef(ts, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    return np.clip(corr, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Network / spatial sort orders
# ---------------------------------------------------------------------------


def _vol_to_surf_nearest(atlas_img: tp.Any, surf_mesh: tp.Any) -> np.ndarray:
    """Nearest-neighbour :func:`nilearn.surface.vol_to_surf`, version-robust.

    nilearn renamed the nearest-neighbour interpolation from ``"nearest"`` to
    ``"nearest_most_frequent"``.  Try the new name first and fall back to the
    old one so both nilearn versions work (otherwise the whole network-ordering
    step raises and silently falls back to plain hemisphere order).
    """
    from nilearn.surface import vol_to_surf

    try:
        return vol_to_surf(atlas_img, surf_mesh, interpolation="nearest_most_frequent")
    except (ValueError, TypeError):
        return vol_to_surf(atlas_img, surf_mesh, interpolation="nearest")


def get_schaefer_parcel_network_labels(
    n_rois: int = 100,
    yeo_networks: int = 7,
) -> tuple[np.ndarray, dict[int, str]]:
    """Per-parcel Yeo-network labels for the Schaefer atlas (length ``n_rois``).

    Unlike :func:`get_schaefer_network_labels`, this does *no* surface
    projection: the network of each parcel is parsed straight from its name
    (``7Networks_LH_Vis_1`` -> ``"Vis"``).  The returned labels therefore align
    1:1 with the columns of an ``AtlasProjector("schaefer_2018")`` connectivity
    matrix, so ROI-based connectivity can be ordered by functional network.

    Parameters
    ----------
    n_rois : int
        Number of Schaefer parcels (``100``, ``200``, ``400``, …).
    yeo_networks : int
        ``7`` or ``17``.

    Returns
    -------
    labels : np.ndarray, shape (n_rois,)
        Integer network label per parcel.
    network_names : dict[int, str]
        Map from integer label to network name.
    """
    from nilearn.datasets import fetch_atlas_schaefer_2018

    schaefer = fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=yeo_networks)

    def _decode(name: tp.Any) -> str:
        return name.decode() if isinstance(name, bytes) else str(name)

    # Newer nilearn prepends a "Background" entry (atlas label 0) to ``labels``,
    # making it length ``n_rois + 1`` and shifting every parcel by one relative to
    # the ``AtlasProjector`` connectivity-matrix columns (the ``n_rois`` parcels
    # only, no background).  Drop it so ``labels`` aligns 1:1 with the matrix;
    # otherwise the sort order overruns the matrix ("index n_rois is out of
    # bounds") and every parcel's network is off by one.
    parcel_labels = [
        name
        for name in schaefer["labels"]
        if _decode(name).strip().lower() != "background"
    ]
    labels = np.zeros(len(parcel_labels), dtype=int)
    name_to_id: dict[str, int] = {}
    network_names: dict[int, str] = {0: "Unassigned"}
    for i, name in enumerate(parcel_labels):
        s = _decode(name)
        parts = s.split("_")
        net = parts[2] if len(parts) >= 3 else s
        if net not in name_to_id:
            name_to_id[net] = len(name_to_id) + 1
            network_names[name_to_id[net]] = net
        labels[i] = name_to_id[net]
    return labels, network_names


def _schaefer_rois_from_projection(projection: tp.Any) -> int | None:
    """Return the Schaefer parcel count if *projection* is a Schaefer atlas.

    Recognises the ``AtlasProjector(atlas="schaefer_2018", ...)`` front-end used
    by the ROI connectivity route so its nodes can be ordered per-parcel instead
    of via a surface projection.
    """
    if not isinstance(projection, dict):
        return None
    if projection.get("name") != "AtlasProjector":
        return None
    if "schaefer" not in str(projection.get("atlas") or "").lower():
        return None
    n_rois = (projection.get("atlas_kwargs") or {}).get("n_rois")
    return int(n_rois) if n_rois is not None else None


def get_yeo_network_labels(
    mesh: str = "fsaverage3",
    n_networks: int = 7,
) -> tuple[np.ndarray, dict[int, str]]:
    """Project the Yeo parcellation onto the fsaverage mesh.

    Downloads the Yeo 7- or 17-network volumetric atlas via
    :func:`nilearn.datasets.fetch_atlas_yeo_2011` and projects it onto
    the left and right pial surfaces of the requested fsaverage mesh
    using nearest-neighbour :func:`nilearn.surface.vol_to_surf`.

    Parameters
    ----------
    mesh : str
        fsaverage mesh name accepted by
        :func:`nilearn.datasets.load_fsaverage`
        (e.g. ``"fsaverage3"``, ``"fsaverage5"``).
    n_networks : int
        ``7`` or ``17``.

    Returns
    -------
    labels : np.ndarray, shape (n_vertices,)
        Integer network label per vertex (0 = unassigned / background).
        Vertices are ordered LH first, RH second (standard fsaverage
        convention).
    network_names : dict[int, str]
        Map from integer label to human-readable network name.
    """
    from nilearn.datasets import fetch_atlas_yeo_2011, load_fsaverage

    yeo = fetch_atlas_yeo_2011(n_networks=n_networks, thickness="thick")
    atlas_img = yeo["maps"]

    pial = load_fsaverage(mesh)["pial"]
    lh = _vol_to_surf_nearest(atlas_img, pial.parts["left"])
    rh = _vol_to_surf_nearest(atlas_img, pial.parts["right"])
    labels = np.concatenate([lh, rh]).astype(int).ravel()

    network_names = _YEO17_NAMES if n_networks == 17 else _YEO7_NAMES
    return labels, network_names


def get_schaefer_network_labels(
    mesh: str = "fsaverage3",
    n_rois: int = 100,
    yeo_networks: int = 7,
) -> tuple[np.ndarray, dict[int, str]]:
    """Project the Schaefer parcellation onto the fsaverage mesh.

    Downloads the Schaefer atlas via
    :func:`nilearn.datasets.fetch_atlas_schaefer_2018` and projects it
    onto the surface.  Network names are parsed from the parcel name
    strings (``7Networks_LH_Vis_1`` -> ``"Visual"``).

    Parameters
    ----------
    mesh : str
        fsaverage mesh name.
    n_rois : int
        Number of Schaefer parcels (``100``, ``200``, ``400``, …).
    yeo_networks : int
        ``7`` or ``17``.

    Returns
    -------
    labels : np.ndarray, shape (n_vertices,)
        Integer parcel label per vertex (0 = unassigned).
    network_names : dict[int, str]
        Map from parcel integer to network-level name.
    """
    from nilearn.datasets import fetch_atlas_schaefer_2018, load_fsaverage

    schaefer = fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=yeo_networks)
    atlas_img = schaefer["maps"]

    pial = load_fsaverage(mesh)["pial"]
    lh = _vol_to_surf_nearest(atlas_img, pial.parts["left"])
    rh = _vol_to_surf_nearest(atlas_img, pial.parts["right"])
    labels = np.concatenate([lh, rh]).astype(int).ravel()

    # Parse network names from parcel labels like "7Networks_LH_Vis_1".  Newer
    # nilearn prepends a "Background" entry (atlas label 0); drop it so parcel
    # integer ``i`` (1-based, as in ``atlas_img``) maps to the i-th real parcel.
    parcel_labels = [
        name
        for name in schaefer["labels"]
        if (name.decode() if isinstance(name, bytes) else str(name)).strip().lower()
        != "background"
    ]
    network_names: dict[int, str] = {0: "Unassigned"}
    for i, name in enumerate(parcel_labels, start=1):
        parts = name.split("_") if isinstance(name, str) else name.decode().split("_")
        if len(parts) >= 3:
            network_names[i] = parts[2]  # e.g. "Vis", "SomMot", "DorsAttn"
        else:
            network_names[i] = str(name)

    return labels, network_names


@functools.lru_cache(maxsize=8)
def get_schaefer_parcel_vertex_map(
    mesh: str = "fsaverage5",
    n_rois: int = 1000,
    yeo_networks: int = 7,
) -> np.ndarray:
    """Per-vertex parcel labels (0 = background), ordered left then right."""
    labels, _ = get_schaefer_network_labels(
        mesh=mesh, n_rois=n_rois, yeo_networks=yeo_networks
    )
    return labels


def get_cabnp_network_labels(
    mesh: str = "fsaverage3",
) -> tuple[np.ndarray, dict[int, str]]:
    """Return cached Cole-Anticevic network labels in left-to-right order.

    The first use of a mesh may download the atlas inputs and surface geometry.
    Label 0 denotes unassigned vertices or the medial wall.
    """
    from . import _cabnp

    return _cabnp.load_labels(mesh), _CABNP_NAMES


def get_network_sort_order(
    labels: np.ndarray,
    network_names: dict[int, str],
) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Return a sort order that groups vertices by functional network.

    Within each network, left-hemisphere vertices (indices < n // 2)
    are placed before right-hemisphere vertices.  Unassigned vertices
    (label == 0) are placed last.

    Parameters
    ----------
    labels : np.ndarray, shape (n_vertices,)
        Per-vertex integer network label.
    network_names : dict[int, str]
        Label -> name mapping (from :func:`get_yeo_network_labels` or
        :func:`get_schaefer_network_labels`).

    Returns
    -------
    sort_idx : np.ndarray
        Indices to reorder the matrix axes.  Apply as
        ``matrix[sort_idx, :][:, sort_idx]``.
    tick_info : list of (int, str)
        ``(position, name)`` pairs marking the start of each network
        block in the sorted matrix, used for axis annotation.
    """
    n = len(labels)
    half = n // 2
    hemi = np.where(np.arange(n) < half, 0, 1)  # 0 = LH, 1 = RH
    background_last = (labels == 0).astype(int)
    sort_idx = np.lexsort((hemi, labels, background_last))

    sorted_labels = labels[sort_idx]
    tick_info: list[tuple[int, str]] = []
    if sorted_labels.size:
        # Block starts: index 0 plus every position where the label changes.
        # (np.unique can't be used — lexsort puts background last, so the block
        # order is not value-sorted.)
        starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_labels)) + 1))
        tick_info = [
            (
                int(i),
                network_names.get(
                    int(sorted_labels[i]), f"Network {int(sorted_labels[i])}"
                ),
            )
            for i in starts
        ]

    return sort_idx, tick_info


def within_between_network_summary(
    matrix: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float] | None:
    """Mean within- vs between-network correlation for a connectivity matrix.

    A block-diagonal connectivity matrix has vertices in the *same*
    network correlating more strongly (within-network) than vertices in
    *different* networks (between-network).  The reported ``difference``
    (within minus between) is positive when that structure is present; a
    difference is used rather than a ratio because the between-network
    mean is often near zero, making a ratio unstable.

    Only the upper triangle (``i < j``) is used and unassigned vertices
    (``label == 0``) are excluded from both pools.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_dim, n_dim)
        Symmetric correlation matrix.
    labels : np.ndarray, shape (n_dim,)
        Integer network label per row/column (``0`` = unassigned).

    Returns
    -------
    dict or None
        ``{"within": float, "between": float, "difference": float,
        "n_networks": int}``, or ``None`` when the matrix and labels are
        mismatched or there are too few labelled networks to compare.
    """
    labels = np.asarray(labels)
    if matrix.shape[0] != labels.shape[0]:
        return None

    iu, ju = np.triu_indices(matrix.shape[0], k=1)
    li, lj = labels[iu], labels[ju]
    valid = (li != 0) & (lj != 0)
    if not valid.any():
        return None

    vals = matrix[iu, ju]
    within = valid & (li == lj)
    between = valid & (li != lj)
    if not within.any() or not between.any():
        return None

    w = float(np.nanmean(vals[within]))
    b = float(np.nanmean(vals[between]))
    return {
        "within": w,
        "between": b,
        "difference": w - b,
        "n_networks": int(len(set(labels.tolist()) - {0})),
    }


def get_fmri_spatial_sort_order(
    n_vertices: int,
) -> tuple[np.ndarray, list[tuple[int, str]]]:
    """Simple spatial sort for fMRI surface vertices: LH then RH.

    When atlas-based ordering is unavailable, returns an identity sort
    with LH/RH hemisphere boundary annotation.

    Parameters
    ----------
    n_vertices : int
        Total number of vertices (both hemispheres).

    Returns
    -------
    sort_idx : np.ndarray
    tick_info : list of (int, str)
    """
    half = n_vertices // 2
    sort_idx = np.arange(n_vertices)
    tick_info = [(0, "LH"), (half, "RH")]
    return sort_idx, tick_info


def collapse_matrix_by_network(
    sorted_matrix: np.ndarray,
    tick_info: list[tuple[int, str]],
) -> tuple[np.ndarray, list[tuple[int, str]]] | None:
    """Average a network-sorted matrix into a compact per-network matrix.

    A raw ROI×ROI weight (or connectivity) matrix is hard to read; collapsing it
    to network×network blocks — the mean over every ``(network_i, network_j)``
    submatrix — yields a small, interpretable summary.

    Parameters
    ----------
    sorted_matrix : np.ndarray, shape (n, n)
        Matrix already reordered by the network ``sort_idx`` (so network blocks
        are contiguous), e.g. ``matrix[np.ix_(sort_idx, sort_idx)]``.
    tick_info : list of (int, str)
        ``(block_start, network_name)`` pairs from
        :func:`get_network_sort_order`, marking each network block in the sorted
        matrix.

    Returns
    -------
    tuple or None
        ``(collapsed, tick)`` where ``collapsed`` is the ``K×K`` block-mean
        matrix and ``tick`` is ``[(i, name), ...]`` (one entry per network), or
        ``None`` when fewer than two networks are present.
    """
    n = sorted_matrix.shape[0]
    starts = [int(p) for p, _ in tick_info]
    names = [name for _, name in tick_info]
    if len(starts) < 2:
        return None
    bounds = starts + [n]
    k = len(starts)
    collapsed = np.zeros((k, k))
    for a in range(k):
        rows = slice(bounds[a], bounds[a + 1])
        for b in range(k):
            cols = slice(bounds[b], bounds[b + 1])
            block = sorted_matrix[rows, cols]
            if a == b:
                # Within-network block: drop the self-connection diagonal (a
                # fixed 1.0 for correlation / 0.0 when zeroed), which would
                # otherwise bias the within-network mean.
                vals = block[~np.eye(block.shape[0], dtype=bool)]
            else:
                vals = block
            collapsed[a, b] = float(np.nanmean(vals)) if vals.size else 0.0
    tick = [(i, names[i]) for i in range(k)]
    return collapsed, tick


def resolve_sort_order(
    conn_cfg: tp.Any,
    mesh: str | None,
    n_dim: int,
    *,
    projection: tp.Any = None,
) -> tuple[np.ndarray | None, list[tuple[int, str]] | None, np.ndarray | None]:
    """Resolve the (sort_idx, tick_info, net_labels) network ordering for fMRI.

    EEG/MEG has no a-priori ordering, so callers pass fMRI configs here;
    on any failure this falls back to plain hemisphere order.

    When *projection* is an ``AtlasProjector`` over a Schaefer parcellation whose
    parcel count matches ``n_dim``, the nodes are ROIs (not surface vertices), so
    ordering is derived per-parcel from the parcel names rather than by
    projecting an atlas onto a surface mesh.
    """
    try:
        n_rois = _schaefer_rois_from_projection(projection)
        if n_rois is not None and n_rois == n_dim:
            yeo_n = conn_cfg.n_networks if conn_cfg.n_networks in (7, 17) else 7
            labels, network_names = get_schaefer_parcel_network_labels(
                n_rois=n_rois, yeo_networks=yeo_n
            )
            sort_idx, tick_info = get_network_sort_order(labels, network_names)
            return sort_idx, tick_info, labels
        if conn_cfg.atlas == "schaefer_2018":
            labels, network_names = get_schaefer_network_labels(
                mesh=mesh or "fsaverage3", n_rois=conn_cfg.n_networks
            )
        elif conn_cfg.atlas == "cabnp":
            labels, network_names = get_cabnp_network_labels(mesh=mesh or "fsaverage3")
        else:
            labels, network_names = get_yeo_network_labels(
                mesh=mesh or "fsaverage3", n_networks=conn_cfg.n_networks
            )
        if len(labels) != n_dim:
            logger.warning(
                "Network labels (%d) != matrix dim (%d); using hemisphere order.",
                len(labels),
                n_dim,
            )
            sort_idx, tick_info = get_fmri_spatial_sort_order(n_dim)
            return sort_idx, tick_info, None
        sort_idx, tick_info = get_network_sort_order(labels, network_names)
        return sort_idx, tick_info, labels
    except Exception as exc:
        logger.warning(
            "Network label extraction failed (%s); using hemisphere order.", exc
        )
        sort_idx, tick_info = get_fmri_spatial_sort_order(n_dim)
        return sort_idx, tick_info, None


# ---------------------------------------------------------------------------
# Participant-level target prediction from connectivity
# ---------------------------------------------------------------------------


def get_vertex_network_labels(
    mesh: str = "fsaverage3",
    atlas: str = "yeo_2011",
    n_networks: int = 7,
) -> tuple[list[str], list[str]]:
    """Return per-vertex network name labels and the ordered unique network list.

    Wraps :func:`get_yeo_network_labels` / :func:`get_schaefer_network_labels`
    and converts integer labels to human-readable strings.  Suitable for
    axis annotation and bar-chart colouring in encoding/TRF figures.

    Parameters
    ----------
    mesh : str
        fsaverage mesh name (e.g. ``"fsaverage3"``).
    atlas : str
        ``"yeo_2011"`` or ``"schaefer_2018"``.
    n_networks : int
        Number of Yeo networks (7 or 17).

    Returns
    -------
    vertex_labels : list of str, length n_vertices
        One network name string per vertex (LH first, RH second).
    network_order : list of str
        Unique network names in the order they first appear after sorting
        by network index (matches the sort order from
        :func:`get_network_sort_order`).
    """
    if atlas == "schaefer_2018":
        int_labels, names = get_schaefer_network_labels(mesh=mesh, n_rois=n_networks)
    else:
        int_labels, names = get_yeo_network_labels(mesh=mesh, n_networks=n_networks)

    vertex_labels = [names.get(int(lbl), f"Network {lbl}") for lbl in int_labels]
    # Unique network names ordered by integer label (background last).
    unique_ids = sorted({int(l) for l in int_labels if int(l) != 0}) + (
        [0] if 0 in int_labels else []
    )
    network_order = [names.get(i, f"Network {i}") for i in unique_ids]
    return vertex_labels, network_order


def predict_from_connectivity(
    matrices: dict[str, np.ndarray],
    target_values: dict[str, tp.Any],
    target_type: str,
) -> dict[str, tp.Any]:
    """Predict a participant-level target from vectorised connectivity matrices.

    Upper-triangle values of each participant's connectivity matrix are
    stacked into a feature matrix and fed to a cross-validated
    scikit-learn model.  The feature matrix is standardised before
    fitting.

    Parameters
    ----------
    matrices : dict[str, np.ndarray]
        ``participant_id -> (n_dim, n_dim)`` connectivity matrix.
    target_values : dict[str, Any]
        ``participant_id -> target value``.  Labels for categorical
        prediction; floats for continuous prediction.
    target_type : str
        ``"categorical"`` -> ``LogisticRegressionCV`` (accuracy);
        ``"continuous"`` -> ``RidgeCV`` (R²).

    Returns
    -------
    dict with keys:
        ``"score"`` (float) — mean cross-validated score (balanced
        accuracy for categorical, R² for continuous),
        ``"score_std"`` (float) — std across folds (both score fields omitted
        with a ``"score_unavailable_reason"`` when CV is unsupported),
        ``"scoring"`` (str) — scoring metric name,
        ``"subjects"`` (list) — participants used,
        ``"feature_importance"`` (np.ndarray or None) — upper-triangle
        weights reshaped to ``(n_dim, n_dim)``,
        ``"pca"`` (dict or None) — 2-component PCA of the standardised
        feature matrix for scatter plotting (see below).

        Categorical only:

        ``"class_names"`` (list[str]), ``"confusion_matrix"`` (np.ndarray,
        cross-validated), ``"balanced_accuracy"`` (float, pooled
        out-of-fold), ``"per_class_accuracy"`` (list[float]).

        Continuous only:

        ``"actual_vs_predicted"`` (dict) — pooled out-of-fold ``actual``
        and ``predicted`` target values plus ``subjects`` and ``r2`` for
        the actual-vs-predicted scatter.

    The ``"pca"`` dict carries ``coords`` ``(n_participants, 2)``,
    ``explained_variance_ratio`` (list of 2 floats), ``subjects``, and
    ``mode``.  For ``mode="categorical"`` it adds ``labels`` (per-participant
    class name), ``class_names``, and ``centroids`` (``name -> (x, y)``
    mean).  For ``mode="continuous"`` it adds ``values`` (per-participant
    target value).
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
    from sklearn.metrics import (
        balanced_accuracy_score,
        confusion_matrix,
        make_scorer,
        r2_score,
        recall_score,
    )
    from sklearn.model_selection import (
        KFold,
        StratifiedKFold,
        cross_val_predict,
        cross_val_score,
    )
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    common = [s for s in matrices if s in target_values]
    if len(common) < 3:
        logger.warning(
            "%d participant(s) with both connectivity and target — "
            "need at least 3 to run cross-validation (skipping).",
            len(common),
        )
        return {}

    n_dim = next(iter(matrices.values())).shape[0]
    tri_idx = np.triu_indices(n_dim, k=1)
    X = np.stack([matrices[s][tri_idx] for s in common])

    result: dict[str, tp.Any] = {"subjects": common}
    class_names: list[str] | None = None
    cv: KFold | StratifiedKFold | None
    scorer: str | tp.Callable[..., float]

    if target_type == "categorical":
        le = LabelEncoder()
        y = le.fit_transform([target_values[s] for s in common])
        class_names = [str(c) for c in le.classes_]
        if len(class_names) < 2:
            return result | {
                "score_unavailable_reason": "Classification needs at least two classes."
            }
        scoring = "balanced_accuracy"
        scorer = scoring
        min_class = int(np.bincount(y).min())
        n_splits = min(5, min_class)
        train_min_class = 0
        cv = None
        if n_splits < 2:
            result["score_unavailable_reason"] = (
                "Stratified cross-validation needs at least two participants per class."
            )
        else:
            cv = StratifiedKFold(n_splits=n_splits)
            train_min_class = min_class - int(np.ceil(min_class / n_splits))
        if train_min_class >= 2:
            clf = LogisticRegressionCV(max_iter=500, cv=min(3, train_min_class))
        else:
            clf = LogisticRegression(max_iter=500)
        model = make_pipeline(StandardScaler(), clf)
    else:
        y = np.array([float(target_values[s]) for s in common])
        if not np.isfinite(y).all():
            return result | {
                "score_unavailable_reason": "Regression targets must be finite."
            }
        model = make_pipeline(StandardScaler(), RidgeCV())
        scoring = "r2"
        scorer = make_scorer(r2_score, force_finite=False)
        cv = KFold(n_splits=min(5, len(common)))
        if any(len(test) < 2 or np.all(y[test] == y[test[0]]) for _, test in cv.split(X)):
            cv = None
            result["score_unavailable_reason"] = (
                "Fold R² needs at least two distinct observed values in every held-out fold."
            )

    if cv is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                cv_scores = cross_val_score(
                    model, X, y, cv=cv, scoring=scorer, error_score="raise"
                )
                score, score_std = float(cv_scores.mean()), float(cv_scores.std())
                if not np.isfinite([score, score_std]).all():
                    raise ValueError("Non-finite cross-validation scores")
                y_pred = cross_val_predict(model, X, y, cv=cv)
            if class_names is not None:
                result.update(
                    confusion_matrix=confusion_matrix(y, y_pred),
                    class_names=class_names,
                    balanced_accuracy=float(balanced_accuracy_score(y, y_pred)),
                    per_class_accuracy=recall_score(
                        y, y_pred, labels=range(len(class_names)), average=None
                    ).tolist(),
                )
            else:
                result.update(
                    actual_vs_predicted={
                        "actual": y.tolist(),
                        "predicted": y_pred.tolist(),
                        "subjects": common,
                        "r2": float(r2_score(y, y_pred)),
                    }
                )
            result.update(score=score, score_std=score_std)
        except Exception as exc:
            logger.warning("Connectivity cross-validation failed: %s", exc)
            result["score_unavailable_reason"] = "Cross-validation failed."

    # Refit on all data for feature importance / PCA; silence the same
    # LogisticRegressionCV transition FutureWarnings suppressed for the CV above.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model.fit(X, y)

    # Feature importance: weight vector from the last pipeline step.
    importance: np.ndarray | None = None
    try:
        last_step = model[-1]
        coef = last_step.coef_ if hasattr(last_step, "coef_") else None
        if coef is not None:
            w = np.asarray(coef).ravel()
            # For multi-class LR, average across classes.
            if w.size != tri_idx[0].size:
                coef2d = np.asarray(coef)
                if coef2d.ndim == 2:
                    w = coef2d.mean(axis=0)
            if w.size == tri_idx[0].size:
                importance = np.zeros((n_dim, n_dim))
                importance[tri_idx] = w
                importance += importance.T
    except Exception as exc:
        logger.debug("Could not extract feature importance: %s", exc)

    # 2-component PCA of the standardised features for the scatter plot.
    #
    # NOTE (future work): for covariance-matrix features, plain PCA on the
    # vectorised upper triangle ignores the SPD (Riemannian) geometry of
    # covariance matrices and is easily dominated by a few high-variance
    # participants (the scatter collapses to a couple of outliers).  The principled
    # analogue of PCA for covariance matrices is to project each SPD matrix to
    # the tangent space at the geometric (Fréchet) mean and reduce there, e.g.
    # via pyriemann (`pyriemann.tangentspace.TangentSpace` + PCA/LDA, or
    # `pyriemann.embedding.SpectralEmbedding`).  Not implemented yet.
    pca_info: dict[str, tp.Any] | None = None
    try:
        n_comp = min(2, X.shape[0], X.shape[1])
        if n_comp >= 1:
            x_std = StandardScaler().fit_transform(X)
            pca = PCA(n_components=n_comp)
            coords = pca.fit_transform(x_std)
            evr = [float(v) for v in pca.explained_variance_ratio_]
            if coords.shape[1] == 1:
                # Degenerate (single component): pad to 2-D for plotting.
                coords = np.column_stack([coords[:, 0], np.zeros(coords.shape[0])])
                evr = [evr[0], 0.0]
            pca_info = {
                "coords": coords,
                "explained_variance_ratio": evr[:2],
                "subjects": common,
            }
            if target_type == "categorical" and class_names is not None:
                pca_info.update(
                    mode="categorical",
                    labels=[class_names[int(i)] for i in y],
                    class_names=class_names,
                    centroids={
                        name: coords[y == i].mean(axis=0)
                        for i, name in enumerate(class_names)
                        if np.any(y == i)
                    },
                )
            else:
                pca_info.update(mode="continuous", values=[float(v) for v in y])
    except Exception as exc:
        logger.debug("PCA scatter computation failed: %s", exc)

    result.update(scoring=scoring, feature_importance=importance, pca=pca_info)
    return result
