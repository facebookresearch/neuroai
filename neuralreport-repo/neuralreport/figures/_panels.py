# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rendering helpers that return file contents instead of writing to disk.

Each helper turns a section's inputs into a ``{filename: content}`` mapping (SVG
or standalone HTML) suitable for caching via :class:`.FileDir`.  Shared colour
scales are computed here so a whole comparison-panel set can be produced in one
call.
"""

from __future__ import annotations

import json
import logging
import typing as tp

import numpy as np

from .._participants import _participant_set
from ._filedir import _fig_to_svg, _wrap_html5_fragment
from ._sections import SPATIAL_FILE

if tp.TYPE_CHECKING:
    import mne
    import xarray

    from ..config import FmriParcellation

logger = logging.getLogger(__name__)


def _mean_score_vectors(
    scores: xarray.DataArray,
    participants: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-channel/vertex scores averaged over every non-(subject, dim) axis.

    The latency axis is averaged, not read at a peak, for every modality, so
    EEG/MEG topomaps and fMRI surfaces show the same quantity.  Returns
    ``(grand_average_vec, {subject: vec})``.
    """
    from ..plots import _reduce_scores

    reduced = _reduce_scores(scores, keep_dims=("subject", "dim"))
    ga = np.atleast_1d(np.asarray(reduced.mean(dim="subject").values).squeeze())
    parts = {
        s: np.atleast_1d(np.asarray(reduced.sel(subject=s).values).squeeze())
        for s in participants
    }
    return ga, parts


def _rounded(values: tp.Iterable[float]) -> list[float | None]:
    """JSON-ready scores: 5 decimals, ``None`` for non-finite values."""
    return [round(float(v), 5) if np.isfinite(v) else None for v in values]


#: Finest mesh kept in :data:`SPATIAL_FILE`, so the index's inputs stay small.
_SPATIAL_MAX_MESH = "fsaverage5"


def _surface_spatial(ga_vec: np.ndarray, mesh: str, metric: str) -> str | None:
    """The :data:`SPATIAL_FILE` payload for per-vertex fsaverage scores, or ``None``."""
    from ..plots import _FSAVERAGE_HEMI_VERTICES, _coarsen_surface

    n_hemi = _FSAVERAGE_HEMI_VERTICES.get(mesh)
    if n_hemi is None or len(ga_vec) != 2 * n_hemi:
        return None
    target = min(
        (mesh, _SPATIAL_MAX_MESH), key=lambda name: _FSAVERAGE_HEMI_VERTICES[name]
    )
    values = _rounded(_coarsen_surface(ga_vec, mesh, target))
    return json.dumps(
        {"kind": "surface", "metric": metric, "mesh": target, "values": values}
    )


def _encoding_panel_files(
    scores: xarray.DataArray,
    metric: str,
    *,
    per_participant_figs: dict,
    score_names: dict[str, list[str]],
    all_participants: list[str],
    participant_short_id: dict[str, str],
    section_title: str,
) -> dict[str, str]:
    """Render participant-native maps; only pool scores on matching geometry."""
    from matplotlib import pyplot as plt

    from ..evoked import _same_sensor_geometry
    from ..plots import _encoding_head_grid, _encoding_topomap_figure
    from ..plots.encoding import _topomap_inputs

    participants = [s for s in all_participants if s in _participant_set(scores)]
    if not participants or "dim" not in scores.dims:
        return {}
    _, part_scores = _mean_score_vectors(scores, participants)
    files: dict[str, str] = {}
    plotted = []

    def _save(key: str, values: np.ndarray, info: mne.Info, title: str) -> bool:
        fig = _encoding_topomap_figure(values, info, title, metric, info.ch_names)
        if not any(ax.images for ax in fig.axes):
            plt.close(fig)
            return False
        files[key] = _fig_to_svg(fig)
        return True

    for participant in participants:
        entry = per_participant_figs.get(participant)
        if entry is None:
            continue
        inputs = _topomap_inputs(
            part_scores[participant], entry[0].info, score_names.get(participant)
        )
        if inputs is None:
            continue
        values, info = inputs
        short_id = participant_short_id[participant]
        if _save(
            f"{short_id}.svg", values, info, f"Participant {short_id} — {section_title}"
        ):
            plotted.append(inputs)
    if len(plotted) == len(participants) and all(
        _same_sensor_geometry(plotted[0][1], info) for _, info in plotted[1:]
    ):
        info = plotted[0][1]
        mean = np.mean([values for values, _ in plotted], axis=0)
        if _save("grand_average.svg", mean, info, f"Grand Average — {section_title}"):
            grid = _encoding_head_grid(mean, info, info.ch_names)
            if grid is not None:
                files[SPATIAL_FILE] = json.dumps(
                    {
                        "kind": "topomap",
                        "metric": metric,
                        "grid": [_rounded(row) for row in grid],
                    }
                )
    else:
        logger.warning(
            "%s: pooled map withheld; channel identities or geometry differ or are unavailable.",
            section_title,
        )
    return files


def _evoked_panel_files(
    per_participant_figs: dict,
    *,
    all_participants: list[str],
    participant_short_id: dict[str, str],
    section_title: str = "Evoked",
) -> dict[str, str]:
    """Render evoked butterfly SVGs as a ``{filename: svg}`` mapping.

    Native traces share a scale; arbitrary-unit traces auto-scale. The cohort
    response requires compatible channel identities, geometry, clocks, and
    native units; participant traces are kept even when the cohort is withheld.
    """
    import mne

    from ..evoked import _same_sensor_geometry
    from ..plots import _evoked_butterfly_figure

    evoked_participants = [s for s in all_participants if s in per_participant_figs]
    if not evoked_participants:
        return {}

    native = {s: bool(per_participant_figs[s][2]) for s in evoked_participants}
    evokeds = [per_participant_figs[s][0] for s in evoked_participants]
    first = evokeds[0]
    grand = None
    if len(evokeds) == 1 and len(all_participants) == 1:
        grand = first
    elif (
        len(evokeds) == len(all_participants)
        and all(native.values())
        and not set(first.get_channel_types()) & {"dbs", "ecog", "seeg"}
        and all(
            np.array_equal(first.times, ev.times)
            and _same_sensor_geometry(first.info, ev.info)
            for ev in evokeds[1:]
        )
    ):
        grand = mne.grand_average(evokeds)
    else:
        logger.warning(
            "%s: pooled response withheld; incompatible or missing participant channels, geometry, times or units.",
            section_title,
        )

    ylim = _shared_evoked_ylim(
        [ev for s, ev in zip(evoked_participants, evokeds, strict=True) if native[s]]
    )
    files: dict[str, str] = {}
    if grand is not None:
        files["grand_average.svg"] = _fig_to_svg(
            _evoked_butterfly_figure(
                grand, title="Grand Average", native=all(native.values()), ylim=ylim
            )
        )
    for participant_id in evoked_participants:
        evoked = per_participant_figs[participant_id][0]
        short_id = participant_short_id[participant_id]
        files[f"{short_id}.svg"] = _fig_to_svg(
            _evoked_butterfly_figure(
                evoked,
                title=f"Participant {short_id}",
                native=native[participant_id],
                ylim=ylim if native[participant_id] else None,
            )
        )
    return files


def _shared_evoked_ylim(evokeds: list[mne.Evoked]) -> dict[str, list[float]]:
    """Symmetric per-channel-type y-limits, in MNE's plotted units, over ``evokeds``.

    The grand average is a mean of the participants, so their extremes bound it.
    """
    from mne.defaults import DEFAULTS

    peak: dict[str, float] = {}
    for evoked in evokeds:
        types = np.array(evoked.get_channel_types())
        for ch_type in set(types):
            scale = DEFAULTS["scalings"].get(ch_type, 1.0)
            value = float(np.nanmax(np.abs(evoked.data[types == ch_type]))) * scale
            peak[ch_type] = max(peak.get(ch_type, 0.0), value)
    return {t: [-1.05 * v, 1.05 * v] for t, v in peak.items() if v > 0}


def _fmri_brain_panel_files(
    scores: xarray.DataArray,
    *,
    mesh: str,
    all_participants: list[str],
    participant_short_id: dict[str, str],
    metric: str,
    section_title: str,
    network_atlas: str | None = None,
    projection: dict | None = None,
    parcellation: FmriParcellation | None = None,
) -> dict[str, str]:
    """Render brain surface stat-map pages as a ``{filename: html}`` mapping.

    The fMRI analogue of :func:`_encoding_panel_files`: ``grand_average.html``
    plus one ``<short_id>.html`` per scored participant, every panel sharing a
    single colour scale.  Each page is a
    :func:`nilearn.plotting.plot_surf_stat_map` rendering of the per-vertex
    scores — lateral + medial views of each hemisphere on the inflated fsaverage
    surface.  Returns an empty mapping when no participants could be rendered.
    """
    # Deferred: this render path pulls in nilearn/matplotlib (heavy), so the
    # imports stay local to keep importing the figures package cheap.
    from ..connectivity_analysis import (
        _schaefer_rois_from_projection,
        get_schaefer_parcel_vertex_map,
    )
    from ..plots import (
        _FSAVERAGE_HEMI_VERTICES,
        _SURFACE_THRESHOLD,
        _expand_parcels_to_vertices,
        _fmri_network_bar_brain_svg,
        _fmri_surface_stat_html,
        _resolve_surface_scale,
    )

    participants = [s for s in all_participants if s in _participant_set(scores)]
    if not participants:
        logger.warning(
            "%s brain comparison: no scored participants intersect the score "
            "subjects (scored=%d, in-scores=%d); skipping.",
            section_title,
            len(all_participants),
            len(_participant_set(scores)),
        )
        return {}

    ga_vec, part_vecs = _mean_score_vectors(scores, participants)

    # Both projected and source parcels use the same atlas-label ordering.
    n_rois = _schaefer_rois_from_projection(projection)
    atlas_kwargs = (projection or {}).get("atlas_kwargs") or {}
    if parcellation is not None and projection is None:
        n_rois = parcellation.n_rois
        atlas_kwargs = {"yeo_networks": parcellation.yeo_networks}
    if n_rois is not None:
        for vec in [ga_vec, *part_vecs.values()]:
            if vec.shape != (n_rois,):
                raise ValueError(
                    f"{n_rois} parcels expected, got scores of shape {vec.shape}"
                )
        vertex_parcels = get_schaefer_parcel_vertex_map(
            mesh, n_rois, yeo_networks=atlas_kwargs.get("yeo_networks", 7)
        )
        ga_vec = _expand_parcels_to_vertices(ga_vec, vertex_parcels)
        part_vecs = {
            pid: _expand_parcels_to_vertices(vec, vertex_parcels)
            for pid, vec in part_vecs.items()
        }

    n_hemi = _FSAVERAGE_HEMI_VERTICES.get(mesh)
    if n_hemi is None or any(
        vec.shape != (2 * n_hemi,) for vec in [ga_vec, *part_vecs.values()]
    ):
        logger.warning(
            "%s maps withheld: score dimensions do not match %s.", section_title, mesh
        )
        return {}

    # Shared colour scale across the grand average + every participant.
    pooled = np.concatenate([ga_vec, *part_vecs.values()])
    shared_vmax, shared_threshold = _resolve_surface_scale(pooled, _SURFACE_THRESHOLD)

    files: dict[str, str] = {}

    def _page(vec: np.ndarray) -> str | None:
        try:
            fragment = _fmri_surface_stat_html(
                vec,
                mesh=mesh,
                threshold=shared_threshold,
                vmax=shared_vmax,
                metric=metric,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Surface stat map render failed (%s): %s", section_title, exc)
            return None
        return _wrap_html5_fragment(fragment)

    ga_page = _page(ga_vec)
    if ga_page is None:
        logger.warning("%s brain comparison: grand average failed.", section_title)
        return {}
    files["grand_average.html"] = ga_page
    spatial = _surface_spatial(ga_vec, mesh, metric)
    if spatial is not None:
        files[SPATIAL_FILE] = spatial

    # Optional grand-average network breakdown (bar chart + matching-colour map).
    # Skipped entirely unless a parcellation was opted in (``network_atlas`` is
    # None by default).  Per-vertex correlation has a null of 0, so chance is
    # drawn at 0.
    if network_atlas:
        atlas_label = "CAB-NP" if str(network_atlas).lower() == "cabnp" else "Yeo-17"
        networks_svg = _fmri_network_bar_brain_svg(
            ga_vec,
            mesh=mesh,
            metric=metric,
            chance=0.0,
            hemi="left",
            title=f"Grand Average — {section_title}: {atlas_label} networks",
            atlas=network_atlas,
        )
        if networks_svg is not None:
            files["networks.svg"] = networks_svg

    for participant_id in participants:
        short_id = participant_short_id[participant_id]
        page = _page(part_vecs[participant_id])
        if page is not None:
            files[f"{short_id}.html"] = page
    return files


def _drop_grid_files(
    *,
    participant_channels: dict[str, list[str]],
    participant_bads: dict[str, list[str]],
    excluded_participants: set[str],
    all_participants: set[str],
) -> dict[str, str]:
    """Render the Participants x Channels QC drop grid as ``{drop_grid.svg: svg}``."""
    from ..plots import _plot_drop_grid

    fig = _plot_drop_grid(
        participant_channels, participant_bads, excluded_participants, all_participants
    )
    return {"drop_grid.svg": _fig_to_svg(fig)}
