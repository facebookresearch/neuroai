# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""fMRI brain-surface rendering helpers."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# fMRI brain surface helpers
# ---------------------------------------------------------------------------


def _split_hemi(scores_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a flat vertex array into left and right hemisphere halves.

    Assumes the standard fsaverage convention where the first ``n // 2``
    entries correspond to the left hemisphere and the remainder to the right.
    """
    n = len(scores_np)
    half = n // 2
    return scores_np[:half], scores_np[half:]


#: Vertices per hemisphere of each icosahedral fsaverage mesh.  The meshes are
#: nested: a coarser mesh's vertices are the first ones of every finer mesh.
_FSAVERAGE_HEMI_VERTICES = {
    "fsaverage3": 642,
    "fsaverage4": 2562,
    "fsaverage5": 10242,
    "fsaverage6": 40962,
    "fsaverage7": 163842,
    "fsaverage": 163842,
}


def _coarsen_surface(scores_np: np.ndarray, mesh: str, target: str) -> np.ndarray:
    """Per-vertex *scores_np* on *mesh* (LH first) reduced to the coarser *target*.

    Exact, not interpolated: nested fsaverage meshes share their first vertices.
    """
    n = _FSAVERAGE_HEMI_VERTICES[target]
    if n > _FSAVERAGE_HEMI_VERTICES[mesh]:
        raise ValueError(f"{target} is finer than {mesh}")
    left, right = _split_hemi(np.asarray(scores_np, dtype=float))
    return np.concatenate([left[:n], right[:n]])


def _expand_parcels_to_vertices(
    parcel_scores: np.ndarray,
    vertex_parcels: np.ndarray,
) -> np.ndarray:
    """Scatter per-parcel scores onto surface vertices via a vertex->parcel map.

    An ``AtlasProjector("schaefer_2018")`` front-end produces one score per
    parcel, so a surface renderer (which expects one value per mesh vertex)
    cannot plot it directly.  Given *vertex_parcels* — a per-vertex 1-based
    parcel index (``0`` = background, as returned by
    :func:`neuralreport.connectivity_analysis.get_schaefer_parcel_vertex_map`) —
    this assigns each vertex its parcel's score.  Background vertices (and any
    index outside ``[1, len(parcel_scores)]``) get ``0.0`` so the thresholded
    stat-map leaves them uncoloured.

    Parameters
    ----------
    parcel_scores : np.ndarray, shape (n_parcels,)
        One score per Schaefer parcel (parcel ``i`` at index ``i - 1``).
    vertex_parcels : np.ndarray, shape (n_vertices,)
        Per-vertex 1-based parcel index; ``0`` marks background.

    Returns
    -------
    np.ndarray, shape (n_vertices,)
        Per-vertex scores ready for :func:`_fmri_surface_stat_html`.
    """
    parcel_scores = np.asarray(parcel_scores, dtype=float).ravel()
    vertex_parcels = np.asarray(vertex_parcels).ravel()
    out = np.zeros(vertex_parcels.shape, dtype=float)
    valid = (vertex_parcels >= 1) & (vertex_parcels <= len(parcel_scores))
    out[valid] = parcel_scores[vertex_parcels[valid] - 1]
    return out


_SURFACE_CMAP = "plasma"


# Hide vertices below this percentile of |score| so only the strongest
# responses are coloured.
_SURFACE_THRESHOLD = "75%"


# ---------------------------------------------------------------------------
# Surface stat-map rendering (static inflated-cortex maps). The front-end
# projects BOLD onto an fsaverage surface, so scores render directly on it
# (lateral + medial per hemisphere) rather than being rasterised into a volume
# for a glass brain. Serialised to a static SVG (no HTTP/iframe requirement).
# ---------------------------------------------------------------------------


def _fmri_surface_stat_html(
    scores_np: np.ndarray,
    mesh: str = "fsaverage3",
    threshold: float | str | None = _SURFACE_THRESHOLD,
    cmap: str = _SURFACE_CMAP,
    vmax: float | None = None,
    metric: str = "",
) -> str:
    """Return embeddable HTML with an inflated-surface stat map of *scores_np*.

    Renders the per-vertex scores with :func:`nilearn.plotting.plot_surf_stat_map`
    as a labelled 2x2 grid of static views over a sulcal-depth background —
    columns are the left / right hemispheres, rows the lateral / medial views —
    with a single shared colourbar.  The colour range is positive-only
    (``0 -> vmax``) so weak responses are dark and the strongest are bright.
    *threshold* / *vmax* accept the same shared-scale values as the other
    renderers (a percentile string like ``"75%"``, an absolute cutoff, or
    ``None``) so a grand average and every participant panel share one scale.

    Parameters
    ----------
    scores_np : np.ndarray, shape (n_vertices,)
        Per-vertex scores (both hemispheres concatenated, LH first).
    mesh : str
        fsaverage mesh name (e.g. ``"fsaverage3"``); its ``inflated`` geometry
        and sulcal-depth map provide the surface and background.
    threshold : float, str, or None
        Absolute-value cutoff below which vertices stay uncoloured.  A
        percentile string such as ``"75%"`` is resolved against the data;
        ``None`` disables thresholding.
    cmap : str
        Sequential colourmap (defaults to :data:`_SURFACE_CMAP`).
    vmax : float or None
        Shared upper colour limit (the map spans ``[0, vmax]``).  ``None``
        derives a robust per-map limit; pass a fixed value so several maps share
        one scale and are directly comparable.
    metric : str
        Score name (e.g. ``"Pearson r"``), used as the colourbar label.

    Returns
    -------
    str
        HTML fragment embedding the SVG.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless: serialise to SVG, never open a window
    from matplotlib import cm as mpl_cm
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize
    from nilearn.datasets import load_fsaverage, load_fsaverage_data
    from nilearn.plotting import plot_surf_stat_map

    from ..figures._filedir import _fig_to_svg

    resolved_vmax, threshold = _resolve_surface_scale(scores_np, threshold)
    if vmax is None:
        vmax = resolved_vmax
    elif threshold is not None and threshold >= vmax:
        # A caller-supplied (shared) vmax below this map's own threshold would
        # blank it entirely; drop the threshold so the map still renders.
        threshold = None

    try:
        inflated = load_fsaverage(mesh)["inflated"]
        sulc = load_fsaverage_data(mesh=mesh, data_type="sulcal")
    except Exception as exc:
        logger.warning("load_fsaverage(%r) failed for surface stat map: %s", mesh, exc)
        return "<p><em>Surface stat map unavailable.</em></p>"

    lh_scores, rh_scores = _split_hemi(np.asarray(scores_np, dtype=float))
    mesh_left = inflated.parts["left"]
    mesh_right = inflated.parts["right"]
    bg_left = np.asarray(sulc.data.parts["left"])
    bg_right = np.asarray(sulc.data.parts["right"])

    # 2x2 grid: columns = left / right hemisphere, rows = lateral / medial view.
    panels = {
        (0, 0): (mesh_left, lh_scores, "left", "lateral", bg_left),
        (0, 1): (mesh_right, rh_scores, "right", "lateral", bg_right),
        (1, 0): (mesh_left, lh_scores, "left", "medial", bg_left),
        (1, 1): (mesh_right, rh_scores, "right", "medial", bg_right),
    }
    try:
        # A slightly negative ``hspace`` pulls the tall 3D bounding boxes together
        # (the wide, short inflated brains otherwise leave a big white band) while
        # staying loose enough that the rows do not visually overlap; the wide
        # figure gives each hemisphere room so the columns stay separated too.
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(11.0, 6.6),
            subplot_kw={"projection": "3d"},
            gridspec_kw={"hspace": -0.12, "wspace": 0.06},
        )
        for (row, col), (surf, data, hemi, view, bg) in panels.items():
            ax = axes[row, col]
            plot_surf_stat_map(
                surf,
                data,
                hemi=hemi,
                view=view,
                bg_map=bg,
                bg_on_data=True,
                cmap=cmap,
                vmin=0.0,
                vmax=vmax,
                threshold=threshold or None,
                symmetric_cbar=False,
                colorbar=False,
                axes=ax,
                figure=fig,
                engine="matplotlib",
            )
            # Rasterise the dense 3D mesh so the SVG embeds a small bitmap per
            # panel instead of thousands of vector triangles (keeps files light).
            ax.set_rasterized(True)
            ax.set_box_aspect(None, zoom=1.5)  # fill the cube without crowding
        axes[0, 0].set_title("Left", fontsize=12, fontweight="bold")
        axes[0, 1].set_title("Right", fontsize=12, fontweight="bold")
        for row, label in ((0, "Lateral"), (1, "Medial")):
            axes[row, 0].text2D(
                -0.04,
                0.5,
                label,
                transform=axes[row, 0].transAxes,
                rotation="vertical",
                va="center",
                ha="right",
                fontsize=11,
                fontweight="bold",
            )
        sm = mpl_cm.ScalarMappable(
            norm=Normalize(vmin=0.0, vmax=vmax), cmap=plt.get_cmap(cmap)
        )
        cbar = fig.colorbar(
            sm, ax=axes.ravel().tolist(), shrink=0.55, pad=0.02, format="%.2g"
        )
        if metric:
            cbar.set_label(metric)
        svg = _fig_to_svg(fig)
    except Exception as exc:
        logger.warning("plot_surf_stat_map failed: %s", exc)
        plt.close("all")
        return "<p><em>Surface stat map unavailable.</em></p>"

    # No in-figure title/metric header: the comparison widget already labels the
    # panel ("Grand Average" / the participant dropdown) and the colourbar carries
    # the metric, so a header here would just duplicate them.
    return f'<div style="width:100%; max-width:100%; overflow:hidden;">{svg}</div>'


def _resolve_surface_scale(
    scores_np: np.ndarray,
    threshold: float | str | None,
    vmax_percentile: float = 99.0,
) -> tuple[float, float | None]:
    """Resolve a robust colour limit and threshold for a stat map.

    Parameters
    ----------
    scores_np : np.ndarray
        Per-vertex values (both hemispheres).
    threshold : float, str, or None
        ``None`` disables thresholding.  A float is used directly.  A
        percentile string such as ``"75%"`` is converted to the matching
        percentile of the absolute values, so an identical cutoff is applied
        to both hemispheres.
    vmax_percentile : float
        Percentile of the absolute values used for the colour limit, so a few
        outlier vertices do not wash out the map.

    Returns
    -------
    vmax : float
        Upper colour limit (the map spans ``[0, vmax]``).
    threshold : float or None
        Absolute-value cutoff below which vertices are left uncoloured.
    """
    finite = np.abs(scores_np[np.isfinite(scores_np)])
    if finite.size == 0:
        return 1.0, None
    vmax = float(np.percentile(finite, vmax_percentile)) or float(finite.max()) or 1.0
    if threshold is None:
        return vmax, None
    if isinstance(threshold, str):
        thr = float(np.percentile(finite, float(threshold.rstrip("%"))))
    else:
        thr = float(threshold)
    # A threshold at/above the colour limit would blank the whole map.
    return vmax, (None if thr >= vmax else thr)
