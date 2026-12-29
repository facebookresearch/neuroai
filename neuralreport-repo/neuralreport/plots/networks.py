# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""fMRI network breakdown: per-network score bars + a matching-colour map.

Groups a per-vertex fMRI score map (the same vectors that feed the surface
brainmaps) into a functional-network parcellation — either the seventeen
Yeo-2011 networks or the twelve Cole-Anticevic (CAB-NP; Ji et al. 2019)
networks — and renders, in one figure, a labelled horizontal bar of each
network's mean score next to a single hemisphere (lateral + medial) coloured by
network with the *same* colours, so the vertices forming each average are
visible at a glance.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


# Canonical Yeo-17 ordering (matches ``connectivity_analysis._YEO17_NAMES``);
# sub-networks of a family share a hue so the brain map parses by family.
_YEO17_COLORS: dict[int, str] = {
    1: "#6E1E8C",  # Visual A            (purple)
    2: "#9B4DC4",  # Visual B
    3: "#2F6DB5",  # Somatomotor A       (blue)
    4: "#4FA3E0",  # Somatomotor B
    5: "#0B7D2B",  # Dorsal Attention A  (green)
    6: "#46B564",  # Dorsal Attention B
    7: "#B13FB0",  # Salience A          (magenta)
    8: "#D473D2",  # Salience B
    9: "#B08A2E",  # Limbic A            (tan)
    10: "#D8BE6B",  # Limbic B
    11: "#E06B1F",  # Frontoparietal A    (orange)
    12: "#F0954E",  # Frontoparietal B
    13: "#F7B77E",  # Frontoparietal C
    14: "#C0392B",  # Default A           (red)
    15: "#E0655A",  # Default B
    16: "#F0938B",  # Default C
    17: "#16A6A6",  # Temporal Parietal   (teal)
}

#: CAB-NP (Ji et al. 2019) 12-network colours — the atlas's own RGB palette
#: (``network_labelfile.txt``) converted to hex, so the bars and brain map match
#: figures published with the Cole-Anticevic partition.
_CABNP_COLORS: dict[int, str] = {
    1: "#0000FF",  # Visual1               (blue)
    2: "#6400FF",  # Visual2               (violet)
    3: "#00FFFF",  # Somatomotor           (cyan)
    4: "#990099",  # Cingulo-Opercular     (purple)
    5: "#00FF00",  # Dorsal-attention      (green)
    6: "#009A9A",  # Language              (teal)
    7: "#FFFF00",  # Frontoparietal        (yellow)
    8: "#F93DFB",  # Auditory              (magenta)
    9: "#FF0000",  # Default               (red)
    10: "#B15928",  # Posterior-Multimodal (brown)
    11: "#FF9C00",  # Ventral-Multimodal   (orange)
    12: "#417C00",  # Orbito-Affective     (olive)
}

#: Short functional caption per CAB-NP network (Ji et al. 2019).  Rendered as an
#: HTML "network key" beneath the figure (report/_assemble.py) so it stays legible
#: rather than being crammed under each bar tick.  Kept terse.
_CABNP_DESCRIPTIONS: dict[int, str] = {
    1: "primary visual",
    2: "higher-order visual",
    3: "movement & touch",
    4: "alertness & control",
    5: "spatial attention",
    6: "speech & language",
    7: "executive control",
    8: "sound & speech-audio",
    9: "default mode / memory",
    10: "multimodal integration",
    11: "semantic / object",
    12: "reward & emotion",
}

#: Colour for the medial wall / unassigned (label 0) vertices.
_YEO_UNASSIGNED_COLOR = "#C8C8C8"


def _network_atlas_spec(
    atlas: str, mesh: str
) -> tuple[np.ndarray, dict[int, str], list[int], list[str]]:
    """Return ``(labels, names, ids, colors)`` for the requested network atlas.

    Dispatches between the Cole-Anticevic (``"cabnp"``, default) and Yeo-17
    parcellations, pairing each network id with its palette colour so the bar
    chart and the surface map share colours.

    CAB-NP labels are generated and cached per mesh. If the requested labels
    are unavailable, fall back to Yeo-17. Other errors propagate to the caller.
    """
    from ..connectivity_analysis import (
        get_cabnp_network_labels,
        get_yeo_network_labels,
    )

    if str(atlas).lower() == "cabnp":
        try:
            labels, names = get_cabnp_network_labels(mesh=mesh)
            ids = list(range(1, 13))
            colors = [_CABNP_COLORS[i] for i in ids]
            return np.asarray(labels).ravel(), names, ids, colors
        except FileNotFoundError as exc:
            logger.warning(
                "CAB-NP labels unavailable for mesh %s; falling back to Yeo-17 (%s)",
                mesh,
                exc,
            )
    labels, names = get_yeo_network_labels(mesh=mesh, n_networks=17)
    ids = list(range(1, 18))
    colors = [_YEO17_COLORS[i] for i in ids]
    return np.asarray(labels).ravel(), names, ids, colors


def _fmri_network_bar_brain_svg(
    scores_np: np.ndarray,
    mesh: str = "fsaverage3",
    metric: str = "",
    chance: float | None = 0.0,
    hemi: str = "left",
    title: str = "",
    atlas: str = "yeo17",
) -> str | None:
    """Render the per-network bar chart + matching-colour hemisphere map.

    Parameters
    ----------
    scores_np : np.ndarray, shape (n_vertices,)
        Per-vertex scores (both hemispheres concatenated, LH first) — the same
        vector that feeds the surface brainmap.
    mesh : str
        fsaverage mesh name (must match *scores_np*'s vertex count, e.g.
        ``"fsaverage3"`` -> 1284 vertices).
    metric : str
        Score name (x-axis label, e.g. ``"Pearson r"``).
    chance : float or None
        Chance/null level; drawn as a dashed reference line.  ``None`` omits it.
    hemi : {"left", "right"}
        Hemisphere shown in the brain map (the bars always pool both hemispheres).
    title : str
        Bold heading above the bar chart.
    atlas : {"yeo17", "cabnp"}
        Functional-network parcellation used to group the vertices.  ``"yeo17"``
        (default) uses the seventeen Yeo-2011 networks; ``"cabnp"`` uses the
        twelve Cole-Anticevic (Ji et al. 2019) networks.

    Returns
    -------
    str or None
        An SVG string (the caller embeds / wraps it), or ``None`` when the
        network labels or the figure could not be produced.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless: serialise to SVG, never open a window
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.gridspec import GridSpec
    from nilearn.datasets import load_fsaverage, load_fsaverage_data
    from nilearn.plotting import plot_surf_roi

    from ..figures._filedir import _fig_to_svg

    scores_np = np.asarray(scores_np, dtype=float)
    try:
        labels, names, ids, colors = _network_atlas_spec(atlas, mesh)
    except Exception as exc:
        logger.warning("%s network labels unavailable: %s", atlas, exc)
        return None

    if len(labels) != len(scores_np):
        logger.warning(
            "%s network labels (%d) and scores (%d) differ in length; "
            "truncating to %d (check the mesh matches the score vector).",
            atlas,
            len(labels),
            len(scores_np),
            min(len(labels), len(scores_np)),
        )
    n = min(len(labels), len(scores_np))
    labels, scores_vec = labels[:n], scores_np[:n]
    # Per-network mean over that network's finite vertices (NaN when empty).
    means = np.array(
        [
            (
                float(scores_vec[(labels == i) & np.isfinite(scores_vec)].mean())
                if np.any((labels == i) & np.isfinite(scores_vec))
                else np.nan
            )
            for i in ids
        ]
    )

    try:
        fig = plt.figure(figsize=(11.0, 6.2))
        gs = GridSpec(2, 2, width_ratios=[2.1, 1.0], wspace=0.02, hspace=0.06, figure=fig)
        ax_bar = fig.add_subplot(gs[:, 0])
        ax_lat = fig.add_subplot(gs[0, 1], projection="3d")
        ax_med = fig.add_subplot(gs[1, 1], projection="3d")

        # --- bars (network 1 at top) ------------------------------------------
        y = np.arange(len(ids))[::-1]
        heights = np.where(np.isfinite(means), means, 0.0)
        ax_bar.barh(y, heights, color=colors, edgecolor="none", zorder=2)
        ax_bar.set_yticks(y)
        # Keep bar labels to the network name only; the per-network function key
        # is rendered as legible HTML beneath the figure (see report/_assemble.py
        # ``_cabnp_network_key_html``) rather than crammed under each tick.
        ax_bar.set_yticklabels([names[i] for i in ids], fontsize=9)
        ax_bar.set_ylim(-0.7, len(ids) - 0.3)

        finite_means = means[np.isfinite(means)]
        span = float(np.max(np.abs(finite_means))) if finite_means.size else 1.0
        for yi, m in zip(y, means):
            if np.isfinite(m):
                ax_bar.text(
                    m + (0.012 * span if m >= 0 else -0.012 * span),
                    yi,
                    f"{m:.3f}",
                    va="center",
                    ha="left" if m >= 0 else "right",
                    fontsize=8,
                )
            else:
                ax_bar.text(
                    0.0, yi, " n/a", va="center", ha="left", fontsize=8, color="#999"
                )

        ax_bar.axvline(0.0, color="#000", lw=0.8, zorder=1)  # zero baseline
        if chance is not None:
            ax_bar.axvline(
                float(chance),
                ls="--",
                lw=1.3,
                color="#444",
                zorder=3,
                label=f"chance = {float(chance):g}",
            )
            ax_bar.legend(loc="lower right", fontsize=8, frameon=False)

        lo = min(0.0, float(finite_means.min()) if finite_means.size else 0.0)
        hi = max(0.0, float(finite_means.max()) if finite_means.size else 1.0)
        pad = 0.18 * (hi - lo if hi > lo else 1.0)
        ax_bar.set_xlim(lo - (pad if lo < 0 else 0.0), hi + pad)
        ax_bar.set_xlabel(metric or "score")
        ax_bar.spines[["top", "right"]].set_visible(False)
        if title:
            ax_bar.set_title(title, fontsize=12, fontweight="bold", loc="left")

        # --- brain: one hemisphere, lateral + medial, coloured by network -----
        hemi_key = "right" if str(hemi).lower().startswith("r") else "left"
        cmap = ListedColormap([_YEO_UNASSIGNED_COLOR] + colors)
        try:
            inflated = load_fsaverage(mesh)["inflated"]
            sulc = load_fsaverage_data(mesh=mesh, data_type="sulcal")
            half = len(labels) // 2
            roi = (labels[:half] if hemi_key == "left" else labels[half:]).astype(float)
            surf = inflated.parts[hemi_key]
            bg = np.asarray(sulc.data.parts[hemi_key])
            for ax, view in ((ax_lat, "lateral"), (ax_med, "medial")):
                plot_surf_roi(
                    surf,
                    roi_map=roi,
                    hemi=hemi_key,
                    view=view,
                    bg_map=bg,
                    bg_on_data=False,  # pure network colours to match the bars
                    cmap=cmap,
                    vmin=0,
                    vmax=len(ids),
                    colorbar=False,
                    axes=ax,
                    figure=fig,
                    engine="matplotlib",
                )
                ax.set_rasterized(True)
                ax.set_box_aspect(None, zoom=1.5)
            ax_lat.set_title(f"{hemi_key.capitalize()} hemisphere", fontsize=10)
        except Exception as exc:
            logger.warning("network brain map render failed: %s", exc)
            for ax in (ax_lat, ax_med):
                ax.set_axis_off()

        svg = _fig_to_svg(fig)
    except Exception as exc:
        logger.warning("network breakdown figure failed: %s", exc)
        plt.close("all")
        return None
    return svg
