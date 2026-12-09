# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Connectivity matrix visualisation."""

import typing as tp

import numpy as np
from matplotlib import pyplot as plt

from . import _common

if tp.TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Connectivity matrix visualisation
# ---------------------------------------------------------------------------


def _symmetric_limit(arr: np.ndarray, percentile: float = 99.0) -> float:
    """Robust symmetric colour limit for a signed map.

    Returns a positive ``vmax`` such that ``[-vmax, +vmax]`` covers the bulk
    of the data, using the *percentile* of ``|arr|`` (default 99th) to resist
    outliers.  Falls back to the max absolute value, then ``1.0`` for empty or
    all-zero input.  Use this for unbounded maps (covariance matrices,
    regression-weight matrices) where a fixed ``[-1, 1]`` range is wrong.
    """
    finite = np.abs(np.asarray(arr, dtype=float))
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 1.0
    return float(np.percentile(finite, percentile)) or float(finite.max()) or 1.0


def _plot_connectivity_matrix(
    matrix: np.ndarray,
    sort_idx: np.ndarray,
    tick_info: list[tuple[int, str]],
    title: str = "",
    metric_name: str = "Pearson r",
    vmin: float | None = None,
    vmax: float | None = None,
) -> plt.Figure:
    """Render a sorted connectivity matrix as a matplotlib heatmap.

    The matrix is sorted by *sort_idx* before plotting.  Network or
    region boundary lines are drawn as white dashed lines between blocks,
    and network names from *tick_info* are placed at the midpoint of
    each block on both axes.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_dim, n_dim)
        Symmetric matrix to display (correlation in ``[-1, 1]``, or an
        unbounded covariance / weight matrix).
    sort_idx : np.ndarray
        Sort indices from :func:`~connectivity.get_network_sort_order`
        or :func:`~connectivity.get_fmri_spatial_sort_order`.
    tick_info : list of (int, str)
        ``(block_start_position, label)`` pairs.
    title : str
        Figure title.
    metric_name : str
        Colorbar label (default ``"Pearson r"``).
    vmin, vmax : float or None
        Colour limits.  When either is ``None`` it is derived from the data
        as a symmetric range about zero via :func:`_symmetric_limit` (so
        unbounded covariance / weight matrices scale correctly).  Pass an
        explicit ``vmin=-1, vmax=1`` for a Pearson correlation matrix.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sorted_matrix = matrix[np.ix_(sort_idx, sort_idx)]
    n = sorted_matrix.shape[0]

    if vmin is None or vmax is None:
        lim = _symmetric_limit(sorted_matrix)
        vmax = lim if vmax is None else vmax
        vmin = -lim if vmin is None else vmin

    # Scale figure to the matrix size, capped at a reasonable maximum.
    fig_size = min(max(5.0, n / 60), 14.0)
    fig, ax = plt.subplots(figsize=(fig_size + 1.5, fig_size))

    # extent=(0, n, n, 0) reproduces seaborn's coordinate convention (cell edges
    # on integers 0..n, row 0 at the top) so the boundary-line and midpoint math
    # below is unchanged. vmin/vmax are already symmetric about 0, so a plain
    # normalization puts 0 at the center of the diverging RdBu_r colormap.
    im = ax.imshow(
        sorted_matrix,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
        extent=(0, n, n, 0),
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label(metric_name)

    positions = [pos for pos, _ in tick_info]
    labels = [name for _, name in tick_info]

    # Draw white boundary lines between network blocks.
    for pos in positions[1:]:
        ax.axhline(pos, color="white", linewidth=0.8, alpha=0.8, linestyle="--")
        ax.axvline(pos, color="white", linewidth=0.8, alpha=0.8, linestyle="--")

    # Place tick labels at the midpoint of each block.
    midpoints: list[float] = []
    for i, pos in enumerate(positions):
        next_pos = positions[i + 1] if i + 1 < len(positions) else n
        midpoints.append((pos + next_pos) / 2.0)

    ax.set_xticks(midpoints)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(midpoints)
    ax.set_yticklabels(labels, rotation=0, ha="right", fontsize=7)

    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def _plot_connectivity_html(
    matrix: np.ndarray,
    sort_idx: np.ndarray,
    tick_info: list[tuple[int, str]],
    title: str = "",
    metric_name: str = "Pearson r",
    vmin: float | None = None,
    vmax: float | None = None,
) -> str:
    """Return an interactive Plotly heatmap of the connectivity matrix.

    Network boundaries are drawn as white lines on the heatmap.  Tick
    labels are placed at the midpoint of each network block on both
    axes.  The colourscale is diverging ``RdBu`` centred at zero.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_dim, n_dim)
        Symmetric matrix (correlation in ``[-1, 1]`` or an unbounded
        covariance / weight matrix).
    sort_idx : np.ndarray
        Sort indices.
    tick_info : list of (int, str)
        ``(block_start_position, label)`` pairs.
    title : str
        Figure title.
    metric_name : str
        Colorbar label and hover units (default ``"Pearson r"``).
    vmin, vmax : float or None
        Colour limits.  When either is ``None`` it is derived from the data
        as a symmetric range about zero via :func:`_symmetric_limit`.  Pass
        ``vmin=-1, vmax=1`` for a Pearson correlation matrix.

    Returns
    -------
    str
        HTML fragment embeddable in the report.
    """
    import plotly.graph_objects as go

    sorted_matrix = matrix[np.ix_(sort_idx, sort_idx)]
    n = sorted_matrix.shape[0]

    if vmin is None or vmax is None:
        lim = _symmetric_limit(sorted_matrix)
        vmax = lim if vmax is None else vmax
        vmin = -lim if vmin is None else vmin

    positions = [pos for pos, _ in tick_info]
    labels = [_common._plot_text(name) for _, name in tick_info]
    metric_label = _common._plot_text(metric_name)

    midpoints: list[float] = []
    for i, pos in enumerate(positions):
        next_pos = positions[i + 1] if i + 1 < len(positions) else n
        midpoints.append((pos + next_pos) / 2.0)

    # Network boundary shapes
    shapes: list[dict] = []
    for pos in positions[1:]:
        shapes.append(
            dict(
                type="line",
                x0=pos - 0.5,
                x1=pos - 0.5,
                y0=-0.5,
                y1=n - 0.5,
                line=dict(color="white", width=1),
            )
        )
        shapes.append(
            dict(
                type="line",
                x0=-0.5,
                x1=n - 0.5,
                y0=pos - 0.5,
                y1=pos - 0.5,
                line=dict(color="white", width=1),
            )
        )

    fig = go.Figure(
        data=go.Heatmap(
            z=sorted_matrix,
            colorscale="RdBu",
            zmid=0,
            zmin=vmin,
            zmax=vmax,
            meta=metric_label,
            colorbar=dict(title=metric_label, thickness=15, len=0.8),
            hovertemplate="Row: %{y}<br>Col: %{x}<br>%{meta}: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=_common._plot_text(title) if title else "Connectivity Matrix",
        xaxis=dict(
            tickmode="array",
            tickvals=midpoints,
            ticktext=labels,
            tickangle=45,
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=midpoints,
            ticktext=labels,
            autorange="reversed",
        ),
        autosize=True,
        shapes=shapes,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return _common._responsive_plot_html(fig, max_size=(680, 680))
