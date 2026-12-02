# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Diagnostic plots: QC drop grid, confusion matrices, actual-vs-predicted scatters."""

import typing as tp

import numpy as np
from matplotlib import pyplot as plt

from . import _common

if tp.TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# QC drop grid
# ---------------------------------------------------------------------------


def _plot_drop_grid(
    participant_channels: dict[str, list[str]],
    participant_bads: dict[str, list[str]],
    excluded_participants: tp.Iterable[str],
    all_participants: tp.Iterable[str],
) -> plt.Figure:
    """Render a Participants x Channels drop grid.

    ``1`` (red) = channel is bad for that participant, OR the participant is
    fully excluded (whole row marked bad).
    """
    participants_sorted = sorted({str(s) for s in all_participants})
    excluded = {str(s) for s in excluded_participants}
    channel_union: set[str] = set()
    for chs in participant_channels.values():
        channel_union.update(chs)
    channels_sorted = sorted(channel_union)

    n_rows = len(participants_sorted)
    n_cols = max(len(channels_sorted), 1)
    matrix = np.zeros((n_rows, n_cols), dtype=float)
    for i, part in enumerate(participants_sorted):
        if part in excluded:
            matrix[i, :] = 1.0
            continue
        bads = set(participant_bads.get(part, ()))
        for j, ch in enumerate(channels_sorted):
            if ch in bads:
                matrix[i, j] = 1.0

    # Strip study-name prefix for compact y-axis labels.
    short_labels = [s.split("/", 1)[-1] if "/" in s else s for s in participants_sorted]

    height = max(2.0, 0.3 * n_rows + 1.5)
    width = max(6.0, 0.18 * n_cols + 2.0)
    fig, ax = plt.subplots(figsize=(width, height))
    ax.imshow(matrix, aspect="auto", cmap="Reds", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(channels_sorted, rotation=90, fontsize=6)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Participant")
    ax.set_title("Participants x Channels: drops (red = bad / excluded)")
    fig.tight_layout()
    return fig


def _plot_confusion_html(
    cm: np.ndarray,
    class_names: list[str],
    balanced_accuracy: float,
    per_class_accuracy: list[float],
    title: str = "",
) -> str:
    """Return an interactive Plotly confusion matrix with hover statistics.

    Cells show the cross-validated count; hovering reveals the true and
    predicted class, the count, and the row percentage (i.e. the share of
    that true class predicted into each cell).  The title reports the
    balanced accuracy and the per-class recall.

    Parameters
    ----------
    cm : np.ndarray, shape (n_classes, n_classes)
        Confusion matrix with rows = true class, columns = predicted class.
    class_names : list of str
        Class labels, ordered to match the rows/columns of *cm*.
    balanced_accuracy : float
        Pooled out-of-fold balanced accuracy (mean of per-class recall).
    per_class_accuracy : list of float
        Per-class recall (diagonal / row sum), ordered like *class_names*.
    title : str
        Optional title override.

    Returns
    -------
    str
        HTML fragment embeddable in the report.
    """
    import plotly.graph_objects as go

    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(
        cm * 100.0,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums > 0,
    )

    labels = [_common._plot_text(name) for name in class_names]
    per_class = ", ".join(
        f"{label} {acc * 100:.0f}%" for label, acc in zip(labels, per_class_accuracy)
    )
    # Split onto two lines so the per-class breakdown does not overflow the plot
    # width and get clipped.
    default_title = (
        f"Confusion Matrix — balanced accuracy = {balanced_accuracy * 100:.1f}%"
        f"<br>({per_class})"
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            customdata=row_pct,
            colorscale="Blues",
            colorbar=dict(title="Count", thickness=15, len=0.8),
            hovertemplate=(
                "True: %{y}<br>Predicted: %{x}<br>"
                "Count: %{z}<br>Row: %{customdata:.1f}%<extra></extra>"
            ),
            text=cm,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title=dict(
            text=_common._plot_text(title) if title else default_title,
            font=dict(size=13),
            automargin=True,
            yref="container",
        ),
        xaxis=dict(title="Predicted", type="category"),
        yaxis=dict(title="True", type="category", autorange="reversed"),
        autosize=True,
        margin=dict(t=80),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return _common._responsive_plot_html(fig, max_size=(560, 520))


def _plot_actual_vs_predicted_html(
    avp: dict[str, tp.Any],
    title: str = "",
    value_name: str = "value",
) -> str:
    """Return an interactive actual-vs-predicted scatter for regression.

    Consumes the ``actual_vs_predicted`` sub-dict produced by
    :func:`~connectivity.predict_from_connectivity` (continuous targets).
    Each participant is a point at ``(actual, predicted)``; a dashed identity
    line (``y = x``) marks perfect prediction.  The title carries the
    cross-validated R², and hovering shows the participant id.

    Parameters
    ----------
    avp : dict
        Must contain ``actual`` and ``predicted`` (lists of floats),
        ``subjects`` (list), and ``r2`` (float).
    title : str
        Optional title override.
    value_name : str
        Target name, used in axis labels (e.g. ``"age"``).

    Returns
    -------
    str
        HTML fragment embeddable in the report.
    """
    import plotly.graph_objects as go

    actual = np.asarray(avp["actual"], dtype=float)
    predicted = np.asarray(avp["predicted"], dtype=float)
    participants = avp.get("subjects", [""] * actual.size)
    r2 = float(avp.get("r2", float("nan")))

    if actual.size and predicted.size:
        lo = float(min(actual.min(), predicted.min()))
        hi = float(max(actual.max(), predicted.max()))
    else:
        lo, hi = 0.0, 1.0
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="y = x",
            line=dict(color="gray", dash="dash", width=1),
            hoverinfo="skip",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=predicted,
            mode="markers",
            name="participants",
            marker=dict(size=8, color="#1f77b4", opacity=0.8),
            text=[_common._plot_text(name) for name in participants],
            hovertemplate=(
                "%{text}<br>actual: %{x:.3g}<br>predicted: %{y:.3g}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_layout(
        title=_common._plot_text(title)
        if title
        else f"Actual vs Predicted — R² = {r2:.3f}",
        xaxis=dict(
            title=f"Actual {_common._plot_text(value_name)}",
            range=[lo, hi],
            zeroline=False,
        ),
        yaxis=dict(
            title=f"Predicted {_common._plot_text(value_name)}",
            range=[lo, hi],
            scaleanchor="x",
            scaleratio=1,
            zeroline=False,
        ),
        autosize=True,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return _common._responsive_plot_html(fig, max_size=(600, 560))


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    balanced_accuracy: float,
    per_class_accuracy: list[float],
    title: str = "",
) -> plt.Figure:
    """Static confusion-matrix heatmap (matplotlib).

    The static counterpart of :func:`_plot_confusion_html`, used to render the
    cached ``confusion.svg`` embedded as the headline preview for connectivity
    *classification* studies on the index page.  Cells show the cross-validated
    count; the title carries the balanced accuracy and per-class recall.
    """
    cm = np.asarray(cm)
    n = cm.shape[0]
    side = max(4.0, n * 0.9 + 2.0)
    fig, ax = plt.subplots(figsize=(side + 0.5, side))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Count")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    per_class = ", ".join(
        f"{name} {acc * 100:.0f}%" for name, acc in zip(class_names, per_class_accuracy)
    )
    ax.set_title(
        title
        or (
            f"Confusion Matrix — balanced accuracy = {balanced_accuracy * 100:.1f}%"
            f"\n({per_class})"
        ),
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def _plot_actual_vs_predicted(
    avp: dict[str, tp.Any],
    value_name: str = "value",
    title: str = "",
) -> plt.Figure:
    """Static actual-vs-predicted scatter (matplotlib).

    The static counterpart of :func:`_plot_actual_vs_predicted_html`, used to
    render the cached ``regression.svg`` embedded as the headline preview for
    connectivity *regression* studies on the index page.  Each participant is a
    point at ``(actual, predicted)`` with a dashed ``y = x`` identity line; the
    title carries the cross-validated R².
    """
    actual = np.asarray(avp["actual"], dtype=float)
    predicted = np.asarray(avp["predicted"], dtype=float)
    r2 = float(avp.get("r2", float("nan")))

    if actual.size and predicted.size:
        lo = float(min(actual.min(), predicted.min()))
        hi = float(max(actual.max(), predicted.max()))
    else:
        lo, hi = 0.0, 1.0
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1, label="y = x")
    ax.scatter(actual, predicted, s=40, color="#1f77b4", alpha=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Actual {value_name}")
    ax.set_ylabel(f"Predicted {value_name}")
    ax.set_title(title or f"Actual vs Predicted — R² = {r2:.3f}", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig
