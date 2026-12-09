# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Decoding result plots and tables (grand averages, class balance, summaries, drop grid)."""

from __future__ import annotations

import html
import logging
import typing as tp
import uuid

import numpy as np
from matplotlib import pyplot as plt

from .._participants import _participant_sort_key, _short_participant_labels
from ..config import DecodingConfig
from ._common import _plot_text, _to_time_df

logger = logging.getLogger(__name__)

if tp.TYPE_CHECKING:
    import xarray


# ---------------------------------------------------------------------------
# Decoding plots
# ---------------------------------------------------------------------------


def _chance_label(chance: float) -> str:
    """Format the chance-line legend, spelling out ``1/C`` for a class count.

    A classification chance of ``1/C`` reads more clearly as ``1/C = 0.250``
    than a bare ``0.250``; when *chance* is not (approximately) the reciprocal
    of an integer >= 2 (e.g. a hand-set value), it falls back to the plain
    number so a non-``1/C`` baseline is not mislabelled.
    """
    if chance > 0:
        n = round(1.0 / chance)
        if n >= 2 and abs(1.0 / n - chance) < 1e-6:
            return f"Chance (1/{n} = {chance:.3f})"
    return f"Chance ({chance:.3f})"


def _plot_grand_average(
    scores: xarray.DataArray,
    metric_name: str,
    step_cfg: DecodingConfig,
) -> plt.Figure:
    """Static grand-average decoding time-course across all participants.

    The matplotlib counterpart of the interactive
    :func:`_plot_group_grand_average_html`, used to render the cached static
    ``decoding.svg`` embedded as the headline preview for event-locked
    electrophysiology studies on the index page.  Draws one translucent line
    per participant plus a bold grand-average line, with a dashed baseline at
    the chance level (or 0) and an optional reference line.
    """
    df = _to_time_df(scores)
    if "train_time" not in df.columns or "subject" not in df.columns:
        raise ValueError("scores must have 'train_time' (or 'time') and 'subject' coords")
    per_part = df.groupby(["subject", "train_time"])["score"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    for _participant_id, sub_df in per_part.groupby("subject"):
        sub_df = sub_df.sort_values("train_time")
        ax.plot(
            sub_df["train_time"].to_numpy(),
            sub_df["score"].to_numpy(),
            color="#4C72B0",
            alpha=0.25,
            linewidth=1.0,
        )

    grand = per_part.groupby("train_time")["score"].mean().reset_index()
    ax.plot(
        grand["train_time"].to_numpy(),
        grand["score"].to_numpy(),
        color="black",
        linewidth=2.5,
        label="Grand Average",
    )

    if step_cfg.chance_level is not None:
        ax.axhline(
            step_cfg.chance_level,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=_chance_label(step_cfg.chance_level),
        )
    else:
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=1)
    if step_cfg.reference_metric is not None:
        ax.axhline(
            step_cfg.reference_metric,
            color="red",
            linestyle=":",
            linewidth=1.2,
            label=f"Reference ({step_cfg.reference_metric:.3f})",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(metric_name or "Score")
    ax.set_title("Group Grand Average")
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        ax.legend(handles, labels, loc="best", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Interactive group grand average (Plotly)
# ---------------------------------------------------------------------------


# Hover-highlight + show/hide for the participant traces, inlined into the
# figure so it works wherever the figure is loaded: inlined in a report, in a
# report's iframe panel, or standalone in the index modal preview.  Participant
# traces are always the first ``n_part``; the grand average, baseline and
# reference come after and keep their own opacity.  Plotly renders the div
# asynchronously, so the wiring waits for the div's event hook to appear.
_GA_TOGGLE_SCRIPT = """(function () {{
  var id = "{div_id}", nPart = {n_part}, dim = {dim}, shown = true;
  function plot() {{ return document.getElementById(id); }}
  function ready(fn, tries) {{
    var d = plot();
    if (d && typeof d.on === "function" && window.Plotly) return fn(d);
    if ((tries || 0) > 60) return;
    setTimeout(function () {{ ready(fn, (tries || 0) + 1); }}, 50);
  }}
  ready(function (d) {{
    d.on("plotly_hover", function (ev) {{
      var t = plot();
      if (!t || !t.data) return;
      var hovered = ev.points[0].curveNumber;
      Plotly.restyle(t, {{ opacity: t.data.map(function (tr, i) {{
        return i >= nPart ? tr.opacity : (i === hovered ? 1.0 : 0.05);
      }}) }});
    }});
    d.on("plotly_unhover", function () {{
      var t = plot();
      if (!t || !t.data) return;
      Plotly.restyle(t, {{ opacity: t.data.map(function (tr, i) {{
        return i < nPart ? dim : tr.opacity;
      }}) }});
    }});
    var wrap = document.querySelector('[data-ga-div="' + id + '"]');
    var btn = wrap && wrap.querySelector(".ga-toggle-btn");
    if (!btn) return;
    btn.addEventListener("click", function () {{
      var t = plot();
      if (!t || !t.data) return;
      shown = !shown;
      var idx = [];
      for (var i = 0; i < nPart; i++) idx.push(i);
      Plotly.restyle(t, {{ visible: shown ? true : "legendonly" }}, idx);
      btn.textContent = shown ? "Hide participants" : "Show participants";
    }});
  }});
}})();"""


def _plot_group_grand_average_html(
    scores: xarray.DataArray,
    metric_name: str,
    step_cfg: DecodingConfig,
) -> str:
    """Build an HTML-embedded interactive grand-average plot via Plotly.

    Renders one translucent line per participant plus a bold grand-average
    line.  Hovering over any participant line highlights it and dims all
    others; moving the cursor away restores the default state.  The
    legend is placed horizontally below the figure.  A compact "Toggle
    participants" button above the chart shows or hides all per-participant
    traces in one click.
    """
    import math

    import plotly.graph_objects as go

    df = _to_time_df(scores)
    if "train_time" not in df.columns or "subject" not in df.columns:
        raise ValueError("scores must have 'train_time' (or 'time') and 'subject' coords")
    per_part = df.groupby(["subject", "train_time"])["score"].mean().reset_index()

    # Partition once instead of scanning every participant's rows per trace.
    rows_by_subject = per_part.groupby("subject", sort=False, observed=True).indices
    participant_order: list[str] = sorted(
        (str(s) for s in rows_by_subject), key=_participant_sort_key
    )
    short_labels = _short_participant_labels(participant_order)

    _PALETTE = [
        "#4C72B0",
        "#DD8452",
        "#55A868",
        "#C44E52",
        "#8172B3",
        "#937860",
        "#DA8BC3",
        "#8C8C8C",
        "#CCB974",
        "#64B5CD",
    ]

    _PARTICIPANT_OPACITY = 0.35
    _PARTICIPANT_WIDTH = 1.2

    fig = go.Figure()

    # Per-participant traces, initially visible at low opacity.
    for position, (full_id, short) in enumerate(zip(participant_order, short_labels)):
        sub_df = per_part.iloc[rows_by_subject.get(full_id, [])].sort_values("train_time")
        color = _PALETTE[position % len(_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub_df["train_time"].to_numpy(),
                y=sub_df["score"].to_numpy(),
                mode="lines",
                name=_plot_text(short),
                meta=_plot_text(short),
                line=dict(color=color, width=_PARTICIPANT_WIDTH),
                opacity=_PARTICIPANT_OPACITY,
                hovertemplate="<b>Participant %{meta}</b><br>"
                "Time: %{x:.3f} s<br>"
                "Score: %{y:.4f}<extra></extra>",
            )
        )

    grand = per_part.groupby("train_time")["score"].mean().reset_index()
    fig.add_trace(
        go.Scatter(
            x=grand["train_time"].to_numpy(),
            y=grand["score"].to_numpy(),
            mode="lines",
            name="Grand Average",
            line=dict(color="black", width=3),
            opacity=1.0,
            hovertemplate="<b>Grand Average</b><br>"
            "Time: %{x:.3f} s<br>"
            "Score: %{y:.4f}<extra></extra>",
            legendgroup="summary",
        )
    )

    # --- baseline: chance line for classification, else zero ---
    x_range = grand["train_time"].to_numpy()
    if step_cfg.chance_level is not None:
        baseline_y = step_cfg.chance_level
        baseline_name = _chance_label(step_cfg.chance_level)
        baseline_show = True
    else:
        baseline_y = 0.0
        baseline_name = "Baseline (0)"
        baseline_show = False
    fig.add_trace(
        go.Scatter(
            x=[x_range[0], x_range[-1]],
            y=[baseline_y, baseline_y],
            mode="lines",
            line=dict(color="gray", width=1, dash="dash"),
            opacity=0.6,
            name=baseline_name,
            hoverinfo="skip",
            showlegend=baseline_show,
            legendgroup="summary",
        )
    )

    # --- vertical marker at stimulus onset (t=0) ---
    fig.add_vline(x=0.0, line=dict(color="gray", width=1, dash="dot"))

    if step_cfg.reference_metric is not None:
        ref_label = f"Reference ({_plot_text(metric_name or 'ref')} = {step_cfg.reference_metric:.3f})"
        fig.add_trace(
            go.Scatter(
                x=[x_range[0], x_range[-1]],
                y=[step_cfg.reference_metric, step_cfg.reference_metric],
                mode="lines",
                line=dict(color="red", width=1.5, dash="dot"),
                opacity=0.8,
                name=ref_label,
                hoverinfo="skip",
                legendgroup="summary",
            )
        )

    # Lock y-axis range from the full data so it doesn't rescale when
    # participants are toggled on/off.
    all_y = per_part["score"].values.tolist()
    if step_cfg.reference_metric is not None:
        all_y.append(step_cfg.reference_metric)
    if step_cfg.chance_level is not None:
        all_y.append(step_cfg.chance_level)
    y_min, y_max = min(all_y), max(all_y)
    y_pad = max((y_max - y_min) * 0.08, 0.01)
    y_range = [y_min - y_pad, y_max + y_pad]

    # Estimate legend height: ~18 short participant IDs fit per row at font=11.
    # Add 2 extra rows for Grand Average / Reference lines.
    n_legend_rows = math.ceil(len(participant_order) / 18) + 2
    legend_height_px = n_legend_rows * 22
    bottom_margin = legend_height_px + 20

    score_label = _plot_text(metric_name or "Score")
    fig.update_layout(
        title="Group Grand Average",
        xaxis_title="Time (s)",
        yaxis_title=score_label,
        height=540,
        autosize=True,
        margin=dict(l=60, r=20, t=50, b=bottom_margin),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="left",
            x=0,
            font=dict(size=11),
            tracegroupgap=0,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#ebebeb"),
        yaxis=dict(showgrid=True, gridcolor="#ebebeb", range=y_range),
    )

    uid = uuid.uuid4().hex[:8]
    div_id = f"ga-plotly-{uid}"

    fig_html = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        div_id=div_id,
        config={"displayModeBar": False, "responsive": True},
        default_width="100%",
    )

    # Number of participant traces (all traces except grand avg, baseline,
    # and optional reference).  These are always the first N traces; the
    # non-participant traces keep their opacity untouched during hover so the
    # grand avg and reference stay prominent.
    n_participants = len(participant_order)

    # The hover-highlight and the toggle button ship as a plain script inside
    # the figure itself rather than as an Alpine component on the host page.
    # This HTML is cached as a standalone file and is also loaded on its own in
    # an iframe -- by a report panel and by the index modal preview -- where no
    # Alpine is present, so host-page bindings leave the button dead.  The div
    # id is a safe uuid-derived token and the other two are numbers, so none of
    # them needs escaping inside the script.
    return (
        f'<div class="ga-toggle" data-ga-div="{div_id}">'
        '<button type="button" class="ga-toggle-btn" '
        'style="font-size:0.8em; padding:2px 8px; margin-bottom:4px; cursor:pointer;">'
        "Hide participants</button>"
        f"{fig_html}"
        "<script>"
        + _GA_TOGGLE_SCRIPT.format(
            div_id=div_id,
            n_part=n_participants,
            dim=_PARTICIPANT_OPACITY,
        )
        + "</script>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Class balance (classification decoding)
# ---------------------------------------------------------------------------


def _per_participant_table_html(
    headers: list[str],
    rows: list[list[str]],
    *,
    highlight_last_row: bool = True,
) -> str:
    """Render a per-participant summary as a Bootstrap-styled HTML table.

    Shared by the decoding peak-score summary and the classification
    class-balance section.  ``headers`` are the column titles (the first is
    typically ``"Participant"``); each entry in ``rows`` is a list of
    pre-formatted cell strings aligned with ``headers``.  When
    ``highlight_last_row`` is set, the final row -- the grand-total /
    grand-average row that callers append last -- is emphasised.
    """
    head_cells = "".join(f"<th>{h}</th>" for h in headers)
    body: list[str] = []
    last = len(rows) - 1
    for i, row in enumerate(rows):
        cells = "".join(f"<td>{c}</td>" for c in row)
        row_class = (
            ' class="table-primary fw-bold"' if highlight_last_row and i == last else ""
        )
        body.append(f"<tr{row_class}>{cells}</tr>")
    return (
        '<div style="overflow-x:auto;">'
        '<table class="table table-sm table-striped table-hover table-bordered">'
        f'<thead class="table-dark"><tr>{head_cells}</tr></thead>'
        "<tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _decoding_class_balance_html(
    events: tp.Any,
    validation: tp.Any,
) -> str | None:
    """Build an HTML class-balance summary for a classification decoding step.

    Reports the number of epochs per class that the decoder is trained and
    scored on — i.e. the events of ``validation.event_type`` matching the
    decoding ``train_query`` — per participant (and in total), so class
    (im)balance is visible alongside the decoding curve.

    Returns ``None`` when the information cannot be derived (no decoding step,
    missing ``event_field``, no events, or no matching epochs) so the caller
    can simply skip the section.
    """
    import pandas as pd

    dec = getattr(validation, "decoding", None)
    if dec is None or events is None:
        return None
    extractor = dec.extractor or validation.extractor
    event_field = extractor.get("event_field")
    event_type = validation.event_type
    if not event_field or not event_type:
        return None
    if not isinstance(events, pd.DataFrame):
        return None
    if event_field not in events.columns or "type" not in events.columns:
        return None

    df = events[events["type"] == event_type].copy()
    if dec.train_query:
        try:
            df = df.query(dec.train_query)
        except Exception:  # pragma: no cover - best effort filter
            logger.debug(
                "train_query %r failed to apply; skipping filter",
                dec.train_query,
                exc_info=True,
            )
    df = df[df[event_field].notna()]
    if df.empty or "subject" not in df.columns:
        return None

    df["_cls"] = df[event_field].astype(str)
    classes = sorted(df["_cls"].unique())
    participants = sorted(df["subject"].astype(str).unique(), key=_participant_sort_key)

    def _ratio(counts: dict[str, int]) -> str:
        vals = [counts.get(c, 0) for c in classes]
        lo, hi = min(vals), max(vals)
        return f"{hi / lo:.1f}:1" if lo > 0 else "inf (empty class)"

    # --- per-participant counts ---
    headers = ["Participant", *classes, "Total", "Imbalance"]
    rows: list[list[str]] = []
    for part in participants:
        sub = df[df["subject"].astype(str) == part]
        counts = sub["_cls"].value_counts().to_dict()
        short = part.split("/", 1)[-1] if "/" in part else part
        rows.append(
            [short]
            + [str(int(counts.get(c, 0))) for c in classes]
            + [str(len(sub)), _ratio(counts)]
        )
    total_counts = df["_cls"].value_counts().to_dict()
    rows.append(
        ["All participants"]
        + [str(int(total_counts.get(c, 0))) for c in classes]
        + [str(len(df)), _ratio(total_counts)]
    )

    return "<h4>Examples per class (per participant)</h4>" + _per_participant_table_html(
        headers, rows
    )


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def _scores_summary_table(
    scores: xarray.DataArray,
) -> list[dict[str, tp.Any]]:
    """Compute per-participant peak score and grand-average peak."""
    df = _to_time_df(scores)
    # One row per participant: the (score, train_time) at that participant's peak.
    peaks = df.loc[
        df.groupby("subject")["score"].idxmax(), ["subject", "score", "train_time"]
    ]
    rows: list[dict[str, tp.Any]] = []
    for sid, peak_score, peak_time in peaks.itertuples(index=False):
        sid = str(sid)
        short_id = sid.split("/", 1)[-1] if "/" in sid else sid
        rows.append(
            {"subject": short_id, "peak_score": peak_score, "peak_time": peak_time}
        )
    rows.sort(key=lambda r: _participant_sort_key(r["subject"]))
    grand_mean_score = float(np.mean([r["peak_score"] for r in rows]))
    grand_mean_time = float(np.mean([r["peak_time"] for r in rows]))
    rows.append(
        {
            "subject": "Grand Average",
            "peak_score": grand_mean_score,
            "peak_time": grand_mean_time,
        }
    )
    return rows


def _summary_table_html(rows: list[dict[str, tp.Any]]) -> str:
    """Render the scores summary as a Bootstrap-styled HTML table."""
    table_rows: list[list[str]] = []
    for row in rows:
        peak = (
            f"{row['peak_score']:.4f}"
            if isinstance(row["peak_score"], float)
            else str(row["peak_score"])
        )
        time = (
            f"{row['peak_time']:.3f}"
            if isinstance(row["peak_time"], float)
            else str(row["peak_time"])
        )
        table_rows.append(
            [html.escape(str(row["subject"])), html.escape(peak), html.escape(time)]
        )
    return _per_participant_table_html(
        ["Participant", "Peak Score", "Peak Time (s)"], table_rows
    )
