# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Adaptation-strategy comparison plots for the ``all_strategies/`` outputs.

:func:`plot_adaptation_comparison` answers "for each foundation model, which
adaptation strategy wins, and by how much?" in a one-page summary.  It is a
no-op unless the frame holds at least two distinct ``eval_mode`` values.
"""

import logging
import typing as tp
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from neuralbench.plots import _constants
from neuralbench.plots._style import save_figure
from neuralbench.plots.normalized_summary import compute_normalized_long
from neuralbench.plots.tables import eval_mode_suffix

LOGGER = logging.getLogger(__name__)
_FM_NAMES = set(_constants.FM_DISPLAY)

# ---------------------------------------------------------------------------
# Colors for eval-mode tags (tag parsing and labels live in ``_constants``)
# ---------------------------------------------------------------------------


def order_modes(modes: list[str]) -> list[str]:
    """Order eval-mode tags LP -> LoRA(ascending rank) -> FT."""
    return sorted(set(modes), key=lambda m: _constants.AdaptationMode.parse(m).sort_key)


def mode_palette(modes: list[str]) -> dict[str, str]:
    """Sequential hex color per mode following the ordered (param-budget) progression."""
    ordered = order_modes(modes)
    n = max(len(ordered), 1)
    cmap = plt.get_cmap("viridis")
    positions = np.linspace(0.1, 0.75, n)
    return {m: mcolors.to_hex(cmap(pos)) for m, pos in zip(ordered, positions)}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def plot_adaptation_comparison(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path | None:
    """Write ``adaptation_summary`` (png + pdf) and return the png.

    Parameters
    ----------
    df
        Output of :func:`neuralbench.plots.tables.build_results_df`.  Must
        contain ``eval_mode``, ``model_name``, ``base_model_name``,
        ``task_name``, ``metric_name`` and ``metric_value`` columns, plus the
        Dummy/Chance rows that floor the summary's normalized scores.
    output_dir
        Destination directory (created if needed).

    Nothing is written without foundation-model rows at two ``eval_mode``
    values at least.
    """
    if "eval_mode" not in df.columns:
        LOGGER.info("plot_adaptation_comparison: no 'eval_mode' column -- skipping.")
        return None

    # drop the exact strategy suffix build_results_df added, keeping any
    # ``[variant]`` bracket so distinct configs stay distinct clusters
    work = df.copy()
    work["display_name"] = [
        name.replace(eval_mode_suffix(mode), "", 1)
        for name, mode in zip(work["model_name"].astype(str), work["eval_mode"])
    ]

    fm_work = work[work["base_model_name"].isin(_FM_NAMES)]
    if fm_work.empty:
        LOGGER.info("plot_adaptation_comparison: no foundation-model rows -- skipping.")
        return None

    modes_present = order_modes(fm_work["eval_mode"].dropna().unique().tolist())
    if len(modes_present) < 2:
        LOGGER.info(
            "plot_adaptation_comparison: only %d FM eval_mode(s) present -- skipping.",
            len(modes_present),
        )
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    palette = mode_palette(modes_present)
    scores = paired_fm_scores(work, modes_present)
    return _plot_summary(scores, modes_present, palette, output_dir)


def paired_fm_scores(df: pd.DataFrame, modes: list[str]) -> pd.DataFrame:
    """Seed-mean normalized score (perfect ceiling) per FM and task, one column per mode.

    ``df`` carries a ``display_name`` column (FM name without its strategy
    suffix).  Rows are ``(display_name, task_name)``; a task is kept for an FM
    only if every mode in ``modes`` ran on it, so strategies compare on the
    same tasks.
    """
    # clip after averaging seeds: clipping each seed biases the mean inward
    long = compute_normalized_long(df, ceiling="perfect", clip=False)
    keys = df.drop_duplicates("model_name").set_index("model_name")
    long = long[long["model_name"].map(keys["base_model_name"]).isin(_FM_NAMES)]
    long = long.assign(
        display_name=long["model_name"].map(keys["display_name"]),
        eval_mode=long["model_name"].map(keys["eval_mode"]),
    )
    scores = long.groupby(["display_name", "task_name", "eval_mode"]).norm_score.mean()
    scores = scores.clip(0.0, 1.0)
    return scores.unstack("eval_mode").reindex(columns=modes).dropna()


# ---------------------------------------------------------------------------
# One-page summary: mean score, per-category gain, best-strategy share
# ---------------------------------------------------------------------------

# sized for a double-column page (7.2 in), so fonts are their printed size
_SUMMARY_RC: tp.Any = {
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
}
_TIE_COLOR = "#c8c8c8"
_GRID_COLOR = "#e6e6e6"


def _plot_summary(
    scores: pd.DataFrame,
    modes: list[str],
    palette: dict[str, str],
    output_dir: Path,
) -> Path | None:
    """Three panels over :func:`paired_fm_scores` sharing the FM rows, sorted by
    best-mode mean: mean score per strategy, per-category gain over the
    lowest-budget strategy (left out when no task has a category), and
    best-strategy share."""
    if scores.empty:
        LOGGER.info("plot_adaptation_comparison: no paired FM tasks -- no summary.")
        return None
    pct = scores * 100
    means = pct.groupby(level="display_name").mean()
    fm_order = means.max(axis=1).sort_values(ascending=False).index.tolist()
    means = means.loc[fm_order]
    n_tasks = pct.groupby(level="display_name").size().loc[fm_order]
    labels = {mode: _constants.eval_mode_label(mode) for mode in modes}
    gains = category_gains(pct, fm_order, modes)
    if not any(block.shape[1] for block in gains.values()):
        # e.g. only new or plugin tasks, absent from TASK_CATEGORIES
        LOGGER.warning(
            "plot_adaptation_comparison: no task has a category -- "
            "summary without the per-category gain panel."
        )
        gains = {}

    n_cats = [block.shape[1] for block in gains.values()]
    width = max(n_cats, default=1)
    with plt.rc_context(_SUMMARY_RC):
        fig = plt.figure(
            figsize=(max(7.2, 4.0 + 1.6 * len(gains)), 1.5 + 0.17 * len(fm_order)),
            layout="constrained",
        )
        axes = fig.subplots(
            1,
            len(gains) + 2,
            sharey=True,
            gridspec_kw={"width_ratios": [1.15 * width, *n_cats, width]},
        )
        _mean_panel(axes[0], means, n_tasks, palette)
        if gains:
            _gain_heatmap_panel(fig, axes[1:-1], gains, labels)
        _best_share_panel(axes[-1], pct, fm_order, labels, palette)
        lettered = [axes[0], axes[1], axes[-1]] if gains else [axes[0], axes[-1]]
        share_letter = "ABC"[len(lettered) - 1]
        handles = [
            mpatches.Patch(color=palette[mode], label=label)
            for mode, label in labels.items()
        ]
        handles.append(mpatches.Patch(color=_TIE_COLOR, label=f"Tied ({share_letter})"))
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncol=len(handles),
            frameon=False,
            handlelength=1.0,
            handleheight=1.0,
            columnspacing=1.5,
        )
        # panel letters at the top-left of each panel's extent (tick labels included)
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        fig.draw_without_rendering()
        for ax, letter in zip(lettered, "ABC"):
            box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
            fig.text(box.x0, box.y1, letter, fontweight="bold", fontsize=8, va="top")
        return save_figure(fig, output_dir, "adaptation_summary")


def category_gains(
    pct: pd.DataFrame,
    fm_order: list[str],
    modes: list[str],
) -> dict[str, pd.DataFrame]:
    """Mean per-task gain of each mode over ``modes[0]``, as FM x category frames."""
    ref, *others = modes
    category = pct.index.get_level_values("task_name").map(_constants.task_to_category())
    cats = _constants.ordered_categories(category)
    fm = pct.index.get_level_values("display_name")
    return {
        mode: pct[mode]
        .sub(pct[ref])
        .groupby([fm, category])
        .mean()
        .unstack()
        .reindex(index=fm_order, columns=cats)
        for mode in others
    }


def _mean_panel(
    ax: plt.Axes,  # type: ignore[name-defined]
    means: pd.DataFrame,
    n_tasks: pd.Series,
    palette: dict[str, str],
) -> None:
    y = np.arange(len(means))
    ax.hlines(y, means.min(axis=1), means.max(axis=1), color=_TIE_COLOR, lw=1.2)
    for mode in means.columns:
        ax.scatter(
            means[mode],
            y,
            color=palette[mode],
            s=22,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
    # task counts only where they fall short of the most-covered FM
    n_max = int(n_tasks.max())
    ax.set_yticks(
        y,
        [
            name if n == n_max else f"{name} ({n})"
            for name, n in zip(means.index, n_tasks)
        ],
    )
    ax.set_ylim(len(means) - 0.5, -0.5)
    ax.set_xlim(0, 10 * np.ceil(float(means.to_numpy().max()) / 10))
    ax.set_xlabel("Mean normalized score\n(0 = Dummy, 100 = perfect)")
    ax.set_title(f"Mean score (n = {n_max} tasks)")
    ax.grid(axis="x", color=_GRID_COLOR, lw=0.5)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)


def _signed(value: float) -> str:
    return f"{int(round(value)) or 0:d}".replace("-", "\u2212")


def _gain_heatmap_panel(
    fig: plt.Figure,  # type: ignore[name-defined]
    axes: list[plt.Axes],  # type: ignore[name-defined]
    gains: dict[str, pd.DataFrame],
    labels: dict[str, str],
) -> None:
    ref = next(iter(labels))
    values = np.concatenate([block.to_numpy(dtype=float) for block in gains.values()])
    # a robust color range, so one outlying cell does not wash out the rest
    vmax = 5 * np.ceil(float(np.nanpercentile(np.abs(values), 95)) / 5) or 5.0
    image = None
    for ax, (mode, block) in zip(axes, gains.items()):
        cells = block.to_numpy(dtype=float)
        image = ax.imshow(
            cells, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", zorder=1
        )
        for (row, col), value in np.ndenumerate(cells):
            if np.isfinite(value):
                ax.text(
                    col,
                    row,
                    _signed(value),
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if abs(value) > 0.6 * vmax else "#222222",
                )
            else:
                ax.add_patch(
                    mpatches.Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        facecolor="white",
                        edgecolor=_TIE_COLOR,
                        hatch="/////",
                        lw=0,
                    )
                )
        ax.set_xticks(np.arange(cells.shape[1]), block.columns, rotation=90)
        # cell separators as lines: minor ticks would leak to the shared y axis
        n_rows, n_cols = cells.shape
        ax.hlines(np.arange(n_rows + 1) - 0.5, -0.5, n_cols - 0.5, color="white", lw=0.6)
        ax.vlines(np.arange(n_cols + 1) - 0.5, -0.5, n_rows - 0.5, color="white", lw=0.6)
        ax.tick_params(length=0)
        # name and detail on two lines, so long labels fit the block width
        parts = _constants.AdaptationMode.parse(mode).display_parts()
        ax.set_title(f"{parts[0]}\n({parts[1]})" if parts and parts[1] else labels[mode])
        for spine in ax.spines.values():
            spine.set_visible(False)
    assert image is not None
    bar = fig.colorbar(
        image,
        ax=list(axes),
        location="right",
        shrink=0.9,
        aspect=25,
        pad=0.03,
    )
    bar.set_label(f"Gain over {labels[ref]}\n(points)")
    bar.ax.tick_params(length=2, width=0.5)
    bar.outline.set_visible(False)


def _best_share_panel(
    ax: plt.Axes,  # type: ignore[name-defined]
    pct: pd.DataFrame,
    fm_order: list[str],
    labels: dict[str, str],
    palette: dict[str, str],
) -> None:
    share = best_mode_share(pct).reindex(index=fm_order) * 100
    colors = {**palette, "tie": _TIE_COLOR}
    y = np.arange(len(fm_order))
    left = np.zeros(len(fm_order))
    for mode in share.columns:
        width = share[mode].to_numpy()
        ax.barh(y, width, left=left, height=0.72, color=colors[mode], ec="white", lw=0.8)
        r, g, b = mcolors.to_rgb(colors[mode])
        text_color = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "#222222"
        for yi, (x0, w) in enumerate(zip(left, width)):
            if w >= 12:
                ax.text(
                    x0 + w / 2,
                    yi,
                    f"{w:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color=text_color,
                )
        left += width
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of paired tasks")
    ax.set_title("Best strategy")
    sns.despine(ax=ax, left=True)


def best_mode_share(pct: pd.DataFrame) -> pd.DataFrame:
    """Share of each FM's tasks won by each mode, with tied tasks under ``"tie"``.

    Ties are common when every mode clips to the Dummy floor; crediting them
    to the first mode (as ``idxmax`` would) inflates the lowest-budget one.
    """
    best = pct.eq(pct.max(axis=1), axis=0)
    winner = best.idxmax(axis=1).where(best.sum(axis=1) == 1, "tie")
    counts = winner.groupby(level="display_name").value_counts(normalize=True)
    return counts.unstack(fill_value=0).reindex(
        columns=[*pct.columns, "tie"], fill_value=0.0
    )
