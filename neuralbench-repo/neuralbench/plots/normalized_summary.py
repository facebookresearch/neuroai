# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score normalization and the per-task summary line plot.

The dummy-to-perfect normalization in this module makes scores from
wildly different metrics (balanced accuracy %, Pearson R, top-5
retrieval %, ...) directly comparable across tasks.
"""

import typing as tp
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from neuralbench.plots import _constants

Ceiling = tp.Literal["perfect", "task_max"]

# ---------------------------------------------------------------------------
# Dummy-to-ceiling normalization
# ---------------------------------------------------------------------------

# Per-task normalization parameters: ``(dummy_floor, ceiling)``.
TaskBounds = dict[str, tuple[float, float]]


def compute_task_bounds(
    values: pd.DataFrame,
    metrics: pd.Series,
    *,
    ceiling: Ceiling = "perfect",
) -> TaskBounds:
    """Per-task ``(dummy_floor, ceiling)`` for normalization.

    The floor is the Dummy model's seed-averaged score (falls back to Chance if
    Dummy is unavailable).  The ceiling is either the metric's theoretical
    perfect score (``ceiling="perfect"``) or the best modeled score observed on
    the task (``ceiling="task_max"``; max/min over the foundation and classic
    models, strategy-suffixed names included, excluding baselines so they
    cannot be both floor and ceiling).  Tasks lacking a usable floor/ceiling
    (or with a degenerate span) are omitted.

    Parameters
    ----------
    values
        Seed-averaged wide-form scores (tasks x models).
    metrics
        Task -> headline ``metric_name`` mapping.
    ceiling
        Which ceiling to normalize against.
    """
    modeled_cols = [
        m
        for m in values.columns
        if _constants.model_group(str(m)) in ("foundation", "classic")
    ]
    bounds: TaskBounds = {}
    for task in values.index:
        metric = metrics.get(task, "test/bal_acc")
        higher = _constants.METRIC_HIGHER_IS_BETTER.get(metric, True)

        if ceiling == "task_max":
            if not modeled_cols:
                continue
            row = values.loc[task, modeled_cols]
            ceiling_val = float(row.max()) if higher else float(row.min())
            if np.isnan(ceiling_val):
                continue
        else:
            ceiling_val = _constants.METRIC_PERFECT_SCORE.get(
                metric, 100.0 if higher else 0.0
            )

        dummy_val = np.nan
        for baseline in ("Dummy", "Chance"):
            if baseline in values.columns:
                v = values.loc[task, baseline]
                if pd.notna(v):
                    dummy_val = float(v)
                    break
        if np.isnan(dummy_val):
            continue

        if abs(ceiling_val - dummy_val) < 1e-12:
            continue

        bounds[task] = (dummy_val, ceiling_val)
    return bounds


def apply_task_norm(
    value: float | np.ndarray | pd.Series,
    dummy_val: float | np.ndarray,
    ceiling_val: float | np.ndarray,
) -> float | np.ndarray | pd.Series:
    """Map a raw score to ``[0, 1]`` given a task's dummy/ceiling bounds.

    ``0`` = dummy level, ``1`` = ceiling.  This single ratio also handles
    lower-is-better metrics: :func:`compute_task_bounds` puts the ceiling on the
    correct side (e.g. ``dummy > ceiling`` for RMSE), so the result is always
    oriented higher = better.  Not clipped; callers decide whether to clip.
    """
    return (value - dummy_val) / (ceiling_val - dummy_val)


# ---------------------------------------------------------------------------
# Long-form normalization (seed level, per task or per task x dataset)
# ---------------------------------------------------------------------------

# Columns of the tidy long frame returned by :func:`compute_normalized_long`.
_LONG_COLS = ["model_name", "task_name", "category", "seed", "metric_name", "norm_score"]


def _item_key(df: pd.DataFrame) -> pd.Series:
    if "dataset_name" in df.columns:
        return df["task_name"].astype(str) + "|" + df["dataset_name"].astype(str)
    return df["task_name"]


def compute_item_bounds(
    df: pd.DataFrame, *, ceiling: Ceiling = "perfect"
) -> dict[str, tuple[float, float]]:
    """``(dummy, ceiling)`` per item from seed-averaged values.

    Items are ``"task|dataset"`` when ``df`` has a ``dataset_name`` column, else
    task names -- the keys :func:`compute_normalized_long` expects in ``bounds``.
    """
    item = _item_key(df)
    values = df.groupby([item, "model_name"]).metric_value.mean().unstack("model_name")
    values = values.dropna(how="all")
    metrics = df.groupby(item)["metric_name"].first()
    return compute_task_bounds(values, metrics, ceiling=ceiling)


def compute_normalized_long(
    df: pd.DataFrame,
    *,
    ceiling: Ceiling = "perfect",
    clip: bool = True,
    bounds: tp.Mapping[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Seed-level normalized scores as a tidy long frame.

    Per-task ``(dummy, ceiling)`` bounds are computed once from seed-averaged
    values (stable references), then applied to every seed-level raw value.
    With a ``dataset_name`` column the bounds are per ``(task, dataset)``
    instead: datasets of one task have different chance levels (class counts,
    balance), so a floor averaged over them would misplace every one.

    Parameters
    ----------
    df
        Long-form results with ``model_name``, ``task_name``, ``metric_name``,
        ``metric_value`` and (optionally) ``seed`` and ``dataset_name``
        columns -- i.e. the output of
        :func:`neuralbench.plots.tables.build_results_df`.
    ceiling
        ``"perfect"`` (metric's theoretical max) or ``"task_max"`` (best
        modeled score on the task).
    clip
        Clip normalized scores to ``[0, 1]``.  A sub-dummy model would
        otherwise contribute a negative value that distorts a category mean.
    bounds
        Fixed per-item bounds (see :func:`compute_item_bounds`) to use instead
        of deriving them from ``df`` -- e.g. to score a perturbation sweep on
        the unperturbed grid's scale.  ``ceiling`` is then ignored.
    Returns
    -------
    DataFrame
        Columns ``model_name``, ``task_name``, ``category``, ``seed``,
        ``metric_name``, ``norm_score`` (plus ``dataset_name`` when given).
        Items without usable bounds (no baseline floor, or a degenerate span)
        are dropped.
    """
    required = {"model_name", "task_name", "metric_name", "metric_value"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"compute_normalized_long: df is missing columns {sorted(missing)}"
        )

    cols = _LONG_COLS + (["dataset_name"] if "dataset_name" in df.columns else [])
    item = _item_key(df)
    if bounds is None:
        bounds = compute_item_bounds(df, ceiling=ceiling)

    keep = item.isin(bounds)
    out = df[keep].copy()
    if out.empty:
        return pd.DataFrame(columns=cols).astype({"norm_score": float})

    dummy = item[keep].map(lambda t: bounds[t][0]).to_numpy(dtype=float)
    ceil = item[keep].map(lambda t: bounds[t][1]).to_numpy(dtype=float)
    norm = apply_task_norm(out["metric_value"].to_numpy(dtype=float), dummy, ceil)
    out["norm_score"] = np.clip(norm, 0.0, 1.0) if clip else norm
    out["category"] = out["task_name"].map(_constants.task_to_category())
    if "seed" not in out.columns:
        out["seed"] = 0
    return out[cols]


def _compute_dummy_normalized_scores(
    df: pd.DataFrame, *, ceiling: Ceiling = "perfect"
) -> pd.DataFrame:
    """Seed-mean normalized scores as a wide frame (tasks x models), unclipped."""
    long = compute_normalized_long(df, ceiling=ceiling, clip=False)
    wide = long.groupby(["task_name", "model_name"]).norm_score.mean()
    return wide.unstack("model_name").dropna(how="all")


# ---------------------------------------------------------------------------
# FM vs Classic summary lines plot
# ---------------------------------------------------------------------------

_COLOR_CLASSIC = "#2166ac"
_COLOR_FM = "#d95f02"
# titles on two lines
_CAT_TITLE: dict[str, str] = {
    "Audition & language": "Audition &\nlanguage",
    "Executive function": "Executive\nfunction",
}


def _draw_summary_lines(
    ax: plt.Axes,  # type: ignore[name-defined]
    x: np.ndarray,
    best_fm: np.ndarray,
    avg_fm: np.ndarray,
    best_classic: np.ndarray,
    avg_classic: np.ndarray,
    *,
    add_legend_labels: bool = True,
) -> None:
    """The best and mean lines of both families, the gap between the bests tinted
    with the winner's color, and per-task winner markers."""
    # the gap of the bests below the within-family bands (alpha 0.12)
    fm_ahead = best_fm >= best_classic
    for lo, hi, where, color in (
        (best_classic, best_fm, fm_ahead, _COLOR_FM),
        (best_fm, best_classic, ~fm_ahead, _COLOR_CLASSIC),
    ):
        ax.fill_between(
            x,
            lo,
            hi,
            where=where.tolist(),
            color=color,
            alpha=0.18,
            zorder=0.5,
            interpolate=True,
            linewidth=0,
        )
    for best, avg, color, family in (
        (best_fm, avg_fm, _COLOR_FM, "foundation model"),
        (best_classic, avg_classic, _COLOR_CLASSIC, "task-specific model"),
    ):
        ax.plot(
            x,
            best,
            color=color,
            linewidth=1.0,
            marker="o",
            markersize=2,
            label=f"Best {family}" if add_legend_labels else None,
            zorder=5,
        )
        ax.plot(
            x,
            avg,
            color=color,
            linewidth=0.9,
            linestyle="--",
            marker="o",
            markersize=1.5,
            alpha=0.85,
            label=f"Mean over {family}s" if add_legend_labels else None,
            zorder=4,
        )
        ax.fill_between(x, avg, best, color=color, alpha=0.12, zorder=1)

    # Per-task winner markers: small triangles just inside the bottom of
    # the axes, so they do not collide with rotated x-tick labels in the
    # gutter between rows.
    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for i in range(len(x)):
        if np.isnan(best_fm[i]) or np.isnan(best_classic[i]):
            continue
        win_color = _COLOR_FM if best_fm[i] >= best_classic[i] else _COLOR_CLASSIC
        ax.scatter(
            [x[i]],
            [0.02],
            transform=trans,
            marker="^",
            s=10,
            color=win_color,
            edgecolor="none",
            clip_on=False,
            zorder=10,
        )

    ax.axhline(0, color="#999999", linewidth=0.5, linestyle=":", zorder=0)


def plot_normalized_lines_summary(
    df: pd.DataFrame,
    output_dir: Path,
    *,
    ceiling: Ceiling = "perfect",
) -> None:
    """Best and mean foundation vs task-specific model per task, one panel per category.

    Scores are normalized as ``(x - dummy) / (ceiling - dummy)``, the ceiling
    being the metric's perfect score or, with ``ceiling="task_max"``, the best
    modeled score on the task (:func:`compute_task_bounds`).  Saves
    ``core_normalized_summary[_task_max].{png,pdf}`` in *output_dir*.
    """
    norm = _compute_dummy_normalized_scores(df, ceiling=ceiling)
    if norm.empty:
        warnings.warn(
            "Skipping normalized-lines-summary plot: no tasks with baseline data"
        )
        return

    fm_cols = [m for m in _constants.FM_DISPLAY if m in norm.columns]
    classic_cols = [m for m in _constants.CLASSIC_DISPLAY if m in norm.columns]

    best_fm = norm[fm_cols].max(axis=1)
    avg_fm = norm[fm_cols].mean(axis=1)
    best_classic = norm[classic_cols].max(axis=1)
    avg_classic = norm[classic_cols].mean(axis=1)

    # tasks within a category sorted by their best score
    task_best = pd.concat([best_fm, best_classic], axis=1).max(axis=1)
    cat_task_lists: list[tuple[str, list[str]]] = []
    for cat, cat_tasks in _constants.TASK_CATEGORIES.items():
        tasks_in_cat = [t for t in cat_tasks if t in norm.index]
        if tasks_in_cat:
            cat_task_lists.append((cat, sorted(tasks_in_cat, key=task_best.__getitem__)))
    placed = {t for _, ts in cat_task_lists for t in ts}
    leftover = [t for t in norm.index if t not in placed]
    if leftover:
        cat_task_lists.append(("Other", sorted(leftover, key=task_best.__getitem__)))

    n_panels = len(cat_task_lists)
    # at least 3 task widths per panel, so rotated tick labels stay in it
    widths = [max(len(tasks), 3.0) for _, tasks in cat_task_lists]
    # 7 in: the text width of a letter page with 0.75 in margins
    subplot_w = (7.0 - 0.5) / max(sum(widths), 1)
    fig_w = sum(widths) * subplot_w + 0.5
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=(fig_w, 3.2),
            sharey=True,
            gridspec_kw={"width_ratios": widths, "wspace": 0.25},
        )
    if n_panels == 1:
        axes = [axes]

    for panel_idx, (cat, tasks) in enumerate(cat_task_lists):
        ax = axes[panel_idx]
        bfm = np.asarray(best_fm.loc[tasks].values, dtype=float)
        afm = np.asarray(avg_fm.loc[tasks].values, dtype=float)
        bcl = np.asarray(best_classic.loc[tasks].values, dtype=float)
        acl = np.asarray(avg_classic.loc[tasks].values, dtype=float)
        x = np.arange(len(tasks))
        labels_list = [_constants.task_display_name(t) for t in tasks]

        _draw_summary_lines(
            ax,
            x,
            bfm,
            afm,
            bcl,
            acl,
            add_legend_labels=(panel_idx == 0),
        )
        ax.axhline(1.0, color="#999999", linewidth=0.5, linestyle=":", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_list, rotation=45, ha="right", fontsize=6)
        ax.set_xlim(-0.5, len(tasks) - 0.5)
        ax.tick_params(axis="y", labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if panel_idx > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", left=False)

        ax.set_title(
            _CAT_TITLE.get(cat, cat),
            fontsize=7,
            fontweight="bold",
            color=_constants.CATEGORY_COLORS.get(cat, "#555555"),
            pad=4,
        )
        for label in ax.get_xticklabels():
            label.set_color("black")

        if panel_idx == 0:
            ylabel = (
                r"Normalized score $\tilde{s}^{\star}$"
                if ceiling == "task_max"
                else r"Normalized score $\tilde{s}$"
            )
            ax.set_ylabel(ylabel, fontsize=8)

    anchor_tr = blended_transform_factory(axes[-1].transAxes, axes[-1].transData)
    for y, text in (
        (1.0, "Task best" if ceiling == "task_max" else "Perfect"),
        (0.0, "Dummy"),
    ):
        axes[-1].text(
            0.98,
            y,
            text,
            transform=anchor_tr,
            fontsize=6,
            alpha=0.5,
            va="bottom",
            ha="right",
            zorder=3,
        )

    # legend: two rows of 3, below the axes
    handles, labels = axes[0].get_legend_handles_labels()
    for color, family in ((_COLOR_FM, "Foundation"), (_COLOR_CLASSIC, "Task-specific")):
        handles.append(
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor=color,
                markeredgecolor=color,
                markersize=5,
                linestyle="None",
            )
        )
        labels.append(f"{family} model wins")
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.34)
    fig.legend(
        handles,
        labels,
        fontsize=7,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.08),
        bbox_transform=fig.transFigure,
        handlelength=2.0,
        columnspacing=1.6,
        handletextpad=0.4,
    )

    stem = "core_normalized_summary" + ("_task_max" if ceiling == "task_max" else "")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
