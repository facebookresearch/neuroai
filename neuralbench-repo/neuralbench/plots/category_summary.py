# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-model category and global scores (the NeuralBench score), on the
dummy-to-perfect normalization of
:func:`~neuralbench.plots.normalized_summary.compute_normalized_long` (0 = Dummy,
1 = the metric's perfect score): a category score is the mean over its tasks,
the global score the mean over categories.

A model is scored on the tasks it has results for, so every score comes with its
``n_tasks / n_tasks_total`` coverage and partial cells are marked in the tables
and figures.  Point estimates average each task's seeds before clipping; the
same scores computed per seed give the seed spread.
"""

import textwrap
import typing as tp
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from neuralbench.plots import _constants
from neuralbench.plots._style import save_figure
from neuralbench.plots.normalized_summary import (
    _COLOR_CLASSIC,
    _COLOR_FM,
    compute_normalized_long,
)

# Column label used for the aggregate-of-categories score.
GLOBAL_LABEL = "Global"
#: the leaderboards' header for the :data:`GLOBAL_LABEL` column
SCORE_LABEL = "NeuralBench score"

# reported as their own column, left out of the global score
DEFAULT_GLOBAL_EXCLUDE: tuple[str, ...] = ("Signal",)
# Resampled task sets of the rank and score intervals, and their coverage.
_N_BOOT = 1000
_CI = 0.95

# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _empty_fig(message: str) -> plt.Figure:  # type: ignore[name-defined]
    """Warn and return a closed placeholder figure (nothing to plot)."""
    warnings.warn(message)
    fig, _ = plt.subplots()
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Category / global scores
# ---------------------------------------------------------------------------


def _task_scores(
    df: pd.DataFrame,
    *,
    bounds: tp.Mapping[str, tuple[float, float]] | None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """``(long, per_seed, per_task)`` normalized scores behind every aggregate.

    ``long`` keeps the finite, categorized rows of
    :func:`compute_normalized_long`; ``per_seed`` and ``per_task`` are indexed
    by ``(model_name, task_name, category[, seed])``.
    """
    long = compute_normalized_long(df, clip=False, bounds=bounds)
    unmapped = sorted(long.loc[long["category"].isna(), "task_name"].unique())
    if unmapped:
        warnings.warn(
            "Tasks missing from TASK_CATEGORIES are left out of the category "
            f"and global scores: {unmapped}"
        )
    # Keep only finite scores, so a task whose runs all produced NaN is not
    # counted in n_tasks while the means silently skip it.
    long = long[long["category"].notna() & np.isfinite(long["norm_score"])]

    # One score per (model, task, seed) so a task with several rows (e.g.
    # multiple datasets) does not outweigh single-row tasks; this feeds the
    # seed spread.
    task_keys = ["model_name", "task_name", "category"]
    per_seed = long.groupby([*task_keys, "seed"], dropna=False).norm_score.mean()
    # Point estimate: average each dataset's seeds first, then fold datasets
    # into the task, so a dataset's weight does not depend on how many of its
    # seeds are cached.  Clip after averaging seeds: clipping each seed biases
    # the mean inward.
    item_keys = [*task_keys, *(["dataset_name"] if "dataset_name" in long else [])]
    per_item = long.groupby([*item_keys, "seed"], dropna=False).norm_score.mean()
    per_task = (
        per_item.groupby(item_keys, dropna=False)
        .mean()
        .groupby(task_keys, dropna=False)
        .mean()
    )
    return long, per_seed.clip(0.0, 1.0), per_task.clip(0.0, 1.0)


def compute_category_scores(
    df: pd.DataFrame,
    *,
    bounds: tp.Mapping[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Per-model category + global scores with seed spread.

    ``mean`` averages each task's seed-mean score (clipped to ``[0, 1]`` after
    averaging) over the category's tasks, then over the included categories
    for the global score, so every task weighs the same however many seeds it
    has cached (a task's datasets are averaged over their own seeds first, so
    each weighs the same too).  ``std`` is the spread over seeds of the same
    scores computed per seed.

    A category mean only spans the tasks a model actually has results for, so
    ``n_tasks`` / ``n_tasks_total`` must be read alongside ``mean``: a model
    evaluated on the single easiest task of a category can outscore one
    evaluated on all of them.

    Returns
    -------
    DataFrame
        MultiIndex rows ``(model_name, category)`` where ``category`` includes
        :data:`GLOBAL_LABEL`; columns ``mean``, ``std``, ``n_tasks`` (tasks this
        model contributed) and ``n_tasks_total`` (tasks the category holds
        across all models).
    """
    long, per_seed, per_task = _task_scores(df, bounds=bounds)
    if long.empty:
        return pd.DataFrame(columns=["mean", "std", "n_tasks", "n_tasks_total"])

    excl = set(DEFAULT_GLOBAL_EXCLUDE)

    def category_and_global(scores: pd.Series, by: list[str]) -> pd.DataFrame:
        cat = scores.groupby([*by, "category"]).mean().rename("score").reset_index()
        glob = cat[~cat["category"].isin(excl)].groupby(by).score.mean().reset_index()
        glob["category"] = GLOBAL_LABEL
        return pd.concat([cat, glob], ignore_index=True)

    point = category_and_global(per_task, ["model_name"])
    spread = category_and_global(per_seed, ["model_name", "seed"])
    included = long[~long["category"].isin(excl)]

    # Tasks each model actually contributed, per category and (as the Global
    # row) over the included categories.  Counted per model rather than as a
    # benchmark-wide maximum, so a model with gaps is not credited with cells
    # it never ran.
    per_model = long.groupby(["model_name", "category"]).task_name.nunique()
    glob_per_model = included.groupby("model_name").task_name.nunique()
    glob_per_model.index = pd.MultiIndex.from_product(
        [glob_per_model.index, [GLOBAL_LABEL]], names=["model_name", "category"]
    )
    n_tasks = pd.concat([per_model, glob_per_model]).rename("n_tasks")

    # Denominator: tasks the category holds across all models.
    totals = long.groupby("category").task_name.nunique()
    totals[GLOBAL_LABEL] = included.task_name.nunique()

    keys = ["model_name", "category"]
    summary = point.set_index(keys).score.rename("mean").to_frame()
    summary["std"] = spread.groupby(keys).score.std()
    summary = summary.join(n_tasks, how="left")
    summary["n_tasks_total"] = summary.index.get_level_values("category").map(
        totals.to_dict()
    )
    for col in ("n_tasks", "n_tasks_total"):
        summary[col] = summary[col].fillna(0).astype(int)
    return summary


def _cell(counts: pd.DataFrame, row: tp.Any, col: tp.Any) -> int:
    """One task count from a wide count table, as a plain ``int``."""
    return int(tp.cast(float, counts.at[row, col]))


def _wide_view(
    summary: pd.DataFrame, column: str, order: tp.Sequence[str] | None = None
) -> pd.DataFrame:
    """One summary column as models x the categories of *order* present, by
    default ``[Global, categories]`` in canonical order."""
    wide = summary[column].unstack("category")
    if order is None:
        order = [GLOBAL_LABEL] + _constants.ordered_categories(
            c for c in wide.columns if c != GLOBAL_LABEL
        )
    return wide[[c for c in order if c in wide.columns]]


def save_category_leaderboard(df: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    """Write the category/global leaderboard (perfect-score ceiling).

    Saves ``category_scores_perfect.csv`` (the numeric
    :func:`compute_category_scores` table: ``mean``, ``std`` and the
    ``n_tasks`` / ``n_tasks_total`` coverage of every model x column), plus
    the human-readable ``category_leaderboard_perfect`` tables: ``.md``
    (docs), ``.tex`` (paper) and ``.html`` (browsing).  Returns the numeric
    table.
    """
    summary = compute_category_scores(df)
    if summary.empty:
        warnings.warn("Skipping category leaderboard: no tasks with baseline data")
        return summary
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "category_scores_perfect.csv")
    board = _display_leaderboard(summary)
    note, note_podium = (_leaderboard_note(runner_up=r) for r in (False, True))
    stem = out_dir / "category_leaderboard_perfect"
    stem.with_suffix(".md").write_text(leaderboard_markdown(board, note), "utf8")
    stem.with_suffix(".tex").write_text(leaderboard_latex(board, note_podium), "utf8")
    stem.with_suffix(".html").write_text(leaderboard_html(board, note_podium), "utf8")
    return summary


# ---------------------------------------------------------------------------
# Human-readable leaderboard tables (Markdown / LaTeX / HTML)
# ---------------------------------------------------------------------------

# Models left out of the human-readable views: Dummy is the 0 of every score.
_FLOOR_MODELS: tuple[str, ...] = ("Dummy",)

# Human-readable views show normalized scores in percent (0 = Dummy).
_SCALE = 100.0


class _Leaderboard(tp.NamedTuple):
    """Display-ready wide views sharing one row order."""

    mean: pd.DataFrame
    std: pd.DataFrame
    # True where a cell averages only part of its category's tasks.
    partial: pd.DataFrame
    # 1 / 2 for the best / runner-up complete cell of each column, else 0.
    podium: pd.DataFrame


def _display_leaderboard(
    summary: pd.DataFrame,
    order: tp.Sequence[str] | None = None,
    sort_by: str = GLOBAL_LABEL,
) -> _Leaderboard:
    """Columns in *order*, rows by descending *sort_by* (if present), Dummy left out."""
    mean = _wide_view(summary, "mean", order)
    if sort_by in mean.columns:
        mean = mean.sort_values(sort_by, ascending=False)
    # a column scored only by the floor (e.g. a partial cache) is empty here
    mean = mean.drop(index=list(_FLOOR_MODELS), errors="ignore")
    mean = mean.dropna(axis=1, how="all")

    def aligned(column: str) -> pd.DataFrame:
        return _wide_view(summary, column, order).reindex(
            index=mean.index, columns=mean.columns
        )

    partial = (aligned("n_tasks") < aligned("n_tasks_total")) & mean.notna()
    std = aligned("std")
    # Only complete cells compete for the podium: a partial cell averages a
    # subset of the category, which may be its easiest tasks.  Where most cells
    # are partial, the few complete ones may sit below them, so nobody wins.
    complete = mean.notna() & ~partial
    ranks = mean.where(complete).rank(ascending=False, method="min")
    ranks.loc[:, complete.sum() < 0.5 * mean.notna().sum()] = np.nan
    podium = ranks.where(ranks <= 2).fillna(0).astype(int)
    return _Leaderboard(mean, std, partial, podium)


def _leaderboard_note(*, runner_up: bool) -> str:
    podium = "Bold / underlined: best / second-best" if runner_up else "Bold: best"
    return (
        "Normalized scores (0 = Dummy, 100 = the metric's perfect score), mean ± std "
        f"over seeds. {podium} complete cell per column (none where most cells are †). "
        "†: covers only part of the category's tasks "
        "(n_tasks in category_scores_perfect.csv). "
        f"{SCORE_LABEL} averages every category except {', '.join(DEFAULT_GLOBAL_EXCLUDE)}."
    )


def _format_cells(
    board: _Leaderboard,
    *,
    mark: tp.Callable[[str, int], str],
    pm: str,
    dagger: str,
) -> pd.DataFrame:
    """Cell strings: ``mark(value, podium_place)`` + ``pm.format(std)`` + dagger."""
    out = pd.DataFrame("", index=board.mean.index, columns=board.mean.columns)
    for model in out.index:
        for col in out.columns:
            value = tp.cast(float, board.mean.at[model, col])
            if pd.isna(value):
                continue
            text = mark(f"{_SCALE * value:.1f}", _cell(board.podium, model, col))
            std = tp.cast(float, board.std.at[model, col])
            if pd.notna(std):
                text += pm.format(_SCALE * std)
            if board.partial.at[model, col]:
                text += dagger
            out.at[model, col] = text
    return out.rename(columns={GLOBAL_LABEL: SCORE_LABEL})


def leaderboard_markdown(board: _Leaderboard, note: str) -> str:
    """GitHub / MyST table, for the docs leaderboard page."""
    cells = _format_cells(
        board,
        mark=lambda t, place: f"**{t}**" if place == 1 else t,
        pm=" ± {:.1f}",
        dagger=" †",
    )
    lines = [
        "| Model | " + " | ".join(cells.columns) + " |",
        "|:--|" + "--:|" * len(cells.columns),
        *(f"| {m} | " + " | ".join(row) + " |" for m, row in cells.iterrows()),
    ]
    return "\n".join(lines) + f"\n\n{note}\n"


def _latex_escape(text: str) -> str:
    for char in "\\&%$#_{}":
        text = text.replace(char, f"\\{char}")
    return text


def leaderboard_latex(board: _Leaderboard, note: str) -> str:
    """``booktabs`` tabular for the paper; runner-up cells are underlined."""
    marks = {1: "\\textbf{{{}}}", 2: "\\underline{{{}}}"}
    cells = _format_cells(
        board,
        mark=lambda t, place: marks.get(place, "{}").format(t),
        pm=" {{\\scriptsize$\\pm${:.1f}}}",
        dagger="$^\\dagger$",
    )
    header = " & ".join(["Model", *map(_latex_escape, cells.columns)])
    rows = [
        " & ".join([_latex_escape(str(m)), *row]) + " \\\\" for m, row in cells.iterrows()
    ]
    return "\n".join(
        [
            "% Generated by neuralbench.plots.category_summary; needs booktabs.",
            f"% {note.replace('±', '+/-').replace('†', 'dagger')}",
            "\\begin{tabular}{l" + "r" * len(cells.columns) + "}",
            "\\toprule",
            header + " \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ]
    )


def leaderboard_html(board: _Leaderboard, note: str) -> str:
    """Standalone HTML table, shaded per column (cells compare within a column)."""
    cells = _format_cells(
        board,
        mark=lambda t, place: {1: f"<b>{t}</b>", 2: f"<u>{t}</u>"}.get(place, t),
        pm=" <small>± {:.1f}</small>",
        dagger="&nbsp;†",
    )
    # model names are arbitrary text: escape them, while the cells keep their
    # generated <b>/<u>/<small> markup
    styler = cells.style.format_index(escape="html", axis=0)
    for col, raw in zip(cells.columns, board.mean.columns):
        styler = styler.background_gradient(
            cmap="Blues", subset=[col], gmap=board.mean[raw].fillna(0.0), high=0.35
        )
    styler = styler.set_caption(note).set_table_styles(
        [
            {
                "selector": "",
                "props": "border-collapse: collapse; font-family: sans-serif;"
                " font-size: 13px; font-variant-numeric: tabular-nums;",
            },
            {"selector": "th, td", "props": "padding: 4px 10px; text-align: right;"},
            {"selector": "th.row_heading", "props": "text-align: left;"},
            {
                "selector": "caption",
                "props": "caption-side: bottom; text-align: left; color: #52514e;"
                " padding-top: 8px;",
            },
        ]
    )
    return styler.to_html(doctype_html=True)


# ---------------------------------------------------------------------------
# Ranking stability
# ---------------------------------------------------------------------------


def bootstrap_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Each model's score and rank in Global and every category, with
    intervals over resampled task sets.

    Each replicate resamples every category's tasks with replacement,
    recomputes the category scores, then Global from the included categories
    (keeping the category structure of the global score), and re-ranks all
    models.  An interval shows how much a score or rank hinges on which tasks
    the benchmark happens to include, which is usually a larger effect than
    seed noise.  Categories with few tasks get coarse intervals: three tasks
    allow only ten distinct resamples.  A model whose results miss every task
    drawn for a category keeps its point score there, so partial-coverage
    intervals only reflect the draws it has results for.

    Returns
    -------
    DataFrame
        MultiIndex rows ``(model_name, category)`` (Dummy left out; category
        includes :data:`GLOBAL_LABEL`), with columns ``score`` (point estimate,
        as in :func:`compute_category_scores`), ``score_lo`` / ``score_hi``,
        ``rank``, ``rank_lo`` / ``rank_hi`` (the 95% intervals) and
        ``p_first`` (share of replicates ranking the model first).
    """
    columns = ["score", "score_lo", "score_hi", "rank", "rank_lo", "rank_hi", "p_first"]
    _, _, per_task = _task_scores(df, bounds=None)
    per_task = per_task[
        ~per_task.index.get_level_values("model_name").isin(_FLOOR_MODELS)
    ]
    if per_task.empty:
        return pd.DataFrame(columns=columns)

    wide = per_task.unstack("model_name")  # (task, category) x models
    groups = {
        str(cat): g.to_numpy(dtype=float) for cat, g in wide.groupby(level="category")
    }
    cats = _constants.ordered_categories(groups)
    blocks = [groups[c] for c in cats]
    included = [i for i, c in enumerate(cats) if c not in DEFAULT_GLOBAL_EXCLUDE]

    def scores(samples: list[np.ndarray], fallback: np.ndarray | None) -> np.ndarray:
        """``(1 + n_categories, n_models)``: Global, then each category."""
        per_cat = np.stack([np.nanmean(b, axis=0) for b in samples])
        if fallback is not None:
            # A model with none of the drawn tasks (partial coverage) keeps its
            # point score, so it stays ranked against the full field instead
            # of dropping out and promoting everyone below it.
            per_cat = np.where(np.isnan(per_cat), fallback, per_cat)
        return np.vstack([np.nanmean(per_cat[included], axis=0), per_cat])

    rng = np.random.default_rng(0)
    alpha = (1.0 - _CI) / 2.0
    with warnings.catch_warnings():
        # all-NaN slices: a model without results in a (resampled) category
        warnings.simplefilter("ignore", RuntimeWarning)
        point = scores(blocks, None)
        boot = np.stack(
            [
                scores([b[rng.integers(0, len(b), len(b))] for b in blocks], point[1:])
                for _ in range(_N_BOOT)
            ]
        )
        score_lo, score_hi = np.nanquantile(boot, [alpha, 1.0 - alpha], axis=0)

    frames = []
    for i, label in enumerate([GLOBAL_LABEL, *cats]):
        ranks = pd.DataFrame(boot[:, i], columns=wide.columns).rank(
            axis=1, ascending=False, method="min"
        )
        part = pd.DataFrame(
            {"score": point[i], "score_lo": score_lo[i], "score_hi": score_hi[i]},
            index=wide.columns,
        )
        part["rank"] = part["score"].rank(ascending=False, method="min")
        part["rank_lo"] = ranks.quantile(alpha, interpolation="lower")
        part["rank_hi"] = ranks.quantile(1.0 - alpha, interpolation="higher")
        part["p_first"] = (ranks == 1).mean()
        part["category"] = label
        frames.append(part.dropna(subset=["score"]))
    return pd.concat(frames).set_index("category", append=True)[columns]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


# Ink and chrome for the figures below; data colors come from the marks only.
_INK = "#0b0b0b"
_INK_MUTED = "#52514e"
_GRID = "#e6e6e6"
_DIAGONAL = "#cfcfcf"
# Recessive gray for baselines and for legend samples of mark encodings.
_GREY = "#898781"

# model group -> (color as in the normalized summary, marker, legend label)
_GROUP_STYLE: dict[str, tuple[str, str, str]] = {
    "foundation": (_COLOR_FM, "o", "Foundation model"),
    "classic": (_COLOR_CLASSIC, "s", "Task-specific model"),
    "baseline": (_GREY, "D", "Baseline"),
}


# Interval bars: task-set uncertainty is a broad translucent band (as in the
# rank-interval plot), seed noise a thin whisker.
_TASK_INTERVAL_STYLE: dict[str, tp.Any] = {"lw": 3.0, "alpha": 0.3}
_SEED_STD_STYLE: dict[str, tp.Any] = {"lw": 0.9}


def _group_style(model: str) -> tuple[str, str, str]:
    return _GROUP_STYLE.get(_constants.model_group(model), _GROUP_STYLE["baseline"])


def _group_handles(models: tp.Iterable[str]) -> list[Line2D]:
    """Legend markers for the model groups present in *models*."""
    present = {_group_style(m) for m in models}
    return [
        Line2D([], [], ls="", marker=mk, ms=4.5, mfc=c, mec="white", mew=0.6, label=lab)
        for c, mk, lab in _GROUP_STYLE.values()
        if (c, mk, lab) in present
    ]


def _line_handle(label: str, color: str = _GREY, **style: tp.Any) -> Line2D:
    """Legend sample for a mark encoding (bar, whisker, reference line)."""
    return Line2D([], [], color=color, label=label, **style)


def _partial_handle(label: str = "Covers part of the category") -> Line2D:
    return _line_handle(
        label,
        ls="",
        marker="o",
        ms=4.5,
        mfc="white",
        mec=_GREY,
        mew=0.9,
    )


def _panel_axes(fig: plt.Figure, cols: list[str], *, global_ratio: float) -> list:  # type: ignore[name-defined]
    """One axes per column, sharing y; a narrow spacer sets Global apart."""
    if cols[0] == GLOBAL_LABEL:
        ratios = [global_ratio, 0.2] + [1.0] * (len(cols) - 1)
        slots = [0, *range(2, len(ratios))]
    else:
        ratios = [1.0] * len(cols)
        slots = list(range(len(cols)))
    grid = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.14)
    axes: list[plt.Axes] = []  # type: ignore[name-defined]
    for slot in slots:
        axes.append(fig.add_subplot(grid[0, slot], sharey=axes[0] if axes else None))
    return axes


def _draw_marks(
    ax: plt.Axes,  # type: ignore[name-defined]
    models: list[str],
    centre: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    partial: pd.Series,
    bar: dict[str, tp.Any],
) -> None:
    """One interval bar + group-styled dot per model row (hollow if partial)."""
    lo, hi = np.where(np.isnan(lo), centre, lo), np.where(np.isnan(hi), centre, hi)
    for r, model in enumerate(models):
        if np.isnan(centre[r]):
            continue
        color, marker, _ = _group_style(model)
        ax.plot(
            [lo[r], hi[r]], [r, r], color=color, solid_capstyle="round", zorder=2, **bar
        )
        hollow = bool(partial.get(model, False))
        ax.plot(
            centre[r],
            r,
            ls="",
            marker=marker,
            ms=4.5,
            mfc="white" if hollow else color,
            mec=color if hollow else "white",
            mew=0.9 if hollow else 0.6,
            zorder=3,
        )


def _style_panel(
    ax: plt.Axes,  # type: ignore[name-defined]
    col: str,
    *,
    n_rows: int,
    ticks: tuple[float, float],
    excluded: set[str],
) -> None:
    """Row guides, end-only x ticks kept inside the panel, title."""
    for k in range(n_rows):
        ax.axhline(k, color=_GRID, lw=0.5, zorder=0)
    unique = sorted(set(ticks))  # one tick when both ends coincide (a lone model)
    ax.set_xticks(unique)
    ax.set_xticklabels([f"{t:.0f}" for t in unique])
    ax.tick_params(axis="x", labelsize=6, length=2, color=_GRID, labelcolor=_INK_MUTED)
    # keep each panel's end labels inside it, clear of the neighbors'
    has: list[tp.Literal["left", "center", "right"]] = ["left", "right"]
    has = ["center"] if len(unique) == 1 else has[::-1] if ax.xaxis_inverted() else has
    for label, ha in zip(ax.get_xticklabels(), has):
        label.set_horizontalalignment(ha)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    title = _panel_title(col)
    ax.set_title(
        f"{title}*" if col in excluded else title,
        fontsize=7,
        color=_INK,
        fontweight="bold" if col == GLOBAL_LABEL else "normal",
        pad=4,
        va="bottom",
    )


def _panel_title(col: str) -> str:
    """A category name on lines of at most 10 characters, broken at spaces and
    after hyphens (``Executive`` / ``function``); a single long word stays whole.
    :data:`GLOBAL_LABEL` reads :data:`SCORE_LABEL`."""
    col = SCORE_LABEL if col == GLOBAL_LABEL else col
    if len(col) <= 9:
        return col
    return "\n".join(
        textwrap.wrap(col, width=10, break_on_hyphens=True, break_long_words=False)
    )


def _fit_panel_titles(axes: list) -> None:
    """One font size for the category titles, the largest (up to their 7 pt)
    at which each fits its panel plus the gap to the next, so neighboring
    titles do not run into each other (``Executive function`` next to
    ``States``)."""
    if len(axes) < 2:
        return
    # lay out with the figure's own renderer, on any canvas (SVG and PDF ones
    # have no get_renderer()); the extents below then share its units
    axes[0].figure.draw_without_rendering()
    boxes = [ax.get_window_extent() for ax in axes]
    scale = 1.0
    for k, (ax, box) in enumerate(zip(axes, boxes)):
        pitch = (
            boxes[k + 1].x0 - box.x0
            if k + 1 < len(boxes)
            else box.x1 - box.x0 + (box.x0 - boxes[k - 1].x1)
        )
        width = ax.title.get_window_extent().width
        if width > 0:
            scale = min(scale, 0.95 * pitch / width)
    if scale < 1.0:
        for ax in axes:
            ax.title.set_fontsize(max(5.0, ax.title.get_fontsize() * scale))


def _finish_panels(
    fig: plt.Figure,  # type: ignore[name-defined]
    axes: list,
    models: list[str],
    *,
    height: float,
    footnote: str,
    encodings: list[Line2D],
) -> None:
    """Row labels on the first panel, footnote, and two legend rows: who the
    marks are, then what the marks mean."""
    n_rows = len(models)
    axes[0].set_ylim(n_rows - 0.5, -0.5)
    axes[0].set_yticks(range(n_rows))
    axes[0].set_yticklabels(models, fontsize=6.5, color=_INK)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    bottom = 0.8 / height
    fig.subplots_adjust(left=0.15, right=0.99, top=1 - 0.38 / height, bottom=bottom)
    categories = axes[1:] if axes[0].get_title() == _panel_title(GLOBAL_LABEL) else axes
    _fit_panel_titles(categories)
    fig.text(
        0.57,
        bottom - 0.2 / height,
        footnote,
        ha="center",
        va="top",
        fontsize=6,
        color=_INK_MUTED,
    )
    for row, handles in enumerate((_group_handles(models), encodings)):
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.57, 0.17 / height * (1 - row)),
            ncol=len(handles),
            frameon=False,
            fontsize=6,
            handletextpad=0.5,
            columnspacing=1.2,
        )


def _panel_height(n_rows: int) -> float:
    """Figure height (inches): the fixed margins of :func:`_finish_panels`
    (0.38 top, 0.8 bottom) plus 0.15 per model row, so a single row fits."""
    return 0.38 + 0.8 + 0.15 * n_rows


def _footnote(text: str, cols: list[str], excluded: set[str]) -> str:
    return text + (f".   * not part of the {SCORE_LABEL}" if excluded & set(cols) else "")


def plot_category_dotplot(df: pd.DataFrame, output_dir: str | Path) -> plt.Figure:  # type: ignore[name-defined]
    """Leaderboard as dots: models (rows, by Global) x Global + one panel per
    category.

    Each dot is a mean score, colored and shaped by model group; hollow dots
    average only part of their category.  Category whiskers are ±1 std over
    seeds.  The Global bar is the 95% interval over resampled task sets
    (:func:`bootstrap_ranks`), the uncertainty that decides whether two
    models' order is meaningful.  Every panel has its own x-range from 0
    (= Dummy), because categories differ in difficulty: compare models within
    a panel, not panels with each other.
    """
    summary = compute_category_scores(df)
    if summary.empty:
        return _empty_fig("Skipping category dot plot: no tasks with baseline data")
    board = _display_leaderboard(summary)
    if board.mean.empty:
        return _empty_fig("Skipping category dot plot: no models besides Dummy")
    models, cols = list(board.mean.index), list(board.mean.columns)
    excluded = set(DEFAULT_GLOBAL_EXCLUDE)
    has_global = cols[0] == GLOBAL_LABEL
    if has_global:
        intervals = bootstrap_ranks(df).xs(GLOBAL_LABEL, level="category").reindex(models)

    height = _panel_height(len(models))
    fig = plt.figure(figsize=(7.0, height))
    axes = _panel_axes(fig, cols, global_ratio=2.4)
    for ax, col in zip(axes, cols, strict=True):
        mean = _SCALE * board.mean[col].to_numpy(dtype=float)
        if col == GLOBAL_LABEL:
            lo = _SCALE * intervals["score_lo"].to_numpy(dtype=float)
            hi = _SCALE * intervals["score_hi"].to_numpy(dtype=float)
            bar = _TASK_INTERVAL_STYLE
        else:
            std = _SCALE * board.std[col].fillna(0.0).to_numpy(dtype=float)
            lo, hi, bar = mean - std, mean + std, _SEED_STD_STYLE
        _draw_marks(ax, models, mean, lo, hi, board.partial[col], bar)
        top = float(np.nanmax(np.fmax(hi, mean)))
        xmax = max(10.0, float(np.ceil(1.04 * top / 10.0) * 10.0))
        # a little room either side, so dots at 0 or the maximum stay whole
        ax.set_xlim(-0.05 * xmax, 1.03 * xmax)
        _style_panel(ax, col, n_rows=len(models), ticks=(0.0, xmax), excluded=excluded)

    encodings = [_partial_handle()]
    if has_global:
        encodings.append(
            _line_handle(
                f"{SCORE_LABEL}: {_CI:.0%} interval over task sets",
                **_TASK_INTERVAL_STYLE,
            )
        )
    encodings.append(_line_handle("Categories: ±1 std over seeds", **_SEED_STD_STYLE))
    _finish_panels(
        fig,
        axes,
        models,
        height=height,
        footnote=_footnote("Normalized score (0 = Dummy, 100 = perfect)", cols, excluded),
        encodings=encodings,
    )
    save_figure(fig, Path(output_dir), "category_dotplot_perfect")
    return fig


def plot_rank_intervals(df: pd.DataFrame, output_dir: str | Path) -> plt.Figure:  # type: ignore[name-defined]
    """Each model's rank in Global and every category, with its 95% interval
    over resampled task sets (:func:`bootstrap_ranks`).

    Same layout as :func:`plot_category_dotplot`, but on one shared rank axis
    (rank 1 on the right, so better reads rightward in both figures), since
    ranks (unlike scores) compare across categories.  The faint diagonal
    is the Global order: a dot far from it with a narrow bar is a real
    disagreement, while a wide bar means the category cannot separate those
    models.  Hollow dots average only part of their category.  Also writes
    the table behind the figure as ``category_rank_intervals_perfect.csv``.
    """
    table = bootstrap_ranks(df)
    if table.empty:
        return _empty_fig("Skipping rank-interval plot: no tasks with baseline data")
    board = _display_leaderboard(compute_category_scores(df))
    models, cols = list(board.mean.index), list(board.mean.columns)
    n_rows = len(models)
    excluded = set(DEFAULT_GLOBAL_EXCLUDE)
    has_global = cols[0] == GLOBAL_LABEL

    height = _panel_height(n_rows)
    fig = plt.figure(figsize=(7.0, height))
    axes = _panel_axes(fig, cols, global_ratio=1.4)
    if has_global:
        # each row's actual Global rank: tied models share one, so the
        # reference steps vertically through ties instead of assuming row n
        # has rank n
        global_rank = table.xs(GLOBAL_LABEL, level="category")["rank"].reindex(models)
    for ax, col in zip(axes, cols, strict=True):
        part = table.xs(col, level="category").reindex(models)
        if has_global:
            ax.plot(
                global_rank.to_numpy(dtype=float),
                np.arange(n_rows),
                color=_DIAGONAL,
                lw=0.8,
                zorder=1,
            )
        _draw_marks(
            ax,
            models,
            part["rank"].to_numpy(dtype=float),
            part["rank_lo"].to_numpy(dtype=float),
            part["rank_hi"].to_numpy(dtype=float),
            board.partial[col],
            _TASK_INTERVAL_STYLE,
        )
        # rank 1 on the right: better is rightward, as in the dot plot
        ax.set_xlim(n_rows + 0.5, 0.5 - 0.03 * n_rows)
        _style_panel(ax, col, n_rows=n_rows, ticks=(1, n_rows), excluded=excluded)

    encodings = [
        _partial_handle(),
        _line_handle(
            f"{_CI:.0%} interval over {_N_BOOT} resampled task sets",
            **_TASK_INTERVAL_STYLE,
        ),
    ]
    if has_global:
        encodings.append(
            _line_handle(f"Same rank as {SCORE_LABEL}", color=_DIAGONAL, lw=0.8)
        )
    _finish_panels(
        fig,
        axes,
        models,
        height=height,
        footnote=_footnote("Rank (1 = best, on the right)", cols, excluded),
        encodings=encodings,
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(Path(output_dir) / "category_rank_intervals_perfect.csv")
    save_figure(fig, Path(output_dir), "category_rank_intervals_perfect")
    return fig


# ---------------------------------------------------------------------------
# Tidy seed-level results CSV (machine-readable source for the above)
# ---------------------------------------------------------------------------


def make_tidy_results_csv(
    df: pd.DataFrame,
    output_dir: str | Path,
    *,
    filename: str = "core_results_long.csv",
) -> pd.DataFrame:
    """Persist a seed-level, numeric, enriched results CSV.

    Unlike ``core_results_table.csv`` (seed-averaged ``mean ± std`` strings),
    this keeps one numeric row per ``(model, task, dataset, metric, seed)`` and
    adds the ``category``, ``model_group``, ``higher_is_better`` and
    ``perfect_score`` columns needed to reproduce the category / global
    normalized scores (under either ceiling, with seed uncertainty) offline.
    """
    out = df.copy()
    out["category"] = out["task_name"].map(_constants.task_to_category())
    out["model_group"] = out["model_name"].map(_constants.model_group)
    out["higher_is_better"] = out["metric_name"].map(_constants.METRIC_HIGHER_IS_BETTER)
    out["perfect_score"] = out["metric_name"].map(_constants.METRIC_PERFECT_SCORE)

    preferred = [
        "model_name",
        "model_group",
        "task_name",
        "category",
        "dataset_name",
        "metric_name",
        "higher_is_better",
        "perfect_score",
        "seed",
        "metric_value",
    ]
    keep = [c for c in preferred if c in out.columns]
    sort_by = [
        c for c in ("category", "task_name", "model_name", "seed") if c in out.columns
    ]
    out = out[keep].sort_values(sort_by) if sort_by else out[keep]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / filename, index=False)
    return out
