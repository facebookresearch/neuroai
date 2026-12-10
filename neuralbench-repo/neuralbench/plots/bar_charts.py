# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Bar charts: :func:`plot_bar_chart` (one subplot per task on its default dataset, in a
category-aware grid) and :func:`plot_full_bar_chart` (one row per multi-dataset
task of the Extended variant, one column per dataset, on a letter page)."""

import functools
import re
import textwrap
import typing as tp
import warnings
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from neuralbench.plots import _constants, _style
from neuralbench.plots._filters import multi_dataset_tasks
from neuralbench.plots._task_metadata import (
    build_task_n_examples_map,
    build_task_split_map,
    default_study_names,
)
from neuralbench.plots.ranking import compute_row_rank_stats

# moabb sets font.family to serif at import; pin DejaVu Sans, and TrueType fonts in PDFs
_FONT_OVERRIDES = {
    "font.family": ["sans-serif"],
    "font.sans-serif": ["DejaVu Sans"]
    + [f for f in plt.rcParams["font.sans-serif"] if f != "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


_F = tp.TypeVar("_F", bound=tp.Callable[..., tp.Any])


def _with_font_overrides(func: _F) -> _F:
    """Run *func* under :data:`_FONT_OVERRIDES`."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_FONT_OVERRIDES):
            return func(*args, **kwargs)

    return tp.cast(_F, wrapper)


def _legend_region_is_empty(
    grid: list[list[tp.Any]],
    top_row: int,
    bot_row: int,
    left_col: int,
    right_col: int,
) -> bool:
    """True iff every cell of ``grid[top_row..bot_row][left_col..right_col]`` is
    ``None`` (negative indices count from the end)."""
    n_rows = len(grid)
    n_cols = len(grid[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return False
    tr = top_row if top_row >= 0 else top_row + n_rows
    br = bot_row if bot_row >= 0 else bot_row + n_rows
    lc = left_col if left_col >= 0 else left_col + n_cols
    rc = right_col if right_col >= 0 else right_col + n_cols
    for r in range(tr, br + 1):
        for c in range(lc, rc + 1):
            if grid[r][c] is not None:
                return False
    return True


def _legend_in_cells(
    fig: plt.Figure,  # type: ignore[name-defined]
    axes: tp.Any,
    box: tuple[int, int, int, int],
    handles: list,
    labels: list[str],
    **kwargs: tp.Any,
) -> tp.Any:
    """A framed legend centered on the empty cells from ``axes[box[0], box[1]]`` to
    ``axes[box[2], box[3]]``."""
    top_row, left_col, bot_row, right_col = box
    top = axes[top_row, left_col].get_position()
    bot = axes[bot_row, right_col].get_position()
    return fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=((top.x0 + bot.x1) / 2, (top.y1 + bot.y0) / 2),
        frameon=True,
        edgecolor="#cccccc",
        fancybox=False,
        columnspacing=1.2,
        handletextpad=0.4,
        **kwargs,
    )


def _legend_fits_cells(
    fig: plt.Figure,  # type: ignore[name-defined]
    axes: tp.Any,
    box: tuple[int, int, int, int],
    legend: tp.Any,
) -> bool:
    """Whether *legend* fits the cells of *box*: a legend of many models is taller
    than two rows and would cover the row above."""
    # lay out with the figure's own renderer, on any canvas
    fig.draw_without_rendering()
    top = axes[box[0], box[1]].get_window_extent()
    bot = axes[box[2], box[3]].get_window_extent()
    extent = legend.get_window_extent()
    return extent.height <= top.y1 - bot.y0 and extent.width <= bot.x1 - top.x0


def _tight_layout(fig: plt.Figure, **kwargs: tp.Any) -> None:  # type: ignore[name-defined]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(**kwargs)


# ---------------------------------------------------------------------------
# NeuralBench bar chart (default datasets)
# ---------------------------------------------------------------------------


@_with_font_overrides
def plot_bar_chart(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path | None:
    """Faceted bar chart comparing models across tasks.

    Tasks are arranged in a category-aware grid, one row per category of
    :data:`~neuralbench.plots._constants.CATEGORY_ORDER`, after a marginal
    mean-rank column.  Bars follow the model family order
    (baselines, task-specific, foundation).  Returns ``None`` without plotting
    when no task in *df* belongs to a category.
    """
    task_to_metric = df.groupby("task_name")["metric_name"].first().to_dict()
    available = set(df["task_name"].unique())

    display_models = df["model_name"].unique().tolist()
    model_order = _style.order_models_with_baselines_first(display_models)
    # each task-specific / foundation model's letter, in its legend swatch and
    # bar slots, tells same-hue models apart and marks a missing one
    model_labels = _style.within_category_labels(model_order)
    color_dict = _style.build_color_dict(model_order)
    is_fm = df["model_name"].map(_style.base_name).isin(_constants.FM_DISPLAY)
    fm_modes: list[str] = (
        df.loc[is_fm, "eval_mode"].unique().tolist() if "eval_mode" in df else []
    )
    # DEFAULT_EVAL_MODE may hide a different wrapper per model
    shared = len(fm_modes) == 1 and fm_modes[0] != _constants.DEFAULT_EVAL_MODE
    fm_eval_mode = fm_modes[0] if shared else None

    split_map = build_task_split_map()
    n_examples_map = build_task_n_examples_map()

    row_layouts: list[list[str]] = []
    row_categories: list[str] = []
    for cat, cat_tasks in _constants.TASK_CATEGORIES.items():
        tasks_in_row = [t for t in cat_tasks if t in available]
        if tasks_in_row:
            row_layouts.append(tasks_in_row)
            row_categories.append(cat)

    # Panels are built per category, so an uncategorized task would otherwise
    # vanish here while still appearing in the tables built off the same frame.
    uncategorised = sorted(set(available) - {t for row in row_layouts for t in row})
    if uncategorised:
        warnings.warn(
            f"Omitting {uncategorised} from the core bar chart: not listed in "
            "neuralbench.plots._constants.TASK_CATEGORIES"
        )

    n_rows = len(row_layouts)
    # Unguarded, plt.subplots(0, ...) aborts --plot-cached before any table is
    # written, making finished runs look like they have no results.
    if n_rows == 0:
        warnings.warn(
            "Skipping core bar chart: none of "
            f"{sorted(available)} belongs to a plotted category"
        )
        return None
    # at least 7 task columns, after a slightly wider marginal mean-rank column
    max_tasks = max([7] + [len(row) for row in row_layouts])
    max_cols = max_tasks + 1
    marginal_width_ratio = 0.95
    with sns.axes_style("white"):
        fig, axes = plt.subplots(
            n_rows,
            max_cols,
            figsize=((marginal_width_ratio + max_tasks) * 3.0, n_rows * 3.0),
            squeeze=False,
            # every subplot puts its bars on the same model slots: a missing
            # model shows as an aligned empty slot
            sharex=True,
            gridspec_kw={
                "wspace": 0.3,
                "hspace": 0.55,  # the info badge clear of the next row's title
                "width_ratios": [marginal_width_ratio] + [1.0] * max_tasks,
            },
        )

    grid: list[list[_style.GridSpec]] = []
    for row_tasks in row_layouts:
        rank_stats = compute_row_rank_stats(
            df, row_tasks=row_tasks, model_order=model_order, by_dataset=False
        )
        row_specs: list[_style.GridSpec] = [
            _style.MarginalRankSpec(rank_stats=rank_stats)
        ]
        for task_name in row_tasks:
            task_df = df[df["task_name"] == task_name]
            agg = (
                task_df.groupby("model_name")["metric_value"]
                .agg(["mean", "sem"])
                .reindex(model_order)
            )
            # one dataset per task: the frame is reduced to the default datasets
            dataset_name = str(task_df["dataset_name"].iloc[0])
            row_specs.append(
                _style.SubplotSpec(
                    title=_constants.task_display_name(task_name),
                    agg=agg,
                    dataset_name=dataset_name,
                    metric_key=task_to_metric.get(task_name, ""),
                    split_kind=split_map.get((task_name, dataset_name)),
                    n_examples=n_examples_map.get((task_name, dataset_name)),
                )
            )
        row_specs.extend([None] * (max_cols - len(row_specs)))
        grid.append(row_specs)

    _style.render_bars_grid(
        axes, grid, model_order, color_dict, _style.BarStyle(), model_labels
    )
    handles, labels = _style.build_grouped_legend_two_col(
        color_dict, model_order, model_labels=model_labels, fm_eval_mode=fm_eval_mode
    )
    _tight_layout(fig)

    # A faint tile behind the marginal column, its axes made transparent, from
    # just above row 0's title (16 pt pad + 14 pt font) to below the last row.
    for row_idx in range(n_rows):
        axes[row_idx, 0].set_facecolor("none")
    first_pos = axes[0, 0].get_position()
    last_pos = axes[-1, 0].get_position()
    pad_left, pad_right, pad_y_bot = 0.02, 0.005, 0.015
    pad_y_top = (16 + 14 + 4) / 72.0 / fig.get_figheight()
    fig.add_artist(
        mpatches.Rectangle(
            (first_pos.x0 - pad_left, last_pos.y0 - pad_y_bot),
            (first_pos.x1 - first_pos.x0) + pad_left + pad_right,
            (first_pos.y1 - last_pos.y0) + pad_y_bot + pad_y_top,
            facecolor="#ededed",
            edgecolor="none",
            zorder=-10,
            transform=fig.transFigure,
        )
    )

    # One category label per row, left of the marginal column, on lines of at
    # most 16 characters ("Audition &" / "language")
    for row_idx, cat in enumerate(row_categories):
        label = "\n".join(textwrap.wrap(cat, width=16))
        _style.draw_left_margin_label(
            fig,
            axes,
            label=label,
            first_row=row_idx,
            last_row=row_idx,
            color="black",
            fontsize=13,
            # each extra line widens the rotated label towards the tick labels
            x_offset=0.025 + 0.01 * label.count("\n"),
        )

    # The legend goes in the empty trailing cells of the last 3 rows, or of the
    # last 2 rows when a full row reaches into them (e.g. iEEG's 10 Motor
    # tasks), else, or when it does not fit them, below the grid.
    legend_box = next(
        (
            (top, left, -1, -1)
            for top, left in ((-3, -3), (-2, -4))
            if n_rows >= -top and _legend_region_is_empty(grid, top, -1, left, -1)
        ),
        None,
    )
    if legend_box is not None:
        legend = _legend_in_cells(
            fig,
            axes,
            legend_box,
            handles,
            labels,
            ncol=2,
            fontsize=16,
            borderpad=0.6,
            handlelength=1.4,
            handler_map=_style.NUMBERED_LEGEND_HANDLER_MAP,
        )
        if not _legend_fits_cells(fig, axes, legend_box, legend):
            legend.remove()
            legend_box = None
    if legend_box is None:
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, axes[-1, 0].get_position().y0 - 0.02),
            ncol=2,
            fontsize=16,
            frameon=True,
            edgecolor="#cccccc",
            handler_map=_style.NUMBERED_LEGEND_HANDLER_MAP,
        )
    _style.bold_legend_titles(legend)
    return _style.save_figure(fig, output_dir, "core_bar_chart")


# ---------------------------------------------------------------------------
# Extended bar chart (multi-dataset paradigms)
# ---------------------------------------------------------------------------


def _wrap_dataset_name(name: str) -> str:
    """A line break after the year of a name longer than 13 characters
    (``"Castillos2023\\nBurstCvep100"``)."""
    if len(name) <= 13:
        return name
    m = re.search(r"(\d{4})", name)
    if m:
        pos = m.end()
        return name[:pos] + "\n" + name[pos:]
    return name


def _ordered_multi_tasks(multi_tasks: list[str]) -> list[str]:
    """*multi_tasks* in category order, uncategorized last."""
    ordered = [
        t
        for cat_tasks in _constants.TASK_CATEGORIES.values()
        for t in cat_tasks
        if t in multi_tasks
    ]
    return ordered + [t for t in multi_tasks if t not in ordered]


def _build_full_row_entries(
    df: pd.DataFrame,
    ordered_tasks: list[str],
    default_studies: dict[str, str],
    max_cols: int,
) -> tuple[list[tuple[str, list[str]]], list[tuple[str, int, int]]]:
    """``(task, datasets)`` rows of at most *max_cols* datasets, the default dataset
    first, and each task's ``(task, first_row, last_row)``."""
    row_entries: list[tuple[str, list[str]]] = []
    task_row_spans: list[tuple[str, int, int]] = []

    for task in ordered_tasks:
        task_df = df[df["task_name"] == task]
        datasets = sorted(task_df["dataset_name"].unique())
        core = default_studies.get(task, "")
        if core in datasets:
            datasets.remove(core)
            datasets.insert(0, core)

        first_row = len(row_entries)
        for chunk_start in range(0, len(datasets), max_cols):
            chunk = datasets[chunk_start : chunk_start + max_cols]
            row_entries.append((task, chunk))
        last_row = len(row_entries) - 1
        task_row_spans.append((task, first_row, last_row))
    return row_entries, task_row_spans


# the letter-format grid: a marginal mean-rank column + up to 9 dataset columns
_FULL_MAX_COLS = 10
_FULL_PAGE_SIZE = (8.0, 10.5)
_FULL_ROW_HEIGHT = (
    1.3  # inches: the Extended benchmark fills the page, a subset keeps square cells
)
_FULL_STYLE = _style.BarStyle(
    title_fontsize=4,  # long dataset prefixes (MartinezCagigal2024) cannot wrap further
    title_pad=2,
    tick_labelsize=5,
    compact=True,
)


@_with_font_overrides
def plot_full_bar_chart(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path | None:
    """Per-dataset bar chart for the Extended benchmark variant, on a US-Letter page.

    Each row belongs to one task (wrapping onto extra rows past 9 datasets),
    each column to one of its datasets, the default one first and in bold, after a
    marginal mean-rank column.  The legend sits in the empty trailing cells.
    """
    multi_tasks = multi_dataset_tasks(df)
    if not multi_tasks:
        return None

    ordered_tasks = _ordered_multi_tasks(multi_tasks)
    default_studies = default_study_names()
    task_to_metric = df.groupby("task_name")["metric_name"].first().to_dict()

    display_models = (
        df[df["task_name"].isin(ordered_tasks)]["model_name"].unique().tolist()
    )
    model_order = _style.order_models_with_baselines_first(display_models)
    color_dict = _style.build_color_dict(model_order)

    max_datasets_per_row = _FULL_MAX_COLS - 1
    marginal_width_ratio = 0.85
    row_entries, task_row_spans = _build_full_row_entries(
        df, ordered_tasks, default_studies, max_datasets_per_row
    )
    n_rows = len(row_entries)
    # the marginal panel only on the first row of each task
    first_row_to_task = {first: task for task, first, _ in task_row_spans}

    handles, labels = _style.build_grouped_legend(color_dict, model_order)
    with sns.axes_style("white"):
        fig, axes = plt.subplots(
            n_rows,
            _FULL_MAX_COLS,
            figsize=(
                _FULL_PAGE_SIZE[0],
                min(_FULL_PAGE_SIZE[1], n_rows * _FULL_ROW_HEIGHT),
            ),
            squeeze=False,
            gridspec_kw={
                "wspace": 0.20,
                "hspace": 0.55,
                "width_ratios": [marginal_width_ratio] + [1.0] * max_datasets_per_row,
            },
        )

    grid: list[list[_style.GridSpec]] = []
    for row_idx, (task, datasets) in enumerate(row_entries):
        task_df = df[df["task_name"] == task]
        core = default_studies.get(task, "")
        row_specs: list[_style.GridSpec] = [None]
        if first_row_to_task.get(row_idx) == task:
            rank_stats = compute_row_rank_stats(
                df, row_tasks=[task], model_order=model_order, by_dataset=True
            )
            # the task is named in the row label
            row_specs = [
                _style.MarginalRankSpec(rank_stats=rank_stats, subtitle="over datasets")
            ]
        for ds_name in datasets:
            sub_df = task_df[task_df["dataset_name"] == ds_name]
            agg = (
                sub_df.groupby("model_name")["metric_value"]
                .agg(["mean", "sem"])
                .reindex(model_order)
            )
            row_specs.append(
                _style.SubplotSpec(
                    title=_wrap_dataset_name(ds_name),
                    agg=agg,
                    dataset_name=ds_name,
                    metric_key=task_to_metric.get(task, ""),
                    title_weight="bold" if ds_name == core else "normal",
                )
            )
        row_specs.extend([None] * (_FULL_MAX_COLS - len(row_specs)))
        grid.append(row_specs)

    _style.render_bars_grid(axes, grid, model_order, color_dict, _FULL_STYLE)
    # the marginal panels share one rank scale: its Best / Worst labels on row 0 only
    for row_idx in range(1, n_rows):
        if axes[row_idx, 0].get_visible():
            axes[row_idx, 0].set_yticklabels([])
    _tight_layout(fig, pad=0.2, rect=(0.04, 0.0, 1.0, 1.0))

    for task, first_row, last_row in task_row_spans:
        cat = _constants.task_to_category().get(task, "")
        _style.draw_left_margin_label(
            fig,
            axes,
            label=_constants.task_display_name(task),
            first_row=first_row,
            last_row=last_row,
            color=_constants.CATEGORY_COLORS.get(cat, "#555555"),
            fontsize=5,
            x_offset=0.018,
        )

    # the empty trailing cells (columns 5-9 of the last 4 rows), clamped to the
    # grid, else below it
    box = (max(-n_rows, -4), -5, -1, -1)
    legend_kwargs: dict[str, tp.Any] = dict(
        ncol=3, fontsize=7, borderpad=0.8, handlelength=1.2
    )
    if _legend_region_is_empty(grid, box[0], box[2], box[1], box[3]):
        legend = _legend_in_cells(fig, axes, box, handles, labels, **legend_kwargs)
    else:
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, axes[-1, 0].get_position().y0 - 0.01),
            bbox_transform=fig.transFigure,
            frameon=True,
            edgecolor="#cccccc",
            fancybox=False,
            columnspacing=1.2,
            handletextpad=0.4,
            **legend_kwargs,
        )
    _style.bold_legend_titles(legend)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "full_bar_chart_letter.png"
    fig.savefig(
        output_dir / "full_bar_chart_letter.pdf", bbox_inches="tight", pad_inches=0.2
    )
    fig.savefig(png_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return png_path
