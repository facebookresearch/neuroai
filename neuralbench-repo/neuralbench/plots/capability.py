# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Capability leaderboard: each model's clean score and one subscore per
degradation sweep, in the layout and look of the category leaderboard."""

import typing as tp
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neuralbench.plots import category_summary as cs
from neuralbench.plots import tables
from neuralbench.plots._constants import MODEL_DISPLAY_NAMES
from neuralbench.plots._style import save_figure

Subscore = tp.Literal["auc", "degraded", "worst", "levels"]
CLEAN_LABEL = "Clean"
AXIS_TITLES = {
    "train_qty": "Few-shot",
    "snr": "Noise",
    "channels": "Sparsity",
    "spatial": "Sparsity",  # fMRI
}
_COLUMNS = (CLEAN_LABEL, *dict.fromkeys(AXIS_TITLES.values()))
_SUBSCORE_NOTES = {
    "auc": "area under the curve over the rescaled (log) levels",
    "degraded": "mean over the degraded levels",
    "worst": "score at the most degraded level",
    "levels": "mean over the table levels of each sweep",
}
_ITEM = ["task", "dataset", "space"]
_CURVE = ["axis", *_ITEM, "model_name"]
# its least-degraded level is the clean run itself
_CLEAN_AXIS = "train_qty"
#: the two levels of each sweep that the results table averages (the ``levels``
#: subscore): its most degraded level and a middle one
TABLE_LEVELS: dict[str, tuple[float, float]] = {
    "train_qty": (0.01, 0.1),
    "snr": (-18.0, -6.0),
    "channels": (2.0, 8.0),
    "spatial": (2**-8, 2**-4),  # fMRI
}
#: other table levels of a device
DEVICE_TABLE_LEVELS: dict[str, dict[str, tuple[float, float]]] = {
    # fNIRS Lite: 1% leaves 1 to 5 training examples on 3 of its 4 tasks
    "fnirs": {"train_qty": (0.03, 0.1)},
}


def _axis_levels(spec: dict[str, tp.Any]) -> set[float]:
    return {float(x) for x in spec[spec["x"]]}


def table_levels(axis: str, device: str | None = None) -> set[float]:
    """The levels of *axis* that the ``levels`` subscore averages on *device*: empty
    for an axis that the results table does not show."""
    default = TABLE_LEVELS.get(axis, ())
    return {
        float(x) for x in DEVICE_TABLE_LEVELS.get(device or "", {}).get(axis, default)
    }


def _curve_subscore(
    n: np.ndarray, w: np.ndarray, x: np.ndarray, subscore: Subscore, table: set[float]
) -> float:
    if subscore == "levels":
        return float(n[np.isin(x, list(table))].mean())
    if subscore == "auc":
        return float(np.trapezoid(n, w))
    if subscore == "degraded":
        return float(n[:-1].mean())
    return float(n[0])


def _complete_curves(
    per_seed: pd.DataFrame,
    specs: dict[str, dict[str, tp.Any]],
    subscore: Subscore | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    """The finite rows of *per_seed* whose per-seed curve has every level of its
    axis, with a display ``model_name``, suffixed with the config variant where a
    model ran several on one task and dataset. For the ``levels`` subscore, the
    curves need only their axis's table levels (:func:`table_levels` on *device*)
    and least-degraded level, and axes without table levels are left out."""
    finite = per_seed[np.isfinite(per_seed["norm_score"])]
    named = tables._disambiguate_model_variants(
        finite.assign(
            model_name=finite["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m)),
            task_name=finite["task"],
            dataset_name=finite["dataset"],
            model_variant=finite["variant"],
        )
    )

    def kept(axis: str, levels: set[float]) -> bool:
        axis_levels = _axis_levels(specs[axis])
        if subscore != "levels":
            return levels == axis_levels
        table = table_levels(axis, device)
        return bool(table) and table | {max(axis_levels)} <= levels

    groups = named.groupby([*_CURVE, "seed"], dropna=False)
    complete = [g for key, g in groups if kept(str(key[0]), set(g["x"].astype(float)))]
    return pd.concat(complete) if complete else named.iloc[:0]


def _curve_scores(
    levels: pd.DataFrame,
    keys: list[str],
    specs: dict[str, dict[str, tp.Any]],
    subscore: Subscore,
    device: str | None = None,
) -> pd.DataFrame:
    """``anchor`` (the least-degraded level) and *subscore* of each curve of
    *levels*, one per *keys* (``axis`` first), on its scores clipped to
    ``[0, 1]`` and its levels rescaled to ``[0, 1]``."""
    rows = []
    for key, g in levels.groupby(keys, dropna=False):
        spec = specs[str(key[0])]
        g = g.sort_values("x")
        x = g["x"].to_numpy(float)
        xs = np.log(x) if spec.get("log_x") else x
        n = g["norm_score"].clip(0.0, 1.0).to_numpy(float)
        w = (xs - xs[0]) / (xs[-1] - xs[0])
        score = _curve_subscore(n, w, x, subscore, table_levels(str(key[0]), device))
        rows.append((*key, n[-1], score))
    return pd.DataFrame(rows, columns=[*keys, "anchor", "subscore"])


def compute_capability_scores(
    per_seed: pd.DataFrame,
    specs: dict[str, dict[str, tp.Any]],
    subscore: Subscore = "auc",
    device: str | None = None,
) -> pd.DataFrame:
    """Per-model clean score and one *subscore* per sweep axis.

    Parameters
    ----------
    per_seed
        One unclipped ``norm_score`` (0 = Dummy, 1 = perfect) per ``axis``, item
        (``task``, ``dataset``, ``space``), ``model``, ``variant``, ``seed`` and
        level ``x``.
    specs
        Axis fragments (``defaults/sweep/<axis>.yaml``), in column order; a
        per-seed curve missing one of its axis's levels is skipped (for
        ``levels``, one missing a table level or the least-degraded level).
    subscore
        ``auc``, ``degraded`` or ``worst`` of each curve, over its levels
        rescaled to ``[0, 1]`` (in log x for ``log_x`` axes), or ``levels``, the
        mean of its scores at the axis's :func:`table_levels`.  ``Clean`` is the
        least-degraded level of ``train_qty``, else of the first axis.
    device
        The device, whose :data:`DEVICE_TABLE_LEVELS` ``levels`` uses.

    Returns
    -------
    DataFrame
        :func:`~neuralbench.plots.category_summary.compute_category_scores`'s
        layout and weighting: rows ``(model_name, category)``, columns ``mean``
        (of the seed-averaged curves, clipped after averaging), ``std`` (over
        seeds), ``n_tasks`` and ``n_tasks_total``, plus ``anchor``, the mean
        least-degraded level of the same curves.
    """
    complete = _complete_curves(per_seed, specs, subscore, device)
    if complete.empty:
        return pd.DataFrame(columns=["mean", "std", "n_tasks", "n_tasks_total", "anchor"])
    seeds = _curve_scores(complete, [*_CURVE, "seed"], specs, subscore, device)
    levels = complete.groupby([*_CURVE, "x"], dropna=False, as_index=False).agg(
        norm_score=("norm_score", "mean")
    )
    point = _curve_scores(levels, _CURVE, specs, subscore, device)
    present = set(point["axis"])
    first = (
        _CLEAN_AXIS if _CLEAN_AXIS in present else next(a for a in specs if a in present)
    )

    def categorised(scores: pd.DataFrame) -> pd.DataFrame:
        clean = scores[scores["axis"] == first].assign(
            category=CLEAN_LABEL, score=lambda d: d["anchor"]
        )
        swept = scores.assign(
            category=scores["axis"].map(lambda a: AXIS_TITLES.get(a, a)),
            score=scores["subscore"],
        )
        return pd.concat([clean, swept], ignore_index=True)

    keys = ["model_name", "category"]
    per_dataset = categorised(point).groupby([*keys, "task", "dataset"])
    per_task = per_dataset[["score", "anchor"]].mean().groupby([*keys, "task"]).mean()
    summary = per_task.groupby(keys).mean().rename(columns={"score": "mean"})
    summary["std"] = (
        categorised(seeds)
        .groupby([*keys, "task", "seed"], dropna=False)
        .score.mean()
        .groupby([*keys, "seed"], dropna=False)
        .mean()
        .groupby(keys)
        .std()
    )
    summary["n_tasks"] = per_task.groupby(keys).size()
    totals = per_task.reset_index().groupby("category")["task"].nunique()
    summary["n_tasks_total"] = summary.index.get_level_values("category").map(
        totals.to_dict()
    )
    return summary[["mean", "std", "n_tasks", "n_tasks_total", "anchor"]]


def _note(subscore: Subscore, *, runner_up: bool) -> str:
    podium = "Bold / underlined: best / second-best" if runner_up else "Bold: best"
    return (
        "Normalized scores (0 = Dummy, 100 = the metric's perfect score), mean ± std "
        f"over seeds. Subscores: {_SUBSCORE_NOTES[subscore]}. {podium} complete cell "
        "per column (none where most cells are †). †: covers only part of the "
        f"sweep's tasks (n_tasks in capability_scores_{subscore}.csv)."
    )


def save_capability_leaderboard(
    summary: pd.DataFrame, output_dir: str | Path, subscore: Subscore
) -> None:
    """Write ``capability_scores_{subscore}.csv`` and the
    ``capability_leaderboard_{subscore}`` ``.md`` / ``.tex`` / ``.html`` tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / f"capability_scores_{subscore}.csv")
    board = cs._display_leaderboard(summary, _COLUMNS, sort_by=CLEAN_LABEL)
    note, note_podium = (_note(subscore, runner_up=r) for r in (False, True))
    stem = out_dir / f"capability_leaderboard_{subscore}"
    stem.with_suffix(".md").write_text(cs.leaderboard_markdown(board, note), "utf8")
    stem.with_suffix(".tex").write_text(cs.leaderboard_latex(board, note_podium), "utf8")
    stem.with_suffix(".html").write_text(cs.leaderboard_html(board, note_podium), "utf8")


def plot_capability_dotplot(
    summary: pd.DataFrame, output_dir: str | Path, subscore: Subscore
) -> plt.Figure:  # type: ignore[name-defined]
    """Clean score and subscores as dots, one panel each, models by clean score.

    All panels share one x-range.  Each subscore dot carries a band back to the
    least-degraded level of its sweep over the same tasks, so the band is the
    model's loss under degradation.
    """
    board = cs._display_leaderboard(summary, _COLUMNS, sort_by=CLEAN_LABEL)
    if board.mean.empty:
        return cs._empty_fig("Skipping capability dot plot: no models besides Dummy")
    models, cols = list(board.mean.index), list(board.mean.columns)
    anchors = summary["anchor"].unstack("category").reindex(index=models, columns=cols)
    anchor = cs._SCALE * anchors.to_numpy(dtype=float)
    hi = cs._SCALE * (board.mean + board.std.fillna(0.0)).to_numpy(dtype=float)
    xmax = max(10.0, float(np.ceil(1.04 * np.nanmax(np.fmax(hi, anchor)) / 10.0) * 10.0))
    height = cs._panel_height(len(models))
    fig = plt.figure(figsize=(1.4 + 1.3 * len(cols), height))
    axes = cs._panel_axes(fig, cols, global_ratio=1.0)
    for j, (ax, col) in enumerate(zip(axes, cols, strict=True)):
        mean = cs._SCALE * board.mean[col].to_numpy(dtype=float)
        std = cs._SCALE * board.std[col].fillna(0.0).to_numpy(dtype=float)
        if col != CLEAN_LABEL:
            for r in np.flatnonzero(~np.isnan(anchor[:, j]) & ~np.isnan(mean)):
                ax.plot([anchor[r, j], mean[r]], [r, r], color=cs._GRID, lw=3.0, zorder=1)
                ax.plot(
                    anchor[r, j], r, ls="", marker="|", ms=6, color=cs._GREY, zorder=1
                )
        cs._draw_marks(
            ax,
            models,
            mean,
            mean - std,
            mean + std,
            board.partial[col],
            cs._SEED_STD_STYLE,
        )
        ax.set_xlim(-0.05 * xmax, 1.03 * xmax)
        cs._style_panel(ax, col, n_rows=len(models), ticks=(0.0, xmax), excluded=set())
    cs._finish_panels(
        fig,
        axes,
        models,
        height=height,
        footnote=f"Normalized score (0 = Dummy, 100 = perfect); {_SUBSCORE_NOTES[subscore]}",
        encodings=[
            cs._partial_handle("Covers part of the sweep's tasks"),
            cs._line_handle("±1 std over seeds", **cs._SEED_STD_STYLE),
            cs._line_handle("Least-degraded level", ls="", marker="|", ms=6),
        ],
    )
    save_figure(fig, Path(output_dir), f"capability_dotplot_{subscore}")
    return fig
