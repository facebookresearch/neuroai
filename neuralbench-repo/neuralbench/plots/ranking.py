# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-task and per-(task, dataset) model ranks."""

import warnings

import pandas as pd

from neuralbench.plots._constants import METRIC_HIGHER_IS_BETTER, task_display_name
from neuralbench.plots._style import with_year


def compute_task_ranks(df: pd.DataFrame, by_dataset: bool = False) -> pd.DataFrame:
    """Rank models per task, or per ``(task, dataset)`` with *by_dataset* (1 =
    best, ties sharing the lowest rank), on their mean metric value, in the
    direction of the task's metric (:data:`METRIC_HIGHER_IS_BETTER`)."""
    keys = ["task_name", "dataset_name"] if by_dataset else ["task_name"]
    agg = df.groupby([*keys, "model_name"]).metric_value.mean().reset_index()
    metric_per_task = df.groupby("task_name")["metric_name"].first()
    wide = agg.pivot(
        index=keys if by_dataset else "task_name",
        columns="model_name",
        values="metric_value",
    )
    ranks = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=float)
    for idx in wide.index:
        task = idx[0] if by_dataset else idx
        higher = METRIC_HIGHER_IS_BETTER.get(metric_per_task.get(task, ""), True)
        ranks.loc[idx] = wide.loc[idx].rank(method="min", ascending=not higher)
    return ranks


def _prepare_rank_data(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-task ranks and return a long-form DataFrame with display names."""
    rank_wide = compute_task_ranks(df)
    long_df = rank_wide.reset_index().melt(
        id_vars="task_name",
        var_name="model_name",
        value_name="rank",
    )
    long_df["task_name"] = long_df["task_name"].map(task_display_name)
    long_df["model_name"] = long_df["model_name"].map(with_year)
    return long_df


def compute_row_rank_stats(
    df: pd.DataFrame,
    row_tasks: list[str],
    model_order: list[str],
    *,
    by_dataset: bool = False,
) -> pd.DataFrame:
    """Per-model mean + SEM of rank across the cells of a figure row.

    Used by the per-row marginal "mean rank" bar plot in the core and
    full bar-chart grids.  Ranks are computed only over the supplied
    *row_tasks* so each marginal exactly summarizes the bars shown on
    its row.  Set *by_dataset* to ``True`` for the full-benchmark chart,
    where each subplot is one ``(task, dataset)`` cell -- the per-cell
    ranks are then averaged across all cells in the row's task(s).

    Each per-cell rank is rescaled by the number of models ranked in that cell,
    ``(rank - 1) / (N - 1)``, giving a value in ``[0, 1]`` (``0`` for the best
    model, as for a model ranked alone, ``1`` for the worst), comparable across
    rows whose cells rank different numbers of models.

    Returns a DataFrame indexed by *model_order* with columns:

    ``mean``
        Per-model mean of the normalized per-cell ranks.
    ``sem``
        Per-model standard error of the same.  ``NaN`` when fewer than
        two non-NaN ranks contribute (a single-cell row, or a model
        with only one valid rank).
    ``n_cells``
        Number of cells the model was ranked on.
    ``n_cells_total``
        Number of cells in the row that ranked at least one model.  A model
        with ``0 < n_cells < n_cells_total`` has a mean over an easier or
        harder cell subset than its neighbors; a warning flags it.

    Models absent from the supplied *df* yield ``NaN`` and are silently
    skipped by the renderer.
    """
    sub = df[df["task_name"].isin(row_tasks)]
    out = pd.DataFrame(
        index=list(model_order),
        columns=["mean", "sem", "n_cells", "n_cells_total"],
        dtype=float,
    )
    if sub.empty:
        return out
    ranks = compute_task_ranks(sub, by_dataset)
    out["n_cells"] = ranks.notna().sum(axis=0).reindex(out.index).fillna(0)
    out["n_cells_total"] = ranks.notna().any(axis=1).sum()
    partial = out.index[(out["n_cells"] > 0) & (out["n_cells"] < out["n_cells_total"])]
    if len(partial):
        warnings.warn(
            f"Mean rank over {row_tasks} covers only some of its "
            f"{int(out['n_cells_total'].iloc[0])} cells for {sorted(partial)}"
        )
    n_per_cell = ranks.notna().sum(axis=1)
    ranks = (ranks - 1.0).div((n_per_cell - 1).clip(lower=1), axis=0)
    out["mean"] = ranks.mean(axis=0).reindex(out.index)
    out["sem"] = ranks.sem(axis=0).reindex(out.index)
    return out
