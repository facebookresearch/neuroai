# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Table generation and data aggregation helpers for benchmark results."""

import typing as tp
import warnings
from pathlib import Path

import pandas as pd

from neuralbench.plots._constants import (
    FM_DISPLAY,
    MODEL_DISPLAY_NAMES,
    AdaptationMode,
)
from neuralbench.plots.ranking import compute_task_ranks
from neuralbench.registry import (
    FOLD_SEED_OFFSET,
    SKLEARN_BASELINE_MODELS,
    TASK_FOLDS,
    feature_based_baselines,
)

# Synthetic ``brain_model_name`` assigned to the task-appropriate sklearn row
# after collapsing; resolves to ``"Handcrafted"`` via ``MODEL_DISPLAY_NAMES``.
_FEATURE_BASED_LABEL = "feature_based"

# the only models run with more than one adaptation strategy
_FM_DISPLAY_SET: frozenset[str] = frozenset(FM_DISPLAY)

# Metrics logged as a fraction but reported (and given a perfect score in
# :data:`neuralbench.plots._constants.METRIC_PERFECT_SCORE`) as a percentage.
SCALE_TO_PERCENT: frozenset[str] = frozenset(
    {"test/bal_acc", "test/full/bal_acc", "test/full_retrieval/top5_acc_subject-agg"}
)

# ---------------------------------------------------------------------------
# Result aggregation
# ---------------------------------------------------------------------------


def _collapse_feature_based_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each task's own sklearn pipelines (:func:`feature_based_baselines`),
    relabelled :data:`_FEATURE_BASED_LABEL` ("Handcrafted"), and drop the other
    sklearn rows; every other row passes through."""
    is_sklearn = df["brain_model_name"].isin(SKLEARN_BASELINE_MODELS)
    if not is_sklearn.any():
        return df
    devices = df["device"] if "device" in df.columns else [None] * len(df)
    is_preferred = pd.Series(
        [
            not pd.isna(task)
            and name in feature_based_baselines(task, None if pd.isna(device) else device)
            for name, task, device in zip(
                df["brain_model_name"], df["task_name"], devices, strict=True
            )
        ],
        index=df.index,
    )
    # Keep rows that are either non-sklearn OR a task-preferred sklearn pipeline.
    keep = (~is_sklearn) | is_preferred
    out = df.loc[keep].copy()
    out.loc[out["brain_model_name"].isin(SKLEARN_BASELINE_MODELS), "brain_model_name"] = (
        _FEATURE_BASED_LABEL
    )
    return out


def _disambiguate_model_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Suffix ``model_name`` with the config variant when one is needed.

    Distinct configs that share a ``brain_model_name`` (e.g. multiple downstream
    wrappers, probe layers, checkpoints, or model hyperparameters on the same
    backbone) would otherwise collapse into a single ``model_name`` and be
    averaged together as if they were seeds.  For each model that carries more
    than one ``model_variant`` within a single (task, dataset) cell, the suffix
    lists only the ``key=value`` components that actually differ across its
    variants -- so labels stay minimal (shared components, including the opaque
    ``cfg`` hash, are dropped).  A model with one config per cell keeps its
    clean display name, even when that config differs between cells (e.g. the
    task-appropriate sklearn pipeline behind "Handcrafted").
    """
    if "model_variant" not in df.columns:
        return df
    variant = df["model_variant"].fillna("")

    def _components(tag: str) -> set[str]:
        return {part for part in tag.split(";") if part}

    key = [c for c in ("model_name", "task_name", "dataset_name") if c in df.columns]
    n_per_cell = variant.groupby([df[c] for c in key], dropna=False).transform("nunique")
    labels = df["model_name"].copy()
    for base, idx in df.groupby("model_name").groups.items():
        if n_per_cell.loc[idx].max() <= 1:
            continue
        tags = variant.loc[idx]
        shared = set.intersection(*(_components(t) for t in tags))
        for i in idx:
            distinguishing = sorted(_components(variant.loc[i]) - shared)
            if distinguishing:
                labels.loc[i] = f"{base} [{';'.join(distinguishing)}]"
    df["model_name"] = labels
    return df


def _check_no_collisions(df: pd.DataFrame) -> None:
    """Fail loudly if distinct experiments share one ``(model, ..., seed)`` cell.

    Aggregation averages ``metric_value`` over seeds per
    ``(model_name, task, dataset, metric)``; two rows that match on those *and*
    ``seed`` are not seed replicates but distinct configs collapsing into one
    cell, which would silently corrupt the reported mean/std.  After
    :func:`_disambiguate_model_variants` this should only trigger for a config
    axis not captured by ``brain_model_name`` / ``model_variant`` (e.g. a grid
    sweep field) or a genuine duplicate.
    """
    key = [
        c
        for c in (
            "model_name",
            "task_name",
            "dataset_name",
            "metric_name",
            "seed",
            "fold",
        )
        if c in df.columns
    ]
    dup = df.duplicated(subset=key, keep=False)
    if not dup.any():
        return
    cols = key + (["model_variant"] if "model_variant" in df.columns else [])
    offenders = df.loc[dup, cols].sort_values(key)
    raise ValueError(
        "Distinct experiments collapse into the same aggregation cell "
        f"(grouping key {key}); their results would be silently averaged.\n"
        "This happens when configs differ in an axis not reflected in "
        "brain_model_name or model_variant (e.g. a grid field). Give them "
        "distinct brain_model_name values or extend the model_variant "
        "signature in aggregator._experiment_variant.\n"
        f"Colliding rows:\n{offenders.to_string(index=False)}"
    )


def eval_mode_suffix(eval_mode: str) -> str:
    """Display-name suffix for an ``eval_mode`` tag
    (``"lplora-r8_no-agg_attentive"`` -> ``" (AP-LoRA r8)"``).

    Unknown tags get no suffix.
    """
    parts = AdaptationMode.parse(eval_mode).display_parts(abbreviated=True)
    if parts is None:
        return ""
    return f" ({' '.join(p for p in parts if p)})"


def _result_is_foundation(row: dict[str, tp.Any]) -> bool:
    """True when *row* belongs to a foundation model (by display name)."""
    name = row.get("brain_model_name")
    if not isinstance(name, str):
        return False
    return MODEL_DISPLAY_NAMES.get(name, name) in _FM_DISPLAY_SET


def foundation_eval_modes(results: list[dict[str, tp.Any]]) -> list[str]:
    """Distinct adaptation strategies among FM results, in canonical order."""
    modes = {
        str(row.get("eval_mode") or "ft") for row in results if _result_is_foundation(row)
    }
    return sorted(modes, key=lambda m: AdaptationMode.parse(m).sort_key)


def filter_results_for_eval_mode(
    results: list[dict[str, tp.Any]], eval_mode: str
) -> list[dict[str, tp.Any]]:
    """Keep FM rows at *eval_mode* plus every non-FM row, as a shared reference."""
    return [
        row
        for row in results
        if not _result_is_foundation(row)
        or str(row.get("eval_mode") or "ft") == eval_mode
    ]


def merge_task_folds(results: list[dict[str, tp.Any]]) -> list[dict[str, tp.Any]]:
    """The results of a task's extra folds (:data:`~neuralbench.registry.TASK_FOLDS`) as
    extra seeds of the task (seed offset by ``FOLD_SEED_OFFSET`` per fold), so that the
    task's score is the mean over its folds and seeds."""
    offsets: dict[str, tuple[str, int]] = {}
    for folds in TASK_FOLDS.values():
        for fold, task in folds.items():
            n = sum(1 for t, _ in offsets.values() if t == task)
            offsets[fold] = (task, FOLD_SEED_OFFSET * (n + 1))
    out = []
    for result in results:
        if result.get("task_name") in offsets:
            task, offset = offsets[result["task_name"]]
            result = {**result, "task_name": task, "seed": result["seed"] + offset}
        out.append(result)
    return out


def build_results_df(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    *,
    suffix_eval_mode: bool = True,
    task_metrics: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Transform raw experiment dicts into a plot-ready DataFrame.

    With ``suffix_eval_mode`` and several FM strategies present, foundation-model
    names carry their strategy (``"REVE (LoRA r32)"``) so each stays a distinct
    entry; pass ``False`` for frames already holding a single strategy.
    ``base_model_name`` always holds the unsuffixed display name.
    ``task_metrics`` replaces the loss's headline metric for the tasks it names.
    The extra folds of a task count as its seeds (:func:`merge_task_folds`).
    """
    df = pd.DataFrame(merge_task_folds(results))
    df = _collapse_feature_based_baselines(df)
    df["model_name"] = df["brain_model_name"].map(
        lambda name: MODEL_DISPLAY_NAMES.get(name, name)
    )
    # the plain display name, kept so consumers need not parse it back out
    df["base_model_name"] = df["model_name"]
    # cached results predating eval_mode are all finetunes
    if "eval_mode" not in df.columns:
        df["eval_mode"] = "ft"
    else:
        df["eval_mode"] = df["eval_mode"].fillna("ft")
    is_fm = df["base_model_name"].isin(_FM_DISPLAY_SET)
    # only FMs are swept over strategies, so only their tags decide suffixing
    if suffix_eval_mode and df.loc[is_fm, "eval_mode"].nunique() > 1:
        df.loc[is_fm, "model_name"] = df.loc[is_fm, "model_name"] + df.loc[
            is_fm, "eval_mode"
        ].map(eval_mode_suffix).fillna("")
    if "space_name" in df.columns:
        # a space tells runs apart only where one model/task/dataset has several
        key = [c for c in ("model_name", "task_name", "dataset_name") if c in df.columns]
        swept = df.groupby(key, dropna=False)["space_name"].transform("nunique") > 1
        variant = df.get("model_variant", pd.Series("", index=df.index)).fillna("")
        # astype(str): an all-None column (no spaces at all) is object dtype,
        # which pandas >= 3 refuses to add to str even on an empty selection
        df.loc[swept, "model_variant"] = (
            variant[swept].astype(str)
            + ";space="
            + df.loc[swept, "space_name"].astype(str)
        )
    df = _disambiguate_model_variants(df)
    df["loss_name"] = df.loss.apply(pd.Series).name
    df["metric_name"] = df.loss_name.map(loss_to_metric_mapping)
    unmapped = df.loc[df["metric_name"].isna(), "loss_name"].unique().tolist()
    if unmapped:
        raise KeyError(
            "No headline metric configured in loss_to_metric_mapping for "
            f"loss name(s) {unmapped}.  Add an entry to "
            "neuralbench.aggregator.BenchmarkAggregator.loss_to_metric_mapping."
        )
    if task_metrics:
        df["metric_name"] = df.task_name.map(task_metrics).fillna(df["metric_name"])
    df["metric_value"] = df.apply(lambda x: x[x["metric_name"]], axis=1)
    df.loc[df.metric_name.isin(SCALE_TO_PERCENT), "metric_value"] *= 100.0
    _check_no_collisions(df)
    return df


# ---------------------------------------------------------------------------
# Results tables
# ---------------------------------------------------------------------------


def _format_mean_std(mean: float, std: float) -> str:
    """Render ``mean +/- std``, dropping the spread a single seed cannot define."""
    if pd.isna(std):
        return f"{mean:0.3f}"
    return f"{mean:0.3f} \u00b1 {std:0.3f}"


def make_results_table(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Aggregate mean +/- std per task/model and save as CSV."""
    agg_df = df.groupby(["task_name", "metric_name", "model_name"]).metric_value.agg(
        ["mean", "std"]
    )
    agg_df["perf"] = agg_df.apply(lambda x: _format_mean_std(x["mean"], x["std"]), axis=1)
    wide_df = agg_df.reset_index().pivot(
        index=["task_name", "metric_name"],
        columns="model_name",
        values="perf",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(output_dir / "core_results_table.csv")
    return wide_df


def make_rank_table(
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Build a per-task rank table with an average row and save as CSV.

    The average covers only tasks every model ranked on, so a model missing a
    score somewhere is not flattered by averaging over an easier task subset.
    """
    rank_df = compute_task_ranks(df)
    shared = rank_df.dropna()
    partial = sorted(set(rank_df.index) - set(shared.index))
    if partial:
        warnings.warn(
            f"Averaging ranks over {len(shared)} of {len(rank_df)} tasks: "
            f"{partial} lack a score for at least one model"
        )
    rank_df.loc["average"] = shared.mean(axis=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_df.to_csv(output_dir / "core_rank_table.csv")
    return rank_df


def make_full_table(
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame | None:
    """Export every Extended task/dataset combination, with mean +/- std over seeds.

    Single-dataset tasks are included: this table is also the input to Lite-suite
    selection and must cover the same tasks as the Extended leaderboard.
    """
    if df.empty or "dataset_name" not in df.columns:
        return None

    agg = df.groupby(["task_name", "dataset_name", "metric_name", "model_name"])[
        "metric_value"
    ].agg(["mean", "std"])
    agg["perf"] = agg.apply(lambda x: _format_mean_std(x["mean"], x["std"]), axis=1)
    wide = agg.reset_index().pivot(
        index=["task_name", "dataset_name", "metric_name"],
        columns="model_name",
        values="perf",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "full_table.csv"
    wide.to_csv(out_path)
    print(f"  Extended table saved to {out_path}")
    return wide


# ---------------------------------------------------------------------------
# Skip table
# ---------------------------------------------------------------------------


def print_skip_table(
    total: dict[tuple[str, str], int],
    skipped: dict[tuple[str, str], int],
    failed: dict[tuple[str, str], int],
) -> None:
    """Print a tasks x models table of included / total experiment counts.

    *failed* is the subset of *skipped* whose job errored out, as opposed to
    not having run yet; those counts are marked with a trailing ``!n``.
    """
    tasks = sorted({t for t, _ in total})
    models = sorted({m for _, m in total})

    cells: dict[tuple[str, str], str] = {}
    model_totals: dict[str, tuple[int, int]] = dict.fromkeys(models, (0, 0))
    task_totals: dict[str, tuple[int, int]] = dict.fromkeys(tasks, (0, 0))
    for task in tasks:
        for model in models:
            key = (task, model)
            n_total = total.get(key, 0)
            n_included = n_total - skipped.get(key, 0)
            n_failed = failed.get(key, 0)
            cells[key] = "-" if not n_total else f"{n_included}/{n_total}"
            if n_failed:
                cells[key] += f"!{n_failed}"
            inc, tot = model_totals[model]
            model_totals[model] = (inc + n_included, tot + n_total)
            tinc, ttot = task_totals[task]
            task_totals[task] = (tinc + n_included, ttot + n_total)

    total_row: dict[str, str] = {}
    grand_inc, grand_tot = 0, 0
    for model in models:
        inc, tot = model_totals[model]
        total_row[model] = f"{inc}/{tot}"
        grand_inc += inc
        grand_tot += tot

    table_df = pd.DataFrame(cells, index=["done"]).T
    table_df.index = pd.MultiIndex.from_tuples(table_df.index, names=["task", "model"])
    table_df = table_df.reset_index().pivot(index="task", columns="model", values="done")

    table_df["ALL"] = [f"{task_totals[t][0]}/{task_totals[t][1]}" for t in table_df.index]
    total_row["ALL"] = f"{grand_inc}/{grand_tot}"
    total_series = pd.DataFrame(total_row, index=["TOTAL"])
    total_series.index.name = "task"
    table_df = pd.concat([table_df, total_series])
    table_df.index.name = None
    table_df.columns.name = None

    n_skip = sum(skipped.values())
    n_total = sum(total.values())
    n_failed = sum(failed.values())
    legend = f"\n!n = n experiment(s) failed ({n_failed} total)." if n_failed else ""
    print(
        f"\nExperiments with cached results ({n_total - n_skip}/{n_total} included):\n"
        f"{table_df.to_string()}{legend}"
    )
