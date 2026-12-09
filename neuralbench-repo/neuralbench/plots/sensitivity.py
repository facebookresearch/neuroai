# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sensitivity of the benchmark to a setting of its protocol.

A sensitivity axis of :mod:`neuralbench.sweep` runs its levels next to the default
point, the unchanged run. For each axis this compares, on the leaderboard's global
score, the NeuralBench score (0 = Dummy, 1 = perfect, category means, ``Signal`` left out;
column ``score`` of the outputs):

- each model's score at each level with its score at the default point, on the seeds
  the levels ran (``delta``), against the spread of the default point over its seeds;
- the ranking of the models at each level with the default ranking (Kendall tau),
  against the agreement of two seeds of the default point; a model the axis does not
  apply to keeps its default score there, so the ranking is always of every model;
- each model's best level, and the ranking with every model at its best level.

A model's score at a level is left out, with a warning, unless it has every item of the
default point there. A level with Dummy runs (``split_state``) is normalized on its own
Dummy scores, the others on the default point's.
"""

import json
import logging
import math
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from neuralbench.plots import tables
from neuralbench.plots._constants import DEVICE_TASK_METRICS, task_to_category
from neuralbench.plots.category_summary import (
    DEFAULT_GLOBAL_EXCLUDE,
    GLOBAL_LABEL,
    compute_category_scores,
)
from neuralbench.plots.normalized_summary import compute_item_bounds
from neuralbench.sweep import DEFAULT_LEVEL, load_axis

LOGGER = logging.getLogger(__name__)

#: display names of the floors, left out of the rankings
_FLOORS = ("Dummy", "Chance")
_COLUMNS = [
    "model_name",
    "task_name",
    "dataset_name",
    "metric_name",
    "metric_value",
    "seed",
]


def sensitivity_long(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    device: str | None = None,
) -> pd.DataFrame:
    """One row per run of the default point and of the sensitivity levels, with its
    ``axis`` (``None`` at the default point) and ``level`` (``"default"`` there).

    Each level is built on its own, so that a model's configs at different levels
    are not taken for variants of the model.
    """
    task_metrics = DEVICE_TASK_METRICS.get(device or "", {})
    groups: dict[tuple[tp.Any, tp.Any], list[dict[str, tp.Any]]] = {}
    for result in results:
        if result.get("perturb_axis") is not None:  # a degradation level
            continue
        key = (result.get("sweep_axis"), result.get("sweep_level"))
        groups.setdefault(key, []).append(result)
    frames = []
    for (axis, level), group in groups.items():
        df = tables.build_results_df(
            group, loss_to_metric_mapping, task_metrics=task_metrics
        )
        df = df[[c for c in _COLUMNS if c in df.columns]].copy()
        df["axis"] = axis
        df["level"] = DEFAULT_LEVEL if axis is None else str(level)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=[*_COLUMNS, "axis", "level"])
    return pd.concat(frames, ignore_index=True)


def _items(df: pd.DataFrame) -> pd.Series:
    """The ``(task, dataset)`` of each row, ``None`` for a category out of the global
    score."""
    category = df["task_name"].map(task_to_category())
    item = pd.Series(list(zip(df["task_name"], df["dataset_name"])), index=df.index)
    return item.where(category.notna() & ~category.isin(DEFAULT_GLOBAL_EXCLUDE))


def global_score(
    df: pd.DataFrame,
    bounds: tp.Mapping[str, tuple[float, float]],
    expected: set[tuple[str, str]],
) -> pd.Series:
    """The leaderboard's global score of each model of *df*, over its seeds; ``nan``
    for a model missing one of the *expected* items, or its *bounds*. Floors are left
    out."""
    df = df.dropna(subset=["metric_value"])
    df = df[(df["task_name"] + "|" + df["dataset_name"]).isin(bounds)]
    if df.empty:
        return pd.Series(dtype=float, name="score")
    scores = compute_category_scores(df, bounds=bounds)
    if GLOBAL_LABEL not in scores.index.get_level_values("category"):
        return pd.Series(dtype=float, name="score")
    score = scores.xs(GLOBAL_LABEL, level="category")["mean"].rename("score")
    items = _items(df)
    have: dict[str, set[tp.Any]] = {}
    for model, item in zip(df["model_name"], items):
        if isinstance(item, tuple):
            have.setdefault(model, set()).add(item)
    complete = [m for m, got in have.items() if expected <= got]
    score = score.where(score.index.isin(complete))
    return score.drop([m for m in _FLOORS if m in score.index])


def kendall_tau(a: pd.Series, b: pd.Series) -> float:
    """Kendall tau between two rankings, on the models both rank (``nan`` below 3)."""
    common = a.dropna().index.intersection(b.dropna().index)
    if len(common) < 3:
        return float("nan")
    return float(stats.kendalltau(a[common], b[common]).statistic)


def _bounds(
    df: pd.DataFrame, default_bounds: dict[str, tuple[float, float]]
) -> dict[str, tuple[float, float]]:
    """The default point's bounds, replaced by the level's own where its Dummy ran
    (``split_state``). An item whose Dummy score is undefined there keeps the default
    point's floor: a constant prediction has no correlation (EEG ``age``, split states
    1 and 2), and the floor of a correlation does not move with the test set."""
    if not df["model_name"].isin(_FLOORS).any():
        return default_bounds
    return {**default_bounds, **compute_item_bounds(df, ceiling="perfect")}


def seed_reference(
    default: pd.DataFrame,
    bounds: dict[str, tuple[float, float]],
    expected: set[tuple[str, str]],
) -> dict[str, tp.Any]:
    """The variability of the default point over its seeds: Kendall tau between the
    rankings of two seeds (mean over pairs), and the standard deviation of each
    model's score over seeds (mean and max over models)."""
    seeds = default["seed"].drop_duplicates().sort_values().tolist()
    per_seed = {
        seed: global_score(default[default["seed"] == seed], bounds, expected)
        for seed in seeds
    }
    taus = [
        kendall_tau(per_seed[a], per_seed[b])
        for i, a in enumerate(seeds)
        for b in seeds[i + 1 :]
    ]
    sd = pd.DataFrame(per_seed).std(axis=1, ddof=1)
    return {
        "n_seeds": len(seeds),
        "tau_seed_vs_seed": float(np.nanmean(taus)) if taus else float("nan"),
        "seed_sd_mean": float(sd.mean()),
        "seed_sd_max": float(sd.max()),
        "seed_sd": {str(m): float(v) for m, v in sd.items()},
    }


def axis_sensitivity(
    long: pd.DataFrame, axis: str
) -> tuple[pd.DataFrame, dict[str, tp.Any]]:
    """Global score of each model at each level of *axis* and at the default point (on the
    levels' seeds), and the summary of the axis (see the module docstring)."""
    default = long[long["axis"].isna()]
    levels = long[long["axis"] == axis]
    if default.empty or levels.empty:
        return pd.DataFrame(), {}
    spec = load_axis(axis)
    default_bounds = compute_item_bounds(default, ceiling="perfect")
    if not default_bounds:
        LOGGER.warning("No Dummy at the default point of %s: add '-m dummy'.", axis)
        return pd.DataFrame(), {}
    expected = set(_items(default).dropna())
    if not expected:
        LOGGER.warning("No item of %s is in the global score (Signal only).", axis)
        return pd.DataFrame(), {}
    reference = seed_reference(default, default_bounds, expected)
    seeds = sorted(levels["seed"].unique())
    base = global_score(default[default["seed"].isin(seeds)], default_bounds, expected)
    rows = [
        {"level": DEFAULT_LEVEL, "model_name": m, "score": v, "default_score": v}
        for m, v in base.items()
    ]
    taus: dict[str, float] = {}
    # the models the axis applies to: a model without a score at a level, even with no
    # run there at all (failed), is warned about
    swept = set(levels["model_name"]) - set(_FLOORS)
    for label in spec["levels"]:
        g = levels[levels["level"] == str(label)]
        if g.empty:
            continue
        score = global_score(g, _bounds(g, default_bounds), expected).dropna()
        missing = sorted(swept - set(score.index))
        if missing:
            LOGGER.warning(
                "%s %s: no score for %s (runs missing), ranked at their default score",
                axis,
                label,
                ", ".join(map(str, missing)),
            )
        # a model the level does not apply to keeps its default score
        taus[str(label)] = kendall_tau(
            base.mask(base.index.isin(score.index), score), base
        )
        rows += [
            {
                "level": str(label),
                "model_name": m,
                "score": v,
                "default_score": base.get(m),
            }
            for m, v in score.items()
        ]
    table = pd.DataFrame(rows)
    table.insert(0, "axis", axis)
    table["delta"] = table["score"] - table["default_score"]
    seed_sd: dict[str, float] = reference["seed_sd"]
    table["default_seed_sd"] = table["model_name"].map(seed_sd)
    best = table.loc[
        table.dropna(subset=["score"]).groupby("model_name")["score"].idxmax()
    ]
    best = best.set_index("model_name")
    tuned = base.copy()
    tuned.update(best["score"])
    level_taus = [t for t in taus.values() if np.isfinite(t)]
    summary = {
        "label": spec.get("label", axis),
        "seeds": [int(s) for s in seeds],
        "n_models": int(base.notna().sum()),
        "tau_vs_default": taus,
        "tau_min": float(min(level_taus)) if level_taus else float("nan"),
        "tau_mean": float(np.mean(level_taus)) if level_taus else float("nan"),
        "tau_best_vs_default": kendall_tau(tuned, base),
        "best": {
            str(m): {
                "level": str(r["level"]),
                "score": float(r["score"]),
                "default_score": float(r["default_score"]),
                "distance": float(r["delta"]),
            }
            for m, r in best.iterrows()
        },
        "seed_reference": {k: v for k, v in reference.items() if k != "seed_sd"},
    }
    return table, summary


def _finite(value: tp.Any) -> tp.Any:
    """*value* with its non-finite floats as ``None``, for valid JSON."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def aggregate_sensitivity(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    output_dir: str | Path,
    device: str | None = None,
) -> pd.DataFrame:
    """Write the sensitivity of each axis of *results* to ``<output_dir>/sensitivity``:
    ``sensitivity_<axis>.csv`` (global score per model and level in column ``score``,
    ``delta`` to the default point) and ``sensitivity_summary.json`` (``null`` for
    undefined statistics).
    Returns the tables of every axis, concatenated."""
    long = sensitivity_long(results, loss_to_metric_mapping, device)
    out_dir = Path(output_dir) / "sensitivity"
    by_axis, summary = {}, {}
    for axis in map(str, long["axis"].dropna().unique()):
        table, axis_summary = axis_sensitivity(long, axis)
        if table.empty:
            LOGGER.info("No results for sensitivity axis %s.", axis)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_dir / f"sensitivity_{axis}.csv", index=False)
        by_axis[axis], summary[axis] = table, axis_summary
    if not by_axis:
        return pd.DataFrame()
    (out_dir / "sensitivity_summary.json").write_text(
        json.dumps(_finite(summary), indent=1, allow_nan=False), encoding="utf8"
    )
    LOGGER.info("Saved the sensitivity tables and summary to %s", out_dir)
    return pd.concat(by_axis.values(), ignore_index=True)
