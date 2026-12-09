# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import dataclasses
import fnmatch
import json
import sys
import typing as tp
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import special, stats
from sklearn.decomposition import FactorAnalysis

from neuralbench import registry
from neuralbench.plots import _constants, category_summary, normalized_summary

Item = tuple[str, str]  # (task, dataset)
_DEVICE_LABELS = registry.DEVICE_LABELS  # the earlier name, which plugins read


@dataclasses.dataclass
class LiteData:
    """Reference models' seed-mean normalized scores on the items of the global score."""

    device: str
    scores: pd.DataFrame  # (models, items), unclipped; items every model completed
    noise: pd.DataFrame  # (models, items), std over seeds
    category: pd.Series  # item -> category
    candidate: pd.Series  # item -> may enter the suite
    minutes: pd.Series  # item -> median training run, NaN if unknown
    full: pd.Series  # model -> published Extended global score
    full_category: pd.DataFrame  # (models, categories): published Extended scores
    excluded: list[str]  # models matching load's exclude, not references


def load(
    results: str | Path,
    device: str,
    *,
    exclude: tp.Sequence[str] = (),
    stats_file: str | Path | None = None,
    max_minutes: float | None = None,
    default_datasets: str | Path | None = None,
    core: str | Path | None = None,
) -> LiteData:
    """Read a ``full_results_long.csv``; reference models are its non-baseline models,
    those matching an *exclude* glob pattern excepted (e.g. a model the suite must
    not favor).

    Candidates are the items of validated tasks in the global score that every
    reference model completed; with *default_datasets* (the ``core_results_long.csv``
    of the same collect), only the default dataset of each task; and, with
    *max_minutes*, whose median training run in *stats_file*
    (``computational_stats.json``) is known and at most that long. Every category of
    the global score needs a candidate. *core*: deprecated name of *default_datasets*.
    """
    if core is not None:
        if default_datasets is not None:
            raise TypeError("pass default_datasets= only (core= is its deprecated name)")
        warnings.warn("core= is deprecated: pass default_datasets=", DeprecationWarning)
        default_datasets = core
    if max_minutes is not None and stats_file is None:
        raise ValueError("max_minutes needs the training times of stats_file")
    df = pd.read_csv(results)
    df = df[~df["task_name"].str.startswith("_")]
    models = set(df["model_name"])
    matches = {p: set(fnmatch.filter(models, p)) for p in exclude}
    unmatched = [p for p, names in matches.items() if not names]
    if unmatched:
        raise ValueError(
            f"--exclude {unmatched} matches no model in {results}: {sorted(models)}"
        )
    excluded_models = sorted(set().union(*matches.values()))
    df = df[~df["model_name"].isin(excluded_models)]
    refs = sorted(
        m for m in set(df["model_name"]) if _constants.model_group(m) != "baseline"
    )
    scores_by = category_summary.compute_category_scores(df)["mean"]
    board = scores_by.unstack("category").loc[refs]
    full = board.pop(category_summary.GLOBAL_LABEL)
    board = board.drop(
        columns=list(category_summary.DEFAULT_GLOBAL_EXCLUDE), errors="ignore"
    )
    long = normalized_summary.compute_normalized_long(df, clip=False)
    long = long[long["model_name"].isin(refs)]
    unmapped = sorted(set(long.loc[long["category"].isna(), "task_name"]))
    if unmapped:
        warnings.warn(f"Tasks without a category, left out: {unmapped}")
    long = long[
        long["category"].notna()
        & ~long["category"].isin(category_summary.DEFAULT_GLOBAL_EXCLUDE)
    ]
    grouped = long.groupby(["model_name", "task_name", "dataset_name"])["norm_score"]
    scores = grouped.mean().unstack(["task_name", "dataset_name"]).reindex(refs)
    incomplete = list(scores.columns[scores.isna().any()])
    if incomplete:
        warnings.warn(
            f"Items not every reference model completed, left out: {incomplete}"
        )
    scores = scores.dropna(axis=1)
    items = scores.columns
    noise = grouped.std().unstack(["task_name", "dataset_name"])[items].fillna(0.0)
    category = pd.Series(
        items.get_level_values(0).map(_constants.task_to_category()), index=items
    )
    minutes = pd.Series(np.nan, index=items)
    if stats_file is not None:
        runs = pd.DataFrame(json.loads(Path(stats_file).read_text("utf8")))
        seconds = runs.groupby(["task_name", "dataset_name"])["training_time_s"].median()
        minutes = (seconds / 60).reindex(items)
        no_time = list(items[minutes.isna()])
        if no_time:
            excluded = "" if max_minutes is None else ", not candidates"
            warnings.warn(f"No training time for {no_time}{excluded}")
    candidate = pd.Series(True, index=items)
    if default_datasets is not None:
        pairs = pd.read_csv(default_datasets, usecols=["task_name", "dataset_name"])
        candidate &= items.isin(pd.MultiIndex.from_frame(pairs))
    if max_minutes is not None:
        candidate &= minutes.le(max_minutes)
        over = list(items[minutes > max_minutes])
        if over:
            warnings.warn(f"Median run over {max_minutes} min, not candidates: {over}")
    uncovered = sorted(set(board.columns) - set(category[candidate]))
    if uncovered:
        raise ValueError(
            f"Categories without a candidate: {uncovered}. Raise --max-minutes, "
            "--exclude the models that did not complete their datasets, or leave out "
            "--default-datasets."
        )
    return LiteData(
        device,
        scores,
        noise,
        category,
        candidate,
        minutes,
        full,
        board.sort_index(axis=1),
        excluded_models,
    )


def _category_scores(scores: pd.DataFrame, category: pd.Series) -> pd.DataFrame:
    """(models, categories): datasets averaged per task, tasks clipped and averaged."""
    per_task = scores.T.groupby(level=0).mean().clip(0, 1)
    task_category = category.groupby(level=0).first()
    return per_task.groupby(task_category[per_task.index].to_numpy()).mean().T


def lite_score(
    data: LiteData, suite: list[Item] | pd.Index, models: pd.Index | None = None
) -> pd.Series:
    """Global score over the *suite* items, aggregated as the published one."""
    scores = data.scores[suite] if models is None else data.scores.loc[models, suite]
    return _category_scores(scores, data.category[suite]).mean(axis=1)


# ---------------------------------------------------------------------------
# Item criteria: (data, models, rng) -> one value per item, higher is better
# ---------------------------------------------------------------------------


def _per_category_target(
    data: LiteData, models: pd.Index
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clipped item scores and, aligned with them, their category's Extended score."""
    scores = data.scores.loc[models]
    target = data.full_category.loc[models, data.category]
    return scores.clip(0, 1), target.set_axis(scores.columns, axis=1)


def closeness(data: LiteData, models: pd.Index, rng: np.random.Generator) -> pd.Series:
    """Minus the variance over models of (item score - its category's Extended score)."""
    item, target = _per_category_target(data, models)
    return -(item - target).var()


def category_correlation(
    data: LiteData, models: pd.Index, rng: np.random.Generator
) -> pd.Series:
    """Pearson correlation over models with the item's category Extended score."""
    item, target = _per_category_target(data, models)
    with np.errstate(invalid="ignore", divide="ignore"):  # constant item: NaN
        return item.corrwith(target)


def global_correlation(
    data: LiteData, models: pd.Index, rng: np.random.Generator
) -> pd.Series:
    """Pearson correlation over models with the Extended global score."""
    scores = data.scores.loc[models].clip(0, 1)
    with np.errstate(invalid="ignore", divide="ignore"):  # constant item: NaN
        return scores.corrwith(data.full[models])


def fisher_ratio(data: LiteData, models: pd.Index, rng: np.random.Generator) -> pd.Series:
    """Variance over models over the mean variance over seeds."""
    return data.scores.loc[models].var() / (data.noise.loc[models] ** 2).mean()


def irt_information(scores: pd.DataFrame, n_factors: int = 1) -> pd.Series:
    """Item information of a continuous IRT model with *n_factors* model abilities.

    Samejima's continuous response model, fit as a Gaussian factor analysis of the
    logit of the (models, items) normalized *scores*, clipped to ``[1e-3, 1 - 1e-3]``:
    ``logit(y_mj) = a_j . theta_m + c_j + eps_mj``. The information of item ``j`` is
    ``|a_j|^2 / var(eps_j)``: how closely it follows the shared model abilities.
    """
    logits = special.logit(scores.clip(1e-3, 1 - 1e-3))
    fa = FactorAnalysis(n_components=n_factors, svd_method="lapack").fit(logits)
    information = (fa.components_**2).sum(axis=0) / fa.noise_variance_
    return pd.Series(information, index=scores.columns)


def _irt(
    n_factors: int,
) -> tp.Callable[[LiteData, pd.Index, np.random.Generator], pd.Series]:
    return lambda data, models, rng: irt_information(data.scores.loc[models], n_factors)


def random_criterion(
    data: LiteData, models: pd.Index, rng: np.random.Generator
) -> pd.Series:
    """A random item per category."""
    return pd.Series(rng.random(data.scores.shape[1]), index=data.scores.columns)


CRITERIA: dict[str, tp.Callable[[LiteData, pd.Index, np.random.Generator], pd.Series]] = {
    "closeness": closeness,
    "category_correlation": category_correlation,
    "global_correlation": global_correlation,
    "fisher_ratio": fisher_ratio,
    "irt_1factor": _irt(1),
    "irt_2factor": _irt(2),
    "random": random_criterion,
}


def select(
    data: LiteData,
    criterion: str = "closeness",
    models: pd.Index | None = None,
    rng: np.random.Generator | None = None,
) -> list[Item]:
    """The best candidate of each category under *criterion*, fit on *models*.

    Ties (e.g. the two tasks of a two-task category are equally close to its
    score) go to the item with the higher category correlation.
    """
    models = data.scores.index if models is None else models
    rng = np.random.default_rng(0) if rng is None else rng
    ranking = pd.DataFrame(
        {
            "value": CRITERIA[criterion](data, models, rng).round(12),
            "tie": category_correlation(data, models, rng),
            "category": data.category,
        }
    )[data.candidate].dropna(subset=["value"])
    best = (
        ranking.sort_values(["value", "tie"], ascending=False).groupby("category").head(1)
    )
    by_category = dict(zip(best["category"], best.index))
    return [
        tp.cast(Item, by_category[c]) for c in _constants.ordered_categories(by_category)
    ]


# ---------------------------------------------------------------------------
# Agreement-maximizing searches, for comparison: they overfit the reference models
# ---------------------------------------------------------------------------


class _Agreement:
    """Spearman rho between one-per-category suites and the Extended score, on *models*."""

    def __init__(self, data: LiteData, models: pd.Index) -> None:
        self.scores = data.scores.loc[models].clip(0, 1)
        self.full = stats.rankdata(data.full[models])

    def __call__(self, suite: list[Item]) -> float:
        lite = self.scores[suite].to_numpy().mean(axis=1)
        return float(np.corrcoef(stats.rankdata(lite), self.full)[0, 1])


def _by_category(data: LiteData) -> dict[str, list[Item]]:
    candidates = data.category[data.candidate]
    return {c: list(items.index) for c, items in candidates.groupby(candidates)}


def greedy_search(
    data: LiteData, models: pd.Index, rng: np.random.Generator
) -> list[Item]:
    """Add, one category at a time, the item that most raises the agreement."""
    agreement = _Agreement(data, models)
    pool, suite = _by_category(data), list[Item]()
    while pool:
        category, item = max(
            ((c, it) for c, items in pool.items() for it in items),
            key=lambda pair: agreement(suite + [pair[1]]),
        )
        suite.append(item)
        del pool[category]
    return suite


def coordinate_search(
    data: LiteData, models: pd.Index, rng: np.random.Generator
) -> list[Item]:
    """Best of 10 coordinate ascents on the agreement from random suites.

    A local optimum: every category's item is changed in turn, never several at once
    (the product of the candidates is too large to enumerate).
    """
    agreement, pool = _Agreement(data, models), _by_category(data)
    best_suite, best = list[Item](), -np.inf
    for _ in range(10):
        suite = {c: items[rng.integers(len(items))] for c, items in pool.items()}
        current = agreement(list(suite.values()))
        improved = True
        while improved:
            improved = False
            for c, items in pool.items():
                for it in items:
                    trial = {**suite, c: it}
                    value = agreement(list(trial.values()))
                    if value > current + 1e-12:
                        suite, current, improved = trial, value, True
        if current > best:
            best_suite, best = list(suite.values()), current
    return best_suite


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

Selector = tp.Callable[[LiteData, pd.Index, np.random.Generator], list[Item]]


def criterion_selector(criterion: str) -> Selector:
    return lambda data, models, rng: select(data, criterion, models, rng)


def validate(
    data: LiteData,
    selector: Selector,
    *,
    n_splits: int = 200,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, tp.Any]:
    """Agreement of the selected suite with the Extended global score.

    In-sample on all reference models; leave-one-model-out (select without the
    model, then rank it); on held-out models (select on a random half, Spearman rho
    on the other half), against random one-per-category suites on the same halves;
    and how often bootstrap resamples of the models pick each item again.
    """
    rng = np.random.default_rng(seed)
    models, full = data.scores.index, data.full
    suite = selector(data, models, rng)
    lite = lite_score(data, suite)
    rank = lambda s: s.rank(ascending=False, method="min")  # noqa: E731
    lomo, errors = {}, []
    for model in models:
        score = lite_score(data, selector(data, models.drop(model), rng))
        lomo[model] = score[model]
        errors.append(abs(rank(score)[model] - rank(full)[model]))
    held_out, chance = list[float](), list[float]()
    split_rng = np.random.default_rng(seed + 1)  # the same halves for every selector
    for _ in range(n_splits):
        perm = split_rng.permutation(models)
        train, test = pd.Index(perm[: len(perm) // 2]), pd.Index(perm[len(perm) // 2 :])
        for out, pick in ((held_out, selector), (chance, criterion_selector("random"))):
            out.append(
                stats.spearmanr(
                    lite_score(data, pick(data, train, rng), test), full[test]
                ).statistic
            )
    picks = pd.Series(0.0, index=pd.MultiIndex.from_tuples(suite))
    for _ in range(n_boot):
        resample = pd.Index(rng.choice(models, size=len(models)))
        picks += picks.index.isin(selector(data, resample, rng))
    return {
        "suite": [list(it) for it in suite],
        "minutes": float(data.minutes[suite].sum()),
        "minutes_full": float(data.minutes.sum()),
        "spearman": stats.spearmanr(lite, full).statistic,
        "kendall": stats.kendalltau(lite, full).statistic,
        "lomo_spearman": stats.spearmanr(pd.Series(lomo), full[models]).statistic,
        "lomo_rank_error_mean": float(np.mean(errors)),
        "lomo_rank_error_max": float(np.max(errors)),
        "held_out_spearman": float(np.mean(held_out)),
        "held_out_spearman_p05": float(np.percentile(held_out, 5)),
        "random_held_out_spearman": float(np.mean(chance)),
        "bootstrap_pick_rate": (picks / max(n_boot, 1)).round(2).tolist(),
    }


def _fixed(suite: list[Item]) -> Selector:
    return lambda data, models, rng: suite


def compare(
    data: LiteData, baselines: dict[str, list[Item]], **kwargs: tp.Any
) -> pd.DataFrame:
    """:func:`validate` every criterion, both searches and the *baselines* suites."""
    selectors: dict[str, Selector] = {name: criterion_selector(name) for name in CRITERIA}
    selectors |= {"greedy_search": greedy_search, "coordinate_search": coordinate_search}
    for name, suite in baselines.items():
        selectors[name] = _fixed(suite)
    rows = {}
    for name, selector in selectors.items():
        report = validate(data, selector, **kwargs)
        rows[name] = {
            k: v for k, v in report.items() if k not in ("suite", "bootstrap_pick_rate")
        }
    # 1000 random one-per-category suites, scored as lite_score scores one item per task
    rng, clipped = np.random.default_rng(0), data.scores.clip(0, 1)
    pool = list(_by_category(data).values())
    suites = [[items[rng.integers(len(items))] for items in pool] for _ in range(1000)]
    rows["random"]["spearman"] = float(
        np.median(
            [
                stats.spearmanr(clipped[s].mean(axis=1), data.full).statistic
                for s in suites
            ]
        )
    )
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _suite_items(path: str, device: str, data: LiteData) -> list[Item]:
    evals = yaml.safe_load(Path(path).read_text("utf8"))["evals"]
    category = _constants.task_to_category()
    excluded = category_summary.DEFAULT_GLOBAL_EXCLUDE
    items = [
        (e["task"], registry._dataset_label(device, e["task"], e["dataset"]))
        for e in evals
        if category.get(e["task"]) not in excluded
    ]
    absent = [it for it in items if it not in data.scores.columns]
    if absent:
        raise ValueError(f"{path}: items not among the complete results: {absent}")
    return items


def main(argv: tp.Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m neuralbench.lite",
        description="Select a NeuralBench-Lite suite: for each task category, the "
        "dataset whose scores are closest to the category's Extended benchmark score.",
    )
    parser.add_argument("results", help="full_results_long.csv written by --plot-cached")
    parser.add_argument("--device", required=True)
    parser.add_argument("--version", required=True, help="suite version, e.g. 2.1")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    parser.add_argument("--stats", help="computational_stats.json, for --max-minutes")
    parser.add_argument("--max-minutes", type=float, default=60.0)
    parser.add_argument(
        "--default-datasets",
        "--core",
        metavar="CORE_RESULTS",
        help="core_results_long.csv of the same collect: candidates are each task's "
        "default dataset (--core: deprecated name)",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="model name or glob pattern, e.g. 'Ours*' (repeatable)",
    )
    parser.add_argument("--criterion", default="closeness", choices=sorted(CRITERIA))
    parser.add_argument(
        "--compare", action="store_true", help="also validate every selection method"
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="SUITE_YAML",
        help="a suite to add to --compare (repeatable)",
    )
    parser.add_argument("--n-splits", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=200)
    args = parser.parse_args(argv)
    if any(a.split("=")[0] == "--core" for a in (sys.argv[1:] if argv is None else argv)):
        warnings.warn("--core is deprecated: use --default-datasets", FutureWarning)
    if args.stats is None:
        warnings.warn("No --stats: --max-minutes is not applied")
        args.max_minutes = None
    data = load(
        args.results,
        args.device,
        exclude=args.exclude,
        stats_file=args.stats,
        max_minutes=args.max_minutes,
        default_datasets=args.default_datasets,
    )
    report = validate(
        data,
        criterion_selector(args.criterion),
        n_splits=args.n_splits,
        n_boot=args.n_boot,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.device}_lite"
    (args.out / f"{stem}_report.json").write_text(json.dumps(report, indent=1), "utf8")
    n = len(data.scores)
    suite = {
        "name": f"NeuralBench-{_DEVICE_LABELS.get(args.device, args.device.upper())}-Lite",
        "version": args.version,
        "device": args.device,
        "description": (
            f"One {'default ' if args.default_datasets else ''}dataset per task category: "
            f"the one whose normalized scores are "
            f"closest to the category's Extended benchmark score across {n} reference "
            f"models. Spearman rho with the Extended global score: "
            f"{report['spearman']:.3f} ({report['held_out_spearman']:.3f} on held-out "
            f"models). Selected with python -m neuralbench.lite."
        ),
        "evals": [
            {
                "task": task,
                "dataset": dataset,
                "category": str(data.category[task, dataset]),
            }
            for task, dataset in map(tuple, report["suite"])
        ],
        "selection": {
            "criterion": args.criterion,
            "reference_models": n,
            "excluded_models": data.excluded,
            "max_minutes": args.max_minutes,
            "core": args.default_datasets is not None,
        },
    }
    (args.out / f"{stem}.yaml").write_text(
        yaml.safe_dump(suite, sort_keys=False, width=88), "utf8"
    )
    if args.compare:
        baselines = {
            Path(p).stem: _suite_items(p, args.device, data) for p in args.baseline
        }
        table = compare(data, baselines, n_splits=args.n_splits, n_boot=args.n_boot)
        table.to_csv(args.out / f"{stem}_comparison.csv")
        print(table.round(3).to_string())
    print(yaml.safe_dump(suite, sort_keys=False, width=88))


if __name__ == "__main__":
    main()
