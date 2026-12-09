# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sweeps of a benchmark run: degradation axes and their robustness scores, and
sensitivity axes of the protocol.

A **degradation** sweep degrades one axis of an otherwise normal run (``train_qty``,
``snr``), over the levels of a grid fragment ``defaults/sweep/<axis>.yaml``, with a
clean anchor at the largest x. It is reduced per model to a :func:`robustness_score`,
on the raw metric and on the dummy-to-perfect scale. Levels are values of existing
config fields: a study step, or the batch transform of the neuro or channel positions
extractor. The values that depend on the task are filled in by
:func:`resolve_task_levels`.

A **sensitivity** axis (``kind: sensitivity``) changes one setting of the protocol
around its default (learning rate, preprocessing, split, probe depth), and the unchanged
run is its default point: it compares each model's global score and the ranking at every
level with the default point (:mod:`neuralbench.plots.sensitivity`). Its ``levels`` map a
label to the level's value, or to ``default`` for the default point. A value is applied
to the default configs of the models the axis ``applies_to``, on their first seed
(:func:`sensitivity_configs`), for the ``devices`` it lists if any:

- with ``scale``, it multiplies each of these config fields that the run sets (an
  integer stays an integer, at least 1);
- with ``set``, it is assigned to each of these fields;
- with ``resolve``, a resolver applies it to the task's or model's own fields
  (:func:`set_split_state`, :func:`set_probe_depth`);
- a mapping is a set of field values.
"""

import logging
import typing as tp
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from exca import ConfDict

import neuralset as ns
from neuralbench import transforms
from neuralbench.plots import capability, tables
from neuralbench.plots._constants import (
    DEVICE_TASK_METRICS,
    METRIC_HIGHER_IS_BETTER,
    MODEL_DISPLAY_NAMES,
)
from neuralbench.plots.normalized_summary import apply_task_norm, compute_task_bounds
from neuralbench.registry import DEFAULTS_DIR, load_yaml_config
from neuralbench.samplers import MinSamplesSampler

if tp.TYPE_CHECKING:
    from neuralbench.main import Experiment

LOGGER = logging.getLogger(__name__)

SWEEP_DIR = DEFAULTS_DIR / "sweep"
# keys of an axis fragment that are not grid axes
_META_KEYS = ("label", "log_x", "x", "kind")
#: what an axis is reduced to (see the module docstring)
Kind = tp.Literal["degradation", "sensitivity"]
#: the models a sensitivity axis can apply to: pretrained backbones, models trained
#: from scratch, and baselines (dummy, chance, handcrafted features)
ModelKind = tp.Literal["foundation", "task_specific", "baseline"]
#: the level label of a sensitivity axis's default point
DEFAULT_LEVEL = "default"
#: names that stand for several sensitivity axes on the command line
AXIS_GROUPS: dict[str, list[str]] = {
    "optimization": ["lr", "weight_decay", "batch_size", "epochs"],
    # task-specific models only: foundation models keep the preprocessing of their
    # pretraining (shared_preprocessing is the opt-in check)
    "preprocessing": ["sampling_rate", "band_pass", "scaling"],
}
#: the seeds of every degradation sweep, two more than the benchmark's: the
#: capability scores compare models on a few points, and few-shot subsets differ by seed
SEEDS = [33, 34, 35, 36, 37]


def available_axes() -> list[str]:
    """Names of the shipped sweep axes (``defaults/sweep/*.yaml`` stems)."""
    return sorted(p.stem for p in SWEEP_DIR.glob("*.yaml"))


def expand_axes(names: tp.Iterable[str]) -> list[str]:
    """*names* with each group of :data:`AXIS_GROUPS` replaced by its axes, once each."""
    axes = [a for name in names for a in AXIS_GROUPS.get(name, [name])]
    return list(dict.fromkeys(axes))


def axis_kind(name: str) -> Kind:
    """Whether axis *name* degrades the run or changes a setting of the protocol."""
    kind = load_axis(name).get("kind", "degradation")
    if kind not in tp.get_args(Kind):
        raise ValueError(f"Sweep axis {name!r} has an unknown kind {kind!r}")
    return kind


def load_axis(name: str) -> dict[str, tp.Any]:
    """The axis fragment ``defaults/sweep/<name>.yaml``."""
    path = SWEEP_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"Unknown sweep axis {name!r}. Available: {available_axes()}")
    return load_yaml_config(path)


def load_sweep_grid(name: str) -> ConfDict:
    """The degradation axis as a grid fragment, to merge into the run grid: its config
    paths map to their levels and cross like any grid axis."""
    if axis_kind(name) != "degradation":
        raise ValueError(f"{name!r} is a sensitivity axis: see sensitivity_configs")
    spec = load_axis(name)
    return ConfDict({k: v for k, v in spec.items() if k not in _META_KEYS})


def resolve_task_levels(config: ConfDict, task_config: ConfDict, device: str) -> None:
    """Fill in, in place, the values of a sweep level that depend on the task.

    A ``SubsampleTrainVal`` study step stratifies on the target's ``event_field`` and
    draws with the run's ``seed`` unless it sets them. A ``NoiseInjection`` runs
    before the batch transform of *task_config* (the config the levels were merged
    into, e.g. EMG pose's augmentation) and a ``MinSamplesSampler`` wraps its sampler
    (e.g. seizure's), instead of merging into them. Both degradation transforms run
    as the last ``pipeline`` step of a pipeline extractor (after a ``Collate``) and
    follow the extractor (:func:`follow_extractor`).
    """
    data = config.get("data", {})
    neuro = data.get("neuro", {})
    own = task_config.get("data", {}).get("neuro", {}).get("batch_transform")
    level = neuro.get("batch_transform")
    noise = transforms.NoiseInjection.__name__
    if isinstance(level, dict) and level.get("name") == noise:
        fields = {
            k: v for k, v in level.items() if k in transforms.NoiseInjection.model_fields
        }
        step = {"name": noise, **fields}
        if "pipeline" in neuro:
            _append_to_pipeline(config, neuro, "noise", step)
        elif own is not None and own.get("name") != noise:
            # first: its noise is hashed off the input, which an augmentation redraws
            config["data.neuro.batch_transform"] = [step, dict(own)]
        else:
            config["data.neuro.batch_transform"] = step
    subset = level if isinstance(level, dict) else {}
    if subset.get("name") == transforms.SpatialSubset.__name__:
        step = dict(subset)
        if "pipeline" in neuro:
            _append_to_pipeline(config, neuro, "spatial_subset", step)
        else:
            config["data.neuro.batch_transform"] = step
    follow_extractor(config, device)
    own = task_config.get("data", {}).get("sampler")
    level = data.get("sampler")
    floor = MinSamplesSampler.__name__
    if own is not None and own.get("name") != floor and level.get("name") == floor:
        fields = {k: v for k, v in level.items() if k in MinSamplesSampler.model_fields}
        config["data"].pop("sampler")  # setting a dict merges into it
        config["data.sampler"] = {"name": floor, **fields, "sampler": dict(own)}
    event_field = data.get("target", {}).get("event_field")
    seed = config.get("seed")
    for key, step in data.get("study", {}).items():
        if (
            not isinstance(step, dict)
            or step.get("name") != transforms.SubsampleTrainVal.__name__
        ):
            continue
        if "stratify_by" not in step and event_field is not None:
            config[f"data.study.{key}.stratify_by"] = event_field
        if "random_state" not in step and seed is not None:
            config[f"data.study.{key}.random_state"] = seed


def follow_extractor(config: ConfDict, device: str) -> None:
    """Fit, in place, the degradation steps of *config* to its neuro extractor: a
    ``NoiseInjection`` gets the band of *device* (unless it sets one) and the
    extractor's rate (:func:`_sampling_rate`), a ``SpatialSubset`` the extractor's
    projection (:func:`_fmri_projection`). Call it again on a config whose extractor
    changed since (e.g. by a model's ``adapt_neuralbench_config``)."""
    neuro = config.get("data", {}).get("neuro") or {}
    noise = transforms.NoiseInjection.__name__
    device_band = transforms.NoiseInjection.BANDS.get(device)
    rate = _sampling_rate(neuro)
    projection = _fmri_projection(neuro)

    def banded(step: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
        band = step.get("band", device_band)
        if band is None or not rate:
            return dict(step)
        return {**step, "band": band, "frequency": rate}

    steps = neuro.get("batch_transform")
    if isinstance(steps, list):  # before an augmentation
        fitted = [banded(s) if _is_step(s, noise) else s for s in steps]
        if fitted != steps:
            config["data.neuro.batch_transform"] = fitted
    paths = {"data.neuro.batch_transform": steps} if isinstance(steps, dict) else {}
    for key, step in (neuro.get("pipeline") or {}).items():
        paths[f"data.neuro.pipeline.{key}"] = step
    for path, step in paths.items():
        if _is_step(step, noise):
            for field, value in banded(step).items():
                if field in ("band", "frequency"):
                    config[f"{path}.{field}"] = value
        elif _is_step(step, transforms.SpatialSubset.__name__) and projection:
            if "projection" in step:
                config[path].pop("projection")  # setting a dict merges into it
            config[f"{path}.projection"] = projection


def _is_step(step: tp.Any, name: str) -> bool:
    return isinstance(step, tp.Mapping) and step.get("name") == name


def _append_to_pipeline(
    config: ConfDict, neuro: tp.Mapping[str, tp.Any], key: str, step: dict[str, tp.Any]
) -> None:
    """Run the batch transform *step* as the last step of the pipeline extractor's
    ``pipeline``: pipeline extractors take batch steps after a Collate."""
    config["data.neuro"].pop("batch_transform")
    if not any(_is_step(s, "Collate") for s in neuro["pipeline"].values()):
        config["data.neuro.pipeline.collate"] = {"name": "Collate"}
    config[f"data.neuro.pipeline.{key}"] = step


def _sampling_rate(neuro: tp.Mapping[str, tp.Any]) -> float | None:
    """Rate of an extractor's output: its ``frequency``, else that of the last step
    of its ``pipeline`` that sets one (e.g. a resampling); ``None`` if not a number
    (e.g. ``"native"``)."""
    rate = neuro.get("frequency")
    for step in (neuro.get("pipeline") or {}).values():
        # a NoiseInjection's frequency is the rate it was given
        if _is_step(step, transforms.NoiseInjection.__name__):
            continue
        if isinstance(step, tp.Mapping) and step.get("frequency") is not None:
            rate = step["frequency"]
    if isinstance(rate, bool) or not isinstance(rate, int | float):
        return None
    return float(rate)


def _fmri_projection(neuro: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any] | None:
    """Projection of an fMRI extractor config: its ``projection``, or the parcel
    average of a step of its ``pipeline`` naming a dlabel atlas."""
    projection = neuro.get("projection")
    if projection is not None:
        return {k: v for k, v in dict(projection).items() if k[:1] != "="}
    dlabels = ns.extractors.CiftiParcelAverageProjector._DLABEL_ATLASES
    for step in (neuro.get("pipeline") or {}).values():
        if isinstance(step, tp.Mapping) and step.get("atlas") in dlabels:
            return {"name": "CiftiParcelAverageProjector", "atlas": step["atlas"]}
    return None


# ---------------------------------------------------------------------------
# Sensitivity axes
# ---------------------------------------------------------------------------


def _round(value: float) -> float:
    """``value`` to 6 significant digits: 3e-4, not 0.00030000000000000003."""
    return float(f"{value:.6g}")


def _seeded_split_fields(step: tp.Mapping[str, tp.Any]) -> tuple[str, ...]:
    """The fields of split step *step* that seed a random draw."""
    name = step.get("name")
    if name == "SklearnSplit" or (
        name == "SimilaritySplit" and step.get("use_sklearn_split")
    ):
        return ("valid_random_state", "test_random_state")
    if name == "PredefinedSplit":
        default = transforms.PredefinedSplit.model_fields["valid_split_by"].default
        drawn = step.get("valid_split_by", default) is not None
        return (
            ("valid_random_state",) if drawn and not step.get("valid_split_query") else ()
        )
    if name in ("SimilaritySplit", "DeterministicSplit", "ChronologicalSplit"):
        return ()
    raise ValueError(f"Unknown split {name!r}: add it to sweep.set_split_state")


def set_split_state(config: ConfDict, state: int) -> bool:
    """Draw the seeded parts of the split of *config* with *state*, in place: the
    validation and test sets of a ``SklearnSplit`` (or of a ``SimilaritySplit`` with
    ``use_sklearn_split``), the validation set of a ``PredefinedSplit`` that draws it.
    ``False`` when no split step of the study is seeded (``DeterministicSplit``,
    ``ChronologicalSplit``), which the level skips."""
    seeded = False
    for key, step in (config.get("data.study") or {}).items():
        if not isinstance(step, tp.Mapping) or not str(step.get("name")).endswith(
            "Split"
        ):
            continue
        for field in _seeded_split_fields(step):
            config[f"data.study.{key}.{field}"] = state
            seeded = True
    return seeded


def set_probe_depth(
    config: ConfDict, fraction: float, layers: tp.Mapping[str, tp.Any]
) -> bool:
    """Probe the residual stream at *fraction* of the blocks, in place: the input of
    ``block`` (formatted with ``k = round(fraction * n_blocks)``) for ``k <
    n_blocks``, else the input of ``last``. ``False`` at ``k = n_blocks`` without
    ``last`` (the model's own read-out, the default point), and for a backbone that
    is not frozen: the blocks after the probe would still train."""
    wrapper = config.get("downstream_model_wrapper") or {}
    frozen = wrapper.get("layers_to_unfreeze") == [""]
    if not frozen or wrapper.get("unfreeze_at_epoch") is not None:
        return False
    n_blocks = int(layers["n_blocks"])
    k = int(round(fraction * n_blocks))
    if k < n_blocks:
        module = str(layers["block"]).format(k=k)
    elif layers.get("last"):
        module = str(layers["last"])
    else:
        return False
    config["downstream_model_wrapper.probe_layer"] = module
    config["downstream_model_wrapper.probe_layer_input"] = True
    return True


def apply_level(
    spec: tp.Mapping[str, tp.Any],
    config: ConfDict,
    value: tp.Any,
    model: str | None = None,
) -> bool:
    """Apply the level *value* of sensitivity axis *spec* to *config* (of *model*'s
    CLI name), in place; ``False`` when the level does not apply to it."""
    resolve = spec.get("resolve")
    if resolve == "split_state":
        return set_split_state(config, int(value))
    if resolve == "depth":
        layers = spec.get("layers", {}).get(model)
        return layers is not None and set_probe_depth(config, float(value), layers)
    if resolve is not None:
        raise ValueError(f"Unknown level resolver {resolve!r}")
    if "scale" in spec:
        scaled = False
        for path in spec["scale"]:
            current = config.get(path)
            if isinstance(current, bool) or not isinstance(current, int | float):
                continue
            if isinstance(current, int):
                config[path] = max(1, int(round(current * value)))
            else:
                config[path] = _round(current * value)
            scaled = True
        if not scaled:
            raise ValueError(f"None of {spec['scale']} is set in the config to scale")
        return True
    if "set" in spec:
        for path in spec["set"]:
            config[path] = value
        return True
    if isinstance(value, tp.Mapping):
        for path, field_value in value.items():
            config[path] = field_value
        return True
    raise ValueError(f"Level {value!r} needs scale, set or resolve in its axis")


def sensitivity_configs(
    axis: str,
    configs: tp.Sequence[ConfDict],
    kind: ModelKind,
    model: str | None = None,
) -> list[ConfDict]:
    """The configs of the levels of sensitivity *axis* for one model (of CLI name
    *model*): copies of its default *configs* on their first seed, with each level
    applied, tagged with ``sweep_axis`` and ``sweep_level``. Empty when the axis does
    not apply to the model's *kind* or, with a warning, to any of its configs."""
    spec = load_axis(axis)
    if not configs or kind not in spec.get("applies_to", tp.get_args(ModelKind)):
        return []
    seed = configs[0].get("seed")
    out = []
    for label, value in spec["levels"].items():
        if value == DEFAULT_LEVEL:
            continue
        for config in configs:
            if config.get("seed") != seed:
                continue
            level = config.copy()
            if not apply_level(spec, level, value, model):
                continue
            level["sweep_axis"] = axis
            level["sweep_level"] = str(label)
            out.append(level)
    if not out:  # once per axis and model
        warnings.warn(f"Sensitivity axis {axis!r} has no level for {model!r}")
    return out


def _steps(step: tp.Any) -> list[tp.Any]:
    """The steps of a chain, or the step itself."""
    if step is None:
        return []
    return list(step._step_sequence()) if hasattr(step, "_step_sequence") else [step]


def experiment_perturbation(experiment: "Experiment") -> tuple[str | None, float | None]:
    """Degradation axis and x-value of *experiment*, or ``(None, None)``, read off
    the config values the axes set."""
    data = experiment.data
    for step in _steps(data.study):
        if isinstance(step, transforms.SubsampleTrainVal):
            return "train_qty", step.fraction
    pipeline = getattr(data.neuro, "pipeline", None) or {}
    for step in [*_steps(data.neuro.batch_transform), *pipeline.values()]:
        if isinstance(step, transforms.NoiseInjection):
            return "snr", step.target_snr_db
        if isinstance(step, transforms.SpatialSubset):
            return "spatial", step.fraction
    positions = data.channel_positions
    for step in _steps(None if positions is None else positions.batch_transform):
        if isinstance(step, transforms.ChannelSubset):
            return "channels", step.n
    return None, None


def robustness_score(
    xs: npt.ArrayLike,
    ys: npt.ArrayLike,
    higher_is_better: bool = True,
    log_x: bool = False,
) -> float:
    """Area under the retention curve: scores relative to the largest-x anchor.

    ``x`` is rescaled to ``[0, 1]``, so a flat curve scores 1 and a drop with
    perturbation less. ``nan`` when the anchor scores 0. With ``log_x`` the area
    is taken over ``log(x)``, so that each decade of a log-spaced axis weighs the
    same, rather than the near-clean levels taking most of the area.
    """
    order = np.argsort(xs)
    x, y = np.asarray(xs, float)[order], np.asarray(ys, float)[order]
    if y[-1] == 0:
        return float("nan")
    retention = y / y[-1] if higher_is_better else y[-1] / y
    if log_x:
        x = np.log(x)
    if x[-1] == x[0]:
        return float(np.mean(retention))
    return float(np.trapezoid(retention, (x - x[0]) / (x[-1] - x[0])))


def _curves(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    task_metrics: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seed-averaged score per degradation level, with its normalized ``norm_score``
    clipped to ``[0, 1]``, and the same per seed, unclipped.

    *task_metrics* replaces the loss's headline metric for the tasks it names.
    """
    rows = []
    for result in results:
        metric = task_metrics.get(
            result["task_name"], loss_to_metric_mapping.get(result["loss"]["name"])
        )
        if result.get("perturb_axis") is None or metric not in result:
            continue
        scale = 100.0 if metric in tables.SCALE_TO_PERCENT else 1.0
        rows.append(
            {
                "axis": result["perturb_axis"],
                "task_name": result["task_name"],
                "dataset": result["dataset_name"],
                "space": result.get("space_name") or "",
                "brain_model_name": result["brain_model_name"],
                "variant": result.get("model_variant", ""),
                "metric": metric,
                "x": result["perturb_value"],
                "seed": result.get("seed"),
                "score": result[metric] * scale,
            }
        )
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    # one Handcrafted model across items, as on the leaderboard
    df = tables._collapse_feature_based_baselines(pd.DataFrame(rows))
    handcrafted = df["brain_model_name"] == tables._FEATURE_BASED_LABEL
    df.loc[handcrafted, "variant"] = ""
    df = df.rename(columns={"task_name": "task", "brain_model_name": "model"})
    keys = ["axis", "task", "dataset", "space", "model", "variant", "metric", "x"]
    curves = df.groupby(keys, dropna=False, as_index=False).agg(score=("score", "mean"))
    # floor and ceiling of each task and dataset, whatever the space, as on the
    # leaderboard: the Dummy reads no brain data, so its floor holds in the spaces
    # it did not run in (e.g. the parcellations of the fMRI foundation models)
    curve_items, seed_items = (
        frame["axis"] + "|" + frame["task"] + "/" + frame["dataset"]
        for frame in (curves, df)
    )
    named = curves.assign(
        display=curves["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m)),
        item=curve_items,
    )
    # each model's least-perturbed level, averaged over its spaces
    top = named.groupby(["item", "display"])["x"].transform("max")
    anchors = named[named["x"] == top]
    values = anchors.pivot_table(index="item", columns="display", values="score")
    bounds = compute_task_bounds(values, named.groupby("item")["metric"].first())
    floors, ceilings = ({item: b[i] for item, b in bounds.items()} for i in (0, 1))
    for frame, items in ((curves, curve_items), (df, seed_items)):
        frame["norm_score"] = apply_task_norm(
            frame["score"],
            items.map(floors).to_numpy(float),
            items.map(ceilings).to_numpy(float),
        )
    curves["norm_score"] = curves["norm_score"].clip(0.0, 1.0)
    if curves["norm_score"].isna().all():
        LOGGER.warning("No dummy baseline to normalize the sweep on: add '-m dummy'.")
    return curves, df


def aggregate_perturbations(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    output_dir: str | Path,
    device: str | None = None,
) -> pd.DataFrame:
    """Write the degradation curves, robustness scores and plots to ``<output_dir>/perturb``.

    Returns the robustness scores, one row per axis, task, dataset, space, model
    and variant, ``nan`` for a curve missing some of the levels of its axis
    fragment; their per-model means go to ``perturb_model_scores.csv``. *device*
    selects its per-task headline metrics
    (:data:`~neuralbench.plots._constants.DEVICE_TASK_METRICS`).
    """
    task_metrics = DEVICE_TASK_METRICS.get(device or "", {})
    curves, per_seed = _curves(results, loss_to_metric_mapping, task_metrics)
    if curves.empty:
        LOGGER.info("No perturbation results to aggregate.")
        return curves
    out_dir = Path(output_dir) / "perturb"
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["axis", "task", "dataset", "space", "model", "variant", "metric"]
    specs = {axis: load_axis(str(axis)) for axis in curves["axis"].unique()}
    log_x = {axis: bool(spec.get("log_x")) for axis, spec in specs.items()}
    levels = {axis: {float(x) for x in spec[spec["x"]]} for axis, spec in specs.items()}
    rows, incomplete = [], []
    for key, g in curves.groupby(keys, dropna=False):
        # without its anchor or end levels, a curve is scored on another scale
        if set(g["x"].astype(float)) != levels[key[0]]:
            incomplete.append("/".join(map(str, key[:5])))
            rows.append((*key, np.nan, np.nan))
            continue
        higher = METRIC_HIGHER_IS_BETTER.get(str(key[-1]), True)
        rows.append(
            (
                *key,
                robustness_score(g["x"], g["score"], higher, log_x=log_x[key[0]]),
                robustness_score(g["x"], g["norm_score"], log_x=log_x[key[0]]),
            )
        )
    if incomplete:
        LOGGER.warning(
            "No robustness score for %d curve(s) missing levels: %s",
            len(incomplete),
            ", ".join(incomplete),
        )
    scores = pd.DataFrame(rows, columns=[*keys, "robustness", "robustness_norm"])
    for axis, axis_df in curves.groupby("axis"):
        axis_df.to_csv(out_dir / f"perturb_{axis}_curve.csv", index=False)
        _plot_axis(str(axis), axis_df, out_dir)
    scores.to_csv(out_dir / "perturb_scores.csv", index=False)
    per_model = scores.groupby(["axis", "model", "variant"], dropna=False, as_index=False)
    per_model.agg(
        robustness=("robustness", "mean"),
        robustness_norm=("robustness_norm", "mean"),
        n_items=("robustness", "count"),
    ).to_csv(out_dir / "perturb_model_scores.csv", index=False)
    if per_seed["norm_score"].notna().any():
        for subscore in tp.get_args(capability.Subscore):
            summary = capability.compute_capability_scores(
                per_seed, specs, subscore, device
            )
            if not summary.empty:
                capability.save_capability_leaderboard(summary, out_dir, subscore)
                capability.plot_capability_dotplot(summary, out_dir, subscore)
    LOGGER.info("Saved perturbation curves and scores to %s", out_dir)
    return scores


def _plot_axis(axis: str, axis_df: pd.DataFrame, out_dir: Path) -> None:
    """Score vs level per model, averaged over items on the normalized scale if any."""
    spec = load_axis(axis)
    column = "norm_score" if axis_df["norm_score"].notna().any() else "score"
    n_variants = axis_df.groupby("model")["variant"].nunique()
    several = set(n_variants.index[n_variants > 1])
    fig, ax = plt.subplots(figsize=(6, 4))
    for (model, variant), model_df in axis_df.groupby(["model", "variant"]):
        curve = model_df.groupby("x")[column].mean()
        label = f"{model} ({variant})" if model in several else str(model)
        ax.plot(curve.index, curve.to_numpy(), marker="o", label=label)
    ax.set(xlabel=spec.get("label", axis), ylabel=column, title=f"Robustness: {axis}")
    if spec.get("log_x"):
        ax.set_xscale("log")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(out_dir / f"perturb_{axis}.png", dpi=150)
    plt.close(fig)
