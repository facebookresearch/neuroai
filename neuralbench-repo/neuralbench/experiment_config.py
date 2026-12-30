# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Config assembly: the per-experiment configs of a benchmark selection, from the YAML
defaults, task, dataset, space and model configs, mode overlays and grids."""

import collections
import functools
import logging
import os
import re
import shutil
import typing as tp
from itertools import product
from pathlib import Path
from types import EllipsisType
from warnings import warn

import torch
import yaml
from exca import ConfDict
from exca.steps import backends

# registers the config classes named in YAML configs (baselines, metrics, encoders)
from neuralbench import baselines, external, metrics, transforms, utils  # noqa: F401
from neuralbench.config_manager import (
    _ensure_initialized,
    get_config,
    get_default_config_path,
    resolve_cluster,
)
from neuralbench.registry import (
    ALL_DOWNSTREAM_WRAPPERS,
    BASELINE_MODELS,
    CLASSIC_MODELS,
    DATASET_INCOMPATIBLE_MODELS,
    DEBUG_STUDY_QUERIES,
    DEFAULT_DOWNSTREAM_WRAPPER,
    DEFAULTS_DIR,
    DEVICE_CLASSIC_MODELS,
    DEVICE_LABELS,
    DOWNSTREAM_WRAPPER_GROUPS,
    POOLED_SOURCE,
    _dataset_label,
    _device_space_paths,
    _expand_models,
    _resolve_dataset_stem,
    _resolve_selection,
    _resolve_spaces,
    _resolve_task_dir,
    _task_datasets,
    _task_variant_paths,
    _validate_inputs,
    load_default_config,
    load_model_config,
    load_yaml_config,
    source_label,
    source_studies,
)
from neuralset.events.study import _resolve_study

if tp.TYPE_CHECKING:
    from neuralbench.sweep import ModelKind

LOGGER = logging.getLogger(__name__)

#: A registered model name, an inline config dict (:mod:`neuralbench.evaluate`),
#: or ``None`` for the default model of ``defaults/<device>/config.yaml``.
ModelSpec = str | dict[str, tp.Any] | None

# ---------------------------------------------------------------------------
# Mode overlays
# ---------------------------------------------------------------------------

#: The exca steps backend that runs like each ``MapInfra.cluster`` value.
_STEP_BACKENDS: dict[str | None, str] = {
    None: "Cached",
    "auto": "Auto",
    "local": "LocalProcess",
    "slurm": "Slurm",
    "debug": "SubmititDebug",
    "threadpool": "ThreadPool",
    "processpool": "ProcessPool",
}


def _set_infra_cluster(config: ConfDict, key: str, cluster: str | None) -> None:
    """Point the infra at *key* at *cluster*. A steps backend's class is its cluster: it is
    swapped, once, for the matching class, keeping only the fields that class accepts."""
    infra = config.get(key, {})
    if infra is None:  # an uncached extractor
        return
    if "backend" not in infra:  # deprecated: MapInfra extractors
        config[f"{key}.cluster"] = cluster
        return
    backend = backends.Backend(**infra).derive(backend=_STEP_BACKENDS[cluster])
    dump = backend.model_dump(mode="json", exclude_defaults=True)
    config[key] = {ConfDict.ops.REPLACE: True, **dump}


def apply_cluster(config: ConfDict, cluster: str | None) -> None:
    """Point the run and its extractor / target caches at *cluster*, together: ``None``
    computes in-process, ``"auto"`` on SLURM when there is one, else in-process."""
    cluster = resolve_cluster(cluster)
    config["infra.cluster"] = cluster
    if "data" in config:
        _set_infra_cluster(config, "data.neuro.infra", cluster)
    target_cfg = config.get("data", {}).get("target", {})
    if isinstance(target_cfg, dict) and "infra" in target_cfg:
        _set_infra_cluster(config, "data.target.infra", cluster)


def _apply_debug_overlay(config: ConfDict) -> None:
    """Apply debug-mode overrides: disable SLURM/W&B, reduce epochs and batches."""
    LOGGER.info("--- RUNNING IN DEBUG MODE ---")
    config["wandb_config"] = None
    config["infra.gpus_per_node"] = 1
    config["infra.tasks_per_node"] = 1
    config["infra.slurm_use_srun"] = False
    if "data" in config:
        config["data.batch_size"] = 8
        config["trainer_config"] = {
            "strategy": "auto",
            "n_epochs": 2,
            "limit_train_batches": 5,
            "limit_val_batches": 5,
        }
        config["lightning_optimizer_config.scheduler"] = None
        config["data.num_workers"] = 0
        source = config["data.study.source"]
        if source["name"] == POOLED_SOURCE:  # each pooled study its own subset
            for key, study in source["steps"].items():
                config[f"data.study.source.steps.{key}.query"] = DEBUG_STUDY_QUERIES.get(
                    study["name"], None
                )
        else:
            config["data.study.source.query"] = DEBUG_STUDY_QUERIES.get(
                source["name"], None
            )


def _apply_prepare_overlay(config: ConfDict) -> None:
    """Apply prepare-mode overrides: single run to warm the preprocessing cache."""
    LOGGER.info("--- RUNNING SINGLE EXPERIMENT TO PREPARE CACHE ---")
    config["infra.gpus_per_node"] = 1
    config["infra.tasks_per_node"] = 1
    config["infra.slurm_use_srun"] = False
    if "trainer_config" in config:
        config["trainer_config"] = {
            "n_epochs": 1,
            "limit_train_batches": 1,
            "limit_val_batches": 1,
        }
    if config["wandb_config"] is not None:
        config["wandb_config.name"] = "prepare"


#: ``--cv`` schemes, as :class:`~neuralset.events.transforms.CrossValidationSplit`
#: parameters over the trigger events.  They give the folds of MOABB's
#: cross-subject, cross-session and within-session splitters.
CV_SCHEMES: dict[str, dict[str, tp.Any]] = {
    "cross_subject": {"split_by": "subject"},
    "cross_session": {"split_by": "session", "within": ["subject"]},
    "within_session": {
        "split_by": "_index",
        "within": ["subject", "session"],
        "n_folds": 5,
    },
}


def _mentions_split(value: tp.Any) -> bool:
    """Whether a step's fields name the ``split`` column, e.g. in a query."""
    if isinstance(value, str):
        return re.search(r"\bsplit\b", value) is not None
    if isinstance(value, tp.Mapping):
        return any(map(_mentions_split, value.values()))
    return isinstance(value, list | tuple) and any(map(_mentions_split, value))


def _is_split(step: tp.Mapping[str, tp.Any]) -> bool:
    return str(step.get("name")).endswith("Split")


def _writes_split(step: tp.Mapping[str, tp.Any]) -> bool:
    """Whether a step, given with its default fields, assigns the ``split`` column."""
    default = "split" if _is_split(step) else None
    return "split" in (step.get("column"), step.get("col_name", default))


def _order_cv_steps(config: ConfDict, cv: str) -> list[str]:
    """Move the split of ``data.study`` after the steps that do not depend on it, as
    the folds are drawn from the events these leave or create; return the other later
    steps, which read the split. A later ``*Split`` that redraws it, e.g. validation
    from the training set, is replaced with it; any other step that rewrites it raises:
    what it holds out (e.g. music pieces) would overwrite the folds."""
    from neuralset.events.study import EventsTransform

    steps = config["data.study"]
    names = list(steps)
    position = names.index("split")
    later = names[position + 1 :]
    # with the defaults, e.g. col_name="split"
    dumps = {k: EventsTransform(**steps[k]).model_dump() for k in later}
    redraws = [k for k in later if _writes_split(dumps[k]) and _is_split(steps[k])]
    later = [k for k in later if k not in redraws]
    if writers := [k for k in later if _writes_split(dumps[k])]:
        raise ValueError(
            f"--cv {cv} cannot run on {config.get('task_name')}: its steps {writers} "
            "rewrite the split after it is drawn, and would overwrite the folds"
        )
    readers = [i for i, k in enumerate(later) if _mentions_split(dumps[k])]
    first = readers[0] if readers else len(later)
    order = [*names[:position], *later[:first], "split", *later[first:]]
    config["data.study"] = {"=replace=": True, **{k: steps[k] for k in order}}
    return later[first:]


def _cv_split_params(config: ConfDict, cv: str) -> dict[str, tp.Any]:
    """The ``CrossValidationSplit`` parameters of scheme *cv*: validation keeps the
    task split's ratio and seed, except for the ratio of a ``PredefinedSplit``, which
    is one of the training set only; the within-session k-fold is stratified by the
    split's ``stratify_by``, else by the class the trials are labelled with."""
    split = config["data.study"].get("split") or {}
    target = config["data"].get("target") or {}
    trigger = config["data.trigger_event_type"]
    ratio, seed = split.get("valid_split_ratio"), split.get("valid_random_state")
    if ratio is None or split.get("name") == "PredefinedSplit":
        ratio = 0.2
    params: dict[str, tp.Any] = {
        "event_types": trigger,
        "valid_split_ratio": ratio,
        "valid_random_state": 33 if seed is None else seed,
        **CV_SCHEMES[cv],
    }
    if "n_folds" in params:
        field = target.get("event_field")
        labelled = (
            target.get("name") == "LabelEncoder"
            and target.get("event_types") == trigger
            and isinstance(field, str)
        )
        params["stratify_by"] = split.get("stratify_by") or (field if labelled else None)
    return params


def _apply_cv_overlay(config: ConfDict, cv: str) -> int:
    """Replace the task's split with the *cv* scheme; return its number of folds.

    The folds are counted on the study's events, loaded as each fold's run loads
    them, so every dataset gets its own fold axis.
    """
    import neuralset as ns
    from neuralset.events import transforms as _transf
    from neuralset.events.study import EventsTransform

    params = _cv_split_params(config, cv)
    readers = _order_cv_steps(config, cv)
    config["data.study.split"] = {
        "=replace=": True,
        "name": "CrossValidationSplit",
        **params,
    }
    steps = config["data.study"]
    names = list(steps)
    before = collections.OrderedDict((k, steps[k]) for k in names[: names.index("split")])
    events = ns.Chain(steps=before).run()
    n_folds = _transf.CrossValidationSplit(**params).get_n_splits(events)
    if not n_folds:
        study = config["data.study.source.name"]
        raise ValueError(f"--cv {cv} gives no fold on the events of {study}")
    # the steps that read the split can drop all the trials of a set: say so now, not
    # after the fold has trained
    for fold in range(n_folds if readers else 0):
        out = _transf.CrossValidationSplit(**params, fold=fold).run(events)
        for name in readers:
            out = EventsTransform(**steps[name]).run(out)
        sets = set(out.loc[out.type == params["event_types"], "split"])
        if empty := sorted({"train", "val", "test"} - sets):
            raise ValueError(
                f"--cv {cv} leaves no {empty} trials in fold {fold} of "
                f"{config.get('task_name')} after its steps {readers}"
            )
    return n_folds


def _apply_mode_cluster(
    config: ConfDict,
    *,
    debug: bool,
    prepare: bool,
    cluster: str | None | EllipsisType = ...,
) -> None:
    """Point *config* at its final cluster, once, after the mode overlays.

    *cluster* defaults to ``CLUSTER`` with *prepare*, to in-process with *debug*,
    and otherwise leaves *config* as it is.
    """
    if cluster is ...:
        if not (debug or prepare):
            return
        cluster = get_config().get("CLUSTER", "auto") if prepare else None
    apply_cluster(config, cluster)


_DOCS = "https://facebookresearch.github.io/neuroai/stable/neuralbench/"
_MANUAL_DOWNLOAD_DOCS = f"{_DOCS}run_benchmark.html#manual-download-datasets"


def _download_dataset(config: ConfDict, skip_errors: bool = False) -> bool:
    """Download the study (or each pooled study) of *config*; with *skip_errors*, a
    failure (typically a manual step) is logged instead of raised. Returns whether
    every study downloaded."""
    LOGGER.info("--- DOWNLOADING DATASET ---")
    import neuralset as ns

    downloaded = True
    for study_dict in source_studies(config["data"]["study"]["source"]):
        study_dict["path"] = Path(study_dict["path"]) / study_dict["name"]
        try:
            study = ns.Study(**study_dict)
            # a study may file itself one level down (MOABB: DATA_DIR/moabb/<name>)
            if study.path.parent.parent.is_dir():
                study.path.parent.mkdir(exist_ok=True)
            study.download()
        except Exception as error:
            if not skip_errors:
                raise
            LOGGER.warning(
                "Skipping %s (%s), %s: %s (datasets with a manual step: %s)",
                study_dict["name"],
                config.get("task_name"),
                type(error).__name__,
                error,
                _MANUAL_DOWNLOAD_DOCS,
            )
            downloaded = False
    return downloaded


class UnreleasedDatasetError(ImportError):
    """Every selected dataset reads a study that no installed package defines."""


def _study_defined(name: str) -> bool:
    """Whether an installed package defines the study *name* (neuralset's lookup)."""
    try:
        return _resolve_study(name) is not None
    except ImportError as error:
        if error.name is not None:  # a study module failed to import: not a missing study
            raise
        return False


def _drop_unreleased(
    device: str, selection: dict[str, list[str | None]]
) -> dict[str, list[str | None]]:
    """*selection* without the datasets whose study no installed package defines, i.e.
    whose loader is not released yet: one warning lists them, an error if none is left."""
    defined = functools.cache(_study_defined)
    kept: dict[str, list[str | None]] = {}
    dropped: list[tuple[str, str]] = []
    for task_name, datasets in selection.items():
        pairs = _task_datasets(device, task_name)
        studies = {stem: name.split("+") for name, stem in pairs}  # pooled: A+B
        for dataset in datasets:
            stem = dataset  # None (the default) or a stem, as suites and "all" give them
            if dataset is not None and dataset not in studies:  # a study name
                stem = _resolve_dataset_stem(device, task_name, dataset)
            missing = [name for name in studies[stem] if not defined(name)]
            if missing:
                dropped.append((task_name, "+".join(missing)))
            else:
                kept.setdefault(task_name, []).append(dataset)
    if not dropped:
        return selection
    bench = f"NeuralBench-{DEVICE_LABELS.get(device, device.upper())}"
    see = f"see {_DOCS}run_benchmark.html#tasks-datasets-and-suites"
    if not kept and len(dropped) == 1:
        ((task_name, study_name),) = dropped
        if not task_name.startswith("_"):  # an unvalidated task has no page
            see = f"see {_DOCS}tasks/{device}/{task_name}.html"
        raise UnreleasedDatasetError(
            f"{bench} task {task_name!r}: its dataset {study_name} is not released yet "
            f"(its loader is not in the installed packages); {see}"
        )
    items = ", ".join(f"{task_name} ({study_name})" for task_name, study_name in dropped)
    message = (
        f"{bench} dataset(s) not released yet (their loaders are not in the installed "
        f"packages): {items}; {see}"
    )
    if not kept:
        raise UnreleasedDatasetError(message)
    warn(f"Skipping {len(dropped)} {message}")
    return kept


# ---------------------------------------------------------------------------
# Config merging
# ---------------------------------------------------------------------------


def merge_task_config(
    device: str,
    task_name: str,
    dataset: str | None = None,
    base: ConfDict | None = None,
) -> ConfDict:
    """Layer a task config, and an optional dataset variant, over *base*, by default
    :func:`~neuralbench.registry.load_default_config`."""
    config = ConfDict(load_default_config(device)) if base is None else base.copy()
    task_config_fname = _resolve_task_dir(device, task_name) / "config.yaml"
    config.update(load_yaml_config(task_config_fname))
    if dataset is not None:
        _merge_dataset_config(config, device, task_name, dataset)
    return config


def _merge_dataset_config(
    config: ConfDict, device: str, task_name: str, dataset: str
) -> None:
    """Layer the ``datasets/`` variant that *dataset* selects over *config*, in place
    (none for the task's default study)."""
    stem = _resolve_dataset_stem(device, task_name, dataset)
    if stem is None:
        return
    source_defaults = {k: config["data.study.source"][k] for k in ("path", "infra")}
    config.update(
        load_yaml_config(_task_variant_paths(device, task_name, "datasets")[stem])
    )
    # =replace= may wipe source; restore default path/infra
    for k, v in source_defaults.items():
        config["data.study.source"].setdefault(k, v)
    label = _dataset_label(device, task_name, dataset)
    if label != source_label(config["data.study.source"]):
        config["dataset_name"] = label


def _carry_neuro_offset(
    config: ConfDict, variant: ConfDict, overlay: dict[str, tp.Any]
) -> None:
    """Give a space that replaces ``data.neuro`` the task's delay (an ``FmriPipeline``'s
    crop offset) and ``allow_missing``, unless the space sets them."""
    own = ConfDict(overlay).flat()
    if not own.get("data.neuro.=replace="):
        return
    key = "data.neuro.offset"
    if variant.get("data.neuro.name") == "FmriPipeline":
        key = "data.neuro.pipeline.crop.offset"
    carried = {key: config.get("data.neuro.offset")}
    carried["data.neuro.allow_missing"] = config.get("data.neuro.allow_missing")
    for name, value in carried.items():
        if value is not None and name not in own:
            variant[name] = value


def _space_variants(
    config: ConfDict,
    device: str,
    task_name: str,
    spaces: list[str | None] | None,
    dataset_variant: bool = False,
) -> dict[str | None, ConfDict]:
    """Split *config* into one config per ``space_name`` it runs in.

    Pops the dataset's ``default_space`` (what ``None`` selects) and
    ``available_spaces`` (the shared spaces it offers) and the model's
    ``compatible_spaces``. The task's own ``spaces/`` files, written for its default
    study, are not offered to a ``datasets/`` variant (*dataset_variant*). A space's
    file (the task's, else ``defaults/<device>/spaces/``) is layered over *config*.
    """
    default_space = config.pop("default_space", None)
    compatible = config.pop("compatible_spaces", None)
    if compatible == "all":
        compatible = None
    available = config.pop("available_spaces", None)
    if spaces is None:
        spaces = [None]
    named = [s for s in spaces if s is not None and s != default_space]
    task_files = (
        {} if dataset_variant else _task_variant_paths(device, task_name, "spaces")
    )
    space_files = {**_device_space_paths(device), **task_files}
    declared = available is not None
    available = list(task_files) + [s for s in available or [] if s not in task_files]
    unavailable = sorted(s for s in named if s not in available)
    if unavailable:
        # undeclared, the only unavailable spaces are shared ones the task never listed
        if declared:
            study = source_label(config["data.study.source"])
            warn(f"Skipping space(s) {unavailable}, not available for {study}")
        spaces = [s for s in spaces if s not in unavailable]
    variants: dict[str | None, ConfDict] = {}
    for space in spaces:
        if space is None:
            space = default_space
        if space in variants:
            continue
        if space is None:
            variants[space] = config
            continue
        variant = config.copy()
        if space in space_files:
            overlay = load_yaml_config(space_files[space])
            variant.update(overlay)
            _carry_neuro_offset(config, variant, overlay)
        if "filter_fmri_space" not in variant["data.study"]:
            raise ValueError(
                f"Space {space!r} of {device}/{task_name} does not say which fMRI "
                "volume it reads: add a filter_fmri_space QueryEvents study step to "
                "the task config.yaml or datasets/<Study>.yaml"
            )
        variant["space_name"] = space
        variants[space] = variant
    # an unlabelled base config is not gated
    skipped = sorted(
        s
        for s in variants
        if s is not None and compatible is not None and s not in compatible
    )
    if skipped:
        warn(f"Skipping space(s) {skipped}, outside compatible_spaces {compatible}")
    return {s: c for s, c in variants.items() if s not in skipped}


def _expand_grid(
    config: ConfDict, grid: ConfDict, device: str, short_run: bool = False
) -> list[ConfDict]:
    """One config per point of *grid* over *config*, and per ``_adaptation_overlay``."""
    from neuralbench.sweep import resolve_task_levels

    flat_grid = grid.flat()
    # multi-key presets, merged whole: flattening them would drop their =replace= keys
    flat_grid.pop("_adaptation_overlay", None)
    overlays = grid.get("_adaptation_overlay", [None])
    configs = []
    for values, overlay in product(product(*flat_grid.values()), overlays):
        updated_config = config.copy()
        updated_config.update(dict(zip(flat_grid, values)))
        if overlay is not None:
            updated_config.update(overlay)
            # re-null: the short debug / prepare runs end inside OneCycleLR's warmup
            # (pct_start div-by-zero) and before TwoPhaseCosine's unfreeze step
            if short_run:
                updated_config["lightning_optimizer_config.scheduler"] = None
        resolve_task_levels(updated_config, config, device)
        configs.append(updated_config)
    return configs


def _set_window_samples(config: ConfDict) -> None:
    """Give FmriMlp, which reads a fixed number of samples per window, the window's count at
    a fixed fMRI rate: ``round(data.duration * rate)``. At native rates it keeps
    ``brain_model_config.n_repetition_times``, a task's count at its TR."""
    if config.get("brain_model_config.name") != "FmriMlp":
        return
    key = "data.neuro.frequency"
    if config.get("data.neuro.name") == "FmriPipeline":
        key = "data.neuro.pipeline.resample.frequency"
    rate = config.get(key)
    if isinstance(rate, int | float) and rate > 0:
        config["brain_model_config.n_repetition_times"] = round(
            config["data.duration"] * rate
        )


def prepare_task_configs(
    config: ConfDict,
    grid: ConfDict,
    device: str,
    task_name: str,
    use_task_grid: bool,
    debug: bool,
    force: bool,
    prepare: bool,
    download: bool,
    models: tp.Sequence[ModelSpec],
    datasets: list[str | None] | None = None,
    spaces: list[str | None] | None = None,
    quiet: bool = False,
    retry: bool = False,
    max_neuro_hours_per_epoch: float | None = None,
    cv: str | None = None,
    cluster: str | None | EllipsisType = ...,
    skip_download_errors: bool = False,
) -> list[ConfDict]:
    """The configs of *task_name* over *config*, per model, dataset, space and *grid*
    point; arguments as for :func:`build_experiment_configs`."""
    if not quiet:
        LOGGER.info("=== PREDICTING %s FROM %s ===", task_name, device)
    task_grid = _resolve_task_dir(device, task_name) / "grid.yaml"
    if use_task_grid and not (debug or prepare) and task_grid.exists():
        grid = grid.copy()  # the caller's grid serves its other tasks too
        grid.update(load_yaml_config(task_grid))
    if not quiet:
        LOGGER.info("Grid:\n%s", yaml.dump(grid.flat(), default_flow_style=None).rstrip())
    config = merge_task_config(device, task_name, base=config)

    configs = []
    for model in models:
        exp_config = config.copy()
        model_spaces = spaces
        model_positions = None
        if model is not None:
            # A dict is an inline config: out-of-tree models reach the
            # benchmark through neuralbench.evaluate and have no models/*.yaml.
            if isinstance(model, dict):
                model_config = model
                label = model.get("brain_model_name", "inline config")
            else:
                model_config = load_model_config(model)
                label = model
            if "compatible_spaces" not in model_config and config.get("default_space"):
                raise ValueError(
                    f"Model {label!r} must declare compatible_spaces (a list, or "
                    f"'all') to run on {device}/{task_name}, which defines spaces"
                )
            if not quiet:
                LOGGER.info("--- USING MODEL %s ---", label)
            # a model's default_space overrides the dataset's but, like any
            # requested space, only runs where the dataset offers it
            model_default = model_config.get("default_space")
            if spaces is None and model_default is not None:
                model_spaces = _resolve_spaces(device, task_name, model_default)
            exp_config.update(
                {k: v for k, v in model_config.items() if k != "default_space"}
            )
            model_positions = ConfDict(model_config).get("data.channel_positions")

        for dataset_name in datasets or [None]:
            dataset_exp_config = exp_config.copy()
            if dataset_name is not None:
                if not quiet:
                    LOGGER.info("~~~ USING DATASET: %s ~~~", dataset_name)
                _merge_dataset_config(dataset_exp_config, device, task_name, dataset_name)
            if isinstance(model, str) and device in DATASET_INCOMPATIBLE_MODELS:
                study = dataset_exp_config.get("data.study.source.name")
                if model in DATASET_INCOMPATIBLE_MODELS[device].get(study, ()):
                    warn(f"Skipping model {model!r} on {study}, which it cannot read")
                    continue
            if model_positions is not None and _has_no_positions(
                config, device, task_name, dataset_name
            ):
                dataset_exp_config["data.channel_positions"] = _zero_positions(
                    device, model_positions
                )

            is_variant = dataset_name is not None and (
                _resolve_dataset_stem(device, task_name, dataset_name) is not None
            )
            variants = _space_variants(
                dataset_exp_config,
                device,
                task_name,
                model_spaces,
                dataset_variant=is_variant,
            )
            for space_name, cell in variants.items():
                if space_name is not None and not quiet:
                    LOGGER.info("~~~ USING SPACE: %s ~~~", space_name)
                # run-level settings, after the model / dataset / space overlays
                cell["task_name"] = task_name
                _set_window_samples(cell)
                if cell.get("wandb_config") is not None:
                    cell["wandb_config.group"] = f"{device}/{task_name}"
                if max_neuro_hours_per_epoch is not None:
                    cell["max_neuro_hours_per_epoch"] = max_neuro_hours_per_epoch
                if debug:
                    _apply_debug_overlay(cell)
                if force or retry:
                    cell["infra.mode"] = "force" if force else "retry"
                if prepare:
                    _apply_prepare_overlay(cell)
                _apply_mode_cluster(cell, debug=debug, prepare=prepare, cluster=cluster)
                if not download:
                    cell_grid = grid
                    if cv is not None:
                        n_folds = _apply_cv_overlay(cell, cv)
                        cell_grid = grid.copy()
                        cell_grid["data.study.split.fold"] = (
                            [0] if debug or prepare else list(range(n_folds))
                        )
                    configs.extend(
                        _expand_grid(cell, cell_grid, device, debug or prepare)
                    )
                elif _download_dataset(cell, skip_download_errors):
                    configs.append(cell)

    return configs


def _has_no_positions(
    config: ConfDict, device: str, task_name: str, dataset: str | None
) -> bool:
    """Whether a task (and its *dataset* variant) sets no channel positions, before
    any model config: ``channel_positions: null``, e.g. no optode positions."""
    task_config = config.copy()
    if dataset is not None:
        _merge_dataset_config(task_config, device, task_name, dataset)
    return task_config.get("data.channel_positions") is None


def _zero_positions(device: str, model_positions: tp.Mapping[str, tp.Any]) -> dict:
    """The channel positions a model reading them gets on a dataset without any
    (``channel_positions: null``): its extractor over *device*'s defaults, every
    missing position read as 0, as NB-iEEG reads its contacts without one."""
    positions = ConfDict(load_default_config(device)).get("data.channel_positions")
    merged = ConfDict({"positions": dict(positions or {})})
    merged.update({"positions": dict(model_positions)})
    return {**merged["positions"], "zero_unknown": True, "unknown_recordings": True}


def _adapt_to_model(config: ConfDict, device: str) -> list[ConfDict]:
    """*config* as its brain model config class adapts it, if the class defines an
    ``adapt_neuralbench_config(config) -> list[ConfDict]`` classmethod: e.g. a model
    that builds from a checkpoint itself takes ``--checkpoint``
    (``pretrained_weights_fname``) into its own config, one config per checkpoint.
    The degradation steps of a sweep follow the adapted extractor."""
    from neuralbench.sweep import follow_extractor
    from neuraltrain.models.base import BaseModelConfig

    name = config.get("brain_model_config.name")
    model_class = BaseModelConfig._get_discriminated_subclasses().get(name)
    adapt = getattr(model_class, "adapt_neuralbench_config", None)
    if adapt is None:
        return [config]
    cells = adapt(config)
    for cell in cells:
        follow_extractor(cell, device)
    return cells


def _adapts_a_backbone(model: str) -> bool:
    """Whether *model*'s config describes how to adapt a pretrained backbone."""
    config = load_model_config(model)
    wrapper = config.get("downstream_model_wrapper") or {}
    # null (dummy), or setting nothing but the channel adapter (simpleconv_time_agg
    # on iEEG): no backbone; null-valued keys don't count
    return any(v is not None for k, v in wrapper.items() if k != "channel_adapter_config")


def _model_kind(model: ModelSpec) -> "ModelKind":
    """Whether *model* adapts a pretrained backbone, is trained from scratch, or is a
    baseline; an inline config (an out-of-tree model) is a backbone, as for ``-w``."""
    if isinstance(model, dict):
        return "foundation"
    if model is None:
        return "task_specific"
    if model in BASELINE_MODELS:  # every device's baselines
        return "baseline"
    return "foundation" if _adapts_a_backbone(model) else "task_specific"


def _cannot_lora(config: ConfDict) -> bool:
    """Whether *config* sets LoRA but no target modules: ``DownstreamWrapper`` raises."""
    wrapper = config.get("downstream_model_wrapper") or {}
    lora = wrapper.get("lora_config")
    return lora is not None and not (
        lora.get("target_modules") or wrapper.get("lora_target_modules")
    )


def build_experiment_configs(
    device: str,
    task: str | list[str],
    *,
    model: str | list[str] | dict[str, tp.Any] | None = None,
    dataset: str | list[str] | None = None,
    space: str | list[str] | None = None,
    checkpoint: str | None = None,
    downstream_wrapper: str | list[str] | None = None,
    grid: bool = False,
    debug: bool = False,
    max_neuro_hours_per_epoch: float | None = None,
    force: bool = False,
    retry: bool = False,
    prepare: bool = False,
    download: bool = False,
    quiet: bool = False,
    cv: str | None = None,
    cluster: str | None | EllipsisType = ...,
    sweep: list[str] | None = None,
) -> list[ConfDict]:
    """One experiment config per (task, dataset, space, model, grid point), for
    :func:`neuralbench.cli.run_benchmark` and :mod:`neuralbench.evaluate`.

    Arguments are those of :func:`~neuralbench.cli.run_benchmark`, except that *model*
    may also be the config dict of a model with no ``models/*.yaml``, and *cluster*,
    when given, is where every config runs instead of the mode's default.
    """
    _ensure_initialized()
    inline_model = model if isinstance(model, dict) else None
    _validate_inputs(device, task, None if inline_model else model, downstream_wrapper)  # type: ignore[arg-type]
    if not (debug or prepare or download):
        _warn_slurm_partition()
    _warn_unsupported_gpu()

    config = ConfDict(load_default_config(device))
    if not (config.get("wandb_config") or {}).get("host"):  # a blank host: no W&B
        config["wandb_config"] = None

    grid_conf = ConfDict(load_yaml_config(DEFAULTS_DIR / "grid.yaml"))
    if cv is not None and cv not in CV_SCHEMES:
        raise ValueError(f"cv must be one of {list(CV_SCHEMES)}, got {cv!r}")
    if prepare or debug or cv is not None:
        # under CV the folds are the replicates, so the reported spread is across folds
        grid_conf["seed"] = [grid_conf["seed"][0]]

    if checkpoint is not None:
        config["pretrained_weights_fname"] = checkpoint

    selected = (
        DEFAULT_DOWNSTREAM_WRAPPER if downstream_wrapper is None else downstream_wrapper
    )
    wrappers = [selected] if isinstance(selected, str) else list(selected)
    names = [n for w in wrappers for n in DOWNSTREAM_WRAPPER_GROUPS.get(w, [w])]
    overlays = [ALL_DOWNSTREAM_WRAPPERS[name] for name in dict.fromkeys(names)]

    selection = _drop_unreleased(device, _resolve_selection(device, task, dataset))

    # each degradation axis is its own grid fragment, not crossed with the others; a
    # sensitivity axis derives its levels from the default configs, which it runs too
    sweep_grids: list[ConfDict | None] = [None]
    sensitivity: list[str] = []
    if sweep:
        from neuralbench.sweep import (
            SEEDS,
            axis_kind,
            expand_axes,
            load_axis,
            load_sweep_grid,
        )

        axes = expand_axes(sweep)
        sensitivity = [a for a in axes if axis_kind(a) == "sensitivity"]
        for axis in sensitivity:
            devices = load_axis(axis).get("devices")
            if devices is not None and device not in devices:
                raise ValueError(f"Sweep axis {axis!r} is for {devices}, not {device!r}")
        degradation = [a for a in axes if a not in sensitivity]
        grids = [load_sweep_grid(axis) for axis in degradation]
        if not (prepare or debug or cv is not None):  # which keep one seed
            for axis_grid in grids:
                axis_grid["seed"] = list(SEEDS)
        sweep_grids = list(grids)
        if sensitivity:
            sweep_grids.insert(0, None)

    configs: list[ConfDict] = []
    # downloading several datasets: one needing a manual step is skipped, not fatal
    many_downloads = download and sum(len(d) for d in selection.values()) > 1
    task_iter: tp.Iterable[str] = selection
    if prepare and len(selection) > 1:
        from tqdm import tqdm

        task_iter = tqdm(selection, desc="Preparing tasks")

    for task_name in task_iter:
        # per task: all_baseline runs the task's own sklearn pipeline
        models: list[ModelSpec] = (
            [model]
            if model is None or isinstance(model, dict)
            else list(_expand_models(model, device, task_name))
        )
        datasets = selection[task_name]
        spaces = None if space is None else _resolve_spaces(device, task_name, space)
        # adaptation needs a pretrained backbone, which an out-of-tree model is assumed
        # to be: the other models get an overlay-free grid
        backbones = {m for m in models if isinstance(m, str) and _adapts_a_backbone(m)}
        if downstream_wrapper is None:
            # without -w, classic models keep their YAML read-out
            backbones -= set(DEVICE_CLASSIC_MODELS.get(device, CLASSIC_MODELS))
        adapted: list[ModelSpec] = [
            m for m in models if isinstance(m, dict) or m in backbones
        ]
        other_models = [m for m in models if m not in adapted]
        if not adapted and downstream_wrapper is not None:
            LOGGER.warning(
                "Adaptation wrappers requested (-w) but no selected model "
                "adapts a pretrained backbone for task %r; running without "
                "adaptation.",
                task_name,
            )
        model_groups: list[tuple[ConfDict, list[ModelSpec]]] = []
        if adapted:
            adapted_grid = grid_conf.copy()
            adapted_grid["_adaptation_overlay"] = overlays
            model_groups.append((adapted_grid, adapted))
        if other_models:
            model_groups.append((grid_conf, other_models))
        for (group_grid, group_models), sweep_grid in product(model_groups, sweep_grids):
            run_grid = group_grid.copy()
            if sweep_grid is not None:
                run_grid.update(sweep_grid)

            def task_configs(models: list[ModelSpec]) -> list[ConfDict]:
                return prepare_task_configs(
                    config.copy(),
                    run_grid,
                    device,
                    task_name,
                    grid,
                    debug,
                    force,
                    prepare,
                    download,
                    models,
                    datasets,
                    spaces,
                    quiet=quiet,
                    retry=retry,
                    max_neuro_hours_per_epoch=max_neuro_hours_per_epoch,
                    cv=cv,
                    cluster=cluster,
                    skip_download_errors=many_downloads,
                )

            if sweep_grid is not None or not sensitivity:
                configs.extend(task_configs(group_models))
                continue
            # the default point, then each sensitivity axis's levels, model by model
            from neuralbench.sweep import sensitivity_configs

            for m in group_models:
                default = task_configs([m])
                configs.extend(default)
                name = m if isinstance(m, str) else None
                for axis in sensitivity:
                    configs.extend(
                        sensitivity_configs(axis, default, _model_kind(m), name)
                    )
    if not download:
        configs = [c for config in configs for c in _adapt_to_model(config, device)]
    if inline_model is None:  # evaluate's overrides may name an inline model's targets
        skipped = [c for c in configs if _cannot_lora(c)]
        if skipped:
            LOGGER.info(
                "Skipping %d LoRA configs of %s: no lora_target_modules",
                len(skipped),
                sorted({c["brain_model_config.name"] for c in skipped}),
            )
            configs = [c for c in configs if not _cannot_lora(c)]
    if selection and not configs:
        raise ValueError("No experiment left for this selection; see the warnings above.")
    return configs


def _warn_slurm_partition() -> None:
    """Warn when SLURM is detected, jobs would be submitted to it (``CLUSTER`` is not
    null) and no partition is configured."""
    config = get_config()
    if config.get("CLUSTER", "auto") is None:
        return
    if not config.get("SLURM_PARTITION") and shutil.which("srun") is not None:
        config_path = os.environ.get("NEURALBENCH_CONFIG") or str(
            get_default_config_path()
        )
        warn(
            "SLURM is available on this machine but SLURM_PARTITION is not set "
            f"in your neuralbench config ({config_path}): training jobs go to the "
            "cluster's default partition and QOS. Set SLURM_PARTITION (and "
            f"SLURM_QOS or SLURM_ACCOUNT if your cluster needs them) in {config_path}, "
            'set "CLUSTER": null to run locally, or use --debug.'
        )


def _warn_unsupported_gpu() -> None:
    """Warn when a visible GPU is absent from the installed torch's arch list."""
    if not torch.cuda.is_available():
        return
    # Release wheels are SASS-only (no PTX JIT), so a device needs a listed
    # arch of its own major with minor <= its own.
    built = {
        (int(sm[:-1]), int(sm[-1]))
        for arch in torch.cuda.get_arch_list()
        if (sm := arch.removeprefix("sm_")).isdigit()
    }
    if not built:
        return
    try:
        capabilities = [
            torch.cuda.get_device_capability(index)
            for index in range(torch.cuda.device_count())
        ]
    except RuntimeError as error:
        # a driver too old for the wheel raises here; this check must not be
        # what surfaces it, since --download and --plot-cached never touch a GPU
        warn(
            f"Could not query the visible GPU(s) with torch {torch.__version__} "
            f"({error}). GPU runs will fail; to fix, install a torch build "
            "matching your driver, e.g. pip install --force-reinstall torch "
            "torchvision torchaudio --index-url "
            "https://download.pytorch.org/whl/cu126"
        )
        return
    warned: set[tuple[int, int]] = set()
    for index, capability in enumerate(capabilities):
        major, minor = capability
        if capability in warned or any(
            major == bmajor and minor >= bminor for bmajor, bminor in built
        ):
            continue
        warned.add(capability)
        # sm_50-sm_60 survive only in the CUDA 12.6 wheels; PyPI's default build
        # tracks the newest CUDA, which drops them.
        if capability < min(built):
            fix = (
                "reinstall from a CUDA 12.6 build, which still ships sm_50-sm_90: "
                "pip install --force-reinstall torch torchvision torchaudio "
                "--index-url https://download.pytorch.org/whl/cu126"
            )
        else:
            fix = "upgrade torch: pip install --upgrade torch torchvision torchaudio"
        warn(
            f"{torch.cuda.get_device_name(index)} has CUDA capability "
            f"sm_{major}{minor}, which torch {torch.__version__} was not built for "
            f"(built for {', '.join(f'sm_{a}{b}' for a, b in sorted(built))}). "
            f"GPU runs will fail; to fix, {fix}"
        )
