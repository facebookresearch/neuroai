# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Discovery, scanning, and validation of tasks, models, and datasets.

This module builds the module-level registries (``TASKS``, ``ALL_MODELS``,
``ALL_DATASETS``, etc.) at import time by scanning the ``tasks/`` and
``models/`` directories as well as any entry-point plugins.
"""

import functools
import importlib
import importlib.metadata
import importlib.resources
import json
import logging
import typing as tp
from pathlib import Path
from warnings import warn

import exca
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------


class _SafeIgnoreLoader(yaml.SafeLoader):
    """YAML loader that silently ignores ``!!python/*`` tags."""


_SafeIgnoreLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda loader, suffix, node: None,
)


def _make_include_loader(base_dir: Path, parent: type = yaml.Loader) -> type:
    """Create a YAML loader subclass that resolves ``!include`` relative to *base_dir*.

    A ``package:path`` include resolves within that installed package instead.
    """

    class IncludeLoader(parent):  # type: ignore[valid-type]
        pass

    def _include_constructor(loader: yaml.Loader, node: yaml.ScalarNode) -> tp.Any:
        include = loader.construct_scalar(node)
        package, sep, rel_path = include.partition(":")
        full_path = (
            importlib.resources.files(package) / rel_path if sep else base_dir / include
        )
        with full_path.open(encoding="utf8") as f:
            if full_path.name.endswith(".json"):
                return json.load(f)
            return yaml.load(f, Loader=IncludeLoader)

    IncludeLoader.add_constructor("!include", _include_constructor)
    return IncludeLoader


def load_yaml_config(fname: Path, safe: bool = False) -> dict[str, tp.Any]:
    """Load a YAML config file; *safe* ignores ``!!python/*`` tags instead of resolving them."""
    parent = _SafeIgnoreLoader if safe else yaml.Loader
    loader = _make_include_loader(Path(fname).parent, parent=parent)
    config = yaml.load(fname.read_text("utf8"), Loader=loader)
    if not isinstance(config, dict):
        raise ValueError(
            f"{fname} must hold a mapping, got {config!r}: "
            "write top-level 'key: value' pairs"
        )
    return config


# ---------------------------------------------------------------------------
# Study sources: one study, or several pooled (``ConcatStudies``)
# ---------------------------------------------------------------------------

#: ``data.study.source.name`` of a task pooling several studies
#: (:class:`neuralset.events.study.ConcatStudies`)
POOLED_SOURCE = "ConcatStudies"


def source_studies(source: tp.Mapping[str, tp.Any]) -> list[dict[str, tp.Any]]:
    """The study configs of a task's ``data.study.source``: the source itself, or
    the ``steps`` of a :data:`POOLED_SOURCE`, with its ``path`` and ``infra`` as
    defaults."""
    if source.get("name") != POOLED_SOURCE:
        return [dict(source)]
    defaults = {k: source[k] for k in ("path", "infra") if source.get(k) is not None}
    return [{**defaults, **study} for study in source["steps"].values()]


def source_label(source: tp.Mapping[str, tp.Any]) -> str:
    """The results label (``dataset_name``) of a task's ``data.study.source``: its
    study name, or the names of the pooled studies joined by ``+``."""
    return "+".join(study["name"] for study in source_studies(source))


# ---------------------------------------------------------------------------
# Entry-point discovery
# ---------------------------------------------------------------------------


@functools.cache
def _discover_entry_point_dirs(group: str) -> tuple[Path, ...]:
    """Import entry-point modules and return their package directories.

    Importing the module also triggers ``DiscriminatedModel`` class
    registration for any model configs defined there.
    """
    dirs: list[Path] = []
    for ep in importlib.metadata.entry_points(group=group):
        try:
            module = importlib.import_module(ep.value)
        except ImportError:
            logger.warning("Failed to import %s entry point: %s", group, ep.value)
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is not None:
            dirs.append(Path(module_file).resolve().parent)
    return tuple(dirs)


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
DEFAULTS_DIR = BASE_DIR / "defaults"
MODELS_DIR = BASE_DIR / "models"


# ---------------------------------------------------------------------------
# Task scanning
# ---------------------------------------------------------------------------

# subdirectories of ``tasks/`` and ``tasks/<device>/`` that are never devices or tasks
_NON_TASK_DIRS = frozenset({"__pycache__"})


def _roots(own: Path, name: str) -> list[Path]:
    """*own*, then the ``<name>/`` directory of each ``neuralbench.tasks`` plugin."""
    plugins = [d / name for d in _discover_entry_point_dirs("neuralbench.tasks")]
    return [own, *(p for p in plugins if p.is_dir())]


def _yaml_by_stem(dirs: tp.Iterable[Path]) -> dict[str, Path]:
    """Map each ``*.yaml`` stem of *dirs* to its file; earlier dirs win on collision."""
    paths: dict[str, Path] = {}
    for d in dirs:
        for f in sorted(d.glob("*.yaml")):
            paths.setdefault(f.stem, f)
    return paths


def _all_task_roots() -> list[Path]:
    return _roots(BASE_DIR / "tasks", "tasks")


def _scan_task_dirs(*, unvalidated: bool = False) -> dict[str, list[str]]:
    """Map each device folder of the task roots to its validated tasks, or with
    *unvalidated* to its ``_``-prefixed ones; a device without tasks maps to ``[]``."""
    tasks: dict[str, list[str]] = {}
    for root in _all_task_roots():
        for device_dir in root.iterdir():
            if (
                not device_dir.is_dir()
                or device_dir.name.startswith(".")
                or device_dir.name in _NON_TASK_DIRS
            ):
                continue
            device = device_dir.name
            names = [
                d.stem
                for d in device_dir.iterdir()
                if d.is_dir()
                and d.name not in _NON_TASK_DIRS
                and d.stem.startswith("_") == unvalidated
                # an empty folder, e.g. left behind by a deleted task, is no task
                and any(d.iterdir())
            ]
            tasks.setdefault(device, []).extend(names)
    return {k: sorted(set(v)) for k, v in tasks.items()}


def _resolve_task_dir(device: str, task_name: str) -> Path:
    """Find the task directory for *task_name* across all task roots."""
    for root in _all_task_roots():
        path = root / device / task_name
        if path.is_dir():
            return path
    raise FileNotFoundError(f"No task directory found for '{device}/{task_name}'")


def _task_variant_paths(
    device: str, task_name: str, kind: tp.Literal["datasets", "spaces"]
) -> dict[str, Path]:
    """Map each variant stem of *task_name* to its ``<kind>/<stem>.yaml``, across every
    task root: a plugin can add variants to a task another root ships."""
    return _yaml_by_stem(root / device / task_name / kind for root in _all_task_roots())


# ---------------------------------------------------------------------------
# Defaults discovery
# ---------------------------------------------------------------------------


def _all_defaults_roots() -> list[Path]:
    return _roots(DEFAULTS_DIR, "defaults")


def _device_space_paths(device: str) -> dict[str, Path]:
    """Map each space shared by *device*'s tasks to its ``defaults/<device>/spaces/<stem>.yaml``."""
    return _yaml_by_stem(root / device / "spaces" for root in _all_defaults_roots())


def _device_default_paths(device: str) -> list[Path]:
    """Every root's ``<root>/<device>/config.yaml``, neuralbench's own first."""
    paths = (root / device / "config.yaml" for root in _all_defaults_roots())
    return [path for path in paths if path.exists()]


def _build_suites() -> dict[str, dict[str, Path]]:
    """Map ``{device: {suite: path}}`` from every ``<root>/suites/<device>_<suite>.yaml``
    (e.g. ``eeg_lite.yaml``); earlier roots win on collision."""
    suites: dict[str, dict[str, Path]] = {}
    for root in _all_defaults_roots():
        for f in sorted((root / "suites").glob("*_*.yaml")):
            device, _, name = f.stem.partition("_")
            suites.setdefault(device, {}).setdefault(name, f)
    return suites


def load_suite(device: str, name: str) -> dict[str, tp.Any]:
    """Load *device*'s suite *name*: ``{name, version, device, description, evals}``.

    Each eval is a ``{task, dataset, category}`` mapping, with ``dataset`` a study name.
    """
    path = SUITES.get(device, {}).get(name)
    if path is None:
        raise ValueError(
            f"Unknown suite {name!r} for device {device!r}. "
            f"Choose from: {sorted(SUITES.get(device, {}))}"
        )
    return load_yaml_config(path, safe=True)


def load_default_config(device: str) -> dict[str, tp.Any]:
    """``defaults/config.yaml`` overlaid with *device*'s defaults, neuralbench's then the
    plugins': the config ``run_benchmark`` starts from, before task / model / dataset /
    grid overrides."""
    config = exca.ConfDict(load_yaml_config(DEFAULTS_DIR / "config.yaml"))
    for path in _device_default_paths(device):
        config.update(load_yaml_config(path))
    return dict(config)


def _build_debug_study_queries() -> dict[str, str | None]:
    """The ``-d`` subsetting query per study, from every root's ``debug_study.yaml``
    (later roots win on collision)."""
    queries: dict[str, str | None] = {}
    for root in _all_defaults_roots():
        path = root / "debug_study.yaml"
        if path.exists():
            queries.update(load_yaml_config(path))
    return queries


# ---------------------------------------------------------------------------
# Model scanning
# ---------------------------------------------------------------------------


def _all_model_dirs() -> list[Path]:
    return [MODELS_DIR, *_discover_entry_point_dirs("neuralbench.models")]


def _build_all_models() -> list[str]:
    return sorted({f.stem for d in _all_model_dirs() for f in d.glob("*.yaml")})


def _resolve_model_config_path(model_name: str) -> Path:
    """Find the YAML config for *model_name* across all model directories."""
    for d in _all_model_dirs():
        path = d / f"{model_name}.yaml"
        if path.exists():
            return path
    raise FileNotFoundError(f"No config found for model '{model_name}'")


def load_model_config(model_name: str) -> dict[str, tp.Any]:
    """Load the model config ``<model_name>.yaml`` from any models root."""
    return load_yaml_config(_resolve_model_config_path(model_name))


# ---------------------------------------------------------------------------
# Dataset scanning
# ---------------------------------------------------------------------------


def _task_datasets(device: str, task_name: str) -> tuple[tuple[str, str | None], ...]:
    """A task's ``(study name, datasets/ file stem)`` pairs: first its ``config.yaml``
    study (stem ``None``), which a variant that sets no study inherits."""
    config = load_yaml_config(
        _resolve_task_dir(device, task_name) / "config.yaml", safe=True
    )
    default_study = source_label(config["data"]["study"]["source"])
    pairs: list[tuple[str, str | None]] = [(default_study, None)]
    for stem, f in sorted(_task_variant_paths(device, task_name, "datasets").items()):
        ds_config = load_yaml_config(f, safe=True)
        source = ds_config.get("data", {}).get("study", {}).get("source", {})
        name = source_label(source) if source.get("name") else None
        pairs.append((name or default_study, stem))
    return tuple(pairs)


def _task_study_names(device: str, task_name: str) -> list[str]:
    # a ``_``-prefixed (unvalidated) variant runs only when named by its file stem
    pairs = _task_datasets(device, task_name)
    return list(dict.fromkeys(n for n, stem in pairs if not (stem or "").startswith("_")))


#: devices whose Extended suite ships (NB-EEG v1 released it); the paper describes the
#: others', which plugins keep to themselves
FULL_SUITE_DEVICES = ("eeg",)


def _shipped_datasets(device: str, task_name: str) -> list[tuple[str, str | None]]:
    """The ``(study name, datasets/ file stem)`` pairs of a task that ship, default first:
    the variants in neuralbench's own ``tasks/`` and the items of a suite. A plugin's
    other variants (e.g. a dataset whose Study class is not public) stay with it.
    """
    pairs = _task_datasets(device, task_name)
    in_suite = {
        _resolve_dataset_stem(device, task_name, item["dataset"])
        for name in SUITES.get(device, {})
        for item in load_suite(device, name).get("evals", [])
        if item["task"] == task_name
    }
    # unresolved: a strict editable install links each file back to the source tree
    own = BASE_DIR / "tasks"
    paths = _task_variant_paths(device, task_name, "datasets")
    return [pairs[0]] + [
        (name, stem)
        for name, stem in pairs[1:]
        if stem in in_suite or paths[str(stem)].is_relative_to(own)
    ]


# ---------------------------------------------------------------------------
# Module-level registries (populated at import time)
# ---------------------------------------------------------------------------

TASKS = _scan_task_dirs(unvalidated=False)
ALL_TASKS: list[str] = sorted(set(sum(TASKS.values(), [])))
UNVALIDATED_TASKS = _scan_task_dirs(unvalidated=True)
ALL_UNVALIDATED_TASKS: list[str] = sorted(set(sum(UNVALIDATED_TASKS.values(), [])))
# every device folder, with or without tasks: an empty one lists an upcoming device
ALL_DEVICES: list[str] = sorted(set(TASKS) | set(UNVALIDATED_TASKS))
#: device names as the benchmark names write them (NeuralBench-iEEG), if not upper-cased
DEVICE_LABELS = {"ieeg": "iEEG", "fmri": "fMRI", "fnirs": "fNIRS"}
#: every validated task on every dataset: NeuralBench-<Device>-Extended
EXTENDED = "extended"
#: version of NeuralBench-<Device> and its Extended variant; a suite YAML carries its own
BENCHMARK_VERSIONS = {
    "eeg": "2.0",
    "meg": "1.0",
    "ieeg": "1.0",
    "fmri": "1.0",
    "fnirs": "1.0",
}
#: task names that select several tasks, and model names that select several models
TASK_ALIASES = ("all", "all_multi_dataset", EXTENDED)
MODEL_ALIASES = ("all", "all_classic", "all_fm", "all_baseline")
ALL_MODELS = _build_all_models()
ALL_DOWNSTREAM_WRAPPERS: dict[str, dict[str, tp.Any]] = load_yaml_config(
    DEFAULTS_DIR / "downstream_wrappers.yaml"
)
DEFAULT_DOWNSTREAM_WRAPPER = "lpft_no-agg_attentive"  # foundation models, without -w
DOWNSTREAM_WRAPPER_GROUPS: dict[str, list[str]] = {
    "all": list(ALL_DOWNSTREAM_WRAPPERS),
    "main": [
        DEFAULT_DOWNSTREAM_WRAPPER,
        "frozen_mean_linear",
        "frozen_no-agg_attentive",
        "lplora-r8_no-agg_attentive",
    ],
}
DEBUG_STUDY_QUERIES: dict[str, str | None] = _build_debug_study_queries()
#: names that stand for several sensitivity axes on the command line (``--sweep``)
SWEEP_AXIS_GROUPS: dict[str, list[str]] = {
    "optimization": ["lr", "weight_decay", "batch_size", "epochs"],
    # task-specific models only: foundation models keep the preprocessing of their
    # pretraining (shared_preprocessing is the opt-in check)
    "preprocessing": ["sampling_rate", "band_pass", "scaling"],
}


def available_sweep_axes() -> list[str]:
    """Names of the shipped sweep axes (``defaults/sweep/*.yaml`` stems)."""
    return sorted(p.stem for p in (DEFAULTS_DIR / "sweep").glob("*.yaml"))


#: ``{device: {task: [study names]}}``, default study first
ALL_DATASETS = {
    device: {task: _task_study_names(device, task) for task in tasks}
    for device, tasks in TASKS.items()
}
SUITES = _build_suites()
ALL_SUITES: list[str] = sorted({name for suites in SUITES.values() for name in suites})
#: Extra folds of a task, per device: {fold task: task}. A fold is an unvalidated task that
#: runs with its task in ``all`` and ``extended`` (:func:`tasks_with_folds`); its results
#: count as extra seeds of the task, offset by ``FOLD_SEED_OFFSET``
#: (:func:`neuralbench.plots.tables.merge_task_folds`).
TASK_FOLDS: dict[str, dict[str, str]] = {
    "fmri": {
        # the other wedge direction: the sector order gives the label away within one
        "_object_position_anti2clock": "object_position",
        # the other composition: a window's time gives its segment away within one
        "_music_swapped_compositions": "music",
        # one model per NSD subject: subject 1 is the task
        **{
            f"_visual_category_within_subject_s{subject}": "_visual_category_within_subject"
            for subject in (2, 5)
        },
        # tasks whose trial or block order gives the label: train and test halves swapped
        **{
            f"_{task}_swapped_halves": task
            for task in (
                "mental_workload",
                "mental_arithmetic",
                "emotion",
                "face_perception",
                "motor_execution",
            )
        },
    },
    "meg": {
        # the Sternberg block order gives the label: train and test halves swapped
        "_memory_load_swapped_halves": "_memory_load",
    },
}
FOLD_SEED_OFFSET = 1000


def tasks_with_folds(device: str) -> list[str]:
    """The validated tasks of *device*, then the extra folds of those tasks."""
    tasks = TASKS.get(device, [])
    return tasks + [f for f, t in TASK_FOLDS.get(device, {}).items() if t in tasks]


def get_available_datasets(device: str, task: str) -> list[str]:
    """The ``datasets/`` file stems of *task*."""
    return [stem for _, stem in _task_datasets(device, task) if stem is not None]


def _resolve_dataset_stem(device: str, task: str, dataset: str) -> str | None:
    """The ``datasets/`` file stem that *dataset*, a study name (as ``neuralbench --help``
    lists) or a file stem in any case, selects; ``None`` for the default study."""
    pairs = _task_datasets(device, task)
    by_name: dict[str, str | None] = {}
    for name, stem in pairs:
        # a study name selects a validated variant: ``_``-prefixed stems sort first
        if not (stem or "").startswith("_"):
            by_name.setdefault(name.lower(), stem)
    # an exact file stem wins over a study name
    stems = by_name | {stem.lower(): stem for _, stem in pairs if stem is not None}
    if dataset.lower() not in stems:
        raise ValueError(
            f"Unknown dataset {dataset!r} for {device}/{task}. "
            f"Choose from: {_task_study_names(device, task)}"
        )
    return stems[dataset.lower()]


def _dataset_label(device: str, task: str, dataset: str) -> str:
    """The results label of *dataset*: its study name, or the file stem of a variant
    that the study name does not select (e.g. a ``<Study>_volume`` variant stem)."""
    stem = _resolve_dataset_stem(device, task, dataset)
    study = next(name for name, s in _task_datasets(device, task) if s == stem)
    if stem is None:
        return study
    # a study with only ``_``-prefixed variants is selected by stem alone
    if study in _task_study_names(device, task):
        if _resolve_dataset_stem(device, task, study) == stem:
            return study
    return stem


# ---------------------------------------------------------------------------
# Model categories: the trained models come from neuralbench.plots._models.MODELS,
# so the CLI and the plots agree; the baselines are listed here.
# ---------------------------------------------------------------------------

from neuralbench.plots._models import MODELS as _REGISTRY_MODELS  # noqa: E402
from neuralbench.plots._models import plugin_handcrafted_baselines  # noqa: E402


def _cli_names(*, family: str, device: str) -> list[str]:
    return [
        m.cli_name
        for m in _REGISTRY_MODELS
        if m.family == family and m.device == device and m.cli_name is not None
    ]


# EEG defaults, which MEG reuses alongside its own models and iEEG reuses as is.
CLASSIC_MODELS: list[str] = _cli_names(family="classic", device="eeg")
FM_MODELS: list[str] = _cli_names(family="foundation", device="eeg")
_MEG_ENTRY_NAMES = {m.name for m in _REGISTRY_MODELS if m.device == "meg"}
# EEG entries of models that MEG runs through their own MEG entry instead
_REPLACED_ON_MEG: frozenset[str] = frozenset(
    m.cli_name
    for m in _REGISTRY_MODELS
    if m.device == "eeg" and m.name in _MEG_ENTRY_NAMES and m.cli_name is not None
)
_EEG_ONLY: frozenset[str] = frozenset(
    m.cli_name for m in _REGISTRY_MODELS if m.eeg_only and m.cli_name is not None
)
# EEG foundation models that MEG also runs: on the full MEG grid seven others predicted
# a constant (tesla-scale input left unscaled), and Signal-JEPA / STEEGFormer could not
# place MEG sensors.
_EEG_FMS_ON_MEG: frozenset[str] = frozenset({"reve"})

# Baselines: ``dummy`` predicts from the training targets alone (most frequent class,
# mean value); ``chance`` is the device's default network left untrained (lr 0, one
# batch); each task runs one of the sklearn pipelines (``feature_based_baseline``).
_PLUGIN_BASELINES = plugin_handcrafted_baselines()
SKLEARN_BASELINE_MODELS: frozenset[str] = frozenset(
    {
        "xdawn_ts_lr",
        "cov_ts_lr",
        "cospectra_log_lr",
        "cov_ts_ridge",
        "mean_slope_lr",
        "channel_mean_lr",
        "channel_mean_ridge",
        "spectrogram_mean_lr",
        "spectrogram_mean_ridge",
        *(m for by_task in _PLUGIN_BASELINES.values() for m in by_task.values()),
    }
)
BASELINE_MODELS: list[str] = [
    "chance",
    "dummy",
    *sorted(SKLEARN_BASELINE_MODELS),
]

# ECG runs the EEG architectures but those one channel breaks: no montage places an ECG
# lead for the position-aware ones, labram keys its patches off 10-20 names, bendr NaNs.
ECG_INCOMPATIBLE_MODELS: frozenset[str] = frozenset(
    {
        "simpleconv_time_agg",
        "labram",
        "luna",
        "reve",
        "bendr",
    }
)

# Models that cannot read a study's recordings (device -> study): not evaluated there.
DATASET_INCOMPATIBLE_MODELS: dict[str, dict[str, frozenset[str]]] = {
    "fnirs": {
        # no optode positions in the deposit, which these models embed
        "Bak2019Open": frozenset({"geonirs", "mtrenirs", "simpleconv_time_agg"}),
        # no positions either, and 4 HbO/HbR pairs: under fNIRS-T's spatial kernel (5)
        "Huang2021Tufts": frozenset(
            {
                "geonirs",
                "mtrenirs",
                "simpleconv_time_agg",
                "fnirs_transformer",
                "fnirs_pret",
            }
        ),
    },
}

_NOT_ON_MEG = _REPLACED_ON_MEG | _EEG_ONLY
_NOT_ON_ECG = ECG_INCOMPATIBLE_MODELS | _EEG_ONLY

DEVICE_CLASSIC_MODELS: dict[str, list[str]] = {
    "eeg": CLASSIC_MODELS,
    "meg": [m for m in CLASSIC_MODELS if m not in _NOT_ON_MEG]
    + _cli_names(family="classic", device="meg"),
    "fmri": _cli_names(family="classic", device="fmri"),
    "ieeg": CLASSIC_MODELS,
    "emg": _cli_names(family="classic", device="emg"),
    "ecg": [m for m in CLASSIC_MODELS if m not in _NOT_ON_ECG],
    # the other EEG models pool / dilate past 50-75 samples (10-15 s at 5 Hz)
    "fnirs": [
        "eegnet",
        "simpleconv_time_agg",
        *_cli_names(family="classic", device="fnirs"),
    ],
    # not the EEG ones, which expect EEG channels, not sorted units
    "spikes": _cli_names(family="classic", device="spikes"),
}
DEVICE_FM_MODELS: dict[str, list[str]] = {
    "eeg": FM_MODELS,
    "meg": [m for m in FM_MODELS if m in _EEG_FMS_ON_MEG and m not in _NOT_ON_MEG]
    + _cli_names(family="foundation", device="meg"),
    "fmri": _cli_names(family="foundation", device="fmri"),
    "ieeg": _cli_names(family="foundation", device="ieeg"),
    "ecg": [m for m in FM_MODELS if m not in _NOT_ON_ECG],
    "fnirs": _cli_names(family="foundation", device="fnirs"),
    # none: the EEG ones fail pose's config and name no time axis (time_dim) for
    # typing's CTC
    "emg": _cli_names(family="foundation", device="emg"),
    # none: the EEG ones expect EEG channels, not sorted units
    "spikes": _cli_names(family="foundation", device="spikes"),
}
# Per-device baselines (the EEG list holds them all).
DEVICE_BASELINE_MODELS: dict[str, list[str]] = {
    "eeg": BASELINE_MODELS,
    # covariances on ~300 sensors stay fittable (OAS, max_fit_samples); no narrowband
    "meg": ["chance", "dummy", "xdawn_ts_lr", "cov_ts_lr", "cov_ts_ridge"],
    # no covariance analog on a voxel basis
    "fmri": ["chance", "dummy"],
    # the study-wide contact union (864 contacts on one dataset) rules out covariances: the
    # means collapse the channel axis; the spectrogram keeps the band power a mean cancels
    "ieeg": [
        "chance",
        "dummy",
        "channel_mean_lr",
        "channel_mean_ridge",
        "spectrogram_mean_lr",
        "spectrogram_mean_ridge",
    ],
    # log-variance on one lead, as the published ECG numbers; Xdawn needs channels
    "ecg": ["chance", "dummy", "cov_ts_lr", "cov_ts_ridge"],
    # hemodynamic tasks are block / state contrasts
    "fnirs": [
        "chance",
        "dummy",
        "mean_slope_lr",
        "cov_ts_lr",
        "cov_ts_ridge",
        "mean_slope_lda",
        "statistical_rbf_svm",
        "hrf_glm_lr",
        "hemodynamic_knn",
        "hemodynamic_rf",
        "hemodynamic_gbdt",
        "hemodynamic_nb",
    ],
    # no sklearn pipeline predicts a pose trajectory or a CTC keystroke sequence
    "emg": ["chance", "dummy"],
}

# The sklearn baseline of each task (the Handcrafted bar of the plots): Xdawn
# covariances for event-locked ERPs, tangent space + LR for oscillatory / state
# classification, tangent space + Ridge for regression and retrieval.
FEATURE_BASED_BY_TASK: dict[str, str] = {
    # ERP / event-locked signals -> Xdawn covariances (moabb P300 convention).
    "p3": "xdawn_ts_lr",
    "ern": "xdawn_ts_lr",
    "lrp": "xdawn_ts_lr",
    "n170": "xdawn_ts_lr",
    "n2pc": "xdawn_ts_lr",
    "n400": "xdawn_ts_lr",
    "mismatch_negativity": "xdawn_ts_lr",
    "acoustic_change": "xdawn_ts_lr",
    "stimulus_congruency": "xdawn_ts_lr",
    "audiovisual_stimulus": "xdawn_ts_lr",
    "sustained_processing_negativity": "xdawn_ts_lr",
    "action_recognition": "xdawn_ts_lr",
    "feedback_valence": "xdawn_ts_lr",
    "go_nogo": "xdawn_ts_lr",
    "image_identity": "xdawn_ts_lr",
    "object_position": "xdawn_ts_lr",
    # Oscillatory / BCI classification (moabb TSLR convention).
    "motor_imagery": "cov_ts_lr",
    "motor_execution": "cov_ts_lr",
    "cvep": "cov_ts_lr",
    "ssvep": "cospectra_log_lr",
    "mental_imagery": "cov_ts_lr",
    "perception_imagination": "cov_ts_lr",
    "mental_arithmetic": "cov_ts_lr",
    "mental_workload": "cov_ts_lr",
    "emotion": "cov_ts_lr",
    # the pieces differ in tempo, which the EEG follows over the window; keys drop
    # the `_` of unvalidated tasks (`_music_identity`), as the lookup does
    "music_identity": "cov_ts_lr",
    # Clinical / state classification -- same Riemann-TS features but the
    # discriminative signal is spectral-power rather than event-locked.
    "asd_diagnosis": "cov_ts_lr",
    "dementia_diagnosis": "cov_ts_lr",
    "depression_diagnosis": "cov_ts_lr",
    "parkinsons_diagnosis": "cov_ts_lr",
    "schizophrenia_diagnosis": "cov_ts_lr",
    "pathology": "cov_ts_lr",
    "seizure": "cov_ts_lr",
    "clinical_event": "cov_ts_lr",
    "artifact": "cov_ts_lr",  # multilabel -> wrapped in OneVsRestClassifier
    "sex": "cov_ts_lr",
    "sleep_stage": "cov_ts_lr",
    "sleep_arousal": "cov_ts_lr",
    # Univariate regression.
    "age": "cov_ts_ridge",
    "reaction_time": "cov_ts_ridge",
    "psychopathology": "cov_ts_ridge",
    "sleep_onset": "cov_ts_ridge",  # seconds until sleep onset
    # Multi-output retrieval (image / text / speech decoding).
    "image": "cov_ts_ridge",
    "sentence": "cov_ts_ridge",
    "speech": "cov_ts_ridge",
    "music": "cov_ts_ridge",
    "typing": "cov_ts_ridge",
    "video": "cov_ts_ridge",
    "word": "cov_ts_ridge",
}
FEATURE_BASED_BY_DEVICE: dict[str, str] = {
    "fnirs": "mean_slope_lr",
}

# Per-device overrides of the tables above (a task name can live under several devices).
FEATURE_BASED_BY_DEVICE_TASK: dict[str, dict[str, str]] = {
    "fnirs": {
        # embedding target: Ridge fits it whole; mean_slope_lr binarizes each dimension
        "video": "cov_ts_ridge",
    },
    "ieeg": {
        # its discharges are event-locked deflections
        "clinical_event": "channel_mean_lr",
        # iEEG carries the stimulus as band power, not a waveform the contact mean keeps
        "image": "spectrogram_mean_ridge",
        "sentence": "spectrogram_mean_ridge",
        "speech": "spectrogram_mean_ridge",
        "produced_speech": "spectrogram_mean_ridge",
        "video": "spectrogram_mean_ridge",
        "word": "spectrogram_mean_ridge",
        "produced_word": "spectrogram_mean_ridge",
        # articulator codes are high-gamma in ventral sensorimotor cortex
        "syllable": "spectrogram_mean_lr",
        # phonetic features are high-gamma in the superior temporal gyrus
        "phoneme": "spectrogram_mean_lr",
        # movement grades the beta and high-gamma bands, not the waveform mean
        "motor_execution": "spectrogram_mean_lr",
        "motor_imagery": "spectrogram_mean_lr",
        "pose": "spectrogram_mean_ridge",
        "cursor_position": "spectrogram_mean_ridge",
        "arm_emg": "spectrogram_mean_ridge",
        # an HFO is an 80-500 Hz burst, and seizure and sleep reshape band
        # power: all are spectral, not waveform-locked
        "high_freq_oscillation": "spectrogram_mean_lr",
        "seizure": "spectrogram_mean_lr",
        "sleep_stage": "spectrogram_mean_lr",
        # lobes differ in their background rhythms, as Frauscher2018Atlas maps
        "anatomical_region": "spectrogram_mean_lr",
        # interictal HFOs and slowing mark the onset zone
        "seizure_onset_zone": "spectrogram_mean_lr",
        # evoked deflections flip polarity across contacts, so their average cancels
        "age": "spectrogram_mean_ridge",
        "feedback_valence": "spectrogram_mean_lr",
        "n170": "spectrogram_mean_lr",
        "p3": "spectrogram_mean_lr",
        # oscillatory on eeg/meg too, where they take the cov_ts leaves
        "mental_arithmetic": "spectrogram_mean_lr",
        "mental_workload": "spectrogram_mean_lr",
        "cognitive_state": "spectrogram_mean_lr",
        "reaction_time": "spectrogram_mean_ridge",
        "recall_rate": "spectrogram_mean_ridge",
        "sex": "spectrogram_mean_lr",
        "audiovisual_stimulus": "spectrogram_mean_lr",
        "attention_direction": "spectrogram_mean_lr",
        "lrp": "spectrogram_mean_lr",
        "memory": "spectrogram_mean_lr",
        # high-gamma envelopes: positive, so their contact mean doesn't cancel
        "intonation": "channel_mean_lr",
        # its dataset ships the high-gamma envelope itself
        "music": "channel_mean_ridge",
        # volume conduction carries the waveform to the scalp; firing tracks high-gamma
        "scalp_eeg": "channel_mean_ridge",
        "meg_sensors": "channel_mean_ridge",
        "spikes": "spectrogram_mean_ridge",
        # the Neuroprobe suite: binary contrasts over a second of film, which
        # Neuroprobe itself probes with band power rather than the waveform
        "neuroprobe": "spectrogram_mean_lr",
    },
}
for _device, _by_task in _PLUGIN_BASELINES.items():
    FEATURE_BASED_BY_DEVICE_TASK.setdefault(_device, {}).update(_by_task)


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


def feature_based_baseline(task_name: str, device: str) -> str | None:
    """Handcrafted pipeline of *task_name*, which may be unvalidated (``_``-prefixed):
    device+task override first, then device-wide, then per task."""
    task_name = task_name.removeprefix("_")
    override = FEATURE_BASED_BY_DEVICE_TASK.get(device, {}).get(task_name)
    if override is not None:
        return override
    return FEATURE_BASED_BY_DEVICE.get(device, FEATURE_BASED_BY_TASK.get(task_name))


def feature_based_baselines(task_name: str, device: str | None = None) -> frozenset[str]:
    """Every pipeline that can be the handcrafted bar of *task_name* on *device*; with
    *device* ``None``, the union over devices (a task+device pair runs only one)."""
    if device is not None:
        preferred = feature_based_baseline(task_name, device)
        return frozenset({preferred} if preferred is not None else ())
    task_name = task_name.removeprefix("_")
    shared = FEATURE_BASED_BY_TASK.get(task_name)
    return frozenset(
        ({shared} if shared is not None else set())
        | {
            by_task[task_name]
            for by_task in FEATURE_BASED_BY_DEVICE_TASK.values()
            if task_name in by_task
        }
        | set(FEATURE_BASED_BY_DEVICE.values())
    )


def _task_aware_baseline(device: str, task_name: str) -> list[str]:
    """The baselines of *task_name* on *device*: its non-sklearn ones, plus the task's
    sklearn pipeline (:func:`feature_based_baseline`) if the device runs it."""
    preferred = feature_based_baseline(task_name, device)
    return [
        m
        for m in DEVICE_BASELINE_MODELS.get(device, BASELINE_MODELS)
        if m not in SKLEARN_BASELINE_MODELS or m == preferred
    ]


def _expand_models(model: str | list[str], device: str, task_name: str) -> list[str]:
    """Model names with each of ``MODEL_ALIASES`` replaced by *device*'s models, sorted;
    ``all_baseline`` runs one sklearn pipeline per task (:func:`_task_aware_baseline`)."""
    classic = DEVICE_CLASSIC_MODELS.get(device, CLASSIC_MODELS)
    fm = DEVICE_FM_MODELS.get(device, FM_MODELS)
    baseline = _task_aware_baseline(device, task_name)
    aliases = dict(zip(MODEL_ALIASES, [classic + fm + baseline, classic, fm, baseline]))
    names = [model] if isinstance(model, str) else model
    return sorted({m for name in names for m in aliases.get(name, [name])})


def _resolve_tasks(device: str, task: str | list[str]) -> list[str]:
    """Resolve ``"all"`` / ``"all_multi_dataset"`` / ``"extended"`` into validated task lists
    for *device*."""
    if isinstance(task, str):
        task = [task]
    if len(task) == 1 and task[0] in TASK_ALIASES:
        folds = TASK_FOLDS.get(device, {})
        unvalidated = [t for t in UNVALIDATED_TASKS.get(device, []) if t not in folds]
        if unvalidated:
            warn(
                f"Skipping unvalidated task(s): {', '.join(unvalidated)}. "
                "To run them, specify them explicitly."
            )
        resolved = tasks_with_folds(device)
        if task == ["all_multi_dataset"]:
            resolved = [t for t in resolved if get_available_datasets(device, t)]
        return resolved
    return task


def _resolve_datasets(
    device: str, task_name: str, dataset_arg: str | list[str] | None
) -> list[str | None]:
    """Resolve ``"all"`` into the validated dataset file stems for a task."""
    if dataset_arg is None:
        return [None]
    if isinstance(dataset_arg, str):
        dataset_arg = [dataset_arg]
    if dataset_arg == ["all"]:
        # as for tasks, a ``_``-prefixed variant is unvalidated: run only when named
        available = [
            s for s in get_available_datasets(device, task_name) if not s.startswith("_")
        ]
        if not available:
            warn(
                f"No additional datasets found for {task_name}, running with base config"
            )
        return [None, *available]
    return list(dataset_arg)


def _resolve_selection(
    device: str, task: str | list[str], dataset_arg: str | list[str] | None
) -> dict[str, list[str | None]]:
    """Map each selected task to the dataset variants it runs on.

    *task* is as for :func:`_resolve_tasks`, or the name of one of *device*'s suites,
    which fixes the datasets itself and so cannot be combined with *dataset_arg*.
    A ``task:dataset1,dataset2`` token runs that task on those datasets (study
    names, file stems or ``all``) whatever *dataset_arg* says; the other tasks
    follow *dataset_arg*.
    """
    tasks = [task] if isinstance(task, str) else list(task)
    if tasks == [EXTENDED]:
        if dataset_arg is not None:
            raise ValueError(
                f"{EXTENDED!r} runs every dataset of every task; drop --dataset."
            )
        tasks, dataset_arg = ["all"], "all"
    if len(tasks) != 1 or tasks[0] not in SUITES.get(device, {}):
        selection: dict[str, list[str | None]] = {}
        plain = []
        for token in tasks:
            name, sep, datasets = token.partition(":")
            if sep:
                selection[name] = _resolve_datasets(device, name, datasets.split(","))
            else:
                plain.append(name)
        for t in _resolve_tasks(device, plain) if plain else []:
            selection.setdefault(t, _resolve_datasets(device, t, dataset_arg))
        return selection
    if dataset_arg is not None:
        raise ValueError(
            f"Suite {tasks[0]!r} fixes the dataset of each task; drop --dataset."
        )
    selection = {}
    for item in load_suite(device, tasks[0])["evals"]:
        stem = _resolve_dataset_stem(device, item["task"], item["dataset"])
        selection.setdefault(item["task"], []).append(stem)
    return selection


def selected_suite(
    device: str, task: str | list[str], dataset: str | list[str] | None
) -> tuple[str, str] | None:
    """``(name, version)`` of the suite that *task* and *dataset*, as
    :func:`~neuralbench.run_benchmark` takes them, select on *device*; ``None`` for a
    selection of tasks."""
    tasks = [task] if isinstance(task, str) else list(task)
    datasets = [dataset] if isinstance(dataset, str) else dataset
    if len(tasks) == 1 and tasks[0] in SUITES.get(device, {}):
        suite = load_suite(device, tasks[0])
        return suite["name"], str(suite["version"])
    name = f"NeuralBench-{DEVICE_LABELS.get(device, device.upper())}"
    version = BENCHMARK_VERSIONS.get(device)
    if version is None:
        return None
    if tasks == ["all"] and datasets is None:
        return name, version
    if (tasks, datasets) in (([EXTENDED], None), (["all"], ["all"])):
        return f"{name}-Extended", version
    return None


def _resolve_spaces(
    device: str, task_name: str, space_arg: str | list[str]
) -> list[str | None]:
    """Validate ``spaces/`` stems; ``"all"`` is the base config (``None``) plus each."""
    spaces = [space_arg] if isinstance(space_arg, str) else space_arg
    available = sorted(
        {
            **_device_space_paths(device),
            **_task_variant_paths(device, task_name, "spaces"),
        }
    )
    if spaces == ["all"]:
        if not available:
            warn(f"No spaces found for {task_name}, running with base config")
        return [None, *available]
    unknown = [s for s in spaces if s not in available]
    if unknown:
        raise ValueError(
            f"Unknown space(s) {unknown} for {device}/{task_name}. "
            f"Choose from: {available} (or 'all')"
        )
    return list(spaces)


# ---------------------------------------------------------------------------
# Validation and formatting
# ---------------------------------------------------------------------------


def _format_datasets_epilog() -> str:
    """Format ``ALL_DATASETS`` for display in ``--help``."""
    lines = ["available datasets per task:"]
    for device, tasks in sorted(ALL_DATASETS.items()):
        if not tasks:
            continue
        n_tasks = len(tasks)
        n_datasets = sum(len(ds) for ds in tasks.values())
        lines.append(f"\n  {device} ({n_tasks} tasks, {n_datasets} datasets):")
        for task, datasets in sorted(tasks.items()):
            lines.append(f"    {task}: {', '.join(datasets)}")
    return "\n".join(lines)


def _validate_inputs(
    device: str,
    task: str | list[str],
    model: str | list[str] | None,
    downstream_wrapper: str | list[str] | None,
    *,
    allow_all: bool = True,
) -> None:
    """Raise ``ValueError`` on invalid device / task / model / wrapper names.

    *allow_all* accepts ``TASK_ALIASES`` and suite names, which only callers that
    expand them can handle; a suite runs alone, a ``task:datasets`` token is checked
    on its task.
    """
    if device not in ALL_DEVICES:
        raise ValueError(f"Unknown device {device!r}. Choose from: {ALL_DEVICES}")
    tasks = [task] if isinstance(task, str) else task
    device_tasks = set(TASKS.get(device, [])) | set(UNVALIDATED_TASKS.get(device, []))
    if not device_tasks:
        raise ValueError(
            f"No tasks ship for device {device!r} yet. "
            f"Devices with tasks: {[d for d in ALL_DEVICES if TASKS.get(d) or UNVALIDATED_TASKS.get(d)]}"
        )
    suites = set(SUITES.get(device, {})) if allow_all else set()
    valid_tasks = device_tasks | suites | (set(TASK_ALIASES) if allow_all else set())
    names = [t.partition(":")[0] for t in tasks]
    if len(tasks) > 1 and suites & set(names):
        raise ValueError(f"A suite must be run on its own, got tasks {tasks}.")
    if any(":" in t for t in tasks if t.partition(":")[0] in suites):
        raise ValueError(f"A suite fixes its own datasets, got {tasks}.")
    if not allow_all and any(":" in t for t in tasks):
        raise ValueError(f"Pass the dataset separately here, got tasks {tasks}.")
    for t in names:
        if allow_all and t not in valid_tasks and any(t in s for s in SUITES.values()):
            raise ValueError(
                f"Device {device!r} has no {t!r} suite: run its default benchmark with "
                f"`neuralbench {device} all`."
            )
        if t not in valid_tasks:
            raise ValueError(
                f"Unknown task {t!r} for device {device!r}. "
                f"Choose from: {sorted(valid_tasks)}"
            )
    wrappers = {*DOWNSTREAM_WRAPPER_GROUPS, *ALL_DOWNSTREAM_WRAPPERS}
    for kind, selected, valid in (
        ("model", model, {*MODEL_ALIASES, *ALL_MODELS}),
        ("downstream wrapper", downstream_wrapper, wrappers),
    ):
        for name in [selected] if isinstance(selected, str) else selected or []:
            if name not in valid:
                raise ValueError(f"Unknown {kind} {name!r}. Choose from: {sorted(valid)}")
