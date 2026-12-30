# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import collections
import functools
import json
import typing as tp
from pathlib import Path

import pandas as pd
import pydantic
import pytest
import torch
from exca import ConfDict

import neuralset as ns
from neuralbench import experiment_config, modules, registry, sweep
from neuralbench.aggregator import BenchmarkAggregator
from neuralbench.baselines import CovTsRidge
from neuralbench.data import Data
from neuralbench.main import Experiment
from neuralbench.metric_configs import (
    get_classification_metric_configs,
    get_sleep_onset_metric_configs,
)
from neuralbench.plots._constants import DEVICE_TASK_METRICS
from neuralbench.sweep import load_sweep_grid
from neuralset.extractors import ChannelPositions, neuro
from neuralset.extractors.hf import HuggingFaceMixin
from neuraltrain.losses import BaseLoss
from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.optimizers.base import LightningOptimizer


def _expand(config: dict, grid: dict, debug: bool = False):
    return experiment_config._expand_grid(ConfDict(config), ConfDict(grid), "eeg", debug)


def _prepare(
    device: str, task: str, model: str | None = None, dataset: str | None = None
) -> ConfDict:
    (config, *_) = experiment_config.prepare_task_configs(
        ConfDict(registry.load_default_config(device)),
        ConfDict(registry.load_yaml_config(registry.DEFAULTS_DIR / "grid.yaml")),
        device,
        task,
        use_task_grid=False,
        debug=False,
        force=False,
        prepare=False,
        download=False,
        models=[model],
        datasets=[dataset],
    )
    return config


# _schalk2004bci2000 replaces the study dict: path and infra come from the defaults
@pytest.mark.parametrize("dataset", [None, "_schalk2004bci2000"])
def test_prepare_task_configs(dataset: str | None) -> None:
    data = Data(**_prepare("eeg", "motor_imagery", dataset=dataset)["data"])
    assert isinstance(data.study, ns.Chain)
    steps: tp.Any = data.study.steps
    source = steps["source"]
    assert source.path is not None
    assert source.infra is not None


def test_prepare_task_configs_meg_image_cov_ts_ridge_resolves() -> None:
    merged = _prepare("meg", "image", "cov_ts_ridge")
    assert merged["brain_model_name"] == "cov_ts_ridge"
    assert merged["data"]["neuro"]["clamp"] is None, "covariances need the full range"
    Data(**merged["data"])
    model_config = merged["brain_model_config"]
    assert model_config["name"] == "CovTsRidge"
    instance = CovTsRidge(**{k: v for k, v in model_config.items() if k != "name"})
    assert instance.cov_estimator == "oas"


def test_a_task_grid_stays_with_its_task() -> None:
    grid = ConfDict(registry.load_yaml_config(registry.DEFAULTS_DIR / "grid.yaml"))
    run_level = grid.flat()
    configs = experiment_config.prepare_task_configs(
        ConfDict(registry.load_default_config("ieeg")),
        grid,
        "ieeg",
        "_neuroprobe",  # ships a grid.yaml
        use_task_grid=True,
        debug=False,
        force=False,
        prepare=False,
        download=False,
        models=["eegnet"],
        quiet=True,
    )
    assert {c["data.study.split.fold"] for c in configs} == {0, 1}
    assert grid.flat() == run_level, "the next task would run this task's grid too"


@pytest.mark.parametrize(("device", "task"), [("eeg", "motor_imagery"), ("meg", "image")])
def test_simpleconv_time_agg_builds_with_its_own_head(device: str, task: str) -> None:
    config = _prepare(device, task, "simpleconv_time_agg")
    assert config["brain_model_config"]["name"] == "SimpleConvTimeAgg"
    wrapper = config["downstream_model_wrapper"]
    assert wrapper is None, "a wrapper would build it with n_outputs=None, rejected"


def test_results_label_of_each_dataset_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pairs = (
        ("Core", None),
        ("Core", "Core_b"),
        ("Other", "_c_pre"),
        ("Other", "c"),
        ("Solo", "_solo"),
    )
    monkeypatch.setattr(registry, "_task_datasets", lambda device, task: pairs)
    paths = {stem: tmp_path / f"{stem}.yaml" for _, stem in pairs if stem is not None}
    paths["Core_b"].write_text("data:\n  duration: 2.0\n", encoding="utf8")
    for stem, study in [("_c_pre", "Other"), ("c", "Other"), ("_solo", "Solo")]:
        paths[stem].write_text(
            f"data:\n  study:\n    source:\n      name: {study}\n", encoding="utf8"
        )
    monkeypatch.setattr(
        experiment_config, "_task_variant_paths", lambda device, task, kind: paths
    )

    def label(dataset: str) -> str | None:
        source = {"name": "Core", "path": "/p", "infra": {}}
        config = ConfDict({"data": {"study": {"source": source}}})
        experiment_config._merge_dataset_config(config, "meg", "t", dataset)
        return config.get("dataset_name")

    assert label("Core_b") == "Core_b"
    assert label("_c_pre") == "_c_pre"
    assert label("_solo") == "_solo"
    assert label("Other") is None, "the variant its study name selects keeps that name"


def test_expand_grid_adaptation_overlay_merges_atomically():
    base = {"seed": 0, "downstream_model_wrapper": {"aggregation": "mean"}}
    overlays = [
        {
            "downstream_model_wrapper": {
                "aggregation": "flatten",
                "probe_config": "linear",
            },
            "lightning_optimizer_config": {"optimizer": {"lr": 5.0e-4}},
        },
        {"downstream_model_wrapper": {"aggregation": "attention"}},
    ]
    configs = _expand(base, {"seed": [0, 1], "_adaptation_overlay": overlays})

    assert len(configs) == 4, "2 seeds x 2 overlays; the overlay list stays one axis"
    for cfg in configs:
        assert "_adaptation_overlay" not in cfg.flat()

    flatten_cfgs = [
        c for c in configs if c["downstream_model_wrapper.aggregation"] == "flatten"
    ]
    assert len(flatten_cfgs) == 2
    for c in flatten_cfgs:
        # all keys of the overlay land together
        assert c["downstream_model_wrapper.probe_config"] == "linear"
        assert c["lightning_optimizer_config.optimizer.lr"] == 5.0e-4


def test_expand_grid_debug_renulls_scheduler_after_overlay():
    base = {"seed": 0}
    overlays = [
        {"lightning_optimizer_config": {"scheduler": {"kwargs": {"max_lr": 1.0}}}}
    ]
    configs = _expand(base, {"_adaptation_overlay": overlays}, debug=True)

    assert len(configs) == 1
    assert configs[0]["lightning_optimizer_config.scheduler"] is None


@HuggingFaceMixin.no_snapshot_download()
def test_lite_sweep_builds_every_level() -> None:
    axes = ["train_qty", "snr"]
    configs = experiment_config.build_experiment_configs(
        "eeg", "lite", model="eegnet", sweep=axes, quiet=True
    )
    fractions = load_sweep_grid("train_qty")["data.study.subsample.fraction"]
    snrs = load_sweep_grid("snr")["data.neuro.batch_transform.target_snr_db"]
    n_items, n_seeds = len(registry.load_suite("eeg", "lite")["evals"]), len(sweep.SEEDS)
    by_axis: dict[str, list[tp.Any]] = {"train_qty": [], "snr": []}
    for config in configs:
        flat = config.flat()
        if "data.study.subsample.fraction" in flat:
            by_axis["train_qty"].append(config["data.study.subsample.fraction"])
            step = config["data.study.subsample"]
            assert step.get("stratify_by") == config["data.target"].get("event_field")
        else:
            by_axis["snr"].append(config["data.neuro.batch_transform.target_snr_db"])
            noise = config["data.neuro.batch_transform"]
            assert (noise["band"], noise["frequency"]) == (60.0, 120.0)
        Data(**config["data"])  # an Experiment would break later model_construct runs
    for axis, values in [("train_qty", fractions), ("snr", snrs)]:
        assert sorted(set(by_axis[axis])) == sorted(values), axis
        assert len(by_axis[axis]) == n_items * n_seeds * len(values), axis
    assert len({config.to_uid() for config in configs}) == len(configs)


@functools.cache
def _base_and_model_config(model_name: str) -> ConfDict:
    config = ConfDict(registry.load_yaml_config(registry.DEFAULTS_DIR / "config.yaml"))
    config.update(registry.load_model_config(model_name))
    return config


@pytest.mark.parametrize(
    ("model_name", "expected"),
    # mae is a backbone without published weights, so it is absent from FM_MODELS
    [
        *((name, True) for name in [*registry.FM_MODELS, "mae"]),
        ("eegnet", False),
        ("chance", False),
        # a null wrapper / one that only configures the channel adapter
        ("dummy", False),
        ("simpleconv_time_agg", False),
    ],
)
def test_adaptation_applies_to_backbones_only(model_name: str, expected: bool):
    assert experiment_config._adapts_a_backbone(model_name) is expected


def test_sklearn_baselines_get_no_probe() -> None:
    configs = experiment_config.build_experiment_configs(
        "eeg", "p3", model=sorted(registry.SKLEARN_BASELINE_MODELS), quiet=True
    )
    probed = {
        c["brain_model_name"]
        for c in configs
        if (wrapper := c.get("downstream_model_wrapper")) is not None
        and modules.DownstreamWrapper(**wrapper).probe_config is not None
    }
    assert not probed, f"an untrained probe sits on the fitted pipeline of {probed}"


@pytest.fixture
def plugin_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tp.Callable:
    """Writes a ``plugin2026`` datasets/ variant of a shipped task in a plugin root."""
    roots = registry._all_task_roots()
    monkeypatch.setattr(registry, "_all_task_roots", lambda: [*roots, tmp_path])

    def write(task: str, text: str) -> None:  # task: <device>/<task>
        path = tmp_path / task / "datasets" / "plugin2026.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf8")

    return write


def test_plugin_root_adds_datasets_to_shipped_tasks(plugin_dataset: tp.Callable) -> None:
    study = "data:\n  study:\n    {}source:\n      name: Plugin2026Eeg\n"
    plugin_dataset("eeg/seizure", study.format(""))
    plugin_dataset("eeg/word", study.format("=replace=: true\n    "))
    config = experiment_config.merge_task_config("eeg", "seizure", "plugin2026")
    assert config["data.study.source.name"] == "Plugin2026Eeg"
    assert config["data.study.split.split_by"] == "subject", "task split not inherited"
    # a replaced study keeps the default path and infra, not the default study's query
    word = experiment_config.merge_task_config("eeg", "word", "plugin2026")
    source = word["data.study.source"]
    assert "query" not in source, f"default study's query leaked: {source['query']!r}"
    assert {"path", "infra"} <= set(source)


def test_models_reading_positions_read_zeros_without_them(
    plugin_dataset: tp.Callable,
) -> None:
    plugin_dataset("fnirs/pain", "data:\n  channel_positions: null\n")

    def positions(model: str) -> dict:
        configs = experiment_config.build_experiment_configs(
            "fnirs", "pain", model=[model], dataset="plugin2026", quiet=True
        )
        return configs[0]["data"]["channel_positions"]

    assert positions("eegnet") is None, "position-free models read none"
    geonirs = positions("geonirs")
    assert geonirs["n_spatial_dims"] == 3, "the device's defaults"
    assert geonirs["include_optodes"] is True, "the model's own settings"
    assert geonirs["zero_unknown"] and geonirs["unknown_recordings"]
    ChannelPositions(**{**geonirs, "event_types": "Fnirs"})


def test_models_skip_studies_they_cannot_read(
    plugin_dataset: tp.Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a released study, or the unreleased-dataset check drops the variant first
    plugin_dataset(
        "fnirs/pain", "data:\n  study:\n    source:\n      name: Luke2021Analysis\n"
    )
    table = {"Luke2021Analysis": frozenset({"geonirs"})}
    monkeypatch.setitem(registry.DATASET_INCOMPATIBLE_MODELS, "fnirs", table)

    def models(dataset: str | None) -> set[str]:
        configs = experiment_config.build_experiment_configs(
            "fnirs", "pain", model=["geonirs", "eegnet"], dataset=dataset, quiet=True
        )
        return {c["brain_model_config.name"] for c in configs}

    with pytest.warns(UserWarning, match="Skipping model 'geonirs' on Luke2021Analysis"):
        assert models("plugin2026") == {"EEGNet"}
    assert models(None) == {"GeoNirs", "EEGNet"}, "the task's own study keeps both"


def test_dataset_incompatible_models_are_registered() -> None:
    for device, studies in registry.DATASET_INCOMPATIBLE_MODELS.items():
        known = {
            *registry.DEVICE_CLASSIC_MODELS[device],
            *registry.DEVICE_FM_MODELS[device],
            *registry.DEVICE_BASELINE_MODELS[device],
        }
        for study, models in studies.items():
            assert models <= known, f"{device}/{study}: {sorted(models - known)}"


class SelfLoadingModel(BaseBrainModelConfig):
    checkpoint: str = ""

    @classmethod
    def adapt_neuralbench_config(cls, config: ConfDict) -> list[ConfDict]:
        cells = []
        for checkpoint in config.pop("pretrained_weights_fname", "").split(","):
            cell = config.copy()
            cell["brain_model_config.checkpoint"] = checkpoint
            cells.append(cell)
        return cells


def test_model_classes_adapt_their_configs() -> None:
    model = {"brain_model_config": {"=replace=": True, "name": "SelfLoadingModel"}}
    kwargs: tp.Any = dict(
        model=model, quiet=True, downstream_wrapper="frozen_mean_linear"
    )
    configs = experiment_config.build_experiment_configs("eeg", "seizure", **kwargs)
    adapted = experiment_config.build_experiment_configs(
        "eeg", "seizure", checkpoint="a.ckpt,b.ckpt", **kwargs
    )
    assert len(adapted) == 2 * len(configs)
    assert {c["brain_model_config.checkpoint"] for c in adapted} == {"a.ckpt", "b.ckpt"}
    assert not any("pretrained_weights_fname" in c for c in adapted)
    eegnet = experiment_config.build_experiment_configs(
        "eeg", "seizure", model=["eegnet"], checkpoint="a.ckpt", quiet=True
    )
    assert {c["pretrained_weights_fname"] for c in eegnet} == {"a.ckpt"}


def test_eeg_image_reports_competition_topk() -> None:
    metrics = experiment_config.merge_task_config("eeg", "image", None)["metrics"]
    (full,) = [m for m in metrics if m["log_name"] == "full_retrieval"]
    assert {"top1_acc", "top5_acc"} <= set(full["metrics"]) and (
        "subject" in full["aggregate_by"]
    ), "Track 1 docs point to full_retrieval/top{1,5}_acc_subject-agg"


@pytest.mark.parametrize(
    "device, task",
    [
        (device, task)
        for scan in (registry.TASKS, registry._scan_task_dirs(unvalidated=True))
        for device, tasks in scan.items()
        for task in tasks
    ],
)
def test_task_config_fields_are_experiment_fields(device: str, task: str) -> None:
    config = experiment_config.merge_task_config(device, task, None)
    # _space_variants pops the fMRI space keys before the Experiment is built
    extra = (
        set(config) - set(Experiment.model_fields) - {"available_spaces", "default_space"}
    )
    assert not extra, f"{device}/{task}: unknown fields {sorted(extra)} fail every run"
    defaults = registry.load_yaml_config(registry.DEFAULTS_DIR / "config.yaml")
    assert "loss" not in defaults, "each task names its own loss"
    # validating also catches a stray =replace=, left as a key with nothing to replace
    pydantic.TypeAdapter(BaseLoss).validate_python(dict(config["loss"]))
    mapping = BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default
    assert config["loss.name"] in mapping, "--plot-cached needs its headline metric"


@pytest.mark.parametrize(
    "device, task, dataset",
    [
        (d, t, dataset)
        for d, tasks in DEVICE_TASK_METRICS.items()
        for t in tasks
        for dataset in [None, *registry._task_variant_paths(d, t, "datasets")]
    ],
)
def test_task_headline_metric_is_computed(
    device: str, task: str, dataset: str | None
) -> None:
    metric = DEVICE_TASK_METRICS[device][task]
    split, log_name, name = metric.split("/")
    metrics = experiment_config.merge_task_config(device, task, dataset)["metrics"]
    (full,) = [m for m in metrics if m["log_name"] == log_name]
    assert split in full.get("splits", [split])
    base, _, aggregate = name.partition("_instance-agg")
    assert base in full["metrics"], f"the headline {metric} is not logged by the task"
    if aggregate or name != base:
        assert "instance" in full["aggregate_by"]


@pytest.mark.parametrize("preset", list(registry.ALL_DOWNSTREAM_WRAPPERS))
@pytest.mark.parametrize("model_name", registry.FM_MODELS)
def test_adaptation_overlay_leaves_a_valid_optimizer(model_name: str, preset: str):
    config = _base_and_model_config(model_name).copy()
    config.update(registry.ALL_DOWNSTREAM_WRAPPERS[preset])
    # a model YAML with scheduler=null would come back nameless: overlays set only max_lr
    LightningOptimizer(**dict(config["lightning_optimizer_config"]))


def test_sensitivity_sweep_runs_its_default_point() -> None:
    def build(**kwargs: tp.Any) -> list[tp.Any]:
        return experiment_config.build_experiment_configs(
            "eeg", "ern", model=["reve", "eegnet", "dummy"], quiet=True, **kwargs
        )

    default = build()
    configs = build(sweep=["lr", "band_pass", "split_state"])
    levels = collections.Counter(
        (c.get("sweep_axis"), c["brain_model_config.name"]) for c in configs
    )
    n_seeds = len({c["seed"] for c in default})
    n_items = len(default) // n_seeds // 3
    assert levels[(None, "EEGNet")] == n_seeds * n_items  # the default point, every seed
    assert levels[("lr", "EEGNet")] == levels[("lr", "NtReve")] == 2 * n_items
    assert ("lr", "DummyPredictor") not in levels
    # preprocessing: task-specific models only; the split moves the Dummy floor too
    assert ("band_pass", "NtReve") not in levels and levels[("band_pass", "EEGNet")]
    assert levels[("split_state", "DummyPredictor")] == 5 * n_items

    # the default point is the unswept run, and a level's labels are out of its uid
    # (no Experiment here: one would break later model_construct runs)
    unswept = [c for c in configs if c.get("sweep_axis") is None]
    assert sorted(c.to_uid() for c in unswept) == sorted(c.to_uid() for c in default)
    assert {"sweep_axis", "sweep_level"} <= set(Experiment._exclude_from_cls_uid())
    # preprocessing levels set for EEG and MEG data
    with pytest.raises(ValueError, match="'sampling_rate' is for"):
        experiment_config.build_experiment_configs(
            "emg", "pose", model=["dummy"], quiet=True, sweep=["preprocessing"]
        )


def test_foundation_models_default_to_lpft():
    configs = experiment_config.build_experiment_configs(
        "eeg", "ern", model=["reve", "eegnet"], quiet=True
    )
    schedulers = {
        "downstream_model_wrapper" in c: type(
            LightningOptimizer(**dict(c["lightning_optimizer_config"])).scheduler
        ).__name__
        for c in configs
    }
    assert schedulers == {True: "TwoPhaseCosine", False: "OneCycleLR"}


def test_fmri_mlp_reads_the_window_at_the_default_rate():
    config = experiment_config.build_experiment_configs(
        "fmri", "image", model="fmri_mlp", quiet=True
    )[0]
    assert config["brain_model_config.n_repetition_times"] == round(
        config["data.duration"]
    )


def test_default_preset_skips_classic_models():
    configs = experiment_config.build_experiment_configs(
        "fmri", "image", model="sit", quiet=True
    )
    assert {c["downstream_model_wrapper.aggregation"] for c in configs} == {"mean"}


def test_wrapper_group_expands_once_per_preset(monkeypatch: pytest.MonkeyPatch):
    def n_configs(wrapper: str | list[str] | None, model: str | dict = "reve") -> int:
        configs = experiment_config.build_experiment_configs(
            "eeg", "ern", model=model, downstream_wrapper=wrapper, quiet=True
        )
        return len(configs)

    n_default = n_configs(None)
    assert (
        n_configs("main") == n_configs(["main", "lpft_no-agg_attentive"]) == 4 * n_default
    )
    config = registry.load_model_config("reve")
    config["downstream_model_wrapper"]["lora_target_modules"] = None
    assert n_configs("main", config) == 4 * n_default, "overrides may name its targets"
    monkeypatch.setattr(experiment_config, "load_model_config", lambda name: config)
    assert n_configs("main") == 3 * n_default, "no LoRA without target modules (BBL)"


_MNI_SPACES = sorted(
    ["mni", "mni2fsaverage4", "mni2fsaverage5", "mni2fsaverage6"]
    + ["mni2schaefer100", "mni2difumo64", "mni2brainnetome246"]
)
_FSAVERAGE = ["fsaverage4", "fsaverage5", "fsaverage6"]
# the task's own spaces/ files: its default study's, also offered by BOLD5000's fMRIPrep tree
_TASK_SPACES = ["cifti2flat", "fslr32k", "mni6_96", "schaefer400_tians3"]


@pytest.mark.usefixtures("public_tasks")
@pytest.mark.parametrize(
    ("dataset", "expected"),
    [
        (
            None,
            sorted(
                [*_FSAVERAGE, *_MNI_SPACES, *_TASK_SPACES]
                + ["schaefer400x17", "schaefer400x7_tians3"]
            ),
        ),
        (
            "chang2019bold5000",
            sorted(
                [*_FSAVERAGE, *_MNI_SPACES, *_TASK_SPACES]
                + ["schaefer400x17", "schaefer400x7_tians3"]
            ),
        ),
    ],
)
def test_every_fmri_image_space_gets_its_own_config(
    dataset: str | None, expected: list[str]
) -> None:
    def uids(**kwargs: tp.Any) -> dict[str, str]:
        configs = experiment_config.build_experiment_configs(
            "fmri", "image", model="fmri_mlp", dataset=dataset, quiet=True, **kwargs
        )
        seed = configs[0]["seed"]
        # not Experiment(**c).infra.uid(): exca then breaks later model_construct runs;
        # not c.to_uid(): a space replacing data.neuro leaves pipeline markers to the model
        return {
            c.pop("space_name"): json.dumps(c, sort_keys=True, default=str)
            for c in configs
            if c["seed"] == seed
        }

    ((base, base_uid),) = uids().items()
    by_space = uids(space="all")
    assert sorted(by_space) == expected
    assert len(set(by_space.values())) == len(by_space)
    assert by_space[base] == base_uid


@pytest.mark.usefixtures("public_tasks")
def test_every_fmri_space_projection_validates() -> None:
    configs = experiment_config.build_experiment_configs(
        "fmri",
        "image",
        model="fmri_mlp",
        dataset="Allen2022MassiveRaw",
        space="all",
        quiet=True,
    )
    for config in configs:
        # a task space's own pipeline replaces data.neuro and has no projection
        projection = config["data.neuro"].get("projection")
        if projection is not None:
            neuro.BaseFmriProjector.model_validate(dict(projection))


@pytest.mark.usefixtures("public_tasks")
def test_music_folds_test_the_other_composition() -> None:
    events = pd.DataFrame(
        {
            "type": "Stimulus",
            "start": 0.0,
            "duration": 1.0,
            "timeline": f"s{s}{c}",
            "subject": f"s{s}",
            "composition": c,
        }
        for s in range(10)
        for c in "AB"
    )
    for task, test in (("music", "B"), ("_music_swapped_compositions", "A")):
        config = experiment_config.build_experiment_configs(
            "fmri", task, model="fmri_mlp", quiet=True
        )[0]
        out = events
        for name in ("split", "heldout_composition_test", "heldout_composition_train"):
            step = dict(config[f"data.study.{name}"])
            out = getattr(ns.events.transforms, step.pop("name"))(**step)(out)
        assert ((out.split == "test") == (out.composition == test)).all(), task


def test_fslr32k_reads_the_cifti_cortex() -> None:
    space = ConfDict.from_yaml(registry._device_space_paths("fmri")["fslr32k"])
    projection = dict(space["data.neuro.projection"])
    projection.pop("=replace=")
    projector = neuro.BaseFmriProjector.model_validate(projection)
    assert projector.apply_after_cache(torch.zeros(91282, 2).numpy()).shape == (59412, 2)


def _study_config(
    volume: str | None = "MNI152NLin2009cAsym", **extra: tp.Any
) -> ConfDict:
    steps: dict[str, tp.Any] = {"source": {"name": "Study"}}
    if volume is not None:
        query = f'type != "Fmri" or space == "{volume}"'
        steps["filter_fmri_space"] = {"name": "QueryEvents", "query": query}
    steps["split"] = {"name": "PredefinedSplit"}
    return ConfDict({"default_space": "mni2fsaverage5", "data.study": steps, **extra})


def test_available_spaces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    own = tmp_path / "parcels.yaml"
    own.write_text("marker: parcels\n", encoding="utf8")
    monkeypatch.setattr(
        experiment_config, "_task_variant_paths", lambda *_: {"parcels": own}
    )
    config = _study_config(available_spaces=["fsaverage5"])
    shared = list(registry._device_space_paths("fmri"))
    with pytest.warns(UserWarning, match="Skipping space"):
        variants = experiment_config._space_variants(
            config, "fmri", "task", [None, "parcels", *shared]
        )
    assert set(variants) == {"mni2fsaverage5", "parcels", "fsaverage5"}, (
        "the default space, own spaces/ files and listed shared spaces"
    )
    assert variants["parcels"]["marker"] == "parcels"
    # datasets/ variant: no own spaces/ files
    config = _study_config(available_spaces=["fsaverage5"])
    with pytest.warns(UserWarning, match="Skipping space"):
        variants = experiment_config._space_variants(
            config, "fmri", "task", [None, "parcels"], dataset_variant=True
        )
    assert set(variants) == {"mni2fsaverage5"}


def test_a_replacing_space_keeps_the_task_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = tmp_path / "volume.yaml"
    own.write_text("data.neuro: {=replace=: true, name: FmriPipeline}\n", encoding="utf8")
    monkeypatch.setattr(
        experiment_config, "_task_variant_paths", lambda *_: {"volume": own}
    )
    config = _study_config()
    config["data.neuro"] = {"name": "FmriExtractor", "offset": 4}
    (variant,) = experiment_config._space_variants(
        config, "fmri", "t", ["volume"]
    ).values()
    assert variant["data.neuro.pipeline.crop.offset"] == 4


def test_spaces_select_their_fmri_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiment_config, "_task_variant_paths", lambda *_: {})
    config = _study_config(available_spaces=["fsaverage5"])
    variants = experiment_config._space_variants(
        config, "fmri", "task", [None, "fsaverage5"]
    )
    mni, native = variants["mni2fsaverage5"], variants["fsaverage5"]
    for variant in (mni, native):
        assert list(variant["data.study"]) == ["source", "filter_fmri_space", "split"]
    assert mni["data.study.filter_fmri_space.query"].endswith('"MNI152NLin2009cAsym"')
    assert native["data.study.filter_fmri_space.query"].endswith('"fsaverage"')
    # without MNI volumes a dataset declares no filter: its native space brings one
    native_only = _study_config(None, default_space="fsaverage5")
    (variant,) = experiment_config._space_variants(
        native_only, "fmri", "task", None
    ).values()
    assert variant["data.study.filter_fmri_space.query"].endswith('"fsaverage"')
    with pytest.raises(ValueError, match="does not say which fMRI volume"):
        experiment_config._space_variants(_study_config(None), "fmri", "task", None)


def test_model_default_and_compatible_spaces() -> None:
    model = {
        "brain_model_config": {"=replace=": True, "name": "FmriLinear"},
        "default_space": "mni",
        "compatible_spaces": ["mni"],
    }
    undeclared = {"brain_model_config": model["brain_model_config"]}
    with pytest.raises(ValueError, match="must declare compatible_spaces"):
        experiment_config.build_experiment_configs(
            "fmri", "image", model=undeclared, quiet=True
        )
    configs = experiment_config.build_experiment_configs(
        "fmri", "image", model=model, quiet=True
    )
    assert {c["space_name"] for c in configs} == {"mni"}
    assert not {"default_space", "compatible_spaces"} & set(configs[0])
    requested = ["mni", "mni2fsaverage4", "mni2fsaverage5"]
    skipped = r"Skipping space\(s\) \['mni2fsaverage4', 'mni2fsaverage5'\]"
    with pytest.warns(UserWarning, match=skipped):
        configs = experiment_config.build_experiment_configs(
            "fmri", "image", model=model, space=requested, quiet=True
        )
    assert {c["space_name"] for c in configs} == {"mni"}
    with pytest.raises(ValueError, match="No experiment left"):
        with pytest.warns(UserWarning):
            experiment_config.build_experiment_configs(
                "fmri", "image", model=model, space="fsaverage5", quiet=True
            )


_UNSCALED = {
    "data.neuro.scaler": None,
    "data.neuro.clamp": None,
    "data.neuro.scale_factor": 1e6,
}
_STREAM_ONLY_DIFF: dict[str, dict[str, tp.Any]] = {
    "sleep_onset": {
        **_UNSCALED,
        "data.neuro.frequency": "native",
        "data.neuro.filter": None,
        "data.neuro.notch_filter": None,
        "stream_by": "timeline_id",
        "trainer_config.monitor": "val/wbmae_stream_mean",
    },
    "motor_imagery": {
        **_UNSCALED,
        "data.group_ids.stream_id.name": "LabelEncoder",
        "data.group_ids.stream_id.event_types": "Eeg",
        "data.group_ids.stream_id.event_field": ["subject", "session"],
        "stream_by": "stream_id",
        "trainer_config.monitor": "val/bal_acc_stream_mean",
    },
}


def _bal_acc_stream_mean(n: int) -> dict:
    return {
        "log_name": "bal_acc_stream_mean",
        "name": "PerGroupMetric",
        "metric_name": "Accuracy",
        "kwargs": {"task": "multiclass", "num_classes": n, "average": "macro"},
        "reduction": "mean",
        "group_by": "stream_id",
    }


_WBMAE_STREAM_MEAN = {
    "log_name": "wbmae_stream_mean",
    "name": "PerGroupMetric",
    "metric_name": "BinnedMAE",
    "kwargs": {
        "bin_boundaries": [0.0, 40.0, 90.0, 300.0, 600.0],
        "bin_weights": [10.0, 5.0, 3.0, 1.0],
    },
    "reduction": "mean",
    "group_by": "timeline_id",
}
# task -> stream metrics from the number of outputs, as the stream configs' operator.add
_STREAM_METRICS = {
    "sleep_onset": lambda n: get_sleep_onset_metric_configs() + [_WBMAE_STREAM_MEAN],
    "motor_imagery": lambda n: (
        get_classification_metric_configs(n) + [_bal_acc_stream_mean(n)]
    ),
}
# (task, stream dataset) -> extra diff; Muse is curated, so no random start
_STREAM_DATASET_DIFF: dict[tuple[str, str | None], dict[str, tp.Any]] = {
    ("sleep_onset", dataset): {
        "data.study.annotate_sleep_onset.random_start_splits": ["val", "test"]
    }
    for dataset in ["kemp2000analysis", "alvarez2022haaglanden", "ghassemi2018you"]
}
# stream: supplied Muse session split (Codabench warm-up test set); core: PSG participants
_STREAM_IGNORED: dict[tuple[str, str | None], tuple[str, ...]] = {
    ("sleep_onset", None): (
        "data.study.split",
        "data.study.annotate_sleep_onset.max_pre_n2_s",
    )
}
# stream: pre-swap Dreyer2023 until the Challenge closes (21 Nov 2026), then motor_imagery
_NO_PART_C_QUERY = {
    "data.study.remove_rerecorded_subjects.name": None,
    "data.study.remove_rerecorded_subjects.query": None,
}
_STREAM_DATASET_DIFF |= {
    # stream also keeps its 1-5 s window over the feedback onset (~3 s); core ends before
    ("motor_imagery", None): {
        **_NO_PART_C_QUERY,
        "data.start": 1.0,
        "data.duration": 4.0,
    },
    ("motor_imagery", "tangermann2012"): _NO_PART_C_QUERY,
    ("motor_imagery", "dreyer2023"): {
        **_NO_PART_C_QUERY,
        "data.channel_positions.layout_or_montage_name": "standard_1005",
        "data.study.split.name": "PredefinedSplit",
        "data.study.split.col_name": "split",
        "data.study.split.test_split_query": "subject.isin(["
        + ", ".join(f"'Dreyer2023Large/{i}'" for i in range(61, 82))
        + "])",
        "data.study.split.valid_split_by": "subject",
        "data.study.split.split_by": None,
        "data.study.split.test_split_ratio": None,
        "data.study.split.test_random_state": None,
    },
}
# stream dataset -> core dataset, where they differ (None: task default)
_STREAM_TO_CORE_DATASET: dict[str, dict[str | None, str | None]] = {
    "sleep_onset": {None: "interaxon2026muse", "kemp2000analysis": None},
    "motor_imagery": {None: "dreyer2026proteus", "dreyer2023": None},
}


@pytest.mark.parametrize(
    "task,dataset",
    [
        (task, dataset)
        for task in _STREAM_ONLY_DIFF
        for dataset in [
            None,
            *(
                p.stem
                for p in (
                    registry._resolve_task_dir("eeg", f"_{task}_stream") / "datasets"
                ).glob("*.yaml")
            ),
        ]
    ],
)
def test_stream_task_diff(task: str, dataset: str | None):
    core_dataset = _STREAM_TO_CORE_DATASET[task].get(dataset, dataset)
    core_config = experiment_config.merge_task_config("eeg", task, core_dataset)
    stream_config = experiment_config.merge_task_config("eeg", f"_{task}_stream", dataset)
    for config in (core_config, stream_config):
        Data(**config["data"])
    core, stream = core_config.flat(), stream_config.flat()
    diff = {k: stream.get(k) for k in core | stream if core.get(k) != stream.get(k)}
    ignored = _STREAM_IGNORED.get((task, dataset), ())
    diff = {k: v for k, v in diff.items() if not k.startswith(ignored)}
    metrics = _STREAM_METRICS[task](stream["brain_model_output_size"])
    assert diff == {
        **_STREAM_ONLY_DIFF[task],
        **_STREAM_DATASET_DIFF.get((task, dataset), {}),
        **ConfDict(metrics=metrics).flat(),
        "data.test_batch_size": 1,
    }


def test_suite_builds_one_config_per_item() -> None:
    configs = experiment_config.build_experiment_configs(
        "eeg", "lite", model="eegnet", quiet=True
    )
    seed = configs[0]["seed"]
    built = {
        (c["task_name"], c["data.study.source.name"])
        for c in configs
        if c["seed"] == seed
    }
    evals = registry.load_suite("eeg", "lite")["evals"]
    assert built == {(item["task"], item["dataset"]) for item in evals}


def test_task_tokens_build_their_datasets() -> None:
    configs = experiment_config.build_experiment_configs(
        "eeg", ["image:gifford2022", "n170"], model="eegnet", quiet=True
    )
    assert {(c["task_name"], c["data.study.source.name"]) for c in configs} == {
        ("image", "Gifford2022Large"),
        ("n170", "Kappenman2021ErpN170"),
    }


@pytest.mark.parametrize("mode", ["debug", "prepare"])
def test_short_runs_drop_the_adaptation_scheduler(mode: str) -> None:
    # one-epoch runs end before LP-FT's unfreeze step, which TwoPhaseCosine rejects
    configs = experiment_config.build_experiment_configs(
        "eeg", "ern", model="reve", debug=mode == "debug", prepare=mode == "prepare"
    )
    assert configs[0]["lightning_optimizer_config.scheduler"] is None


def test_a_dataset_with_a_manual_step_is_skipped_only_among_several(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    import neuralset as ns

    class _Study:
        def __init__(self, name: str, **kwargs: tp.Any) -> None:
            self.name = name
            self.path = tmp_path / name

        def download(self) -> None:
            if self.name != "Mne2013SampleEeg":
                raise NotImplementedError("Dataset not available to download yet.")

    monkeypatch.setattr(ns, "Study", _Study)
    tasks = ["audiovisual_stimulus", "artifact"]
    configs = experiment_config.build_experiment_configs(
        "eeg", tasks, model="eegnet", download=True, quiet=True
    )
    assert [c["task_name"] for c in configs] == ["audiovisual_stimulus"]
    assert "manual-download-datasets" in caplog.text
    # a single dataset still fails loudly
    with pytest.raises(NotImplementedError):
        experiment_config.build_experiment_configs(
            "eeg", "artifact", model="eegnet", download=True, quiet=True
        )


def test_unreleased_datasets_are_skipped_or_reported(plugin_dataset: tp.Callable) -> None:
    # a study no installed package defines: its loader is not released yet
    study = "data:\n  study:\n    source:\n      name: Unreleased2099Eeg\n"
    plugin_dataset("eeg/n170", study)
    plugin_dataset("eeg/ern", study)
    build = functools.partial(
        experiment_config.build_experiment_configs, "eeg", model="eegnet", quiet=True
    )
    with pytest.warns(UserWarning, match=r"Skipping 1 .*: n170 \(Unreleased2099Eeg\)"):
        configs = build("n170:Kappenman2021ErpN170,plugin2026")
    assert {c["data.study.source.name"] for c in configs} == {"Kappenman2021ErpN170"}
    match = "task 'n170': its dataset Unreleased2099Eeg is not released yet"
    with pytest.raises(experiment_config.UnreleasedDatasetError, match=match) as error:
        build("n170:plugin2026")
    assert str(error.value).endswith("/tasks/eeg/n170.html")
    with pytest.raises(experiment_config.UnreleasedDatasetError, match="ern \\(Unr"):
        build(["n170:plugin2026", "ern:plugin2026"])


def test_download_creates_the_folder_a_study_files_itself_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import neuralset as ns

    downloaded = []

    class _Study:  # files itself one level down, as MOABB studies (DATA_DIR/moabb/<name>)
        def __init__(self, name: str, **kwargs: tp.Any) -> None:
            self.path = tmp_path / "moabb" / name

        def download(self) -> None:
            assert self.path.parent.is_dir()
            downloaded.append(self.path)

    monkeypatch.setattr(ns, "Study", _Study)
    config = ConfDict(
        {"data": {"study": {"source": {"name": "X", "path": str(tmp_path)}}}}
    )
    assert experiment_config._download_dataset(config)
    assert downloaded == [tmp_path / "moabb" / "X"]


def test_pooled_source(tmp_path: Path) -> None:
    infra = {"backend": "Cached", "folder": str(tmp_path / "cache")}
    source = {
        "name": "ConcatStudies",
        "path": str(tmp_path),
        "infra": infra,
        "steps": {
            "Test2023Meg": {"name": "Test2023Meg"},
            "Test2024Eeg": {"name": "Test2024Eeg", "path": "x"},
        },
    }
    studies = registry.source_studies(source)
    assert [s["path"] for s in studies] == [str(tmp_path), "x"]
    assert all(s["infra"] == infra for s in studies)
    assert registry.source_label(source) == "Test2023Meg+Test2024Eeg"
    assert registry.source_label({"name": "Test2023Meg"}) == "Test2023Meg"
    config = ConfDict({"data": {"study": {"source": source}}})
    experiment_config._apply_debug_overlay(config)
    queries = [s["query"] for s in config["data.study.source.steps"].values()]
    assert queries == [registry.DEBUG_STUDY_QUERIES.get(n) for n in source["steps"]]


@pytest.mark.parametrize("selection", [{"dataset": "all"}, {"model": "all_classic"}])
def test_fnirs_motor_execution_configs_validate(
    selection: dict[str, tp.Any], tmp_path: Path
) -> None:
    """All configs of a command are validated together: one bad one stops the others."""
    configs = experiment_config.build_experiment_configs(
        "fnirs", "motor_execution", quiet=True, **selection
    )
    for config in configs:
        config["data.neuro.infra.folder"] = str(tmp_path / "cache")
        config["data.study.source.path"] = str(tmp_path)
        # not Experiment(**config): exca then breaks later model_construct runs
        Data(**config["data"])
        BaseBrainModelConfig(**config["brain_model_config"])


def test_bak2019open_reads_haemoglobin_as_released() -> None:
    (config, *_) = experiment_config.build_experiment_configs(
        "fnirs", "motor_execution", dataset="bak2019open", quiet=True
    )
    neuro = config["data.neuro"]
    # HbO/HbR already, and no optode coordinates to compute distances from
    assert neuro["distance_threshold"] is None
    assert not neuro["compute_optical_density"] and not neuro["compute_heamo_response"]


def test_every_device_baseline_is_of_the_baseline_kind() -> None:
    """So that the learning-rate and batch-size sweeps leave them out."""
    names = {m for models in registry.DEVICE_BASELINE_MODELS.values() for m in models}
    kinds = {m: experiment_config._model_kind(m) for m in names}
    assert set(kinds.values()) == {"baseline"}, kinds
