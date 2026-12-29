# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import typing as tp
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from exca import ConfDict

from . import sweep, transforms
from .data import Data
from .plots import capability
from .test_data import _study_with


def test_sweep_levels_survive_the_grid() -> None:
    for axis in sweep.available_axes():
        if sweep.axis_kind(axis) != "degradation":
            continue
        flat = sweep.load_sweep_grid(axis).flat()
        assert flat and all(isinstance(v, list) and v for v in flat.values()), axis
        # the results table's levels: two degraded levels of the axis
        spec = sweep.load_axis(axis)
        levels = {float(x) for x in spec[spec["x"]]}
        for device in (None, *capability.DEVICE_TABLE_LEVELS):
            table = capability.table_levels(axis, device)
            assert len(table) == 2 and table <= levels - {max(levels)}, (axis, device)
    with pytest.raises(ValueError, match="Unknown sweep axis"):
        sweep.load_sweep_grid("nope")


def _results(
    task: str,
    model: str,
    score: Callable[[float], float],
    metric: str = "test/bal_acc",
    loss: str = "CrossEntropyLoss",
) -> list[dict[str, tp.Any]]:
    spec = sweep.load_axis("train_qty")
    return [
        {
            "perturb_axis": "train_qty",
            "perturb_value": float(x),
            "task_name": task,
            "dataset_name": "d",
            "brain_model_name": model,
            "loss": {"name": loss},
            metric: score(float(x)),
        }
        for x in spec[spec["x"]]
    ]


def test_aggregate_perturbations(tmp_path: Path) -> None:
    spec = sweep.load_axis("train_qty")
    lowest = min(spec[spec["x"]])

    def log_linear(x: float) -> float:  # 0.5 at the lowest fraction, 1 at the anchor
        return 0.5 + 0.5 * math.log(x / lowest) / math.log(1 / lowest)

    results = _results("t", "EEGNet", log_linear) + _results(
        "t", "DummyPredictor", lambda x: 0.25
    )
    mapping = {"CrossEntropyLoss": "test/bal_acc"}
    scores = sweep.aggregate_perturbations(results, mapping, tmp_path)
    row = scores.set_index("model").loc["EEGNet"]
    # retention [0.5, 1] over log x in [0, 1]; on the dummy-to-perfect scale [1/3, 1]
    assert row["robustness"] == pytest.approx(0.75)
    assert row["robustness_norm"] == pytest.approx(2 / 3)
    capability_scores = pd.read_csv(
        tmp_path / "perturb" / "capability_scores_auc.csv", index_col=[0, 1]
    )
    assert capability_scores.loc[("EEGNet", "Few-shot"), "mean"] == pytest.approx(2 / 3)
    per_model = pd.read_csv(tmp_path / "perturb" / "perturb_model_scores.csv")
    assert per_model.set_index("model").loc["EEGNet", "n_items"] == 1
    assert (tmp_path / "perturb" / "perturb_train_qty.png").exists()
    # spaces are items of their own; a curve missing a level is not scored
    other_space = [{**r, "space_name": "mni"} for r in results]
    scores = sweep.aggregate_perturbations(results + other_space[1:], mapping, tmp_path)
    by_space = scores[scores["model"] == "EEGNet"].set_index("space")["robustness"]
    assert by_space[""] == pytest.approx(0.75) and pd.isna(by_space["mni"])
    # nor is any curve when a level is missing for every model
    partial = [r for r in results if r["perturb_value"] != lowest]
    assert (
        sweep.aggregate_perturbations(partial, mapping, tmp_path)["robustness"]
        .isna()
        .all()
    )
    # a model of its own space, where no Dummy ran, gets the task's Dummy floor
    parcels = [{**r, "space_name": "parcels"} for r in _results("t", "M", log_linear)]
    sweep.aggregate_perturbations(results + parcels, mapping, tmp_path)
    capability_scores = pd.read_csv(
        tmp_path / "perturb" / "capability_scores_auc.csv", index_col=[0, 1]
    )
    assert capability_scores.loc[("M", "Few-shot"), "mean"] == pytest.approx(2 / 3)


def test_aggregate_perturbations_metrics_and_handcrafted(tmp_path: Path) -> None:
    def flat(x: float) -> float:
        return 0.6

    word = "test/full_retrieval/inv_norm_rank_mean_instance-agg"
    retrieval = "test/full_retrieval/inv_norm_rank_mean"
    results = (
        _results("p3", "xdawn_ts_lr", flat)
        + _results("p3", "cov_ts_lr", flat)  # not p3's pipeline
        + _results("sleep_stage", "cov_ts_lr", flat)
        + [
            {**r, retrieval: 0.5}
            for r in _results("word", "EEGNet", flat, metric=word, loss="ClipLoss")
        ]
    )
    mapping = {"CrossEntropyLoss": "test/bal_acc", "ClipLoss": retrieval}
    scores = sweep.aggregate_perturbations(results, mapping, tmp_path, device="eeg")
    assert scores.set_index("task").loc["word", "metric"] == word
    per_model = pd.read_csv(tmp_path / "perturb" / "perturb_model_scores.csv")
    per_model = per_model.set_index("model")
    assert per_model.loc["feature_based", "n_items"] == 2
    assert "cov_ts_lr" not in per_model.index


def test_noise_bands_are_sampled_by_every_model() -> None:
    from neuralbench import registry
    from neuralbench.experiment_config import load_default_config

    for device, band in transforms.NoiseInjection.BANDS.items():
        default = load_default_config(device)["data"]["neuro"]["frequency"]
        models = registry.DEVICE_CLASSIC_MODELS.get(device, [])
        for model in {*models, *registry.DEVICE_FM_MODELS.get(device, [])}:
            neuro = (registry.load_model_config(model).get("data") or {}).get("neuro")
            rate = (neuro or {}).get("frequency", default)
            if isinstance(rate, int | float):
                assert band <= rate / 2, (device, model, rate)


def test_follow_extractor() -> None:
    # e.g. a model's adapt_neuralbench_config sets the rate or projection after the grid
    noise = {"name": "NoiseInjection", "target_snr_db": 6}
    config = ConfDict({"data": {"neuro": {"frequency": 120.0, "batch_transform": noise}}})
    sweep.resolve_task_levels(config, config.copy(), "eeg")
    config["data.neuro.frequency"] = 200.0
    sweep.follow_extractor(config, "eeg")
    banded = {**noise, "band": 60.0, "frequency": 200.0}
    assert config["data.neuro.batch_transform"] == banded
    fsaverage5 = {
        "name": "SurfaceProjector",
        "mesh": "fsaverage5",
        "spatial_downsampling": "mean",
    }
    fsaverage6 = {"name": "SurfaceProjector", "mesh": "fsaverage6"}
    subset = {"name": "SpatialSubset", "fraction": 0.25}
    neuro = {"frequency": 1.0, "projection": fsaverage5, "batch_transform": subset}
    config = ConfDict({"data": {"neuro": neuro}})
    sweep.resolve_task_levels(config, config.copy(), "fmri")
    config["data.neuro"].pop("projection")
    config["data.neuro.projection"] = fsaverage6
    sweep.follow_extractor(config, "fmri")
    assert config["data.neuro.batch_transform.projection"] == fsaverage6
    # a pipeline extractor's noise, after its resampling
    pipeline = {"resample": {"name": "Resample", "frequency": 1.0}}
    config = ConfDict(
        {"data": {"neuro": {"pipeline": pipeline, "batch_transform": noise}}}
    )
    sweep.resolve_task_levels(config, config.copy(), "fmri")
    config["data.neuro.pipeline.resample.frequency"] = 0.5
    sweep.follow_extractor(config, "fmri")
    assert config["data.neuro.pipeline.noise.frequency"] == 0.5


def test_resolve_task_levels() -> None:
    subsample = {"name": "SubsampleTrainVal", "fraction": 0.1}
    data = {"study": {"source": {"name": "S"}, "sub": subsample}}
    config = ConfDict({"seed": 34, "data": {**data, "target": {"event_field": "code"}}})
    sweep.resolve_task_levels(config, config.copy(), "fmri")
    assert config["data.study.sub.stratify_by"] == "code"
    assert config["data.study.sub.random_state"] == 34
    config = ConfDict({"data": data})
    sweep.resolve_task_levels(config, config.copy(), "fmri")
    assert "stratify_by" not in config["data.study.sub"]  # no target event field
    assert "random_state" not in config["data.study.sub"]  # no seed
    augmentation = {"name": "BraindecodeAugmentation", "augmentation": "BandRotation"}
    task_config = ConfDict({"data": {"neuro": {"batch_transform": augmentation}}})
    noise = {"name": "NoiseInjection", "target_snr_db": 6}
    config = task_config.copy()
    config.update({"data.neuro.batch_transform": noise})  # as the snr grid merges it
    sweep.resolve_task_levels(config, task_config, "fmri")
    assert config["data.neuro.batch_transform"] == [noise, augmentation]
    config = ConfDict({"data": {"neuro": {"frequency": 200.0}}})
    config.update({"data.neuro.batch_transform": noise})
    sweep.resolve_task_levels(config, config.copy(), "eeg")  # the band of EEG
    banded = {**noise, "band": 60.0, "frequency": 200.0}
    assert config["data.neuro.batch_transform"] == banded
    own = {"name": "RegressionBinSampler", "bin_edges": [0.0, 1.0]}
    task_config = ConfDict({"data": {"sampler": own}})
    config = task_config.copy()
    floor = {"name": "MinSamplesSampler", "min_samples": 16}
    config.update({"data.sampler": floor})  # as the train_qty grid merges it
    sweep.resolve_task_levels(config, task_config, "fmri")
    assert config["data.sampler"] == {**floor, "sampler": own}
    projection = {"name": "AtlasProjector", "atlas": "difumo"}
    task_config = ConfDict({"data": {"neuro": {"projection": projection}}})
    subset = {"name": "SpatialSubset", "fraction": 0.25}
    config = task_config.copy()
    config.update({"data.neuro.batch_transform": subset})  # as the spatial grid merges it
    sweep.resolve_task_levels(config, task_config, "fmri")
    assert config["data.neuro.batch_transform"] == {**subset, "projection": projection}
    average = {"name": "ParcelAverage", "atlas": "schaefer400_tians3"}
    neuro = {"name": "Pipeline", "pipeline": {"parcels": average}}
    config = ConfDict({"data": {"neuro": {**neuro, "batch_transform": subset}}})
    sweep.resolve_task_levels(
        config, config.copy(), "fmri"
    )  # e.g. Brain-JEPA's FmriPipeline
    parcels = {"name": "CiftiParcelAverageProjector", "atlas": "schaefer400_tians3"}
    assert "batch_transform" not in config["data.neuro"]
    pipeline = config["data.neuro.pipeline"]
    assert list(pipeline) == ["parcels", "collate", "spatial_subset"]
    assert pipeline["spatial_subset"] == {**subset, "projection": parcels}


def test_experiment_perturbation(build_data: Callable[..., Data]) -> None:
    def perturbation(**overrides: tp.Any) -> tuple[str | None, float | None]:
        experiment = SimpleNamespace(data=build_data(seed=7, **overrides))
        return sweep.experiment_perturbation(experiment)  # type: ignore[arg-type]

    subsample = {"name": "SubsampleTrainVal", "fraction": 0.1}
    noise = {"name": "NoiseInjection", "target_snr_db": 6.0}
    neuro = {"name": "MneRaw", "event_types": "Eeg"}
    assert perturbation(study=_study_with(build_data, sub=subsample)) == (
        "train_qty",
        0.1,
    )
    assert perturbation(neuro={**neuro, "batch_transform": [noise]}) == ("snr", 6.0)
    subset = {"name": "ChannelSubset", "n": 4}
    positions = {"name": "ChannelPositions", "batch_transform": subset}
    assert perturbation(channel_positions=positions) == ("channels", 4)
    spatial = {"name": "SpatialSubset", "fraction": 0.25}
    assert perturbation(neuro={**neuro, "batch_transform": spatial}) == ("spatial", 0.25)
    assert perturbation(neuro={**neuro, "picks": ["Fp1", "Fp2"]}) == (None, None)
    assert perturbation() == (None, None)


def test_robustness_score_over_log_x() -> None:
    xs, ys = [0.01, 0.1, 1.0], [0.0, 1.0, 1.0]
    # linear x: the 0.1-1 plateau is 91% of the range; log x: half of it
    assert sweep.robustness_score(xs, ys) == pytest.approx(1 - 0.09 / 2 / 0.99)
    assert sweep.robustness_score(xs, ys, log_x=True) == pytest.approx(0.75)


def test_sensitivity_axes_are_well_formed() -> None:
    kinds = set(tp.get_args(sweep.ModelKind))
    sensitivity = [
        a for a in sweep.available_axes() if sweep.axis_kind(a) == "sensitivity"
    ]
    assert {a for axes in sweep.AXIS_GROUPS.values() for a in axes} <= set(sensitivity)
    for axis in sensitivity:
        spec = sweep.load_axis(axis)
        values = list(spec["levels"].values())
        assert values.count(sweep.DEFAULT_LEVEL) == 1, axis
        assert set(spec.get("applies_to", kinds)) <= kinds, axis
        how = [k for k in ("scale", "set", "resolve") if k in spec]
        mappings = all(isinstance(v, dict) for v in values if v != sweep.DEFAULT_LEVEL)
        assert len(how) == 1 or (not how and mappings), axis
        with pytest.raises(ValueError, match="sensitivity axis"):
            sweep.load_sweep_grid(axis)
    # foundation models keep their own preprocessing unless asked for
    for axis in sweep.AXIS_GROUPS["preprocessing"]:
        assert sweep.load_axis(axis)["applies_to"] == ["task_specific"], axis
    assert sweep.load_axis("shared_preprocessing")["applies_to"] == ["foundation"]


def test_expand_axes() -> None:
    assert sweep.expand_axes(["snr", "optimization", "lr"]) == [
        "snr",
        *sweep.AXIS_GROUPS["optimization"],
    ]


def _config(**fields: tp.Any) -> ConfDict:
    config = ConfDict(
        {
            "seed": 33,
            "data": {"batch_size": 64, "neuro": {"filter": [0.1, 75.0], "clamp": 20.0}},
            "trainer_config": {"n_epochs": 40, "patience": 1},
            "lightning_optimizer_config": {
                "optimizer": {"lr": 1e-4, "kwargs": {"weight_decay": 0.05}},
                "scheduler": {"name": "TwoPhaseCosine", "probe_lr": 5e-4},
            },
        }
    )
    config.update(fields)
    return config


def test_apply_level() -> None:
    config = _config()
    assert sweep.apply_level(sweep.load_axis("lr"), config, 0.3)
    assert (
        config["lightning_optimizer_config.optimizer.lr"] == 3e-5
    )  # not 3.0000000000000004e-05
    assert config["lightning_optimizer_config.scheduler.probe_lr"] == 1.5e-4
    assert (
        "kwargs" not in config["lightning_optimizer_config.scheduler"]
    )  # not set: skipped
    config = _config()
    assert sweep.apply_level(sweep.load_axis("epochs"), config, 0.5)
    assert (
        config["trainer_config.n_epochs"] == 20 and config["trainer_config.patience"] == 1
    )
    config = _config()
    assert sweep.apply_level(sweep.load_axis("band_pass"), config, None)
    assert config["data.neuro.filter"] is None
    config = _config()
    level = sweep.load_axis("scaling")["levels"]["no clamp"]
    assert sweep.apply_level(sweep.load_axis("scaling"), config, level)
    assert config["data.neuro.clamp"] is None and config["data.neuro.filter"] == [
        0.1,
        75.0,
    ]
    with pytest.raises(ValueError, match="None of"):
        sweep.apply_level({"scale": ["data.nope"]}, _config(), 2.0)


def test_set_split_state() -> None:
    def split(**steps: tp.Any) -> ConfDict:
        return _config(data={"study": {"source": {"name": "S"}, **steps}})

    config = split(split={"name": "SklearnSplit", "valid_random_state": 33})
    assert sweep.set_split_state(config, 2)
    assert config["data.study.split.valid_random_state"] == 2
    assert config["data.study.split.test_random_state"] == 2
    # a predefined test set: its drawn validation set, the default
    config = split(split={"name": "PredefinedSplit", "test_split_query": "x"})
    assert sweep.set_split_state(config, 2)
    assert config["data.study.split.valid_random_state"] == 2
    assert "test_random_state" not in config["data.study.split"]
    for step in ({"valid_split_by": None}, {"valid_split_query": "run == 2"}):
        assert not sweep.set_split_state(
            split(split={"name": "PredefinedSplit", **step}), 2
        )
    # a predefined test set and a chronological validation set (Wei2022b)
    steps = {
        "split": {"name": "PredefinedSplit", "valid_split_by": None},
        "valid_split": {"name": "ChronologicalSplit"},
    }
    assert not sweep.set_split_state(split(**steps), 2)
    config = split(split={"name": "SimilaritySplit", "use_sklearn_split": True})
    assert sweep.set_split_state(config, 2)
    assert not sweep.set_split_state(split(split={"name": "SimilaritySplit"}), 2)
    assert not sweep.set_split_state(split(split={"name": "DeterministicSplit"}), 2)
    with pytest.raises(ValueError, match="Unknown split"):
        sweep.set_split_state(split(split={"name": "OtherSplit"}), 2)


def test_set_probe_depth() -> None:
    layers = sweep.load_axis("depth")["layers"]

    def frozen(**wrapper: tp.Any) -> ConfDict:
        return _config(downstream_model_wrapper={"layers_to_unfreeze": [""], **wrapper})

    config = frozen()
    assert sweep.set_probe_depth(config, 0.5, layers["reve"])
    assert (
        config["downstream_model_wrapper.probe_layer"] == "model.transformer.layers.11.0"
    )
    assert config["downstream_model_wrapper.probe_layer_input"] is True
    assert not sweep.set_probe_depth(frozen(), 1.0, layers["reve"])  # its own read-out
    config = frozen()
    assert sweep.set_probe_depth(config, 1.0, layers["labram"])
    assert config["downstream_model_wrapper.probe_layer"] == "model.norm"
    # the blocks after the probe would train: LP-FT, fine-tuning
    assert not sweep.set_probe_depth(frozen(unfreeze_at_epoch=3), 0.5, layers["reve"])
    assert not sweep.set_probe_depth(_config(), 0.5, layers["reve"])


def test_sensitivity_configs() -> None:
    defaults = [_config(seed=seed) for seed in (33, 34, 35)]
    levels = sweep.sensitivity_configs("lr", defaults, "task_specific")
    # the first seed only
    assert [(c["sweep_level"], c["seed"]) for c in levels] == [("x0.3", 33), ("x3", 33)]
    assert {c["sweep_axis"] for c in levels} == {"lr"}
    assert defaults[0]["lightning_optimizer_config.optimizer.lr"] == 1e-4  # copies
    assert not sweep.sensitivity_configs("band_pass", defaults, "foundation")
    frozen = [
        _config(seed=seed, downstream_model_wrapper={"layers_to_unfreeze": [""]})
        for seed in (33, 34)
    ]
    depth = sweep.sensitivity_configs("depth", frozen, "foundation", "reve")
    assert len(depth) == 6  # level 1 is REVE's own read-out, the default point
    with pytest.warns(UserWarning, match="no level for 'eegnet'"):
        assert not sweep.sensitivity_configs("depth", frozen, "foundation", "eegnet")
