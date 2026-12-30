# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pydantic
import pytest
from exca import ConfDict

from neuraltrain.optimizers import LightningOptimizer

from .evaluate import _external_config, check_model, evaluate_model
from .external import ExternalModel
from .test_external import AdaptiveFm, FixedWidth, NoPositions, NotBatchFirst


def test_instance_is_serialized(
    patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(CACHE_DIR=str(tmp_path))
    model = AdaptiveFm()
    config = _external_config(model)
    assert config.pickle_path == str(tmp_path / "external_models" / f"{config.digest}.pt")
    assert _external_config(model).digest == config.digest, (
        "pickles are not byte-reproducible: the digest must come from the model"
    )
    assert _external_config(AdaptiveFm()).digest != config.digest, "other weights"
    with pytest.raises(TypeError, match="Build your model first"):
        _external_config(AdaptiveFm)  # type: ignore[arg-type]
    # rejected before a worker loads the pickle
    with pytest.raises(ValueError, match="does not accept 'channel_positions'"):
        _external_config(NoPositions())


def _stub_aggregator(
    monkeypatch: pytest.MonkeyPatch,
    phases: list[list[ConfDict]],
    status: list[str] | None = None,
) -> None:
    """Record the experiments of each phase instead of running them."""

    class _FakeAggregator:
        def __init__(
            self, experiments: list[ConfDict], debug: bool = False, device: str = ""
        ) -> None:
            phases.append(experiments)
            if status is None:
                self.experiments = experiments
            else:  # only the infra status is read from the warm-up phase
                infra = SimpleNamespace(status=lambda: status[0])
                self.experiments = [SimpleNamespace(infra=infra)]  # type: ignore[list-item]

        def prepare(self) -> None:
            pass

        def collect(self, cached_only: bool = True) -> list[dict[str, tp.Any]]:
            return []

    monkeypatch.setattr("neuralbench.main.BenchmarkAggregator", _FakeAggregator)


def _assembled(monkeypatch: pytest.MonkeyPatch, **kwargs: tp.Any) -> list[ConfDict]:
    """Run against a stubbed aggregator, returning the configs it was handed."""
    phases: list[list[ConfDict]] = []
    _stub_aggregator(monkeypatch, phases)
    kwargs.setdefault("dataset", "_schalk2004bci2000")
    kwargs.setdefault("download", False)
    kwargs.setdefault("prepare", False)
    evaluate_model(AdaptiveFm(), "eeg", "motor_imagery", **kwargs)
    assert len(phases) == 1, "expected only the run phase"
    assert phases[0]
    return phases[0]


def test_assembles_external_model_configs(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CACHE_DIR=str(tmp_path))
    configs = _assembled(
        monkeypatch,
        name="my-fm",
        overrides={
            "data.neuro.frequency": 200.0,
            "lightning_optimizer_config.optimizer.lr": 1e-4,
        },
    )
    for cfg in configs:
        flat = cfg.flat()
        assert flat["brain_model_name"] == "my-fm"
        assert flat["brain_model_config.name"] == "ExternalModel"
        assert flat["brain_model_config.pickle_path"].endswith(".pt")
        source = flat["data.study.source.name"]
        assert source == "Schalk2004Bci2000", "not the dataset variant"
        assert flat["data.neuro.frequency"] == 200.0, "overrides beat the task config"
        assert flat["lightning_optimizer_config.optimizer.lr"] == 1e-4
        assert flat["downstream_model_wrapper.aggregation"] == "mean"
        assert flat["downstream_model_wrapper.probe_config"] == "linear", (
            "a fixed instance has a fixed width: the head spans the class counts"
        )
    # assembly only merges dicts: the consuming models catch unknown fields
    optimizer = LightningOptimizer(**configs[0]["lightning_optimizer_config"])
    # the dump, as `optimizer` is typed as the BaseOptimizer union
    assert optimizer.model_dump()["optimizer"]["lr"] == 1e-4
    model_config = ExternalModel(**configs[0]["brain_model_config"])
    assert model_config.pickle_path.endswith(".pt")
    bad = _assembled(monkeypatch, overrides={"lightning_optimizer_config.lr": 1e-4})
    with pytest.raises(pydantic.ValidationError, match="lr"):
        LightningOptimizer(**bad[0]["lightning_optimizer_config"])


@pytest.mark.usefixtures("public_tasks")
def test_runs_every_space_a_dataset_provides(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CACHE_DIR=str(tmp_path))
    phases: list[list[ConfDict]] = []
    _stub_aggregator(monkeypatch, phases)
    evaluate_model(
        AdaptiveFm(), "fmri", "image", space="all", download=False, prepare=False
    )
    spaces = {c["space_name"] for c in phases[0]}
    assert spaces == {
        "cifti2flat",
        "fsaverage4",
        "fsaverage5",
        "fsaverage6",
        "fslr32k",
        "mni",
        "mni2brainnetome246",
        "mni2fsaverage4",
        "mni2fsaverage5",
        "mni2fsaverage6",
        "mni2schaefer100",
        "mni2difumo64",
        "mni6_96",
        "schaefer400_tians3",
        "schaefer400x17",
        "schaefer400x7_tians3",
    }


@pytest.mark.usefixtures("slurm_available")
def test_runs_in_process_by_default(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CLUSTER="slurm", CACHE_DIR=str(tmp_path))
    for cfg in _assembled(monkeypatch):
        assert cfg.flat()["infra.cluster"] is None
        assert cfg.flat()["data.neuro.infra.cluster"] is None

    for cfg in _assembled(monkeypatch, cluster="auto"):
        assert cfg.flat()["infra.cluster"] == "auto"
        assert cfg.flat()["data.neuro.infra.cluster"] == "auto"


def test_overrides_survive_the_debug_overlay(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CACHE_DIR=str(tmp_path))
    for cfg in _assembled(
        monkeypatch, debug=True, overrides={"trainer_config.n_epochs": 7}
    ):
        assert cfg.flat()["trainer_config.n_epochs"] == 7, "the debug overlay reverted it"


def test_phases_run_in_order(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CACHE_DIR=str(tmp_path))
    phases: list[list[ConfDict]] = []
    downloaded: list[str] = []
    _stub_aggregator(monkeypatch, phases)
    monkeypatch.setattr(
        "neuralbench.evaluate._download_dataset",
        lambda config: downloaded.append(config["task_name"]),
    )
    evaluate_model(
        AdaptiveFm(), "eeg", "motor_imagery", dataset="_schalk2004bci2000", prepare=True
    )
    assert downloaded == ["motor_imagery"], "downloads once per study, before running"
    epochs = [phase[0].flat()["trainer_config.n_epochs"] for phase in phases]
    assert epochs[0] == 1 and epochs[1] != 1, "prepare pass, then the real one"


def test_cv_counts_its_folds_after_the_download(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None]
) -> None:
    patch_config(SLURM_PARTITION="dummy")
    calls: list[str] = []
    _stub_aggregator(monkeypatch, [])
    monkeypatch.setattr(
        "neuralbench.evaluate._download_dataset", lambda config: calls.append("download")
    )

    def _count(config: ConfDict, cv: str) -> int:
        calls.append("count")
        return 2

    monkeypatch.setattr("neuralbench.experiment_config._apply_cv_overlay", _count)
    evaluate_model(
        AdaptiveFm(),
        "eeg",
        "motor_imagery",
        dataset="_schalk2004bci2000",
        cv="cross_subject",
        prepare=False,
    )
    assert calls == ["download", "count"]


def test_a_queued_cache_warm_up_holds_the_experiments_back(
    monkeypatch: pytest.MonkeyPatch, patch_config: Callable[..., None], tmp_path: Path
) -> None:
    patch_config(SLURM_PARTITION="dummy", CACHE_DIR=str(tmp_path))
    phases: list[list[ConfDict]] = []
    status = ["running"]
    _stub_aggregator(monkeypatch, phases, status)
    call = partial(
        evaluate_model,
        AdaptiveFm(),
        "eeg",
        "motor_imagery",
        dataset="_schalk2004bci2000",
        download=False,
        cluster="slurm",
    )
    assert call().empty
    assert len(phases) == 1, (
        "only the submitted warm-up, else every experiment races it for the caches"
    )

    status[0] = "completed"
    call()
    assert len(phases) == 3, "a warm cache no longer holds the experiments back"


def test_check_model_accepts_an_adaptive_model() -> None:
    model = AdaptiveFm()
    model.train()
    rows = check_model(model, "eeg", "motor_imagery")
    assert len(rows) == 4, "expected one row per probed channel count"
    assert set(rows["status"]) == {"ok"}
    assert set(rows["output_shape"]) == {(2, 4)}, "pooled over channels"
    assert model.training, "probing left the caller's model in eval mode"


def test_check_model_reports_what_it_could_not_run() -> None:
    by_width = check_model(FixedWidth(), "eeg", "motor_imagery").set_index(
        "n_spatial_locations"
    )["status"]
    assert by_width[64] == "ok"
    assert by_width[19].startswith("forward failed:")

    rows = check_model(NotBatchFirst(), "eeg", "motor_imagery")
    assert rows["status"].str.startswith("output").all()

    # a contract violation raises, not fills every row
    with pytest.raises(ValueError, match="does not accept 'channel_positions'"):
        check_model(NoPositions(), "eeg", "motor_imagery")


def test_check_model_probes_the_shapes_the_run_will_use() -> None:
    at_200hz = check_model(
        AdaptiveFm(), "eeg", "motor_imagery", overrides={"data.neuro.frequency": 200.0}
    )
    msg = "the overridden rate over motor_imagery's 4 s window"
    assert at_200hz["n_temporal_samples"].eq(800).all(), msg
    rows = check_model(AdaptiveFm(), "eeg", "cvep", dataset="all")
    msg = "cvep's variants cut its 4 s window to 2 s and 1 s"
    assert set(rows["n_temporal_samples"]) == {480, 240, 120}, msg
    assert set(rows["status"]) == {"ok"}
