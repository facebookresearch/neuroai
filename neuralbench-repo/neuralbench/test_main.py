# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import time
import typing as tp
from pathlib import Path
from types import SimpleNamespace

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch
import torchmetrics
from exca import TaskInfra
from exca.cachedict import CacheDict
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader

from neuraltrain.losses import BaseLoss
from neuraltrain.metrics import BaseMetric
from neuraltrain.metrics.metrics import PerGroupMetric
from neuraltrain.models.base import BaseModelConfig
from neuraltrain.optimizers import LightningOptimizer

from . import metric_configs
from .callbacks import WindowPredictionCollector
from .data import Data
from .experiment_config import merge_task_config
from .main import Experiment, _trainer_devices, stopped_by_max_time
from .pl_module import BrainModule
from .utils import TrainerConfig


class _DummyLoss:
    def build(self, **kwargs) -> nn.Module:
        return nn.MSELoss()


class _DummyBrainModule:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


def _sequence_module(monkeypatch, metrics: dict[str, tp.Any]) -> BrainModule:
    module = BrainModule(
        model=nn.Identity(),
        loss=nn.L1Loss(),
        metrics=metrics,
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    module._trainer = SimpleNamespace(world_size=1)  # type: ignore[assignment]
    monkeypatch.setattr(module, "log", lambda *args, **kwargs: None)
    return module


@pytest.mark.parametrize("grouped", [False, True])
def test_unlabelled_sequence_frames_are_masked(monkeypatch, grouped: bool) -> None:
    metrics: dict[str, tp.Any] = {}
    if grouped:
        metrics["val/mae"] = PerGroupMetric(metric_name="MeanAbsoluteError")
    module = _sequence_module(monkeypatch, metrics)
    nan = float("nan")
    batch = SimpleNamespace(
        data={
            # Identity model: a (B, T, C) prediction for a (B, C, T) target
            "neuro": torch.tensor([[[2.0, 2.0], [999.0, 999.0], [1.0, 1.0]]]),
            "target": torch.tensor([[[1.0, nan, 3.0], [1.0, nan, 3.0]]]),
            "subject_id": torch.tensor([[0]]),
        }
    )

    loss, prediction, _ = module._run_step(
        tp.cast(tp.Any, batch), step_name="val", batch_idx=0
    )

    assert loss.item() == 1.5, "the unlabelled frame contributes nothing"
    assert prediction[0].isnan().tolist() == [False, False, True, True, False, False]
    batch.data["target"] = torch.zeros(1, 3, 3)
    batch.data["neuro"] = torch.zeros(1, 3, 2)
    with pytest.raises(ValueError, match="2 outputs per frame but its target 3"):
        module._run_step(tp.cast(tp.Any, batch), step_name="val", batch_idx=0)


def test_grouped_metrics_group_by_their_batch_field(monkeypatch) -> None:
    def mae(group_by="subject_id"):
        return PerGroupMetric(metric_name="MeanAbsoluteError", group_by=group_by)

    module = _sequence_module(
        monkeypatch, {"val/by_stream": mae("stream_id"), "val/by_default": mae()}
    )
    batch = SimpleNamespace(
        data={
            "neuro": torch.zeros(3, 1),
            "target": torch.ones(3, 1),
            "subject_id": torch.tensor([[0], [0], [1]]),
            "stream_id": torch.tensor([[0], [1], [2]]),
        }
    )
    module._run_step(tp.cast(tp.Any, batch), step_name="val", batch_idx=0)

    def groups(name: str) -> set[str]:
        return set(tp.cast(PerGroupMetric, module.metrics[f"val/{name}"]).metrics)

    assert groups("by_stream") == {"0", "1", "2"}
    assert groups("by_default") == {"0", "1"}, "subjects by default"

    module = _sequence_module(monkeypatch, {"val/by_stream": mae("stream_id")})
    del batch.data["stream_id"]
    with pytest.raises(KeyError, match="'stream_id'"):
        module._run_step(tp.cast(tp.Any, batch), step_name="val", batch_idx=0)


_TEXT_IDS = {"name": "LabelEncoder", "event_types": "Word", "event_field": "text"}


@pytest.mark.parametrize(
    ("group_by", "data_overrides", "error"),
    [
        ("timeline_id", {}, None),
        ("stimulus_id", {}, "define it in data.group_ids"),
        ("stimulus_id", {"group_ids": {"stimulus_id": _TEXT_IDS}}, None),
    ],
)
@pytest.mark.parametrize("reader", ["metric", "stream_by"])
def test_experiment_validates_group_by(group_by, data_overrides, error, reader) -> None:
    metric = BaseMetric.model_validate(
        {
            "name": "PerGroupMetric",
            "log_name": "mae_mean",
            "metric_name": "MeanAbsoluteError",
            "group_by": group_by,
        }
    )
    data_config = merge_task_config("eeg", "pathology")["data"]
    data = Data(**{**data_config, **data_overrides})
    # Only the fields the validator reads
    experiment = Experiment.model_construct(  # type: ignore[call-arg]
        data=data,
        metrics=[metric] if reader == "metric" else [],
        stream_by=group_by if reader == "stream_by" else None,
    )
    validate = experiment._validate_group_by
    if error is None:
        validate()  # type: ignore[operator]
    else:
        with pytest.raises(ValueError, match=error):
            validate()  # type: ignore[operator]


def test_fit_after_validate_updates_metrics_on_cpu(monkeypatch) -> None:
    module = BrainModule(
        model=nn.Linear(4, 2),
        loss=nn.BCEWithLogitsLoss(),
        metrics={
            "val/exact_match": torchmetrics.ExactMatch(task="multilabel", num_labels=2)
        },
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    monkeypatch.setattr(
        module, "configure_optimizers", lambda: torch.optim.SGD(module.parameters())
    )
    batch = SimpleNamespace(
        data={
            "neuro": torch.randn(2, 4),
            "target": torch.ones(2, 2),
            "subject_id": torch.zeros(2, 1),
        }
    )
    loader = DataLoader(tp.cast(tp.Any, [batch]), batch_size=None)
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.validate(module, loader, verbose=False)
    trainer.fit(module, loader, loader)
    assert "val/exact_match" in trainer.callback_metrics


class _TypeEcho(nn.Module):
    def forward(
        self, x: torch.Tensor, channel_types: torch.Tensor | None = None
    ) -> torch.Tensor:
        return x if channel_types is None else channel_types


class _TimeEcho(nn.Module):
    def forward(
        self, x: torch.Tensor, sample_times: torch.Tensor | None = None
    ) -> torch.Tensor:
        return x if sample_times is None else sample_times


class _PositionsEcho(nn.Module):
    def forward(
        self, x: torch.Tensor, channel_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        return x if channel_positions is None else channel_positions


@pytest.mark.parametrize(
    "field, model",
    [
        ("channel_types", _TypeEcho),
        ("sample_times", _TimeEcho),
        ("channel_positions", _PositionsEcho),
    ],
)
@pytest.mark.parametrize("with_field", [True, False])
def test_optional_inputs_reach_a_model_that_reads_them(
    field: str, model: type[nn.Module], with_field: bool
) -> None:
    module = BrainModule(
        model=model(),
        loss=nn.L1Loss(),
        metrics={},
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
    )
    data = {"neuro": torch.zeros(1, 2, 1)}
    if with_field:
        data[field] = torch.tensor([[2, 1]])

    out = module.model_forward(tp.cast(tp.Any, SimpleNamespace(data=data)))

    assert out is data.get(field, data["neuro"])


@pytest.mark.parametrize("global_rank", [0, 1])
def test_only_rank_zero_deletes_the_checkpoint(tmp_path, global_rank: int) -> None:
    # The best live and best EMA checkpoints are both deleted.
    callbacks = []
    for filename in [Experiment._BEST_CKPT, Experiment._BEST_EMA_CKPT]:
        callback = ModelCheckpoint(dirpath=tmp_path, filename=filename)
        callback.best_model_path = str(tmp_path / f"{filename}.ckpt")
        Path(callback.best_model_path).touch()
        callbacks.append(callback)
    # Only the two flags ``_cleanup`` reads; the rest of the config is unused.
    experiment = Experiment.model_construct(  # type: ignore[call-arg]
        delete_checkpoints_on_exit=True, eval_only=False
    )
    trainer = SimpleNamespace(global_rank=global_rank, checkpoint_callbacks=callbacks)

    experiment._cleanup(tp.cast(tp.Any, trainer))

    for callback in callbacks:
        assert Path(callback.best_model_path).exists() == (global_rank != 0), (
            "a non-zero rank must leave the checkpoint for rank zero to test with"
        )


def _make_experiment_with_capturing_build(
    monkeypatch,
    seed: int,
    compute_class_weights: bool = False,
    loss: tp.Any = None,
) -> tuple[Experiment, list[torch.Tensor]]:
    """An ``Experiment`` whose model build records its first ``torch.rand(4)``."""
    build_draws: list[torch.Tensor] = []

    def fake_build_brain_model(**kwargs):
        del kwargs
        build_draws.append(torch.rand(4))
        _ = torch.rand(11)
        return nn.Identity(), 0, 0, None

    monkeypatch.setattr("neuralbench.main.build_brain_model", fake_build_brain_model)
    monkeypatch.setattr("neuralbench.main.BrainModule", _DummyBrainModule)

    experiment = Experiment.model_construct(
        brain_model_config=tp.cast(BaseModelConfig, object()),
        downstream_model_wrapper=None,
        pretrained_weights_fname=None,
        data=tp.cast(Data, object()),
        target_scaler=None,
        compute_class_weights=compute_class_weights,
        trainer_config=tp.cast(TrainerConfig, object()),
        loss=tp.cast(BaseLoss, _DummyLoss() if loss is None else loss),
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
        metrics=[],
        seed=seed,
    )
    return experiment, build_draws


def test_prepare_pl_module_seeds_before_and_after_model_build(monkeypatch) -> None:
    seed = 123
    experiment, build_draws = _make_experiment_with_capturing_build(monkeypatch, seed)
    post_draws: list[torch.Tensor] = []
    for pre_draws in (3, 17):
        torch.manual_seed(999)
        _ = torch.rand(pre_draws)
        experiment.prepare_pl_module(train_loader=tp.cast(DataLoader, object()))
        post_draws.append(torch.rand(4))
    pl.seed_everything(seed)
    expected = torch.rand(4)
    for draw in build_draws:
        assert torch.allclose(draw, expected), "the model build depends on prior draws"
    for draw in post_draws:
        assert torch.allclose(draw, expected), "training does not restart from the seed"
    other, other_draws = _make_experiment_with_capturing_build(monkeypatch, seed=8)
    other.prepare_pl_module(train_loader=tp.cast(DataLoader, object()))
    assert not torch.allclose(other_draws[0], expected), "the seed is ignored"


@pytest.mark.parametrize(
    "loss_name, task",
    [
        ("CrossEntropyLoss", "multiclass"),
        ("BCEWithLogitsLoss", "multilabel"),
        ("MSELoss", None),
    ],
)
def test_class_weights_only_for_classification_losses(
    monkeypatch, loss_name: str, task: str | None
) -> None:
    calls: list[str] = []

    def fake_class_weights(dataset, task, logger):
        calls.append(task)
        return {}, None

    monkeypatch.setattr(
        "neuralbench.main.compute_class_weights_from_dataset", fake_class_weights
    )
    loss = type(loss_name, (_DummyLoss,), {})()
    experiment, _ = _make_experiment_with_capturing_build(
        monkeypatch, seed=0, compute_class_weights=True, loss=loss
    )
    train_loader = tp.cast(DataLoader, SimpleNamespace(dataset=None))
    experiment.prepare_pl_module(train_loader=train_loader)
    assert calls == ([] if task is None else [task])


def test_run_seeds_before_preparing_dataloaders(monkeypatch) -> None:
    events: list[str] = []
    seed_calls: list[tuple[int | None, bool]] = []

    class _DummyData:
        def prepare(self) -> dict[str, object]:
            events.append("data.prepare")
            return {"train": object(), "val": object(), "test": object()}

    def fake_seed_everything(
        seed: int | None = None, workers: bool = False, verbose: bool = True
    ) -> int:
        del verbose
        seed_calls.append((seed, workers))
        events.append("seed")
        return 0 if seed is None else seed

    def fake_setup_run(self) -> None:
        del self
        events.append("setup_run")

    def fake_setup_trainer(self, **kwargs):
        events.append("setup_trainer")
        return SimpleNamespace(global_rank=1)

    def fake_prepare_pl_module(self, train_loader, val_loader=None) -> None:
        del self, train_loader, val_loader
        events.append("prepare_pl_module")

    def fake_cleanup(self, trainer) -> None:
        del self, trainer
        events.append("cleanup")

    monkeypatch.setattr("neuralbench.main.pl.seed_everything", fake_seed_everything)
    monkeypatch.setattr(Experiment, "setup_run", fake_setup_run)
    monkeypatch.setattr(Experiment, "setup_trainer", fake_setup_trainer)
    monkeypatch.setattr(Experiment, "prepare_pl_module", fake_prepare_pl_module)
    monkeypatch.setattr(Experiment, "_cleanup", fake_cleanup)

    seed = 456
    experiment = Experiment.model_construct(
        data=tp.cast(Data, _DummyData()),
        brain_model_config=tp.cast(BaseModelConfig, object()),
        trainer_config=tp.cast(TrainerConfig, object()),
        loss=tp.cast(BaseLoss, _DummyLoss()),
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
        metrics=[],
        eval_only=True,
        infra=TaskInfra(version="1", gpus_per_node=0),
        seed=seed,
    )

    result = experiment.run()

    assert seed_calls == [(seed, True)]
    assert events[:4] == ["seed", "setup_run", "data.prepare", "setup_trainer"], (
        "seed first: with Data.seed=None the shuffle uses the global RNG"
    )
    assert events[-2:] == ["prepare_pl_module", "cleanup"]
    assert result["n_total_params"] is None
    assert result["n_trainable_params"] is None


class _SlowRegressor(pl.LightningModule):
    def __init__(self, delay: float) -> None:
        super().__init__()
        self.delay = delay
        self.layer = nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        time.sleep(self.delay)
        x, y = batch
        return nn.functional.mse_loss(self.layer(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.mark.parametrize("max_time", [None, "00:00:00:01"])
def test_max_time_stops_training_and_is_reported(monkeypatch, tmp_path, max_time) -> None:
    monkeypatch.chdir(tmp_path)
    config = TrainerConfig(
        n_epochs=3,
        max_time=max_time,
        accelerator="cpu",
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer = config.build(logger=False, callbacks=[])
    dataset = torch.utils.data.TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
    budget_limited = max_time is not None
    trainer.fit(_SlowRegressor(0.2 * budget_limited), DataLoader(dataset, batch_size=1))

    assert (trainer.current_epoch < 3) is budget_limited
    assert stopped_by_max_time(trainer) is budget_limited


def test_compute_settings_are_excluded_from_cache_uid() -> None:
    eval_batch = {"data.val_batch_size", "data.test_batch_size"}

    def excluded(loss: tp.Any = "MSELoss", metrics=(), **fields: tp.Any) -> set[str]:
        experiment = Experiment.model_construct(  # type: ignore[call-arg]
            downstream_model_wrapper=None,
            loss=BaseLoss.model_validate(
                {"name": loss} if isinstance(loss, str) else loss
            ),
            metrics=[BaseMetric.model_validate(m) for m in metrics],
            **fields,
        )
        return set(experiment._exclude_from_cache_uid())

    assert {"trainer_config.max_time", *eval_batch} <= excluded()
    assert eval_batch <= excluded(metrics=metric_configs.full_retrieval_metrics)
    # scored against the rest of the batch
    assert not eval_batch & excluded(stream_by="id")
    assert not eval_batch & excluded(loss="DistributedClipLoss")
    multi = {
        "name": "MultiLoss",
        "losses": {"a": {"name": "MSELoss"}, "b": {"name": "ClipLoss"}},
    }
    assert not eval_batch & excluded(loss=multi)
    assert not eval_batch & excluded(metrics=metric_configs.retrieval_metrics)


_PREDS: dict[str, tp.Any] = {
    "metadata": pd.DataFrame(
        {"timeline": ["rec0", "rec1", "rec2"], "batch_idx": [0, 0, 1]}
    ),
    "y_true": np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]),
    "y_pred": np.array([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]]),
}


def _make_eval_experiment(save_test_predictions: bool) -> Experiment:
    class _DummyData:
        def prepare(self) -> dict[str, object]:
            return {"train": object(), "val": object(), "test": object()}

    return Experiment.model_construct(
        data=tp.cast(Data, _DummyData()),
        brain_model_config=tp.cast(BaseModelConfig, object()),
        trainer_config=tp.cast(TrainerConfig, object()),
        loss=tp.cast(BaseLoss, _DummyLoss()),
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
        metrics=[],
        eval_only=True,
        infra=TaskInfra(version="1", gpus_per_node=0),
        save_test_predictions=save_test_predictions,
    )


def _write_streamed_predictions(folder: str) -> None:
    """WindowPredictionCollector's layout: per-batch arrays and one metadata table."""
    cache: CacheDict = CacheDict(folder=folder)
    with cache.write():
        # two batches, matching batch_idx
        for chunk, sl in enumerate([slice(0, 2), slice(2, 3)]):
            tag = f"{chunk:08d}"
            cache[WindowPredictionCollector._Y_PRED_PREFIX + tag] = _PREDS["y_pred"][sl]
            cache[WindowPredictionCollector._Y_TRUE_PREFIX + tag] = _PREDS["y_true"][sl]
        cache[WindowPredictionCollector._METADATA_KEY] = _PREDS["metadata"]


def test_test_predictions_roundtrip(monkeypatch, tmp_path) -> None:
    unsaved = _make_eval_experiment(save_test_predictions=False)
    monkeypatch.setattr(type(unsaved.infra), "uid_folder", lambda self: tmp_path)
    with pytest.raises(ValueError, match="save_test_predictions=True"):
        unsaved.test_predictions()
    experiment = _make_eval_experiment(save_test_predictions=True)
    _write_streamed_predictions(str(tmp_path / Experiment._TEST_PREDICTIONS_DIR))
    out = experiment.test_predictions()
    pd.testing.assert_frame_equal(out["metadata"], _PREDS["metadata"])
    assert np.array_equal(out["y_true"], _PREDS["y_true"]), "chunks out of order"
    assert np.array_equal(out["y_pred"], _PREDS["y_pred"]), "chunks out of order"


@pytest.mark.parametrize(
    "gpus,is_test,expected",
    [
        (0, False, {"accelerator": "cpu", "devices": 1}),  # e.g. sklearn baselines
        (0, True, {"accelerator": "cpu", "devices": 1}),
        (1, False, {"accelerator": "auto", "devices": 1}),
        (4, False, {"accelerator": "auto", "devices": 4}),
        (4, True, {"accelerator": "auto", "devices": 1}),
        (None, False, {"accelerator": "auto", "devices": 1}),  # unset in exca
    ],
)
def test_trainer_devices(gpus: int | None, is_test: bool, expected: dict) -> None:
    devices = _trainer_devices(gpus, is_test)
    assert devices == expected
    if gpus == 0:  # Lightning rejected devices=0 on the CPU accelerator
        pl.Trainer(logger=False, enable_checkpointing=False, **devices)
