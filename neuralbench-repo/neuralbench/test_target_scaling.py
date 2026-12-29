# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for fitting the target scaler and applying it to fit-once baselines."""

import typing as tp
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from neuraltrain.losses import BaseLoss
from neuraltrain.models.base import BaseModelConfig
from neuraltrain.optimizers import LightningOptimizer
from neuraltrain.utils import StandardScaler

from . import utils
from .baselines import CovTsRidge, DummyPredictor
from .data import Data
from .main import Experiment
from .pl_module import BrainModule

TARGET = {"name": "EventField", "event_field": "start", "event_types": "Word"}


@pytest.fixture(scope="module")
def loaders(build_data: Callable[..., Data]) -> dict[str, DataLoader]:
    # one batch per split: partial_fit's pooled variance depends on batching
    return build_data(seed=0, target=TARGET, batch_size=32).prepare()


def _experiment(config: BaseModelConfig, scaler: StandardScaler | None) -> Experiment:
    return Experiment.model_construct(
        brain_model_config=config,
        data=tp.cast(Data, object()),
        target_scaler=scaler,
        trainer_config=tp.cast(utils.TrainerConfig, object()),
        loss=tp.cast(BaseLoss, SimpleNamespace(build=lambda **kwargs: nn.MSELoss())),
        lightning_optimizer_config=tp.cast(LightningOptimizer, object()),
        metrics=[],
        seed=7,
    )


@pytest.mark.parametrize("baseline", ["dummy", "cov_ts_ridge"])
@pytest.mark.parametrize("with_validation", [False, True])
@pytest.mark.parametrize("scaled", [False, True])
def test_fit_once_baseline_matches_evaluation_target_space(
    monkeypatch: pytest.MonkeyPatch,
    loaders: dict[str, DataLoader],
    baseline: str,
    with_validation: bool,
    scaled: bool,
) -> None:
    train = loaders["train"]
    valid = loaders["val"] if with_validation else None
    scaler = StandardScaler(dim=1) if scaled else None
    config = (
        DummyPredictor(mode="mean")
        if baseline == "dummy"
        else CovTsRidge(ts_metric="euclid")
    )
    experiment = _experiment(config, scaler)
    experiment.prepare_pl_module(train, valid)

    # Fit statistics must come only from train, even though the baseline sees
    # train + validation labels. Compare with an independently fitted scaler.
    fit_neuro, fit_targets = utils.get_neuro_and_targets_from_dataset(train.dataset)  # type: ignore[arg-type]
    expected_scaler = StandardScaler(dim=1).fit(fit_targets)
    if valid is not None:
        val_neuro, val_targets = utils.get_neuro_and_targets_from_dataset(valid.dataset)  # type: ignore[arg-type]
        fit_neuro = torch.cat([fit_neuro, val_neuro])
        fit_targets = torch.cat([fit_targets, val_targets])
    if scaler is not None:
        torch.testing.assert_close(scaler._mean, expected_scaler._mean)
        torch.testing.assert_close(scaler._scale, expected_scaler._scale)
        assert scaler._n_samples_seen == len(train.dataset)  # type: ignore[arg-type]
        fit_targets = expected_scaler.transform(fit_targets)
    expected: nn.Module
    if isinstance(config, DummyPredictor):
        expected = config.build(load_targets=lambda: fit_targets)
    else:
        expected = config.build(load_neuro_targets=lambda: (fit_neuro, fit_targets))

    module = experiment._brain_module
    assert isinstance(module, BrainModule)
    batch = next(iter(loaders["test"]))
    neuro, targets = batch.data["neuro"], batch.data["target"]
    prediction = module.model(neuro)
    torch.testing.assert_close(prediction, expected(neuro))
    # Exercise the real evaluation path, not only the model-build callbacks.
    module._trainer = SimpleNamespace(world_size=1)  # type: ignore[assignment]
    monkeypatch.setattr(module, "log", lambda *args, **kwargs: None)
    loss, actual_prediction, actual_target = module._run_step(batch, "test", 0)
    expected_target = expected_scaler.transform(targets) if scaled else targets
    torch.testing.assert_close(actual_target, expected_target)
    torch.testing.assert_close(actual_prediction, prediction)
    torch.testing.assert_close(loss, nn.MSELoss()(prediction, expected_target))


def test_fitting_target_scaler_does_not_change_model_initialisation(
    monkeypatch: pytest.MonkeyPatch, loaders: dict[str, DataLoader]
) -> None:
    train = loaders["train"]
    draws: list[torch.Tensor] = []

    def build(**kwargs):
        scaler = kwargs.get("target_scaler")
        if scaler is not None:
            assert scaler._n_samples_seen == len(train.dataset)  # type: ignore[arg-type]
        draws.append(torch.rand(4))
        return nn.Identity(), 0, 0, None

    monkeypatch.setattr("neuralbench.main.build_brain_model", build)
    for scaler in (None, StandardScaler(dim=1)):
        experiment = _experiment(tp.cast(BaseModelConfig, object()), scaler)
        experiment.prepare_pl_module(train)
    torch.testing.assert_close(draws[0], draws[1])


def test_fitting_target_scaler_keeps_neuro_in_persistent_workers(
    monkeypatch: pytest.MonkeyPatch, build_data: Callable[..., Data]
) -> None:
    data = build_data(seed=0, target=TARGET, num_workers=1, persistent_workers=True)
    train = data.prepare()["train"]
    monkeypatch.setattr(
        "neuralbench.main.build_brain_model", lambda **kwargs: (nn.Identity(), 0, 0, None)
    )
    experiment = _experiment(tp.cast(BaseModelConfig, object()), StandardScaler(dim=1))
    experiment.prepare_pl_module(train)
    assert "neuro" in next(iter(train)).data, "scaler fit starved the workers"


class _Zeros(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(x), 1)


@pytest.mark.parametrize("fit_once", [False, True])
def test_poisson_models_start_from_the_training_log_rates(
    monkeypatch: pytest.MonkeyPatch, loaders: dict[str, DataLoader], fit_once: bool
) -> None:
    train = loaders["train"]
    monkeypatch.setattr(
        "neuralbench.main.build_brain_model", lambda **kwargs: (_Zeros(), 0, 0, None)
    )
    config = DummyPredictor() if fit_once else tp.cast(BaseModelConfig, object())
    experiment = _experiment(config, None)
    experiment.loss = BaseLoss.model_validate(  # type: ignore[assignment]
        {"name": "PoissonNLLLoss", "kwargs": {"log_input": True}}
    )
    experiment.prepare_pl_module(train)
    module = experiment._brain_module
    assert isinstance(module, BrainModule)
    batch = next(iter(loaders["test"]))
    if fit_once:  # DummyPredictor predicts its log rates itself
        assert module.log_rate_offset is None
        return
    targets = utils.get_targets_from_dataset(train.dataset)  # type: ignore[arg-type]
    expected = targets.double().mean(0).log().float()
    torch.testing.assert_close(module.log_rate_offset, expected)
    torch.testing.assert_close(
        module.model_forward(batch), expected.expand(len(batch.data["neuro"]), -1)
    )
