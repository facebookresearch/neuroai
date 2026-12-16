# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neuraltrain.optimizers import LightningOptimizer

from .ema import EMAConfig, merge_ema_test_results, update_ema
from .main import Experiment
from .pl_module import BrainModule


def _weight(model: nn.Module | None) -> torch.Tensor:
    assert isinstance(model, nn.Linear)
    return model.weight


def _running_stats(norm: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    assert norm.running_mean is not None and norm.running_var is not None
    return norm.running_mean, norm.running_var


@pytest.mark.parametrize(
    ("tau", "n_updates", "expected"),
    [
        (0, 0, 0.99),  # without warm-up the decay is constant
        (0, 1000, 0.99),
        (10, 0, 0.0),  # warm-up: the first update copies the live model
        (10, 10, 0.99 * (1 - 0.36787944117144233)),  # decay * (1 - e^-1)
        (10, 1000, 0.99),  # and tends to ``decay``
    ],
)
def test_decay_at(tau: int, n_updates: int, expected: float) -> None:
    config = EMAConfig(decay=0.99, tau=tau)
    assert config.decay_at(n_updates) == pytest.approx(expected)


@pytest.mark.parametrize("decay", [0.0, 0.5, 0.9, 1.0])
def test_update_ema_averages_parameters(decay: float) -> None:
    torch.manual_seed(0)
    model, ema_model = nn.Linear(4, 2), nn.Linear(4, 2)
    live_before = copy.deepcopy(model.state_dict())
    ema_before = copy.deepcopy(ema_model.state_dict())

    update_ema(ema_model, model, decay=decay, use_buffers=False)

    for name, ema_value in ema_model.state_dict().items():
        expected = decay * ema_before[name] + (1 - decay) * live_before[name]
        torch.testing.assert_close(ema_value, expected)
    # The live model is only read.
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, live_before[name], rtol=0, atol=0)


@pytest.mark.parametrize("use_buffers", [False, True])
def test_update_ema_buffers(use_buffers: bool) -> None:
    model = nn.BatchNorm1d(3)
    ema_model = copy.deepcopy(model)
    model(torch.randn(16, 3) * 2 + 1)  # moves the running stats, counts one batch
    ema_mean, ema_var = (stat.clone() for stat in _running_stats(ema_model))

    update_ema(ema_model, model, decay=0.9, use_buffers=use_buffers)
    live_mean, live_var = _running_stats(model)

    if use_buffers:  # float buffers are averaged like the parameters
        expected_mean = 0.9 * ema_mean + 0.1 * live_mean
        expected_var = 0.9 * ema_var + 0.1 * live_var
    else:  # float buffers are copied from the live model
        expected_mean, expected_var = live_mean, live_var
    torch.testing.assert_close(_running_stats(ema_model), (expected_mean, expected_var))
    # Integer buffers are always copied.
    assert ema_model.num_batches_tracked == model.num_batches_tracked == 1


def test_ema_does_not_change_live_training() -> None:
    x, y = torch.randn(8, 4), torch.randn(8, 2)

    def train(ema: EMAConfig | None) -> BrainModule:
        torch.manual_seed(0)
        module = BrainModule(
            model=nn.Linear(4, 2),
            loss=nn.MSELoss(),
            metrics={},
            lightning_optimizer_config=LightningOptimizer(
                optimizer={"name": "AdamW", "lr": 0.1},  # type: ignore[arg-type]
            ),
            ema=ema,
        )
        optimizer = module.configure_optimizers()["optimizer"]

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = module.loss(module.model(x), y)
            loss.backward()
            return loss

        for step in range(3):
            module.optimizer_step(0, step, optimizer, closure)
        return module

    without_ema, with_ema = train(None), train(EMAConfig(decay=0.5))

    assert with_ema._ema_updates == 3
    assert not torch.equal(_weight(with_ema.ema_model), _weight(with_ema.model))
    for name, value in with_ema.model.state_dict().items():
        torch.testing.assert_close(
            value, without_ema.model.state_dict()[name], rtol=0, atol=0
        )


def test_optimizer_does_not_train_ema_model() -> None:
    module = BrainModule(
        model=nn.Linear(4, 2),
        loss=nn.MSELoss(),
        metrics={},
        # Weight decay would move any parameter the optimizer steps on.
        lightning_optimizer_config=LightningOptimizer(
            optimizer={"name": "AdamW", "lr": 0.1, "kwargs": {"weight_decay": 0.1}},  # type: ignore[arg-type]
        ),
        ema=EMAConfig(),
    )
    ema_params = {
        name: param
        for name, param in module.named_parameters()
        if name.startswith("ema_model.")
    }
    assert ema_params
    assert not any(param.requires_grad for param in ema_params.values())
    ema_before = {name: param.detach().clone() for name, param in ema_params.items()}
    live_before = _weight(module.model).detach().clone()

    optimizer = module.configure_optimizers()["optimizer"]
    module.loss(module.model(torch.randn(8, 4)), torch.zeros(8, 2)).backward()
    optimizer.step()

    assert not torch.equal(_weight(module.model), live_before)
    for name, param in ema_params.items():
        assert param.grad is None
        torch.testing.assert_close(param, ema_before[name], rtol=0, atol=0)
    # Optimizer state (e.g. Adam moments) is only allocated for the live parameters.
    assert set(optimizer.state) == set(module.model.parameters())


def _ema_module() -> BrainModule:
    return BrainModule(
        model=nn.Linear(4, 2),
        loss=nn.MSELoss(),
        metrics={},
        lightning_optimizer_config=LightningOptimizer(
            optimizer={"name": "AdamW", "lr": 0.1},  # type: ignore[arg-type]
        ),
        ema=EMAConfig(),
    )


def test_load_ema_as_model(tmp_path) -> None:
    saved = _ema_module()
    with torch.no_grad():
        _weight(saved.model).fill_(1.0)
        _weight(saved.ema_model).fill_(2.0)
    ckpt = tmp_path / "best_ema.ckpt"
    torch.save({"state_dict": saved.state_dict()}, ckpt)

    module = _ema_module()
    module.load_ema_as_model(ckpt)

    torch.testing.assert_close(_weight(module.model), torch.full((2, 4), 2.0))


@pytest.mark.parametrize(
    ("regular_score", "ema_score", "mode", "expected"),
    [
        (0.64, 0.65, "max", "ema"),
        (0.65, 0.64, "max", "regular"),
        (3.9, 3.8, "min", "ema"),
        (0.65, 0.65, "max", "regular"),  # ties keep the regular checkpoint
        (0.65, None, "max", "regular"),
        (None, 0.65, "max", "ema"),
        (torch.tensor(0.64), torch.tensor(0.65), "max", "ema"),  # best_model_score
    ],
)
def test_merge_ema_test_results(regular_score, ema_score, mode, expected) -> None:
    regular = {"test/acc": 0.1, "other": 1.0}
    ema = {"test/acc": 0.2, "test/full_retrieval/top5_acc": 0.3}

    merged = merge_ema_test_results(regular, ema, regular_score, ema_score, mode)

    winner = ema if expected == "ema" else regular
    assert merged == {
        "test_ema/acc": 0.2,
        "test_ema/full_retrieval/top5_acc": 0.3,
        **{
            k.replace("test/", "test_total/", 1): v
            for k, v in winner.items()
            if k.startswith("test/")
        },
        "best_total_is_ema": float(expected == "ema"),
    }


def test_ema_monitor() -> None:
    def monitor_for(monitor: str) -> str:
        fake = SimpleNamespace(trainer_config=SimpleNamespace(monitor=monitor))
        return Experiment._ema_monitor(fake)  # type: ignore[arg-type]

    assert monitor_for("val/batch_inv_norm_rank_mean") == (
        "val_ema/batch_inv_norm_rank_mean"
    )
    with pytest.raises(ValueError, match="val/ monitor"):
        monitor_for("train/loss")
