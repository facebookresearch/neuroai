# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
from torch import nn, optim

from .base import (  # type: ignore[attr-defined]
    Adam,
    LightningOptimizer,
    OneCycleLR,
    ReduceLROnPlateau,
    TwoPhaseCosine,
    WarmupStableDecay,
)


def test_torch_optimizer_config() -> None:
    model = nn.Linear(1, 1)

    cfg = Adam(
        lr=1e-5,
        kwargs={
            "betas": (0.1, 0.111),
            "weight_decay": 0.1,
        },
    )
    optimizer = cfg.build(model.parameters())  # type: ignore

    assert isinstance(optimizer, optim.Adam)


def test_torch_lr_scheduler_config() -> None:
    model = nn.Linear(1, 1)
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    lr_scheduler = OneCycleLR(
        kwargs={
            "max_lr": 0.1,
            "pct_start": 0.1,
            "anneal_strategy": "linear",
            "total_steps": 10,
        },
    ).build(
        optimizer,
        total_steps=100,
    )  # type: ignore

    assert isinstance(lr_scheduler, optim.lr_scheduler.OneCycleLR)
    assert lr_scheduler.total_steps == 100

    plateau = LightningOptimizer(
        optimizer=Adam(lr=1e-5),
        scheduler=ReduceLROnPlateau(kwargs={"patience": 0}),
        interval="epoch",
    )
    with pytest.raises(ValueError, match="once per epoch"):
        plateau.build(model.parameters(), total_steps=100)
    warm = plateau.model_copy(update={"warmup_steps": 4})
    built = warm.build(model.parameters(), total_steps=100, monitor="val/loss")
    assert isinstance(built, tuple)
    optimizers, (warmup, scheduler) = built
    assert warmup["interval"] == "step" and scheduler["monitor"] == "val/loss"
    assert isinstance(scheduler["scheduler"], optim.lr_scheduler.ReduceLROnPlateau)
    assert optimizers[0].param_groups[0]["lr"] == pytest.approx(1e-5 / 25)


def test_two_phase_cosine_restarts_at_unfreeze() -> None:
    optimizer = optim.AdamW(nn.Linear(2, 2).parameters(), lr=1e-4)
    scheduler = TwoPhaseCosine(probe_lr=5e-4).build(
        optimizer, total_steps=100, unfreeze_step=20
    )
    lrs = []
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert max(lrs[:20]) == pytest.approx(5e-4)
    assert lrs[20] < max(lrs[20:]) / 2, "no fresh warmup at the unfreeze"
    assert max(lrs[20:]) == pytest.approx(1e-4)
    assert lrs[-1] < 1e-6


def test_warmup_stable_decay_resumes_with_a_new_decay() -> None:
    model = nn.Linear(2, 2)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = WarmupStableDecay(warmup_steps=10, div_factor=20).build(
        optimizer, total_steps=60
    )
    lrs = []
    for _ in range(60):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == pytest.approx(5e-5)
    assert lrs[10:] == pytest.approx([1e-3] * 50)

    resumed_optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    cooldown = WarmupStableDecay(
        warmup_steps=10, div_factor=20, decay_start=60, min_ratio=0.1
    )
    resumed = cooldown.build(resumed_optimizer, total_steps=100)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed.load_state_dict(scheduler.state_dict())
    for _ in range(60, 101):
        lrs.append(resumed_optimizer.param_groups[0]["lr"])
        resumed_optimizer.step()
        resumed.step()
    assert lrs[60] == pytest.approx(1e-3)
    assert lrs[80] == pytest.approx(1e-4 + 9e-4 * (1 - 0.5**0.5))
    assert lrs[100] == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="decay_start=60"):
        cooldown.build(optimizer, total_steps=60)


@pytest.mark.parametrize("scheduler_name", ["OneCycleLR", "CosineAnnealingLR", None])
def test_lightning_optimizer_config(scheduler_name) -> None:
    model = nn.Linear(1, 1)

    optimizer_config = dict(
        name="Adam",
        lr=1e-5,
    )
    if scheduler_name == "OneCycleLR":
        scheduler_config = dict(
            name="OneCycleLR",
            kwargs={
                "max_lr": 5e-4,
                "pct_start": 0.05,
                "anneal_strategy": "linear",
            },
        )
        scheduler_build_kwargs = {"total_steps": 10}
    elif scheduler_name == "CosineAnnealingLR":
        scheduler_config = dict(
            name="CosineAnnealingLR",
            kwargs={
                "eta_min": 1e-5,
                "T_max": 10,  # Overwritten by scheduler_build_kwargs
                "last_epoch": -1,
            },
        )
        scheduler_build_kwargs = {"T_max": 11}
    else:
        scheduler_config = None
        scheduler_build_kwargs = {}

    cfg = LightningOptimizer(
        optimizer=optimizer_config,  # type: ignore
        scheduler=scheduler_config,  # type: ignore
        interval="step",
    )
    optimizer = cfg.build(model.parameters(), **scheduler_build_kwargs)  # type: ignore

    assert isinstance(optimizer, dict)
    assert isinstance(optimizer["optimizer"], optim.Adam)
    if scheduler_name is not None:
        assert isinstance(
            optimizer["lr_scheduler"]["scheduler"], optim.lr_scheduler.LRScheduler
        )
