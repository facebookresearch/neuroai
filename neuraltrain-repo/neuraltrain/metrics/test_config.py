# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import exca
import numpy as np
import pydantic
import pytest
import torch
import torchmetrics

from . import BaseMetric
from .base import (  # type: ignore[attr-defined]
    MeanSquaredError,
    PearsonCorrCoef,
)
from .metrics import OnlinePearsonCorr, Rank, TopkAcc


@pytest.fixture
def inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(8, 4), torch.randn(8, 4)


class Trainer(pydantic.BaseModel):
    metrics: list[BaseMetric]

    def compute_metrics(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> list[float]:
        metrics = {metric.log_name: metric.build() for metric in self.metrics}
        return [metrics[k](*inputs) for k in metrics]


def test_multi_metric_config(inputs: tuple[torch.Tensor, torch.Tensor]) -> None:
    config = {
        "metrics": [
            {"log_name": "median_rank", "name": "Rank", "reduction": "median"},
            {"log_name": "mean_rank", "name": "Rank", "reduction": "mean"},
            {"log_name": "top1_acc", "name": "TopkAcc", "topk": 1},
            {"log_name": "top5_acc", "name": "TopkAcc", "topk": 5},
        ]
    }
    trainer = Trainer(**config)  # type: ignore

    out = trainer.compute_metrics(inputs)

    metrics = {
        "median_rank": Rank(reduction="median"),
        "mean_rank": Rank(reduction="mean"),
        "top1_acc": TopkAcc(topk=1),
        "top5_acc": TopkAcc(topk=5),
    }

    out2 = [metric(*inputs) for metric in metrics.values()]

    assert out == out2


@pytest.mark.parametrize("kwargs", [{"squared": True}, {"squared": False}])
def test_torchmetrics_config(kwargs: dict[str, tp.Any]) -> None:
    x, y = torch.randn(8, 4), torch.randn(8, 4)
    metric = MeanSquaredError(log_name="mse", kwargs=kwargs).build()
    out = metric(x, y)
    out2 = torchmetrics.MeanSquaredError(**kwargs)(x, y)
    assert out == out2


def test_torchmetrics_config_validation() -> None:
    with pytest.raises(TypeError):
        MeanSquaredError(log_name="blublu", kwargs={"squared": 12}).build()


@pytest.mark.parametrize(
    "config",
    [
        {"name": "TopkAcc", "topk": 1},
        {"name": "MeanSquaredError", "kwargs": {"squared": False}},
    ],
)
def test_splits_is_config_only(config: dict[str, tp.Any]) -> None:
    default = BaseMetric.model_validate({"log_name": "m", **config})
    assert default.splits == ["val", "test"]
    # A default left out of the uid keeps existing caches valid
    assert "splits" not in exca.ConfDict.from_model(
        default, uid=True, exclude_defaults=True
    )
    metric = BaseMetric.model_validate({"log_name": "m", "splits": ["train"], **config})
    assert metric.splits == ["train"]
    metric.build()  # splits is not passed to the metric class
    with pytest.raises(pydantic.ValidationError):
        BaseMetric.model_validate({"log_name": "m", "splits": ["valid"], **config})


def test_pearsonr_survives_one_outlying_prediction() -> None:
    metric = PearsonCorrCoef(log_name="pearsonr").build().clone()
    gen = torch.Generator().manual_seed(0)
    target = torch.randn(20_000, generator=gen) * 4 + 10
    prediction = 0.3 * target + torch.randn(20_000, generator=gen) * 10
    prediction[0] = 700.0
    expected = np.corrcoef(prediction, target)[0, 1]

    for _ in range(2):  # the dtype must also survive the per-epoch reset
        for i in range(0, len(target), 64):
            metric.update(prediction[i : i + 64], target[i : i + 64])
        assert metric.compute().item() == pytest.approx(expected, abs=1e-6)
        metric.reset()


@pytest.mark.parametrize("constant", [0.0, 0.0123, 0.1234, 39.87, 41.3, -7.0])
def test_pearsonr_of_a_constant_prediction_is_zero(constant: float) -> None:
    # 0/0: torchmetrics returns NaN or rounding noise (0.05 for a Dummy baseline)
    target = torch.randn(3000, generator=torch.Generator().manual_seed(0)) * 7 + 40
    pooled = PearsonCorrCoef(log_name="pearsonr").build()
    frames = OnlinePearsonCorr(dim=0, reduction="mean")  # takes (B, n_outputs)
    for i in range(0, len(target), 64):
        chunk = target[i : i + 64]
        pooled.update(torch.full_like(chunk, constant), chunk)
        frames.update(torch.full_like(chunk, constant)[:, None], chunk[:, None])
    assert pooled.compute().item() == 0.0
    assert frames.compute().item() == 0.0


def test_pearsonr_falls_back_to_float32_without_float64() -> None:
    def no_float64(t: torch.Tensor) -> torch.Tensor:
        if t.dtype == torch.float64:
            raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
        return t

    metric = PearsonCorrCoef(log_name="pearsonr").build()
    metric._apply(no_float64)
    assert metric.mean_x.dtype == torch.float32, "MPS cannot hold float64 states"
