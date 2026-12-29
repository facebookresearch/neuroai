# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import pytest
import torch

import neuralbench  # noqa: F401  # registers BinnedMAE config
from neuralbench.metric_configs import get_per_group_classification_metric_configs
from neuralbench.metrics import BinnedMAE
from neuraltrain.metrics.base import BaseMetric


@pytest.mark.parametrize(
    "preds,targets,expected,kwargs",
    [
        # Default bins [0,40,90,300,600]. Targets 5,60,100,400 land in bins 0,1,2,3.
        # Per-bin MAEs: |10-5|=5, |50-60|=10, |200-100|=100, |500-400|=100. bMAE = 53.75.
        ([10.0, 50.0, 200.0, 500.0], [5.0, 60.0, 100.0, 400.0], 53.75, {}),
        # Skips empty bins: targets only in bin 0 → bMAE = MAE of bin 0.
        ([2.0, 8.0], [5.0, 5.0], 3.0, {}),
        # Upper boundary inclusion: target equal to last upper boundary belongs to last bin.
        ([550.0], [600.0], 50.0, {}),
        # Inner edge goes to the upper bin: 40 -> [40,90), so per-bin MAEs are 0 and 30.
        # Were it filed in [0,40), the single bin would average to 10.
        ([10.0, 20.0, 70.0], [10.0, 20.0, 40.0], 15.0, {}),
        # Custom bin boundaries.
        ([0.5, 1.5], [0.2, 1.0], 0.4, {"bin_boundaries": [0.0, 1.0, 2.0]}),
        # W-bMAE: per-bin MAEs 5, 10, 100, 100 weighted 10, 5, 3, 1 -> 500 / 19.
        (
            [10.0, 50.0, 200.0, 500.0],
            [5.0, 60.0, 100.0, 400.0],
            500 / 19,
            {"bin_weights": [10.0, 5.0, 3.0, 1.0]},
        ),
        # W-bMAE skips empty bins: (10 * 5 + 1 * 100) / (10 + 1).
        ([10.0, 500.0], [5.0, 400.0], 150 / 11, {"bin_weights": [10.0, 5.0, 3.0, 1.0]}),
        # No data returns NaN.
        ([], [], float("nan"), {}),
    ],
)
def test_binned_mae_computation(preds, targets, expected, kwargs):
    metric = BinnedMAE(**kwargs)
    if preds:
        metric.update(torch.tensor(preds), torch.tensor(targets))
    val = metric.compute().item()
    if math.isnan(expected):
        assert math.isnan(val)
    else:
        assert val == pytest.approx(expected)


def test_binned_mae_accumulates_across_updates():
    """Online accumulation: two updates should give the same answer as one
    update with the concatenated tensors."""
    preds_a = torch.tensor([10.0, 50.0])
    target_a = torch.tensor([5.0, 60.0])
    preds_b = torch.tensor([200.0, 500.0])
    target_b = torch.tensor([100.0, 400.0])

    online = BinnedMAE()
    online.update(preds_a, target_a)
    online.update(preds_b, target_b)

    batch = BinnedMAE()
    batch.update(torch.cat([preds_a, preds_b]), torch.cat([target_a, target_b]))

    assert online.compute().item() == pytest.approx(batch.compute().item())


@pytest.mark.parametrize(
    "boundaries,err_match",
    [
        ([0.0], "at least 2"),
        ([1.0, 0.5, 2.0], "strictly increasing"),
        ([0.0, 0.0], "strictly increasing"),
    ],
)
def test_binned_mae_invalid_boundaries(boundaries, err_match):
    with pytest.raises(ValueError, match=err_match):
        BinnedMAE(bin_boundaries=boundaries)


@pytest.mark.parametrize("weights", [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]])
def test_binned_mae_invalid_weights(weights):
    with pytest.raises(ValueError, match="positive values, one per bin"):
        BinnedMAE(bin_weights=weights)


def test_wbmae_per_stream_metric():
    config = {
        "log_name": "wbmae_stream_mean",
        "name": "PerGroupMetric",
        "metric_name": "BinnedMAE",
        "kwargs": {
            "bin_boundaries": [0.0, 40.0, 90.0, 300.0, 600.0],
            "bin_weights": [10.0, 5.0, 3.0, 1.0],
        },
        "reduction": "mean",
        "group_by": "stream_id",
    }
    metric = BaseMetric.model_validate(config).build()
    preds = torch.tensor([10.0, 500.0, 0.0])
    targets = torch.tensor([5.0, 400.0, 30.0])
    metric.update(preds, targets, {"stream_id": torch.tensor([0, 0, 1])})
    assert float(metric.compute()) == pytest.approx((150 / 11 + 30) / 2)


def test_frame_regression_metrics_per_recording() -> None:
    from neuralbench.metric_configs import frame_regression_metrics_per_recording

    metrics = {
        m["log_name"]: BaseMetric.model_validate(m).build()
        for m in frame_regression_metrics_per_recording
    }
    gen = torch.Generator().manual_seed(0)
    signal = torch.randn(200, 3, generator=gen)
    recording = torch.arange(200) // 50
    offset = 10.0 * recording.unsqueeze(1).float()
    target = signal + offset
    # each recording's mean, with no within-recording information
    group_mean = offset + 1e-3 * torch.randn(200, 3, generator=gen)
    metrics["pearsonr"].update(group_mean, target, {"timeline_id": recording})
    metrics["pearsonr_pooled"].update(group_mean, target)
    assert float(metrics["pearsonr_pooled"].compute()) > 0.9
    assert abs(float(metrics["pearsonr"].compute())) < 0.1
    # within-recording tracking scores the same either way once offsets are known
    pearsonr = next(
        m for m in frame_regression_metrics_per_recording if m["log_name"] == "pearsonr"
    )
    metric = BaseMetric.model_validate(pearsonr).build()
    metric.update(signal, target, {"timeline_id": recording})
    assert float(metric.compute()) == pytest.approx(1.0, abs=1e-5)


def test_binned_mae_resolves_via_basemetric_discriminator():
    """The metric can be constructed from a YAML-style config dict."""
    cfg = BaseMetric.model_validate(
        {
            "log_name": "bmae",
            "name": "BinnedMAE",
            "bin_boundaries": [0.0, 40.0, 90.0, 300.0, 600.0],
        }
    )
    assert type(cfg).__name__ == "BinnedMAE"
    assert isinstance(cfg.build(), BinnedMAE)


def test_per_group_classification_metrics_score_a_group_constant_at_chance():
    # each session predicted as its own majority class
    target = torch.tensor([1, 1, 1, 0, 0, 0, 0, 1])
    groups = {"timeline_id": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])}
    preds = torch.tensor([[0.2, 0.8]] * 4 + [[0.8, 0.2]] * 4)
    scores = {}
    for config in get_per_group_classification_metric_configs(2):
        if config["log_name"] in ("bal_acc", "auroc", "bal_acc_pooled", "auroc_pooled"):
            metric = BaseMetric.model_validate(config).build()
            grouped = config["name"] == "PerGroupMetric"
            metric.update(preds, target, *((groups,) if grouped else ()))
            scores[config["log_name"]] = float(metric.compute())
    assert scores == pytest.approx(
        {"bal_acc": 0.5, "auroc": 0.5, "bal_acc_pooled": 0.75, "auroc_pooled": 0.75}
    ), "knowing the session should earn nothing per session, but does pooled"
