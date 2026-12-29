# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from types import SimpleNamespace

import lightning.pytorch as pl
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import torchmetrics
from exca.cachedict import CacheDict
from lightning.pytorch.loggers.logger import DummyLogger
from torch import nn

from neuralset.dataloader import Batch
from neuralset.test_segments import _make_segments
from neuraltrain.utils import StandardScaler

from .callbacks import (
    PlotRegressionScatter,
    ResetPerStream,
    UnfreezeAtEpoch,
    WindowPredictionCollector,
)
from .modules import ChannelProjection, DownstreamWrapper, DownstreamWrapperModel
from .pl_module import BrainModule

matplotlib.use("Agg")


class _Backbone(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)


def test_unfreeze_at_epoch() -> None:
    backbone = _Backbone(4, 8)
    backbone.bias.requires_grad = False  # frozen by the model itself
    wrapper = DownstreamWrapper(layers_to_unfreeze=[""], unfreeze_at_epoch=1).build(
        backbone, {"x": torch.randn(2, 4)}, n_outputs=1
    )
    callback = UnfreezeAtEpoch(wrapper)
    trainer = SimpleNamespace(max_epochs=2, current_epoch=0)
    callback.setup(trainer, wrapper, stage="fit")  # type: ignore[arg-type]
    assert backbone.weight.requires_grad, "DDP must see the backbone as trainable"
    callback.on_fit_start(trainer, wrapper)  # type: ignore[arg-type]
    callback.on_train_epoch_start(trainer, wrapper)  # type: ignore[arg-type]
    assert not backbone.weight.requires_grad
    assert not backbone.training, "a frozen backbone runs in eval mode"
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, wrapper)  # type: ignore[arg-type]
    assert backbone.weight.requires_grad
    assert not backbone.bias.requires_grad
    assert backbone.training, "unfreezing puts the backbone back in train mode"


class _ChannelBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(3, 8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def test_unfreeze_at_epoch_trains_the_channel_adapter_throughout() -> None:
    backbone = _ChannelBackbone()
    wrapper = DownstreamWrapper(
        channel_adapter_config=ChannelProjection(n_target_channels=3),
        layers_to_unfreeze=[""],
        aggregation="mean",
        unfreeze_at_epoch=1,
    ).build(backbone, {"x": torch.randn(2, 5, 7)}, n_outputs=1)
    assert wrapper.channel_adapter is not None
    callback = UnfreezeAtEpoch(wrapper)
    trainer = SimpleNamespace(max_epochs=2, current_epoch=0)
    callback.setup(trainer, wrapper, stage="fit")  # type: ignore[arg-type]
    callback.on_fit_start(trainer, wrapper)  # type: ignore[arg-type]
    callback.on_train_epoch_start(trainer, wrapper)  # type: ignore[arg-type]
    wrapper(x=torch.randn(2, 5, 7)).sum().backward()
    adapter_grads = [p.grad for p in wrapper.channel_adapter.parameters()]
    msg = "the channel adapter must train with the probe while the backbone is frozen"
    assert all(g is not None and g.abs().sum() > 0 for g in adapter_grads), msg
    assert all(p.grad is None for p in backbone.parameters())
    trainer.current_epoch = 1
    callback.on_train_epoch_start(trainer, wrapper)  # type: ignore[arg-type]
    assert all(p.requires_grad for p in wrapper.parameters())


def test_reset_per_stream_in_lightning():
    class Model(nn.Module):
        total = torch.tensor(100.0)  # a missed reset must also fail

        def reset_state(self):
            self.total = torch.tensor(0.0)

        def forward(self, x):
            self.total = self.total + x.mean()
            observed.append(self.total.item())
            return self.total.expand(x.shape[0], 1)

    observed: list[float] = []
    batches = [
        Batch(
            segments=_make_segments()[[0] * len(streams)],
            data={
                "neuro": torch.full((len(streams), 1, 4), 2.0**i),
                "target": torch.zeros(len(streams), 1),
                "subject_id": torch.zeros(len(streams), 1, dtype=torch.long),
                "timeline_id": torch.tensor([[s] for s in streams]),
            },
        )
        for i, streams in enumerate([[0], [0], [0, 1], [1], [1]])
    ]
    backbone = Model()
    model = DownstreamWrapperModel(backbone, torch.Size([1]), None, 1, aggregation=None)
    module = BrainModule(
        model=model,
        loss=nn.L1Loss(),
        metrics={f"{s}/mae": torchmetrics.MeanAbsoluteError() for s in ("val", "test")},
        lightning_optimizer_config=None,
    )
    callback = ResetPerStream("timeline_id")
    trainer = pl.Trainer(
        accelerator="cpu",
        callbacks=[callback],
        logger=DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    loader = torch.utils.data.DataLoader(batches, batch_size=None)
    for stage, run in [("test", trainer.test), ("val", trainer.validate)] * 2:
        result = run(module, loader, verbose=False)[0]
        assert result[f"{stage}/mae"] == pytest.approx((1 + 3 + 2 * 4 + 8 + 24) / 6)
    per_timeline = [1.0, 3.0, 4.0, 8.0, 24.0]
    assert observed == per_timeline * 4
    assert module.model is model and backbone.total == 100, "original model changed"
    observed.clear()
    for batch_idx, i in enumerate([0, 1, 1, 2, 3, 4]):
        if batch_idx == 2:
            trainer.validate(module, loader, verbose=False)
        callback.on_train_batch_start(None, module, batches[i], batch_idx)
        module.model_forward(batches[i])
    assert observed == [1.0, 3.0] + per_timeline + [5.0, 4.0, 8.0, 24.0]
    stateless = SimpleNamespace(model=nn.Identity())
    callback.on_train_batch_start(None, stateless, batches[0], 0)


class MockSegment:
    def __init__(self, timeline: str, group: str | None = None):
        self.timeline = timeline
        self.events = pd.DataFrame({"timeline": [timeline]})
        if group is not None:
            self.trigger = SimpleNamespace(text=group)


class MockBatch:
    def __init__(
        self, segments: list[MockSegment], data: dict[str, torch.Tensor] | None = None
    ):
        self.segments = segments
        self.data = data if data is not None else {}


def _read_predictions(folder):
    """Read back a WindowPredictionCollector folder (metadata + arrays)."""
    cache: CacheDict = CacheDict(folder=folder)
    keys = set(cache.keys())

    def concat(prefix):
        chunks = sorted(k for k in keys if k.startswith(prefix))
        return np.concatenate([np.asarray(cache[k]) for k in chunks], axis=0)

    return {
        "metadata": cache[WindowPredictionCollector._METADATA_KEY],
        "y_pred": concat(WindowPredictionCollector._Y_PRED_PREFIX),
        "y_true": concat(WindowPredictionCollector._Y_TRUE_PREFIX),
    }


@pytest.mark.parametrize("with_subject", [True, False])
def test_prediction_collector_streams_windows(tmp_path, with_subject):
    trainer = SimpleNamespace(is_global_zero=True)
    module = SimpleNamespace()
    folder = tmp_path / "test_predictions"
    callback = WindowPredictionCollector(folder=folder)
    callback.on_test_epoch_start(trainer, module)

    # multi-dim predictions, and a group label on the segment trigger
    data0 = {"subject_id": torch.tensor([0, 0])} if with_subject else {}
    data1 = {"subject_id": torch.tensor([1])} if with_subject else {}
    batch0 = MockBatch(
        [MockSegment("rec0", group="cat"), MockSegment("rec0", group="dog")],
        data=data0,
    )
    batch1 = MockBatch([MockSegment("rec1", group="cat")], data=data1)

    callback.on_test_batch_end(
        trainer, module, (torch.zeros(2, 4), torch.ones(2, 4)), batch0, batch_idx=0
    )
    bf16 = torch.full((1, 4), 0.5, dtype=torch.bfloat16)  # as bf16-mixed models emit
    callback.on_test_batch_end(
        trainer, module, (bf16, torch.ones(1, 4)), batch1, batch_idx=1
    )
    callback.on_test_epoch_end(trainer, module)

    preds = _read_predictions(folder)
    assert preds["y_pred"].shape == (3, 4)
    assert preds["y_pred"].dtype == np.float32, "numpy has no bfloat16"
    np.testing.assert_allclose(preds["y_pred"][2], 0.5)
    assert preds["y_true"].shape == (3, 4)
    meta = preds["metadata"]
    assert list(meta["timeline"]) == ["rec0", "rec0", "rec1"]
    assert list(meta["batch_idx"]) == [0, 0, 1]
    assert list(meta["dataloader_idx"]) == [0, 0, 0]
    assert list(meta["group"]) == ["cat", "dog", "cat"]
    if with_subject:
        assert list(meta["subject_id"]) == [0, 0, 1]
    else:
        assert "subject_id" not in meta.columns
    other_rank = SimpleNamespace(is_global_zero=False)
    elsewhere = WindowPredictionCollector(folder=tmp_path / "other_rank")
    elsewhere.on_test_epoch_start(other_rank, module)
    elsewhere.on_test_batch_end(
        other_rank, module, (torch.zeros(1, 4), torch.ones(1, 4)), batch1, batch_idx=0
    )
    elsewhere.on_test_epoch_end(other_rank, module)
    assert not (tmp_path / "other_rank").exists(), "only global rank zero writes"


def test_plot_regression_scatter_accumulates(mocker) -> None:
    trainer, module = mocker.Mock(), mocker.Mock()
    callback = PlotRegressionScatter()
    callback.y_preds = [torch.tensor([99.0])]
    callback.y_trues = [torch.tensor([99.0])]
    callback.on_test_epoch_start(trainer, module)
    assert callback.y_preds == callback.y_trues == [], "not reset at epoch start"
    outputs_1 = (torch.tensor([1.0, 2.0]), torch.tensor([1.1, 2.1]))
    outputs_2 = (torch.tensor([3.0]), torch.tensor([3.1]))
    callback.on_test_batch_end(trainer, module, outputs_1, None, batch_idx=0)
    callback.on_test_batch_end(trainer, module, outputs_2, None, batch_idx=1)
    assert torch.equal(torch.cat(callback.y_preds), torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(torch.cat(callback.y_trues), torch.tensor([1.1, 2.1, 3.1]))
    # no target_scaler, and not a WandbLogger: returns early
    trainer.is_global_zero = True
    trainer.logger = mocker.Mock(spec=["__class__"])
    trainer.logger.__class__ = type("NotWandB", (), {})
    callback.on_test_epoch_end(trainer, mocker.Mock(spec=[]))


def test_plot_regression_scatter_figure() -> None:
    def annotation(fig: tp.Any) -> str:
        texts = fig.axes[0].get_children()
        return "".join(t.get_text() for t in texts if isinstance(t, matplotlib.text.Text))

    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    fig = PlotRegressionScatter._create_figure(y_true, y_true + [0.1, 0, -0.1, 0.1, 0])
    ax = fig.axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Ground Truth", "Prediction")
    assert all(name in annotation(fig) for name in ("slope", "intercept", "R²"))
    plt.close(fig)
    y = np.linspace(0, 10, 50)
    fig = PlotRegressionScatter._create_figure(y, y)
    assert "slope = 1.000" in annotation(fig) and "R² = 1.000" in annotation(fig)
    plt.close(fig)


def test_plot_regression_scatter_inverse_transform() -> None:
    scaler = StandardScaler()
    scaler._mean, scaler._scale = torch.tensor([10.0]), torch.tensor([2.0])
    scaled = torch.tensor([0.0, 1.0, -1.0])
    result = PlotRegressionScatter._inverse_transform(scaled, scaler)
    assert torch.allclose(result, torch.tensor([10.0, 12.0, 8.0]))
