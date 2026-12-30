# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import lightning.pytorch as pl
import pytest
import torch
import torchmetrics
from lightning.pytorch.callbacks import LambdaCallback
from lightning.pytorch.loggers.logger import DummyLogger
from torch import nn

from neuralset.dataloader import Batch
from neuralset.test_segments import _make_segments
from neuraltrain.metrics import BaseMetric
from neuraltrain.optimizers import LightningOptimizer

from .metric_configs import full_retrieval_metrics, get_timeline_metric_configs
from .modules import DownstreamWrapper, LoraConfig
from .pl_module import BrainModule


def _loader():
    """Two batches whose logits are the inputs: 3 of 4 windows are right, and
    both timelines and stimuli by majority vote."""
    batches = [
        Batch(
            segments=_make_segments()[[0] * len(labels)],
            data={
                "neuro": torch.tensor(logits).unsqueeze(1),
                "target": torch.nn.functional.one_hot(torch.tensor(labels), 2).float(),
                "subject_id": torch.zeros(len(labels), 1, dtype=torch.long),
                "timeline_id": torch.tensor(timelines).unsqueeze(1),
                "stimulus_id": torch.tensor(labels).unsqueeze(1),
            },
        )
        for timelines, logits, labels in [
            ([0, 0], [[0.9, 0.1], [0.2, 0.8]], [0, 0]),
            ([0, 1], [[0.7, 0.3], [0.1, 0.9]], [0, 1]),
        ]
    ]
    return torch.utils.data.DataLoader(batches, batch_size=None)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x.squeeze(1) * self.scale


def _trainer(**kwargs):
    return pl.Trainer(
        accelerator="cpu",
        logger=DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **kwargs,
    )


def _test_metrics(configs: list[dict]) -> dict[str, torchmetrics.Metric]:
    return {
        f"test/{c['log_name']}": BaseMetric.model_validate(c).build() for c in configs
    }


def test_brain_module_logs_full_retrieval_metrics():
    module = BrainModule(
        model=_Model(),
        loss=nn.MSELoss(),
        metrics=_test_metrics(full_retrieval_metrics),
        lightning_optimizer_config=None,
    )
    trainer = _trainer()
    for _ in range(2):  # states are reset between epochs
        test = trainer.test(module, _loader(), verbose=False)[0]
        assert test["test/full_retrieval/inv_norm_rank_mean"] == pytest.approx(3 / 4)
        assert test["test/full_retrieval/top1_acc_subject-agg"] == 1.0


def test_brain_module_votes_per_timeline():
    module = BrainModule(
        model=_Model(),
        loss=nn.CrossEntropyLoss(),
        metrics={
            "test/acc": torchmetrics.Accuracy(task="multiclass", num_classes=2),
            **_test_metrics(get_timeline_metric_configs(2)),
        },
        lightning_optimizer_config=None,
    )
    test = _trainer().test(module, _loader(), verbose=False)[0]
    assert test["test/acc"] == pytest.approx(3 / 4)
    full = {k: v for k, v in test.items() if k.startswith("test/full/")}
    assert full == {f"test/full/{k}": 1.0 for k in ("acc", "bal_acc", "auroc")}


def test_brain_module_logs_metrics_of_their_split():
    class Module(BrainModule):
        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.0)

    def accuracy():
        return torchmetrics.Accuracy(task="multiclass", num_classes=2)

    with pytest.raises(
        ValueError, match=r"start with their split.*\['acc', 'val', 'val/'\]"
    ):
        Module(
            model=_Model(),
            loss=nn.L1Loss(),
            metrics={"acc": accuracy(), "val": accuracy(), "val/": accuracy()},
            lightning_optimizer_config=None,
        )
    module = Module(
        model=_Model(),
        loss=nn.CrossEntropyLoss(),
        metrics={
            "train/acc": accuracy(),
            "test/acc": accuracy(),
            "val/val_acc": accuracy(),
        },
        lightning_optimizer_config=None,
    )
    trainer = _trainer(max_epochs=1, num_sanity_val_steps=0)
    loader = _loader()
    trainer.fit(module, loader, loader)
    assert trainer.callback_metrics["train/acc"].item() == pytest.approx(3 / 4)
    assert trainer.callback_metrics["val/val_acc"].item() == pytest.approx(3 / 4)
    assert "val/acc" not in trainer.callback_metrics
    test = trainer.test(module, loader, verbose=False)[0]
    assert set(test) == {"test/loss", "test/acc"}


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _flat(params) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in params])


@pytest.mark.parametrize(
    "lora_config", [None, LoraConfig(r=2, lora_alpha=4, target_modules=["proj"])]
)
def test_two_phase_fit_trains_released_params_only_after_unfreeze(lora_config):
    backbone = _Backbone()
    base = list(backbone.parameters())
    model = DownstreamWrapper(
        layers_to_unfreeze=[""], unfreeze_at_epoch=1, lora_config=lora_config
    ).build(backbone, {"x": torch.randn(2, 4)}, n_outputs=1)
    module = BrainModule(
        model=model,
        loss=nn.L1Loss(),
        metrics={"val/mae": torchmetrics.MeanAbsoluteError()},
        lightning_optimizer_config=LightningOptimizer(
            optimizer={"name": "AdamW", "lr": 1e-2},
            scheduler={"name": "TwoPhaseCosine", "probe_lr": 1e-2},
        ),
    )
    released = [
        p for n, p in backbone.named_parameters() if lora_config is None or "lora_" in n
    ]
    released_init, base_init = _flat(released), _flat(base)
    head_init = _flat(model.probe.parameters())
    released_per_epoch = []
    batch = Batch(
        segments=_make_segments()[[0] * 4],
        data={
            "neuro": torch.randn(4, 4),
            "target": torch.randn(4, 1),
            "subject_id": torch.zeros(4, 1, dtype=torch.long),
        },
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=2,
        callbacks=[
            LambdaCallback(
                on_train_epoch_end=lambda *_: released_per_epoch.append(_flat(released))
            )
        ],
        logger=DummyLogger(),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, torch.utils.data.DataLoader([batch] * 4, batch_size=None))

    assert torch.equal(released_per_epoch[0], released_init), "moved before the unfreeze"
    assert not torch.equal(_flat(released), released_init), "never trained"
    assert not torch.equal(_flat(model.probe.parameters()), head_init), (
        "head never trained"
    )
    base_frozen = torch.equal(_flat(base), base_init)
    assert base_frozen is (lora_config is not None), "LoRA must keep base weights frozen"


def test_brain_module_passes_neuro_variants_to_models_reading_them():
    class Variants(nn.Module):
        def forward(self, x, neuro_variants=None):
            return x.squeeze(1) + neuro_variants["slow"].squeeze(1)

    data = {
        "neuro": torch.ones(2, 1, 2),
        "neuro_variant_slow": torch.full((2, 1, 2), 2.0),
        "subject_id": torch.zeros(2, 1, dtype=torch.long),
    }
    batch = Batch(segments=_make_segments()[[0, 0]], data=data)
    for model, expected in ((Variants(), 3.0), (_Model(), 1.0)):
        module = BrainModule(
            model=model, loss=nn.L1Loss(), metrics={}, lightning_optimizer_config=None
        )
        torch.testing.assert_close(
            module.model_forward(batch), torch.full((2, 2), expected)
        )


def test_ctc_reads_each_window_up_to_its_trigger_end():
    # triggers of 0.5 s in 1 s windows: two of the four steps, then padding
    probs = [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]]
    log_probs = torch.tensor([probs] * 2).log()
    target = torch.tensor([[0, 2]] * 2)  # one character, then the blank
    batch = Batch(
        segments=_make_segments()[[0, 1]],
        data={
            "neuro": log_probs.unsqueeze(1),
            "target": target,
            "subject_id": torch.zeros(2, 1, dtype=torch.long),
        },
    )
    loss = nn.CTCLoss(blank=2)
    module = BrainModule(
        model=_Model(),
        loss=loss,
        metrics=_test_metrics(
            [{"name": "CharacterErrorRates", "log_name": "CER", "blank_idx": 2}]
        ),
        lightning_optimizer_config=None,
    )
    loader = torch.utils.data.DataLoader([batch], batch_size=None)
    test = _trainer().test(module, loader, verbose=False)[0]
    expected = loss(log_probs[:, :2].transpose(0, 1), target, [2, 2], [1, 1])
    assert test == {"test/loss": pytest.approx(expected.item()), "test/CER": 0.0}
