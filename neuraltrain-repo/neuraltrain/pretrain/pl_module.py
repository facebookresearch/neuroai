# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lightning module implementing masked reconstruction.

Losses and metrics are configured per target on each tokenizer (see
:class:`neuraltrain.pretrain.tokenizer.Tokenizer` and
:mod:`neuraltrain.pretrain.targets`): each target scores its own outputs over the
masked positions, and its metrics are stateful ``torchmetrics`` objects (aggregated
over the epoch by Lightning). Like the losses, the metrics are each rank's own, and
rank 0's are logged.
"""

import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import torch
import torchmetrics
from torch import nn

from neuraltrain.optimizers import BaseOptimizer

from .masking import MaskingStrategy
from .model import PretrainedModule
from .targets import Target

_STAGES = ("train", "val", "test")


class LightningModule(pl.LightningModule):
    """Torch-lightning module for joint masked-reconstruction training."""

    def __init__(
        self,
        model: PretrainedModule,
        optim_config: BaseOptimizer,
        config: dict[str, tp.Any] | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.optim_config = optim_config
        self.config = config or {}
        self.checkpoint_path = checkpoint_path
        self._build_losses_and_metrics()

    # -- config-driven metrics --------------------------------------------
    def _build_losses_and_metrics(self) -> None:
        # Metrics are stateful -> a fresh instance per (stage, mask, modality, target)
        # so epoch aggregation (and reset) is handled independently by Lightning.
        # Flat keys avoid ``ModuleDict`` collisions with reserved names (``train``).
        mask_labels = {
            "train": ["train"],
            "val": list(self.model.config.validation_masking),
            "test": list(self.model.config.validation_masking),
        }
        self.metrics = nn.ModuleDict()
        for stage in _STAGES:
            for mask_label in mask_labels[stage]:
                for modality in self.model.tokenizers:
                    targets = self.model.config.tokenizers[modality].targets
                    for name, target in targets.items():
                        key = self._metric_key(stage, mask_label, modality, name)
                        self.metrics[key] = self._build_metrics(modality, target)

    @staticmethod
    def _metric_key(stage: str, mask_label: str, modality: str, target: str) -> str:
        return f"{stage}|{mask_label}|{modality}|{target}"

    @staticmethod
    def _log_prefix(stage: str, mask_label: str, modality: str) -> str:
        if stage == "train":
            return f"{stage}/{modality}"
        return f"{stage}/{mask_label}/{modality}"

    def _build_metrics(self, modality: str, target: Target) -> nn.ModuleDict:
        spec = self.model.feature_specs[modality]
        metrics = nn.ModuleDict()
        for cfg in target.metric_configs(spec):
            metrics[cfg.log_name] = _unsynced(cfg.build())
        return metrics

    def forward(
        self, batch: tp.Any, masking: dict[str, MaskingStrategy]
    ) -> dict[str, dict[str, dict[str, tp.Any]]]:
        return self.model(batch, masking=masking)

    def on_save_checkpoint(self, checkpoint: dict[str, tp.Any]) -> None:
        checkpoint["model_build_args"] = {
            "feature_specs": {
                k: v.model_dump() for k, v in self.model.feature_specs.items()
            },
        }

    def _run_step(self, batch: tp.Any, stage: str) -> torch.Tensor:
        if stage == "train":
            with torch.compiler.set_stance("default"):
                outputs = self.model(
                    batch, masking={"train": self.model.config.train_masking}
                )
        else:
            outputs = self.model(batch, masking=self.model.config.validation_masking)
        log_kwargs: dict[str, tp.Any] = {
            "on_epoch": True,
            "logger": True,
            "batch_size": _infer_batch_size(batch),
            "sync_dist": True,
        }
        # Terms are scaled by the fraction of examples they cover, so a term
        # estimated from a few examples (e.g. the stimulus in a batch of mostly
        # resting-state windows) gets a proportionally small gradient. Terms are
        # summed without renormalizing, so one term's presence never rescales
        # the others.
        total = None
        # {stage}/neuro_loss: without the stimulus terms
        brain = self._brain_modalities()
        neuro_total = None
        for modality, by_mask in outputs.items():
            tokenizer = self.model.tokenizers[modality]
            for mask_label, by_target in by_mask.items():
                log_prefix = self._log_prefix(stage, mask_label, modality)
                modality_loss = None
                for name, out in by_target.items():
                    module = tokenizer.targets[name]
                    term = module.loss(out, by_target)
                    if term is None:
                        continue
                    loss = module.weight * term.loss
                    modality_loss = (
                        loss if modality_loss is None else modality_loss + loss
                    )
                    weighted = term.coverage * loss
                    total = weighted if total is None else total + weighted
                    if modality in brain:
                        neuro_total = (
                            weighted if neuro_total is None else neuro_total + weighted
                        )
                    # Ranks may skip a term (no selected positions) on a given step; a
                    # synced log is a collective and would deadlock DDP.
                    unsynced = {**log_kwargs, "sync_dist": False}
                    self.log(
                        f"{log_prefix}/{name}/loss", term.loss, on_step=False, **unsynced
                    )
                    metrics = self.metrics[
                        self._metric_key(stage, mask_label, modality, name)
                    ]
                    assert isinstance(metrics, nn.ModuleDict)
                    for log_name, metric in metrics.items():
                        assert isinstance(metric, torchmetrics.Metric)
                        metric.update(term.pred.detach(), term.target.detach())
                        self.log(
                            f"{log_prefix}/{name}/{log_name}",
                            metric,
                            on_step=False,
                            prog_bar=False,
                            **unsynced,
                        )
                if modality_loss is not None:
                    self.log(
                        f"{log_prefix}/loss",
                        modality_loss,
                        on_step=stage == "train",
                        prog_bar=False,
                        **{**log_kwargs, "sync_dist": False},
                    )
        if total is None:
            total = torch.zeros((), device=self.device)
        if stage == "train":
            # unsynced: a synced (or prog_bar) step value is a CPU-GPU sync every step
            self.log(
                "train/loss_step",
                total,
                on_step=True,
                on_epoch=False,
                prog_bar=self.trainer.progress_bar_callback is not None,
            )
        self.log(
            "train/loss_epoch" if stage == "train" else f"{stage}/loss",
            total,
            on_step=False,
            prog_bar=stage != "train",
            **log_kwargs,
        )
        if neuro_total is None:
            neuro_total = torch.zeros((), device=self.device)
        self.log(f"{stage}/neuro_loss", neuro_total, on_step=False, **log_kwargs)
        return total

    def _brain_modalities(self) -> frozenset[str]:
        """Modalities read from brain recordings, not stimulus features."""
        from neuralset.extractors.neuro import FmriExtractor, MneRaw, SpikesExtractor

        brain = (MneRaw, FmriExtractor, SpikesExtractor)
        return frozenset(
            modality
            for modality, tokenizer in self.model.config.tokenizers.items()
            if isinstance(getattr(tokenizer, "extractor", None), brain)
        )

    def transfer_batch_to_device(
        self, batch: tp.Any, device: torch.device, dataloader_idx: int
    ) -> tp.Any:
        """neuralset batches copied with ``non_blocking`` (Lightning's: tensors only)."""
        if hasattr(batch, "pin_memory") and hasattr(batch, "segments"):
            return batch.to(device, non_blocking=True)
        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    def training_step(self, batch: tp.Any, batch_idx: int) -> torch.Tensor:
        return self._run_step(batch, "train")

    def validation_step(self, batch: tp.Any, batch_idx: int, dataloader_idx: int = 0):
        return self._run_step(batch, "val")

    def test_step(self, batch: tp.Any, batch_idx: int, dataloader_idx: int = 0):
        return self._run_step(batch, "test")

    def configure_optimizers(self):
        optim_config = self.optim_config.copy()
        params = [p for p in self.parameters() if p.requires_grad]
        max_steps = self.config.get("max_steps", -1)
        if max_steps and max_steps > 0:
            total_steps = max_steps
        else:
            total_steps = self.trainer.estimated_stepping_batches
        return optim_config.build(
            params, total_steps=total_steps, monitor=self.config.get("monitor")
        )


def _unsynced(metric: tp.Any) -> tp.Any:
    """``metric`` computed from the updates of its rank only. A rank may see no
    window of a modality in an epoch (e.g. a rare stimulus): the ranks would then
    sync different metrics, or states of different shapes, in a collective that
    fails or deadlocks."""
    if isinstance(metric, torchmetrics.Metric):
        metric.sync_on_compute = False
        metric._to_sync = False
    return metric


def _infer_batch_size(batch: tp.Any) -> int:
    data = batch.data if hasattr(batch, "data") else batch
    for value in data.values():
        return int(value.shape[0])
    return 1


PretrainingModule = LightningModule
