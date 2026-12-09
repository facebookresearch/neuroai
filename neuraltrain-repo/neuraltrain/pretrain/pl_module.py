# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lightning module implementing masked reconstruction.

Loss and metrics are configured per modality on each tokenizer (see
:class:`neuraltrain.pretrain.tokenizer.Tokenizer`): every modality declares its own
``loss`` and ``metrics`` (logged over the
masked positions). This module simply canonicalizes the masked selection for each
modality -- continuous ``(N, D)`` values or categorical ``(N, C)`` logits with
``(N,)`` targets -- and feeds the same tensors to the configured losses and to
stateful ``torchmetrics`` objects (aggregated over the epoch by Lightning). Like the
per-modality losses, the metrics are each rank's own, and rank 0's are logged.
"""

import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import torch
import torch.distributed as dist
import torchmetrics
from torch import nn

from neuraltrain.metrics.base import BaseTorchMetric
from neuraltrain.optimizers import BaseOptimizer

from .masking import MaskingStrategy
from .model import PretrainedModule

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

    # -- config-driven losses / metrics -----------------------------------
    def _modality_kind_nclasses(self, modality: str) -> tuple[str, int | None]:
        """Return ``(kind, num_classes)`` for a modality's reconstruction target.

        Tokenizers are one-to-one with extractors, so the modality's feature spec
        drives the reconstruction kind and categorical class count.
        """
        spec = self.model.feature_specs[modality]
        n_classes = spec.in_dim if spec.kind == "categorical" else None
        return spec.kind, n_classes

    def _build_losses_and_metrics(self) -> None:
        tokenizers = self.model.config.tokenizers
        built = list(self.model.tokenizers)  # modalities actually built

        # Losses are stateless -> one per modality, shared across stages.
        self.losses = nn.ModuleDict()
        for modality in built:
            loss = tokenizers[modality].loss
            if loss is None:
                raise ValueError(f"tokenizer {modality!r} needs a loss")
            self.losses[modality] = loss.build()

        # Metrics are stateful -> a fresh instance per (stage, mask, modality) so
        # epoch aggregation (and reset) is handled independently by Lightning.
        # Flat keys avoid ``ModuleDict`` collisions with reserved names (``train``).
        mask_labels = {
            "train": ["train"],
            "val": list(self.model.config.validation_masking),
            "test": list(self.model.config.validation_masking),
        }
        self.metrics = nn.ModuleDict()
        for stage in _STAGES:
            for mask_label in mask_labels[stage]:
                for modality in built:
                    key = self._metric_key(stage, mask_label, modality)
                    self.metrics[key] = self._build_modality_metrics(modality)

    @staticmethod
    def _metric_key(stage: str, mask_label: str, modality: str) -> str:
        return f"{stage}|{mask_label}|{modality}"

    @staticmethod
    def _log_prefix(stage: str, mask_label: str, modality: str) -> str:
        if stage == "train":
            return f"{stage}/{modality}"
        return f"{stage}/{mask_label}/{modality}"

    def _build_modality_metrics(self, modality: str) -> nn.ModuleDict:
        kind, n_classes = self._modality_kind_nclasses(modality)
        metrics = nn.ModuleDict()
        for cfg in self.model.config.tokenizers[modality].metrics:
            # torchmetrics classification configs need task/num_classes, which
            # are data-dependent; inject them from the target spec if unset.
            if kind == "categorical" and isinstance(cfg, BaseTorchMetric):
                kwargs = dict(cfg.kwargs)
                kwargs.setdefault("task", "multiclass")
                kwargs.setdefault("num_classes", n_classes)
                cfg = cfg.model_copy(update={"kwargs": kwargs})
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

    # -- masked-selection canonicalization --------------------------------
    @staticmethod
    def _prepare(
        out: dict[str, tp.Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Select masked positions and canonicalize for losses/metrics.

        ``pred`` already holds the masked positions only.

        * continuous -> ``(pred (N, D), target (N, D), weight, token_weights (N,))``,
          or ``(pred (K, 1), target (K, 1), weight, None)`` over the K members of a
          ``target_mask``
        * categorical -> ``(logits (N, C), target (N,), weight, None)`` over valid
          classes

        ``weight`` is the fraction of batch examples with at least one selected
        position (e.g. windows that carry a stimulus). ``token_weights`` are the
        model's per-token loss weights, or ``None``.

        Returns ``None`` when no position is selected (e.g. a modality that a
        :class:`ModalityMask` leaves fully visible).
        """
        pred, target, mask = out["pred"], out["target"], out["mask"]
        batch_size = mask.shape[0]
        if not mask.any():
            return None
        target = target[mask]
        if out["kind"] == "continuous":
            weight = mask.reshape(batch_size, -1).any(dim=1).float().mean()
            token_weights = out.get("weight")
            if token_weights is not None:
                token_weights = token_weights[mask]
            target_mask = out.get("target_mask")
            if target_mask is not None:
                kept = target_mask[mask]
                if not kept.any():
                    return None
                return pred[kept][:, None], target[kept][:, None], weight, None
            return pred, target, weight, token_weights
        n_classes = pred.shape[-1]
        valid = (target >= 0) & (target < n_classes)
        if not valid.any():
            return None
        examples = torch.zeros_like(mask)
        examples[mask] = valid
        weight = examples.reshape(batch_size, -1).any(dim=1).float().mean()
        return pred[valid], target[valid].long(), weight, None

    def _join_codebook_update(self, quantizer: tp.Any, selected: bool) -> None:
        """Codebook updates are collectives that every rank must join: while they
        run, a rank with no selected patch (e.g. no MEG window in its batch)
        encodes one zero patch if another rank has some."""
        if quantizer.frozen or not (dist.is_initialized() and dist.get_world_size() > 1):
            return
        n_selected = torch.tensor(float(selected), device=self.device)
        dist.all_reduce(n_selected)
        if not selected and n_selected > 0:
            quantizer.encode(torch.zeros(1, quantizer.dim, device=self.device))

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
            for mask_label, out in by_mask.items():
                tokenizer = self.model.tokenizers[modality]
                quantizer = tokenizer.quantizer
                stats = None
                if out["kind"] == "continuous" and tokenizer.regressed_target_stats:
                    out, stats = tokenizer.split_regressed(out)
                sel = self._prepare(out)
                if stage == "train" and quantizer is not None:
                    self._join_codebook_update(quantizer, sel is not None)
                if sel is None:
                    continue
                pred, target, weight, token_weights = sel
                log_prefix = self._log_prefix(stage, mask_label, modality)
                if quantizer is None:
                    loss = self.losses[modality](pred, target)
                else:
                    loss = quantizer.loss(
                        pred, target, self.losses[modality], token_weights
                    )
                    pred = quantizer.reconstruct(pred)
                if stats is not None:
                    loss = loss + tokenizer.regressed_loss(*stats)
                term = self.model.config.tokenizers[modality].loss_weight * weight * loss
                total = term if total is None else total + term
                if modality in brain:
                    neuro_total = term if neuro_total is None else neuro_total + term
                self.log(
                    f"{log_prefix}/loss",
                    loss,
                    on_step=stage == "train",
                    prog_bar=False,
                    # Ranks may skip a term (no selected positions) on a given
                    # step; a synced log is a collective and would deadlock DDP.
                    **{**log_kwargs, "sync_dist": False},
                )
                metrics = self.metrics[self._metric_key(stage, mask_label, modality)]
                assert isinstance(metrics, nn.ModuleDict)
                for log_name, metric in metrics.items():
                    assert isinstance(metric, torchmetrics.Metric)
                    metric.update(pred.detach(), target.detach())
                    self.log(
                        f"{log_prefix}/{log_name}",
                        metric,
                        on_step=False,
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
        return optim_config.build(params, total_steps=total_steps)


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
