# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import inspect
import logging
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import torch
from torch import nn
from torchmetrics import Metric

from neuralset.dataloader import Batch
from neuraltrain.metrics import metrics as nt_metrics
from neuraltrain.optimizers import LightningOptimizer
from neuraltrain.utils import StandardScaler

from . import data
from .callbacks import UnfreezeAtEpoch
from .ema import EMAConfig, update_ema
from .modules import DownstreamWrapperModel

LOGGER = logging.getLogger(__name__)
_SET_METRICS = (nt_metrics.PooledMetric, nt_metrics.RetrievalSetMetric)
_GROUPED_METRICS = (nt_metrics.PerGroupMetric, *_SET_METRICS)
_SPLITS = ("train", "val", "test")


class BrainModule(pl.LightningModule):
    """
    PyTorch Lightning module that trains and evaluates a brain model.

    Parameters
    ----------
    model : nn.Module
        The brain model to be trained.
    loss : nn.Module
        The loss function.
    metrics : dict[str, Metric]
        Metrics by ``<split>/<name>`` (split: ``train``, ``val`` or ``test``),
        updated at every step of their split and logged at the end of each
        epoch. Grouped metrics read their ``group_by`` batch field; a metric
        returning a dict of values (e.g. ``RetrievalSetMetric``) logs each as
        ``<split>/<name>/<key>``.
    target_scaler : nn.Module | None, optional
        A scaler to apply to the target values.
    ch_names : list[str] | None, optional
        Names of the channels the model receives, passed to every forward call
        of a model that names ``ch_names`` -- models keyed by electrode name
        (e.g. LaBraM) cannot get that from ``channel_positions``.
    ema : EMAConfig | None, optional
        Keep an exponential moving average of ``model`` as ``ema_model``, validated
        alongside it under the ``val_ema/`` prefix. To test it, load a checkpoint's
        EMA weights into ``model`` with :meth:`load_ema_as_model`.
    """

    def __init__(
        self,
        model: nn.Module,
        loss: nn.Module,
        metrics: dict[str, Metric],
        lightning_optimizer_config: LightningOptimizer,
        target_scaler: StandardScaler | None = None,
        ch_names: list[str] | None = None,
        ema: EMAConfig | None = None,
    ):
        super().__init__()
        self._infer_forward_params(model)
        self.model = model
        self._ch_names = ch_names

        self.ema = ema
        self.ema_model: nn.Module | None = None
        self._ema_steps = 0  # optimizer steps seen
        self._ema_updates = 0  # EMA updates done
        if ema is not None:
            self.ema_model = copy.deepcopy(model).requires_grad_(False)

        self.loss = loss
        self.target_scaler = target_scaler
        self.lightning_optimizer_config = lightning_optimizer_config

        unsplit = [
            name
            for name in metrics
            if (parts := name.partition("/"))[0] not in _SPLITS or not parts[2]
        ]
        if unsplit:
            raise ValueError(
                f"Metric names must start with their split, one of {_SPLITS}, "
                f"then a name (e.g. 'val/acc'), got {unsplit}"
            )
        if ema is not None:  # the EMA model is validated on copies of the val/ metrics
            metrics = metrics | {
                f"val_ema/{name.removeprefix('val/')}": copy.deepcopy(metric)
                for name, metric in metrics.items()
                if name.startswith("val/")
            }
        self.metrics = nn.ModuleDict(metrics)
        self._group_fields = {"subject_id"} | {
            metric.group_by
            for metric in metrics.values()
            if isinstance(metric, _GROUPED_METRICS)
        }

    def _infer_forward_params(self, model: nn.Module) -> None:
        """Check which additional inputs the model's forward method requires."""
        inner_model = model
        has_preprocessor = False
        adapter_needs_positions = False
        if isinstance(model, DownstreamWrapperModel):
            has_preprocessor = model.preprocessor is not None
            adapter_needs_positions = (
                model.channel_adapter is not None and model._adapter_needs_positions
            )
            inner_model = model.wrapped_model
        # PeftModel.forward is a (*args, **kwargs) delegator: unwrap for the real signature
        sig_model = getattr(inner_model, "get_base_model", lambda: inner_model)()
        forward_sig = inspect.signature(sig_model.forward)
        self._input_name = list(forward_sig.parameters.keys())[0]
        self._requires_subject = (
            "subject_ids" in forward_sig.parameters or adapter_needs_positions
        )
        positions = forward_sig.parameters.get("channel_positions")
        self._requires_channel_positions = (
            (positions is not None and positions.default is inspect.Parameter.empty)
            or has_preprocessor
            or adapter_needs_positions
        )
        self._requires_ch_names = "ch_names" in forward_sig.parameters
        self._optional_inputs = [
            name
            for name in (*data.CHANNEL_FEATURES, "sample_times", "channel_positions")
            if name in forward_sig.parameters
        ]
        self._takes_neuro_variants = "neuro_variants" in forward_sig.parameters

    def _forward_inputs(self, batch: Batch) -> dict[str, tp.Any]:
        inputs: dict[str, tp.Any] = {self._input_name: batch.data["neuro"]}
        if self._requires_subject:
            inputs["subject_ids"] = batch.data["subject_id"]
        if self._requires_channel_positions:
            inputs["channel_positions"] = batch.data["channel_positions"]
        if self._requires_ch_names and self._ch_names is not None:
            inputs["ch_names"] = self._ch_names
        for name in self._optional_inputs:
            if name in batch.data:
                inputs[name] = batch.data[name]
        variants = data.batch_neuro_variants(batch.data)
        if self._takes_neuro_variants and variants:
            inputs["neuro_variants"] = variants
        return inputs

    def model_forward(self, batch: Batch, model: nn.Module | None = None) -> torch.Tensor:
        return (self.model if model is None else model)(**self._forward_inputs(batch))

    def _run_step(
        self,
        batch: Batch,
        step_name: str,
        batch_idx: int,
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_true = batch.data["target"]

        if self.target_scaler is not None:
            y_true = self.target_scaler.transform(y_true)
        if y_true.ndim == 3 and y_true.shape[1] == 1:
            y_true = y_true.squeeze(1)

        if isinstance(self.loss, nn.CrossEntropyLoss):
            # Convert back from one-hot to inds
            assert y_true.ndim == 2  # (batch_size, n_classes)
            y_true = y_true.argmax(dim=1)
        elif isinstance(self.loss, nn.BCEWithLogitsLoss):
            y_true = y_true.clamp(max=1.0)

        log_kwargs: dict[str, tp.Any] = {
            "on_step": step_name == "train",
            "on_epoch": True,
            "logger": True,
            "prog_bar": True,
            "batch_size": y_true.shape[0],
            "sync_dist": self.trainer.world_size > 1,
        }

        y_pred = self.model_forward(batch, model=model)

        metric_pred, metric_true = y_pred, y_true
        loss_pred, loss_true = y_pred, y_true
        metric_groups = {field: batch.data[field] for field in self._group_fields}
        if y_pred.ndim == 3 and y_true.ndim == 3:
            # A dense prediction is time-major (B, T, C) -- braindecode's
            # convention -- while an extracted target is channel-major (B, C, T).
            y_true = y_true.transpose(1, 2)
            if y_pred.shape[-1] != y_true.shape[-1]:
                raise ValueError(
                    f"Prediction carries {y_pred.shape[-1]} outputs per frame but "
                    f"its target {y_true.shape[-1]}; the head is sized from the "
                    f"target's channel axis in build_brain_model."
                )
            if y_pred.shape[1] > y_true.shape[1]:
                raise ValueError(
                    f"Prediction spans {y_pred.shape[1]} frames but its target "
                    f"only {y_true.shape[1]}."
                )
            # Models that consume left context emit only the window's valid tail.
            y_true = y_true[:, -y_pred.shape[1] :]
            # NaN marks a frame the study could not label (e.g. unresolved
            # inverse kinematics); it must reach neither the loss nor a metric.
            valid = ~y_true.isnan().any(dim=-1)
            metric_pred = loss_pred = y_pred[valid]
            metric_true = loss_true = y_true[valid]
            # Metric rows are frames, not windows: (B, 1) -> (B, T).
            metric_groups = {
                key: groups.reshape(-1, 1).expand_as(valid)[valid]
                for key, groups in metric_groups.items()
            }
            y_pred = y_pred.masked_fill(~valid.unsqueeze(-1), torch.nan)
            y_pred = y_pred.reshape(y_pred.shape[0], -1)
            y_true = y_true.reshape(y_true.shape[0], -1)

        if isinstance(self.loss, nn.CTCLoss):
            # time-major (B, T, C) log-probs, blank-padded labels and their lengths
            blank = self.loss.blank
            y_true = y_true.long()
            target_lengths = (y_true != blank).sum(dim=-1)
            input_lengths = torch.full(
                (y_true.shape[0],),
                y_pred.shape[1],
                dtype=torch.long,
                device=y_pred.device,
            )
            loss = self.loss(
                y_pred.transpose(0, 1), y_true, input_lengths, target_lengths
            )
        elif loss_true.numel() == 0:
            # Every frame unlabelled: a zero still attached to the graph.
            loss = loss_pred.sum()
        else:
            loss = self.loss(loss_pred, loss_true)

        if isinstance(loss, dict):  # named terms and their "total" (e.g. MultiLoss)
            for k, v in loss.items():
                suffix = "" if k == "total" else f"_{k}"
                self.log(f"{step_name}/loss{suffix}", v, **log_kwargs)
            loss = loss["total"]
        else:
            self.log(f"{step_name}/loss", loss, **log_kwargs)

        if isinstance(self.loss, nn.BCEWithLogitsLoss):
            metric_true = metric_true.int()  # ConfusionMatrix rejects floats
        # Updated here, logged per epoch (a log call moves a Metric's whole state);
        # detached, or list states (AUROC's) keep every step's autograd graph.
        metric_pred = metric_pred.detach()
        for metric_name, metric in self.metrics.items():
            assert isinstance(metric, Metric)
            if metric_name.startswith(f"{step_name}/") and metric_true.numel():
                if isinstance(metric, _GROUPED_METRICS):
                    metric.update(metric_pred, metric_true, metric_groups)
                else:
                    metric.update(metric_pred, metric_true)

        return loss, y_pred, y_true

    def _log_metrics(self, step_name: str) -> None:
        for metric_name, metric in self.metrics.items():
            assert isinstance(metric, Metric)
            if (
                not metric_name.startswith(f"{step_name}/")
                or not metric.update_called
                or "confusion_matrix" in metric_name
            ):
                continue
            if isinstance(metric, _SET_METRICS):
                values = {f"{metric_name}/{k}": v for k, v in metric.compute().items()}
                sync_dist = self.trainer.world_size > 1
                self.log_dict(values, prog_bar=True, sync_dist=sync_dist)
                metric.reset()
            else:
                self.log(metric_name, metric, prog_bar=True)

    def on_train_epoch_end(self) -> None:
        self._log_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")
        self._log_metrics("val_ema")

    def on_test_epoch_end(self) -> None:
        self._log_metrics("test")

    def on_fit_start(self) -> None:
        # trainer.validate leaves inference-tensor states; fit validates under no_grad
        for metric in self.metrics.values():
            assert isinstance(metric, Metric)
            metric.reset()

    def training_step(self, batch: Batch, batch_idx: int):
        loss, _, _ = self._run_step(batch, step_name="train", batch_idx=batch_idx)
        return loss

    def validation_step(self, batch, batch_idx: int):
        _, y_pred, y_true = self._run_step(batch, step_name="val", batch_idx=batch_idx)
        if self._ema_is_trained():
            self._run_step(batch, "val_ema", batch_idx, model=self.ema_model)
        return y_pred, y_true

    def test_step(self, batch, batch_idx: int):
        _, y_pred, y_true = self._run_step(batch, step_name="test", batch_idx=batch_idx)
        return y_pred, y_true

    def _ema_is_trained(self) -> bool:
        # Before the first update (e.g. eval_only, validation before training) the
        # EMA model is a copy of the initial model, so evaluating it is redundant.
        return self.ema_model is not None and self._ema_updates > 0

    def optimizer_step(self, *args, **kwargs) -> None:
        # Called once per optimizer step (not per batch under gradient accumulation).
        super().optimizer_step(*args, **kwargs)
        if self.ema is None or self.ema_model is None:
            return
        self._ema_steps += 1
        if self._ema_steps % self.ema.update_every_n_steps == 0:
            self._ema_updates += 1
            update_ema(
                self.ema_model,
                self.model,
                decay=self.ema.decay_at(self._ema_updates),
                use_buffers=self.ema.use_buffers,
            )

    def load_ema_as_model(self, ckpt_path: str | Path) -> None:
        """Put a checkpoint's EMA weights in ``model``.

        Testing afterwards evaluates the EMA model as the model, so every test
        hook and callback (e.g. full-retrieval metrics) sees the EMA predictions.
        """
        if self.ema_model is None:
            raise RuntimeError("load_ema_as_model needs a BrainModule built with ema")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.load_state_dict(checkpoint["state_dict"])
        self.model.load_state_dict(self.ema_model.state_dict())

    def configure_callbacks(self) -> list[pl.Callback]:
        if (
            isinstance(self.model, DownstreamWrapperModel)
            and self.model.unfreeze_at_epoch is not None
        ):
            return [UnfreezeAtEpoch(self.model)]
        return []

    def configure_optimizers(self):  # type: ignore[override]
        # Get scheduler-specific kwargs
        scheduler_build_kwargs = {}
        if self.lightning_optimizer_config.scheduler is not None:
            name = self.lightning_optimizer_config.scheduler.__class__.__name__
            if name == "OneCycleLR":
                scheduler_build_kwargs = {
                    "total_steps": self.trainer.estimated_stepping_batches
                }
            elif name == "CosineAnnealingLR":
                scheduler_build_kwargs = {
                    "T_max": self.trainer.estimated_stepping_batches
                }
            elif name == "TwoPhaseCosine":
                if not (
                    isinstance(self.model, DownstreamWrapperModel)
                    and self.model.unfreeze_at_epoch is not None
                ):
                    raise ValueError(
                        "TwoPhaseCosine schedules the backbone around its unfreeze: "
                        "set downstream_model_wrapper.unfreeze_at_epoch."
                    )
                total_steps = int(self.trainer.estimated_stepping_batches)
                n_epochs = self.trainer.max_epochs
                assert n_epochs is not None and n_epochs > 0, (
                    "TwoPhaseCosine needs max_epochs"
                )
                unfreeze_step = total_steps * self.model.unfreeze_at_epoch // n_epochs
                scheduler_build_kwargs = {
                    "total_steps": total_steps,
                    "unfreeze_step": unfreeze_step,
                }
            else:
                raise NotImplementedError(f"Scheduler {name} not implemented")

        return self.lightning_optimizer_config.build(
            self.parameters(), **scheduler_build_kwargs
        )
