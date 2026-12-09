# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import copy
import logging
import typing as tp
from collections import defaultdict
from pathlib import Path

import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from exca.cachedict import CacheDict
from lightning.pytorch.callbacks import Callback
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn

from .modules import DownstreamWrapperModel

if tp.TYPE_CHECKING:
    from neuraltrain.utils import StandardScaler

LOGGER = logging.getLogger(__name__)


class ResetPerStream(Callback):
    """Reset the model's state at each new stream, on a fresh model copy in evaluation.

    Streams are identified by the batch field ``stream_by``, e.g.
    ``timeline_id`` (see ``Data.group_fields``). A stream starts at each batch
    whose set of streams differs from the previous batch's, or that opens an
    epoch or evaluation pass. With windows in timeline then time order, each stream's timelines
    contiguous, and one window per batch (batch size 1, no shuffling), this is
    exactly each new stream, seen forward in time. With larger or shuffled
    batches it fires more often, never less: shuffled training batches almost
    always start a new stream.

    At each new stream, the model's optional ``reset_state()`` is called.
    During validation and test, it is called on a fresh copy of the model as it
    was when evaluation began, so nothing the model changes while predicting
    (weights, buffers, attributes) carries over to the next stream. The
    original model is restored when evaluation ends, so training and
    checkpoints never see the copies. A model that carries state across
    training batches must detach it from the autograd graph.
    """

    def __init__(self, stream_by: str) -> None:
        self.stream_by = stream_by
        self.original: nn.Module | None = None
        # stage ("train" or "eval") -> (dataloader_idx, stream ids) of its last batch
        self.previous: dict[str, tuple[int, frozenset[int]]] = {}

    @staticmethod
    def _reset_state(model: nn.Module) -> None:
        reset_state = getattr(model, "reset_state", None)
        if reset_state is not None:
            reset_state()

    def _is_new_stream(
        self, stage: str, batch, batch_idx: int, dataloader_idx: int
    ) -> bool:
        streams = batch.data[self.stream_by].flatten().tolist()
        key = (dataloader_idx, frozenset(streams))
        is_new = batch_idx == 0 or key != self.previous.get(stage)
        self.previous[stage] = key
        return is_new

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._is_new_stream("train", batch, batch_idx, 0):
            self._reset_state(pl_module.model)

    def on_test_start(self, trainer, pl_module):
        self.original = pl_module.model

    def on_validation_start(self, trainer, pl_module):
        self.on_test_start(trainer, pl_module)

    def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if self._is_new_stream("eval", batch, batch_idx, dataloader_idx):
            pl_module.model = copy.deepcopy(self.original)
            self._reset_state(pl_module.model)

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        self.on_test_batch_start(trainer, pl_module, batch, batch_idx, dataloader_idx)

    def on_test_end(self, trainer, pl_module):
        pl_module.model = self.original
        self.original = None

    def on_validation_end(self, trainer, pl_module):
        self.on_test_end(trainer, pl_module)


class UnfreezeAtEpoch(Callback):
    """Keep the pattern-frozen parameters of *model* frozen until its ``unfreeze_at_epoch``.

    The parameters are trainable while the strategy sets up the model, so that
    DDP registers them for gradient synchronization, and frozen from the start
    of fitting.  The optimizer holds them throughout, so they start updating as
    soon as they receive gradients.
    """

    def __init__(self, model: DownstreamWrapperModel) -> None:
        assert model.unfreeze_at_epoch is not None
        self.model = model
        self.epoch = model.unfreeze_at_epoch

    def setup(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str
    ) -> None:
        if stage == "fit":
            self.model.set_pattern_frozen(False)

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.max_epochs is not None and self.epoch >= trainer.max_epochs:
            LOGGER.warning(
                "unfreeze_at_epoch=%d is past max_epochs=%d: the backbone stays "
                "frozen for the whole run.",
                self.epoch,
                trainer.max_epochs,
            )
        self.model.set_pattern_frozen(True)

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.current_epoch != self.epoch:
            return
        self.model.set_pattern_frozen(False)
        n_trainable = sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        LOGGER.info(
            "Epoch %d: unfroze backbone (%d trainable params)", self.epoch, n_trainable
        )


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().cpu()
    # numpy has no bfloat16 (bf16-mixed models, e.g. REVE)
    return (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).numpy()


class WindowPredictionCollector(Callback):
    """Stream raw per-window test predictions and targets to disk.

    For every window in the test set, the ``(y_pred, y_true)`` returned by
    ``test_step`` is written **incrementally** (one chunk per batch) to an
    exca :class:`~exca.cachedict.CacheDict` under ``folder``, alongside light
    per-window metadata (recording ``timeline``, ``batch_idx``,
    ``dataloader_idx`` and, when available, the encoded ``subject_id`` and a
    retrieval ``group`` label). Arrays go through exca's memmap handler (one
    shared binary file, appended per batch) and the metadata table is stored as
    CSV, so peak RAM stays proportional to a single batch rather than the whole
    test set.

    ``y_pred``/``y_true`` keep their native shape (class logits, regression
    vectors, retrieval embeddings, CTC log-probs, ...). The ``group`` is the
    trigger's ``text``, else its ``category`` or ``filepath``; the column is left
    out unless every window has one. Only global rank zero writes; the test loop
    runs there alone, on the full test set.

    Parameters
    ----------
    folder:
        Destination directory for the prediction artifacts. The folder is
        cleared at the start of each test epoch.
    """

    _Y_PRED_PREFIX: tp.ClassVar[str] = "y_pred_"
    _Y_TRUE_PREFIX: tp.ClassVar[str] = "y_true_"
    _METADATA_KEY: tp.ClassVar[str] = "metadata"

    def __init__(self, folder: Path | str) -> None:
        self._folder = Path(folder)
        self._reset()

    def _reset(self) -> None:
        self._cache: CacheDict | None = None
        self._writer: tp.Any = None
        self._n_chunks = 0
        self._metadata: dict[str, list[tp.Any]] = defaultdict(list)
        self._has_subject = True
        self._has_group = True

    @staticmethod
    def _segment_group(segment: tp.Any) -> tp.Any:
        """Best-effort retrieval ``group`` label for a window's segment."""
        trigger = getattr(segment, "trigger", None)
        if trigger is None:
            return None
        for attr in ("text", "category", "filepath"):
            if hasattr(trigger, attr):
                return getattr(trigger, attr)
        return None

    def on_test_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self._reset()
        if not trainer.is_global_zero:
            return
        self._cache = CacheDict(folder=self._folder)
        self._cache.clear()  # avoid CacheDict's no-overwrite error on re-runs
        self._writer = self._cache.write()
        self._writer.__enter__()

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ) -> None:
        if self._cache is None:
            return  # non-zero rank: nothing to persist

        y_pred, y_true = outputs
        chunk = f"{self._n_chunks:08d}"
        self._cache[f"{self._Y_PRED_PREFIX}{chunk}"] = _to_numpy(y_pred)
        self._cache[f"{self._Y_TRUE_PREFIX}{chunk}"] = _to_numpy(y_true)
        self._n_chunks += 1

        n_windows = len(batch.segments)
        self._metadata["timeline"].extend(seg.timeline for seg in batch.segments)
        self._metadata["batch_idx"].extend([batch_idx] * n_windows)
        self._metadata["dataloader_idx"].extend([dataloader_idx] * n_windows)

        subject = batch.data.get("subject_id")
        if subject is None:
            self._has_subject = False
        else:
            self._metadata["subject_id"].extend(
                subject.detach().cpu().reshape(-1).tolist()
            )

        groups = [self._segment_group(seg) for seg in batch.segments]
        if any(g is None for g in groups):
            self._has_group = False
        else:
            self._metadata["group"].extend(groups)

    def on_test_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if self._cache is None:
            return
        try:
            if self._n_chunks:
                n_windows = len(self._metadata["timeline"])
                columns = ["timeline", "batch_idx", "dataloader_idx"]
                if self._has_subject and len(self._metadata["subject_id"]) == n_windows:
                    columns.append("subject_id")
                if self._has_group and len(self._metadata["group"]) == n_windows:
                    columns.append("group")
                self._cache[self._METADATA_KEY] = pd.DataFrame(
                    {col: self._metadata[col] for col in columns}
                )
        finally:
            self._writer.__exit__(None, None, None)
            self._writer = None


def plot_confusion_matrix(cm: np.ndarray, labels: list[str] | None) -> Figure:
    """Figure of a ``(n_classes, n_classes)`` multiclass confusion matrix, or of the
    ``(n_labels, 2, 2)`` matrices of a multilabel task on one color scale.

    ``labels`` names the classes, or the labels; numeric indices when None.
    """
    sns.set_theme(context="paper", style="white")
    cm = np.asarray(cm)
    if not (cm.ndim == 3 and cm.shape[1:] == (2, 2)):
        fig, ax = plt.subplots(figsize=(8, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, cmap="viridis", xticks_rotation=45)
        ax.set_title("Confusion Matrix")
        fig.tight_layout()
        return fig

    n_labels = cm.shape[0]
    n_cols = int(np.ceil(np.sqrt(n_labels)))
    n_rows = int(np.ceil(n_labels / n_cols))
    fig, grid = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 4 * n_rows),
        constrained_layout=True,
        squeeze=False,
    )
    axes = grid.flatten()
    displays = []
    for i in range(n_labels):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm[i], display_labels=["0", "1"])
        disp.plot(
            ax=axes[i],
            cmap="viridis",
            colorbar=False,
            im_kw={"vmin": cm.min(), "vmax": cm.max()},
            xticks_rotation=45,
        )
        axes[i].set_title(labels[i] if labels is not None else f"Label {i}")
        displays.append(disp)
    for ax in axes[n_labels:]:
        ax.set_visible(False)
    fig.colorbar(displays[0].im_, ax=list(axes[:n_labels]), label="Count")
    return fig


class PlotConfusionMatrix(Callback):
    """Log the validation and test confusion matrices of a classification task to W&B."""

    def __init__(self, labels: list[str] | None = None):
        self.labels = labels

    def _plot_and_log(
        self,
        step_name: tp.Literal["val", "test"],
        trainer,
        pl_module,
    ):
        if isinstance(trainer.logger, pl.loggers.wandb.WandbLogger):
            import wandb

            metric_name = step_name + "/confusion_matrix"
            metric = getattr(pl_module.metrics, metric_name, None)
            if metric is not None:
                # on every rank: compute() gathers the matrix across DDP processes
                cm = metric.compute().detach().cpu().numpy()
                metric.reset()
                if not trainer.is_global_zero:
                    return
                cm_fig = plot_confusion_matrix(cm, labels=self.labels)
                try:
                    wandb.log({metric_name: wandb.Image(cm_fig)})
                except wandb.errors.Error as e:
                    LOGGER.warning("Failed to log confusion matrix to W&B: %s", e)
                plt.close("all")

    def on_validation_epoch_end(self, trainer, pl_module):
        self._plot_and_log("val", trainer, pl_module)

    def on_test_epoch_end(self, trainer, pl_module):
        self._plot_and_log("test", trainer, pl_module)


class PlotRegressionVectors(Callback):
    """Visualize predictions vs ground truth for multi-dimensional regression tasks.

    This callback samples examples from the test set and creates visualizations
    showing the predicted and ground truth vectors overlaid for comparison.
    Each sample is shown in a separate subplot with dimension index on x-axis
    and magnitude on y-axis.

    Parameters
    ----------
    num_samples : int, default=10
        Number of samples to visualize from the test set.
    """

    def __init__(self, num_samples: int = 10):
        self.num_samples = num_samples
        self.samples_collected: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.sample_indices: set[int] | None = None

    def on_test_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Initialize sample collection at the start of testing."""
        self.samples_collected = []
        self.sample_indices = None

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        """Collect samples uniformly across the test set."""
        if len(self.samples_collected) >= self.num_samples:
            return

        y_pred, y_true = outputs

        # On first batch, calculate which batch indices to sample from
        if self.sample_indices is None and trainer.num_test_batches[dataloader_idx] > 0:
            total_batches = trainer.num_test_batches[dataloader_idx]
            # Calculate evenly spaced indices to collect exactly num_samples
            self.sample_indices = {
                int(i * total_batches / self.num_samples) for i in range(self.num_samples)
            }

        # Collect samples at predetermined indices
        if self.sample_indices is not None and batch_idx in self.sample_indices:
            # Take the first sample from the batch
            if len(self.samples_collected) < self.num_samples:
                self.samples_collected.append(
                    (y_pred[0].detach().cpu(), y_true[0].detach().cpu())
                )

    def on_test_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Generate and log visualization at the end of testing."""
        if not trainer.is_global_zero:
            return

        if len(self.samples_collected) == 0:
            LOGGER.warning("No samples collected for regression vector visualization")
            return

        # Only log to wandb
        if not isinstance(trainer.logger, pl.loggers.wandb.WandbLogger):
            return

        import wandb

        try:
            fig = self._create_figure()
            wandb.log({"test/regression_vectors": wandb.Image(fig)})
            plt.close(fig)
        except Exception as e:
            LOGGER.error(f"Failed to create regression vector visualization: {e}")
            plt.close("all")

    def _create_figure(self) -> Figure:
        """Create the visualization figure with subplots for each sample."""
        n_samples = len(self.samples_collected)
        n_cols = min(2, n_samples)
        n_rows = int(np.ceil(n_samples / n_cols))
        fig, grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(6 * n_cols, 4 * n_rows),
            constrained_layout=True,
            squeeze=False,
        )
        axes = grid.flatten()
        for idx, (y_pred, y_true) in enumerate(self.samples_collected):
            ax = axes[idx]
            y_true_np = y_true.numpy().flatten()
            dimensions = np.arange(len(y_true_np))
            ax.plot(
                dimensions,
                y_true_np,
                label="Ground Truth",
                color="tab:blue",
                linewidth=1.5,
            )
            ax.plot(
                dimensions,
                y_pred.numpy().flatten(),
                label="Prediction",
                color="tab:orange",
                linewidth=1.5,
                alpha=0.8,
            )
            ax.set_xlabel("Dimension")
            ax.set_ylabel("Magnitude")
            ax.set_title(f"Sample {idx + 1}")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.3)
        for ax in axes[n_samples:]:
            ax.set_visible(False)
        return fig


class PlotRegressionScatter(Callback):
    """Scatter plot of predicted vs ground truth for 1D regression tasks.

    Accumulates all test predictions, then produces a scatter plot with an
    identity line, a linear fit, and annotations for slope, intercept,
    Pearson r, and R^2.  If the ``pl_module`` has a fitted ``target_scaler``,
    predictions and targets are inverse-transformed back to original units
    before plotting.

    The figure is logged to W&B under ``"test/regression_scatter"``.
    """

    def __init__(self):
        self.y_preds: list[torch.Tensor] = []
        self.y_trues: list[torch.Tensor] = []

    def on_test_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        self.y_preds = []
        self.y_trues = []

    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        y_pred, y_true = outputs
        self.y_preds.append(y_pred.detach().cpu())
        self.y_trues.append(y_true.detach().cpu())

    def on_test_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if not trainer.is_global_zero:
            return

        if len(self.y_preds) == 0:
            LOGGER.warning("No samples collected for regression scatter visualization")
            return

        if not isinstance(trainer.logger, pl.loggers.wandb.WandbLogger):
            return

        import wandb

        y_pred = torch.cat(self.y_preds).squeeze()
        y_true = torch.cat(self.y_trues).squeeze()

        target_scaler = getattr(pl_module, "target_scaler", None)
        if target_scaler is not None and target_scaler._mean is not None:
            y_pred = self._inverse_transform(y_pred, target_scaler)
            y_true = self._inverse_transform(y_true, target_scaler)

        try:
            fig = self._create_figure(y_true.numpy().flatten(), y_pred.numpy().flatten())
            wandb.log({"test/regression_scatter": wandb.Image(fig)})
            plt.close(fig)
        except Exception as e:
            LOGGER.error(f"Failed to create regression scatter visualization: {e}")
            plt.close("all")

    @staticmethod
    def _inverse_transform(
        x: torch.Tensor, target_scaler: "StandardScaler"
    ) -> torch.Tensor:
        """Reverse a StandardScaler transform: x_orig = x * scale + mean."""
        assert target_scaler._mean is not None and target_scaler._scale is not None
        mean = target_scaler._mean.cpu()
        scale = target_scaler._scale.cpu()
        return x * scale + mean

    @staticmethod
    def _create_figure(y_true: np.ndarray, y_pred: np.ndarray) -> Figure:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=150, constrained_layout=True)

        ax.scatter(y_true, y_pred, s=8, alpha=0.4, edgecolors="none")

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        margin = 0.05 * (hi - lo) if hi > lo else 1.0
        ax.plot(
            [lo - margin, hi + margin],
            [lo - margin, hi + margin],
            ls="--",
            color="0.5",
            lw=1,
            label="Identity",
        )

        slope, intercept = np.polyfit(y_true, y_pred, 1)
        fit_x = np.array([lo - margin, hi + margin])
        ax.plot(fit_x, slope * fit_x + intercept, color="tab:red", lw=1.5, label="Fit")

        r = np.corrcoef(y_true, y_pred)[0, 1]
        r2 = r**2
        textstr = (
            f"slope = {slope:.3f}\n"
            f"intercept = {intercept:.3f}\n"
            f"r = {r:.3f}\n"
            f"R² = {r2:.3f}"
        )
        ax.text(
            0.05,
            0.95,
            textstr,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Ground Truth")
        ax.set_ylabel("Prediction")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

        return fig
