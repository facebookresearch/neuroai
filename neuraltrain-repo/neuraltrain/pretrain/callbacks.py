# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Lightning callbacks for masked-reconstruction training: W&B monitors and
:class:`StimulusDropout`.

Each callback is a :class:`CallbackConfig` (a discriminated union keyed on
``name``, same idiom as masking / optim); its :meth:`~CallbackConfig.build`
returns a plain :class:`lightning.pytorch.Callback`. Configs list only the
callbacks they want (``PretrainingExperiment.callbacks``), so no callback-specific field
leaks into the generic experiment config. All monitors self-skip when there is no
W&B logger (e.g. the offline smoke test), logging nothing rather than failing.

The reconstruction monitor re-runs a single fixed *probe* batch (the first,
non-shuffled validation batch) through the model with a deterministic mask, so the
same segment is shown improving over training. It reuses the model's output
contract (``outputs[modality][mask_label] = {pred, target, mask, kind}``) and the
fact that a continuous target patch-grid ``(B, C, n_time_patches, patch)``
un-patchifies to signal space ``(B, C, T)`` by a plain reshape (the patch hidden
dim holds consecutive time samples).
"""

import logging
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pydantic
import torch
from exca import helpers
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities import rank_zero_only

from .named import BATCH, HIDDEN
from .pl_module import PretrainingModule
from .tokenizer import channel_position_dims, position_extractor_key

LOGGER = logging.getLogger(__name__)
# Mirror ``main.py``: the package attaches an INFO StreamHandler per module (root
# stays at WARNING), so without our own handler the probe's headline decode/encode
# max_r would propagate to a handler-less root and never reach the run log (only
# W&B). Attach the same handler/format so the number is visible in plain logs too.
_handler = logging.StreamHandler()
_handler.setFormatter(
    logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S")
)
if not LOGGER.handlers:
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)


class CallbackConfig(helpers.DiscriminatedModel, discriminator_key="name"):
    """Config of an opt-in training callback; ``build`` yields the callback."""

    def build(self, experiment: tp.Any = None) -> Callback:
        raise NotImplementedError


class EpochCheckpoint(CallbackConfig):
    """A checkpoint every ``every_n_epochs`` epochs, in the run's ``folder`` subfolder:
    the model weights, or with ``weights_only=False`` everything a run resumes from
    (optimizer, scheduler and loop states)."""

    folder: str = "epochs"
    every_n_epochs: int = pydantic.Field(default=1, ge=1)
    weights_only: bool = True

    def build(self, experiment: tp.Any = None) -> Callback:
        return ModelCheckpoint(
            dirpath=Path(experiment.infra.folder) / self.folder,
            filename="epoch={epoch:03d}",
            auto_insert_metric_name=False,
            every_n_epochs=self.every_n_epochs,
            save_top_k=-1,
            save_weights_only=self.weights_only,
        )


#: event types identifying a stimulus by file (texts are redundant with their audio)
STIMULUS_TYPES = ("Audio", "Video", "Image")


def stimulus_keep(
    events: pd.DataFrame, max_repeats: float, group_by: str = "study"
) -> pd.Series:
    """Probability that a window of each group keeps its stimulus target,
    ``min(1, max_repeats / repeats)``, ``repeats`` being how often the group's events
    present each unique stimulus (``Audio`` / ``Video`` / ``Image`` file and offset)."""
    stim = events.loc[events.type.isin(STIMULUS_TYPES)]
    key = stim.type.astype(str)
    for column in ("filepath", "offset"):
        if column in stim:
            key = key + "|" + stim[column].astype(str).fillna("")
    presented = stim.groupby(group_by).duration.sum()
    unique = stim.assign(_key=key).drop_duplicates([group_by, "_key"])
    repeats = presented / unique.groupby(group_by).duration.sum()
    keep = (max_repeats / repeats).clip(upper=1.0)
    table = pd.DataFrame({"repeats": repeats.round(1), "keep": keep.round(3)})
    LOGGER.info("Stimulus targets kept per %s:\n%s", group_by, table.sort_values("keep"))
    return keep


class StimulusDropout(CallbackConfig):
    """Train windows keep their stimulus target with probability
    :func:`stimulus_keep`, redrawn at every step; their neural data is always kept."""

    max_repeats: float = pydantic.Field(gt=0)
    modalities: tuple[str, ...] = ("stim",)
    group_by: str = "study"

    def build(self, experiment: tp.Any = None) -> Callback:
        events = experiment.data.get_events()
        keep = stimulus_keep(events, self.max_repeats, self.group_by)
        return _StimulusDropout(keep.to_dict(), self.modalities, self.group_by)


class _StimulusDropout(Callback):
    """Zeroes the ``modalities`` of each train window with probability
    ``1 - keep[group]`` (zeroed tokens are invalid, so they add no loss term)."""

    def __init__(
        self, keep: dict[tp.Any, float], modalities: tp.Sequence[str], group_by: str
    ) -> None:
        self.keep = keep
        self.modalities = modalities
        self.group_by = group_by

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: tp.Any, batch_idx: int
    ) -> None:
        groups = [s.trigger.to_dict().get(self.group_by) for s in batch.segments]
        drop = torch.rand(len(groups)) >= torch.tensor(
            [self.keep.get(g, 1.0) for g in groups]
        )
        rows = drop.nonzero().squeeze(1)
        for modality in self.modalities:
            if modality in batch.data:
                data = batch.data[modality]
                data.index_fill_(0, rows.to(data.device, non_blocking=True), 0)


class ReconstructionMonitor(CallbackConfig):
    """Fixed-probe ground-truth-vs-reconstruction diagnostics.

    From one deterministic forward it emits any of: a per-channel time-series
    overlay (masked patches shaded), an MNE Welch PSD (ground truth vs
    reconstruction), a per-channel Pearson plot (channel vs r), and a per-channel
    error scalp topomap. Applies to a continuous
    modality whose ``target`` is a ``(B, C, n_time_patches, patch)`` grid; other
    modalities (e.g. single-position fMRI parcels) are skipped.

    Parameters
    ----------
    modality : str | None
        Preferred modality to probe; falls back to the first continuous one.
    target : str
        The modality's target drawn (its tokenizer's ``targets``), a reconstruction.
    n_channels : int
        Number of channels drawn in the overlay figure.
    every_n_epochs : int
        Log cadence, in validation epochs.
    """

    modality: str | None = "neuro"
    target: str = "patch"
    n_channels: int = 16
    seed: int = 0
    every_n_epochs: int = 1
    overlay: bool = True
    psd: bool = True
    channel_pearson: bool = True
    topomap: bool = False

    def build(self, experiment: tp.Any = None) -> Callback:
        return _ReconstructionMonitor(self)


class TrainMaskingMonitor(CallbackConfig):
    """Masking sanity check: show a random *training* example and its mask.

    On a cadence of training steps, it re-runs the current training batch through
    the model with the configured ``train_masking`` (fresh, un-seeded, so the
    masked pattern differs from step to step) and logs, for one randomly picked
    example, an all-channel EEG image next to the same image with the masked
    time-patches highlighted in red and padding "no channel" rows (ignored by the
    loss) in blue. This makes it easy to eyeball that masking hides what it is
    supposed to hide, and which channels are padding.

    Applies to a continuous modality with a target, patched into a
    ``(B, C, n_time_patches, patch)`` grid (e.g. per-channel EEG time patches);
    other modalities are skipped.

    Parameters
    ----------
    modality : str | None
        Modality to visualize; falls back to the first continuous one.
    every_n_steps : int
        Log cadence, in training (optimizer) steps.
    max_channels : int | None
        Cap on the number of channels drawn; ``None`` shows every channel.
    seed : int | None
        When set, always show this (deterministic) example index; ``None`` picks
        a fresh random example each time so the view varies across iterations.
    """

    modality: str | None = "neuro"
    every_n_steps: int = 100
    max_channels: int | None = None
    seed: int | None = None

    def build(self, experiment: tp.Any = None) -> Callback:
        return _TrainMaskingMonitor(self)


class GradNorm(CallbackConfig):
    """Log the global L2 gradient norm before each optimizer step."""

    every_n_steps: int = 50

    def build(self, experiment: tp.Any = None) -> Callback:
        return _GradNorm(self.every_n_steps)


class StepCheckpoint(CallbackConfig):
    """Overwrite ``last.ckpt`` every ``every_n_steps`` optimizer steps, next to the
    epoch-end checkpoints, so that a run with long epochs (a full pass over
    the iEEG corpus's 233 studies is ~3 h on 4 nodes) resumes mid-epoch after a node failure."""

    every_n_steps: int = pydantic.Field(5000, gt=0)

    def build(self, experiment: tp.Any = None) -> Callback:
        from lightning.pytorch.callbacks import ModelCheckpoint

        return ModelCheckpoint(
            dirpath=experiment.infra.folder,
            save_last=True,
            save_top_k=0,
            every_n_train_steps=self.every_n_steps,
            enable_version_counter=False,  # always last.ckpt (auto-resume), never last-v1.ckpt
        )


class LinearProbeMonitor(CallbackConfig):
    """Cross-validated ridge probe between a neuro and a stimulus modality.

    Ports JADE's headline evaluation (``jade/callbacks/linear_probe.py``): it reads
    the *frozen* encoder representation of the neuro tokens
    (:meth:`PretrainedModule.encode`) with every other modality withheld from the
    input, as JADE masks the stimulus, so the tokens cannot have attended to their
    own target. It channel-averages them to one vector per token-time bin, and
    fits an out-of-fold ridge (``StandardScaler`` + ``RidgeCV``, scored by the mean
    Pearson r over dimensions, as JADE does) in both directions:

    - **decode** (brain -> stimulus): predict the stimulus embedding from the neuro
      representation. Logged as ``probe/<stim_modality>_max_r`` (best token-time
      bin, JADE's headline number) and ``probe/<stim_modality>_mean_r`` (mean).
    - **encode** (stimulus -> brain): the reverse regression, logged as
      ``probe/<neuro_modality>_max_r`` / ``probe/<neuro_modality>_mean_r``.

    Scored per token-time bin with a shuffled ``KFold`` (JADE's "layer x time"
    heatmap collapsed to a single encoder layer here; multi-layer hooking is left
    as a follow-up). Runs on validation and, when a test loader is present, on the
    final test evaluation (keys prefixed ``test_probe/``). Scalars are logged to
    W&B when available and always emitted to the run log, so the number is visible
    even in the offline smoke.

    ``stim_modality`` may list several modalities: they are all probed from one
    encoding of each batch, and the encode keys become
    ``probe/<neuro_modality>_<stim_modality>_max_r`` / ``..._mean_r``. Each modality
    keeps only the windows where its target is not all zeros (the ``allow_missing``
    default of a window without its stimulus, as in ``Tokenizer.token_validity``),
    up to ``max_windows`` of its own: batches holding windows that a modality still
    needs are encoded, up to ``max_batches`` per epoch.

    Notes
    -----
    The probe pools the neuro tokens over valid channels, so it does not depend on
    the neuro tokenizer's channel layout. The stimulus target is the *raw* feature
    stream (mean over any layer axis), time-resampled onto the neuro token-time
    grid -- i.e. the model's own reconstruction head is bypassed, matching JADE.
    """

    neuro_modality: str = "neuro"
    stim_modality: str | list[str] = "image"
    every_n_epochs: int = 1
    n_splits: int = 5
    max_windows: int = 1024
    max_batches: int = 64
    alphas: list[float] = [10.0, 100.0, 1000.0, 10000.0]
    seed: int = 0

    def build(self, experiment: tp.Any = None) -> Callback:
        return _LinearProbeMonitor(self)


def _wandb_run(trainer: Trainer) -> tp.Any | None:
    """Return the underlying W&B run, or ``None`` when there is no W&B logger."""
    logger = getattr(trainer, "logger", None)
    experiment = getattr(logger, "experiment", None)
    # A real W&B run exposes ``.log``; guard against dummy/other loggers.
    if experiment is not None and hasattr(experiment, "log"):
        return experiment
    return None


def _probe_provenance(batch: tp.Any, split: str, index: int = 0) -> str:
    """One-line data provenance for the probe (batch element ``index``).

    Pulls subject / session / run / timeline from the segment's trigger event
    (``batch.segments`` survives the device move; ``batch.data`` carries no such
    metadata for this config), prefixed with the split the probe came from.
    Degrades to just the split when no segment metadata is available.
    """
    parts = [f"split={split}"]
    segments = getattr(batch, "segments", None)
    trigger = getattr(segments[index], "trigger", None) if segments else None
    to_dict = getattr(trigger, "to_dict", None)
    info = to_dict() if callable(to_dict) else {}
    for key in ("subject", "session", "run", "timeline"):
        value = info.get(key)
        if value is not None and str(value) != "nan":
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _spatial_position_key(model: tp.Any, modality: str) -> str | None:
    """Return the configured source-position batch key for a modality."""
    tokenizer = model.config.tokenizers[modality]
    dims = channel_position_dims(tokenizer.patchifiers)
    if len(dims) > 1:
        raise ValueError(
            f"monitoring supports one ChannelPositions dimension, got {dims}"
        )
    return position_extractor_key(modality, dims[0]) if dims else None


def _channel_validity(
    batch: tp.Any,
    position_key: str | None,
    idx: int,
    n_channels: int,
) -> np.ndarray:
    """Per-channel validity ``(C,)`` for batch element ``idx`` (``True`` = real).

    A channel is padding ("no channel") when every source-position coordinate
    equals the extractor's invalid sentinel.
    Defaults to all-valid when no channel positions are available.
    """
    data = batch.data if hasattr(batch, "data") else batch
    pos = (
        data.get(position_key)
        if position_key is not None and hasattr(data, "get")
        else None
    )
    if pos is None:
        return np.ones(n_channels, dtype=bool)
    row = pos[idx].detach().float().cpu().numpy()  # (C, n_spatial_dims)
    if row.shape[0] != n_channels:
        # A pre-patch ChannelMerger replaced physical sensors with virtual
        # channels, all of which are valid by construction.
        return np.ones(n_channels, dtype=bool)
    return _valid_from_positions(row)


def _valid_from_positions(positions: np.ndarray) -> np.ndarray:
    """Per-channel validity ``(C,)`` from a ``(C, n_spatial_dims)`` position array.

    A channel is padding ("no channel") when every coordinate equals the
    extractor's invalid sentinel (see ``PretrainedModule._channel_validity``).
    """
    from neuralset.extractors import ChannelPositions

    return ~(positions == ChannelPositions.INVALID_VALUE).all(axis=-1)


def _first_continuous_modality(model: tp.Any, preferred: str | None) -> str | None:
    if preferred is not None and preferred in model.feature_specs:
        return preferred
    for name, spec in model.feature_specs.items():
        if spec.kind == "continuous" and name in model.tokenizers:
            return name
    return None


class _ReconstructionMonitor(Callback):
    def __init__(self, cfg: ReconstructionMonitor) -> None:
        super().__init__()
        self.cfg = cfg
        self.every_n_epochs = max(1, cfg.every_n_epochs)

    @torch.no_grad()
    def _probe(
        self, pl_module: LightningModule, batch: tp.Any, modality: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int] | None:
        """Return ``(gt, recon, mask, positions, index)`` for the probe, un-patchified.

        The probe is the first batch element with masked positions of ``modality``
        (in a joint MEG + EEG batch, a window of the other device has none), and
        ``None`` when there is no such element. Shapes: ``gt``/``recon`` are
        ``(C, T)``, ``mask`` is ``(C, n_time_patches)`` and ``positions`` is
        ``(C, n_features)`` for the channels that were kept by spatial patch
        selection (``None`` without channel positions).
        """
        model: tp.Any = pl_module.model
        was_training = model.training
        model.eval()
        # Deterministic mask so the shaded regions are stable across epochs. Fork
        # only CUDA generators (the CPU generator is always forked); passing a CPU
        # device to ``fork_rng`` would try to read a non-existent CUDA state.
        device = pl_module.device
        fork_devices = [device] if getattr(device, "type", "cpu") == "cuda" else []
        try:
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(self.cfg.seed)
                outputs = model(batch, masking=model.config.validation_masking)
                # Eval-mode patch selection is deterministic, so patchifying again
                # yields the positions of exactly the reconstructed channels.
                dims = channel_position_dims(
                    model.config.tokenizers[modality].patchifiers
                )
                positions = None
                if dims:
                    data = batch.data if hasattr(batch, "data") else batch
                    patches = model.tokenizers[modality].patchify(data, subsample=True)
                    positions = patches.dim_positions[dims[0]]
        finally:
            if was_training:
                model.train()

        out = next(iter(outputs[modality].values())).get(self.cfg.target)
        if out is None:
            return None
        pred, target, mask = out["pred"], out["target"], out["mask"]
        carriers = mask.flatten(1).any(1).nonzero()
        if not len(carriers):
            return None
        index = int(carriers[0])
        if positions is not None:
            positions = positions[index].float().cpu().numpy()
        pred = model.tokenizers[modality].targets[self.cfg.target].decode(pred)
        if target.ndim != 4:
            raise ValueError(
                f"reconstruction monitor expects (B, C, Tp, patch) targets for "
                f"modality {modality!r}, got shape {tuple(target.shape)}"
            )
        recon = target.clone()
        recon[mask] = pred.to(recon.dtype)
        _, c, n_tp, patch = target.shape
        gt = target[index].reshape(c, n_tp * patch).float().cpu().numpy()
        rc = recon[index].reshape(c, n_tp * patch).float().cpu().numpy()
        mk = mask[index].bool().cpu().numpy()  # (C, n_tp)
        if positions is not None and positions.shape[0] != c:
            positions = None
        return gt, rc, mk, positions, index

    def _fig_overlay(
        self,
        plt: tp.Any,
        gt: np.ndarray,
        recon: np.ndarray,
        mask: np.ndarray,
        fs: float,
        provenance: str,
    ) -> tp.Any:
        n = min(self.cfg.n_channels, gt.shape[0])
        # Spread over the montage: neighboring channels are often co-located
        # sensors (e.g. Neuromag grad/grad/mag triplets) and nearly identical.
        channels = np.unique(np.linspace(0, gt.shape[0] - 1, n).round().astype(int))
        patch = gt.shape[1] // mask.shape[1]
        # Full window duration and per-patch duration, surfaced so the reader can
        # see the x-axis spans the whole segment while masks shade single patches.
        window_s = gt.shape[1] / fs
        patch_ms = 1e3 * patch / fs
        t = np.arange(gt.shape[1]) / fs
        fig, axes = plt.subplots(
            len(channels), 1, figsize=(10, 1.5 * len(channels)), sharex=True
        )
        axes = np.atleast_1d(axes)
        for ax, ci in zip(axes, channels):
            ax.plot(t, gt[ci], color="k", lw=0.8, label="ground truth")
            ax.plot(t, recon[ci], color="red", lw=0.8, alpha=0.9, label="reconstruction")
            for tp_idx in np.where(mask[ci])[0]:
                ax.axvspan(
                    tp_idx * patch / fs, (tp_idx + 1) * patch / fs, color="C0", alpha=0.12
                )
            ax.set_ylabel(f"ch{ci}", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.set_xlim(0.0, window_s)
        axes[0].legend(loc="upper right", fontsize=7, ncol=2)
        axes[-1].set_xlabel("time (s)")
        fig.suptitle(
            f"EEG reconstruction ({window_s:.1f} s window, {patch_ms:.0f} ms patches; "
            f"shaded = masked); amplitude in \u03c3\n{provenance}",
            fontsize=9,
        )
        fig.tight_layout()
        return fig

    def _fig_psd(
        self,
        plt: tp.Any,
        gt: np.ndarray,
        recon: np.ndarray,
        fs: float,
        positions: np.ndarray | None = None,
    ) -> tp.Any:
        # Wrap the un-patchified probe as an EEG Raw so we get MNE's native
        # per-channel Welch PSD rendering, ground truth and reconstruction side by
        # side.
        mne.set_log_level("WARNING")
        n_channels = gt.shape[0]
        ch_names = [f"ch{ci}" for ci in range(n_channels)]
        info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types="eeg")

        # MNE's standard spatial color mapping (each trace colored by its 2D
        # sensor position) needs channel locations. Build a montage from the
        # batch's channel layout, dropping padding/"no channel" rows; fall back to
        # plain black traces when no positions are available.
        picks: np.ndarray | None = None
        spatial = False
        if positions is not None:
            valid = _valid_from_positions(positions)
            if valid.any():
                xy = positions[:, :2].astype(np.float64)
                centred = xy[valid] - xy[valid].mean(axis=0)
                scale = float(np.abs(centred).max()) or 1.0
                # Rescale the layout to head-sized meters so the sphere fit is stable.
                xy_m = (xy - xy[valid].mean(axis=0)) / scale * 0.095
                ch_pos = {
                    ch_names[ci]: np.array([xy_m[ci, 0], xy_m[ci, 1], 0.0])
                    for ci in range(n_channels)
                    if valid[ci]
                }
                montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
                info.set_montage(montage, on_missing="ignore")
                picks = np.flatnonzero(valid)
                spatial = True

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)
        for ax, signal, title in (
            (axes[0], gt, "ground truth"),
            (axes[1], recon, "reconstruction"),
        ):
            raw = mne.io.RawArray(signal.astype(np.float64), info, verbose="ERROR")
            # The spectrum only holds ``picks``, so plot all of its channels.
            raw.compute_psd(fmax=fs / 2.0, picks=picks, verbose="ERROR").plot(
                axes=ax, show=False, spatial_colors=spatial
            )
            ax.set_title(f"Welch PSD: {title}")
        fig.tight_layout()
        return fig

    def _fig_channel_pearson(
        self, plt: tp.Any, gt: np.ndarray, recon: np.ndarray, mask: np.ndarray
    ) -> tp.Any:
        """Per-channel Pearson r (x = channel, y = r) over masked samples only.

        Only the reconstructed (masked) time samples carry signal about
        reconstruction quality -- the unmasked ones are copied verbatim from the
        ground truth -- so the correlation is computed over masked samples per
        channel. Channels with no masked samples (e.g. zero-padded "no channel"
        rows, never masked) yield NaN and are dropped.
        """
        patch = gt.shape[1] // mask.shape[1]
        masked_ct = np.repeat(mask, patch, axis=1)  # (C, n_tp) -> (C, T)
        n_channels = gt.shape[0]
        r = np.full(n_channels, np.nan, dtype=float)
        for ci in range(n_channels):
            sel = masked_ct[ci]
            if sel.sum() < 2:
                continue
            g, rc = gt[ci, sel], recon[ci, sel]
            gz, rz = g - g.mean(), rc - rc.mean()
            denom = np.sqrt((gz**2).sum() * (rz**2).sum())
            if denom > 0:
                r[ci] = float((gz * rz).sum() / denom)
        channels = np.arange(n_channels)
        finite = np.isfinite(r)
        fig, ax = plt.subplots(figsize=(max(6, 0.12 * n_channels), 4))
        if finite.any():
            ax.stem(channels[finite], r[finite], basefmt=" ")
            mean_r = float(np.nanmean(r))
            ax.axhline(mean_r, color="k", ls="--", label=f"mean={mean_r:.3f}")
            ax.legend(fontsize=8)
        ax.set_xlabel("channel")
        ax.set_ylabel("Pearson r (masked samples)")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title("Per-channel reconstruction correlation")
        fig.tight_layout()
        return fig

    def _fig_topomap(
        self, plt: tp.Any, gt: np.ndarray, recon: np.ndarray, positions: np.ndarray
    ) -> tp.Any:
        err = np.mean((gt - recon) ** 2, axis=1)  # (C,)
        xy = positions[:, :2]
        fig, ax = plt.subplots(figsize=(5, 4))
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=err, cmap="viridis", s=120)
        ax.set_aspect("equal")
        ax.set_title("Per-channel reconstruction MSE")
        ax.axis("off")
        fig.colorbar(sc, ax=ax, shrink=0.8, label="MSE")
        fig.tight_layout()
        return fig

    @rank_zero_only
    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: tp.Any,
        batch: tp.Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if batch_idx != 0 or trainer.sanity_checking:
            return
        if trainer.current_epoch % self.every_n_epochs != 0:
            return
        run = _wandb_run(trainer)
        if run is None:
            return
        assert isinstance(pl_module, PretrainingModule)
        modality = _first_continuous_modality(pl_module.model, self.cfg.modality)
        if modality is None:
            return

        # matplotlib / wandb are heavy and only needed when a figure actually fires.
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import wandb

        probe = self._probe(pl_module, batch, modality)
        if probe is None:
            return
        gt, recon, mask, positions, index = probe
        spec = pl_module.model.feature_specs[modality]
        fs = float(spec.frequency) if spec.frequency else 1.0

        provenance = _probe_provenance(batch, split="val", index=index)

        images: dict[str, tp.Any] = {}
        figs: list[tp.Any] = []
        if self.cfg.overlay:
            fig = self._fig_overlay(plt, gt, recon, mask, fs, provenance)
            images["recon/overlay"] = wandb.Image(fig)
            figs.append(fig)
        if self.cfg.psd:
            fig = self._fig_psd(plt, gt, recon, fs, positions)
            images["recon/psd"] = wandb.Image(fig)
            figs.append(fig)
        if self.cfg.channel_pearson:
            fig = self._fig_channel_pearson(plt, gt, recon, mask)
            images["recon/channel_pearson"] = wandb.Image(fig)
            figs.append(fig)
        if self.cfg.topomap and positions is not None:
            fig = self._fig_topomap(plt, gt, recon, positions)
            images["recon/error_topomap"] = wandb.Image(fig)
            figs.append(fig)

        if images:
            run.log({**images, "trainer/global_step": trainer.global_step})
        for fig in figs:
            plt.close(fig)


class _TrainMaskingMonitor(Callback):
    def __init__(self, cfg: TrainMaskingMonitor) -> None:
        super().__init__()
        self.cfg = cfg
        self.every_n_steps = max(1, cfg.every_n_steps)

    @torch.no_grad()
    def _masked_example(
        self, pl_module: LightningModule, batch: tp.Any, modality: str, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, str] | None:
        """Return ``(eeg (C, T), mask (C, n_tp), valid (C,), patch, mask_label)``.

        Runs one fresh ``train_masking`` forward and un-patchifies the patches of a
        randomly chosen batch element to signal space. ``valid`` marks real
        channels (``True``); zero-padded "no channel" rows (``False``) are excluded
        from masking and the loss. The mask sampling (and the example pick) run
        inside ``fork_rng`` seeded by ``seed`` -- pass the global step so the view
        still varies step to step, while the training RNG stream is left untouched
        (enabling the monitor does not change training).
        """
        model: tp.Any = pl_module.model
        was_training = model.training
        model.eval()
        # Fork only CUDA generators (the CPU generator is always forked); passing
        # a CPU device to ``fork_rng`` would try to read a non-existent CUDA state.
        device = pl_module.device
        fork_devices = [device] if getattr(device, "type", "cpu") == "cuda" else []
        try:
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(seed)
                outputs = model(batch, masking={"train": model.config.train_masking})
                by_mask = outputs.get(modality)
                if not by_mask:
                    return None
                label = type(model.config.train_masking).__name__
                out = next(iter(next(iter(by_mask.values())).values()), None)
                if out is None:  # no target: nothing reports the mask
                    return None
                data = batch.data if hasattr(batch, "data") else batch
                patches = model.tokenizers[modality].patchify(data, subsample=True)
                signal = patches.align_to(BATCH, *patches.positions, HIDDEN).tensor
                if signal.ndim != 4:  # need (B, C, n_time_patches, patch)
                    return None
                mask = out["mask"]
                b, c, n_tp, patch = signal.shape
                idx = (
                    self.cfg.seed % b
                    if self.cfg.seed is not None
                    else int(torch.randint(0, b, (1,)).item())
                )
                eeg = signal[idx].reshape(c, n_tp * patch).float().cpu().numpy()
                mk = mask[idx].bool().cpu().numpy()  # (C, n_time_patches)
                valid = _channel_validity(
                    batch, _spatial_position_key(model, modality), idx, c
                )
                return eeg, mk, valid, int(patch), label
        finally:
            if was_training:
                model.train()

    def _fig_masking(
        self,
        plt: tp.Any,
        eeg: np.ndarray,
        mask_ct: np.ndarray,
        valid_ch: np.ndarray,
        fs: float,
        title: str,
    ) -> tp.Any:
        """All-channel EEG image beside the same image with masked/padding shaded.

        Right panel overlays two colors: red where the model is asked to
        reconstruct (masked patches) and blue over whole padding "no channel" rows
        that are ignored by the loss.
        """
        c, t = eeg.shape
        vmax = float(np.percentile(np.abs(eeg), 99)) or 1.0
        extent = [0.0, t / fs, c, 0.0]
        fig, axes = plt.subplots(1, 2, figsize=(14, max(3.0, 0.16 * c)), sharey=True)
        axes[0].imshow(
            eeg,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
            interpolation="nearest",
        )
        axes[0].set_title("EEG target (all channels)")
        axes[0].set_ylabel("channel")
        axes[0].set_xlabel("time (s)")

        axes[1].imshow(
            eeg,
            aspect="auto",
            cmap="Greys",
            vmin=-vmax,
            vmax=vmax,
            extent=extent,
            interpolation="nearest",
        )
        overlay = np.zeros((c, t, 4), dtype=float)
        overlay[..., 0] = 1.0  # red channel: masked (hidden from model)
        overlay[..., 3] = np.where(mask_ct, 0.45, 0.0)  # alpha only where masked
        axes[1].imshow(overlay, aspect="auto", extent=extent, interpolation="nearest")
        # Separate blue overlay over padding rows (ignored by the loss).
        padding = np.zeros((c, t, 4), dtype=float)
        padding[..., 2] = 1.0  # blue channel
        padding[~valid_ch, :, 3] = 0.35
        axes[1].imshow(padding, aspect="auto", extent=extent, interpolation="nearest")
        handles = [
            plt.Line2D([0], [0], color="red", lw=6, alpha=0.45),
            plt.Line2D([0], [0], color="blue", lw=6, alpha=0.35),
        ]
        axes[1].legend(
            handles,
            ["masked (hidden from model)", "padding: no channel (ignored by loss)"],
            loc="upper right",
            fontsize=7,
        )
        axes[1].set_title("masked patches & padding channels")
        axes[1].set_xlabel("time (s)")

        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        return fig

    @rank_zero_only
    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: tp.Any,
        batch: tp.Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step % self.every_n_steps != 0:
            return
        run = _wandb_run(trainer)
        if run is None:
            return
        assert isinstance(pl_module, PretrainingModule)
        modality = _first_continuous_modality(pl_module.model, self.cfg.modality)
        if modality is None:
            return

        seed = self.cfg.seed if self.cfg.seed is not None else trainer.global_step
        probe = self._masked_example(pl_module, batch, modality, seed)
        if probe is None:
            return
        eeg, mask_ct_patches, valid_ch, patch, label = probe

        if self.cfg.max_channels is not None:
            eeg = eeg[: self.cfg.max_channels]
            mask_ct_patches = mask_ct_patches[: self.cfg.max_channels]
            valid_ch = valid_ch[: self.cfg.max_channels]
        # Expand the per-patch mask (C, n_time_patches) to signal space (C, T).
        mask_ct = np.repeat(mask_ct_patches, patch, axis=1)

        spec = pl_module.model.feature_specs[modality]
        fs = float(spec.frequency) if spec.frequency else 1.0
        frac = float(mask_ct_patches.mean())
        title = (
            f"train masking '{label}' on '{modality}' "
            f"(step {trainer.global_step}, {frac:.0%} of patches masked)"
        )

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import wandb

        fig = self._fig_masking(plt, eeg, mask_ct, valid_ch, fs, title)
        run.log(
            {
                "masking/train_example": wandb.Image(fig),
                "trainer/global_step": trainer.global_step,
            }
        )
        plt.close(fig)


def _resample_time(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Average-pool a ``(N, T, D)`` array along time to ``(N, n_bins, D)``."""
    if x.shape[1] == n_bins:
        return x
    t = torch.from_numpy(x).transpose(1, 2)  # (N, D, T)
    pooled = torch.nn.functional.adaptive_avg_pool1d(t, n_bins)  # (N, D, n_bins)
    return pooled.transpose(1, 2).contiguous().numpy()


class _LinearProbeMonitor(Callback):
    """Runtime callback for :class:`LinearProbeMonitor` (rank 0 only)."""

    def __init__(self, cfg: LinearProbeMonitor) -> None:
        super().__init__()
        self.cfg = cfg
        self.every_n_epochs = max(1, cfg.every_n_epochs)
        stims = cfg.stim_modality
        self.stims = [stims] if isinstance(stims, str) else list(stims)
        # Reps/targets are accumulated *during* the val/test loop (via the batch-end
        # hooks) rather than by re-iterating ``trainer.val_dataloaders`` -- that
        # attribute is unreliable outside the loop, same reason the other monitors
        # capture their batch in ``on_validation_batch_end``.
        self._x: dict[str, dict[str, list[np.ndarray]]] = {}
        self._y: dict[str, dict[str, list[np.ndarray]]] = {}
        self._n: dict[str, dict[str, int]] = {}
        self._batches: dict[str, int] = {}
        for phase in ("val", "test"):
            self._reset(phase)
        self._warned_positions = False

    def _reset(self, phase: str) -> None:
        self._x[phase] = {stim: [] for stim in self.stims}
        self._y[phase] = {stim: [] for stim in self.stims}
        self._n[phase] = dict.fromkeys(self.stims, 0)
        self._batches[phase] = 0

    # -- representation extraction -----------------------------------------
    @torch.no_grad()
    def _process_batch(
        self, pl_module: LightningModule, batch: tp.Any, stims: list[str] | None = None
    ) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        """One val/test batch -> ``{stim: (x, y)}``: channel-averaged neuro reps and
        the targets of each stimulus modality (by default all), over the windows
        where that target is not all zeros.

        ``x`` is ``(N, T, hidden)`` (neuro encoder representation per token-time bin,
        averaged over valid channels); ``y`` is ``(N, T, d_stim)`` (raw stimulus
        features resampled onto the same ``T`` neuro bins). Returns ``None`` when no
        modality has a window to probe, so nothing is encoded, and ``{}`` when the
        encoding gives nothing to probe (no neuro tokens, no channel axis to
        average over in an unmerged neuro tokenizer, no window with a channel).
        """
        from neuralset.extractors import ChannelPositions

        model: tp.Any = pl_module.model
        neuro = self.cfg.neuro_modality
        device = pl_module.device
        data = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.data.items()
        }
        stims = [stim for stim in stims or self.stims if stim in data]
        # windows whose target is not all zeros, as in Tokenizer.token_validity
        present = {stim: data[stim].flatten(1).ne(0).any(1) for stim in stims}
        stims = [stim for stim in stims if present[stim].any()]
        if not stims:
            return None
        others = set(model.tokenizers) - {neuro}
        hidden = model.encode({k: v for k, v in data.items() if k not in others})
        if neuro not in hidden:
            return {}
        nt = hidden[neuro]
        # Per-channel tokenizers produce (B, space, time, hidden), which we
        # average over valid channels. A ChannelMerger has already performed
        # that spatial aggregation and produces (B, time, hidden) directly.
        positions = nt.positions
        keep = None
        input_kind = model.tokenizers[neuro].input_proj.kind
        if positions == ("time",) and input_kind == "channel_merger":
            x = nt.align_to(BATCH, "time", HIDDEN).tensor
        elif len(positions) < 2:
            # Warn once: this depends on the tokenizer config alone, so it would
            # otherwise repeat on every batch of every val epoch.
            if not self._warned_positions:
                self._warned_positions = True
                LOGGER.warning(
                    "Probe disabled: %r has positions=%s, expected a space and a "
                    "time dim to average channels over.",
                    neuro,
                    positions,
                )
            return {}
        else:
            space = "space" if "space" in positions else positions[0]
            time = "time" if "time" in positions else positions[-1]
            aligned = nt.align_to(BATCH, space, time, HIDDEN).tensor
            position_key = _spatial_position_key(model, neuro)
            pos = data.get(position_key) if position_key is not None else None
            if pos is not None and pos.shape[1] == aligned.shape[1]:
                valid = ~(pos == ChannelPositions.INVALID_VALUE).all(dim=-1)
                keep = valid.any(dim=1)  # windows with at least one real channel
                w = valid.to(aligned.dtype)[:, :, None, None]
                x = (aligned * w).sum(1) / w.sum(1).clamp(min=1.0)
            else:
                x = aligned.mean(1)
        if keep is not None:
            # e.g. MEG windows of a joint MEG + EEG batch carry no EEG channel
            if not keep.any():
                return {}
            x = x[keep]
        x_np = x.float().cpu().numpy()
        out = {}
        for stim in stims:
            # Stimulus target: raw features, mean over any layer axis, time last.
            s = data[stim].float()
            if s.ndim == 4:  # (B, L, D, T)
                s = s.mean(1)
            if s.ndim == 3:  # (B, D, T) -> (B, T, D)
                s = s.transpose(1, 2)
            else:  # (B, T) -> (B, T, 1)
                s = s.unsqueeze(-1)
            valid = present[stim]
            if keep is not None:
                s, valid = s[keep], valid[keep]
            if valid.any():
                y = _resample_time(s[valid].cpu().numpy(), x_np.shape[1])
                out[stim] = (x_np[valid.cpu().numpy()], y)
        return out

    def _accumulate(self, pl_module: LightningModule, batch: tp.Any, phase: str) -> None:
        """Append one batch's reps/targets to the ``phase`` buffers of the
        modalities that are not full yet."""
        stims = [s for s in self.stims if self._n[phase][s] < self.cfg.max_windows]
        if not stims or self._batches[phase] >= self.cfg.max_batches:
            return
        out = self._process_batch(pl_module, batch, stims)
        if out is None:  # not encoded
            return
        self._batches[phase] += 1
        for stim, (x_np, y_np) in out.items():
            self._x[phase][stim].append(x_np)
            self._y[phase][stim].append(y_np)
            self._n[phase][stim] += x_np.shape[0]

    # -- scoring ------------------------------------------------------------
    def _encode_name(self, stim: str) -> str:
        """Name of the encode (stimulus -> brain) scores of ``stim``."""
        neuro = self.cfg.neuro_modality
        return neuro if len(self.stims) == 1 else f"{neuro}_{stim}"

    def _score(self, X: np.ndarray, Y: np.ndarray, stim: str) -> dict[str, float]:
        """Per-time-bin out-of-fold ridge; return decode/encode max & mean r."""
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import KFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        n_samples, n_bins, _ = X.shape
        n_splits = max(2, min(self.cfg.n_splits, n_samples))

        def _mean_r(b: np.ndarray, preds: np.ndarray) -> float:
            b, preds = b - b.mean(0), preds - preds.mean(0)
            norm = np.sqrt((b**2).sum(0) * (preds**2).sum(0))
            r = np.divide(
                (b * preds).sum(0), norm, out=np.zeros_like(norm), where=norm != 0
            )
            return float(r.mean())

        def _oof(a: np.ndarray, b: np.ndarray) -> float:
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
            b = np.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
            preds = np.zeros_like(b, dtype=float)
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.cfg.seed)
            for train_idx, test_idx in kf.split(a):
                ridge = RidgeCV(alphas=list(self.cfg.alphas), alpha_per_target=True)
                pipe = make_pipeline(StandardScaler(), ridge)
                pipe.fit(a[train_idx], b[train_idx])
                p = pipe.predict(a[test_idx])
                preds[test_idx] = p if p.ndim > 1 else p[:, None]
            return _mean_r(b, preds)

        decode = np.array([_oof(X[:, t], Y[:, t]) for t in range(n_bins)])
        encode = np.array([_oof(Y[:, t], X[:, t]) for t in range(n_bins)])
        neuro = self._encode_name(stim)
        return {
            f"{stim}_max_r": float(decode.max()),
            f"{stim}_mean_r": float(decode.mean()),
            f"{neuro}_max_r": float(encode.max()),
            f"{neuro}_mean_r": float(encode.mean()),
        }

    def _finalize(self, trainer: Trainer, phase: str, prefix: str) -> None:
        """Score the accumulated ``phase`` buffer, log the result, then reset it."""
        x_acc, y_acc = self._x[phase], self._y[phase]
        self._reset(phase)
        for stim in self.stims:
            if not x_acc[stim]:
                continue
            X = np.concatenate(x_acc[stim], 0)
            Y = np.concatenate(y_acc[stim], 0)
            if X.shape[0] < 4:
                LOGGER.warning(
                    "%s probe of %s: only %d windows; skipping.", prefix, stim, X.shape[0]
                )
                continue
            scores = self._score(X, Y, stim)
            neuro = self._encode_name(stim)
            LOGGER.info(
                "%s (%s->%s, N=%d, T=%d): decode max_r=%.4f mean_r=%.4f | "
                "encode max_r=%.4f mean_r=%.4f",
                prefix,
                self.cfg.neuro_modality,
                stim,
                X.shape[0],
                X.shape[1],
                scores[f"{stim}_max_r"],
                scores[f"{stim}_mean_r"],
                scores[f"{neuro}_max_r"],
                scores[f"{neuro}_mean_r"],
            )
            run = _wandb_run(trainer)
            if run is not None:
                run.log(
                    {
                        **{f"{prefix}/{k}": v for k, v in scores.items()},
                        "trainer/global_step": trainer.global_step,
                    }
                )

    @rank_zero_only
    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: tp.Any,
        batch: tp.Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking:
            return
        if trainer.current_epoch % self.every_n_epochs != 0:
            return
        self._accumulate(pl_module, batch, "val")

    @rank_zero_only
    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        if trainer.current_epoch % self.every_n_epochs != 0:
            return
        self._finalize(trainer, "val", "probe")

    @rank_zero_only
    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: tp.Any,
        batch: tp.Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self._accumulate(pl_module, batch, "test")

    @rank_zero_only
    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._finalize(trainer, "test", "test_probe")


class _GradNorm(Callback):
    def __init__(self, every_n_steps: int) -> None:
        super().__init__()
        self.every_n_steps = max(1, every_n_steps)

    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: LightningModule, optimizer: tp.Any
    ) -> None:
        if trainer.global_step % self.every_n_steps != 0:
            return
        run = _wandb_run(trainer)
        if run is None:
            return
        total = 0.0
        for p in pl_module.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().norm(2).item() ** 2)
        run.log(
            {
                "grad/global_l2_norm": total**0.5,
                "trainer/global_step": trainer.global_step,
            }
        )
