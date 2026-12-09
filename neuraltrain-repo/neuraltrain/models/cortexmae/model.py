# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE's pretrained encoders (flat maps, volume, parcels) as headless neuraltrain
models."""

import math
import typing as tp

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

from . import loader

if tp.TYPE_CHECKING:
    from exca import ConfDict

    from .vision_transformer import MaskedEncoder


def _standardize_frames(x: torch.Tensor) -> torch.Tensor:
    """z-score each frame of ``(..., features)`` over its features (unbiased std + 1e-6),
    clipped to ±3, as the authors' ``Transform``."""
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return ((x - mean) / (std + 1e-6)).clamp(-3.0, 3.0)


class _FlatInput(nn.Module):
    """``(B, 224, 560, T)`` flat maps, NaN outside the cortex -> ``(B, 1, T, 224, 560)``
    values and observed mask."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.permute(0, 3, 1, 2)  # (batch, time, height, width)
        observed = torch.isfinite(x)
        x = torch.nan_to_num(x, nan=0.0).unsqueeze(1)
        return x, observed.unsqueeze(1).to(x.dtype)


class _VolumeInput(nn.Module):
    """``(B, 96, 96, 96, T)`` mni6_96 volumes -> ``(B, 1, T, cubes, 512)`` cortex cubes and
    observed mask (the cortex voxels of each cube)."""

    def __init__(self, voxels: np.ndarray, cubes: np.ndarray) -> None:
        super().__init__()
        self.voxels: torch.Tensor
        self.cubes: torch.Tensor
        self.inside: torch.Tensor
        self.register_buffer("voxels", torch.as_tensor(voxels), persistent=False)
        # voxels outside the mask read an appended zero
        cubes = np.where(cubes < 0, len(voxels), cubes)
        self.register_buffer("cubes", torch.as_tensor(cubes), persistent=False)
        self.register_buffer(
            "inside", torch.as_tensor(cubes < len(voxels)), persistent=False
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.flatten(1, 3)[:, self.voxels].transpose(1, 2)  # (batch, time, voxels)
        x = _standardize_frames(x)
        x = torch.cat([x, x.new_zeros(*x.shape[:2], 1)], dim=2)[:, :, self.cubes]
        observed = self.inside.to(x.dtype).expand_as(x)
        return x.unsqueeze(1), observed.unsqueeze(1)


class _ParcelInput(nn.Module):
    """``(B, 400, T)`` parcel time series -> ``(B, 1, T, 400, 1)`` values and observed
    mask."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = _standardize_frames(x.transpose(1, 2))[:, None, :, :, None]
        return x, torch.ones_like(x)


class _CortexMaeBackbone(nn.Module):
    """Split clips into 16-frame windows and return their patch tokens."""

    def __init__(self, encoder: "MaskedEncoder", adapter: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.adapter = adapter

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input of the adapter -> (B, tokens, 768)."""
        frames = loader.NUM_FRAMES
        x, observed = self.adapter(x)  # (batch, 1, time, height, width)
        n_frames = x.shape[2]
        # missing frames are unobserved, so fully padded patches are dropped
        padding = (0, 0, 0, 0, 0, math.ceil(n_frames / frames) * frames - n_frames)
        x, observed = F.pad(x, padding), F.pad(observed, padding)
        return torch.cat(
            [
                self.encoder(
                    x[:, :, start : start + frames],
                    observed[:, :, start : start + frames],
                )
                for start in range(0, x.shape[2], frames)
            ],
            dim=1,
        )


class NtCortexMae(BaseBrainModelConfig):
    """CortexMAE-F's pretrained flat-map encoder (official checkpoint), headless.

    CortexMAE-F is the flat-map masked autoencoder of Lane et al., "Scaling Vision
    Transformers for Functional MRI with Flat Maps" (MedARC), a ViT-B with 4-frame
    temporal patches pretrained on HCP-YA rest and task runs; ``vision_transformer.py``
    gives the sources. It is headless: pooling and the output head belong to a
    downstream wrapper.

    Input: ``(batch, 224, 560, T)`` flat maps at 1 Hz, both hemispheres side by side,
    NaN outside the cortex: fs_LR 32k cortical surfaces projected on the authors' flat
    map. Output: ``(batch, tokens, 768)`` patch tokens: the clip is
    split into 16-frame windows, encoded one by one. Within a window, a token is one
    4 x 16 x 16 patch (frames, rows, columns) with at least one observed value, in
    (frame, row, column) order: 364 of the 14 x 35 patches of a frame, 1456 tokens for
    a full window. Frames missing from the last window are unobserved, like the
    background, so its fully padded patches are dropped, as the authors' encoder does
    (728 tokens for a 7-frame clip).

    The authors' preprocessing: fs_LR 32k data on their 224 x 560 flat-map grid, a
    z-score per pixel over the run, resampled to 1 s (low-pass when downsampling, then
    pchip interpolation), then a z-score per frame over the cortex pixels clipped to
    ±3, background 0 and masked; 16-frame clips. NeuralBench's ``cifti2flat`` space
    follows it, with ``FmriResample`` interpolating linearly at the true times.

    When its path is omitted, the authors' official checkpoint
    (``input_space_v3/flat_lr1e-3_1/pretrain/checkpoint-last.pth``, 1,197,272,291
    bytes, from https://huggingface.co/medarc/CortexMAE at revision
    ``6b687aee7ce8a921f8ddf042c23e73b6c01acf99``, CC BY-NC 4.0) is downloaded into
    ``cache_dir`` (by default ``~/.cache/neuraltrain/cortexmae``).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY
    input_space: tp.ClassVar[str] = "flat"

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                f"{type(self).__name__} is headless; use a downstream wrapper for the head."
            )
        require("timm")  # the encoder is built on timm's blocks
        from .vision_transformer import MaskedEncoder

        variant = loader.VARIANTS[self.input_space]
        encoder = MaskedEncoder(
            img_size=(loader.NUM_FRAMES, *variant.img_size),
            patch_size=variant.patch_size,
            embed_dim=loader.EMBED_DIM,
            depth=loader.DEPTH,
            num_heads=loader.NUM_HEADS,
        )
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_checkpoint(
                variant, self.cache_dir
            )
            loader.load_checkpoint(encoder, checkpoint)
        adapter: nn.Module
        if self.input_space == "volume":
            adapter = _VolumeInput(*loader.volume_index())
        elif self.input_space == "parcel":
            adapter = _ParcelInput()
        else:
            adapter = _FlatInput()
        return _CortexMaeBackbone(encoder, adapter)


class NtCortexMaeVolume(NtCortexMae):
    """CortexMAE-V's pretrained volume encoder (official checkpoint), headless.

    CortexMAE-V is the volume variant of CortexMAE (Lane et al., "Scaling Vision
    Transformers for Functional MRI with Flat Maps"): the same ViT-B and pretraining
    data, on the cortex voxels of MNI152 volumes. A token is one 8 x 8 x 8-voxel cube
    of the cortex mask over 4 frames; each of the 465 cubes has its own learned
    position embedding.

    Input: ``(batch, 96, 96, 96, T)`` MNI152NLin6Asym volumes at 2 mm and 1 Hz in LAS
    order, zero outside the brain, on the ``mni6_96`` grid (FSL's 91 x 109 x 91 grid
    padded by (3, 2) along x and z and cut to its y slices 7-102). The model reads the
    authors' cortex voxels, the non-zero voxels of the Schaefer-400 (17 networks)
    parcellation on FSL's grid (132,032, in their RAS (z, y, x) order;
    :func:`loader.volume_index`), z-scores each frame over them (unbiased std +
    1e-6) and clips it to ±3, then gathers the 465 cubes with more than 10% cortex
    (other voxels of a cube zero and unobserved). Output: ``(batch, tokens, 768)``:
    16-frame windows encoded one by one, 4 x 465 tokens per window, (frame, cube)
    order; frames missing from the last window are unobserved, so its fully padded
    patches are dropped (930 tokens for a 7-frame clip).

    The authors' preprocessing: HCP-YA volumes on FSL's MNI152 2 mm grid, the cortex
    voxels z-scored over the run, resampled to 1 s (low-pass when downsampling, then
    pchip interpolation), then the per-frame z-score and clip above; 16-frame clips.
    For this model, NeuralBench's ``mni6_96`` space z-scores each voxel over the run
    without detrending, resamples it to 1 Hz at the true times with the same low-pass,
    then linear interpolation (:meth:`adapt_neuralbench_config`), and keeps zeros
    outside its brain mask (967 of the cortex voxels).

    When its path is omitted, the authors' official checkpoint
    (``input_space_v3/mni_cortex_lr1e-3_1/pretrain/checkpoint-last.pth``, 1,209,477,347
    bytes, same repository and revision as :class:`NtCortexMae`, CC BY-NC 4.0) is
    downloaded into ``cache_dir``.
    """

    input_space: tp.ClassVar[str] = "volume"

    @classmethod
    def adapt_neuralbench_config(cls, config: "ConfDict") -> list["ConfDict"]:
        """Low-pass before the 1 Hz resampling and a z-score per voxel without detrending,
        as the authors do: ``mni6_96``, layered after the model YAML, replaces
        ``data.neuro``, so its clean and resample steps are set here."""
        if config.get("data.neuro.pipeline.resample.name") != "FmriResample":
            raise ValueError(f"{cls.__name__} reads mni6_96, an FmriResample pipeline")
        cell = config.copy()
        cell["data.neuro.pipeline.clean.cleaning.detrend"] = False
        cell["data.neuro.pipeline.resample.antialias"] = True
        return [cell]


class NtCortexMaeParcel(NtCortexMae):
    """CortexMAE-P's pretrained parcel encoder (official checkpoint), headless.

    CortexMAE-P is the parcel variant of CortexMAE (Lane et al., "Scaling Vision
    Transformers for Functional MRI with Flat Maps"): the same ViT-B and pretraining
    data, on the 400 parcels of the Schaefer-400 (17 networks) parcellation of fs_LR
    32k. A token is one parcel over 4 frames, with its own learned position embedding.

    Input: ``(batch, 400, T)`` parcel time series at 1 Hz, in the parcellation's label
    order (NeuralBench's ``schaefer400x17`` space; ``mni2schaefer400x17`` for volume
    data). The model z-scores each frame over the parcels (unbiased std + 1e-6) and
    clips it to ±3. Output: ``(batch, tokens, 768)``: 16-frame windows encoded one by
    one, 4 x 400 tokens per window, (frame, parcel) order; frames missing from the last
    window are unobserved, so its fully padded patches are dropped (800 tokens for a
    7-frame clip).

    The authors' preprocessing: HCP-YA fs_LR 32k data averaged over each parcel, each
    parcel z-scored over the run, resampled to 1 s (low-pass when downsampling, then
    pchip interpolation), then the per-frame z-score and clip above; 16-frame clips.
    NeuralBench's ``schaefer400x17`` averages the same parcels of fs_LR 91k CIFTI data;
    this model's NeuralBench config z-scores each parcel over the run without
    detrending and resamples it to 1 Hz at the true times with the same low-pass, then
    linear interpolation.

    When its path is omitted, the authors' official checkpoint
    (``input_space_v3/schaefer400_lr3e-4_1/pretrain/checkpoint-last.pth``, 1,183,349,987
    bytes, same repository and revision as :class:`NtCortexMae`, CC BY-NC 4.0) is
    downloaded into ``cache_dir``.
    """

    input_space: tp.ClassVar[str] = "parcel"
