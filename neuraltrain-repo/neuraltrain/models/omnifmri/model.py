# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Omni-fMRI's pretrained encoder as a headless neuraltrain model."""

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

from . import loader

if tp.TYPE_CHECKING:
    from .vision_transformer import OmniFmriEncoder


def _authors_grid(x: torch.Tensor) -> torch.Tensor:
    """Re-center (B, 96, 96, 96, T) clips from mni6_96's grid (SwiFT's widths: x and z
    padded by (3, 2), y cropped to [7:103]) to the authors' ((2, 3), [6:102]), one voxel
    on each axis; the slices it moves are empty in mni6_96."""
    return torch.roll(x, (-1, 1, -1), dims=(1, 2, 3))


class _OmniFmriBackbone(nn.Module):
    """Encode 40-frame windows on the authors' grid, time padded with zeros or with its
    mean; return each one's class token."""

    def __init__(
        self, encoder: "OmniFmriEncoder", fill: tp.Literal["zero", "mean"] = "zero"
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.fill = fill

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 96, 96, 96, T) -> (B, windows, 768)."""
        frames = self.encoder.frames
        n_windows = math.ceil(x.shape[-1] / frames)
        padding = n_windows * frames - x.shape[-1]
        x = _authors_grid(x)
        if self.fill == "mean":
            x = torch.cat(
                [x, x.mean(-1, keepdim=True).expand(*x.shape[:-1], padding)], -1
            )
        else:
            x = F.pad(x, (0, padding))
        windows = x.unflatten(-1, (n_windows, frames)).permute(0, 4, 5, 1, 2, 3)
        tokens, _ = self.encoder(windows.flatten(0, 1))
        return tokens[:, 0].unflatten(0, (len(x), n_windows))


class NtOmniFmri(BaseBrainModelConfig):
    """Omni-fMRI's pretrained MAE encoder (official checkpoint), headless.

    Omni-fMRI is the atlas-free masked autoencoder of Wang, Ye et al., "Omni-fMRI: A
    Universal Atlas-Free fMRI Foundation Model" (ICML 2026,
    https://arxiv.org/abs/2601.23090), a ViT-B over dynamic 4³ and 8³ voxel patches that
    drops the background and merges smooth regions; ``vision_transformer.py`` gives the
    sources.

    Input: ``(batch, 96, 96, 96, T)`` MNI152NLin6Asym volumes at 2 mm in LAS order,
    zero outside the brain. It expects the ``mni6_96`` grid (SwiFT's crop-or-pad widths)
    and re-centers it to the authors' widths. Output: ``(batch, windows, 768)``: time is
    padded to whole 40-frame windows, with zeros (``fill="zero"``, the authors'
    ``--pad-short``) or with its mean (``fill="mean"``, as SwiFT and NeuroSTORM), each
    encoded alone into its class token (the authors' ``global_pool: token``).

    The authors' preprocessing: each recording resampled to 2 mm and a 0.72 s TR, one
    z-score over its non-zero values (``numpy.std``), the background left at zero, the
    volume padded or cropped to 96³ around its center (91 voxels padded by (2, 3), 109
    cropped by (6, 7)), then 40-frame windows, z-scored again over their non-zero values
    in pretraining. NeuralBench reads its ``mni6_96`` space instead (each voxel
    detrended and z-scored over time, 1 Hz): on the authors' z-scores the BOLD changes
    are about 1% of the input, and Omni-fMRI stays at chance on NB-fMRI's tasks.

    When its path is omitted, the authors' official checkpoint (``checkpoint.pth`` of
    https://huggingface.co/OneMore1/Omni-fMRI at revision
    ``0bd3c34ba191e6ed9ac2a453b314f79178b7dfb2``, 1,880,318,274 bytes) is downloaded
    once, as ``omnifmri_checkpoint.pth`` in ``cache_dir`` (by default
    ``~/.cache/neuraltrain/omnifmri``).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None
    fill: tp.Literal["zero", "mean"] = "zero"

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtOmniFmri is headless; use a downstream wrapper for the head."
            )
        require("timm")  # the encoder is built on timm's blocks
        from .vision_transformer import OmniFmriEncoder

        encoder = OmniFmriEncoder()
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_checkpoint(self.cache_dir)
            loader.load_checkpoint(encoder, checkpoint)
        return _OmniFmriBackbone(encoder, self.fill)
