# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""NeuroSTORM's pretrained encoder as a headless neuraltrain model."""

import math
import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig

from ..swift import swin4d
from . import loader
from .mamba_swin4d import MambaSwin4D


class _NeuroStormBackbone(nn.Module):
    """Pad clips with their temporal mean to whole 20-frame windows, each encoded alone."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 96, 96, 96, T) -> (B, 160 * windows, 288), window-major, then x, y, z, time."""
        frames = swin4d.WINDOW_FRAMES
        n_windows = math.ceil(x.shape[-1] / frames)
        padding = n_windows * frames - x.shape[-1]
        x = torch.cat([x, x.mean(-1, keepdim=True).expand(*x.shape[:-1], padding)], -1)
        windows = x.unflatten(-1, (n_windows, frames)).movedim(-2, 1)
        features = self.encoder(
            windows.flatten(0, 1).unsqueeze(1)
        )  # (B * n, C, 2, 2, 2, 20)
        return (
            features.flatten(2).transpose(1, 2).reshape(x.shape[0], -1, features.shape[1])
        )


class NtNeuroStorm(BaseBrainModelConfig):
    """NeuroSTORM's pretrained MAE encoder (official checkpoint), headless.

    Input: ``(batch, 96, 96, 96, time)`` MNI152NLin6Asym volumes at 2 mm in LAS order.
    Output: ``(batch, tokens, 288)``, 160 tokens per 20-frame window: time is padded
    with its mean to whole windows, each encoded alone. It runs in plain
    PyTorch; on CUDA, the optional ``mamba-ssm`` package provides a faster and lighter
    selective scan, which training benefits from most. It builds against the installed
    torch, on a machine with the CUDA toolkit: ``uv sync --group neurostorm`` in the
    workspace, else ``pip install 'mamba-ssm>=2.2.2' --no-build-isolation``.
    ``mamba_swin4d.py`` gives the encoder's sources.

    The authors' preprocessing: each recording resampled to a 0.8 s TR, its negative
    intensities clipped to zero, one z-score over its brain voxels and frames, the
    background at the lowest z-score, flipped to LAS and cropped or padded to 96³ (x
    and z padded by (3, 2), y cropped by (6, 7)). NeuralBench's ``mni6_96`` space, shared
    with SwiFT, crops y by (7, 6), one voxel off, and cleans each voxel instead (detrend
    and z-score over time) with a zero background: the global z-score left SwiFT at
    chance on NB-fMRI's video task.

    When its path is omitted, the authors' official checkpoint
    (``pt_neurostorm_mae_5ds.ckpt``, 93,061,240 bytes, from the Hugging Face repository
    ``zxcvb20001/NeuroSTORM`` at revision ``ac47adae70e487400fff4e9d0a8933d8c1af4ca7``),
    pretrained on HCP-YA, HCP-A, HCP-D, ABCD and UK Biobank, is downloaded into
    ``cache_dir`` (by default ``~/.cache/neuraltrain/neurostorm``).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtNeuroStorm is headless; use a downstream wrapper for the head."
            )
        encoder = MambaSwin4D()
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_checkpoint(self.cache_dir)
            loader.load_checkpoint(encoder, checkpoint)
        return _NeuroStormBackbone(encoder)
