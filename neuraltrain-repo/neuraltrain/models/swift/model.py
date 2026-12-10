# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig

from . import loader, swin4d


class _SwiftEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = swin4d.SwinTransformer4D()  # the checkpoint's "model." prefix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 96, 96, 96, T) -> (B, tokens, 288). Time is padded with its mean to
        whole 20-frame windows, each encoded alone; every window's tokens are returned."""
        n_windows = math.ceil(x.shape[-1] / swin4d.WINDOW_FRAMES)
        padding = n_windows * swin4d.WINDOW_FRAMES - x.shape[-1]
        x = torch.cat([x, x.mean(-1, keepdim=True).expand(*x.shape[:-1], padding)], -1)
        windows = x.unflatten(-1, (n_windows, swin4d.WINDOW_FRAMES)).movedim(-2, 1)
        features = self.model(windows.flatten(0, 1).unsqueeze(1))
        return (
            features.flatten(2).transpose(1, 2).reshape(x.shape[0], -1, swin4d.OUTPUT_DIM)
        )


class NtSwift(BaseBrainModelConfig):
    """SwiFT's pretrained encoder (official contrastive checkpoint), headless.

    Input: ``(batch, 96, 96, 96, time)`` MNI152NLin6Asym volumes at 2 mm in LAS order.
    Output: ``(batch, tokens, 288)``, 160 tokens per 20-frame window: time is padded
    with its mean to whole windows, each encoded alone.

    The authors' preprocessing (``project/module/utils/data_preprocess_and_load/`` at
    the revision in ``swin4d.py``): one z-score per recording over its brain voxels
    and frames (a global mean and std), the background (zero voxels) set to the lowest
    z-score, then 96³ by cropping or padding (MNI 2 mm: x and z padded by (3, 2), y
    cropped by (7, 6)), at each dataset's TR (0.72 to 0.8 s). NeuralBench's
    ``mni6_96`` space keeps the grid but cleans each voxel instead (the default detrend
    and z-score over time) and fills the background with zeros: with
    the global z-score, the BOLD changes are about 1 % of the input and SwiFT stays at
    chance on NB-fMRI's video task.
    """

    # pretrained on HCP, UK Biobank and ABCD (TR 0.72-0.8 s): 1.25 Hz, ABCD's rate
    pretraining_frequency: tp.ClassVar[float] = 1.25

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtSwift is headless; use a downstream wrapper for the head."
            )
        encoder = _SwiftEncoder()
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_swift_checkpoint(
                self.cache_dir
            )
            loader.load_swift_checkpoint(encoder, checkpoint)
        return encoder
