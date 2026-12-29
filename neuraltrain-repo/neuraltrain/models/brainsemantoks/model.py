# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-Semantoks' pretrained encoder as a neuraltrain model."""

import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

from . import loader


class _BrainSemantoksBackbone(nn.Module):
    """Pad ROI clips to whole patches and return Brain-Semantoks tokens."""

    roi_networks: torch.Tensor

    def __init__(self, encoder: nn.Module, roi_networks: torch.Tensor) -> None:
        super().__init__()
        self.encoder = encoder
        self.register_buffer("roi_networks", roi_networks, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != len(self.roi_networks):
            raise ValueError(
                f"Brain-Semantoks was built for {len(self.roi_networks)} ROIs, "
                f"got {x.shape[1]}."
            )
        x = F.pad(x, (0, -x.shape[-1] % loader.PATCH_SIZE))
        n_patches = max(x.shape[-1] // loader.PATCH_SIZE, loader.PRETRAINING_PATCHES)
        return self.encoder(x, self.roi_networks, n_patches)


class NtBrainSemantoks(BaseBrainModelConfig):
    """Brain-Semantoks' pretrained teacher encoder for downstream features.

    The checkpoint-compatible encoder in ``semantoks.py`` is adapted from the
    authors' implementation; that module's docstring gives the sources. It is
    headless: pooling and the output head belong to a downstream wrapper. It
    does not filter, resample or normalize: NeuralBench's recipe (the authors'
    0.01-0.1 Hz band-pass and z-score per parcel, at 1 Hz) is NeuralBench's
    ``models/brainsemantoks.yaml`` with its two spaces.

    Input and output
    ----------------
    Input: ``(batch, R, N)`` parcel time series for any number of frames ``N``
    (the authors pretrain at 0.5 Hz; at NeuralBench's 1 Hz a 20-frame patch spans
    20 s instead of 40 s), with ``R`` rows in this order: Schaefer-400 in its
    7-network order (rows 1-400), Tian-S3 (401-450) and Buckner-7 (451-457).
    ``R = 450`` (no cerebellum) or ``R = 400`` (cortex only) replace the
    missing networks' tokens with the learned mask token, as the authors
    advise.

    Each of the 9 networks (7 cortical, subcortex, cerebellum) gives one token
    per 20-frame patch. ``N`` is zero-padded to ``P = ceil(N / 20)`` patches;
    below 5 patches (the authors' 100-frame pretraining crops), the missing
    patches are mask tokens, as the authors do for short segments. Output:
    ``(batch, 1 + 9 * max(P, 5), 768)`` tokens, class token first, then
    network-major (token ``1 + network * patches + patch``).

    Checkpoint
    ----------
    When its path is omitted, the authors' official checkpoint
    (``brainsemantoks_ckpt_epoch_100.pth``, 987,216,594 bytes, from
    huggingface.co/SamGijsen/Brain-Semantoks at revision
    ``e7d7bcd8fada4a182204b0d78188ca47bd3f3eb6``, Apache-2.0) is downloaded
    into ``cache_dir`` (by default ``~/.cache/neuraltrain/brainsemantoks``).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY
    _N_ROWS: tp.ClassVar[tuple[int, ...]] = (
        loader.N_CORTEX,
        loader.N_CORTEX + loader.N_SUBCORTEX,
        loader.N_ROIS,
    )

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtBrainSemantoks is a headless feature extractor; use a "
                "downstream wrapper to add the output head."
            )
        if n_spatial_locations not in self._N_ROWS:
            raise ValueError(
                f"NtBrainSemantoks requires {self._N_ROWS} rows (Schaefer-400 "
                "7-network, then Tian-S3, then Buckner-7), "
                f"got {n_spatial_locations}."
            )
        networks = loader.roi_networks()
        require("timm")  # the encoder is built on timm's blocks
        from .semantoks import BrainSemantoksEncoder

        encoder = BrainSemantoksEncoder(
            torch.bincount(networks).tolist(),
            embed_dim=loader.EMBED_DIM,
            patch_size=loader.PATCH_SIZE,
            stored_patches=loader.PRETRAINING_PATCHES,
        )
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_checkpoint(self.cache_dir)
            loader.load_checkpoint(encoder, checkpoint)
        # the missing networks' rows are the last ones (cerebellum, then subcortex)
        return _BrainSemantoksBackbone(encoder, networks[:n_spatial_locations])
