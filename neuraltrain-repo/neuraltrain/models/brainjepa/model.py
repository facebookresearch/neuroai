# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone Brain-JEPA ViT-B ep300 neuraltrain model."""

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

from . import loader


class _BrainJepaBackbone(nn.Module):
    """Pad ROI clips to whole temporal patches and return Brain-JEPA tokens."""

    def __init__(self, encoder: nn.Module, *, n_rois: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.n_rois = n_rois

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Brain-JEPA expects (batch, ROI, time), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.n_rois:
            raise ValueError(
                f"Brain-JEPA was built for {self.n_rois} ROIs, got {x.shape[1]}."
            )
        if x.shape[-1] == 0:
            raise ValueError("Brain-JEPA needs at least one time frame.")
        n_missing = -x.shape[-1] % loader.PATCH_SIZE
        if n_missing:
            padding = x.mean(dim=-1, keepdim=True).expand(-1, -1, n_missing)
            x = torch.cat([x, padding], dim=-1)
        return self.encoder(x.unsqueeze(1))


class NtBrainJepaVitB(BaseBrainModelConfig):
    """Brain-JEPA's pretrained ep300 target encoder for downstream features.

    The checkpoint-compatible encoder in ``vision_transformer.py`` is adapted
    from Brain-JEPA by Eric Dong and contributors (revision
    ``b1dfa93eb331d1e70476446b06fc8a1ac3c92345``), itself based on I-JEPA by
    Meta Platforms and contributors (revision
    ``52c1ae95d05f743e000e8f10a1f3a79b10cff048``, CC BY-NC 4.0).

    It is headless: pooling and the output head belong to a downstream wrapper.
    It does not resample or normalize; both are pipeline steps (see the recipe
    below). This is inference/downstream support, not a JEPA training
    implementation: masking, the predictor, EMA target updates, and all other
    pretraining machinery are intentionally excluded.

    Input and output
    ----------------
    Input: ``(batch, 450, N)`` parcel time series for any number of frames
    ``N``, Tian-S3 rows 1-50 then Schaefer-400 rows 51-450.

    Output: ``(batch, 450 * ceil(N / 16), 768)`` tokens, one per ROI and
    16-frame patch, ROI-major (token ``roi * ceil(N / 16) + patch``). ``N`` is
    first padded to a multiple of 16 with each ROI's mean.

    In NeuralBench
    --------------
    ``brainjepa.yaml`` reads the ``schaefer400_tians3`` space at 1 Hz: each parcel is
    detrended and z-scored over the recording (a single recording cannot reproduce
    the authors' population statistics), and the benchmark's wrappers read the tokens
    out.

    Reproducing the authors' downstream setting
    -------------------------------------------
    Their series are first robust-scaled per ROI with population statistics (paper,
    Sec. 4.1), which a single recording cannot reproduce; the rest is:

    Average each CIFTI recording over the ``schaefer400_tians3`` parcels, z-score it
    over the whole recording (``ddof=1``, as the authors' ``torch.std``) rather than in
    the cleaning step, and resample it to :attr:`pretraining_frequency`. Use
    160-frame segments (about 353 s), then read the 4500 tokens out with
    ``x.mean(1)``, ``F.layer_norm(x, (768,), eps=1e-6)``,
    ``BatchNorm1d(768, affine=False)`` and a linear head.

    Checkpoint
    ----------
    When their paths are omitted, the authors' official checkpoint and gradient
    mapping are downloaded into ``cache_dir`` (by default
    ``~/.cache/neuraltrain/brainjepa``). The checkpoint, ``jepa-ep300.pth.tar``, is
    fetched by its Google Drive file ID and its byte size is verified. The
    authors' official checkpoint folder is
    ``https://drive.google.com/drive/folders/1zoe5zjWkj2KY824XWTukrXxrMno2mlN5``;
    its ``Pretraining`` subfolder contains file ID
    ``1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR`` (1,513,861,285 bytes).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY

    pretrained: bool = True
    checkpoint_path: str | None = None
    gradient_path: str | None = None
    cache_dir: str | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_outputs: int | None = None,
    ) -> nn.Module:
        require("timm")  # the encoder is built on timm's blocks
        if n_outputs is not None:
            raise ValueError(
                "NtBrainJepaVitB is a headless feature extractor; use a "
                "downstream wrapper to add the output head."
            )
        if n_spatial_locations != loader.N_ROIS:
            raise ValueError(
                f"NtBrainJepaVitB requires {loader.N_ROIS} "
                "Schaefer-400+Tian-S3 ROIs, "
                f"got {n_spatial_locations}."
            )
        gradient_path = self.gradient_path or loader.fetch_gradient_mapping(
            self.cache_dir
        )
        from .vision_transformer import VisionTransformer

        encoder = VisionTransformer(
            loader.load_gradient_embeddings(gradient_path),
            n_frames=loader.NUM_FRAMES,
            patch_size=loader.PATCH_SIZE,
            embed_dim=loader.EMBED_DIM,
        )
        if self.pretrained:
            checkpoint_path = self.checkpoint_path or loader.fetch_brain_jepa_checkpoint(
                self.cache_dir
            )
            loader.load_brain_jepa_checkpoint(encoder, checkpoint_path)
        return _BrainJepaBackbone(encoder, n_rois=n_spatial_locations)
