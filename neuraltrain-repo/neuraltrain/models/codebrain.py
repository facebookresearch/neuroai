# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for CodeBrain (Ma et al., ICLR 2026)."""

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel


class _CodeBrainEncoderWrapper(nn.Module):
    """Return CodeBrain's normalized backbone features instead of its logits.

    Output shape: ``(B, n_chans, seq_len, out_channels)``.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, return_features=True)["features"]


class NtCodeBrain(BaseBrainDecodeModel):
    """Config for the braindecode CodeBrain model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Pretrained loading** -- the checkpoint is loaded with its own
       configuration: the backbone is montage-agnostic, so the dataset's
       ``n_chans`` / ``n_times`` are only used when building from scratch.
    2. **Encoder-only output** -- returns the normalized backbone features
       ``(B, n_chans, seq_len, out_channels)``, bypassing the classifier.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.CodeBrain"

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        if self.from_pretrained_name is not None:
            return _CodeBrainEncoderWrapper(self._construct())
        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=n_outputs,
            chs_info=chs_info,
            frequency=frequency,
        )
        return _CodeBrainEncoderWrapper(self._construct(**build_kwargs))
