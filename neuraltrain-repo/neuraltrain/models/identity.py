# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter-free identity baseline for parcellated fMRI."""

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig


class _Identity(nn.Module):
    """Expose region time series as time-major tokens."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Identity expects (batch, regions, time), got shape {tuple(x.shape)}."
            )
        return x.transpose(1, 2).contiguous()


class NtIdentity(BaseBrainModelConfig):
    """Build a headless raw-BOLD passthrough for a downstream probe."""

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtIdentity is an encoder-only model; use a downstream wrapper "
                "to add the task head."
            )
        return _Identity()
