# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Parameter-free Pearson-connectome baseline for parcellated fMRI."""

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig


def pearson_correlation(x: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of every pair of regions, ``(batch, regions, regions)``.

    ``x`` is ``(batch, regions, time)``. A constant region correlates 0 with every
    region, itself included, instead of NaN.
    """
    centered = x - x.mean(dim=2, keepdim=True)
    norms = torch.linalg.vector_norm(centered, dim=2, keepdim=True)
    normalized = centered / norms.masked_fill(norms == 0, 1)
    return normalized @ normalized.transpose(1, 2)


class _Connectome(nn.Module):
    """Return the strict upper triangle of each sample's region correlation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Connectome expects (batch, regions, time), got shape {tuple(x.shape)}."
            )
        correlation = pearson_correlation(x)
        n_regions = correlation.shape[1]
        indices = torch.triu_indices(
            n_regions,
            n_regions,
            offset=1,
            device=x.device,
        )
        return correlation[:, indices[0], indices[1]].unsqueeze(1)


class NtConnectome(BaseBrainModelConfig):
    """Build a headless Pearson-connectome encoder for a downstream probe."""

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtConnectome is an encoder-only model; use a downstream wrapper "
                "to add the task head."
            )
        return _Connectome()
