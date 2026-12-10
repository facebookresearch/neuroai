# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint-compatible BrainMass encoder and its connectivity input.

Reproduces ``BNTF`` and its ``dim_reduction`` readout from ``utils.py`` of
BrainMass (https://github.com/podismine/BrainMass, revision
``6543c9869cbb7f5369ff8f69b6dea5875f85df02``; copyright the BrainMass authors,
no license stated): PyTorch ``nn.TransformerEncoderLayer`` layers over the ROI
tokens of a functional-connectivity matrix (row ``i`` is ROI ``i``'s correlation
profile), then a shared ``Linear`` and LeakyReLU per ROI. The connectivity is
the one ``network_dataset.py`` computes with nilearn's
``ConnectivityMeasure(kind="correlation")``. Parameter names follow the released
checkpoint.
"""

from __future__ import annotations

import torch
from torch import nn

_EPS = torch.finfo(torch.float64).eps


def ledoit_wolf_correlation(x: torch.Tensor) -> torch.Tensor:
    """Region-by-region correlation of ``(batch, regions, time)`` signals.

    Each region's signal is z-scored over time (sample standard deviation;
    constant signals stay zero), then the covariance is estimated with
    Ledoit-Wolf shrinkage towards a scaled identity and turned into a
    correlation with a unit diagonal, as ``nilearn``'s
    ``ConnectivityMeasure(kind="correlation")`` does with its default estimator.
    Undefined entries are set to zero, as the authors do.
    """
    signals = x.transpose(1, 2).to(torch.float64)  # (batch, time, regions)
    n_times, n_regions = signals.shape[1:]
    signals = signals - signals.mean(dim=1, keepdim=True)
    std = signals.std(dim=1, keepdim=True)
    signals = signals / std.masked_fill(std < _EPS, 1.0)
    squared = signals.square()
    covariance = signals.transpose(1, 2) @ signals / n_times
    identity = torch.eye(n_regions, dtype=signals.dtype, device=signals.device)
    variances = squared.sum(dim=1) / n_times  # (batch, regions)
    mu = variances.sum(dim=1) / n_regions
    beta_ = (squared.transpose(1, 2) @ squared).sum(dim=(1, 2))
    delta_ = covariance.square().sum(dim=(1, 2))
    beta = (beta_ / n_times - delta_) / (n_regions * n_times)
    delta = (delta_ - 2 * mu * variances.sum(dim=1) + n_regions * mu**2) / n_regions
    beta = torch.minimum(beta, delta)
    weight = torch.where(beta == 0, 0.0, beta / delta)[:, None, None]
    covariance = (1 - weight) * covariance + weight * mu[:, None, None] * identity
    scale = covariance.diagonal(dim1=1, dim2=2).rsqrt()
    correlation = covariance * scale[:, :, None] * scale[:, None, :]
    correlation = torch.where(identity.bool(), 1.0, correlation)
    return correlation.nan_to_num(nan=0.0).to(x.dtype)


class BrainMassEncoder(nn.Module):
    """Map ``(batch, R, R)`` connectivity to ``(batch, R, readout_dim)`` tokens.

    The defaults are those of the released checkpoint.
    """

    def __init__(
        self,
        n_rois: int = 100,
        depth: int = 16,
        n_heads: int = 10,
        ffn_dim: int = 2048,
        readout_dim: int = 8,
    ) -> None:
        super().__init__()
        self.attention_list = nn.ModuleList(
            nn.TransformerEncoderLayer(n_rois, n_heads, ffn_dim, batch_first=True)
            for _ in range(depth)
        )
        self.dim_reduction = nn.Sequential(nn.Linear(n_rois, readout_dim), nn.LeakyReLU())

    def forward(self, connectivity: torch.Tensor) -> torch.Tensor:
        x = connectivity
        for layer in self.attention_list:
            x = layer(x)
        return self.dim_reduction(x)
