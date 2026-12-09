# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from BrainNetworkTransformer
# (https://github.com/Wayfear/BrainNetworkTransformer, revision
# 8a588aadad0166209269fa114e5df4e42209e207, source/models/brainnetcnn.py),
# Copyright (c) 2022 Xuan Kan, MIT License.

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig

from .connectome import pearson_correlation

_NEGATIVE_SLOPE = 0.33


class _EdgeToEdge(nn.Module):
    """Sum of a row and a column filter: edge ``(i, j)`` sees rows ``i`` and ``j``."""

    def __init__(self, in_channels: int, out_channels: int, n_regions: int) -> None:
        super().__init__()
        self.row = nn.Conv2d(in_channels, out_channels, (1, n_regions))
        self.column = nn.Conv2d(in_channels, out_channels, (n_regions, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, out, regions, 1) + (batch, out, 1, regions)
        return self.row(x) + self.column(x)


class _BrainNetCNN(nn.Module):
    def __init__(self, n_regions: int, dropout: float) -> None:
        super().__init__()
        self.n_regions = n_regions
        self.e2e1 = _EdgeToEdge(1, 32, n_regions)
        self.e2e2 = _EdgeToEdge(32, 64, n_regions)
        self.e2n = nn.Conv2d(64, 1, (1, n_regions))
        self.n2g = nn.Conv2d(1, 256, (n_regions, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"BrainNetCNN expects (batch, regions, time), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.n_regions:
            raise ValueError(
                f"BrainNetCNN was built for {self.n_regions} regions, got {x.shape[1]}."
            )
        out = pearson_correlation(x).unsqueeze(1)
        for layer in (self.e2e1, self.e2e2, self.e2n, self.n2g):
            out = F.leaky_relu(layer(out), negative_slope=_NEGATIVE_SLOPE)
        return self.dropout(out.flatten(1)).unsqueeze(1)


class NtBrainNetCNN(BaseBrainModelConfig):
    """BrainNetCNN (Kawahara et al., 2017) over each window's Pearson connectome.

    The encoder is adapted from the PyTorch BrainNetCNN baseline of
    BrainNetworkTransformer by Xuan Kan and contributors (revision
    ``8a588aadad0166209269fa114e5df4e42209e207``, MIT License): two edge-to-edge
    layers (32 and 64 filters), an edge-to-node layer (1 filter) and a
    node-to-graph layer (256 filters), each followed by a leaky ReLU of slope
    0.33. It is trained from scratch; there is no pretrained checkpoint.

    It is headless: the authors' classifier (fully connected layers of 128, 30
    and 2 units) is replaced by the downstream wrapper's probe, so the model
    returns the 256 node-to-graph features. Dropout is applied to them in
    training only (the reference code calls ``F.dropout`` with its default
    ``training=True``, so it also drops at evaluation).

    The layer sizes follow that code rather than the paper.

    Input and output
    ----------------
    Input: ``(batch, regions, time)`` parcel time series. The model computes the
    ``(regions, regions)`` Pearson correlation of each window (a constant region
    correlates 0 with every region), as the authors' input. Output:
    ``(batch, 1, 256)``, one graph-level token.
    """

    dropout: float = 0.5

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtBrainNetCNN is an encoder-only model; use a downstream wrapper "
                "to add the task head."
            )
        return _BrainNetCNN(n_spatial_locations, dropout=self.dropout)
