# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions adapted from BrainNetworkTransformer
# (https://github.com/Wayfear/BrainNetworkTransformer, revision
# 8a588aadad0166209269fa114e5df4e42209e207, source/models/BNT/),
# Copyright (c) 2022 Xuan Kan, MIT License.

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig

from .connectome import pearson_correlation

_FEEDFORWARD_SIZE = 1024
_READOUT_HIDDEN_SIZE = 32
_REDUCED_SIZE = 8


def _orthonormal_centers(n_clusters: int, dim: int) -> torch.Tensor:
    """Gram-Schmidt on Xavier-uniform rows, as the authors' (row 0 keeps its norm)."""
    initial = torch.empty(n_clusters, dim)
    nn.init.xavier_uniform_(initial)
    centers = initial.clone()
    for i in range(1, n_clusters):
        previous = initial[:i]
        coefficients = previous @ initial[i] / (previous * previous).sum(dim=1)
        initial[i] -= coefficients @ previous
        centers[i] = initial[i] / torch.linalg.vector_norm(initial[i])
    return centers


class _OrthonormalClusterReadout(nn.Module):
    """OCRead: soft-assign nodes to fixed orthonormal centers, one embedding per cluster."""

    cluster_centers: torch.Tensor

    def __init__(self, n_nodes: int, dim: int, n_clusters: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_nodes * dim, _READOUT_HIDDEN_SIZE),
            nn.LeakyReLU(),
            nn.Linear(_READOUT_HIDDEN_SIZE, _READOUT_HIDDEN_SIZE),
            nn.LeakyReLU(),
            nn.Linear(_READOUT_HIDDEN_SIZE, n_nodes * dim),
        )
        self.register_buffer("cluster_centers", _orthonormal_centers(n_clusters, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x.flatten(1)).view_as(x)
        centers = self.cluster_centers
        similarity = (encoded @ centers.T) ** 2 / torch.linalg.vector_norm(
            centers, dim=-1
        )
        assignment = similarity.softmax(dim=-1)  # (batch, nodes, clusters)
        return assignment.transpose(1, 2) @ encoded  # (batch, clusters, dim)


class _BrainNetworkTransformer(nn.Module):
    def __init__(self, n_regions: int, n_clusters: int, n_heads: int) -> None:
        super().__init__()
        self.n_regions = n_regions
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=n_regions,
                nhead=n_heads,
                dim_feedforward=_FEEDFORWARD_SIZE,
                batch_first=True,
            )
            for _ in range(2)
        )
        self.readout = _OrthonormalClusterReadout(n_regions, n_regions, n_clusters)
        self.dim_reduction = nn.Linear(n_regions, _REDUCED_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "Brain Network Transformer expects (batch, regions, time), "
                f"got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.n_regions:
            raise ValueError(
                f"Brain Network Transformer was built for {self.n_regions} regions, "
                f"got {x.shape[1]}."
            )
        out = pearson_correlation(x)
        for layer in self.layers:
            out = layer(out)
        out = F.leaky_relu(self.dim_reduction(self.readout(out)))
        return out.flatten(1).unsqueeze(1)


class NtBrainNetworkTransformer(BaseBrainModelConfig):
    """Brain Network Transformer (BNT; Kan et al., 2022) over each window's connectome.

    The encoder is adapted from BrainNetworkTransformer by Xuan Kan and
    contributors (revision ``8a588aadad0166209269fa114e5df4e42209e207``, MIT
    License), in the configuration of its ``bnt.yaml``: each region's row of the
    Pearson connectome is a node feature; two transformer encoder layers (4
    heads, feed-forward size 1024, dropout 0.1, no positional encoding) are
    followed by the orthonormal clustering readout (OCRead) with 100 fixed
    orthonormal cluster centers, then a linear layer that reduces each
    cluster's embedding to 8 features (leaky ReLU). It is trained from scratch;
    there is no pretrained checkpoint.

    It is headless: the authors' classifier, a multilayer perceptron of 256, 32
    and 2 units on the flattened cluster features, is replaced by the downstream
    wrapper's probe, so the model returns those ``8 * n_clusters`` features.

    Departures from the reference code: the cluster centers are a buffer (the
    authors freeze them as a parameter without gradient), so a wrapper that
    unfreezes every parameter leaves them fixed; the readout's clustering loss,
    which the authors' training does not use, the attention-weight recording
    and the optional learned node-identity encoding are not included. The
    attention needs the region count to be divisible by the number of heads,
    and orthonormal centers need at most one cluster per region: ``n_heads``
    falls to the largest divisor of the region count (450 regions: 3 heads) and
    ``n_clusters`` to the region count (64 regions: 64 clusters).

    Input and output
    ----------------
    Input: ``(batch, regions, time)`` parcel time series. The model computes the
    ``(regions, regions)`` Pearson correlation of each window (a constant region
    correlates 0 with every region), as the authors' input. Output:
    ``(batch, 1, 8 * n_clusters)``, one graph-level token, cluster-major.
    """

    n_clusters: int = 100
    n_heads: int = 4

    def build(self, n_spatial_locations: int, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtBrainNetworkTransformer is an encoder-only model; use a "
                "downstream wrapper to add the task head."
            )
        n_heads = max(
            h for h in range(1, self.n_heads + 1) if n_spatial_locations % h == 0
        )
        return _BrainNetworkTransformer(
            n_spatial_locations,
            n_clusters=min(self.n_clusters, n_spatial_locations),
            n_heads=n_heads,
        )
