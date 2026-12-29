# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-Semantoks' pretrained teacher encoder for downstream feature extraction.

Adapted from the authors' implementation (Sam Gijsen, Marc-Andre Schulz and Kerstin
Ritter), https://github.com/SamGijsen/Brain-Semantoks at revision
``547e57effced0156229b8697dd24a0ac67d53a88``: ``CNN_TF`` and
``InterNetworkTransformer`` in ``model/semantoks.py``; ``FlexibleNetworkTokenizer``,
``SLConvBranch`` and ``SLConv`` in ``model/tokenizer.py``. Their ``SLConv`` comes
from https://github.com/mackelab/neural_timeseries_diffusion at revision
``7e9c3314dc242c36a206d18f13158c049e84cd1d`` (MIT, Copyright (c) 2024 Julius
Vetter), itself adapted from SGConv (https://github.com/ctlllll/SGConv).

This implementation retains only what the released teacher encoder computes:
one tokenizer per functional network (a dense and a structured long
convolution over the network's ROIs, then a mean over the frames of a temporal
patch) and the transformer over the network-by-patch tokens. Self-distillation,
the projection heads, augmentations and the pretraining masking schedule are
intentionally not included. The transformer uses timm's ViT blocks, as Brain-JEPA
does. Parameter and buffer names match the official checkpoint.
"""

import typing as tp
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from timm.models import vision_transformer as timm_vit
from torch import nn


def sincos_embedding(n_positions: int, dim: int) -> torch.Tensor:
    """The authors' fixed 1-D sin/cos table, ``(n_positions, dim)``."""
    omega = 1.0 / 10000 ** (np.arange(dim // 2, dtype=np.float64) / (dim / 2))
    angles = np.outer(np.arange(n_positions, dtype=np.float64), omega)
    table = np.concatenate([np.sin(angles), np.cos(angles)], axis=1)
    return torch.from_numpy(table).float()


class SLConv(nn.Module):
    """Structured long convolution, with zero padding and a direct convolution.

    Each of ``heads`` kernels per channel concatenates ``num_scales``
    sub-kernels, upsampled by powers of two and decayed by ``multiplier``,
    then divided by ``kernel_norm``.
    """

    multiplier: torch.Tensor
    kernel_norm: torch.Tensor

    def __init__(
        self,
        kernel_size: int,
        num_channels: int,
        num_scales: int,
        heads: int,
        decay: float = 2.0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.num_scales = num_scales
        kernel_length = kernel_size * 2 ** (num_scales - 1)
        self.pad = ((kernel_length - 1) // 2, kernel_length // 2)
        self.D = nn.Parameter(torch.randn(heads, num_channels))
        self.kernel_list = nn.ParameterList(
            nn.Parameter(torch.randn(heads, num_channels, kernel_size))
            for _ in range(num_scales)
        )
        self.register_buffer("multiplier", torch.full((1, num_channels, 1), decay))
        # the authors normalize by the norm of the initial kernel, set at the
        # first forward pass; the checkpoint stores it
        self.register_buffer(
            "kernel_norm", self._kernel().norm(dim=-1, keepdim=True).detach()
        )
        self.register_buffer(
            "kernel_norm_initialized", torch.tensor(True)
        )  # stored, unused

    def _kernel(self) -> torch.Tensor:
        return torch.cat(
            [
                F.interpolate(kernel, scale_factor=2 ** max(0, i - 1), mode="nearest")
                * self.multiplier ** (self.num_scales - i - 1)
                for i, kernel in enumerate(self.kernel_list)
            ],
            dim=-1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        kernel = self._kernel() / self.kernel_norm  # (heads, channels, kernel length)
        # output channel ``channel * heads + head``, as the checkpoint's projection expects
        weight = kernel.flip(-1).transpose(0, 1).reshape(channels * self.heads, 1, -1)
        y = F.conv1d(F.pad(x, self.pad), weight, groups=channels)
        skip = x[:, :, None, :] * self.D.t()[None, :, :, None]
        return y + skip.reshape(batch, channels * self.heads, length)


class SLConvBranch(nn.Module):
    def __init__(self, num_rois: int, out_channels: int) -> None:
        super().__init__()
        heads = -(-out_channels // num_rois)  # enough heads for out_channels
        self.slconv = SLConv(
            kernel_size=4, num_channels=num_rois, num_scales=3, heads=heads
        )
        self.projection = nn.Linear(heads * num_rois, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.slconv(x).transpose(1, 2)).transpose(1, 2)


class NetworkTokenizer(nn.Module):
    """One token per temporal patch from the ROIs of one functional network."""

    def __init__(self, num_rois: int, embed_dim: int) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(num_rois, embed_dim // 2, kernel_size=3, padding="same"),
                SLConvBranch(num_rois, embed_dim // 2),
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (patches, ROIs, frames) -> (patches, embed_dim)
        y = F.gelu(torch.cat([branch(x) for branch in self.branches], dim=1))
        return self.norm(y.mean(dim=-1))


class _Mlp(nn.Sequential):
    """timm's Mlp under the authors' Sequential names: mlp.0 and mlp.3, index 2
    being a dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
        **_: tp.Any,
    ) -> None:
        super().__init__(
            nn.Linear(in_features, hidden_features),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(hidden_features, in_features),
        )


class InterNetworkTransformer(nn.Module):
    temporal_pos_embedding: torch.Tensor

    def __init__(
        self,
        num_networks: int,
        embed_dim: int,
        depth: int,
        num_heads: int,
        stored_patches: int,
    ) -> None:
        super().__init__()
        self.mask_embedding = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.register_buffer(
            "temporal_pos_embedding", sincos_embedding(stored_patches, embed_dim)
        )
        self.network_learnable_pos_embedding = nn.Embedding(num_networks, embed_dim)
        nn.init.normal_(self.network_learnable_pos_embedding.weight, std=0.02)
        self.transformer_blocks = nn.ModuleList(
            timm_vit.Block(
                embed_dim,
                num_heads,
                qkv_bias=False,
                init_values=0.1,
                norm_layer=nn.LayerNorm,  # eps 1e-5 as the authors (timm's default: 1e-6)
                mlp_layer=_Mlp,
            )
            for _ in range(depth)
        )

    def time_embedding(self, n_patches: int) -> torch.Tensor:
        """The stored rows, extended with the same sin/cos formula beyond them."""
        stored = self.temporal_pos_embedding
        if n_patches <= len(stored):
            return stored[:n_patches]
        table = sincos_embedding(n_patches, stored.shape[1]).to(stored)
        return torch.cat([stored, table[len(stored) :]])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (batch, networks, patches, embed_dim)
        batch, num_networks, n_patches, dim = tokens.shape
        networks = self.network_learnable_pos_embedding.weight[:, None]
        position = networks + self.time_embedding(n_patches)  # (networks, patches, dim)
        x = (tokens + position).reshape(batch, num_networks * n_patches, dim)
        x = torch.cat([self.cls_token.expand(batch, -1, -1), x], dim=1)
        for block in self.transformer_blocks:
            x = block(x)
        return x


class BrainSemantoksEncoder(nn.Module):
    """Network tokenizers and transformer, named as in the official checkpoint.

    Parameters
    ----------
    network_sizes : sequence of int
        Number of ROIs of each functional network, in network order.
    """

    def __init__(
        self,
        network_sizes: Sequence[int],
        embed_dim: int = 768,
        depth: int = 8,
        num_heads: int = 12,
        patch_size: int = 20,
        stored_patches: int = 5,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        # the authors keep one copy of the tokenizers per atlas but only run the
        # first (Schaefer-400) copy, for every network
        self.network_tokenizers = nn.ModuleDict(
            {
                "schaefer400": nn.ModuleList(
                    NetworkTokenizer(size, embed_dim) for size in network_sizes
                )
            }
        )
        self.inter_network_transformer = InterNetworkTransformer(
            len(network_sizes), embed_dim, depth, num_heads, stored_patches
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self, x: torch.Tensor, roi_networks: torch.Tensor, n_patches: int
    ) -> torch.Tensor:
        """Tokens ``(batch, 1 + networks * n_patches, embed_dim)``, class token first.

        ``x`` is ``(batch, ROIs, frames)`` with a whole number of patches, at
        most ``n_patches``; ``roi_networks`` gives each row's network. Networks
        without rows and the patches beyond ``x`` get the learned mask token.
        """
        tokenizers = tp.cast(nn.ModuleList, self.network_tokenizers["schaefer400"])
        batch = x.shape[0]
        patches = x.unfold(-1, self.patch_size, self.patch_size)  # (B, ROIs, P, frames)
        n_data = patches.shape[2]
        mask = self.inter_network_transformer.mask_embedding
        tokens = mask.expand(batch, len(tokenizers), n_patches, -1).clone()
        for network, tokenizer in enumerate(tokenizers):
            rows = (roi_networks == network).nonzero().squeeze(1)
            if len(rows):
                network_patches = patches[:, rows].transpose(1, 2)
                flat = network_patches.reshape(batch * n_data, len(rows), -1)
                tokens[:, network, :n_data] = tokenizer(flat).reshape(batch, n_data, -1)
        return self.norm(self.inter_network_transformer(tokens))
