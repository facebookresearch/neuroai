# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Omni-fMRI's ViT encoder over dynamic 4³ and 8³ patches of fMRI volumes.

Adapted from ``VisionTransformer`` (``src/models/vision_transformer.py``), ``Attention``
(``src/models/vit_components.py``), ``TokenizedZeroConvPatchAttn3D``
(``src/models/patch_embed_3d.py``), ``PatchTokenizer3D``
(``src/models/patch_tokenizer_3d.py``), ``compute_patch_local_std_batched_3d`` and
``select_patches_by_threshold_3d`` (``src/models/entropy_utils_3d.py``) of
https://github.com/OneMore1/Omni-fMRI at revision
``b29fdd0eb9ed33c362ad6942fd846090fd1c8d74`` (copyright the Omni-fMRI authors, no
license stated), itself based on timm's ``VisionTransformer``, whose ``Block`` runs
the gated attention here, and on the adaptive patch tokenizer of APT
(https://github.com/rccchoudhury/apt). Module and tensor names follow the official
checkpoint. Only the encoder's inference path is kept, with the samples'
tokens padded to a common length for PyTorch's attention: the MAE decoder, random
masking, heads, flash-attention packing and drop-path are training machinery.
"""

import typing as tp
from collections import OrderedDict

import torch
import torch.nn.functional as F
from timm.layers import LayerNorm
from timm.models.vision_transformer import Block
from torch import nn
from torch.utils.checkpoint import checkpoint


def select_patches(
    x: torch.Tensor, threshold: float = 0.23, background: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor]:
    """The patches of ``(B, frames, D, H, W)`` clips kept as tokens: ``(B, D/4, H/4, W/4)``
    and ``(B, D/8, H/8, W/8)`` masks of the 4³ and the 8³ patches.

    A patch is foreground when one of its values exceeds ``background`` in absolute
    value. A foreground 8³ patch is one token when its spatial standard deviation (the
    square root of its variance averaged over frames, plus 1e-6) is below ``threshold``;
    the other foreground 8³ patches give their foreground 4³ patches.
    """
    x = x.float()
    peak = F.max_pool3d(x.abs(), 4).amax(1)
    variance = F.avg_pool3d(x.square(), 8) - F.avg_pool3d(x, 8).square()
    std = (variance.clamp(min=0).mean(1) + 1e-6).sqrt()
    coarse = (std < threshold) & (F.max_pool3d(peak.unsqueeze(1), 2)[:, 0] > background)
    covered = F.interpolate(coarse[:, None].float(), scale_factor=2)[:, 0] > 0
    return (peak > background) & ~covered, coarse


class CoarsePatchEmbed(nn.Module):
    """Embeds each 8³ patch as the 4³ embedding of its downsampled voxels plus a
    projection of its eight 4³ embeddings, merged by a 2³ convolution."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.patch_attn = nn.Conv3d(dim, dim, kernel_size=2, stride=2)
        self.zero_conv = nn.Linear(dim, dim)

    def forward(self, fine: torch.Tensor, downsampled: torch.Tensor) -> torch.Tensor:
        """(B, dim, 2n, 2n, 2n) and (B, dim, n, n, n) embeddings -> (B, n³, dim) tokens."""
        details = self.patch_attn(fine).flatten(2).transpose(1, 2)
        return self.zero_conv(details) + downsampled.flatten(2).transpose(1, 2)


class GatedAttention(nn.Module):
    """timm's ``Attention`` with an elementwise sigmoid gate on its output: ``qkv``
    projects the query, the gate, the key and the value. Built by timm's ``Block``;
    attention dropout and the norm before ``proj`` are left out."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        proj_bias: bool = True,
        norm_layer: tp.Callable[[int], nn.Module] = LayerNorm,
        **kwargs: tp.Any,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 4 * dim, bias=qkv_bias)
        self.q_norm = norm_layer(dim // num_heads) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(dim // num_heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """(B, N, dim) tokens; ``attn_mask`` is True where a query sees a key."""
        q, gate, k, v = self.qkv(x).unflatten(-1, (4, self.num_heads, -1)).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (self.q_norm(q), self.k_norm(k), v))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal
        )
        return self.proj((out.transpose(1, 2) * gate.sigmoid()).flatten(2))


class OmniFmriEncoder(nn.Module):
    """Omni-fMRI's ViT over ``(B, frames, D, H, W)`` clips, the frames as channels.

    The tokens are the class token, then the 4³ and the 8³ patches of
    :func:`select_patches`, each scale in raster order, every sample padded to the
    longest. Returns them after the final norm, ``(B, tokens, dim)``, with their
    ``(B, tokens)`` mask, False on the padding. In training, each block is recomputed
    in the backward pass (activation checkpointing): a window can hold several
    thousand tokens.
    """

    def __init__(
        self,
        img_size: int = 96,
        frames: int = 40,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        self.frames = frames
        self.grid = (img_size // 4,) * 3
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (img_size // 4) ** 3, embed_dim))
        # 4³ patches, the frames as channels
        self.patch_embed = nn.Sequential(
            OrderedDict(proj=nn.Conv3d(frames, embed_dim, 4, stride=4))
        )
        self.mixed_patch = CoarsePatchEmbed(embed_dim)
        self.blocks = nn.ModuleList(
            Block(
                embed_dim,
                num_heads,
                qkv_bias=True,
                qk_norm=True,
                attn_layer=GatedAttention,
            )
            for _ in range(depth)
        )
        self.norm = LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fine, coarse = select_patches(x)
        embed = self.patch_embed(x)
        half = F.interpolate(x, scale_factor=0.5, mode="trilinear", align_corners=False)
        positions = self.pos_embed[:, 1:].unflatten(1, self.grid).permute(0, 4, 1, 2, 3)
        coarse_positions = F.interpolate(
            positions.float(), scale_factor=0.5, mode="trilinear", align_corners=False
        )
        tokens = torch.cat(
            [
                (self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1),
                embed.flatten(2).transpose(1, 2) + self.pos_embed[:, 1:],
                self.mixed_patch(embed, self.patch_embed(half))
                + coarse_positions.flatten(2).transpose(1, 2),
            ],
            dim=1,
        )
        cls = fine.new_ones(len(x), 1)
        valid = torch.cat([cls, fine.flatten(1), coarse.flatten(1)], dim=1)
        n_tokens = int(valid.sum(1).max())
        # the kept tokens first, in their order, then the padding
        order = torch.argsort((~valid).byte(), dim=1, stable=True)[:, :n_tokens]
        tokens = tokens.gather(1, order.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        valid = valid.gather(1, order)
        mask = valid[:, None, None]  # every query sees the kept tokens
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, attn_mask=mask, use_reentrant=False)
            else:
                tokens = block(tokens, attn_mask=mask)
        return self.norm(tokens), valid
