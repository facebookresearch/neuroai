# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE-ReadyNeuro's ViT encoder over one flattened space-time sequence of
cortical patch tokens.

Adapted from ``Encoder`` and ``fold_time`` (``src/fmrifm/encoder.py``), ``Attention``
and ``Block`` (``src/fmrifm/blocks.py``) and ``RoPEnD`` and ``apply_rope``
(``src/fmrifm/position.py``) of https://github.com/SophontAI/CortexMAE-ReadyNeuro at
revision ``e4e298c92a49ef6c97db994bed11d667897f9292`` (MIT License, copyright 2026
Sophont AI). The MLP is timm's ``Mlp``, as in the authors' blocks. Module and tensor
names follow the official checkpoint. Only the encoder's inference path is kept: the
row-wise stochastic depth is training machinery, and the padding mask (``valid``) is
not needed when every sample has the same patches. In training, each block is
recomputed in the backward pass (activation checkpointing).
"""

import math

import torch
import torch.nn.functional as F
from einops import rearrange
from timm.layers import Mlp
from torch import nn
from torch.utils.checkpoint import checkpoint


def fold_time(x: torch.Tensor, temporal_patch_size: int) -> torch.Tensor:
    """Fold adjacent frames into the feature dimension of each spatial patch."""
    if x.shape[1] % temporal_patch_size:
        raise ValueError(
            f"the number of frames ({x.shape[1]}) must be divisible by "
            f"temporal_patch_size ({temporal_patch_size})"
        )
    return rearrange(x, "b (t pt) n ps -> b t n (pt ps)", pt=temporal_patch_size)


class RoPEnD(nn.Module):
    """Simplex 4D-RoPE over (x, y, z, t) with complete scales and a position-free
    channel tail: every head reads the five simplex directions under its own random
    rotation (seeded), at one wavelength ladder shared by the four axes; a temporal
    token is ``min_wavelength / (2 pi)`` millimetres apart."""

    wave_vectors: torch.Tensor
    wavelengths: torch.Tensor

    def __init__(
        self, head_dim: int, n_heads: int, min_wavelength: float, max_wavelength: float
    ) -> None:
        super().__init__()
        n_dims = 4
        n_directions = n_dims + 1
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.time_scale = float(min_wavelength) / (2 * math.pi)
        n_scales = head_dim // 2 // n_directions
        self.rotary_pairs = n_scales * n_directions

        simplex = torch.eye(n_directions, dtype=torch.float32)
        simplex -= torch.ones_like(simplex) / n_directions
        _, _, vh = torch.linalg.svd(simplex)
        simplex = F.normalize(simplex @ vh.T[:, :n_dims], dim=-1)

        generator = torch.Generator(device="cpu").manual_seed(0)
        rotations = []
        for _ in range(n_heads):
            matrix = torch.randn(n_dims, n_dims, generator=generator)
            rotation, triangular = torch.linalg.qr(matrix)
            signs = torch.sign(torch.diagonal(triangular))
            signs[signs == 0] = 1
            rotation = rotation * signs
            if torch.linalg.det(rotation) < 0:
                rotation[:, 0] *= -1
            rotations.append(rotation)
        wave_vectors = torch.einsum("md,hkd->hmk", simplex, torch.stack(rotations))
        if n_scales == 1:
            wavelengths = torch.tensor(
                [math.sqrt(min_wavelength * max_wavelength)], dtype=torch.float32
            )
        else:
            steps = torch.arange(n_scales, dtype=torch.float32) / (n_scales - 1)
            wavelengths = min_wavelength * (max_wavelength / min_wavelength) ** steps
        # both are in the official checkpoint, which overwrites them when loaded
        self.register_buffer("wave_vectors", wave_vectors)
        self.register_buffer("wavelengths", wavelengths)

    def forward(self, coord: torch.Tensor, time_tokens: int) -> torch.Tensor:
        """Concatenated sin and cos ``(B, heads, T, N, 2 * head_dim)`` for patch centers
        ``coord (B, N, 3)`` in world millimetres, in float32."""
        dtype = torch.float32
        batch_size, n_patches = coord.shape[:2]
        spatial = coord.to(dtype=dtype)[:, None].expand(-1, time_tokens, -1, -1)
        time = self.time_scale * torch.arange(
            time_tokens, device=self.wave_vectors.device, dtype=dtype
        )
        time = time[None, :, None, None].expand(batch_size, -1, n_patches, -1)
        position = torch.cat((spatial, time), dim=-1)
        projection = torch.einsum("btnd,hmd->bhtnm", position, self.wave_vectors.float())
        angle = (2 * math.pi * projection[..., None] / self.wavelengths.float()).flatten(
            -2
        )
        unused_pairs = self.head_dim // 2 - self.rotary_pairs
        if unused_pairs:
            angle = F.pad(angle, (0, unused_pairs))
        sin = angle.sin().repeat_interleave(2, dim=-1)
        cos = angle.cos().repeat_interleave(2, dim=-1)
        return torch.cat((sin, cos), dim=-1)


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate ``(B, heads, N, head_dim)`` by the sin and cos pairs of ``rope``."""
    sin, cos = rope.chunk(2, dim=-1)
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return (x * cos + rotated * sin).to(dtype=x.dtype)


class Attention(nn.Module):
    """Multi-head self-attention with RMS-normalized queries and keys and rotary
    positions."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, _ = x.shape
        qkv = self.qkv(x).reshape(batch_size, n_tokens, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query, key = self.q_norm(query), self.k_norm(key)
        query = apply_rope(query, rope).type_as(value)
        key = apply_rope(key, rope).type_as(value)
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).reshape(
            batch_size, n_tokens, self.n_heads * self.head_dim
        )
        return self.proj(attended)


class Block(nn.Module):
    """Pre-norm attention and MLP, each on its own residual."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            bias=False,
        )

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    """Flattened space-time ViT; every token carries a world-millimetre coordinate.

    ``x (B, T, N, patch_size**3)`` at patch centers ``coord (B or 1, N, 3)`` gives
    ``(B, T / temporal_patch_size, N, dim)`` tokens after the final norm.
    """

    def __init__(
        self,
        dim: int = 1024,
        n_heads: int = 16,
        depth: int = 24,
        patch_size: int = 6,
        temporal_patch_size: int = 4,
        min_wavelength: float = 2 * math.pi * 6 * 2.0,
        max_wavelength: float = 640.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.input_proj = nn.Linear(patch_size**3 * temporal_patch_size, dim, bias=False)
        self.blocks = nn.ModuleList([Block(dim, n_heads) for _ in range(depth)])
        self.norm = nn.RMSNorm(dim)
        self.rope = RoPEnD(dim // n_heads, n_heads, min_wavelength, max_wavelength)

    def forward(self, x: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
        hidden = self.input_proj(fold_time(x, self.temporal_patch_size))
        time_tokens, n_patches = hidden.shape[1], hidden.shape[2]
        sequence = rearrange(hidden, "b t n d -> b (t n) d")
        rope = rearrange(self.rope(coord, time_tokens), "b h t n d -> b h (t n) d")
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                sequence = checkpoint(block, sequence, rope, use_reentrant=False)
            else:
                sequence = block(sequence, rope)
        sequence = self.norm(sequence)
        return rearrange(sequence, "b (t n) d -> b t n d", t=time_tokens, n=n_patches)
