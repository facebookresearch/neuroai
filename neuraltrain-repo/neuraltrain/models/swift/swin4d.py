# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SwiFT's 4-D Swin Transformer backbone (Kim et al., NeurIPS 2023).

Adapted from ``SwinTransformer4D`` in ``project/module/models/swin4d_transformer_ver7.py``
of https://github.com/Transconnectome/SwiFT at revision
``0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c`` (Apache-2.0, copyright the SwiFT authors),
itself based on MONAI's ``SwinUNETR`` (Apache-2.0, copyright MONAI Consortium), in the
configuration of the official ``contrastive_pretrained.ckpt``. Module and tensor names
follow that checkpoint. Dropout, drop-path and padding of odd shapes are left out: the
checkpoint's input is always 96³ voxels by 20 frames.
"""

import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

IMAGE_SIZE = (96, 96, 96)
WINDOW_FRAMES = 20
PATCH_SIZE = (6, 6, 6)
EMBED_DIM = 36
DEPTHS = (2, 2, 6, 2)
NUM_HEADS = (3, 6, 12, 24)
WINDOW = (4, 4, 4, 4)
OUTPUT_DIM = EMBED_DIM * 2 ** (len(DEPTHS) - 1)  # 288


def _window_partition(x: torch.Tensor, window: tuple[int, ...]) -> torch.Tensor:
    """(B, D, H, W, T, C) -> (B * windows, tokens per window, C)."""
    b, d, h, w, t, c = x.shape
    wd, wh, ww, wt = window
    x = x.view(b, d // wd, wd, h // wh, wh, w // ww, ww, t // wt, wt, c)
    return x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9).reshape(-1, wd * wh * ww * wt, c)


def _window_reverse(
    windows: torch.Tensor, window: tuple[int, ...], shape: tuple[int, ...]
) -> torch.Tensor:
    b, d, h, w, t = shape
    wd, wh, ww, wt = window
    x = windows.view(b, d // wd, h // wh, w // ww, t // wt, wd, wh, ww, wt, -1)
    return x.permute(0, 1, 5, 2, 6, 3, 7, 4, 8, 9).reshape(b, d, h, w, t, -1)


def _effective_window(
    shape: tuple[int, ...], window: tuple[int, ...], shift: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """An axis no longer than the window is one window, without shift."""
    fits = [size <= win for size, win in zip(shape, window)]
    return (
        tuple(size if fit else win for size, win, fit in zip(shape, window, fits)),
        tuple(0 if fit else s for s, fit in zip(shift, fits)),
    )


def _attention_mask(
    shape: tuple[int, ...],
    window: tuple[int, ...],
    shift: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Shifted windows: -100 between tokens that come from different regions."""
    regions = torch.zeros((1, *shape, 1), device=device)
    slices = [(slice(-w), slice(-w, -s), slice(-s, None)) for w, s in zip(window, shift)]
    for index, region in enumerate(itertools.product(*slices)):
        regions[(slice(None), *region, slice(None))] = index
    ids = _window_partition(regions, window).squeeze(-1)
    attention = ids.unsqueeze(1) - ids.unsqueeze(2)
    return attention.masked_fill(attention != 0, -100.0).masked_fill(attention == 0, 0.0)


class _WindowAttention4D(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = (query * self.scale) @ key.transpose(-2, -1)
        if mask is not None:  # one (tokens, tokens) mask per window, shared by the batch
            attention = attention.view(-1, mask.shape[0], self.num_heads, n, n)
            attention = attention + mask.to(attention.dtype)[None, :, None]
            attention = attention.view(-1, self.num_heads, n, n)
        x = (attention.softmax(dim=-1) @ value).transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class _Mlp(nn.Module):  # MONAI's MLPBlock names, as in the checkpoint
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(dim, 4 * dim)
        self.linear2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x)))


class _SwinBlock4D(nn.Module):
    def __init__(
        self, dim: int, num_heads: int, window: tuple[int, ...], shift: tuple[int, ...]
    ) -> None:
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention4D(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim)

    def _attention(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, d, h, w, t, c = x.shape
        window, shift = _effective_window((d, h, w, t), self.window, self.shift)
        x = self.norm1(x)
        if any(shift):
            x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3, 4))
        windows = self.attn(_window_partition(x, window), mask if any(shift) else None)
        x = _window_reverse(windows, window, (b, d, h, w, t))
        if any(shift):
            x = torch.roll(x, shifts=shift, dims=(1, 2, 3, 4))
        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self._attention(x, mask)
        return x + self.mlp(self.norm2(x))


class _PatchMerging4D(nn.Module):
    """Halves the three spatial axes, doubles the channels."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(8 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [x[:, i::2, j::2, k::2] for i, j, k in itertools.product(range(2), repeat=3)],
            dim=-1,
        )
        return self.reduction(self.norm(x))


class _Layer(nn.Module):
    def __init__(
        self, dim: int, depth: int, num_heads: int, window: tuple[int, ...], last: bool
    ) -> None:
        super().__init__()
        self.window, self.full_attention = window, last
        shift = tuple(size // 2 for size in window)
        self.blocks = nn.ModuleList(
            _SwinBlock4D(
                dim, num_heads, window, shift if i % 2 and not last else (0,) * 4
            )
            for i in range(depth)
        )
        self.downsample = None if last else _PatchMerging4D(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, D, H, W, T)
        mask = None
        if not self.full_attention:
            shape = tuple(x.shape[2:])
            window, shift = _effective_window(
                shape, self.window, tuple(size // 2 for size in self.window)
            )
            mask = _attention_mask(shape, window, shift, x.device)
        x = x.permute(0, 2, 3, 4, 5, 1)
        for block in self.blocks:
            x = block(x, mask)
        if self.downsample is not None:
            x = self.downsample(x)
        return x.permute(0, 5, 1, 2, 3, 4)


class _PositionalEmbedding(nn.Module):
    def __init__(self, dim: int, shape: tuple[int, ...]) -> None:
        super().__init__()
        d, h, w, t = shape
        self.pos_embed = nn.Parameter(torch.zeros(1, dim, d, h, w, 1))
        self.time_embed = nn.Parameter(torch.zeros(1, dim, 1, 1, 1, t))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embed + self.time_embed


class _PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(math.prod(PATCH_SIZE), EMBED_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 1, 96, 96, 96, T)
        if tuple(x.shape[2:5]) != IMAGE_SIZE:
            raise ValueError(
                f"SwiFT reads {IMAGE_SIZE} volumes, got {tuple(x.shape[2:5])}"
            )
        b = x.shape[0]
        (gd, gh, gw), (pd, ph, pw) = _grid(), PATCH_SIZE
        x = x.view(b, gd, pd, gh, ph, gw, pw, -1)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(-1, pd * ph * pw)
        return self.fc(x).view(b, gd, gh, gw, -1, EMBED_DIM).permute(0, 5, 1, 2, 3, 4)


def _grid() -> tuple[int, ...]:
    return tuple(size // patch for size, patch in zip(IMAGE_SIZE, PATCH_SIZE))


class SwinTransformer4D(nn.Module):
    """(B, 1, 96, 96, 96, 20) -> (B, 288, 2, 2, 2, 20)."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed()
        self.pos_embeds = nn.ModuleList()
        self.layers = nn.ModuleList()
        grid = _grid()
        for index, (depth, num_heads) in enumerate(zip(DEPTHS, NUM_HEADS)):
            dim, last = EMBED_DIM * 2**index, index == len(DEPTHS) - 1
            self.pos_embeds.append(_PositionalEmbedding(dim, (*grid, WINDOW_FRAMES)))
            # the last stage attends over its whole 2 x 2 x 2 grid
            window = (*grid, WINDOW[3]) if last else WINDOW
            self.layers.append(_Layer(dim, depth, num_heads, window, last))
            grid = tuple(size // 2 for size in grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for position, layer in zip(self.pos_embeds, self.layers):
            x = layer(position(x).contiguous())
        return x
