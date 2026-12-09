# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convolutional patch projections: each patch's samples read as a 1D signal."""

import math

import torch
from torch import nn

from neuraltrain.models.base import BaseModelConfig


class StridedPatchCnn(BaseModelConfig):
    """DIVER-1's patch CNN (arXiv:2512.19097; braindecode ``DIVER1``).

    The patch, zero-padded to a power of two, goes through a strided
    ``kernel_size`` convolution to ``out_positions`` positions, then ``depth - 1``
    width-3 convolutions, each followed by GroupNorm and GELU; the
    ``(out_dim // out_positions, out_positions)`` output is flattened to the token.
    """

    kernel_size: int = 63
    out_positions: int = 8
    depth: int = 3

    def build(self, input_size: int, output_size: int) -> nn.Module:
        return _StridedPatchCnn(
            input_size, output_size, self.kernel_size, self.out_positions, self.depth
        )


class _StridedPatchCnn(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, kernel_size: int, out_positions: int, depth: int
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or depth < 1:
            raise ValueError(
                f"need an odd kernel_size and depth >= 1, got {kernel_size}, {depth}"
            )
        padded = 1 << (in_dim - 1).bit_length()
        if padded % out_positions or out_dim % out_positions:
            raise ValueError(
                f"out_positions={out_positions} must divide the padded patch length "
                f"{padded} and the token width {out_dim}"
            )
        hidden = out_dim // out_positions
        groups = math.gcd(out_positions, hidden)
        pad = padded - in_dim
        self.pad = (pad // 2, pad - pad // 2)
        layers: list[nn.Module] = [
            nn.Conv1d(
                1,
                hidden,
                kernel_size,
                stride=padded // out_positions,
                padding=(kernel_size - 1) // 2,
            ),
            nn.GroupNorm(groups, hidden),
            nn.GELU(),
        ]
        for _ in range(depth - 1):
            layers += [
                nn.Conv1d(hidden, hidden, 3, padding=1),
                nn.GroupNorm(groups, hidden),
                nn.GELU(),
            ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = nn.functional.pad(x.reshape(-1, 1, x.shape[-1]), self.pad)
        return self.layers(x).flatten(1).unflatten(0, lead)


class ConvStackPatchCnn(BaseModelConfig):
    """NeuroCLUS's patch tokenizer (ICML 2026, App. D): convolution blocks of the
    given channels, kernels, strides and paddings, each followed by GroupNorm and
    GELU; the ``(channels[-1], positions)`` output is flattened, then linearly
    projected to the token unless it already has the token's width.
    """

    channels: list[int] = [128, 128, 128, 128]
    kernel_sizes: list[int] = [9, 7, 3, 3]
    strides: list[int] = [5, 4, 2, 2]
    paddings: list[int] = [4, 3, 1, 1]
    groups: int = 8

    def build(self, input_size: int, output_size: int) -> nn.Module:
        return _ConvStackPatchCnn(input_size, output_size, self)


class _ConvStackPatchCnn(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, config: ConvStackPatchCnn) -> None:
        super().__init__()
        lists = (config.channels, config.kernel_sizes, config.strides, config.paddings)
        if len({len(values) for values in lists}) != 1 or not config.channels:
            raise ValueError(
                "channels, kernel_sizes, strides and paddings need one value per block"
            )
        layers: list[nn.Module] = []
        width, length = 1, in_dim
        for channels, kernel, stride, padding in zip(*lists):
            layers += [
                nn.Conv1d(width, channels, kernel, stride=stride, padding=padding),
                nn.GroupNorm(math.gcd(config.groups, channels), channels),
                nn.GELU(),
            ]
            width, length = channels, (length + 2 * padding - kernel) // stride + 1
        self.layers = nn.Sequential(*layers)
        flat = width * length
        self.proj = nn.Identity() if flat == out_dim else nn.Linear(flat, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        tokens = self.layers(x.reshape(-1, 1, x.shape[-1])).flatten(1)
        return self.proj(tokens).unflatten(0, lead)
