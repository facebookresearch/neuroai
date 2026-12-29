# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint-compatible NeuroSTORM encoder: SwiFT's 4-D shifted windows with Mamba mixers.

Adapted from NeuroSTORM (``models/neurostorm.py`` and ``models/patchembedding.py``,
https://github.com/CUHK-AIM-Group/NeuroSTORM, revision
``57b8dca06c899de918116c59c4fcd5cefac1319b``, Apache-2.0, copyright the NeuroSTORM
authors; the revision first ported, ``52895c60``, left GitHub in a history rewrite, and these
files are unchanged at the new one), itself based on SwiFT: the patch embedding, positional embeddings, windows,
MLP and patch merging are those of ``neuraltrain.models.swift.swin4d``, in the same
configuration. ``_Mamba`` follows ``mamba_ssm.modules.mamba_simple.Mamba`` and
``selective_scan_ref`` of mamba-ssm 2.2.2 (https://github.com/state-spaces/mamba,
Apache-2.0, copyright Tri Dao and Albert Gu).

Only the encoder is kept: the MAE decoder, mask tokens, prompt tuning and
redundancy dropout are training machinery.
"""

import functools
import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..swift import swin4d


def _scan_(a: torch.Tensor, x: torch.Tensor) -> None:
    """In place, ``x[..., t, :] = a[..., t, :] * x[..., t - 1, :] + x[..., t, :]`` along
    dim -2, whose size is a power of two, in 2 log2(L) steps (Blelloch's up and down
    sweeps); ``a`` is overwritten."""
    length = x.shape[-2]
    step = 1
    while step < length:  # each block of 2 * step ends with its own reduction
        right, left = slice(2 * step - 1, None, 2 * step), slice(step - 1, None, 2 * step)
        x[..., right, :] += a[..., right, :] * x[..., left, :]
        a[..., right, :] *= a[..., left, :]
        step *= 2
    step = length // 4
    while step >= 1:  # the middle of each block takes the prefix that ends before it
        target = slice(3 * step - 1, None, 2 * step)
        source = slice(2 * step - 1, length - step, 2 * step)
        x[..., target, :] += a[..., target, :] * x[..., source, :]
        step //= 2


def _scan(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    length = x.shape[-2]
    padding = (1 << (length - 1).bit_length()) - length
    a = F.pad(a, (0, 0, 0, padding), value=1.0) if padding else a.clone()
    x = F.pad(x, (0, 0, 0, padding)) if padding else x.clone()
    _scan_(a, x)
    return x[..., :length, :]


class _LinearScan(torch.autograd.Function):
    """``h[t] = a[t] * h[t - 1] + x[t]`` along dim -2, with ``h[-1] = 0``; the gradient
    is the same recurrence run backwards in time."""

    @staticmethod
    def forward(ctx: tp.Any, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = _scan(a, x)
        ctx.save_for_backward(a, h)
        return h

    @staticmethod
    def backward(ctx: tp.Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, h = ctx.saved_tensors
        # g[t] = grad[t] + a[t + 1] * g[t + 1]
        a_next = torch.cat([torch.ones_like(a[..., :1, :]), a.flip(-2)[..., :-1, :]], -2)
        g = _scan(a_next, grad.flip(-2)).flip(-2)
        h_prev = torch.cat([torch.zeros_like(h[..., :1, :]), h[..., :-1, :]], -2)
        return g * h_prev, g


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    z: torch.Tensor,
    delta_bias: torch.Tensor,
) -> torch.Tensor:
    """Mamba's selective scan in PyTorch, as a parallel scan over the sequence.

    ``u``, ``delta`` and ``z`` are ``(batch, channels, length)``, ``A`` is
    ``(channels, states)``, ``B`` and ``C`` are ``(batch, states, length)``. Like
    ``selective_scan_ref``, it holds every step's ``(batch, channels, states)`` state.
    """
    dtype = u.dtype
    u, B, C = u.float(), B.float(), C.float()
    delta = F.softplus(delta.float() + delta_bias.float()[:, None])
    # (batch, channels, length, states)
    decay = torch.exp(delta[..., None] * A.float()[:, None])
    drive = (delta * u)[..., None] * B.transpose(1, 2)[:, None]
    states = _LinearScan.apply(decay, drive)
    y = torch.einsum("bdln,bnl->bdl", states, C)
    return ((y + u * D.float()[:, None]) * F.silu(z.float())).to(dtype)


@functools.lru_cache(maxsize=1)
def _cuda_selective_scan() -> tp.Callable[..., torch.Tensor] | None:
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except ImportError:
        return None
    return selective_scan_fn


class _Mamba(nn.Module):
    """Mamba mixer with the parameter names of ``mamba_ssm``'s ``Mamba``.

    Uses mamba-ssm's CUDA selective scan for CUDA inputs when the optional
    ``mamba-ssm`` package is installed, and ``selective_scan`` otherwise.
    """

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        d_inner = expand * dim
        self.d_state = d_state
        self.dt_rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1
        )
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        x, z = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :length])
        dt, B, C = self.x_proj(x.transpose(1, 2)).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = (dt @ self.dt_proj.weight.t()).transpose(1, 2)
        scan = _cuda_selective_scan() if x.is_cuda else None
        args = (x, dt, -torch.exp(self.A_log.float()))
        BC = (B.transpose(1, 2).contiguous(), C.transpose(1, 2).contiguous())
        if scan is None:
            y = selective_scan(*args, *BC, self.D, z, self.dt_proj.bias)
        else:
            y = scan(
                *args,
                *BC,
                self.D.float(),
                z=z,
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
        return self.out_proj(y.transpose(1, 2))


class _MambaBlock4D(nn.Module):
    """A Swin block whose window attention is a Mamba scan over each window's tokens.

    As in the authors' code, shifted windows are rolled without an attention
    mask: tokens wrapped around the grid edges share a window.
    """

    def __init__(self, dim: int, window: tuple[int, ...], shift: tuple[int, ...]) -> None:
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.mamba = _Mamba(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = swin4d._Mlp(dim)

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        b, d, h, w, t, _ = x.shape
        window, shift = swin4d._effective_window((d, h, w, t), self.window, self.shift)
        x = self.norm1(x)
        if any(shift):
            x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3, 4))
        windows = self.mamba(swin4d._window_partition(x, window))
        x = swin4d._window_reverse(windows, window, (b, d, h, w, t))
        if any(shift):
            x = torch.roll(x, shifts=shift, dims=(1, 2, 3, 4))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._mix(x)
        return x + self.mlp(self.norm2(x))


class _Stage(nn.Module):
    def __init__(self, dim: int, depth: int, window: tuple[int, ...], last: bool) -> None:
        super().__init__()
        shift = tuple(size // 2 for size in window)
        self.blocks = nn.ModuleList(
            _MambaBlock4D(dim, window, shift if i % 2 and not last else (0,) * 4)
            for i in range(depth)
        )
        self.downsample = None if last else swin4d._PatchMerging4D(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, D, H, W, T)
        x = x.permute(0, 2, 3, 4, 5, 1)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x.permute(0, 5, 1, 2, 3, 4)


class MambaSwin4D(nn.Module):
    """NeuroSTORM's encoder in its checkpoint's configuration (SwiFT's grid, windows and
    widths): ``(B, 1, 96, 96, 96, 20)`` to ``(B, 288, 2, 2, 2, 20)``. In training, each
    block is recomputed in the backward pass (activation checkpointing), so that clips
    of several windows fine-tune within one GPU."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = swin4d._PatchEmbed()
        self.pos_embeds = nn.ModuleList()
        self.layers = nn.ModuleList()
        grid = swin4d._grid()
        for index, depth in enumerate(swin4d.DEPTHS):
            dim, last = swin4d.EMBED_DIM * 2**index, index == len(swin4d.DEPTHS) - 1
            self.pos_embeds.append(
                swin4d._PositionalEmbedding(dim, (*grid, swin4d.WINDOW_FRAMES))
            )
            # the last stage mixes each 4-frame window of its whole 2 x 2 x 2 grid
            window = (*grid, swin4d.WINDOW[3]) if last else swin4d.WINDOW
            self.layers.append(_Stage(dim, depth, window, last))
            grid = tuple(size // 2 for size in grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x.float())
        for position, layer in zip(self.pos_embeds, self.layers):
            x = layer(position(x).contiguous())
        return x
