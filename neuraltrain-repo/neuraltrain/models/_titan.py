# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import attention
from torch.nn.attention.varlen import varlen_attn
from torchtitan.models.attention import VarlenMetadata
from torchtitan.models.llama3.model import args as llama_args
from torchtitan.models.llama3.model import model as llama

from .transformer import TitanTransformer

_VARLEN_CAUSAL: dict[str, tp.Any] = (  # torch 2.10 takes is_causal, later window_size
    {"is_causal": True}
    if "is_causal" in inspect.signature(varlen_attn).parameters
    else {"window_size": (-1, 0)}
)


class Attention(llama.Attention):
    """TorchTitan's attention over packed sequences, causal or not, with RoPE only
    given ``freqs_cis`` (flash varlen attention in half precision on Ampere or
    newer GPUs for heads of at most 256 dimensions in multiples of 8, SDPA per
    sequence otherwise). Flash explicitly: ``varlen_attn`` prefers cuDNN where
    eligible, which builds and keeps a graph for every new packed shape (host
    memory growing without bound, and a rebuild at each new batch composition)."""

    def __init__(self, args: llama_args.TransformerModelArgs, causal: bool) -> None:
        super().__init__(args)
        del self.inner_attention
        self.causal = causal
        self.varlen = self.head_dim <= 256 and not self.head_dim % 8

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor | None,
        meta: VarlenMetadata,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = (
            f(x).unflatten(-1, (-1, self.head_dim)) for f in (self.wq, self.wk, self.wv)
        )
        if freqs_cis is not None:
            q, k = llama.apply_rotary_emb(q, k, freqs_cis, positions)
        q, k, v = (t[0] for t in (q, k, v))  # (tokens, heads, head_dim)
        if (
            self.varlen
            and x.is_cuda
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        ):
            dtype = q.dtype
            half = dtype if dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            q, k, v = (t.to(half) for t in (q, k, v))
            cu_q, cu_k, max_q, max_k = meta
            causal = _VARLEN_CAUSAL if self.causal else {}
            with attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION):
                out = varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, **causal)
            out = tp.cast(torch.Tensor, out).to(dtype)
        else:
            lengths = meta.cu_seq_q.diff().tolist()
            chunks = zip(*(t.transpose(0, 1).split(lengths, dim=1) for t in (q, k, v)))
            attend = (
                F.scaled_dot_product_attention(q_, k_, v_, is_causal=self.causal)
                for q_, k_, v_ in chunks
            )
            out = torch.cat(list(attend), dim=1)
            out = out.transpose(0, 1)
        return self.wo(out.flatten(-2)[None])


class Transformer(nn.Module):
    """:meth:`forward` takes ``(batch, n, dim)`` tokens and an optional ``(batch, n)``
    ``mask`` of the valid ones: the valid tokens of each row attend to each other (to
    the earlier ones only if ``causal``), and the other tokens output zeros."""

    def __init__(self, config: TitanTransformer, dim: int) -> None:
        super().__init__()
        self.args = llama_args.TransformerModelArgs(
            dim=dim, n_layers=config.depth, n_heads=config.heads
        )
        self.pos_embed = config.pos_embed
        self.layers = nn.ModuleDict()
        for i in range(config.depth):
            block = llama.TransformerBlock(i, self.args)
            block.attention = Attention(self.args, config.causal)
            with torch.no_grad():
                block.init_weights()
            self.layers[str(i)] = block
        self.norm = nn.RMSNorm(dim, eps=self.args.norm_eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, n, dim = x.shape
        valid = x.new_ones(batch, n, dtype=torch.bool) if mask is None else mask
        index = valid.flatten().nonzero().squeeze(1)  # the valid tokens, row by row
        if not len(index):
            return torch.zeros_like(x)
        cu_seqlens = F.pad(valid.sum(dim=1).cumsum(0), (1, 0)).to(torch.int32)
        meta = VarlenMetadata(cu_seqlens, cu_seqlens, n, n)
        positions = (index % n)[None]  # indices in their row
        freqs_cis = None
        if self.pos_embed == "rotary":
            head_dim = self.args.dim // self.args.n_heads
            freqs_cis = llama.precompute_freqs_cis(head_dim, n, self.args.rope_theta)
            freqs_cis = freqs_cis.to(x.device)
        tokens = x.flatten(0, 1).index_select(0, index)[None]
        if self.pos_embed == "sinusoidal":
            freqs = torch.arange(0, dim, 2, device=x.device) * -math.log(1e4) / dim
            angles = positions[0, :, None] * freqs.exp()
            sincos = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)
            tokens = tokens + sincos[:, :dim].to(tokens.dtype)
        for layer in self.layers.values():
            tokens = layer(tokens, freqs_cis, meta, positions)
        tokens = self.norm(tokens[0]).to(x.dtype)
        return x.new_zeros(batch * n, dim).index_copy(0, index, tokens).view(x.shape)
