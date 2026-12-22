# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Nervation-ChromoFormer: dual-stream spatio-temporal fNIRS decoder.

Two independent encoders read the same window of HbO/HbR channels:

* **Stream A** convolves across channels and time (multi-scale ``Conv1d``), which
  captures fast lateralised/regional haemodynamic patterns (motor imagery,
  mental arithmetic, audiovisual stimulation).
* **Stream B** is channel-agnostic per channel: a multi-scale temporal stem,
  temporal-bin statistics and optional 3-D optode positions are projected to
  tokens, mixed by a Transformer across channels and pooled by attention.  This
  captures global haemodynamic states (pain, workload, clinical groups).

The two stream embeddings are LayerNorm-ed, concatenated and fused by an MLP;
during training each stream is dropped out independently so the head never
relies on both.  Stream B can be initialised from a masked-channel
reconstruction checkpoint (see ``pretrained_path``).
"""

import torch
from torch import nn

from .base import BaseBrainModelConfig

# Cap rows per reflect/replicate-pad kernel launch: CUDA's grid limit (65535)
# is exceeded when padding all B*C rows at once (e.g. 1134 channels, batch 64).
_MAX_PAD_ROWS = 32768


class _AttentivePool(nn.Module):
    """Learned-query attention pooling over ``(B, N, d)`` tokens."""

    def __init__(self, d_model: int, n_heads: int = 1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            n_heads = 1
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(len(x), -1, -1)
        out, _ = self.attn(q, x, x)
        return out[:, 0, :]


class _TransformerBlock(nn.Module):
    """Pre-norm Transformer block over the channel axis."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True, dropout=dropout
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ln1(x)
        y, _ = self.attn(y, y, y)
        x = x + y
        return x + self.mlp(self.ln2(x))


class ChromoFormerNet(nn.Module):
    """``nn.Module`` implementation of :class:`ChromoFormer`."""

    def __init__(
        self,
        n_channels: int,
        n_outputs: int | None,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.3,
        n_time_bins: int = 8,
        use_conv_stream: bool = True,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.d_model = d_model
        self.n_time_bins = n_time_bins
        self.use_conv_stream = use_conv_stream
        if n_heads > 1 and d_model % n_heads != 0:
            n_heads = 1
        self.n_heads = n_heads

        # --- Stream A: cross-channel spatio-temporal Conv1d -----------------
        gn_groups = min(8, d_model)
        while d_model % gn_groups != 0:
            gn_groups -= 1
        self.conv_stem_short = nn.Conv1d(n_channels, d_model, kernel_size=5, padding=2)
        self.conv_stem_long = nn.Conv1d(n_channels, d_model, kernel_size=11, padding=5)
        self.conv_block1 = nn.Sequential(
            nn.GroupNorm(gn_groups, d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.GroupNorm(gn_groups, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv_fuse = nn.Linear(d_model * 2, d_model)

        # --- Stream B: temporal stem + spatial Transformer ------------------
        stem_ch = 8
        kernels = (3, 7, 15)
        self.temporal_branches = nn.ModuleList(
            nn.Conv1d(1, stem_ch, kernel_size=k) for k in kernels
        )
        n_feat = stem_ch * len(kernels)
        self.temporal_norm = nn.GroupNorm(len(kernels), n_feat)
        self.temporal_act = nn.GELU()

        self.channel_proj = nn.Sequential(
            nn.Linear(n_feat * n_time_bins + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.channel_emb = nn.Embedding(max(1, n_channels), d_model)
        self.spatial_blocks = nn.ModuleList(
            _TransformerBlock(d_model, n_heads, dropout) for _ in range(max(1, n_layers))
        )
        self.pool = _AttentivePool(d_model)

        # --- fusion ---------------------------------------------------------
        self.norm_a = nn.LayerNorm(d_model)
        self.norm_b = nn.LayerNorm(d_model)
        self.stream_drop_prob = 0.25
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head: nn.Module = (
            nn.Linear(d_model, n_outputs) if n_outputs is not None else nn.Identity()
        )

    def _align_channels(self, x: torch.Tensor) -> torch.Tensor:
        """Align the input channel count to ``n_channels`` for Stream A."""
        n = x.shape[1]
        if n == self.n_channels:
            return x
        if n > self.n_channels:
            return x[:, : self.n_channels]
        return torch.cat([x, x.new_zeros(len(x), self.n_channels - n, x.shape[2])], 1)

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(B, C, T)`` signals -> ``(B, n_outputs)`` logits (or fused features)."""
        if x.dim() != 3:
            x = x.reshape(len(x), self.n_channels, -1)
        B, C, T = x.shape

        feat_a: torch.Tensor | None = None
        if self.use_conv_stream:
            x_a = self._align_channels(x)
            h_a = self.conv_stem_short(x_a) + self.conv_stem_long(x_a)
            h_a = self.conv_block1(h_a)
            h_a = h_a + self.conv_block2(h_a)
            avg_a = nn.functional.adaptive_avg_pool1d(h_a, 1).squeeze(-1)
            max_a = nn.functional.adaptive_max_pool1d(h_a, 1).squeeze(-1)
            feat_a = self.conv_fuse(torch.cat([avg_a, max_a], dim=-1))

        ch_mean = x.mean(dim=2, keepdim=True)
        if T > 1:
            mid = max(1, T // 2)
            ch_slope = x[:, :, mid:].mean(dim=2, keepdim=True) - x[:, :, :mid].mean(
                dim=2, keepdim=True
            )
        else:  # a single sample has no slope; the empty mean above would be NaN
            ch_slope = torch.zeros_like(ch_mean)
        x_flat = x.reshape(B * C, 1, T)
        branch_feats = []
        for conv in self.temporal_branches:
            pad = conv.kernel_size[0] // 2
            mode = "replicate" if T <= pad else "reflect"
            x_pad = torch.cat(
                [
                    nn.functional.pad(chunk, (pad, pad), mode=mode)
                    for chunk in x_flat.split(_MAX_PAD_ROWS, dim=0)
                ],
                dim=0,
            )
            branch_feats.append(conv(x_pad))
        h = self.temporal_act(self.temporal_norm(torch.cat(branch_feats, dim=1)))

        h_bins = nn.functional.adaptive_avg_pool1d(h, self.n_time_bins).reshape(B, C, -1)
        tokens = self.channel_proj(torch.cat([h_bins, ch_mean, ch_slope], dim=-1))

        if channel_positions is not None and channel_positions.dim() >= 2:
            pos = channel_positions.to(device=x.device, dtype=x.dtype)
            if pos.dim() == 2:
                pos = pos.unsqueeze(0).expand(B, -1, -1)
            mask = torch.isfinite(pos).all(dim=-1, keepdim=True)
            safe_pos = torch.where(mask, pos, torch.zeros_like(pos))
            tokens = tokens + self.pos_mlp(safe_pos) * mask.to(safe_pos.dtype)
        else:
            idx = torch.arange(C, device=x.device).clamp(
                max=self.channel_emb.num_embeddings - 1
            )
            tokens = tokens + self.channel_emb(idx).unsqueeze(0)

        for block in self.spatial_blocks:
            tokens = block(tokens)
        feat_b = self.norm_b(self.pool(tokens))

        if feat_a is None:
            return self.head(feat_b)
        fa = self.norm_a(feat_a)
        fb = feat_b
        if self.training and self.stream_drop_prob > 0.0:
            draw = torch.rand(1, device=x.device).item()
            if draw < self.stream_drop_prob / 2.0:
                fa = torch.zeros_like(fa)
            elif draw < self.stream_drop_prob:
                fb = torch.zeros_like(fb)
        return self.head(self.fuse_proj(torch.cat([fa, fb], dim=-1)))


class ChromoFormer(BaseBrainModelConfig):
    """Nervation-ChromoFormer, a dual-stream decoder for fNIRS windows.

    Parameters
    ----------
    d_model : int
        Width of both streams and of the fusion embedding.
    n_layers : int
        Transformer blocks in Stream B (one block per channel-token sequence).
    n_heads : int
        Attention heads (falls back to 1 when ``d_model`` is not divisible).
    dropout : float
        Dropout in the convolutional, Transformer and fusion blocks.
    n_time_bins : int
        Temporal bins kept per channel by Stream B's adaptive pooling.
    use_conv_stream : bool
        Use Stream A (cross-channel convolutions); ``False`` keeps the
        channel-agnostic Stream B only.
    pretrained_path : str or None
        Optional checkpoint of Stream B weights (a masked-channel
        reconstruction state dict).  Missing keys (Stream A, pooling, head) are
        left at their random initialisation.
    """

    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.3
    n_time_bins: int = 8
    use_conv_stream: bool = True
    pretrained_path: str | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
    ) -> nn.Module:
        net = ChromoFormerNet(
            n_channels=int(n_spatial_locations),
            n_outputs=None if n_outputs is None else int(n_outputs),
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
            n_time_bins=self.n_time_bins,
            use_conv_stream=self.use_conv_stream,
        )
        if self.pretrained_path is not None:
            state = torch.load(
                self.pretrained_path, map_location="cpu", weights_only=True
            )
            missing, unexpected = net.load_state_dict(state, strict=False)
            if unexpected or len(missing) == len(net.state_dict()):
                raise RuntimeError(
                    f"{self.pretrained_path}: unexpected {unexpected}, "
                    f"missing {list(missing)[:5]}"
                )
        return net


__all__ = ["ChromoFormer", "ChromoFormerNet"]
