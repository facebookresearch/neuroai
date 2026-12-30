# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrainCodes (Avramidis et al., 2026), ported from microsoft/BrainCodes."""

import hashlib
import math
import typing as tp
from pathlib import Path

import pydantic
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import INVALID_POS_VALUE, weights_cache

# released checkpoints, at the revisions this port follows
_BRAINCODES_URL = (
    "https://github.com/microsoft/BrainCodes/raw/"
    "b075ec094633f0cc5293681030d1e00dc1cb9e18/weights/braincodes.pt"
)
_BRAINCODES_SHA256 = "f173669f2924e425a78d1b89ef4464464bdee70239250d6382e7cd23bb0059c2"
_BIOCODEC_URL = (
    "https://github.com/klean2050/BioCodec-release/raw/"
    "575bf6ea7ae14a34754b217d9b940597a16951bd/biocodec_ckpt.pt"
)
_BIOCODEC_SHA256 = "b8b5c864bd92242a2aa70c414ab1abe23231772dc2f2e39a8f509fdded728af1"


def _download(url: str, sha256: str) -> Path:
    """The file at *url* in the BrainCodes weight cache, downloaded once and checked."""
    path = weights_cache("braincodes") / url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256)
    return path


def _pad1d(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """Reflect padding that also works on inputs shorter than the padding."""
    length = x.shape[-1]
    extra = max(left, right) - length + 1 if length <= max(left, right) else 0
    if extra:
        x = F.pad(x, (0, extra))
    padded = F.pad(x, (left, right), mode="reflect")
    return padded[..., : padded.shape[-1] - extra]


class _NormConv1d(nn.Module):
    def __init__(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(*args, **kwargs))
        self.norm = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class _SConv1d(nn.Module):
    """Causal Conv1d with weight norm and reflect padding (EnCodec's ``SConv1d``)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.conv = _NormConv1d(in_ch, out_ch, kernel_size, stride, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv.conv
        kernel = (conv.kernel_size[0] - 1) * conv.dilation[0] + 1
        stride = conv.stride[0]
        padding = kernel - stride
        n_frames = (x.shape[-1] - kernel + padding) / stride + 1
        extra = (math.ceil(n_frames) - 1) * stride + (kernel - padding) - x.shape[-1]
        return self.conv(_pad1d(x, padding, extra))


class _SLSTM(nn.Module):
    def __init__(self, dim: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dim, dim, num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(2, 0, 1)
        y, _ = self.lstm(x)
        return (y + x).permute(1, 2, 0)


class _ResnetBlock(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ELU(alpha=1.0),
            _SConv1d(dim, dim, kernel_size=3, dilation=dilation),
            nn.ELU(alpha=1.0),
            _SConv1d(dim, dim, kernel_size=1),
        )
        self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.block(x)


class _SEANetEncoder(nn.Module):
    """BioCodec's encoder: 3 strided stages (2, 2, 3) of 2 residual blocks, then an LSTM."""

    def __init__(
        self,
        dimension: int = 128,
        n_filters: int = 32,
        ratios: tuple[int, ...] = (2, 2, 3),
    ) -> None:
        super().__init__()
        self.dimension = dimension
        layers: list[nn.Module] = [_SConv1d(1, n_filters, 3)]
        mult = 1
        for ratio in ratios:
            for j in range(2):
                layers.append(_ResnetBlock(mult * n_filters, dilation=2**j))
            layers += [
                nn.ELU(alpha=1.0),
                _SConv1d(
                    mult * n_filters,
                    2 * mult * n_filters,
                    kernel_size=2 * ratio,
                    stride=ratio,
                ),
            ]
            mult *= 2
        layers += [
            _SLSTM(mult * n_filters),
            nn.ELU(alpha=1.0),
            _SConv1d(mult * n_filters, dimension, 3),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _Codebook(nn.Module):
    embed: torch.Tensor

    def __init__(self, dim: int, codebook_size: int) -> None:
        super().__init__()
        self.register_buffer("embed", torch.zeros(codebook_size, dim))


class _VectorQuantization(nn.Module):
    """One RVQ stage: cosine-similarity nearest code in a projected 16-d space."""

    def __init__(self, dim: int, codebook_dim: int, codebook_size: int) -> None:
        super().__init__()
        self.project_in = nn.Linear(dim, codebook_dim)
        self.project_out = nn.Linear(codebook_dim, dim)
        self._codebook = _Codebook(codebook_dim, codebook_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.project_in(x.transpose(1, 2)), p=2, dim=-1)
        codebook = F.normalize(self._codebook.embed, p=2, dim=1)
        return (z @ codebook.t()).argmax(dim=-1)  # (B, T)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        return self.project_out(F.embedding(indices, self._codebook.embed)).transpose(
            1, 2
        )


class _ResidualVQ(nn.Module):
    layers: tp.Sequence[_VectorQuantization]

    def __init__(self, n_q: int, dim: int, codebook_size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(  # type: ignore[assignment]
            [_VectorQuantization(dim, dim // 8, codebook_size) for _ in range(n_q)]
        )


class _Quantizer(nn.Module):
    def __init__(self, n_q: int = 6, dim: int = 128, codebook_size: int = 256) -> None:
        super().__init__()
        self.vq = _ResidualVQ(n_q, dim, codebook_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, D, T)`` latents -> ``(n_q, B, T)`` code indices."""
        residual, codes = x, []
        for layer in self.vq.layers:
            indices = layer.encode(residual)
            residual = residual - layer.decode(indices)
            codes.append(indices)
        return torch.stack(codes)


class BioCodecTokenizer(nn.Module):
    """Frozen BioCodec encoder + quantizer, applied to each channel independently."""

    def __init__(self, n_q: int = 6, codebook_size: int = 256) -> None:
        super().__init__()
        self.n_q, self.codebook_size = n_q, codebook_size
        self.encoder = _SEANetEncoder()
        self.quantizer = _Quantizer(n_q, self.encoder.dimension, codebook_size)

    def load_released(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = {
            k.replace("_orig_mod.", ""): v
            for k, v in ckpt.get("model_state_dict", ckpt).items()
        }
        # the decoder and the codebooks' training state are not used for encoding
        training_state = (
            "._codebook.inited",
            "._codebook.cluster_size",
            "._codebook.embed_avg",
        )
        state = {
            k: v
            for k, v in state.items()
            if not k.startswith("decoder.") and not k.endswith(training_state)
        }
        self.load_state_dict(state, strict=True)

    def train(self, mode: bool = True) -> "BioCodecTokenizer":
        return super().train(False)  # frozen: always in eval mode

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, C, t)`` signal -> ``(B, C, T, n_q)`` code indices."""
        b, c, t = x.shape
        codes = self.quantizer.encode(self.encoder(x.reshape(b * c, 1, t)))
        return codes.permute(1, 2, 0).reshape(b, c, -1, self.n_q)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _RoPE(nn.Module):
    """Cached ``(cos, sin)`` tables of rotary time positions."""

    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(
        self, n: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._cached
        if cached is None or cached[0].shape[0] < n or cached[0].device != device:
            # tensors created in inference mode cannot be used in training
            with torch.inference_mode(False):
                t = torch.arange(n, device=device, dtype=torch.float32)
                freqs = torch.outer(t, self.inv_freq.to(device))
                emb = torch.cat((freqs, freqs), dim=-1)
                cached = (emb.cos(), emb.sin())
            self._cached = cached
        return cached[0][:n].to(dtype), cached[1][:n].to(dtype)


class _TimeAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, rope: _RoPE, dropout: float) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.rope = rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, t, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        cos, sin = self.rope(t, x.device, x.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(out.transpose(1, 2).reshape(b, t, d))


class _ChannelAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, c, d = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, c, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q = q * cos[None] + _rotate_half(q) * sin[None]
        k = k * cos[None] + _rotate_half(k) * sin[None]
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(out.transpose(1, 2).reshape(b, c, d))


def _feedforward(d_model: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, hidden, bias=False),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, d_model, bias=False),
        nn.Dropout(dropout),
    )


class _TimeLayer(nn.Module):
    """Pre-LN transformer layer over time."""

    def __init__(
        self, d_model: int, n_heads: int, hidden: int, dropout: float, rope: _RoPE
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _TimeAttention(d_model, n_heads, rope, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = _feedforward(d_model, hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.ln1(x)))
        return x + self.ff(self.ln2(x))


class _ChannelLayer(nn.Module):
    """Pre-LN transformer layer over channels, positioned by RoPE-Mixed rotations."""

    def __init__(self, d_model: int, n_heads: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _ChannelAttention(d_model, n_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = _feedforward(d_model, hidden, dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.ln1(x), cos, sin))
        return x + self.ff(self.ln2(x))


class _ChannelRoPEMixed(nn.Module):
    """RoPE-Mixed (Heo et al., 2024): learned 3D frequency vectors per head and pair."""

    def __init__(self, n_heads: int, head_dim: int, base: float = 100.0) -> None:
        super().__init__()
        n_pairs = head_dim // 2
        mag = base ** (-torch.arange(n_pairs, dtype=torch.float32) / n_pairs)
        dirs = F.normalize(torch.randn(n_heads, n_pairs, 3), dim=-1)
        self.freqs = nn.Parameter(dirs * mag[None, :, None])

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angle = torch.einsum("hpa,ca->hcp", self.freqs, coords.to(self.freqs.dtype))
        emb = torch.cat([angle, angle], dim=-1)  # (H, C, head_dim)
        return emb.cos(), emb.sin()


class _Block(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, hidden: int, dropout: float, rope: _RoPE
    ) -> None:
        super().__init__()
        self.time_tr = nn.Sequential(
            *[_TimeLayer(d_model, n_heads, hidden, dropout, rope) for _ in range(2)]
        )
        self.chan_tr = nn.ModuleList([_ChannelLayer(d_model, n_heads, hidden, dropout)])

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, c, t, d = x.shape
        x = self.time_tr(x.reshape(b * c, t, d)).view(b, c, t, d)
        xc = x.permute(0, 2, 1, 3).reshape(b * t, c, d)
        for layer in self.chan_tr:
            xc = layer(xc, cos, sin)
        return xc.view(b, t, c, d).permute(0, 2, 1, 3)


class _Hourglass(nn.Module):
    """Three time/channel blocks, with time pooled by 2 between them."""

    def __init__(
        self, d_model: int = 128, n_heads: int = 8, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.pool_factors = (2, 2)
        rope = _RoPE(d_model // n_heads)
        self.blocks = nn.ModuleList(
            [_Block(d_model, n_heads, 4 * d_model, dropout, rope) for _ in range(3)]
        )
        self.ups = nn.ModuleList(
            [
                nn.ConvTranspose1d(d_model, d_model, kernel_size=f, stride=f)
                for f in (2, 2)
            ]
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin)
            if i < len(self.pool_factors):
                b, c, t, d = x.shape
                y = F.avg_pool1d(
                    x.permute(0, 1, 3, 2).reshape(b * c, d, t),
                    self.pool_factors[i],
                    self.pool_factors[i],
                    ceil_mode=True,
                )
                x = y.reshape(b, c, d, -1).permute(0, 1, 3, 2)
        return x


class BrainCodesBackbone(nn.Module):
    """Code embeddings, hourglass and output norm of the released BrainCodes model."""

    def __init__(
        self, n_q: int = 6, codebook_size: int = 256, d_code: int = 16, d_model: int = 128
    ) -> None:
        super().__init__()
        self.code_embs = nn.ModuleList(
            [nn.Embedding(codebook_size, d_code) for _ in range(n_q)]
        )
        self.in_proj = nn.Linear(n_q * d_code, d_model)
        self.chan_rope = _ChannelRoPEMixed(8, d_model // 8)
        self.backbone = _Hourglass(d_model)
        self.norm = nn.LayerNorm(d_model)

    def load_released(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        # pretraining-only entries: the tokenizer copy, the heads and the mask embedding
        state = {
            k: v
            for k, v in state.items()
            if not k.startswith(("tokenizer.", "heads."))
            and k != "mask_emb"
            and not k.split(".")[0].endswith("_head")
        }
        self.load_state_dict(state, strict=True)

    def forward(self, codes: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """``(B, C, T, n_q)`` codes and ``(C, 3)`` coordinates -> ``(B, C, T / 4, D)``
        normalized bottleneck."""
        emb = torch.cat([e(codes[..., i]) for i, e in enumerate(self.code_embs)], dim=-1)
        cos, sin = self.chan_rope(coords)
        return self.norm(self.backbone(self.in_proj(emb), cos, sin))


def _center_and_scale(pos: torch.Tensor) -> torch.Tensor:
    """``(C, 3)`` positions centered and scaled to the unit ball, as in pretraining."""
    pos = pos - pos.mean(dim=0, keepdim=True)
    radius = pos.norm(dim=1).max()
    return pos / radius if radius > 0 else pos


def position_code(
    coords: torch.Tensor, n_tokens: int, n_freqs: int = 8, n_time: int = 16
) -> torch.Tensor:
    """Fixed code ``(C, n_tokens, 6 * n_freqs + n_time)`` of each channel's position
    (sin / cos of ``pi * 2^k * coordinate``) and each token's index in time."""
    freqs = 2.0 ** torch.arange(n_freqs, device=coords.device, dtype=coords.dtype)
    ang = torch.pi * coords[..., None] * freqs
    space = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).flatten(1)
    t = torch.arange(n_tokens, device=coords.device, dtype=coords.dtype)[:, None]
    rate = 100.0 ** (
        -torch.arange(0, n_time, 2, device=coords.device, dtype=coords.dtype) / n_time
    )
    time = torch.cat([torch.sin(t * rate), torch.cos(t * rate)], dim=-1)
    c = coords.shape[0]
    return torch.cat(
        [space[:, None].expand(c, n_tokens, -1), time[None].expand(c, n_tokens, -1)],
        dim=-1,
    )


class BrainCodesEncoder(nn.Module):
    """BrainCodes on NeuralBench batches: ``(B, C, t)`` signal at 250 Hz and ``(B, C, 3)``
    channel positions -> ``(B, C', n_tokens, steps_per_token * 128 [+ 64])`` tokens.

    Channels without a position are dropped. Codec codes are cached per window.
    """

    def __init__(
        self,
        tokenizer: BioCodecTokenizer,
        backbone: BrainCodesBackbone,
        steps_per_token: int = 5,
        position_code: bool = True,
        code_cache_gb: float = 16.0,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.backbone = backbone
        self.steps_per_token = steps_per_token
        self.position_code = position_code
        self.code_cache_gb = code_cache_gb
        self._codes: dict[bytes, torch.Tensor] = {}
        self._codes_bytes = 0
        for p in self.tokenizer.parameters():
            p.requires_grad_(False)

    def _tokenize(self, x: torch.Tensor) -> torch.Tensor:
        if self.code_cache_gb <= 0:
            return self.tokenizer(x)
        flat = x.detach().to("cpu", torch.float32).contiguous().numpy()
        keys = [hashlib.blake2b(w.tobytes(), digest_size=16).digest() for w in flat]
        missing = [i for i, k in enumerate(keys) if k not in self._codes]
        new: torch.Tensor | None = None
        if missing:
            new = self.tokenizer(x[missing])
            for i, code in zip(missing, new.to("cpu", torch.uint8)):
                if self._codes_bytes < self.code_cache_gb * 1e9:
                    self._codes[keys[i]] = code
                    self._codes_bytes += code.numel()
            if len(missing) == len(keys):
                return new
        if all(k in self._codes for k in keys):
            return torch.stack([self._codes[k] for k in keys]).to(x.device, torch.long)
        return self.tokenizer(x)  # cache full: recompute the batch

    def _sync_mode(self) -> None:
        # a frozen backbone (probe phase, frozen presets) runs without dropout
        trainable = any(p.requires_grad for p in self.backbone.parameters())
        self.backbone.train(self.training and trainable)

    def _encode(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        coords = _center_and_scale(pos)
        grid = self.backbone(self._tokenize(x), coords)  # (B, C, T_b, D)
        b, c, t, d = grid.shape
        k = self.steps_per_token
        n_tok = max(1, round(t / k))
        grid = F.adaptive_avg_pool1d(
            grid.permute(0, 1, 3, 2).reshape(b * c, d, t), n_tok * k
        )
        tokens = (
            grid.reshape(b, c, d, n_tok, k)
            .permute(0, 1, 3, 4, 2)
            .reshape(b, c, n_tok, k * d)
        )
        if self.position_code:
            code = position_code(coords.to(tokens.dtype), n_tok).to(tokens.dtype)
            tokens = torch.cat([tokens, code[None].expand(b, -1, -1, -1)], dim=-1)
        return tokens

    def forward(
        self, x: torch.Tensor, channel_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        if channel_positions is None:
            raise ValueError("BrainCodes needs channel_positions to place its channels")
        self._sync_mode()
        placed = ~(channel_positions == INVALID_POS_VALUE).all(dim=-1)
        pos = channel_positions.to(x.dtype)
        montages, inverse = torch.unique(pos, dim=0, return_inverse=True)
        if len(montages) == 1:
            keep = placed[0]
            return self._encode(x[:, keep], montages[0][keep])
        # montages of different sizes: each keeps its own placed channels; the other
        # slots stay all-zero tokens, which the probes mask as padding
        out: torch.Tensor | None = None
        for i in range(len(montages)):
            idx = (inverse == i).nonzero(as_tuple=True)[0]
            keep = placed[idx[0]]
            h = self._encode(x[idx][:, keep], montages[i][keep])
            if out is None:
                out = h.new_zeros((x.shape[0], x.shape[1], *h.shape[2:]))
            out[idx[:, None], keep.nonzero(as_tuple=True)[0][None]] = h
        assert out is not None
        return out


class NtBrainCodes(BaseBrainModelConfig):
    """BrainCodes with its released weights.

    Parameters
    ----------
    steps_per_token : int
        Bottleneck steps (5.2 per second) concatenated, in order, into one token per
        channel: 5 gives tokens of about 1 s.
    position_code : bool
        Append to each token a fixed code of its electrode's 3D position (Fourier
        features, 48 values) and its index in time (16 values).
    code_cache_gb : float
        Memory for the per-window cache of codec codes; ``0`` recomputes them.
    pretrained : bool
        Load the released checkpoints (else a random initialization, for tests).
    """

    steps_per_token: pydantic.PositiveInt = 5
    position_code: bool = True
    code_cache_gb: float = 16.0
    pretrained: bool = True

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
    ) -> nn.Module:
        del n_spatial_locations, n_temporal_samples, n_outputs  # any montage, any length
        tokenizer = BioCodecTokenizer()
        backbone = BrainCodesBackbone()
        if self.pretrained:
            tokenizer.load_released(_download(_BIOCODEC_URL, _BIOCODEC_SHA256))
            backbone.load_released(_download(_BRAINCODES_URL, _BRAINCODES_SHA256))
        return BrainCodesEncoder(
            tokenizer,
            backbone,
            steps_per_token=self.steps_per_token,
            position_code=self.position_code,
            code_cache_gb=self.code_cache_gb,
        )
