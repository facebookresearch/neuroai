# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Port of Brain-OF (Guo et al., NeurIPS 2026), a joint fMRI / EEG / MEG model.

Adapted from https://github.com/HanningGuo/BrainOF (Apache License 2.0, revision
``7493659034c0aa289b5bea7e1dea7f7160b75dce``), whose rotary embedding comes from
https://github.com/lucidrains/rotary-embedding-torch (MIT License).  Only the
encoder of the released masked temporal-frequency modeling (MTFM) checkpoints
is ported: the patch embedding, the any-resolution sampler (ARNESS) that
cross-attends 128 latents to the signal tokens, and the DINT-attention /
sparse mixture-of-experts transformer over these latents.  The reconstruction
decoder, the authors' LoRA layers and the router-bias update (a training-time
load-balancing rule that needs ``torch.distributed``) are dropped; the router
biases stay as pretrained.

Brain-OF has no channel, sensor or modality embedding: every channel (EEG
electrode, MEG sensor or fMRI region) is cut into patches of 64 samples, the
patches are laid out channel-major and told apart by their rotary position
only.  The pretrained weights are released under CC BY-NC 4.0.
"""

import logging
import math
import typing as tp

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

logger = logging.getLogger(__name__)

PATCH_SIZE = 64
N_LATENTS = 128
# first rotary position of the ARNESS latents: past it, signal tokens share
# relative positions with the latents, which pretraining never had
MAX_TOKENS = 2048
_NORM_EPS = 1e-6
# per-channel z-score of datasets/transform.py
_ZSCORE_EPS = 1e-8

# per released checkpoint: (embed_dim, n_layers, n_arness_layers, n_heads,
# n_experts, n_activated_experts), with one shared expert, mlp_ratio 4 and no
# dense layer (models/transformer.py)
_VARIANTS: dict[str, tuple[int, int, int, int, int, int]] = {
    "base": (256, 12, 4, 4, 8, 2),
    "large": (512, 24, 4, 8, 16, 4),
}
_CHECKPOINTS = {
    "base": "brainof_base_50M_A22M.pth",
    "large": "brainof_large_331M_A150M.pth",
}
# Hugging Face revisions of the released checkpoints (the files the README links)
_REVISIONS = {
    "han-ning/Brain-OF-Base": "4ad20e7259e80e01bb921a1d4bc3ed035fa17e5e",
    "han-ning/Brain-OF-Large": "09001ef3bdcd64b138419db62bacb2ded914155b",
}


def _drop_path(p: float) -> nn.Module:
    require("timm")
    from timm.layers import DropPath

    return DropPath(p) if p > 0 else nn.Identity()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    return rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")


class _Rotary(nn.Module):
    """Interleaved rotary embedding over the full head dimension."""

    freqs: torch.Tensor

    def __init__(self, dim: int, theta: float) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        # an nn.Parameter(requires_grad=False) upstream, hence in the checkpoint
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Rotate ``t`` ``(B, H, N, D)`` by positions ``pos`` ``(N,)`` or ``(B, N)``."""
        angles = pos.float().unsqueeze(-1) * self.freqs.float()
        angles = angles.repeat_interleave(2, dim=-1)
        if angles.ndim == 3:
            angles = angles.unsqueeze(1)  # broadcast over heads
        with torch.autocast(device_type=t.device.type, enabled=False):
            out = t.float() * angles.cos() + _rotate_half(t.float()) * angles.sin()
        return out.type(t.dtype)


def _lambda_init(depth: int) -> float:
    return 0.8 - 0.6 * math.exp(-0.3 * depth)


class _DintMixin(nn.Module):
    """Shared parameters and read-out of DINT attention (arXiv 2501.17486)."""

    def _init_dint(self, dim: int, depth: int, n_heads: int, theta: float) -> None:
        if dim % (2 * n_heads):
            raise ValueError(f"dim={dim} must be divisible by 2 * n_heads={2 * n_heads}")
        self.n_heads = n_heads
        head_dim = dim // n_heads // 2
        self.scale = head_dim**-0.5
        self.lambda_init = _lambda_init(depth)
        self.lambda_qk = nn.Parameter(torch.zeros(4 * head_dim).normal_(mean=0, std=0.1))
        self.rope = _Rotary(head_dim, theta)
        self.head_norm = nn.RMSNorm(2 * head_dim, eps=_NORM_EPS)
        self.proj = nn.Linear(dim, dim)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """``q``, ``k``: ``(B, 2H, N, D/2)`` split heads; ``v``: ``(B, H, N, D)``."""
        batch, _, n_queries, _ = q.shape
        v = torch.repeat_interleave(v, dim=1, repeats=2)
        lambda_q, lambda_k = rearrange(self.lambda_qk, "(c1 c2 d) -> c1 c2 d", c1=2, c2=2)
        lambda_value = (lambda_q * lambda_k).sum(dim=-1).exp()
        lambda_full = lambda_value[0] - lambda_value[1] + self.lambda_init
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scale)
        x = rearrange(x, "b (h t) n d -> t b h n d", t=2)
        # the integral term: every query also reads the mean over queries
        x = lambda_full * x[0].mean(dim=-2, keepdim=True) + x[0] - lambda_full * x[1]
        x = self.head_norm(x).transpose(1, 2).reshape(batch, n_queries, -1)
        return self.proj(x)


class _ArnessAttention(_DintMixin):
    """DINT cross-attention of the latents to the signal tokens and themselves."""

    def __init__(self, dim: int, depth: int, n_heads: int) -> None:
        super().__init__()
        self._init_dint(dim, depth, n_heads, theta=10000)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        latents: torch.Tensor,
        token_mask: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_latents, dim = latents.shape
        latent_pos = MAX_TOKENS + torch.arange(n_latents, device=x.device)
        latent_pos = latent_pos.expand(batch, n_latents)
        kv_input = torch.cat((x, latents), dim=-2)
        n_kv = kv_input.shape[1]
        k, v = (
            self.to_kv(kv_input)
            .reshape(batch, n_kv, 2, self.n_heads, dim // self.n_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q = self.to_q(latents).reshape(batch, n_latents, self.n_heads, -1).transpose(1, 2)
        q = rearrange(q, "b h n (c1 c2) -> b (h c1) n c2", c1=2)
        k = rearrange(k, "b h n (c1 c2) -> b (h c1) n c2", c1=2)
        q = self.rope(q, latent_pos)
        k = self.rope(k, torch.cat((pos_ids, latent_pos), dim=-1))
        # every latent is valid: only the signal tokens are masked
        keep = torch.cat((token_mask, token_mask.new_ones(batch, n_latents)), dim=-1)
        attn_bias = torch.zeros(batch, 1, 1, n_kv, dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(
            ~keep[:, None, None], torch.finfo(torch.float16).min
        )
        return self._attend(q, k, v, attn_bias)


class _DintAttention(_DintMixin):
    """DINT self-attention over the latents."""

    def __init__(self, dim: int, depth: int, n_heads: int) -> None:
        super().__init__()
        self._init_dint(dim, depth, n_heads, theta=1000)  # short sequence of 128
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, n_tokens, dim = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(batch, n_tokens, 3, self.n_heads, dim // self.n_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q = rearrange(q, "b h n (c1 c2) -> b (h c1) n c2", c1=2)
        k = rearrange(k, "b h n (c1 c2) -> b (h c1) n c2", c1=2)
        pos = torch.arange(n_tokens, device=x.device)
        return self._attend(self.rope(q, pos), self.rope(k, pos), v, None)


class _FeedForward(nn.Module):
    """SwiGLU feed-forward, as an expert of :class:`_SparseMoE`."""

    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 32) -> None:
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1g = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.w1g(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * x)


class _Router(nn.Module):
    """Sigmoid top-k router with the auxiliary-loss-free bias of pretraining."""

    probs_correction_bias: torch.Tensor

    def __init__(self, dim: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(dim, n_experts, bias=False)
        self.register_buffer("probs_correction_bias", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.gate.weight.float())
        # the bias only picks the experts; it does not weight them
        indices = (logits.sigmoid() + self.probs_correction_bias).topk(self.top_k)[1]
        weights = F.logsigmoid(logits).gather(1, indices).softmax(dim=-1)
        return weights.type_as(x), indices


class _SparseMoE(nn.Module):
    """Routed experts plus one shared expert."""

    def __init__(self, dim: int, hidden_dim: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.router = _Router(dim, n_experts, top_k)
        self.experts = nn.ModuleList(
            [_FeedForward(dim, hidden_dim // top_k) for _ in range(n_experts)]
        )
        self.shared_experts = _FeedForward(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        weights, indices = self.router(x)
        y = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            rows, slot = torch.where(indices == i)
            if rows.numel():
                y = y.index_add(0, rows, expert(x[rows]) * weights[rows, slot, None])
        return (y + self.shared_experts(x)).reshape(shape)


class _LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((1, 1, dim), init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _ArnessBlock(nn.Module):
    def __init__(
        self, dim: int, depth: int, n_heads: int, moe: tuple[int, int], drop_path: float
    ):
        super().__init__()
        self.norm_1 = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.norm_latents = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.attn = _ArnessAttention(dim, depth, n_heads)
        self.ls1 = _LayerScale(dim, 1e-3)
        self.drop_path = _drop_path(drop_path)
        self.ffn = _SparseMoE(dim, 4 * dim, *moe)
        self.norm_2 = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.ls2 = _LayerScale(dim, 1e-3)

    def forward(
        self,
        x: torch.Tensor,
        latents: torch.Tensor,
        token_mask: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.attn(self.norm_1(x), self.norm_latents(latents), token_mask, pos_ids)
        latents = latents + self.drop_path(self.ls1(attn))
        return latents + self.drop_path(self.ls2(self.ffn(self.norm_2(latents))))


class _Arness(nn.Module):
    """Any-Resolution Neural Signal Sampler: signal tokens to 128 latents."""

    def __init__(
        self,
        dim: int,
        n_layers: int,
        n_heads: int,
        moe: tuple[int, int],
        dpr: list[float],
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(N_LATENTS, dim))
        self.ARNESSLayers = nn.ModuleList(
            [_ArnessBlock(dim, i, n_heads, moe, dpr[i]) for i in range(n_layers)]
        )

    def forward(
        self, x: torch.Tensor, token_mask: torch.Tensor, pos_ids: torch.Tensor
    ) -> torch.Tensor:
        latents = self.latents.expand(x.shape[0], -1, -1)
        for layer in self.ARNESSLayers:
            latents = layer(x, latents, token_mask, pos_ids)
        return latents


class _DintBlock(nn.Module):
    def __init__(
        self, dim: int, depth: int, n_heads: int, moe: tuple[int, int], drop_path: float
    ):
        super().__init__()
        self.norm_1 = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.attn = _DintAttention(dim, depth, n_heads)
        self.ls1 = _LayerScale(dim, 1e-3)
        self.drop_path = _drop_path(drop_path)
        self.ffn = _SparseMoE(dim, 4 * dim, *moe)
        self.norm_2 = nn.RMSNorm(dim, eps=_NORM_EPS)
        self.ls2 = _LayerScale(dim, 1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.ls1(self.attn(self.norm_1(x))))
        return x + self.drop_path(self.ls2(self.ffn(self.norm_2(x))))


class _TemporalConv(nn.Module):
    """Patch embedding: three convolutions along each 64-sample patch."""

    def __init__(self, n_filters: int) -> None:
        super().__init__()
        for i, n_in in enumerate((1, n_filters, n_filters), start=1):
            conv = nn.Conv2d(n_in, n_filters, kernel_size=(1, 3), padding=(0, 1))
            self.add_module(f"conv{i}", conv)
            self.add_module(f"norm{i}", nn.RMSNorm(PATCH_SIZE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)  # (B, 1, N, 64)
        for i in (1, 2, 3):
            x = F.gelu(getattr(self, f"norm{i}")(getattr(self, f"conv{i}")(x)))
        return rearrange(x, "b c n d -> b n (d c)")


class BrainOF(nn.Module):
    """Brain-OF encoder, the ``DintTransformer`` of the authors' code without head.

    Parameters
    ----------
    variant : {"base", "large"}
        Size of the released checkpoint to match.
    normalize : bool
        Z-score each channel over the window (``datasets/transform.py``).
    common_average_reference : bool
        Re-reference each window to the average of its channels first, as
        the authors' EEG preprocessing did.
    drop_path_rate : float
        Stochastic depth, increasing linearly over the layers to this rate
        (0.1 in the authors' fine-tuning configs).
    zero_channels : {"drop", "mask"}
        Positions of the channels left when some are zero over the whole window
        (always masked out). ``"drop"``: the others take consecutive positions,
        as if the zero channels were absent, which fits EEG montages and batch
        padding.  ``"mask"``: every channel keeps the positions of its row,
        which fits a fixed parcellation, where the row is the region's only
        identity (upstream always lays out the 246 regions in label order).
    """

    def __init__(
        self,
        variant: tp.Literal["base", "large"] = "base",
        normalize: bool = True,
        common_average_reference: bool = False,
        drop_path_rate: float = 0.0,
        zero_channels: tp.Literal["drop", "mask"] = "drop",
    ) -> None:
        super().__init__()
        dim, n_layers, n_arness_layers, n_heads, n_experts, top_k = _VARIANTS[variant]
        self.embed_dim = dim
        self.normalize = normalize
        self.common_average_reference = common_average_reference
        self.zero_channels = zero_channels
        moe = (n_experts, top_k)
        self.patch_embed = _TemporalConv(dim // PATCH_SIZE)
        dpr = torch.linspace(0, drop_path_rate, n_arness_layers).tolist()
        self.arness = _Arness(dim, n_arness_layers, n_heads, moe, dpr)
        dpr = torch.linspace(0, drop_path_rate, n_layers).tolist()
        self.DintTransformerEncoder = nn.ModuleList(
            [_DintBlock(dim, i, n_heads, moe, dpr[i]) for i in range(n_layers)]
        )
        # never trained (MTFM skips it), but applied before the released head
        self.norm = nn.RMSNorm(dim, eps=_NORM_EPS)
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        """As upstream, for random-init use: the checkpoint overwrites all of it."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for depth, block in enumerate(
            tp.cast(tp.Iterable[_DintBlock], self.DintTransformerEncoder), 1
        ):
            weights = [block.attn.proj.weight, block.ffn.shared_experts.w2.weight]
            weights += [tp.cast(_FeedForward, e).w2.weight for e in block.ffn.experts]
            for weight in weights:
                weight.div_(math.sqrt(2.0 * depth))

    def tokenize(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(B, C, T)`` signal to channel-major patches, token mask and positions.

        A channel that is zero over the whole window is padding (e.g. a channel
        absent from this recording): its tokens are masked out, and the other
        channels take consecutive positions, as if it had been dropped
        (``zero_channels="drop"``), or keep the positions of their row
        (``zero_channels="mask"``).
        """
        batch, n_chans, n_times = x.shape
        valid = x.abs().amax(dim=-1) > 0  # (B, C)
        n_valid = valid.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
        mask = valid.unsqueeze(-1).to(x.dtype)
        if self.common_average_reference:
            x = (x - (x * mask).sum(dim=1, keepdim=True) / n_valid) * mask
        if self.normalize:
            std = x.std(dim=-1, keepdim=True, correction=0)
            x = (x - x.mean(dim=-1, keepdim=True)) / (std + _ZSCORE_EPS)
        # center the window in whole patches, as datasets/transform.py
        n_missing = -n_times % PATCH_SIZE
        x = F.pad(x, ((n_missing + 1) // 2, n_missing // 2))
        n_patches = x.shape[-1] // PATCH_SIZE
        tokens = x.reshape(batch, n_chans * n_patches, PATCH_SIZE)
        token_mask = valid.repeat_interleave(n_patches, dim=1)
        if self.zero_channels == "drop":
            # each channel's rank among the valid ones sets its positions
            rank = valid.long().cumsum(dim=1) - 1
        else:  # each channel's row sets its positions
            rank = torch.arange(n_chans, device=x.device).expand(batch, -1)
        patch = torch.arange(n_patches, device=x.device)
        pos_ids = rank.unsqueeze(-1) * n_patches + patch
        return tokens, token_mask, pos_ids.reshape(batch, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, C, T)`` signals into ``(B, 128, embed_dim)`` latents.

        The released classifier averages these latents over the 128 tokens
        (``aggregation: mean`` in a downstream wrapper).
        """
        tokens, token_mask, pos_ids = self.tokenize(x)
        h = self.arness(self.patch_embed(tokens), token_mask, pos_ids)
        for block in self.DintTransformerEncoder:
            h = block(h)
        return self.norm(h)


def _convert_state_dict(checkpoint: dict[str, tp.Any]) -> dict[str, torch.Tensor]:
    """Keep the encoder of an upstream MTFM checkpoint, under :class:`BrainOF` names."""
    state = checkpoint.get("model", checkpoint)
    out = {}
    for key, value in state.items():
        if key.startswith(("decoder.", "decoder_norm.", "decoder_proj.")):
            continue  # MTFM reconstruction decoder
        if not key.startswith("encoder."):
            raise KeyError(f"Unexpected Brain-OF checkpoint key: {key}")
        key = key[len("encoder.") :]
        if key.endswith(".router.counts"):
            continue  # expert-load statistics of the last pretraining step
        out[key] = value
    return out


class NtBrainOF(BaseBrainModelConfig):
    """Config for the Brain-OF encoder (encoder-only).

    Feed it through a ``DownstreamWrapperModel``: it returns the 128 latents
    ``(B, 128, embed_dim)``, which ``aggregation: mean`` pools as the released
    classifier does.  Brain-OF reads any number of channels at any sampling
    rate, but was pretrained on EEG and MEG at 200 Hz (190 Hz for Cam-CAN)
    and on fMRI region time series (Brainnetome 246, as
    ``AtlasProjector(atlas="brainnetome246")`` averages them) at the native
    TR, in windows of at most :data:`MAX_TOKENS` tokens (channels x 64-sample
    patches).

    Parameters
    ----------
    variant : {"base", "large"}
        Model size: Base (47.5M parameters, 21.5M active) or Large (331M,
        150M active).
    from_pretrained_name : str or None
        HuggingFace Hub repository of the checkpoint (``"han-ning/Brain-OF-Base"``
        or ``"han-ning/Brain-OF-Large"``).  ``None`` builds a randomly
        initialized model.
    pretrained_filename : str or None
        Checkpoint file in that repository; by default the released one of
        ``variant``.
    normalize, common_average_reference, drop_path_rate, zero_channels :
        See :class:`BrainOF`.
    """

    variant: tp.Literal["base", "large"] = "base"
    from_pretrained_name: str | None = None
    pretrained_filename: str | None = None
    normalize: bool = True
    common_average_reference: bool = False
    drop_path_rate: float = 0.0
    zero_channels: tp.Literal["drop", "mask"] = "drop"

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
    ) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                f"Brain-OF is encoder-only, got n_outputs={n_outputs}; set a "
                "downstream_model_wrapper to add the output head."
            )
        n_tokens = n_spatial_locations * math.ceil(n_temporal_samples / PATCH_SIZE)
        if n_tokens > MAX_TOKENS:
            logger.warning(
                "Brain-OF input of %d channels x %d samples makes %d tokens, more "
                "than the %d it was pretrained on: the last tokens share rotary "
                "positions with the latents.",
                n_spatial_locations,
                n_temporal_samples,
                n_tokens,
                MAX_TOKENS,
            )
        model = BrainOF(
            variant=self.variant,
            normalize=self.normalize,
            common_average_reference=self.common_average_reference,
            drop_path_rate=self.drop_path_rate,
            zero_channels=self.zero_channels,
        )
        if self.from_pretrained_name is not None:
            # heavy optional dependency
            from huggingface_hub import hf_hub_download

            filename = self.pretrained_filename or _CHECKPOINTS[self.variant]
            revision = _REVISIONS.get(self.from_pretrained_name)
            path = hf_hub_download(self.from_pretrained_name, filename, revision=revision)
            logger.info("Loading Brain-OF checkpoint %s", path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(_convert_state_dict(checkpoint))
        return model
