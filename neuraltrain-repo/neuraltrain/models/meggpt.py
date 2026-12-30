# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper of braindecode's MEG-GPT (Huang et al., Imaging Neuroscience 2026).

NeuralBench maps the sensors to MEG-GPT's 52 parcels with a trainable
``ChannelProjection``, which learns through straight-through gradients of the frozen
tokenizer's argmax.
"""

import math
import typing as tp

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from neuraltrain.models.base import BaseBrainDecodeModel

from .common import full_fp32

_FREQUENCY, _N_PARCELS = 250.0, 52
_CONTEXT, _N_DECODED, _N_WINDOWS = 100, 16, 8  # tokens per window, decoded, windows
_REVISION = "5c49e27c7e70ecb7ca438d640d75031c29ea89d8"  # braindecode/meggpt-pretrained
#: GRU steps (batch x parcels x samples) beyond which cuDNN fails in training (H100:
#: 4.4M fail, 2.78M pass, bf16 or fp32); longer calls run in chunks of half of it
_GRU_MAX_STEPS = 2**31 // (3 * 128 * 2)


def _reflect_pad_left(x: torch.Tensor, n: int) -> torch.Tensor:
    """``np.pad(mode="reflect")`` on the left, which ``F.pad`` caps at the length."""
    while n > 0:
        if x.shape[-1] == 1:
            return F.pad(x, (n, 0), mode="replicate")
        step = min(n, x.shape[-1] - 1)
        x, n = F.pad(x, (step, 0), mode="reflect"), n - step
    return x


class _MegGptEncoder(nn.Module):
    """braindecode's ``MEGGPT`` on up to 8 windows of 100 tokens ending throughout
    the input, each decoding its last 16, the input's start reflected for context.

    The frozen tokenizer runs in IEEE fp32 (its argmax flips under bf16 or TF32),
    with straight-through gradients.
    """

    def __init__(self, model: tp.Any) -> None:
        super().__init__()
        model.final_layer = nn.Identity()
        self.model = model

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        """One-hot ``(B, C, T, n_codes)`` codes, with the softmax's gradient."""
        tokenizer = self.model.tokenizer
        B, C, T = x.shape
        with full_fp32(x.device.type):
            seqs = x.float().reshape(B * C, T, 1)
            chunks = (
                seqs.split(max(1, _GRU_MAX_STEPS // 2 // T))
                if B * C * T > _GRU_MAX_STEPS
                else [seqs]
            )
            h = torch.cat([tokenizer.rnn(chunk)[0] for chunk in chunks])
            logits = tokenizer.norm(tokenizer.proj(h)) / 0.1
            soft = logits.softmax(dim=-1)
            hard = F.one_hot(logits.argmax(dim=-1), soft.shape[-1]).type_as(soft)
        return (hard + soft - soft.detach()).reshape(B, C, T, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """z-scored parcels ``(B, 52, T)`` at 250 Hz to ``(B, 52, n_windows * 16, 256)``."""
        m = self.model
        B, C, T = x.shape
        if T < _N_DECODED:
            raise ValueError(f"MEG-GPT needs at least {_N_DECODED} samples, got {T}.")
        n = math.ceil(T / _N_DECODED)
        if n <= _N_WINDOWS:
            ends = [min((i + 1) * _N_DECODED, T) for i in range(n)]
        else:
            step = (T - _N_DECODED) / (_N_WINDOWS - 1)
            ends = [_N_DECODED + round(i * step) for i in range(_N_WINDOWS)]
        lead = _CONTEXT - _N_DECODED
        tokens = self.tokenize(_reflect_pad_left(x, lead))
        embedding = m.token_embedding.weight[m.tokenizer.vocab]  # per tokenizer code
        h = (tokens @ embedding).transpose(1, 2)  # (B, lead + T, C, D)
        h = torch.stack([h[:, e - _N_DECODED : e + lead] for e in ends], dim=1).flatten(
            0, 1
        )
        h = m.drop(h + m.time_embedding[:, None] + m.channel_embedding)
        # whenever a backward comes, also through a frozen encoder (in eval mode)
        recompute = torch.is_grad_enabled() and h.requires_grad
        for layer in m.layers:  # as MEGGPT._encode_prepared_tokens
            h = checkpoint(layer, h, use_reentrant=False) if recompute else layer(h)
        return h.reshape(B, len(ends) * _N_DECODED, C, -1).transpose(1, 2)


class NtMegGpt(BaseBrainDecodeModel):
    """braindecode's MEG-GPT encoder, see :class:`_MegGptEncoder`.

    ``from_pretrained_name="braindecode/meggpt-pretrained"`` loads the released
    Cam-CAN ``v0_camcan_rest`` weights.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.MEGGPT"

    def build(  # type: ignore[override]
        self, n_spatial_locations: int, frequency: float | None = None
    ) -> nn.Module:
        if n_spatial_locations != _N_PARCELS:
            raise ValueError(
                f"MEG-GPT takes {_N_PARCELS} parcels, got {n_spatial_locations} "
                f"channels; add a ChannelProjection adapter to {_N_PARCELS} channels."
            )
        if frequency not in (None, _FREQUENCY):
            raise ValueError(f"MEG-GPT takes {_FREQUENCY} Hz, got {frequency}.")
        revision = {"revision": _REVISION} if self.from_pretrained_name else {}
        return _MegGptEncoder(
            self._construct(n_chans=_N_PARCELS, n_outputs=1, **revision)
        )
