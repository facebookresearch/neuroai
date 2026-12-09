# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper of braindecode's MEG-XL (Jayalath & Parker Jones, ICML 2026)."""

import typing as tp

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from neuraltrain.models.base import BaseBrainDecodeModel
from neuraltrain.models.common import INVALID_POS_VALUE, full_fp32

_FREQUENCY = 50.0
_REVISION = "0446ce5d77d0d0297e59e3a536b2e44f30815eb5"  # braindecode/megxl-pretrained
_UPSTREAM_REVISION = "79838987b0fea6bd55bb9b4cccbe1e6f59e97362"  # pnpl/MEG-XL
#: batch x sensors x time tokens beyond which fine-tuning recomputes the blocks in the
#: backward pass: 64 windows on 306 sensors take 34 GiB in fp32 at 1 s, 61 GiB at 2 s
_CHECKPOINT_ABOVE_TOKENS = 64 * 306 * 5


def _block(block: tp.Any, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """braindecode's ``_SpatialTemporalBlock``, its spatial attention restricted to
    ``valid`` channels."""
    if valid is None:
        return block(x)
    B, C, T, D = x.shape
    h = block.pre_attn_norm(x)
    attn = block.spatial_attn
    xs = h[..., D // 2 :].transpose(1, 2).reshape(B * T, C, D // 2)
    q, k, v = (
        t.unflatten(-1, (attn.n_head, -1)).transpose(1, 2)
        for t in attn.qkv(xs).split(attn.n_dim, dim=-1)
    )
    keep = valid[:, None].expand(B, T, C).reshape(B * T, 1, 1, C)
    dropout = attn.dropout if attn.training else 0.0
    xs = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=dropout)
    xs = attn.proj(xs.transpose(1, 2).flatten(2)).view(B, T, C, -1).transpose(1, 2)
    xt = block.time_attn(h[..., : D // 2].reshape(B * C, T, D // 2)).view(B, C, T, -1)
    x = x + torch.cat([xs, xt], dim=-1)
    return x + block.ff(block.pre_ff_norm(x))


class _MegXlEncoder(nn.Module):
    """braindecode's ``MEGXL.encode`` on each sample's own sensors, with
    position-less channels masked out and zeroed, and the frozen tokenizer in IEEE
    fp32 (its argmax flips under bf16 or TF32)."""

    def __init__(self, model: tp.Any) -> None:
        super().__init__()
        model.final_layer = nn.Identity()
        self.model = model

    def forward(self, meg: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        """``(B, C, T)`` at 50 Hz and ``MegChannelPositions(coil_class_source=
        "coil_type")`` rows to ``(B, C, ceil(T / 12), latent_dim)`` features."""
        from braindecode.models.megxl import _fourier_features  # heavy

        m = self.model
        if channel_positions.shape[-1] != 8:
            raise ValueError(
                f"MEG-XL takes MegChannelPositions rows (8 features), got shape "
                f"{tuple(channel_positions.shape)}."
            )
        valid = (channel_positions != INVALID_POS_VALUE).any(dim=-1)
        with torch.no_grad(), full_fp32(meg.device.type):
            codes = m.tokenize(meg.float())  # (B, C, T', n_q)
        x = m.rvq_projector(m.quantizer.embed(codes).flatten(3))
        weight = valid.unsqueeze(-1).type_as(x)
        n_valid = weight.sum(dim=1, keepdim=True)
        xyz = channel_positions[..., :3]
        xyz = (xyz - (xyz * weight).sum(dim=1, keepdim=True) / n_valid) * weight
        xyz = xyz / (3 * xyz.square().sum(dim=(1, 2), keepdim=True) / n_valid).sqrt()
        sensor = (
            m.position_projector(_fourier_features(xyz, m.position_freqs))
            + m.orientation_projector(
                _fourier_features(channel_positions[..., 3:6], m.orientation_freqs)
            )
            + m.sensor_type_layer((channel_positions[..., 6] == 1).long())  # magnetometer
        )
        x = x + sensor.unsqueeze(2)
        mask = None if bool(valid.all()) else valid
        recompute = (
            torch.is_grad_enabled()
            and x.shape[:3].numel() > _CHECKPOINT_ABOVE_TOKENS
            and any(p.requires_grad for p in m.blocks.parameters())
        )
        for block in m.blocks:
            if recompute:
                x = checkpoint(_block, block, x, mask, use_reentrant=False)
            else:
                x = _block(block, x, mask)
        return x * valid[:, :, None, None]


_RENAMES = (
    ("tokenizer.encoder.model.", "encoder."),
    (".conv.conv.", ".conv."),
    ("tokenizer.quantizer.vq.", "quantizer."),
    ("._codebook.embed", ".codebook"),
    ("criss_cross_transformer.layers.", "blocks."),
    (".ff.layer.0.", ".ff.0."),
    (".ff.layer.2.", ".ff.3."),
    ("_fourier_emb.B", "_freqs"),
)


def _convert_upstream(
    state: dict[str, torch.Tensor], model: nn.Module
) -> dict[str, torch.Tensor]:
    """An upstream MEG-XL Lightning ``state_dict`` on braindecode's ``MEGXL`` keys, as
    braindecode's own conversion (``convert.py`` of ``braindecode/megxl-pretrained``)."""
    dropped = ("tokenizer.decoder.", "biocodec_embedding_", "mask_token", "output_head.")
    # recomputed below, or the quantizer's EMA training state
    derived = (
        "rope_embedding_layer.rotate",
        "_codebook.inited",
        "_codebook.cluster_size",
        "_codebook.embed_avg",
    )
    out = {}
    for key, value in state.items():
        if not key.startswith(dropped) and not key.endswith(derived):
            for old, new in _RENAMES:
                key = key.replace(old, new)
            out[key] = value
    for key, value in model.state_dict().items():
        if key.endswith("rope_embedding_layer.rotate"):  # recomputed, as upstream
            freqs = out[key.replace("rotate", "freqs")]
            angles = torch.outer(torch.arange(value.shape[0]).type_as(freqs), freqs)
            out[key] = torch.view_as_real(torch.polar(torch.ones_like(angles), angles))
    return out


class NtMegXl(BaseBrainDecodeModel):
    """braindecode's MEG-XL encoder, see :class:`_MegXlEncoder`.

    Parameters
    ----------
    from_pretrained_name : str or None
        ``"braindecode/megxl-pretrained"``: ``meg-xl-med-v2.ckpt``.
    upstream_checkpoint : str or None
        Checkpoint of the authors' ``pnpl/MEG-XL`` to convert instead, e.g. the
        paper's ``"meg-xl-med.ckpt"``.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.MEGXL"
    upstream_checkpoint: tp.Literal["meg-xl-med.ckpt", "meg-xl-med-v2.ckpt"] | None = None

    def build(self, frequency: float | None = None) -> nn.Module:  # type: ignore[override]
        if frequency not in (None, _FREQUENCY):
            raise ValueError(f"MEG-XL takes {_FREQUENCY} Hz, got {frequency}.")
        # placeholder montage: _MegXlEncoder embeds each sample's sensors
        chs = [
            {
                "ch_name": "M",
                "kind": 1,
                "coil_type": 3024,
                "loc": np.r_[0.1, np.zeros(10), 1.0],
            }
        ]
        revision = {"revision": _REVISION} if self.from_pretrained_name else {}
        model = self._construct(chs_info=chs, n_outputs=1, **revision)
        if self.upstream_checkpoint is not None:
            from huggingface_hub import hf_hub_download  # heavy optional dependency

            path = hf_hub_download(
                "pnpl/MEG-XL", self.upstream_checkpoint, revision=_UPSTREAM_REVISION
            )
            state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
            missing, unexpected = model.load_state_dict(
                _convert_upstream(state, model), strict=False
            )
            if unexpected or set(missing) != {"final_layer.weight", "final_layer.bias"}:
                raise RuntimeError(
                    f"MEG-XL checkpoint mismatch: {missing=}, {unexpected=}"
                )
        return _MegXlEncoder(model)
