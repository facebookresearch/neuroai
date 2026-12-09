# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper for BrainOmni (Xiao et al., NeurIPS 2025)."""

import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel
from neuraltrain.models.common import (
    INVALID_POS_VALUE,
    MEG_COIL_CLASSES,
    MEG_POSITION_FEATURES,
    full_fp32,
)

_EEG, _MAG, _GRAD = 0, 1, 2  # BrainOmni sensor types
# std floors per sensor type as released, for inputs in SI units
_STD_EPS = {_EEG: 1e-5, _MAG: 1e-13, _GRAD: 1e-13}
_MEG_FEATURES = MEG_POSITION_FEATURES
_MNE_GRAD = MEG_COIL_CLASSES.index("grad")


def _sensors(channel_positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, C, 6)`` position and coil direction, and ``(B, C)`` BrainOmni sensor type.

    As released, CTF and KIT axial gradiometers are gradiometers although MNE
    types them ``"mag"``: a ``"mag"`` channel is a magnetometer only next to
    planar gradiometers (MEGIN).
    """
    xyz = channel_positions[..., :3]
    if channel_positions.shape[-1] == 3:
        sensor_type = torch.full(xyz.shape[:2], _EEG, device=xyz.device)
        return torch.cat([xyz, torch.zeros_like(xyz)], dim=-1), sensor_type
    if channel_positions.shape[-1] != _MEG_FEATURES:
        raise ValueError(
            "BrainOmni needs 3-D EEG positions (ChannelPositions) or MEG positions, "
            "coil directions and classes (MegChannelPositions), got "
            f"channel_positions of shape {tuple(channel_positions.shape)}."
        )
    planar = channel_positions[..., 6 + _MNE_GRAD] == 1
    is_mag = ~planar & planar.any(dim=1, keepdim=True)
    return channel_positions[..., :6], torch.where(is_mag, _MAG, _GRAD)


def _normalize(
    x: torch.Tensor, valid: torch.Tensor, sensor_type: torch.Tensor
) -> torch.Tensor:
    """Per sensor type, average-reference ``x`` over its channels, then divide by one std."""
    out = torch.zeros_like(x)
    for kind, eps in _STD_EPS.items():
        mask = (valid & (sensor_type == kind)).unsqueeze(-1).to(x.dtype)  # (B, C, 1)
        n_chans = mask.sum(dim=1, keepdim=True).clamp(min=1)
        centred = (x - (x * mask).sum(dim=1, keepdim=True) / n_chans) * mask
        # zero mean after re-referencing, so the population std is the RMS
        var = centred.square().sum(dim=(1, 2), keepdim=True) / (n_chans * x.shape[-1])
        out = out + centred / (var.sqrt() + eps)
    return out


def _sensor_geometry(
    sensors: torch.Tensor, valid: torch.Tensor, sensor_type: torch.Tensor
) -> torch.Tensor:
    """``(B, C, 6)`` geometry as released: positions centered and rescaled per modality."""
    xyz = torch.zeros_like(sensors[..., :3])
    for group in (sensor_type == _EEG, sensor_type != _EEG):
        mask = (valid & group).unsqueeze(-1).to(xyz.dtype)
        n_chans = mask.sum(dim=1, keepdim=True).clamp(min=1)
        centred = sensors[..., :3] - (sensors[..., :3] * mask).sum(1, True) / n_chans
        centred = centred * mask
        scale = (3 * centred.square().sum(dim=(1, 2), keepdim=True) / n_chans).sqrt()
        xyz = xyz + centred / torch.where(scale > 0, scale, torch.ones_like(scale))
    return torch.cat([xyz, sensors[..., 3:]], dim=-1)


class _BrainOmniEncoder(nn.Module):
    """Runs a braindecode ``BrainOmni`` on per-sample sensors.

    Mirrors ``BrainOmni.encode`` (``BrainTokenizer.tokenize`` included), except
    that the sensor embedding is computed per sample and position-less channels
    are masked out of the channel attention.  The tokenizer stays frozen and in
    eval mode, so its codebooks are never EMA-updated.
    """

    # a braindecode BrainOmni, typed Any as mypy cannot see its submodules
    def __init__(self, model: tp.Any) -> None:
        super().__init__()
        model.final_layer = nn.Identity()
        del model.blocks[-1]  # pretrained but unused downstream, as released
        del model.tokenizer.final_layer  # decoder, only for reconstruction
        model.tokenizer.eval()
        self.model = model

    def train(self, mode: bool = True) -> "_BrainOmniEncoder":
        super().train(mode)
        self.model.tokenizer.eval()
        return self

    def _tokenize(
        self,
        x: torch.Tensor,
        geometry: torch.Tensor,
        sensor_type: torch.Tensor,
        valid: torch.Tensor,
    ):
        tokenizer = self.model.tokenizer
        encoder = tokenizer.encoder
        window = tokenizer.window_length
        step = int(window * (1 - self.model.overlap_ratio))
        x = F.pad(x, (0, max(window - x.shape[-1], 0)))
        if step < window:  # overlap pads the last window, as released
            x = F.pad(x, (0, -(x.shape[-1] - window) % step))
        x = x.unfold(-1, window, step)  # (B, C, n_windows, window)
        batch, chans, n_windows, _ = x.shape

        sensors = tokenizer.sensor_embed(geometry, sensor_type)
        feat = encoder.seanet_encoder(x.reshape(-1, 1, window))
        dim, n_steps = feat.shape[1:]
        # (B C W) D t -> (B W t) C D
        feat = feat.reshape(batch, chans, n_windows, dim, n_steps).permute(0, 2, 4, 1, 3)
        feat = feat.reshape(-1, chans, dim)
        sensors = sensors.repeat_interleave(n_windows * n_steps, dim=0)

        solution = encoder.backwardsolution
        heads = solution.n_head
        neuros = encoder.neuros.type_as(feat).expand(feat.shape[0], -1, -1)
        q, k, v = (
            t.unflatten(-1, (heads, -1)).transpose(1, 2)
            for t in (neuros, encoder.k_proj(feat + sensors), solution.v(feat))
        )
        keep = valid.repeat_interleave(n_windows * n_steps, dim=0)[:, None, None, :]
        sources = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        sources = solution.proj(sources.transpose(1, 2).flatten(2))
        # (B W t) S D -> B S W t D
        sources = sources.reshape(batch, n_windows, n_steps, -1, dim)
        quantized, _, _ = tokenizer.quantizer(sources.permute(0, 3, 1, 2, 4))
        return quantized.flatten(2, 3)  # (B, n_neuro, n_tokens, emb_dim)

    def forward(self, x: torch.Tensor, channel_positions: torch.Tensor) -> torch.Tensor:
        valid = (channel_positions != INVALID_POS_VALUE).any(dim=-1)
        sensors, sensor_type = _sensors(channel_positions)
        geometry = _sensor_geometry(sensors, valid, sensor_type)
        with torch.no_grad(), full_fp32(x.device.type):  # bf16, TF32 flip the codes
            x = _normalize(x.float(), valid, sensor_type)
            feat = self._tokenize(x, geometry.float(), sensor_type, valid)
        neuros = self.model.tokenizer.encoder.neuros.detach().to(feat.dtype)
        h = self.model.projection(feat + neuros[None, :, None])
        for block in self.model.blocks:
            h = block(h)
        # (B, n_neuro, n_tokens, lm_dim), as BrainOmni.encode: one lm_dim token
        # per source and time step, so an attentive probe pools lm_dim tokens
        # rather than n_neuro * lm_dim ones (a 16x wider, ~256x larger AttentivePool)
        return F.normalize(h, p=2.0, dim=-1, eps=1e-6)


class NtBrainOmni(BaseBrainDecodeModel):
    """Config for the braindecode BrainOmni model.

    Extends :class:`BaseBrainDecodeModel` with:

    1. **Channel handling** -- the sensor geometry is embedded per sample from
       the batch's ``channel_positions``
       (:class:`~neuralset.extractors.ChannelPositions` for EEG,
       :class:`~neuralset.extractors.MegChannelPositions` for MEG), and
       channels without a position are masked out of the tokenizer's
       channel-to-source attention.  The montage is therefore not fixed at
       build time: the checkpoint's ``chs_info`` only satisfies braindecode's
       constructor.
    2. **Preprocessing** -- per sensor type (EEG, magnetometer, gradiometer),
       each segment is re-referenced to the average of its channels, then
       divided by one standard deviation over these channels and all samples
       (``sensortype_wise_normalize`` in the authors' code).
    3. **Encoder-only output** -- the classification head and the last
       transformer block are dropped, as released, and the L2-normalized
       source tokens are returned as ``(B, n_neuro, n_tokens, lm_dim)``, the
       layout of ``BrainOmni.encode`` (see :class:`_BrainOmniEncoder`).
       ``aggregation: mean`` averages over sources and time into ``lm_dim``
       features, where the released head reads the ``n_neuro * lm_dim``
       time-averaged source features; ``aggregation: flatten`` keeps every
       source apart.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.BrainOmni"

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        return _BrainOmniEncoder(self._construct())
