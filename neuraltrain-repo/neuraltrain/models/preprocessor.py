# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch
from pydantic import Field
from torch import nn

from .base import BaseModelConfig
from .common import INVALID_POS_VALUE


class OnTheFlyPreprocessor(BaseModelConfig):
    """Module to apply common preprocessing steps on-the-fly, inside an nn.Module.

    Parameters
    ----------
    ptp_threshold :
        If provided, channels with a ptp higher are considered bad. If `update_ch_pos` is True,
        their positions will be set to `common.INVALID_POS_VALUE`, otherwise the amplitude
        of bad channels are replaced by 0.
    scaler :
        Scaling strategy to apply to the input. If provided as a float, the amplitude will be
        multiplied by this value. If "RobustScaler" or "StandardScaler", the input data will be
        scaled along the dimensions specified by `scale_dim`. If "QuantileAbsScaler", each
        channel is divided by the ``scaler_quantile``-th percentile of its absolute value;
        this is the robust per-channel scaling used by the BIOT model (Yang et al., NeurIPS 2023).
        If "MinMaxScaler", each channel is linearly rescaled to [-1, 1] across the time
        dimension (dim=-1).
    scale_dim :
        Dimensions along which to apply scaling (see `scaler`). If None, scale along all
        dimensions.
    scaler_quantile :
        Quantile for ``"QuantileAbsScaler"`` mode (default 0.95, i.e. 95th percentile).
        Ignored when ``scaler`` is not ``"QuantileAbsScaler"``.
    clamp :
        If provided, clamp input to the range [-clamp, clamp].
    update_ch_pos :
        If True, update channel positions of bad channels above `ptp_threshold`.
    min_temporal_samples :
        If provided, right-pad the time axis with zeros up to this length. Models
        whose patch size is fixed by a pretrained checkpoint (e.g. REVE's
        ``Linear(200, 512)``) cannot tokenize a shorter window at all; padding on
        the right leaves the trigger aligned with the patch start. Applied after
        scaling, so the padding stays at zero rather than being recentred, and
        the real samples keep the statistics they were scaled by. No-op when the
        input is already at least this long.
    """

    ptp_threshold: float | None = None
    scaler: (
        float
        | tp.Literal[
            "RobustScaler", "StandardScaler", "QuantileAbsScaler", "MinMaxScaler"
        ]
        | None
    ) = None
    scale_dim: int | list[int] | None = None
    scaler_quantile: float = Field(default=0.95, ge=0.0, le=1.0)
    clamp: float | None = None
    update_ch_pos: bool = True
    min_temporal_samples: int | None = None

    def model_post_init(self, __context):
        super().model_post_init(__context)
        if self.scaler == "RobustScaler" and isinstance(self.scale_dim, list):
            raise NotImplementedError(
                "Robust scaling with multiple scale_dim is not supported."
            )

    def build(self) -> "OnTheFlyPreprocessorModel":
        return OnTheFlyPreprocessorModel(self)


class OnTheFlyPreprocessorModel(nn.Module):
    """``nn.Module`` implementation of :class:`OnTheFlyPreprocessor`."""

    def __init__(self, config: OnTheFlyPreprocessor) -> None:
        super().__init__()

        self.ptp_threshold = config.ptp_threshold
        self.scaler = config.scaler
        self.scale_dim = config.scale_dim
        self.scaler_quantile = config.scaler_quantile
        self.clamp = config.clamp
        self.update_ch_pos = config.update_ch_pos
        self.min_temporal_samples = config.min_temporal_samples

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        **kwargs: tp.Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Preprocess the input tensor in-place (clone first).

        Parameters
        ----------
        x : Tensor
            Input of shape ``(B, C, T)``.
        channel_positions : Tensor or None
            Electrode coordinates of shape ``(B, C, D)``.  Updated in-place
            when *update_ch_pos* is True and bad channels are detected.

        Returns
        -------
        tuple of (Tensor, Tensor or None)
            Preprocessed tensor and (possibly updated) channel positions.
        """
        x_out = x.clone()
        ch_pos_out = channel_positions.clone() if channel_positions is not None else None

        if self.ptp_threshold is not None:
            mask = (x_out.max(dim=-1)[0] - x_out.min(dim=-1)[0]) > self.ptp_threshold
            if self.update_ch_pos:
                if ch_pos_out is None:
                    raise ValueError(
                        "valid channel_positions must be provided if update_ch_pos is True."
                    )
                ch_pos_out[mask] = INVALID_POS_VALUE
            else:
                x_out[mask] = 0.0

        if isinstance(self.scaler, float):
            x_out = x_out * self.scaler
        elif self.scaler == "RobustScaler":
            # torch.quantile takes float32 and float64 only
            x_q = x_out.to(torch.promote_types(x_out.dtype, torch.float32))
            stats = x_q.quantile(
                torch.tensor([0.25, 0.5, 0.75], device=x_q.device, dtype=x_q.dtype),
                dim=self.scale_dim,  # type: ignore
                keepdim=True,
            ).to(x_out.dtype)
            loc, iqr = stats[1], stats[2] - stats[0]
            iqr = torch.where(iqr == 0.0, 1.0, iqr)  # avoid division by zero
            x_out = (x_out - loc) / iqr
        elif self.scaler == "StandardScaler":
            x_out = x_out - x_out.mean(dim=self.scale_dim, keepdim=True)
            std = x_out.std(dim=self.scale_dim, keepdim=True)
            std = torch.where(std == 0.0, 1.0, std)  # out of place: std's grad needs it
            x_out = x_out / std
        elif self.scaler == "QuantileAbsScaler":
            q = torch.quantile(
                x_out.abs().to(torch.promote_types(x_out.dtype, torch.float32)),
                self.scaler_quantile,
                dim=self.scale_dim,  # type: ignore
                keepdim=True,
            ).to(x_out.dtype)
            q = torch.where(q == 0.0, 1.0, q)
            x_out = x_out / q
        elif self.scaler == "MinMaxScaler":
            x_min = x_out.amin(dim=-1, keepdim=True)
            x_max = x_out.amax(dim=-1, keepdim=True)
            denom = x_max - x_min
            denom = torch.where(denom == 0.0, 1.0, denom)
            x_out = 2.0 * (x_out - x_min) / denom - 1.0

        if self.clamp is not None:
            x_out = x_out.clamp(-self.clamp, self.clamp)

        if self.min_temporal_samples is not None:
            pad = self.min_temporal_samples - x_out.shape[-1]
            if pad > 0:
                x_out = nn.functional.pad(x_out, (0, pad))

        return x_out, ch_pos_out
