# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

from .common import FourierResample, real_channels


class _BaRISTAWrapper(nn.Module):
    """Runs a braindecode ``BaRISTA`` on each sample's montage, with zero padding
    masked.

    Each window is optionally resampled, then z-scored per channel.  A channel
    that is zero over the window is padding (``channel_order: per_recording``
    zero-pads a batch to its widest recording) and is masked through
    ``ch_mask``, which needs ``pooling="mean"``.  With ``spatial_scale=
    "coords"``, ``channel_positions`` ``(B, n_chans, 3)`` (RAS meters) become
    each sample's coordinate indices; explicit ``spatial_indices`` take
    precedence.  With ``encoder_only`` the output is BaRISTA's tokens instead
    of the head's.
    """

    def __init__(
        self,
        model: nn.Module,
        encoder_only: bool,
        resample: nn.Module | None,
        standardize: bool,
    ):
        super().__init__()
        self.model = model
        self.encoder_only = encoder_only
        self.resample = resample
        self.standardize = standardize

    def _coord_indices(
        self, x: torch.Tensor, channel_positions: torch.Tensor
    ) -> torch.Tensor:
        if channel_positions.shape != (*x.shape[:2], 3):
            raise ValueError(
                f"channel_positions has shape {tuple(channel_positions.shape)}, "
                f"expected {(*x.shape[:2], 3)}; set data.channel_positions to "
                f"n_spatial_dims=3, include_ref_eeg=False"
            )
        coord_bins: int = self.model.coord_bins  # type: ignore[assignment]
        # RAS meters -> (left, inferior, posterior) mm bins, as braindecode's chs_info fallback
        indices = (-1000 * channel_positions[..., [0, 2, 1]]).round() + coord_bins // 2
        return indices.clamp(0, coord_bins - 1).long()

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor | None = None,
        spatial_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        real = real_channels(x)
        ch_mask = None if bool(real.all()) else real
        if self.resample is not None:
            x = self.resample(x)
        if self.standardize:
            std = x.std(dim=-1, keepdim=True, correction=0)
            x = (x - x.mean(dim=-1, keepdim=True)) / torch.where(std > 0, std, 1.0)
        if (
            spatial_indices is None
            and channel_positions is not None
            and self.model.spatial_scale == "coords"
        ):
            spatial_indices = self._coord_indices(x, channel_positions)
        if self.encoder_only:
            return self.model(
                x, spatial_indices=spatial_indices, return_features=True, ch_mask=ch_mask
            )["tokens"]
        return self.model(x, spatial_indices=spatial_indices, ch_mask=ch_mask)


class NtBaRISTA(BaseBrainDecodeModel):
    """Config for the braindecode BaRISTA model.

    Input at a rate other than ``encoder_frequency`` is resampled to it in the
    forward pass, so ``patch_size`` keeps the duration it was pretrained at.
    Forwards ``n_times`` and ``sfreq`` (after resampling) from the build
    context: ``BaRISTA.from_pretrained`` cannot infer ``sfreq`` from ``n_times``
    alone.

    The build context carries no electrode positions, so ``spatial_scale=
    "coords"`` reads them per sample from ``channel_positions``
    (``data.channel_positions`` with ``n_spatial_dims=3`` and
    ``normalize=False``, i.e. meters); ``"parcels"`` and ``"lobes"`` need the
    montage's ``spatial_indices`` in ``kwargs``.  ``pooling`` defaults to
    ``"mean"``, which reads zero-padded batches of any width; braindecode's
    ``"learned"`` ties the read-out to one token grid.  Without ``n_outputs``
    the head is replaced by an identity and the model returns BaRISTA's tokens,
    ``(B, n_chans, n_patches, d_model)``, zero for padded channels.  The pretrained
    weights are released under the USC academic non-commercial license.

    Parameters
    ----------
    encoder_frequency : float or None
        Rate the encoder reads, 2048 Hz for the released checkpoints; ``None``
        feeds the input as is.
    standardize : bool
        Z-score each window per channel, as the reference does per segment.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.BaRISTA"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times", "sfreq"]
    encoder_frequency: float | None = 2048.0
    standardize: bool = True

    def build(
        self,
        n_spatial_locations: int,
        n_temporal_samples: int,
        n_outputs: int | None = None,
        chs_info: list[dict[str, tp.Any]] | None = None,
        frequency: float | None = None,
    ) -> nn.Module:
        resample = FourierResample.between(frequency, self.encoder_frequency)
        if resample is not None:
            n_temporal_samples = resample.n_out(n_temporal_samples)
            frequency = self.encoder_frequency

        build_kwargs = self._bd_shape_kwargs(
            n_spatial_locations=n_spatial_locations,
            n_temporal_samples=n_temporal_samples,
            n_outputs=n_outputs,
            chs_info=chs_info,
            frequency=frequency,
        )
        if "pooling" not in self.kwargs:
            build_kwargs["pooling"] = "mean"
        encoder_only = n_outputs is None
        if encoder_only:
            build_kwargs["n_outputs"] = 1
        model = self._construct(**build_kwargs)
        if encoder_only:
            model.final_layer = nn.Identity()
        return _BaRISTAWrapper(model, encoder_only, resample, self.standardize)
