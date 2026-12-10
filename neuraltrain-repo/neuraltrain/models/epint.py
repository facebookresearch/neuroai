# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel

from .common import FourierResample, real_channels


class _EpiNTWindows(nn.Module):
    """Runs a braindecode ``EpiNT`` on every ``n_times``-sample window of its
    input, with zero padding masked.

    The input is optionally resampled, then padded to whole windows with each
    channel's mean, as the reference pads its short epochs.  A channel that is
    zero over the input is padding (``channel_order: per_recording`` zero-pads a
    batch to its widest recording) and is masked through ``ch_mask``.  EpiNT's
    pooled feature, averaged over windows, goes through ``final_layer``.  With
    ``encoder_only`` the output is instead the patch tokens of the windows, one
    after the other, ``(B, n_chans, n_windows * n_patches, embed_dim)``.
    """

    def __init__(self, model: nn.Module, encoder_only: bool, resample: nn.Module | None):
        super().__init__()
        self.model = model
        self.encoder_only = encoder_only
        self.resample = resample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real = real_channels(x)
        if self.resample is not None:
            x = self.resample(x)
        n_times: int = self.model.n_times  # type: ignore[assignment]
        n_windows = -(-x.shape[-1] // n_times)
        ch_mask = None if bool(real.all()) else real.repeat_interleave(n_windows, dim=0)
        pad_shape = (*x.shape[:-1], n_windows * n_times - x.shape[-1])
        x = torch.cat([x, x.mean(dim=-1, keepdim=True).expand(pad_shape)], dim=-1)
        # shape: (B * n_windows, C, n_times)
        windows = x.unflatten(-1, (n_windows, n_times)).transpose(1, 2).flatten(0, 1)
        features = self.model(windows, return_features=True, ch_mask=ch_mask)
        if self.encoder_only:
            # shape: (B, n_windows, C, n_patches, D)
            tokens = features["tokens"].unflatten(0, (-1, n_windows))
            return tokens.transpose(1, 2).flatten(2, 3)
        pooled = features["features"].unflatten(0, (-1, n_windows)).mean(dim=1)
        return self.model.get_submodule("final_layer")(pooled)


class NtEpiNT(BaseBrainDecodeModel):
    """Config for the braindecode EpiNT model.

    Input at a rate other than ``encoder_frequency`` is resampled to it in the
    forward pass.  The pretrained path keeps the checkpoint's ``n_times``
    (3072): EpiNT's LayerNorms span the patch axis.  The model is wrapped in
    :class:`_EpiNTWindows`, so it reads any channel count and window length.
    Without ``n_outputs`` the head is replaced by an identity and the model
    returns EpiNT's patch tokens, zero for padded channels.

    Parameters
    ----------
    encoder_frequency : float or None
        Rate the encoder reads, 1024 Hz for the released checkpoint; ``None``
        feeds the input as is.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.EpiNT"
    encoder_frequency: float | None = 1024.0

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
        encoder_only = n_outputs is None
        if encoder_only:
            build_kwargs["n_outputs"] = 1
        model = self._construct(**build_kwargs)
        if encoder_only:
            model.final_layer = nn.Identity()
        return _EpiNTWindows(model, encoder_only, resample)
