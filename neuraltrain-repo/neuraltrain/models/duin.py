# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel, RequiredBuildField

from .common import FourierResample


class _Resampled(nn.Module):
    def __init__(self, resample: FourierResample, model: nn.Module):
        super().__init__()
        self.resample = resample
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(self.resample(x))


class NtDuIN(BaseBrainDecodeModel):
    """Config for the braindecode Du-IN model.

    Input at a rate other than ``encoder_frequency`` is resampled to it in the
    forward pass, ahead of the model.  Forwards ``n_times`` and ``sfreq`` (after
    resampling) from the build context.  Each Hub checkpoint fits its subject's 10
    channels, so other montages need a channel adapter with 10 outputs.
    Without ``n_outputs`` the flattening and the head are replaced by
    identities, so the model returns the encoder tokens, ``(B, n_patches,
    embed_dim)``; ``aggregation: "flatten"`` feeds the probe what Du-IN's head
    reads.

    Parameters
    ----------
    pretrained_filename : str or None
        Checkpoint file of ``from_pretrained_name`` to load, e.g. one subject's;
        ``None`` loads the repository's default file.
    encoder_frequency : float or None
        Rate the encoder reads, 1000 Hz for the released checkpoints; ``None``
        feeds the input as is.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.DuIN"
    required_fields: tp.ClassVar[list[RequiredBuildField]] = ["n_times", "sfreq"]
    pretrained_filename: str | None = None
    encoder_frequency: float | None = 1000.0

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
        build_kwargs["n_outputs"] = 1 if encoder_only else n_outputs

        if self.pretrained_filename is not None:
            build_kwargs["filename"] = self.pretrained_filename
        model = self._construct(**build_kwargs)
        if encoder_only:
            model.flatten = nn.Identity()
            model.head_hidden = nn.Identity()
            model.final_layer = nn.Identity()
        return model if resample is None else _Resampled(resample, model)
