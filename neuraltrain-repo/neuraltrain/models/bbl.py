# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Neuraltrain wrapper of braindecode's BBL (Jayalath et al., ICML 2025)."""

import typing as tp

import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainDecodeModel

_REVISION = "5a19a369e02d7e5adaa3277f50b9828ca82266e7"  # braindecode/bbl-pretrained


class _BblEncoder(nn.Module):
    """braindecode's ``BBL`` encoder sequence ``(B, ceil(T / 32), 512)``, on the
    projector's dataset slot 0 (Cam-CAN, the only one pretrained), without the
    subject embedding (undefined for held-out subjects) and head."""

    def __init__(self, model: tp.Any) -> None:
        super().__init__()
        conv = model.projector[2]
        dim = conv.out_channels // model.n_datasets
        model.projector[2] = nn.Conv1d(conv.in_channels, dim, 3, stride=2, padding=1)
        model.projector[2].load_state_dict(
            {"weight": conv.weight[:dim], "bias": conv.bias[:dim]}
        )
        del model.subject_embedding, model.final_layer, model.split_datasets
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # zero-padded to n_sensors; the projector rejects wider inputs
        x = F.pad(x, (0, 0, 0, max(self.model.n_sensors - x.shape[1], 0)))
        return self.model.encoder(self.model.projector(x)).transpose(1, 2)


class NtBbl(BaseBrainDecodeModel):
    """braindecode's BBL encoder, see :class:`_BblEncoder`.

    ``from_pretrained_name="braindecode/bbl-pretrained"`` loads the official Cam-CAN
    checkpoint.
    """

    _MODEL_CLASS_PATH: tp.ClassVar[str] = "braindecode.models.BBL"

    def build(self, n_spatial_locations: int) -> nn.Module:  # type: ignore[override]
        revision = {"revision": _REVISION} if self.from_pretrained_name else {}
        return _BblEncoder(
            self._construct(n_chans=n_spatial_locations, n_outputs=1, **revision)
        )
