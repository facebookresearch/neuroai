# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from .codebrain import NtCodeBrain, _CodeBrainEncoderWrapper

_N_CHANS = 4
_PATCH_SIZE = 40
_SEQ = 3
_N_TIMES = _PATCH_SIZE * _SEQ
_OUT_CHANNELS = 8

_TINY_KWARGS = dict(
    patch_size=_PATCH_SIZE,
    res_channels=8,
    skip_channels=8,
    out_channels=_OUT_CHANNELS,
    num_res_layers=1,
    s4_lmax=64,
    s4_d_state=8,
)


def test_build_returns_encoder_features() -> None:
    cfg = NtCodeBrain(kwargs=_TINY_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES, n_outputs=2
    )
    assert isinstance(model, _CodeBrainEncoderWrapper)
    with torch.no_grad():
        out = model(torch.randn(1, _N_CHANS, _N_TIMES))
    assert out.shape == (1, _N_CHANS, _SEQ, _OUT_CHANNELS)
