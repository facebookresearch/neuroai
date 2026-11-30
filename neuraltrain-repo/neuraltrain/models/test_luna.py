# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import pytest
import torch

from .luna import NtLuna, _LunaEncoderWrapper

_N_CHANS = 4
_N_TIMES = 120
_PATCH_SIZE = 40
_N_OUTPUTS = 3

_TINY_LUNA_KWARGS = dict(
    patch_size=_PATCH_SIZE,
    num_queries=2,
    embed_dim=16,
    depth=1,
    num_heads=2,
    mlp_ratio=2.0,
)


def _make_luna(n_outputs: int = _N_OUTPUTS):
    return braindecode.models.LUNA(
        n_outputs=n_outputs,
        n_chans=_N_CHANS,
        n_times=_N_TIMES,
        **_TINY_LUNA_KWARGS,
    )


def test_wrapper_mapping():
    wrapper = _LunaEncoderWrapper(_make_luna())
    mapping = wrapper.mapping

    for v in mapping.values():
        assert v.startswith("model."), f"Expected 'model.' prefix, got {v!r}"
    # the checkpoint's misspelled key
    assert (
        mapping["cross_attn.temparature"]  # codespell:ignore temparature
        == "model.cross_attn.temperature"
    )


def test_build_classification():
    cfg = NtLuna(kwargs=_TINY_LUNA_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES, n_outputs=_N_OUTPUTS
    )

    assert isinstance(model, _LunaEncoderWrapper)

    X = torch.randn(2, _N_CHANS, _N_TIMES)
    pos = torch.randn(2, _N_CHANS, 3)
    with torch.no_grad():
        out = model(X, channel_positions=pos)
        without_positions = model(X[:1])
    assert out.shape == (2, _N_OUTPUTS)
    assert without_positions.shape == (1, _N_OUTPUTS)


@pytest.mark.parametrize("n_times", [120, 90])  # aligned on patches, padded
def test_build_encoder_only(n_times):
    num_queries = _TINY_LUNA_KWARGS["num_queries"]
    embed_dim = _TINY_LUNA_KWARGS["embed_dim"]

    cfg = NtLuna(kwargs=_TINY_LUNA_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=n_times, n_outputs=None
    )

    assert isinstance(model, _LunaEncoderWrapper)
    assert isinstance(model.model.final_layer, torch.nn.Identity)

    X = torch.randn(1, _N_CHANS, n_times)
    pos = torch.randn(1, _N_CHANS, 3)
    with torch.no_grad():
        out = model(X, channel_positions=pos)

    n_patches = -(-n_times // _PATCH_SIZE)
    assert out.shape == (1, n_patches, num_queries * embed_dim)
