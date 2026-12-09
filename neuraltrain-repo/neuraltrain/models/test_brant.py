# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import pytest
import torch

from . import test_models
from .brant import NtBrant

_N_CHANS = 4
_PATCH_SIZE = 32
_N_PATCHES = 4
_N_TIMES = _PATCH_SIZE * _N_PATCHES
_EMBED_DIM = 16
_ENCODER_SHAPE = (_N_CHANS, _N_PATCHES, _EMBED_DIM)

_TINY_BRANT_KWARGS = dict(
    patch_size=_PATCH_SIZE,
    embed_dim=_EMBED_DIM,
    ffn_dim=32,
    temporal_n_layers=1,
    spatial_n_layers=1,
    n_heads=2,
)


def _build(n_outputs: int | None, **overrides):
    overrides.setdefault("kwargs", _TINY_BRANT_KWARGS)
    return NtBrant(**overrides).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=n_outputs,
    )


def test_encoder_only_returns_brant_features():
    model = _build(None).eval()
    reference = _build(1).eval()
    reference.load_state_dict(model.state_dict(), strict=False)

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        tokens = reference.model(x, return_features=True)["tokens"]
        torch.testing.assert_close(model(x), tokens)


def test_pretrained_build_forwards_shapes(tmp_path):
    saved = braindecode.models.Brant(
        n_chans=_N_CHANS, n_times=_N_TIMES, n_outputs=2, **_TINY_BRANT_KWARGS
    )
    saved.save_pretrained(tmp_path)
    n_chans, n_times = _N_CHANS + 2, _N_TIMES + _PATCH_SIZE // 2

    model = NtBrant(from_pretrained_name=str(tmp_path)).build(
        n_spatial_locations=n_chans, n_temporal_samples=n_times
    )

    state = model.model.state_dict()
    for name, tensor in saved.state_dict().items():
        if not name.startswith("final_layer."):
            torch.testing.assert_close(state[name], tensor, msg=name)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, n_chans, n_times))
    assert out.shape == (2, n_chans, _N_PATCHES, _EMBED_DIM)


@pytest.fixture
def saved_brant(tmp_path):
    saved = braindecode.models.Brant(
        n_chans=_N_CHANS, n_times=_N_TIMES, n_outputs=2, **_TINY_BRANT_KWARGS
    )
    saved.save_pretrained(tmp_path)
    return tmp_path, saved.state_dict()


@pytest.mark.parametrize("n_times", [_PATCH_SIZE // 3, 2 * _PATCH_SIZE])
def test_pretrained_build_keeps_the_leading_positions(saved_brant, n_times):
    path, saved_state = saved_brant
    n_patches = max(n_times // _PATCH_SIZE, 1)

    model = NtBrant(from_pretrained_name=str(path)).build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=n_times
    )

    positions = "temporal_encoder.input_embedding.positional_encoding"
    loaded = model.model.state_dict()
    torch.testing.assert_close(loaded[positions], saved_state[positions][:n_patches])
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, n_times))
    assert out.shape == (2, _N_CHANS, n_patches, _EMBED_DIM)


@pytest.mark.parametrize("pretrained", [False, True])
def test_short_window_is_read_as_a_zero_padded_patch(saved_brant, pretrained):
    path, _ = saved_brant
    config = (
        NtBrant(from_pretrained_name=str(path))
        if pretrained
        else NtBrant(kwargs=_TINY_BRANT_KWARGS)
    )
    short = config.build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=_PATCH_SIZE // 2
    )
    full = config.build(n_spatial_locations=_N_CHANS, n_temporal_samples=_PATCH_SIZE)
    full.load_state_dict(short.state_dict())

    x = torch.randn(2, _N_CHANS, _PATCH_SIZE // 2)
    with torch.no_grad():
        expected = full.eval()(torch.cat([x, torch.zeros_like(x)], dim=-1))
        torch.testing.assert_close(short.eval()(x), expected)


def test_pretrained_build_rejects_windows_past_the_checkpoint(saved_brant):
    path, _ = saved_brant
    with pytest.raises(ValueError, match="holds 4 temporal positions"):
        NtBrant(from_pretrained_name=str(path)).build(
            n_spatial_locations=_N_CHANS, n_temporal_samples=5 * _PATCH_SIZE
        )


PRETRAINED_NAME = "braindecode/brant-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    checkpoint_n_times, n_chans = 22500, 3
    model = NtBrant(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=n_chans, n_temporal_samples=checkpoint_n_times
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, n_chans, checkpoint_n_times))
    assert out.shape == (1, n_chans, 15, 2048)
