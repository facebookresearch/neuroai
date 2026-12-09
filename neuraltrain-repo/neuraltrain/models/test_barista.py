# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from neuraltrain.models.common import INVALID_POS_VALUE

from . import test_models
from .barista import NtBaRISTA

_N_CHANS = 4
_PATCH_SIZE = 64
_N_PATCHES = 3
_N_TIMES = _PATCH_SIZE * _N_PATCHES
_N_OUTPUTS = 3
_D_MODEL = 16
_SFREQ = 256.0
_PARCELS = [3, 0, 7, 120]
_ENCODER_SHAPE = (_N_CHANS, _N_PATCHES, _D_MODEL)

_TINY_BARISTA_KWARGS = dict(
    spatial_scale="parcels",
    spatial_indices=_PARCELS,
    patch_size=_PATCH_SIZE,
    d_model=_D_MODEL,
    n_layers=1,
    num_heads=2,
    cnn_depth=1,
    pooling="mean",
)
_TINY_COORDS_KWARGS = {
    **_TINY_BARISTA_KWARGS,
    "spatial_scale": "coords",
    "spatial_indices": None,
}


def _build(n_outputs: int | None, frequency: float = _SFREQ, **overrides):
    overrides.setdefault("kwargs", _TINY_BARISTA_KWARGS)
    overrides.setdefault("encoder_frequency", None)
    return NtBaRISTA(**overrides).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=n_outputs,
        frequency=frequency,
    )


def _positions(batch_size: int = 2) -> torch.Tensor:
    # meters, RAS, within BaRISTA's ±100 mm grid
    positions = 0.18 * (torch.rand(_N_CHANS, 3) - 0.5)
    return positions.expand(batch_size, -1, -1).clone()


def test_encoder_only_returns_braindecode_features():
    model = _build(None, standardize=False).eval()

    assert isinstance(model.model.final_layer, torch.nn.Identity)
    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        tokens = model.model(x, return_features=True)["tokens"]
        torch.testing.assert_close(model(x), tokens)
    assert tokens.shape == (2, _N_CHANS, _N_PATCHES, _D_MODEL)


def test_windows_are_standardized_per_channel():
    model = _build(None).eval()

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    scale = torch.rand(2, _N_CHANS, 1) * 50 + 1
    offset = torch.randn(2, _N_CHANS, 1)
    with torch.no_grad():
        torch.testing.assert_close(model(scale * x + offset), model(x))


def test_flat_channel_stays_finite():
    model = _build(None).eval()

    x = torch.randn(1, _N_CHANS, _N_TIMES)
    x[:, 0] = 3.0
    with torch.no_grad():
        assert model(x).isfinite().all()


def test_input_is_resampled_to_encoder_frequency():
    model = _build(None, frequency=_SFREQ / 2, encoder_frequency=_SFREQ).eval()

    assert model.model.n_times == 2 * _N_TIMES
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert model.model.n_patches == 2 * _N_PATCHES
    assert out.shape == (2, _N_CHANS, 2 * _N_PATCHES, _D_MODEL)


def test_coords_read_channel_positions_as_braindecode_reads_chs_info():
    model = _build(None, kwargs=_TINY_COORDS_KWARGS).eval()
    positions = _positions()

    expected = (-1000 * positions[..., [0, 2, 1]]).round() + 100
    torch.testing.assert_close(
        model._coord_indices(torch.zeros(2, _N_CHANS, _N_TIMES), positions),
        expected.long(),
    )
    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        assert not torch.allclose(model(x, positions), model(x, _positions()))


def test_coords_without_positions_raise():
    model = _build(None, kwargs=_TINY_COORDS_KWARGS).eval()

    with pytest.raises(ValueError, match="No spatial indices"):
        model(torch.randn(2, _N_CHANS, _N_TIMES))


def test_samples_read_their_own_montage_with_zero_padding_masked():
    model = _build(None, kwargs=_TINY_COORDS_KWARGS).eval()
    x, positions = torch.randn(2, _N_CHANS, _N_TIMES), _positions()
    positions[1] = _positions(1)[0]
    x[0, -1] = 0.0  # sample 0 has one channel fewer, padded by per_recording
    positions[0, -1] = INVALID_POS_VALUE

    with torch.no_grad():
        out = model(x, positions)
        torch.testing.assert_close(out[:1, :-1], model(x[:1, :-1], positions[:1, :-1]))
        torch.testing.assert_close(out[1:], model(x[1:], positions[1:]))
    assert not out[0, -1].any()


def test_region_scales_ignore_channel_positions():
    model = _build(None).eval()

    x = torch.randn(1, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        torch.testing.assert_close(model(x, _positions(1)), model(x))


def test_explicit_spatial_indices_take_precedence():
    model = _build(None).eval()

    x = torch.randn(1, _N_CHANS, _N_TIMES)
    other = torch.tensor([5, 6, 8, 9])
    with torch.no_grad():
        assert not torch.allclose(model(x), model(x, spatial_indices=other))


PRETRAINED_NAME = "braindecode/BaRISTA-coords"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    data_sfreq, window_s = 512.0, 3.0
    n_times = round(data_sfreq * window_s)
    model = NtBaRISTA(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=n_times,
        n_outputs=_N_OUTPUTS,
        frequency=data_sfreq,
    )
    assert model.model.n_patches == 12, "3 s at 2048 Hz in 512-sample patches"

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, n_times), _positions())
    assert out.shape == (2, _N_OUTPUTS)
