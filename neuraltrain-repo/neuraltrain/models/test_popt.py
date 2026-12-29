# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import types

import pytest
import torch

from neuraltrain.models.common import INVALID_POS_VALUE

from . import test_models
from .brainbert import NtBrainBERT
from .mvpformer import NtMVPFormer
from .popt import NtPopulationTransformer, _PopTWrapper

_N_CHANS = 5
_N_TIMES = 24  # PopT reads one feature vector per channel
_N_OUTPUTS = 3
_HIDDEN_DIM = 16
_ENCODER_SHAPE = (1 + _N_CHANS, 1, _HIDDEN_DIM)

_TINY_POPT_KWARGS = dict(hidden_dim=_HIDDEN_DIM, ffn_dim=32, n_layers=1, n_heads=2)


def _build(n_outputs: int | None, **overrides) -> _PopTWrapper:
    overrides.setdefault("kwargs", _TINY_POPT_KWARGS)
    model = NtPopulationTransformer(**overrides).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=n_outputs,
    )
    assert isinstance(model, _PopTWrapper)
    return model.eval()


def _positions(batch_size: int = 2) -> torch.Tensor:
    return (torch.rand(batch_size, _N_CHANS, 3) - 0.5) * 0.14  # meters, within +-70 mm


def _lip(
    positions: torch.Tensor, scale=1000.0, offset=(127.0, 119.0, 122.0)
) -> torch.Tensor:
    return (torch.tensor(offset) - positions[..., [0, 2, 1]] * scale).round().long()


def test_encoder_only_returns_cls_then_electrode_tokens():
    model = _build(None)

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        out = model(x)
        features = model.model(x, return_features=True)
    torch.testing.assert_close(out[:, 0, 0], features["cls_token"])
    torch.testing.assert_close(out[:, 1:], features["tokens"])


def test_channel_positions_become_left_inferior_posterior_integer_coords():
    model = _build(None, coord_scale=100.0, coord_offset=(7.0, 8.0, 9.0))

    x, positions = torch.randn(2, _N_CHANS, _N_TIMES), _positions()
    coords = _lip(positions, scale=100.0, offset=(7.0, 8.0, 9.0))
    with torch.no_grad():
        expected = model.model(x, coords=coords, return_features=True)["tokens"]
        torch.testing.assert_close(model(x, positions)[:, 1:], expected)


def test_unplaced_channels_get_zero_coords():
    model = _build(None)

    x, positions = torch.randn(1, _N_CHANS, _N_TIMES), _positions(1)
    unplaced = [1, 4]
    positions[:, unplaced] = INVALID_POS_VALUE
    coords = _lip(positions)
    coords[:, unplaced] = 0
    with torch.no_grad():
        expected = model.model(x, coords=coords, return_features=True)["tokens"]
        torch.testing.assert_close(model(x, positions)[:, 1:], expected)


def test_default_coords_follow_pretraining_axes():
    model = _build(None)

    steps = torch.eye(3) * 0.01  # 10 mm right, anterior, superior
    coords = model._coords(torch.cat([torch.zeros(1, 3), steps])[None])[0]
    assert coords[0].tolist() == [127, 119, 122]
    assert (coords[1:] - coords[0]).tolist() == [[-10, 0, 0], [0, 0, -10], [0, -10, 0]]


def test_zero_padded_channels_are_ignored():
    model = _build(None)

    x, positions = torch.randn(2, _N_CHANS, _N_TIMES), _positions()
    x[0, -1] = 0.0  # sample 0 has one channel fewer, padded by per_recording
    with torch.no_grad():
        out = model(x, positions)
        torch.testing.assert_close(out[:1, :-1], model(x[:1, :-1], positions[:1, :-1]))
    assert not out[0, -1].any()


def test_summary_runs_with_unplaced_channels():
    from torchinfo import summary

    model = _build(_N_OUTPUTS)
    positions = _positions()
    positions[:, -1] = INVALID_POS_VALUE
    summary(
        model,
        input_data={"x": torch.randn(2, _N_CHANS, _N_TIMES)},
        channel_positions=positions,
        verbose=0,
    )


def test_out_of_table_coords_count_as_unplaced(caplog):
    model = _build(None)

    x, positions = torch.randn(1, _N_CHANS, _N_TIMES), _positions(1)
    positions[:, 2] += 1.0  # 1 m off: outside the table
    coords = _lip(positions)
    coords[:, 2] = 0
    with torch.no_grad():
        expected = model.model(x, coords=coords, return_features=True)["tokens"]
        torch.testing.assert_close(model(x, positions)[:, 1:], expected)
    assert "1 contacts outside PopT's coordinate table" in caplog.text


def test_non_3d_positions_raise():
    model = _build(None)

    with pytest.raises(ValueError, match="3D electrode positions"):
        model(torch.randn(1, _N_CHANS, _N_TIMES), torch.rand(1, _N_CHANS, 6))


def test_pretrained_feature_width_mismatch_raises(monkeypatch):
    cfg = NtPopulationTransformer(from_pretrained_name="some-org/popt")
    monkeypatch.setattr(
        cfg._MODEL_CLASS,
        "from_pretrained",
        lambda *args, **kwargs: types.SimpleNamespace(n_times=768),
    )

    with pytest.raises(ValueError, match="768-dim electrode features"):
        cfg.build(n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES)


_SEGMENT_LEN = 64
_D_MODEL = 32
_TINY_MVPFORMER_KWARGS = dict(
    segment_len=_SEGMENT_LEN, d_model=_D_MODEL, n_layers=1, n_heads=4, n_head_kv=2
)


def _build_on_features(**encoder_overrides) -> _PopTWrapper:
    encoder_overrides.setdefault("output_segments", "last")
    model = NtPopulationTransformer(
        kwargs=_TINY_POPT_KWARGS,
        feature_encoder=NtMVPFormer(kwargs=_TINY_MVPFORMER_KWARGS, **encoder_overrides),
    ).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=2 * _SEGMENT_LEN,
        frequency=256.0,
    )
    assert isinstance(model, _PopTWrapper)
    return model


def test_feature_encoder_feeds_popt():
    model = _build_on_features().eval()
    assert model.features is not None

    x, positions = torch.randn(2, _N_CHANS, 2 * _SEGMENT_LEN), _positions()
    with torch.no_grad():
        features = torch.stack(
            [model.features.encoder(x[:, [i]]) for i in range(_N_CHANS)], dim=1
        )
        expected = model.model(
            features,
            coords=_lip(positions),
            return_features=True,
        )["tokens"]
        torch.testing.assert_close(model(x, positions)[:, 1:], expected)
    assert model.model.n_times == _D_MODEL


def test_feature_encoder_stays_frozen_in_training():
    model = _build_on_features().train()
    assert model.features is not None

    assert not model.features.encoder.training
    assert not any(p.requires_grad for p in model.features.parameters())
    model(torch.randn(2, _N_CHANS, 2 * _SEGMENT_LEN)).sum().backward()
    assert all(p.grad is None for p in model.features.parameters())


def test_channel_spectra_reach_the_feature_encoder():
    encoder = NtBrainBERT(
        kwargs=dict(hidden_dim=_N_TIMES, ffn_dim=32, n_layers=1, n_heads=2),
        encoder_output="features",
    )
    model = NtPopulationTransformer(kwargs=_TINY_POPT_KWARGS, feature_encoder=encoder)
    model = model.build(_N_CHANS, n_temporal_samples=2048, frequency=2048.0).eval()
    assert isinstance(model, _PopTWrapper) and model.features is not None
    x, spectra = torch.randn(2, _N_CHANS, 2048), torch.rand(2, _N_CHANS, 2, 40) + 0.5
    with torch.no_grad():
        encode = model.features.encoder
        per_channel = [encode(x[:, [c]], spectra[:, [c]]) for c in range(_N_CHANS)]
        features = torch.stack(per_channel, dim=1)
        expected = model.model(features, return_features=True)["tokens"]
        torch.testing.assert_close(model(x, channel_spectra=spectra)[:, 1:], expected)


def test_feature_encoder_without_pooled_output_raises():
    with pytest.raises(ValueError, match=r"one \(B, n_features\) embedding per channel"):
        _build_on_features(output_segments="all")


PRETRAINED_NAME = "braindecode/popt-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    model = NtPopulationTransformer(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=768
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    with torch.no_grad():
        out = model.eval()(torch.randn(2, _N_CHANS, 768), _positions())
    assert out.shape == (2, 1 + _N_CHANS, 1, 512)
