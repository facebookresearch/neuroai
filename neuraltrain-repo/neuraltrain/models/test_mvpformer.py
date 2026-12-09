# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from . import test_models
from .mvpformer import NtMVPFormer, _MVPFormerWrapper

_N_CHANS = 4
_SEGMENT_LEN = 256
_N_SEGMENTS = 4
_N_TIMES = _SEGMENT_LEN * _N_SEGMENTS
_N_OUTPUTS = 3
_D_MODEL = 32
_SFREQ = 256.0
_ENCODER_SHAPE = (_N_CHANS, _N_SEGMENTS, _D_MODEL)

_TINY_MVPFORMER_KWARGS = dict(
    segment_len=_SEGMENT_LEN,
    d_model=_D_MODEL,
    n_layers=1,
    n_heads=4,
    n_head_kv=2,
    d_inner=64,
)


def _build(n_outputs: int | None, **overrides):
    overrides.setdefault("kwargs", _TINY_MVPFORMER_KWARGS)
    return NtMVPFormer(**overrides).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=n_outputs,
        frequency=_SFREQ,
    )


def test_build_encoder_only_all_segments():
    model = _build(None, output_segments="all").eval()
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert out.shape == (2, _N_CHANS, _N_SEGMENTS, _D_MODEL)


@pytest.mark.parametrize("n_outputs", [None, _N_OUTPUTS])
def test_feeds_each_sample_its_real_channels_up_to_max_channels(n_outputs):
    kwargs = {**_TINY_MVPFORMER_KWARGS, "max_channels": _N_CHANS}
    model = (
        NtMVPFormer(kwargs=kwargs, output_segments="last")
        .build(
            n_spatial_locations=_N_CHANS + 2,
            n_temporal_samples=_N_TIMES,
            n_outputs=n_outputs,
            frequency=_SFREQ,
        )
        .eval()
    )

    x = torch.randn(2, _N_CHANS + 2, _N_TIMES)
    x[0, _N_CHANS - 1] = 0.0  # sample 0 has one channel fewer, padded by per_recording
    with torch.no_grad():
        out = model(x)
        torch.testing.assert_close(out[:1], model(x[:1, : _N_CHANS - 1]))
        torch.testing.assert_close(out[1:], model(x[1:, :_N_CHANS]))


def test_last_segment_is_tail_of_all_segments():
    all_model = _build(None, output_segments="all").eval()
    last_model = _MVPFormerWrapper(all_model.model, "last").eval()

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        torch.testing.assert_close(last_model(x), all_model(x)[:, :, -1].mean(dim=1))


@pytest.mark.parametrize("pooling", ["mean", "concat"])
def test_channel_pooling_matches_braindecode_features(pooling):
    kwargs = {**_TINY_MVPFORMER_KWARGS, "pooling": pooling}
    model = _build(None, output_segments="last", kwargs=kwargs).eval()

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        features = model.model(x, return_features=True)["features"]
        torch.testing.assert_close(model(x), features)


@pytest.mark.parametrize(
    "output_segments, pooling, n_chans, match",
    [
        ("all", "concat", _N_CHANS, "ch_mask needs pooling='mean'"),
        ("last", "concat", _N_CHANS - 1, "pooling='concat' sizes the head"),
    ],
)
def test_rejects_a_batch_its_output_cannot_hold(output_segments, pooling, n_chans, match):
    kwargs = {**_TINY_MVPFORMER_KWARGS, "pooling": pooling}
    model = _build(None, output_segments=output_segments, kwargs=kwargs).eval()

    x = torch.randn(2, n_chans, _N_TIMES)
    x[0, -1] = 0.0
    with pytest.raises(ValueError, match=match):
        model(x)


def test_encoder_only_keeps_classification_head_intact():
    model = _build(None).eval()

    with torch.no_grad():
        assert model.model(torch.randn(2, _N_CHANS, _N_TIMES)).shape == (2, 1)


PRETRAINED_NAME = "braindecode/mvpformer-s-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    checkpoint_segment_len, checkpoint_sfreq = 2560, 512.0
    model = NtMVPFormer(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=checkpoint_segment_len,
        n_outputs=_N_OUTPUTS,
        frequency=checkpoint_sfreq,
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    model.eval()
    with torch.no_grad():
        x = torch.randn(2, _N_CHANS, checkpoint_segment_len)
        assert model(x).shape == (2, _N_OUTPUTS)
