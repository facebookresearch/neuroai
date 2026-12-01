# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import pytest
import torch

from .bendr import (
    BENDR_N_EEG_CHANNELS,
    NtBendr,
    _BendrAllTokensWrapper,
)

_N_CHANS = BENDR_N_EEG_CHANNELS + 1  # 19 EEG + 1 amplitude = 20
_N_OUTPUTS = 3
_ENCODER_H = 64

_TINY_BENDR_KWARGS = dict(
    encoder_h=_ENCODER_H,
    contextualizer_hidden=128,
    transformer_layers=1,
    transformer_heads=2,
    enc_width=(3, 2, 2),
    enc_downsample=(3, 2, 2),
    final_layer=False,
)


@pytest.fixture()
def tiny_model():
    model = braindecode.models.BENDR(
        n_chans=_N_CHANS, n_times=256, n_outputs=1, **_TINY_BENDR_KWARGS
    )
    model.eval()
    return model


def _encoder_output_length(n_chans: int, n_times: int) -> int:
    """Run the encoder once to determine its output temporal dimension."""
    model = braindecode.models.BENDR(
        n_chans=n_chans, n_times=n_times, n_outputs=1, **_TINY_BENDR_KWARGS
    )
    model.eval()
    with torch.no_grad():
        encoded = model.encoder(torch.randn(1, n_chans, n_times))
    return encoded.shape[2]


def test_prepare_input(tiny_model):
    wrapper = _BendrAllTokensWrapper(tiny_model)
    x = torch.zeros(1, BENDR_N_EEG_CHANNELS, 128)
    x[0, :3, 0] = torch.tensor([-1.0, 1.0, 0.5])
    out = wrapper._prepare_input(x)
    assert out.shape == (1, _N_CHANS, 128)
    expected = torch.tensor([-1.0, 1.0, 0.5, 0.0])
    torch.testing.assert_close(out[0, :4, 0], expected, msg="min-max must be global")
    out = wrapper._prepare_input(torch.zeros(1, BENDR_N_EEG_CHANNELS, 64))
    assert torch.isfinite(out).all(), "a constant window gives NaNs"


@pytest.mark.parametrize(
    "amplitude_range, low, high, expected",
    [(1000.0, -50.0, 150.0, -0.6), (100.0, -500.0, 500.0, 1.0)],
)
def test_prepare_input_amplitude_channel(
    tiny_model, amplitude_range, low, high, expected
):
    wrapper = _BendrAllTokensWrapper(tiny_model, amplitude_range=amplitude_range)
    x = torch.zeros(1, BENDR_N_EEG_CHANNELS, 128)
    x[0, 0, :2] = torch.tensor([low, high])
    amplitude = wrapper._prepare_input(x)[0, BENDR_N_EEG_CHANNELS]
    msg = "2 * (range / R - .5), clamped at 1"
    torch.testing.assert_close(amplitude, torch.full((128,), expected), msg=msg)


def test_wrapper_cls_matches_original(tiny_model):
    x = torch.randn(1, BENDR_N_EEG_CHANNELS, 512)

    wrapper = _BendrAllTokensWrapper(tiny_model)
    wrapper.eval()
    with torch.no_grad():
        prepared = wrapper._prepare_input(x)
        cls_original = tiny_model(prepared)
        all_tokens = wrapper(x)

    torch.testing.assert_close(all_tokens[:, 0, :], cls_original)


@pytest.mark.parametrize("n_times", [256, 512])
def test_build_from_scratch(n_times):
    cfg = NtBendr(kwargs=_TINY_BENDR_KWARGS)
    # the 19 EEG channels; the inner BENDR adds the amplitude one
    model = cfg.build(
        n_spatial_locations=BENDR_N_EEG_CHANNELS,
        n_temporal_samples=n_times,
        n_outputs=_N_OUTPUTS,
    )

    assert isinstance(model, _BendrAllTokensWrapper)
    model.eval()

    with torch.no_grad():
        out = model(torch.randn(2, BENDR_N_EEG_CHANNELS, n_times))

    n_encoded = _encoder_output_length(_N_CHANS, n_times)
    assert out.shape == (2, n_encoded + 1, _ENCODER_H)


PRETRAINED_NAME = "braindecode/braindecode-bendr"


def _pretrained_weights_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        result = try_to_load_from_cache(PRETRAINED_NAME, "model.safetensors")
        return isinstance(result, str)
    except (ImportError, Exception):
        return False


requires_pretrained = pytest.mark.skipif(
    not _pretrained_weights_available(),
    reason=f"Pretrained weights for {PRETRAINED_NAME!r} not cached locally",
)


@requires_pretrained
def test_build_pretrained():
    cfg = NtBendr(
        from_pretrained_name=PRETRAINED_NAME,
        kwargs={"final_layer": False},
    )
    model = cfg.build(
        n_spatial_locations=BENDR_N_EEG_CHANNELS, n_temporal_samples=512, n_outputs=None
    )

    assert isinstance(model, _BendrAllTokensWrapper)

    x = torch.randn(1, BENDR_N_EEG_CHANNELS, 512)
    with torch.no_grad():
        out = model(x)

    assert out.ndim == 3
    assert out.shape[0] == 1
    assert out.shape[2] == 512  # default encoder_h
