# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from . import test_models
from .brainbert import NtBrainBERT

_N_CHANS = 3
_N_TIMES = 2048
_N_OUTPUTS = 4
_HIDDEN_DIM = 32
_SFREQ = 2048.0
_ENCODER_SHAPE = (_N_CHANS, 22, _HIDDEN_DIM)  # 22 STFT frames

_TINY_BRAINBERT_KWARGS = dict(hidden_dim=_HIDDEN_DIM, ffn_dim=64, n_layers=1, n_heads=4)
_HEAD_KEYS = {"final_layer.weight", "final_layer.bias"}


def _build(n_outputs: int | None, n_times: int = _N_TIMES, **overrides):
    overrides.setdefault("kwargs", _TINY_BRAINBERT_KWARGS)
    return NtBrainBERT(**overrides).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=n_times,
        n_outputs=n_outputs,
        frequency=_SFREQ,
    )


@pytest.mark.parametrize("encoder_output", ["tokens", "features"])
@pytest.mark.parametrize("pool_n_frames", [10, None])
def test_encoder_only_returns_braindecode_features(pool_n_frames, encoder_output):
    kwargs = {**_TINY_BRAINBERT_KWARGS, "pool_n_frames": pool_n_frames}
    classifier = _build(_N_OUTPUTS, kwargs=kwargs).eval()
    encoder = _build(None, kwargs=kwargs, encoder_output=encoder_output).eval()
    missing, unexpected = encoder.model.load_state_dict(
        classifier.model.state_dict(), strict=False
    )
    assert not missing and set(unexpected) == _HEAD_KEYS

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        features = classifier.model(x, return_features=True)[encoder_output]
        torch.testing.assert_close(encoder(x), features)


def test_build_warns_off_pretraining_rate():
    with pytest.warns(UserWarning, match="2048 Hz"):
        NtBrainBERT(kwargs=_TINY_BRAINBERT_KWARGS).build(
            n_spatial_locations=_N_CHANS,
            n_temporal_samples=_N_TIMES,
            n_outputs=_N_OUTPUTS,
            frequency=512.0,
        )


@pytest.mark.parametrize("frequency, nperseg, hop", [(2048.0, 400, 50), (512.0, 100, 12)])
def test_build_scales_the_stft_to_the_rate(frequency, nperseg, hop):
    model = NtBrainBERT(kwargs=_TINY_BRAINBERT_KWARGS).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=int(frequency),
        frequency=frequency,
    )

    spectrogram = model.model.spectrogram
    assert (spectrogram.nperseg, spectrogram.step) == (nperseg, hop)


def test_build_rejects_a_rate_below_the_pretrained_bins():
    with pytest.raises(ValueError, match="sfreq=256.0 Hz"):
        NtBrainBERT(kwargs=_TINY_BRAINBERT_KWARGS).build(
            n_spatial_locations=_N_CHANS, n_temporal_samples=256, frequency=256.0
        )


def test_build_pads_window_too_short_for_pooling():
    with pytest.warns(UserWarning, match="STFT frames"):
        model = _build(None, n_times=256).eval()
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, 256))
    assert out.shape == (2, _N_CHANS, 10, _HIDDEN_DIM)  # pool_n_frames


def test_channel_spectra_replace_the_window_z_score():
    model = _build(None).eval()
    x = torch.randn(2, _N_CHANS, _N_TIMES)
    x[1, 0] = 0  # padding: the statistics follow braindecode's packing of the rest
    real = x.ne(0).any(dim=-1)
    spectra = torch.rand(2, _N_CHANS, 2, 40) + 0.5  # mean, std of each frequency
    bb = model.model
    with torch.no_grad():
        bb.spectrogram.normalizing = "none"
        mean, std = spectra[real].unbind(dim=1)
        spec = (bb.spectrogram(x[real]) - mean[:, None]) / std[:, None]
        expected = bb.transformer(bb.input_embedding(spec))
        torch.testing.assert_close(model(x, spectra)[real], expected)


PRETRAINED_NAME = "braindecode/brainbert-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded_into_encoder():
    model = NtBrainBERT(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        frequency=_SFREQ,
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("spec_prediction_head.",)
    )

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert (*out.shape[:2], out.shape[-1]) == (2, _N_CHANS, 768)
