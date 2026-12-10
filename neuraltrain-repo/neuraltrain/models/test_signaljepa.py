# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import pytest
import torch

from .signaljepa import NtSignalJepa, _LocalTokens, _MinLengthPad

_CH_NAMES = ["Fp1", "Cz", "O1", "Pz"]
_N_CHANS = len(_CH_NAMES)
_N_TIMES = 512
_EMB_DIM = 64  # SignalJEPA default feature/transformer width
_MIN_N_TIMES = 152  # receptive field of the default conv stack (1.1875 s @ 128 Hz)

_TINY_KWARGS = dict(
    transformer__num_encoder_layers=1,
    transformer__num_decoder_layers=1,
)


def _chs_info(names):
    return [{"ch_name": n} for n in names]


def test_chs_info_with_loc() -> None:
    cfg = NtSignalJepa(kwargs=_TINY_KWARGS)
    fp1, bogus, bipolar = cfg._chs_info_with_loc(_chs_info(["Fp1", "BOGUS", "FP1-F3"]))
    assert len(fp1["loc"]) == 3
    assert bogus["loc"] is None
    assert bipolar["loc"] == fp1["loc"], "bipolar names take their anode's position"
    with pytest.raises(ValueError, match="no channel could be located"):
        cfg._chs_info_with_loc(_chs_info(["BOGUS1", "BOGUS2"]))


def test_build_returns_contextual_tokens() -> None:
    cfg = NtSignalJepa(kwargs=_TINY_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        chs_info=_chs_info(_CH_NAMES),
    )
    assert isinstance(model, _MinLengthPad)
    assert isinstance(model.model.final_layer, torch.nn.Identity)

    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert out.shape[0] == 2
    assert out.shape[2] == _EMB_DIM
    assert out.shape[1] % _N_CHANS == 0


def test_build_local_readout_returns_local_encoder_tokens() -> None:
    cfg = NtSignalJepa(kwargs=_TINY_KWARGS, readout="local")
    model = cfg.build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        chs_info=_chs_info(_CH_NAMES),
    )
    assert isinstance(model, _MinLengthPad)
    local = model.model
    assert isinstance(local, _LocalTokens)
    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        out = model(x)
        # the conv encoder alone: no position code, no transformer
        expected = local.feature_encoder(x)
    assert out.shape[0] == 2 and out.shape[2] == _EMB_DIM and out.shape[1] % _N_CHANS == 0
    torch.testing.assert_close(out, expected)
    assert not any(n.startswith("model.transformer") for n, _ in model.named_modules())


def test_local_readout_without_channel_names() -> None:
    cfg = NtSignalJepa(kwargs=_TINY_KWARGS, readout="local", normalize_tokens=True)
    model = cfg.build(n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES)
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert out.shape[0] == 2 and out.shape[2] == _EMB_DIM and out.shape[1] % _N_CHANS == 0
    # each token unit-scaled over its features
    torch.testing.assert_close(
        out.mean(-1), torch.zeros(out.shape[:2]), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        out.std(-1, unbiased=False), torch.ones(out.shape[:2]), atol=0.05, rtol=0
    )
    with pytest.raises(ValueError, match="needs channel names"):
        NtSignalJepa(kwargs=_TINY_KWARGS).build(
            n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES
        )
    with pytest.raises(ValueError, match="readout='local' only"):
        NtSignalJepa(normalize_tokens=True)


def test_short_window_is_zero_padded() -> None:
    cfg = NtSignalJepa(kwargs=_TINY_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_MIN_N_TIMES,
        chs_info=_chs_info(_CH_NAMES),
    )
    assert isinstance(model, _MinLengthPad)
    assert model.min_n_times == _MIN_N_TIMES

    short = torch.randn(2, _N_CHANS, 128)
    with torch.no_grad():
        assert model(short).shape == (2, _N_CHANS, _EMB_DIM), "one token per channel"
        with pytest.raises(
            ValueError, match=r"SignalJEPA needs at least \d+ time samples"
        ):
            model.model(short)
