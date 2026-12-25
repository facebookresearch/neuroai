# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import braindecode.models
import numpy as np
import pytest
import torch

from .axon import NtAxon, _position_bank

PRETRAINED_NAME = "MannasAI/axon-eeg"
_N_TIMES = 400  # 2 patches of 200 samples, stride 180
_TINY_KWARGS = dict(embed_dim=16, depth=1, num_heads=2, head_hidden_dim=8)

try:
    from huggingface_hub import try_to_load_from_cache

    _CACHED = isinstance(
        try_to_load_from_cache(PRETRAINED_NAME, "model.safetensors"), str
    )
except ImportError:
    _CACHED = False


@pytest.mark.parametrize("encoder_only", [False, True])
def test_build(encoder_only: bool) -> None:
    names = ["cz", "EEG Fp1", "T3", "C3-C4", "E55", "STI 014", "EEG 001"]
    # ear or mastoid reference: first electrode
    names += ["O1-M2", "EEG F4-A1", "C4-M1-REF"]
    model: tp.Any = NtAxon(kwargs=_TINY_KWARGS, channel_mapping={"EEG 001": "Fp2"}).build(
        n_spatial_locations=len(names),
        n_temporal_samples=_N_TIMES,
        n_outputs=None if encoder_only else 3,
        chs_info=[{"ch_name": name} for name in names],
    )
    assert model.channel_indices.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9]
    bank = _position_bank()
    expected = [bank["Cz"], bank["Fp1"], bank["T7"], (bank["C3"] + bank["C4"]) / 2]
    expected += [bank["E55"], bank["Fp2"], bank["O1"], bank["F4"], bank["C4"]]
    locs = [ch["loc"][:3] for ch in model.model.chs_info]
    np.testing.assert_allclose(locs, expected)
    with torch.no_grad():
        out = model(torch.randn(2, len(names), _N_TIMES))
    assert out.shape == ((2, 9, 2, 16) if encoder_only else (2, 3))


def test_build_errors() -> None:
    config = NtAxon(kwargs=_TINY_KWARGS)
    with pytest.raises(ValueError, match="needs channel names"):
        config.build(n_spatial_locations=2, n_temporal_samples=_N_TIMES)
    with pytest.raises(ValueError, match="channel_mapping"):
        chs_info = [{"ch_name": "FOO"}, {"ch_name": "BAR"}]
        config.build(2, _N_TIMES, chs_info=chs_info)


@pytest.mark.skipif(not _CACHED, reason=f"{PRETRAINED_NAME} weights not cached")
def test_build_pretrained_matches_braindecode() -> None:
    names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "Fz", "Cz"]
    chs_info = [{"ch_name": name} for name in names]
    model = NtAxon(from_pretrained_name=PRETRAINED_NAME).build(
        len(names), _N_TIMES, chs_info=chs_info
    )
    # braindecode places names without `loc` at standard_1005, in the head frame
    reference = braindecode.models.AXON.from_pretrained(
        PRETRAINED_NAME,
        n_chans=len(names),
        n_times=_N_TIMES,
        n_outputs=2,
        chs_info=chs_info,
    )
    eeg = torch.randn(1, len(names), _N_TIMES)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(eeg), reference.eval().encode(eeg))
