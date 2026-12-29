# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from . import test_models
from .neurorvq import NtNeuroRVQ, _resolve_channels

PRETRAINED_NAME = "braindecode/neurorvq-eeg-pretrained"
# embed_dim = out_chans * patch_size // 8 = 8 * 40 // 8 = 40
_TINY_KWARGS = dict(patch_size=40, depth=1, num_heads=2)
_EMBED_DIM = 40


def test_resolve_channels():
    ch_names = ["FP1", "Fp1-F3", "Cz", "E5", "E22", "NOT_AN_ELECTRODE", "O1-O2"]
    indices, names = _resolve_channels(ch_names, {"E22": "Pz", "E5": "NOT_A_SLOT"})
    # Fp1-F3's anode is taken by FP1; E5 maps to an unknown name
    assert indices == [0, 2, 4, 6]
    assert names == ["fp1", "cz", "pz", "o1"]

    with pytest.raises(ValueError, match="channel_mapping"):
        _resolve_channels(["E5", "E7"])


@pytest.mark.parametrize("n_outputs", [None, 3])
def test_build_selects_known_channels(n_outputs):
    ch_names = ["Fp1", "NOT_AN_ELECTRODE", "Cz", "O2"]
    n_times = 2 * 40
    model = NtNeuroRVQ(kwargs=_TINY_KWARGS).build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=n_times,
        n_outputs=n_outputs,
        chs_info=[{"ch_name": n} for n in ch_names],
    )

    with torch.no_grad():
        out = model(torch.randn(2, len(ch_names), n_times))

    if n_outputs is None:
        # 3 known channels x 2 patches, 4 temporal scales per token
        assert out.shape == (2, 3 * 2, 4 * _EMBED_DIM)
    else:
        assert out.shape == (2, n_outputs)


@pytest.mark.parametrize("keep_fc_norm", [False, True])
def test_encoder_only_keep_fc_norm(keep_fc_norm):
    ch_names = ["Fp1", "Cz", "O2"]
    n_times = 2 * 40
    model = NtNeuroRVQ(kwargs=_TINY_KWARGS, keep_fc_norm=keep_fc_norm).build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=n_times,
        chs_info=[{"ch_name": n} for n in ch_names],
    )
    fc_norm = model.model.fc_norm
    assert isinstance(fc_norm, torch.nn.LayerNorm if keep_fc_norm else torch.nn.Identity)
    with torch.no_grad():
        out = model(torch.randn(2, len(ch_names), n_times))
    assert out.shape == (2, 3 * 2, 4 * _EMBED_DIM)
    if keep_fc_norm:  # normalized over the flattened tokens of each window
        flat = out.reshape(2, -1)
        torch.testing.assert_close(flat.mean(1), torch.zeros(2), atol=1e-4, rtol=0)


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_build_other_montage_and_window():
    ch_names = ["Fp1", "C3", "C4", "O1"]
    model = NtNeuroRVQ(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=1000,
        chs_info=[{"ch_name": n} for n in ch_names],
    )

    with torch.no_grad():
        out = model(torch.randn(1, len(ch_names), 1000))

    assert out.shape == (1, len(ch_names) * 5, 4 * 200)
