# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pytest
import torch

from . import steegformer

_TINY_KWARGS = dict(embed_dim=16, depth=1, num_heads=2)
_N_TIMES = 32  # 2 patches of 16 samples


@pytest.fixture(autouse=True)
def _vocab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        steegformer, "_vocab_slots", lambda: {"FP1": 3, "CZ": 7, "O2": 11}
    )


def test_build_resolves_drops_and_selects_channels() -> None:
    names = ["EEG1", "Cz-Pz", "VEOG", "O2"]
    cfg = steegformer.NtSteegformer(kwargs=_TINY_KWARGS, channel_mapping={"EEG1": "Fp1"})
    model = cfg.build(
        n_spatial_locations=len(names),
        n_temporal_samples=_N_TIMES,
        n_outputs=2,
        chs_info=[{"ch_name": n} for n in names],
    )
    assert isinstance(model, steegformer._SteegformerEncoderWrapper)
    assert model.keep.tolist() == [0, 1, 3]
    bd_model: tp.Any = model.model
    assert bd_model.channel_indices.tolist() == [3, 7, 11]
    with torch.no_grad():
        out = model(torch.randn(2, len(names), _N_TIMES))
    assert out.shape == (2, 2 * 3, 16)


def test_build_without_resolvable_channel_raises() -> None:
    cfg = steegformer.NtSteegformer(kwargs=_TINY_KWARGS)
    with pytest.raises(ValueError, match="none of the channels"):
        cfg.build(
            n_spatial_locations=1,
            n_temporal_samples=_N_TIMES,
            chs_info=[{"ch_name": "VEOG"}],
        )
