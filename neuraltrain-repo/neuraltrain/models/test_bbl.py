# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import pytest
import torch

from . import test_models
from .bbl import _REVISION, NtBbl

HUB_NAME = "braindecode/bbl-pretrained"
_TINY = {"n_sensors": 8, "model_dim": 16, "n_filters": 4}


@pytest.mark.parametrize("n_chans", [5, 8])
def test_matches_braindecode_encoder(n_chans: int) -> None:
    torch.manual_seed(0)
    model = NtBbl(kwargs=_TINY).build(n_chans).eval()
    reference = braindecode.models.BBL(n_chans=n_chans, n_outputs=1, **_TINY).eval()
    state = reference.state_dict()
    model_dim = _TINY["model_dim"]
    for name in ("weight", "bias"):  # dataset slot 0 of the projector
        state[f"projector.2.{name}"] = state[f"projector.2.{name}"][:model_dim]
    encoder = model.model
    assert isinstance(encoder, torch.nn.Module)
    encoder.load_state_dict(state, strict=False)
    x = torch.randn(2, n_chans, 125)
    with torch.no_grad():
        out = model(x)
        expected = reference(x, return_features=True)
    assert out.shape == (2, 4, model_dim), "125 samples -> 63 (projector) -> 4 (SEANet)"
    torch.testing.assert_close(out, expected["temporal_features"].transpose(1, 2))


def test_rejects_more_channels_than_sensors() -> None:
    with pytest.raises(ValueError, match="larger than n_sensors"):
        NtBbl(kwargs=_TINY).build(9)
    with pytest.raises(RuntimeError):  # not cropped to the first 8 channels
        NtBbl(kwargs=_TINY).build(8)(torch.randn(1, 10, 125))


@test_models.requires_cached(HUB_NAME, revision=_REVISION)
def test_pretrained_keeps_the_trained_slot() -> None:
    model = NtBbl(from_pretrained_name=HUB_NAME).build(273).eval()
    reference = braindecode.models.BBL.from_pretrained(
        HUB_NAME, revision=_REVISION, n_chans=273, n_outputs=1
    ).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 31841920, "306 -> 2048 -> 512: the Cam-CAN slot alone, no head"
    x = torch.randn(2, 273, 250)
    with torch.no_grad():
        out = model(x)
        expected = reference(x, return_features=True)
    torch.testing.assert_close(out, expected["temporal_features"].transpose(1, 2))
