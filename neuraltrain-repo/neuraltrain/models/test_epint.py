# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import torch

from . import test_models
from .epint import NtEpiNT

_N_CHANS = 3
_PATCH_SIZE = 32
_N_TIMES = 4 * _PATCH_SIZE
_EMBED_DIM = 16
_ENCODER_SHAPE = (_N_CHANS, 4, _EMBED_DIM)

_TINY_EPINT_KWARGS = dict(
    patch_size=_PATCH_SIZE, embed_dim=_EMBED_DIM, n_layers=1, n_heads=2, ffn_dim=32
)


def _build(n_outputs: int | None):
    return NtEpiNT(kwargs=_TINY_EPINT_KWARGS).build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES, n_outputs=n_outputs
    )


def _reference(**kwargs) -> torch.nn.Module:
    return braindecode.models.EpiNT(n_outputs=1, **_TINY_EPINT_KWARGS, **kwargs).eval()


def test_encoder_only_returns_epint_features():
    model = _build(None).eval()
    reference = _reference(n_chans=_N_CHANS, n_times=_N_TIMES)
    reference.load_state_dict(model.model.state_dict(), strict=False)  # no head in model

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        expected = reference(x, return_features=True)["tokens"]
        torch.testing.assert_close(model(x), expected)


def test_input_is_resampled_to_encoder_frequency():
    model = (
        NtEpiNT(kwargs=_TINY_EPINT_KWARGS, encoder_frequency=512.0)
        .build(
            n_spatial_locations=_N_CHANS,
            n_temporal_samples=_N_TIMES // 2,
            frequency=256.0,
        )
        .eval()
    )
    x = torch.randn(2, _N_CHANS, _N_TIMES // 2)

    with torch.no_grad():
        expected = model.model(model.resample(x), return_features=True)["tokens"]
        torch.testing.assert_close(model(x), expected)
        x_long = torch.randn(2, _N_CHANS, _N_TIMES)  # twice the build's window
        windows = model.resample(x_long).split(_N_TIMES, dim=-1)
        tokens = [model.model(w, return_features=True)["tokens"] for w in windows]
        torch.testing.assert_close(model(x_long), torch.cat(tokens, dim=2))
    assert model.model.n_times == _N_TIMES


def test_pretrained_windows_are_mean_padded(tmp_path):
    _reference(n_chans=1, n_times=_N_TIMES).save_pretrained(tmp_path)
    reference = braindecode.models.EpiNT.from_pretrained(str(tmp_path)).eval()
    n_times = _N_TIMES + _N_TIMES // 2
    model = NtEpiNT(from_pretrained_name=str(tmp_path)).build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=n_times, n_outputs=1
    )

    x = torch.randn(2, _N_CHANS, n_times)
    mean = x.mean(dim=-1, keepdim=True).expand(-1, -1, _N_TIMES // 2)
    windows = [x[..., :_N_TIMES], torch.cat([x[..., _N_TIMES:], mean], dim=-1)]
    with torch.no_grad():
        logits = model.eval()(x)
        features = [reference(w, return_features=True)["features"] for w in windows]
        expected = reference.final_layer(torch.stack(features).mean(dim=0))
    torch.testing.assert_close(logits, expected)


PRETRAINED_NAME = "braindecode/epint-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    model = NtEpiNT(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=1024
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    with torch.no_grad():
        out = model.eval()(torch.randn(2, _N_CHANS, 1024))
    assert (*out.shape[:2], out.shape[-1]) == (2, _N_CHANS, 512)
