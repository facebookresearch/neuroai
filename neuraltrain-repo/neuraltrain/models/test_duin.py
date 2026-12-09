# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import braindecode.models
import torch

from . import test_models
from .duin import NtDuIN

_N_CHANS = 3
_PATCH_SIZE = 20
_N_PATCHES = 5
_N_TIMES = _N_PATCHES * _PATCH_SIZE
_N_OUTPUTS = 2
_SFREQ = 1000.0

_TINY_DUIN_KWARGS = dict(
    patch_size=_PATCH_SIZE,
    n_neural=4,
    n_filters=(8, 4),
    kernel_sizes=(3, 3),
    strides=(5, 1),
    n_layers=1,
    n_heads=2,
    head_dim=8,
    ffn_dim=16,
    head_hidden_dim=8,
)
_EMBED_DIM = 4 * (_PATCH_SIZE // 5)  # last n_filters x frames per patch
_HEAD = ("head_hidden.", "final_layer.")
_ENCODER_SHAPE = (_N_PATCHES, _EMBED_DIM)


def _build(n_outputs: int | None, cfg: NtDuIN | None = None, n_times: int = _N_TIMES):
    cfg = NtDuIN(kwargs=_TINY_DUIN_KWARGS) if cfg is None else cfg
    return cfg.build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=n_times,
        n_outputs=n_outputs,
        frequency=_SFREQ,
    )


def test_encoder_only_returns_encoder_tokens():
    model = _build(None).eval()
    reference = braindecode.models.DuIN(
        n_chans=_N_CHANS, n_times=_N_TIMES, n_outputs=1, **_TINY_DUIN_KWARGS
    ).eval()
    reference.load_state_dict(model.state_dict(), strict=False)  # no head in model

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        tokens = model(x)
        features = reference(x, return_features=True)["features"]
    assert tokens.shape == (2, _N_PATCHES, _EMBED_DIM)
    torch.testing.assert_close(tokens.flatten(start_dim=1), features)


def test_input_is_resampled_to_encoder_frequency():
    model = NtDuIN(kwargs=_TINY_DUIN_KWARGS).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES // 2,
        n_outputs=None,
        frequency=_SFREQ / 2,
    )
    duin = model.eval().model

    assert duin.n_times == _N_TIMES
    x = torch.randn(2, _N_CHANS, _N_TIMES // 2)
    with torch.no_grad():
        torch.testing.assert_close(model(x=x), duin(model.resample(x)))
    assert model(x).shape == (2, _N_PATCHES, _EMBED_DIM)


def test_pretrained_file_loads_at_another_n_times(tmp_path):
    checkpoint = braindecode.models.DuIN(
        n_chans=_N_CHANS, n_times=_N_TIMES, n_outputs=7, **_TINY_DUIN_KWARGS
    )
    checkpoint.save_pretrained(tmp_path)
    (tmp_path / "subj").mkdir()
    (tmp_path / "model.safetensors").rename(tmp_path / "subj/model.safetensors")

    n_times = 2 * _N_TIMES
    cfg = NtDuIN(
        from_pretrained_name=str(tmp_path), pretrained_filename="subj/model.safetensors"
    )
    model = _build(None, cfg, n_times).eval()

    expected = {
        k: v for k, v in checkpoint.state_dict().items() if not k.startswith(_HEAD)
    }
    state = model.state_dict()
    assert set(state) == set(expected)
    differing = {k for k, v in expected.items() if not torch.equal(state[k], v)}
    assert not differing, f"{differing} were not loaded from the checkpoint"
    with torch.no_grad():
        tokens = model(torch.randn(2, _N_CHANS, n_times))
    assert tokens.shape == (2, 2 * _N_PATCHES, _EMBED_DIM)


PRETRAINED_NAME = "braindecode/duin-pretrained"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_weights_are_loaded():
    checkpoint_n_chans = 10
    model = NtDuIN(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=checkpoint_n_chans,
        n_temporal_samples=1000,
        n_outputs=_N_OUTPUTS,
        frequency=_SFREQ,
    )

    test_models.assert_loads_checkpoint(model, PRETRAINED_NAME, head=_HEAD)

    model.eval()
    with torch.no_grad():
        x = torch.randn(2, checkpoint_n_chans, 1000)
        assert model(x).shape == (2, _N_OUTPUTS)
