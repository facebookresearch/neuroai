# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import braindecode.models
import pytest
import torch
from braindecode.models.eegpt import EEGPT_19_CHANNELS

from . import test_models
from .eegpt import NtEegpt

_N_CHANS = 4
_N_TIMES = 128
_N_OUTPUTS = 3
_EMBED_NUM = 2
_EMBED_DIM = 16

_TINY_EEGPT_KWARGS: dict[str, tp.Any] = dict(
    patch_size=32,
    patch_stride=16,
    embed_num=_EMBED_NUM,
    embed_dim=_EMBED_DIM,
    depth=1,
    num_heads=2,
    mlp_ratio=2.0,
    chan_proj_type="none",
)

_CHS_INFO = [{"ch_name": f"C{i}"} for i in range(_N_CHANS)]


def _n_temporal_patches(n_times: int) -> int:
    model = braindecode.models.EEGPT(
        n_outputs=1,
        n_chans=_N_CHANS,
        n_times=n_times,
        chs_info=_CHS_INFO,
        **_TINY_EEGPT_KWARGS,
    )
    _, n_t = model.target_encoder.num_patches
    return n_t


def test_build_from_scratch_classification():
    cfg = NtEegpt(kwargs=_TINY_EEGPT_KWARGS)
    model = cfg.build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=_N_OUTPUTS,
        chs_info=_CHS_INFO,
    )

    assert model.n_chans == _N_CHANS
    assert model._n_times == _N_TIMES

    x = torch.randn(2, _N_CHANS, _N_TIMES)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, _N_OUTPUTS)


def test_adapt_temporal_metadata():
    kwargs = {**_TINY_EEGPT_KWARGS, "return_encoder_output": True}
    cfg = NtEegpt(kwargs=kwargs)
    model = cfg.build(
        n_spatial_locations=_N_CHANS, n_temporal_samples=_N_TIMES, chs_info=_CHS_INFO
    )
    assert model.target_encoder.patch_embed.n_times == _N_TIMES
    with torch.no_grad():
        out = model(torch.randn(1, _N_CHANS, _N_TIMES))
    n_t = _n_temporal_patches(_N_TIMES)
    assert out.shape == (1, n_t, _EMBED_NUM, _EMBED_DIM), "return_encoder_output: 4-D"
    _, patches_before = model.target_encoder.num_patches
    NtEegpt._adapt_temporal_metadata(model, _N_TIMES)
    _, patches_after_noop = model.target_encoder.num_patches
    assert patches_after_noop == patches_before, "the same n_times must be a no-op"

    new_n_times = 256
    NtEegpt._adapt_temporal_metadata(model, new_n_times)

    assert model.target_encoder.patch_embed.n_times == new_n_times
    assert model._n_times == new_n_times
    _, new_n_t = model.target_encoder.num_patches
    assert new_n_t > patches_before

    x = torch.randn(1, _N_CHANS, new_n_times)
    with torch.no_grad():
        out = model(x)
    expected_n_t = _n_temporal_patches(new_n_times)
    assert out.shape == (1, expected_n_t, _EMBED_NUM, _EMBED_DIM)


def test_adapt_channel_metadata():
    kwargs = {**_TINY_EEGPT_KWARGS, "return_encoder_output": True}
    chs_info = [{"ch_name": f"ch{i}"} for i in range(62)]
    model = NtEegpt(kwargs=kwargs).build(
        n_spatial_locations=62, n_temporal_samples=_N_TIMES, chs_info=chs_info
    )
    NtEegpt._adapt_channel_metadata(model, 19)
    expected_ids = model.target_encoder.prepare_chan_ids(EEGPT_19_CHANNELS)
    assert torch.equal(model.chans_id, expected_ids)
    assert model.target_encoder.patch_embed.n_chans == model._n_chans == 19
    assert model.channel_names == EEGPT_19_CHANNELS
    chs_info = [{"ch_name": n} for n in EEGPT_19_CHANNELS]
    native = NtEegpt(kwargs=_TINY_EEGPT_KWARGS).build(
        n_spatial_locations=19,
        n_temporal_samples=_N_TIMES,
        chs_info=chs_info,
        n_outputs=2,
    )
    chans_id_before = native.chans_id.clone()
    NtEegpt._adapt_channel_metadata(native, 19)
    assert torch.equal(native.chans_id, chans_id_before), "19 channels: a no-op"
    for adapted in (model, native):  # the best checkpoint is reloaded strictly
        adapted.load_state_dict(adapted.state_dict())


@pytest.mark.parametrize("n_input_chans", [2, 6, 64])
def test_channel_metadata_matches_native_build(n_input_chans):
    n_target = 19
    kwargs = {**_TINY_EEGPT_KWARGS, "return_encoder_output": True}

    chs_info_62 = [{"ch_name": f"ch{i}"} for i in range(62)]
    cfg_a = NtEegpt(kwargs=kwargs)
    model_a = cfg_a.build(
        n_spatial_locations=62, n_temporal_samples=_N_TIMES, chs_info=chs_info_62
    )
    NtEegpt._adapt_channel_metadata(model_a, n_target)
    adapter_a = torch.nn.Conv1d(n_input_chans, n_target, kernel_size=1)

    chs_info_19 = [{"ch_name": n} for n in EEGPT_19_CHANNELS]
    cfg_b = NtEegpt(kwargs=kwargs)
    model_b = cfg_b.build(
        n_spatial_locations=n_target, n_temporal_samples=_N_TIMES, chs_info=chs_info_19
    )
    adapter_b = torch.nn.Conv1d(n_input_chans, n_target, kernel_size=1)

    model_b.load_state_dict(model_a.state_dict())
    adapter_b.load_state_dict(adapter_a.state_dict())

    x = torch.randn(2, n_input_chans, _N_TIMES)
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(adapter_a(x))
        out_b = model_b(adapter_b(x))

    assert torch.equal(out_a, out_b), (
        "an adapter and the metadata fix must match a native 19-channel build: max diff "
        f"{(out_a - out_b).abs().max().item()}"
    )


PRETRAINED_NAME = "braindecode/eegpt-pretrained"


requires_pretrained = test_models.requires_cached(PRETRAINED_NAME)


@requires_pretrained
def test_build_pretrained():
    n_times = 512
    cfg = NtEegpt(
        from_pretrained_name=PRETRAINED_NAME,
        kwargs={"chan_proj_type": "none", "return_encoder_output": True},
    )
    # the checkpoint's 62 channels: only the temporal metadata is adapted
    model = cfg.build(n_spatial_locations=62, n_temporal_samples=n_times)
    assert model.target_encoder.patch_embed.n_times == n_times
    assert model._n_times == n_times

    n_chans = model.n_chans
    x = torch.randn(1, n_chans, n_times)
    with torch.no_grad():
        out = model(x)

    assert out.ndim == 4
    assert out.shape[0] == 1


@requires_pretrained
@pytest.mark.parametrize("n_input_chans", [2, 6, 64])
def test_pretrained_matches_manual_adaptation(n_input_chans):
    n_target = 19
    n_times = 256
    pretrained_kwargs = {
        "chan_proj_type": "none",
        "return_encoder_output": True,
    }

    cfg_a = NtEegpt(
        from_pretrained_name=PRETRAINED_NAME,
        kwargs={**pretrained_kwargs, "n_chans": 62},
    )
    model_a = cfg_a.build(n_spatial_locations=n_target, n_temporal_samples=n_times)

    assert model_a.target_encoder.patch_embed.n_chans == n_target
    assert model_a.channel_names == EEGPT_19_CHANNELS

    cfg_ref = NtEegpt(
        from_pretrained_name=PRETRAINED_NAME,
        kwargs={**pretrained_kwargs, "n_chans": 62},
    )
    # native 62 channels: the raw pretrained model, adapted by hand below
    model_ref = cfg_ref.build(n_spatial_locations=62, n_temporal_samples=n_times)

    chans_id = model_ref.target_encoder.prepare_chan_ids(EEGPT_19_CHANNELS)
    model_ref.register_buffer("chans_id", chans_id)
    model_ref.target_encoder.patch_embed.n_chans = n_target
    _, n_temporal = model_ref.target_encoder.num_patches
    model_ref.target_encoder.num_patches = (n_target, n_temporal)
    model_ref._n_chans = n_target

    adapter = torch.nn.Conv1d(n_input_chans, n_target, kernel_size=1)

    x = torch.randn(2, n_input_chans, n_times)
    model_a.eval()
    model_ref.eval()
    with torch.no_grad():
        proj = adapter(x)
        out_a = model_a(proj)
        out_ref = model_ref(proj)

    diff = (out_a - out_ref).abs().max().item()
    assert torch.equal(out_a, out_ref), (
        f"build(19) differs from manual adaptation: {diff}"
    )
