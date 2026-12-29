# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import mne
import numpy as np
import pytest
import torch
from braindecode.models.diver1 import channel_metadata_from_chs_info

from neuralset.extractors import ChannelType
from neuraltrain.models.common import INVALID_POS_VALUE

from . import test_models
from .diver1 import NtDiver1

_N_CHANS = 3
_PATCH_SIZE = 50
_N_PATCHES = 2
_N_TIMES = _PATCH_SIZE * _N_PATCHES
_D_MODEL = 64
_ENCODER_SHAPE = (_N_CHANS, _N_PATCHES, _D_MODEL)
_TINY_DIVER1_KWARGS = dict(patch_size=_PATCH_SIZE, d_model=_D_MODEL, n_layers=1)
_CH_NAMES = [f"C{i}" for i in range(_N_CHANS)]


def _build(n_outputs: int | None, chs_info: list[dict] | None = None, **overrides):
    kwargs = _TINY_DIVER1_KWARGS | overrides.pop("kwargs", {})
    return (
        NtDiver1(kwargs=kwargs, **overrides)
        .build(
            n_spatial_locations=_N_CHANS,
            n_temporal_samples=_N_TIMES,
            n_outputs=n_outputs,
            chs_info=chs_info,
        )
        .eval()
    )


def _located_chs_info(x_offset_m: float) -> list[dict]:
    info = mne.create_info(_CH_NAMES, 500.0, "seeg")
    for i, ch in enumerate(info["chs"]):
        ch["loc"][:3] = [x_offset_m + 0.01 * i, 0.02, -0.03]
    info["chs"][-1]["loc"][:3] = np.nan
    return info["chs"]


@pytest.mark.parametrize(
    "ch_type, slots",
    [("seeg", [1.0, 2.0]), ("ecog", [1.0, 0.0]), ("eeg", [0.0, -1.0])],
)
def test_ch_type_sets_channel_modality(ch_type, slots):
    model = _build(2, ch_type=ch_type)

    assert model.model.default_chan_metadata[:, 3:].tolist() == [slots] * _N_CHANS
    with torch.no_grad():
        assert model(torch.randn(2, _N_CHANS, _N_TIMES)).shape == (2, 2)


def test_build_time_positions_are_kept():
    model = _build(2, chs_info=_located_chs_info(0.0))
    x = torch.randn(2, _N_CHANS, _N_TIMES)

    with torch.no_grad():
        torch.testing.assert_close(model(x), model.model(x))


def test_build_encoder_only_returns_tokens_with_flatten_pooling():
    model = _build(None, kwargs={"pooling": "flatten"})
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES))
    assert out.shape == (2, *_ENCODER_SHAPE)


def test_reads_any_typed_channel_count_with_zero_padding_masked():
    model = _build(None)
    n_chans = _N_CHANS + 2
    x = torch.randn(2, n_chans, _N_TIMES)
    x[0, -1] = 0.0  # sample 0 has one channel fewer, padded by per_recording
    types = torch.stack(
        [_types(*["seeg"] * (n_chans - 1), None), _types(*["ecog"] * n_chans)]
    )

    with torch.no_grad():
        out = model(x, channel_types=types)
        alone = model(x[:1, :-1], channel_types=types[:1, :-1])
    torch.testing.assert_close(out[:1, :-1], alone)
    assert not out[0, -1].any()


def _positions(chs_info: list[dict]) -> torch.Tensor:
    return torch.tensor(
        np.array([ch["loc"][:3] for ch in chs_info]), dtype=torch.float32
    ).nan_to_num(nan=INVALID_POS_VALUE)


def _types(*names: str | None) -> torch.Tensor:
    return torch.tensor(
        [
            ChannelType.INVALID_VALUE
            if name is None
            else ChannelType.CH_TYPES.index(name)
            for name in names
        ]
    )


def test_channel_metadata_matches_chs_info():
    model = _build(2, ch_type="seeg")
    montages = [
        [{**ch, "kind": kind} for ch, kind in zip(_located_chs_info(dx), kinds)]
        for dx, kinds in [
            (0.0, ["ecog", "dbs", "seeg"]),
            (0.05, ["seeg", "ecog", "ecog"]),
        ]
    ]
    x = torch.randn(2, _N_CHANS, _N_TIMES)

    with torch.no_grad():
        out = model(
            x,
            channel_positions=torch.stack([_positions(m) for m in montages]),
            channel_types=torch.stack(
                [_types("ecog", "dbs", None), _types("seeg", "ecog", "ecog")]
            ),
        )
        metadata = torch.stack([channel_metadata_from_chs_info(m) for m in montages])
        expected = model.model(x, metadata)
    torch.testing.assert_close(out, expected)


def test_head_to_mni_recovers_template_positions():
    model = _build(2, ch_type="eeg", head_to_mni=True)
    name = "colin27_1005"  # standard_1005 before MNE 1.13
    if name not in mne.channels.get_builtin_montages():
        name = "standard_1005"
    montage = mne.channels.make_standard_montage(name)
    info = mne.create_info(["Cz", "Fp1", "O2"], 500.0, "eeg").set_montage(montage)
    positions = _positions(info["chs"])
    positions[-1] = INVALID_POS_VALUE  # unplaced
    mni_mm = 1e3 * torch.tensor(
        np.array([montage.get_positions()["ch_pos"][ch] for ch in ["Cz", "Fp1"]]),
        dtype=torch.float32,
    )

    coords = model._chan_metadata(
        torch.randn(1, _N_CHANS, _N_TIMES), positions[None], None
    )[0, :, :3]
    torch.testing.assert_close(coords[:2], mni_mm, atol=1e-3, rtol=0)
    assert coords[-1].isnan().all()


@pytest.mark.parametrize(
    "inputs, match",
    [
        ({"channel_positions": torch.rand(2, _N_CHANS, 2)}, "n_spatial_dims=3"),
        ({"channel_types": _types("seeg", "seeg", "seeg")[None]}, "ChannelType"),
        (
            {"channel_types": _types("seeg", "misc", "ecg").expand(2, -1)},
            r"\['ecg', 'misc'\] have no DIVER-1 encoding",
        ),
    ],
)
def test_channel_metadata_rejected(inputs, match):
    with pytest.raises(ValueError, match=match):
        _build(2)(torch.randn(2, _N_CHANS, _N_TIMES), **inputs)


PRETRAINED_NAME = "braindecode/DIVER-1-0.1s-tiny"


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_encoder_weights_are_loaded():
    checkpoint_n_times, checkpoint_d_model = 500, 256
    model = NtDiver1(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=checkpoint_n_times,
        chs_info=[{"ch_name": name} for name in _CH_NAMES],
    )

    test_models.assert_loads_checkpoint(
        model.model, PRETRAINED_NAME, head=("final_layer.",)
    )

    x = torch.randn(2, _N_CHANS, checkpoint_n_times)
    x[0, -1] = 0.0  # padded by per_recording
    with torch.no_grad():
        out = model.eval()(x)
    assert (*out.shape[:2], out.shape[-1]) == (2, _N_CHANS, checkpoint_d_model)
