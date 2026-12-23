# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import typing as tp
from unittest import mock

import braindecode.models
import mne
import numpy as np
import pytest
import torch

import neuralset as ns
from neuraltrain.models.common import INVALID_POS_VALUE

from . import test_models
from .brainomni import NtBrainOmni, _BrainOmniEncoder

pytestmark = pytest.mark.skipif(
    not hasattr(braindecode.models, "BrainOmni"),
    reason="braindecode too old: BrainOmni not available",
)

PRETRAINED_NAME = "braindecode/brainomni-base-pretrained"
_CH_NAMES = ["Fz", "C3", "Cz", "C4", "Pz"]
_N_TIMES = 160
_N_NEURO, _LM_DIM = 4, 16
_TINY_KWARGS: dict[str, tp.Any] = dict(
    n_outputs=1,
    n_times=_N_TIMES,
    sfreq=256.0,
    emb_dim=16,
    n_neuro=_N_NEURO,
    window_length=64,
    n_filters=2,
    ratios=(2, 2),
    tokenizer_num_heads=2,
    codebook_dim=16,
    codebook_size=8,
    num_quantizers=2,
    lm_dim=_LM_DIM,
    num_heads=4,
    depth=2,
)


def _info(system: str) -> mne.Info:
    if system == "eeg":
        info = mne.create_info(_CH_NAMES, 256.0, "eeg")
        info.set_montage("standard_1005")
        return info
    # MEGIN mixes magnetometers and planar gradiometers; MNE types CTF axial ones "mag"
    ch_types = ["mag", "grad", "grad", "mag", "grad"] if system == "megin" else "mag"
    info = mne.create_info([f"MEG{i}" for i in range(5)], 256.0, ch_types)
    rng = np.random.default_rng(0)
    for ch in info["chs"]:
        ch["loc"][:] = rng.normal(size=12) / 10
        if system == "ctf":
            ch["coil_type"] = mne.io.constants.FIFF.FIFFV_COIL_CTF_GRAD
    return info


def _channel_positions(info: mne.Info, batch_size: int) -> torch.Tensor:
    """As given by the yaml's extractor: brainomni.yaml for EEG, brainomni_meg.yaml for MEG."""
    raw = mne.io.RawArray(np.zeros((len(info.ch_names), 10)), info, verbose=False)
    if "eeg" in raw.get_channel_types():
        extractor = ns.extractors.ChannelPositions(
            neuro=ns.extractors.EegExtractor(), n_spatial_dims=3, normalize=None
        )
    else:
        extractor = ns.extractors.MegChannelFeatures(
            neuro=ns.extractors.MegExtractor(), coord_frame="device", normalize=None
        )
    ta = ns.extractors.neuro.MneTimedArray.from_native(raw)
    return extractor._per_recording(mock.Mock(), ta).expand(batch_size, -1, -1)


class _PassThroughQuantizer(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        return x, x, None  # (quantized, indices, commitment loss)


@pytest.mark.parametrize("system", ["eeg", "megin", "ctf"])
def test_matches_braindecode_encode_and_ignores_unplaced_channels(system: str):
    # unseeded, ~15% of draws miss atol by float error (max abs diff ~3e-4)
    torch.manual_seed(0)
    info = _info(system)
    reference = braindecode.models.BrainOmni(chs_info=info["chs"], **_TINY_KWARGS).eval()
    # nearest-code choices flip on float noise: compare the continuous path
    reference.tokenizer.quantizer = tp.cast(tp.Any, _PassThroughQuantizer())
    x = torch.randn(2, len(info.ch_names), _N_TIMES) * (
        1e-5 if system == "eeg" else 1e-12
    )
    x_ref = x.clone()
    sensor_type = tp.cast(torch.Tensor, reference.tokenizer.sensor_type)
    for kind in sensor_type.unique().tolist():
        group = x[:, sensor_type == kind]
        group = group - group.mean(dim=1, keepdim=True)
        std = group.std(dim=(1, 2), correction=0, keepdim=True)
        x_ref[:, sensor_type == kind] = group / (std + (1e-5 if kind == 0 else 1e-13))
    with torch.no_grad():
        # the first forward fits fresh codebooks by random k-means, even in eval
        expected = reference.encode(x_ref)
    model = _BrainOmniEncoder(copy.deepcopy(reference)).eval()

    positions = _channel_positions(info, 2)
    unplaced = torch.full((2, 1, positions.shape[-1]), INVALID_POS_VALUE)
    with torch.no_grad():
        out = model(
            torch.cat([x, torch.randn(2, 1, _N_TIMES)], dim=1),
            torch.cat([positions, unplaced], dim=1),
        )

    assert out.shape == (2, _N_NEURO, expected.shape[2], _LM_DIM)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


def test_tokenizer_runs_in_fp32_under_autocast() -> None:
    torch.manual_seed(0)
    info = _info("megin")
    reference = braindecode.models.BrainOmni(chs_info=info["chs"], **_TINY_KWARGS)
    model = _BrainOmniEncoder(reference).eval()
    x = torch.randn(2, len(info.ch_names), _N_TIMES) * 1e-12
    positions = _channel_positions(info, 2)
    captured: list[torch.Tensor] = []
    tokenize = model._tokenize

    def captured_tokenize(*args: tp.Any) -> torch.Tensor:
        captured.append(tokenize(*args))
        return captured[-1]

    model._tokenize = captured_tokenize  # type: ignore[method-assign,assignment]
    with torch.no_grad():
        model(x, positions)  # the first forward fits the codebooks
        model(x, positions)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            model(x, positions)
    assert captured[-1].dtype == torch.float32
    torch.testing.assert_close(captured[-1], captured[-2], rtol=0, atol=0)


@test_models.requires_cached(PRETRAINED_NAME)
def test_pretrained_build_on_another_montage():
    model = NtBrainOmni(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=len(_CH_NAMES), n_temporal_samples=256
    )

    with torch.no_grad():
        out = model(
            torch.randn(1, len(_CH_NAMES), 256) * 1e-5,
            _channel_positions(_info("eeg"), 1),
        )

    # a 1 s window is padded to one 2 s tokenizer window of 512 / 64 = 8 tokens
    assert out.shape == (1, 16, 8, 512)
