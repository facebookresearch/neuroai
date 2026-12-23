# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from unittest import mock

import braindecode.models
import mne
import numpy as np
import pytest
import torch

import neuralset as ns
from neuraltrain.models.common import INVALID_POS_VALUE

from . import megxl, test_models
from .megxl import _REVISION, NtMegXl, _MegXlEncoder

HUB_NAME = "braindecode/megxl-pretrained"
UPSTREAM_NAME = "pnpl/MEG-XL"
_TINY_KWARGS: dict[str, tp.Any] = dict(
    latent_dim=32, num_layers=2, num_heads=4, fourier_pos_dim=16
)
FIFF = mne.io.constants.FIFF
_COILS = {
    "ctf": FIFF.FIFFV_COIL_CTF_GRAD,
    "kit": FIFF.FIFFV_COIL_KIT_GRAD,
    "4d": FIFF.FIFFV_COIL_MAGNES_MAG,
    "opm": FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2,
}


def _tiny() -> _MegXlEncoder:
    model = NtMegXl(kwargs=_TINY_KWARGS).build()
    assert isinstance(model, _MegXlEncoder)
    return model


def _info(system: str, n_chans: int = 6) -> mne.Info:
    """MEGIN mixes magnetometers and planar gradiometers; MNE types the others "mag"."""
    ch_types = ["grad", "grad", "mag"] * (n_chans // 3) if system == "megin" else "mag"
    info = mne.create_info([f"MEG{i:03d}" for i in range(n_chans)], 50.0, ch_types)
    rng = np.random.default_rng(0)
    for ch in info["chs"]:
        ch["loc"][:] = rng.normal(size=12) / 10
        if system in _COILS:
            ch["coil_type"] = _COILS[system]
    return info


def _channel_positions(info: mne.Info, batch_size: int) -> torch.Tensor:
    """As given by megxl.yaml's extractor."""
    extractor = ns.extractors.MegChannelFeatures(
        neuro=ns.extractors.MegExtractor(),
        coord_frame="device",
        normalize=None,
        coil_class_source="coil_type",
    )
    raw = mne.io.RawArray(np.zeros((len(info.ch_names), 10)), info, verbose=False)
    ta = ns.extractors.neuro.MneTimedArray.from_native(raw)
    return extractor._per_recording(mock.Mock(), ta).expand(batch_size, -1, -1).clone()


@pytest.mark.parametrize("system", ["megin", "megin_mags", "ctf", "kit", "4d", "opm"])
def test_matches_braindecode_encode_and_ignores_unplaced_channels(system: str) -> None:
    torch.manual_seed(0)
    info = _info(system)
    reference = braindecode.models.MEGXL(
        chs_info=info["chs"], n_outputs=1, sfreq=50.0, **_TINY_KWARGS
    ).eval()
    model = _tiny().eval()
    missing, unexpected = model.model.load_state_dict(
        reference.state_dict(), strict=False
    )
    assert not missing and set(unexpected) == {"final_layer.weight", "final_layer.bias"}
    x = torch.randn(2, len(info.ch_names), 250)
    with torch.no_grad():
        expected = reference.encode(x)
        positions = _channel_positions(info, 2)
        unplaced = torch.full((2, 1, positions.shape[-1]), INVALID_POS_VALUE)
        out = model(
            torch.cat([x, torch.randn(2, 1, 250)], dim=1),
            torch.cat([positions, unplaced], dim=1),
        )
    assert out.shape == (2, len(info.ch_names) + 1, 21, 32)
    torch.testing.assert_close(out[:, :-1], expected, rtol=1e-4, atol=1e-5)
    assert not out[:, -1].any()


@pytest.mark.parametrize("n_chans,n_times,n_tokens", [(6, 25, 3), (12, 150, 13)])
def test_megxl_forward(n_chans: int, n_times: int, n_tokens: int) -> None:
    model = _tiny()
    positions = _channel_positions(_info("megin", n_chans), 2)
    positions[1, 0] = INVALID_POS_VALUE
    meg = torch.randn(2, n_chans, n_times)
    out = model(meg, positions)
    assert out.shape == (2, n_chans, n_tokens, 32)
    out.mean().backward()
    assert all(p.grad is None for p in model.model.encoder.parameters())
    assert all(p.grad is None for p in model.model.quantizer.parameters())
    with torch.no_grad():
        out = model.eval()(meg, positions)
        dropped = model(meg[1:, 1:], positions[1:, 1:])
    assert not out[1, 0].any()
    torch.testing.assert_close(out[1:, 1:], dropped, msg="masking != dropping")


def test_megxl_recomputes_large_inputs_identically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _tiny().train()  # dropout on
    positions = _channel_positions(_info("megin"), 2)
    positions[1, 0] = INVALID_POS_VALUE
    meg = torch.randn(2, 6, 25)
    calls: list[int] = []
    original = megxl.checkpoint

    def counted(*args: tp.Any, **kwargs: tp.Any) -> tp.Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(megxl, "checkpoint", counted)
    results = []
    for limit in (10**9, 0):  # never, then always beyond the limit
        monkeypatch.setattr(megxl, "_CHECKPOINT_ABOVE_TOKENS", limit)
        model.zero_grad()
        torch.manual_seed(0)
        out = model(meg, positions)
        out.square().mean().backward()
        grads = {
            k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
        }
        results.append((out.detach(), grads))
    assert len(calls) == len(model.model.blocks), "recomputed only past the limit"
    torch.testing.assert_close(results[1][0], results[0][0])
    assert results[1][1].keys() == results[0][1].keys()
    for key, grad in results[0][1].items():
        torch.testing.assert_close(results[1][1][key], grad)


def test_megxl_errors() -> None:
    with pytest.raises(ValueError, match="50.0 Hz"):
        NtMegXl().build(frequency=100.0)
    with pytest.raises(ValueError, match="8 features"):
        _tiny()(torch.randn(1, 4, 50), torch.randn(1, 4, 3))


@test_models.requires_cached(UPSTREAM_NAME, "meg-xl-med.ckpt", megxl._UPSTREAM_REVISION)
def test_megxl_pretrained() -> None:
    model = NtMegXl(upstream_checkpoint="meg-xl-med.ckpt").build().eval()
    torch.manual_seed(0)
    meg = torch.randn(1, 6, 60)
    position = torch.randn(1, 6, 3)
    direction = torch.nn.functional.normalize(torch.randn(1, 6, 3), dim=-1)
    grad = torch.tensor([0.0, 1, 1, 0, 1, 1])[None, :, None]
    coil = torch.cat([1 - grad, grad], dim=-1)
    with torch.no_grad():
        out = model(meg, torch.cat([position, direction, coil], dim=-1))
    assert out.shape == (1, 6, 5, 512)
    # from the upstream MEG-XL forward on the same input
    expected_last_token = [0.604039, -1.397863, -3.292630, -0.801329, 3.353050, 0.751775]
    expected_first_channel = [0.617683, -0.247958, 2.522822, 1.019611, -0.571417]
    torch.testing.assert_close(
        out[0, :, -1, 0], torch.tensor(expected_last_token), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        out[0, 0, :, 1], torch.tensor(expected_first_channel), atol=1e-4, rtol=1e-4
    )


@test_models.requires_cached(
    UPSTREAM_NAME, "meg-xl-med-v2.ckpt", megxl._UPSTREAM_REVISION
)
@test_models.requires_cached(HUB_NAME, revision=_REVISION)
def test_hub_weights_are_the_converted_v2_checkpoint() -> None:
    hub = NtMegXl(from_pretrained_name=HUB_NAME).build()
    converted = NtMegXl(upstream_checkpoint="meg-xl-med-v2.ckpt").build()
    state = converted.state_dict()
    assert hub.state_dict().keys() == state.keys()
    for key, value in hub.state_dict().items():
        assert torch.equal(value, state[key]), key
