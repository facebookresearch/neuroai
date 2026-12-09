# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import types

import braindecode.models
import pytest
import torch

from .common import INVALID_POS_VALUE, remap_chs_info, resolve_with_anode_fallback
from .reve import NtReve, _ReveWrapper

BANK_CH_NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "Fz", "Cz"]
PRETRAINED_NAME = "brain-bzh/reve-base"

_EMBED_DIM = 16
_N_TIMES = 90
_PATCH_SIZE = 50
_PATCH_OVERLAP = 10
_N_OUTPUTS = 2
_N_PATCHES = 2  # unfold(size=50, step=40) tiles 90 samples into 2 patches

_TINY_REVE_KWARGS = dict(
    embed_dim=_EMBED_DIM,
    depth=1,
    heads=2,
    head_dim=8,
    patch_size=_PATCH_SIZE,
    patch_overlap=_PATCH_OVERLAP,
)


def _make_reve(ch_names: list[str], n_outputs: int = _N_OUTPUTS):
    return braindecode.models.REVE(
        n_outputs=n_outputs,
        n_chans=len(ch_names),
        n_times=_N_TIMES,
        chs_info=[{"ch_name": n} for n in ch_names],
        **_TINY_REVE_KWARGS,
    )


@pytest.mark.parametrize("encoder_only", [False, True])
def test_wrapper_forward(encoder_only):
    ch_all = ["Fp1", "Fp2", "C3", "C4"]
    ch_sub = ["Fp1", "C3"] if not encoder_only else ["Fp1", "C4"]

    wrapper_plain = _ReveWrapper(_make_reve(ch_all), encoder_only=encoder_only)
    wrapper_subset = _ReveWrapper(
        _make_reve(ch_sub),
        channel_indices=[0, 2] if not encoder_only else [0, 3],
        encoder_only=encoder_only,
    )

    with torch.no_grad():
        out = wrapper_plain(torch.randn(2, 4, _N_TIMES))
        out_sub = wrapper_subset(torch.randn(1, 4, _N_TIMES))

    if encoder_only:
        assert out.shape == (2, len(ch_all) * _N_PATCHES, _EMBED_DIM)
        assert out_sub.shape == (1, len(ch_sub) * _N_PATCHES, _EMBED_DIM)
    else:
        assert out.shape == (2, _N_OUTPUTS)
        assert out_sub.shape == (1, _N_OUTPUTS)


@pytest.mark.parametrize("unplaced, n_kept", [(None, 4), (1, 3)])
def test_wrapper_takes_positions_from_the_batch(unplaced, n_kept):
    wrapper = _ReveWrapper(
        _make_reve(["Fp1", "Fp2", "C3", "C4"]), encoder_only=True
    ).eval()
    positions = torch.rand(2, 4, 3) * 0.1
    if unplaced is not None:
        positions[:, unplaced] = INVALID_POS_VALUE

    eeg = torch.randn(2, 4, _N_TIMES)
    with torch.no_grad():
        out = wrapper(eeg, channel_positions=positions)
        elsewhere = wrapper(eeg, channel_positions=positions.flip(1))

    assert out.shape == (2, n_kept * _N_PATCHES, _EMBED_DIM)
    assert not torch.allclose(out, elsewhere), "positions do not reach REVE"


@pytest.mark.parametrize("channel_indices, n_chans", [(None, 4), ([0, 3], 2)])
def test_wrapper_prefers_the_bank_it_was_built_with(channel_indices, n_chans):
    ch_names = ["Fp1", "Fp2", "C3", "C4"] if channel_indices is None else ["Fp1", "C4"]
    model = _make_reve(ch_names)
    bank = torch.rand(n_chans, 3) * 0.1
    wrapper = _ReveWrapper(model, channel_indices, True, bank).eval()

    eeg = torch.randn(2, 4, _N_TIMES)
    # the same model without a bank, handed the bank's coordinates by the batch
    as_batch = torch.zeros(2, 4, 3)
    as_batch[:, channel_indices if channel_indices is not None else slice(None)] = bank
    plain = _ReveWrapper(model, channel_indices, encoder_only=True).eval()

    with torch.no_grad():
        out = wrapper(eeg, channel_positions=torch.rand(2, 4, 3) * 0.1)
        expected = plain(eeg, channel_positions=as_batch)

    assert out.shape == (2, n_chans * _N_PATCHES, _EMBED_DIM)
    assert torch.equal(out, expected), "the batch's coordinates beat the bank's"


def test_remap_chs_info():
    chs = [{"ch_name": "C3"}, {"ch_name": "C4"}]
    assert remap_chs_info(chs, None) is chs

    result = remap_chs_info(
        [{"ch_name": "EEG 001"}, {"ch_name": "EEG 002"}, {"ch_name": "Cz"}],
        {"EEG 001": "Fp1", "EEG 002": "Fp2"},
    )
    assert [ch["ch_name"] for ch in result] == ["Fp1", "Fp2", "Cz"]


def _make_mock_bank(names: list[str]):
    bank = types.SimpleNamespace()
    bank.mapping = {n: i for i, n in enumerate(names)}
    bank.embedding = torch.randn(len(names), 3)
    return bank


@pytest.mark.parametrize(
    "ch_name, bank_names, expected, used_anode",
    [
        ("Fp1", ["Fp1", "Cz"], ["Fp1"], False),
        ("FP1", ["Fp1", "Cz"], ["Fp1"], False),
        ("FP1-F3", ["Fp1", "F3", "Cz"], ["Fp1", "F3"], False),  # midpoint
        ("Fp1-F3", ["Fp1", "Cz"], ["Fp1"], True),
        ("C3-M2", ["C3", "M2", "Cz"], ["C3"], True),  # mastoid reference: anode
        ("Fp1-F3", ["F3", "Cz"], None, False),
        ("BOGUS", ["Fp1", "Cz"], None, False),
    ],
)
def test_bank_lookup_resolves_case_and_bipolar(ch_name, bank_names, expected, used_anode):
    bank = _make_mock_bank(bank_names)
    position, anode = resolve_with_anode_fallback(ch_name, NtReve._bank_lookup(bank))
    if expected is None:
        assert position is None, f"{ch_name!r} unexpectedly resolved in {bank_names}"
        return
    rows = bank.embedding[[bank.mapping[n] for n in expected]]
    assert position is not None and torch.allclose(position, rows.mean(0))
    assert anode == used_anode


class _EchoPositions(torch.nn.Module):
    def forward(self, eeg, pos=None, **kwargs):
        return pos


def test_wrapper_jitters_positions_in_training_only():
    wrapper = _ReveWrapper(_EchoPositions())
    positions = torch.rand(2, 4, 3) * 0.1
    jittered = wrapper(torch.randn(2, 4, _N_TIMES), channel_positions=positions)
    assert 0 < (jittered - positions).abs().max() < 0.02
    assert torch.allclose(jittered[0] - positions[0], jittered[1] - positions[1])
    wrapper.eval()
    assert torch.equal(wrapper(torch.randn(2, 4, _N_TIMES), positions), positions)


def test_wrapper_snaps_batch_positions_to_the_bank():
    bank = torch.eye(3) * 0.1
    wrapper = _ReveWrapper(_EchoPositions(), snap_bank=bank).eval()
    snapped = wrapper(torch.randn(1, 2, _N_TIMES), bank[[2, 0]][None] + 0.01)
    assert torch.equal(snapped, bank[[2, 0]][None])


@pytest.mark.parametrize(
    "ch_names, bank_placed",
    [(["Fp1", "Fp2", "Cz", "BOGUS"], True), (["Fp1", "Fp2", "BOGUS"], False)],
)
def test_build_places_by_name_from_three_quarters(ch_names, bank_placed):
    model = NtReve(kwargs=_TINY_REVE_KWARGS).build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=_N_TIMES,
        n_outputs=_N_OUTPUTS,
        chs_info=[{"ch_name": n} for n in ch_names],
    )
    assert (model.bank_positions is not None) == bank_placed
    if bank_placed:
        assert model.channel_indices.tolist() == [0, 1, 2]
        return
    assert model.channel_indices is None and model.model.n_chans == len(ch_names)
    positions = torch.rand(2, len(ch_names), 3) * 0.1
    with torch.no_grad():
        out = model(torch.randn(2, len(ch_names), _N_TIMES), channel_positions=positions)
    assert out.shape == (2, _N_OUTPUTS)


def _pretrained_weights_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        result = try_to_load_from_cache(PRETRAINED_NAME, "model.safetensors")
        return isinstance(result, str)
    except (ImportError, Exception):
        return False


requires_pretrained = pytest.mark.skipif(
    not _pretrained_weights_available(),
    reason=f"Pretrained weights for {PRETRAINED_NAME!r} not cached locally",
)


@requires_pretrained
def test_build_pretrained():
    cfg = NtReve(from_pretrained_name=PRETRAINED_NAME)
    known = [{"ch_name": n} for n in BANK_CH_NAMES]
    model_cls = cfg.build(
        n_spatial_locations=len(known),
        n_temporal_samples=400,
        n_outputs=2,
        chs_info=known,
    )
    assert isinstance(model_cls, _ReveWrapper) and not model_cls.encoder_only
    assert model_cls.channel_indices is None, "every channel known: no subsetting"
    ch_names = BANK_CH_NAMES + ["BOGUS_CH"]
    chs_info = [{"ch_name": n} for n in ch_names]
    model_enc = cfg.build(
        n_spatial_locations=len(ch_names),
        n_temporal_samples=400,
        n_outputs=None,
        chs_info=chs_info,
    )
    assert isinstance(model_enc, _ReveWrapper) and model_enc.encoder_only
    assert model_enc.channel_indices is not None
    kept = list(range(len(BANK_CH_NAMES)))
    assert model_enc.channel_indices.tolist() == kept, "channels off the bank dropped"
    with torch.no_grad():
        out = model_enc(torch.randn(1, len(ch_names), 400))
    assert out.ndim == 3 and out.shape[0] == 1
