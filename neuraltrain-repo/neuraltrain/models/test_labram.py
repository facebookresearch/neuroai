# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest
import torch

from .common import INVALID_POS_VALUE
from .labram import (
    NtLabram,
    _build_channel_remapping,
    _LabramChannelWrapper,
)

CH_NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "Fz", "Cz"]
PATCH_SIZE = 50

try:
    from braindecode.models.labram import (  # noqa: F401  # pylint: disable=unused-import
        LABRAM_CHANNEL_ORDER,
    )

    _has_labram_channel_order = True
except ImportError:
    _has_labram_channel_order = False

requires_labram_channel_order = pytest.mark.skipif(
    not _has_labram_channel_order,
    reason="braindecode too old: LABRAM_CHANNEL_ORDER not available",
)


class _RecordingModel(torch.nn.Module):
    """Stands in for a braindecode ``Labram``, recording what it receives."""

    def __init__(self, n_patchs: int = 2):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.patch_size = PATCH_SIZE
        patch_embed = torch.nn.Module()
        patch_embed.n_patchs = n_patchs  # type: ignore[assignment]
        self.patch_embed = torch.nn.Sequential(patch_embed)
        self.temporal_embedding = torch.nn.Parameter(torch.zeros(1, 16, 4))
        self.last_ch_names: list[str] | None = None
        self.last_x_shape: tuple[int, ...] | None = None
        self.last_n_time_slots: int | None = None

    def forward(self, x, ch_names=None, **kwargs):
        self.last_ch_names = ch_names
        self.last_x_shape = tuple(x.shape)
        self.last_n_time_slots = self.temporal_embedding.shape[1]
        return x.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)


def _make_wrapper(names, channel_mapping=None):
    inner = _RecordingModel()
    return _LabramChannelWrapper(inner, names, channel_mapping), inner


@requires_labram_channel_order
def test_wrapper_channel_selection_is_batch_independent():
    wrapper, inner = _make_wrapper(CH_NAMES)
    B, C, T, D = 2, len(CH_NAMES), 50, 2
    pos = torch.full((B, C, D), INVALID_POS_VALUE)
    pos[0, 0, :] = 0.5  # sample 0: Fp1 only
    pos[1, 2, :] = 0.5  # sample 1: C3 only
    wrapper(torch.randn(B, C, T), pos)
    multi_shape = inner.last_x_shape
    wrapper(torch.randn(1, C, T), pos[:1])  # as when sizing the probe at build
    expected = [name.upper() for name in CH_NAMES]
    assert inner.last_ch_names == expected, (
        "positions must not pick channels: fixed probes"
    )
    assert (multi_shape, inner.last_x_shape) == ((B, C, T), (1, C, T))


@requires_labram_channel_order
@pytest.mark.parametrize(
    "names, mapping, kept",
    [
        (["Fp1", "C3", "WEIRD_CH"], None, ["FP1", "C3"]),
        (["Fp1", "E5", "Cz", "E7", "O2"], {"Fp1": "FP1"}, ["FP1", "CZ", "O2"]),  # HBN EGI
    ],
)
def test_wrapper_drops_unknown_channels(names, mapping, kept):
    wrapper, inner = _make_wrapper(names, mapping)
    wrapper(torch.randn(1, len(names), 50), torch.rand(1, len(names), 2))
    assert inner.last_ch_names == kept, "braindecode raises on unknown names"
    assert inner.last_x_shape == (1, len(kept), 50)


@requires_labram_channel_order
def test_wrapper_names_channels_per_call():
    wrapper, inner = _make_wrapper(CH_NAMES)
    other = ["T7", "T8", "Pz"]
    wrapper(torch.randn(1, 3, 50), torch.rand(1, 3, 2), ch_names=other)
    assert inner.last_ch_names == ["T7", "T8", "PZ"]
    assert inner.last_x_shape == (1, 3, 50)
    with pytest.raises(ValueError, match="selects its channel embedding by name"):
        wrapper(torch.randn(1, 3, 50), torch.rand(1, 3, 2))


@requires_labram_channel_order
@pytest.mark.parametrize(
    "n_times, n_patches",
    [
        (25, 1),  # shorter than patch_size -> padded
        (125, 2),  # not divisible -> truncated
        (150, 3),  # exact multiple
        (1000, 20),  # more patches than the embedding holds -> interpolated
    ],
)
def test_wrapper_serves_any_window_length(n_times: int, n_patches: int):
    wrapper, inner = _make_wrapper(CH_NAMES)

    wrapper(
        torch.randn(1, len(CH_NAMES), n_times),
        torch.rand(1, len(CH_NAMES), 2),
    )

    assert inner.last_x_shape == (1, len(CH_NAMES), n_patches * PATCH_SIZE)
    assert inner.patch_embed[0].n_patchs == n_patches
    assert inner.last_n_time_slots == n_patches + 1


def _tiny_labram(names: list[str]) -> torch.nn.Module:
    return NtLabram(
        kwargs=dict(embed_dim=32, num_layers=1, num_heads=2, patch_size=PATCH_SIZE)
    ).build(
        n_spatial_locations=len(names),
        n_temporal_samples=200,
        n_outputs=2,
        chs_info=[{"ch_name": n} for n in names],
    )


@requires_labram_channel_order
def test_wrapper_deepcopies_after_a_training_step():
    # ResetPerStream deep-copies the trained model at each evaluation stream
    model = _tiny_labram(CH_NAMES)
    x, pos = torch.randn(2, len(CH_NAMES), 200), torch.rand(2, len(CH_NAMES), 3)
    model(x, pos).sum().backward()
    clone = copy.deepcopy(model)
    clone.load_state_dict(model.state_dict())  # braindecode reads temporal_embedding
    with torch.no_grad():
        torch.testing.assert_close(clone.eval()(x, pos), model.eval()(x, pos))


@requires_labram_channel_order
def test_wrapper_compiles_without_graph_breaks():
    # channels resolve once on the host, so no call syncs on the device
    names = [*CH_NAMES, "E5"]  # E5 is dropped
    model = _tiny_labram(names).eval()
    x, pos = torch.randn(2, len(names), 200), torch.rand(2, len(names), 3)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x, pos), model(x, pos))


@requires_labram_channel_order
def test_build_channel_remapping():
    assert _build_channel_remapping(["Fp1", "cZ", "O2"]) == {
        "Fp1": "FP1",
        "cZ": "CZ",
        "O2": "O2",
    }, "canonical LABRAM_CHANNEL_ORDER names, matched case-insensitively"
    assert _build_channel_remapping(["Fp1", "NONEXISTENT"]) == {"Fp1": "FP1"}
    explicit = {"E1": "FP1", "Fp1": "FP2"}
    assert _build_channel_remapping(["E1", "Fp1", "Cz"], explicit) == {
        "E1": "FP1",
        "Fp1": "FP2",
        "Cz": "CZ",
    }, "an explicit mapping wins over name matching"
    remap = _build_channel_remapping(
        ["E1", "E2", "Cz"], {"E1": "fp1", "E2": "NOT_AN_ELECTRODE"}
    )
    assert remap == {"E1": "FP1", "Cz": "CZ"}, "overrides are canonicalised or dropped"
    bipolar = _build_channel_remapping(["Fp1-F3"])
    assert bipolar == {"Fp1-F3": "FP1"}, "bipolar names resolve through their anode"


@requires_labram_channel_order
def test_build_channel_remapping_neuromag_space():
    # Mne2013Sample names its sensors MEG 0111, the mapping MEG0111
    mapping = {"MEG0111": "Fp1", "EEG 001": "Cz"}
    remap = _build_channel_remapping(
        ["MEG 0111", "MEG0111", "EEG 001", "EEG001"], mapping
    )
    assert remap == {"MEG 0111": "FP1", "MEG0111": "FP1", "EEG 001": "CZ"}


@requires_labram_channel_order
def test_build_channel_remapping_kit():
    # Gwilliams2022Neural's KIT sensors (MEG 001-MEG 208) are not in labram.json
    names = [f"MEG {i:03d}" for i in range(1, 209)]
    remap = _build_channel_remapping(names, {"MEG0111": "Fp1"})
    assert len(remap) == 208 and len(set(remap.values())) == 88
    assert remap["MEG 001"] == "C2" and remap["MEG 065"] == "TTP7h"
    remap = _build_channel_remapping(
        ["MEG 001", "MEG 209", "MEG 0111"], {"MEG 001": "Fz"}
    )
    assert remap == {"MEG 001": "FZ"}, "the mapping wins; no KIT entry past 208"


@requires_labram_channel_order
def test_build_wraps_only_with_chs_info():
    shapes = dict(n_spatial_locations=len(CH_NAMES), n_temporal_samples=200, n_outputs=2)
    model = NtLabram().build(**shapes, chs_info=[{"ch_name": n} for n in CH_NAMES])
    assert isinstance(model, _LabramChannelWrapper)
    assert model._resolve(CH_NAMES)[0] == [n.upper() for n in CH_NAMES]
    assert not isinstance(NtLabram().build(**shapes), _LabramChannelWrapper)


PRETRAINED_NAME = "braindecode/labram-pretrained"


def _pretrained_weights_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.utils import EntryNotFoundError

        result = try_to_load_from_cache(PRETRAINED_NAME, "model.safetensors")
        return isinstance(result, str)
    except (ImportError, EntryNotFoundError):
        return False


requires_pretrained = pytest.mark.skipif(
    not _pretrained_weights_available(),
    reason=f"Pretrained weights for {PRETRAINED_NAME!r} not cached locally",
)


@pytest.fixture(scope="module")
def pretrained_wrapper() -> _LabramChannelWrapper:
    model = NtLabram(from_pretrained_name=PRETRAINED_NAME).build(
        n_spatial_locations=len(CH_NAMES),
        n_temporal_samples=800,
        n_outputs=None,
        chs_info=[{"ch_name": n} for n in CH_NAMES],
    )
    assert isinstance(model, _LabramChannelWrapper)
    return model


@requires_pretrained
@pytest.mark.parametrize(
    "n_times, n_patches",
    [
        (100, 1),  # shorter than patch_size -> padded
        (500, 2),  # not divisible -> truncated
        (800, 4),  # exact multiple
        (3000, 15),  # matches pretraining
        (6000, 30),  # longer than pretraining -> interpolated embedding
    ],
)
def test_pretrained_forward(
    pretrained_wrapper: _LabramChannelWrapper, n_times: int, n_patches: int
):
    x = torch.randn(1, len(CH_NAMES), n_times)
    pos = torch.rand(1, len(CH_NAMES), 3)

    with torch.no_grad():
        out = pretrained_wrapper(x, pos)

    # return_all_tokens: (B, n_channels * n_patches + CLS, embed_dim)
    assert out.shape[:2] == (1, len(CH_NAMES) * n_patches + 1)


@requires_pretrained
def test_pretrained_forward_other_montage(pretrained_wrapper: _LabramChannelWrapper):
    other = ["T7", "T8", "Pz", "NOT_AN_ELECTRODE"]

    with torch.no_grad():
        out = pretrained_wrapper(
            torch.randn(1, len(other), 400),
            torch.rand(1, len(other), 3),
            ch_names=other,
        )

    assert out.shape[:2] == (1, 3 * 2 + 1), "the unknown name must be dropped"
