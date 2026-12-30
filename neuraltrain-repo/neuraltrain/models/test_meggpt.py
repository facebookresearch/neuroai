# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np
import pytest
import torch

from . import meggpt, test_models
from .meggpt import _REVISION, NtMegGpt, _MegGptEncoder, _reflect_pad_left

HUB_NAME = "braindecode/meggpt-pretrained"


def _build() -> _MegGptEncoder:
    model = NtMegGpt(kwargs={"drop_prob": 0.0}).build(n_spatial_locations=52)
    assert isinstance(model, _MegGptEncoder)
    return model


@pytest.mark.parametrize(
    "n_times,n_decoded", [(125, 128), (750, 128), (40, 48), (62, 64)]
)
def test_meggpt_forward(n_times: int, n_decoded: int) -> None:
    with torch.no_grad():
        out = _build().eval()(torch.randn(2, 52, n_times))
    assert out.shape == (2, 52, n_decoded, 256)


def test_last_window_decodes_as_braindecode_last_segment() -> None:
    torch.manual_seed(0)
    model = _build().eval()
    x = torch.randn(2, 52, 300)
    with torch.no_grad():
        expected = model.model(x, return_features=True)["tokens"][:, :, -16:]
        torch.testing.assert_close(model(x)[:, :, -16:], expected, rtol=1e-4, atol=1e-4)


def test_straight_through_trains_an_adapter() -> None:
    adapter = torch.nn.Conv1d(10, 52, 1)
    model = _build()
    model(adapter(torch.randn(1, 10, 40))).mean().backward()
    assert adapter.weight.grad is not None and adapter.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.model.tokenizer.parameters())


@pytest.mark.parametrize("needs_grad", [True, False])
def test_frozen_layers_are_recomputed_for_the_adapter_backward(
    monkeypatch: pytest.MonkeyPatch, needs_grad: bool
) -> None:
    """A frozen encoder is in eval mode: memory is saved whenever a backward comes."""
    model = _build().eval().requires_grad_(False)
    calls: list[int] = []

    def _checkpoint(layer: tp.Any, h: torch.Tensor, **_: tp.Any) -> torch.Tensor:
        calls.append(1)
        return layer(h)

    monkeypatch.setattr(meggpt, "checkpoint", _checkpoint)
    model(torch.randn(1, 52, 40, requires_grad=needs_grad))
    assert len(calls) == (len(model.model.layers) if needs_grad else 0)


def test_tokenizer_chunks_the_gru_beyond_cudnn_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    model = _build()
    x = torch.randn(3, 52, 125, requires_grad=True)
    expected = model.tokenize(x)
    (grad,) = torch.autograd.grad(expected.square().sum(), x)
    calls = []
    model.model.tokenizer.rnn.register_forward_hook(lambda *_: calls.append(1))
    monkeypatch.setattr(meggpt, "_GRU_MAX_STEPS", 3 * 52 * 125)  # the whole batch fits
    model.tokenize(x)
    assert len(calls) == 1
    calls.clear()
    monkeypatch.setattr(meggpt, "_GRU_MAX_STEPS", 14 * 125)  # chunks of <= 7 sequences
    out = model.tokenize(x)
    assert len(calls) == 23, "156 sequences / 7"
    torch.testing.assert_close(out, expected)
    (chunked_grad,) = torch.autograd.grad(out.square().sum(), x)
    torch.testing.assert_close(
        chunked_grad, grad, rtol=1e-4, atol=1e-4, msg="beyond float reordering"
    )


def test_tokenizer_runs_in_fp32_under_autocast() -> None:
    model = _build()
    x = torch.randn(1, 52, 125)
    expected = model.tokenize(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.tokenize(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("n_times", [1, 5, 40, 84, 125])
def test_reflect_pad_left_matches_numpy(n_times: int) -> None:
    x = torch.randn(2, 3, n_times)
    expected = np.pad(x.numpy(), ((0, 0), (0, 0), (84, 0)), mode="reflect")
    if n_times == 1:  # numpy reflects a single sample into itself
        expected = np.repeat(x.numpy(), 85, axis=-1)
    np.testing.assert_allclose(_reflect_pad_left(x, 84).numpy(), expected)


def test_meggpt_errors() -> None:
    with pytest.raises(ValueError, match="ChannelProjection"):
        NtMegGpt().build(n_spatial_locations=306)
    with pytest.raises(ValueError, match="250.0 Hz"):
        NtMegGpt().build(n_spatial_locations=52, frequency=120.0)
    with pytest.raises(ValueError, match="at least 16"):
        _build()(torch.randn(1, 52, 10))


@test_models.requires_cached(HUB_NAME, revision=_REVISION)
def test_meggpt_pretrained() -> None:
    model = NtMegGpt(from_pretrained_name=HUB_NAME).build(n_spatial_locations=52)
    model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        out = model(torch.randn(1, 52, 125))
    assert out.shape == (1, 52, 128, 256)
    # from the upstream tokenizer and decoder on the same windows (parity_model.py)
    expected_last = [-1.52441, -0.00616, -1.52369, -4.70789, -4.36024, 1.68172]
    expected_first_parcel = [1.12178, 1.02062, 1.625, -1.74649]
    torch.testing.assert_close(
        out[0, :6, -1, 0], torch.tensor(expected_last), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        out[0, 0, ::32, 1], torch.tensor(expected_first_parcel), atol=1e-4, rtol=1e-4
    )
