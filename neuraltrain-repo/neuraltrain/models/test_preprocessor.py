# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pytest
import torch

from .common import INVALID_POS_VALUE
from .preprocessor import OnTheFlyPreprocessor, OnTheFlyPreprocessorModel


@pytest.fixture
def fake_meg() -> torch.Tensor:
    batch_size = 4
    n_channels = 8
    n_times = 120
    meg = torch.randn(batch_size, n_channels, n_times)
    return meg


@pytest.mark.parametrize("update_ch_pos", [True, False])
def test_on_the_fly_preprocessor_ptp_threshold(
    fake_meg: torch.Tensor,
    update_ch_pos: bool,
) -> None:
    batch_size, in_channels, _ = fake_meg.shape
    fake_meg[0, 0, :] *= 100  # One obviously bad channel

    channel_positions = torch.randn(batch_size, in_channels, 2)

    preproc = OnTheFlyPreprocessor(
        ptp_threshold=10.0,
        update_ch_pos=update_ch_pos,
    ).build()
    assert isinstance(preproc, OnTheFlyPreprocessorModel)

    x_out, ch_pos_out = preproc(fake_meg, channel_positions=channel_positions)
    assert x_out.shape == fake_meg.shape

    if update_ch_pos:
        assert all(ch_pos_out[0, 0, :] == INVALID_POS_VALUE)


@pytest.mark.parametrize(
    "scaler,scale_dim",
    [
        [None, None],
        [0.5, None],
        [2.0, None],
        ["StandardScaler", 1],
        ["StandardScaler", [1, 2]],
        ["StandardScaler", None],
        ["RobustScaler", 1],
        ["RobustScaler", None],
        ["QuantileAbsScaler", -1],
        ["QuantileAbsScaler", None],
    ],
)
def test_on_the_fly_preprocessor_scaler(
    fake_meg: torch.Tensor,
    scaler: (
        None | float | tp.Literal["RobustScaler", "StandardScaler", "QuantileAbsScaler"]
    ),
    scale_dim: None | int | list[int],
) -> None:
    preproc = OnTheFlyPreprocessor(
        scaler=scaler,
        scale_dim=scale_dim,
    ).build()
    assert isinstance(preproc, OnTheFlyPreprocessorModel)

    x_out, _ = preproc(fake_meg)
    if isinstance(scaler, float):
        assert torch.allclose(x_out, fake_meg * scaler)
        return

    if scaler == "RobustScaler":
        stats = x_out.quantile(
            torch.tensor([0.25, 0.5, 0.75]),
            dim=scale_dim,
            keepdim=True,
        )
        loc, scale = stats[1], stats[2] - stats[0]
    elif scaler == "StandardScaler":
        loc = x_out.mean(dim=scale_dim, keepdim=True)
        scale = x_out.std(dim=scale_dim, keepdim=True)
    else:
        return

    assert torch.allclose(loc, torch.zeros_like(loc), atol=1e-5)
    assert torch.allclose(scale, torch.ones_like(loc), atol=1e-5)


def test_on_the_fly_preprocessor_clamp(fake_meg: torch.Tensor) -> None:
    fake_meg[:, :, 0] = 10.0
    clamp = 3.0

    preproc = OnTheFlyPreprocessor(
        clamp=clamp,
    ).build()
    assert isinstance(preproc, OnTheFlyPreprocessorModel)

    x_out, _ = preproc(fake_meg)
    assert torch.allclose(x_out[:, :, 0], torch.tensor(clamp))


@pytest.mark.parametrize("quantile", [0.5, 0.75, 0.95])
def test_quantile_abs_scaler(quantile: float) -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 3, 200)
    x[:, 0] = 0.0
    preproc = OnTheFlyPreprocessor(
        scaler="QuantileAbsScaler",
        scaler_quantile=quantile,
        scale_dim=-1,
    ).build()
    x_out, _ = preproc(x)
    expected_q = torch.quantile(x.abs(), quantile, dim=-1, keepdim=True)
    expected_q[expected_q == 0.0] = 1.0
    torch.testing.assert_close(x_out, x / expected_q, atol=1e-6, rtol=0)
    assert (x_out[:, 0] == 0.0).all(), "a zero channel must stay zero, not NaN"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64], ids=str)
@pytest.mark.parametrize("scaler", ["RobustScaler", "QuantileAbsScaler"])
def test_quantile_scalers_keep_the_input_dtype(
    scaler: tp.Literal["RobustScaler", "QuantileAbsScaler"], dtype: torch.dtype
) -> None:
    # torch.quantile takes float32 and float64 only; mixed precision feeds bf16/fp16
    x = torch.randn(2, 3, 50).to(dtype)
    preproc = OnTheFlyPreprocessor(scaler=scaler, scale_dim=-1).build()
    x_out, _ = preproc(x)
    assert x_out.dtype == dtype
    expected, _ = preproc(x.float())
    torch.testing.assert_close(x_out.float(), expected, rtol=0.02, atol=0.02)


def test_minmax_scaler() -> None:
    x = torch.randn(2, 3, 50)
    x[:, 0, :] *= 100.0
    x[:, 1, :] = 5.0
    x_out, _ = OnTheFlyPreprocessor(scaler="MinMaxScaler").build()(x)
    assert x_out.min() >= -1.0 - 1e-6
    assert x_out.max() <= 1.0 + 1e-6
    assert torch.allclose(x_out[:, 1], torch.tensor(-1.0)), "constant channel"


@pytest.mark.parametrize(
    "scaler", ["RobustScaler", "StandardScaler", "QuantileAbsScaler", "MinMaxScaler"]
)
def test_scalers_backpropagate(scaler: str) -> None:
    model = OnTheFlyPreprocessor(scaler=scaler, scale_dim=-1).build()  # type: ignore[arg-type]
    x = torch.randn(2, 3, 50, requires_grad=True)
    y = torch.cat([x[:, :2], torch.zeros_like(x[:, 2:])], dim=1)  # a constant channel
    out, _ = model(y)
    out.sum().backward()
    msg = "scaling a trainable layer's output (e.g. a channel adapter) must backprop"
    assert x.grad is not None and torch.isfinite(x.grad).all(), msg
