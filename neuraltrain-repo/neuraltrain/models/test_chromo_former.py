# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from pathlib import Path

import torch

from .chromo_former import ChromoFormer, ChromoFormerNet

_N_CHANS = 20
_N_TIMES = 150


def _build(n_outputs: int | None) -> torch.nn.Module:
    return ChromoFormer().build(
        n_spatial_locations=_N_CHANS,
        n_temporal_samples=_N_TIMES,
        n_outputs=n_outputs,
    )


def test_optode_positions_are_used() -> None:
    model = _build(3).eval()
    positions = torch.zeros(2, _N_CHANS, 3)
    with torch.no_grad():
        out = model(torch.randn(2, _N_CHANS, _N_TIMES), channel_positions=positions)
    assert out.shape == (2, 3)


def test_single_stream_variant() -> None:
    model = ChromoFormer(use_conv_stream=False).build(_N_CHANS, _N_TIMES, 2).eval()
    with torch.no_grad():
        out = model(torch.randn(1, _N_CHANS, _N_TIMES))
    assert out.shape == (1, 2)


def test_any_channel_count() -> None:
    """Stream A is padded; Stream B reads the channel axis it is given."""
    model = _build(2).eval()
    with torch.no_grad():
        out = model(torch.randn(1, _N_CHANS + 3, _N_TIMES))
    assert out.shape == (1, 2)


def test_single_sample_window_has_no_slope() -> None:
    model = _build(2).eval()
    with torch.no_grad():
        out = model(torch.randn(1, _N_CHANS, 1))
    assert torch.isfinite(out).all()


def test_large_batch_exceeds_cuda_pad_grid_limit() -> None:
    """Padding all B*C rows at once fails on CUDA above 65535 rows."""
    model = ChromoFormer(use_conv_stream=False).build(_N_CHANS, 10, 2).eval()
    x = torch.randn(4000, _N_CHANS, 10)  # 80,000 rows > 65,535
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4000, 2)
    assert torch.isfinite(out).all()


def test_pretrained_stream_b_is_loaded(tmp_path: Path) -> None:
    """``pretrained_path`` restores Stream B and leaves Stream A random."""
    reference = ChromoFormerNet(_N_CHANS, 2, d_model=32, n_layers=1)
    state = {
        key: value
        for key, value in reference.state_dict().items()
        if not key.startswith(("conv_", "head"))
    }
    checkpoint = tmp_path / "stream_b.pt"
    torch.save(state, checkpoint)
    model = ChromoFormer(d_model=32, n_layers=1, pretrained_path=str(checkpoint)).build(
        _N_CHANS, _N_TIMES, 2
    )
    loaded = model.state_dict()
    for key, value in state.items():
        torch.testing.assert_close(loaded[key], value)
