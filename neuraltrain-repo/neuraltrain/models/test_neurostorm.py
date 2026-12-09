# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch
from torch import nn

from neuraltrain.models.neurostorm import loader
from neuraltrain.models.neurostorm.mamba_swin4d import MambaSwin4D, _LinearScan
from neuraltrain.models.neurostorm.model import _NeuroStormBackbone


def test_short_clip_is_padded_to_one_window_of_160_tokens() -> None:
    backbone = _NeuroStormBackbone(MambaSwin4D()).eval()

    with torch.no_grad():
        assert backbone(torch.randn(1, 96, 96, 96, 7)).shape == (1, 160, 288)


def test_checkpoint_loads_the_encoder_strictly(tmp_path: Path) -> None:
    encoder = nn.Linear(2, 2)
    tensors = {f"model.{k}": torch.ones_like(v) for k, v in encoder.state_dict().items()}
    decoder = {"model.decoder_pred.weight": torch.zeros(1)}
    torch.save({"state_dict": tensors | decoder}, tmp_path / "neurostorm.ckpt")

    loader.load_checkpoint(encoder, tmp_path / "neurostorm.ckpt")

    assert torch.equal(encoder.weight, torch.ones(2, 2))


def test_linear_scan_matches_the_recurrence() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.rand(2, 13, 3, generator=generator).double().requires_grad_()
    x = torch.randn(2, 13, 3, generator=generator).double().requires_grad_()
    h, expected = torch.zeros(2, 3, dtype=torch.float64), []
    for t in range(13):  # h[t] = a[t] * h[t - 1] + x[t]
        h = a[:, t] * h + x[:, t]
        expected.append(h)

    torch.testing.assert_close(_LinearScan.apply(a, x), torch.stack(expected, 1))
    assert torch.autograd.gradcheck(_LinearScan.apply, (a, x))
