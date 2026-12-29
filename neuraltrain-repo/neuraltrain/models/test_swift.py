# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch

from neuraltrain.models.swift import NtSwift


def test_swift_pads_time_to_whole_windows() -> None:
    encoder = NtSwift(pretrained=False).build().eval()

    with torch.no_grad():
        output = encoder(torch.randn(1, 96, 96, 96, 25))

    assert output.shape == (1, 2 * 160, 288)  # 2 windows of 2 x 2 x 2 x 20 tokens


def test_swift_loads_its_checkpoint_strictly(tmp_path: Path) -> None:
    state = NtSwift(pretrained=False).build().state_dict()
    unused = {
        k: torch.zeros(1)
        for k in ("model.head.weight", "emb_mlp.fc1.weight", "model.norm.weight")
    }
    torch.save({"state_dict": state | unused}, tmp_path / "swift.ckpt")

    encoder = NtSwift(checkpoint_path=str(tmp_path / "swift.ckpt")).build()

    assert all(torch.equal(encoder.state_dict()[k], v) for k, v in state.items())
