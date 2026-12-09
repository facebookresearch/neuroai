# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import torch

from .omnifmri import loader
from .omnifmri.model import _OmniFmriBackbone
from .omnifmri.vision_transformer import OmniFmriEncoder, select_patches

_TOY = dict(img_size=16, frames=4, embed_dim=8, depth=1, num_heads=2)


def test_patches_skip_the_background_and_merge_smooth_regions() -> None:
    x = torch.zeros(1, 4, 16, 16, 16)
    x[..., :8, :8, :8] = 1.0  # constant: one 8³ token
    x[..., 8:, :8, :8] = torch.randn(4, 8, 8, 8)  # varying: eight 4³ tokens
    x[..., 8:12, 8:12, 8:12] = 0.005  # below the background level
    fine, coarse = select_patches(x)
    assert coarse.nonzero().tolist() == [[0, 0, 0, 0]]
    assert fine.sum() == 8 and fine[0, 2:, :2, :2].all()


@torch.no_grad()
def test_samples_do_not_see_the_padding_of_their_batch() -> None:
    backbone = _OmniFmriBackbone(OmniFmriEncoder(**_TOY).eval())
    x = torch.randn(2, 16, 16, 16, 9)  # 9 frames: 3 windows of 4, zero-padded
    x[1, :8] = 0  # the second sample keeps half its tokens
    batch = backbone(x)
    assert batch.shape == (2, 3, 8)  # one class token per window
    torch.testing.assert_close(batch, torch.cat([backbone(x[:1]), backbone(x[1:])]))


@torch.no_grad()
def test_mean_fill_pads_time_with_its_mean() -> None:
    encoder = OmniFmriEncoder(**_TOY).eval()
    x = torch.randn(1, 16, 16, 16, 3)
    filled = torch.cat([x, x.mean(-1, keepdim=True)], -1)  # 3 frames: one window of 4
    expected = _OmniFmriBackbone(encoder)(filled)
    torch.testing.assert_close(_OmniFmriBackbone(encoder, fill="mean")(x), expected)


def test_checkpoint_loads_the_encoder_strictly(tmp_path: Path) -> None:
    state = OmniFmriEncoder(**_TOY).state_dict()
    tensors = {f"encoder.{key}": value for key, value in state.items()}
    skipped = {"encoder.mixed_patch.cls_token": torch.ones(1), "decoder.x": torch.ones(1)}
    path = tmp_path / "checkpoint.pth"
    torch.save({"model_state_dict": tensors | skipped, "lr": np.float64(1)}, path)
    encoder = OmniFmriEncoder(**_TOY)
    loader.load_checkpoint(encoder, path)
    torch.testing.assert_close(encoder.state_dict(), state)
