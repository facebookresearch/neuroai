# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch

from .cortexmae_readyneuro import loader
from .cortexmae_readyneuro.encoder import Encoder
from .cortexmae_readyneuro.model import _ReadyNeuroBackbone


def test_one_token_per_cube_and_patch() -> None:
    mask = np.zeros(loader.FSL_SHAPE, dtype=bool)
    mask[30:42, 42:48, 30:36] = True  # 2 cubes of 6^3 voxels
    backbone = _ReadyNeuroBackbone(Encoder(dim=40, n_heads=4, depth=1), mask)

    with torch.no_grad():
        tokens = backbone(torch.randn(1, 96, 96, 96, 7))

    assert tokens.shape == (1, 2 * 2, 40)  # 2 cubes x 2 patches of 4 frames
