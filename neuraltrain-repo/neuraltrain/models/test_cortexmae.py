# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import torch

from .cortexmae import loader
from .cortexmae.model import _CortexMaeBackbone, _FlatInput, _ParcelInput, _VolumeInput
from .cortexmae.vision_transformer import MaskedEncoder


def _encoder() -> MaskedEncoder:
    return MaskedEncoder(embed_dim=8, depth=1, num_heads=2)


def test_short_clip_keeps_observed_patches() -> None:
    x = torch.full((1, 224, 560, 5), float("nan"))
    x[:, :32, :40] = 1.0  # 2 x 3 patches of 16 x 16 pixels

    with torch.no_grad():
        tokens = _CortexMaeBackbone(_encoder(), _FlatInput())(x)

    assert tokens.shape == (1, 2 * 6, 8)  # 5 frames: 2 temporal patches of 4


def test_volume_gives_one_token_per_cube() -> None:
    encoder = MaskedEncoder((16, 2, 512), (4, 1, 512), embed_dim=8, depth=1, num_heads=2)
    adapter = _VolumeInput(np.arange(1024), np.arange(1024).reshape(2, 512))

    with torch.no_grad():
        tokens = _CortexMaeBackbone(encoder, adapter)(torch.randn(1, 96, 96, 96, 7))

    assert tokens.shape == (1, 2 * 2, 8)  # 2 cubes x 2 patches of 4 frames


def test_parcels_give_one_token_per_parcel() -> None:
    encoder = MaskedEncoder((16, 3, 1), (4, 1, 1), embed_dim=8, depth=1, num_heads=2)

    with torch.no_grad():
        tokens = _CortexMaeBackbone(encoder, _ParcelInput())(torch.randn(1, 3, 7))

    assert tokens.shape == (1, 2 * 3, 8)  # 3 parcels x 2 patches of 4 frames


def test_checkpoint_loads_the_encoder_strictly(tmp_path: Path) -> None:
    encoder, source = _encoder(), _encoder()
    tensors = {}
    for (
        key,
        value,
    ) in source.state_dict().items():  # the checkpoint keeps q, k and v apart
        parts = zip("qkv", value.chunk(3)) if ".qkv." in key else [("qkv", value)]
        for name, part in parts:
            tensors[f"encoder.{key.replace('.qkv.', f'.{name}.')}"] = part
    decoder = {"decoder.head.weight": torch.ones(1)}
    torch.save({"model": tensors | decoder}, tmp_path / "checkpoint.pth")

    loader.load_checkpoint(encoder, tmp_path / "checkpoint.pth")

    torch.testing.assert_close(encoder.state_dict(), source.state_dict())
