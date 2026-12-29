# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import torch

from .quantization import ResidualQuantizer, ResidualQuantizerModule


def _fitted(**config: tp.Any) -> tuple[ResidualQuantizerModule, torch.Tensor]:
    torch.manual_seed(0)
    quantizer = ResidualQuantizer(num_quantizers=2, codebook_size=8, **config).build(4)
    patches = torch.randn(64, 4)
    quantizer.train()
    quantizer.encode(patches)  # k-means init on this batch
    quantizer.eval()
    return quantizer, patches


def test_reconstruction_is_the_regressed_patch() -> None:
    quantizer, _ = _fitted(mse_weight=1.0)
    pred = torch.randn(64, quantizer.output_dim)

    assert quantizer.output_dim == 2 * 8 + 4
    torch.testing.assert_close(quantizer.reconstruct(pred), pred[:, 2 * 8 :])


def test_default_quantizes_the_whole_target() -> None:
    quantizer, patches = _fitted()
    pred = torch.randn(64, quantizer.output_dim)

    assert quantizer.output_dim == 2 * 8
    assert quantizer.reconstruct(pred).shape == patches.shape
