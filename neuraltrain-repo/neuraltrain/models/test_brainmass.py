# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from unittest import mock

import pytest
import torch
from sklearn.covariance import LedoitWolf

from neuraltrain.models.brainmass import encoder, loader, model


def test_forward_returns_one_800_feature_token():
    toy = encoder.BrainMassEncoder(depth=1, n_heads=2, ffn_dim=4)
    backbone = model._BrainMassBackbone(toy)

    assert backbone(torch.randn(2, 100, 4)).shape == (2, 1, 800)


def test_checkpoint_loading_drops_the_projection_head_and_is_strict():
    toy = encoder.BrainMassEncoder(n_rois=4, depth=1, n_heads=2, ffn_dim=6)
    tensors = dict(toy.state_dict())
    tensors["g.net.0.weight"] = torch.ones(1)
    with mock.patch.object(
        loader.torch, "load", return_value={loader.ENCODER_KEY: tensors}
    ):
        loader.load_checkpoint(toy, "checkpoint.pth")
        tensors["unused"] = torch.ones(1)
        with pytest.raises(ValueError, match="unexpected=.*unused"):
            loader.load_checkpoint(toy, "checkpoint.pth")


def test_correlation_matches_ledoit_wolf_on_zscored_signals():
    x = torch.randn(1, 6, 9, dtype=torch.float64)
    z = (x[0].T - x[0].T.mean(0)) / x[0].T.std(0)
    cov = torch.from_numpy(LedoitWolf().fit(z.numpy()).covariance_)
    expected = cov / torch.outer(cov.diagonal().sqrt(), cov.diagonal().sqrt())

    torch.testing.assert_close(encoder.ledoit_wolf_correlation(x)[0], expected)
