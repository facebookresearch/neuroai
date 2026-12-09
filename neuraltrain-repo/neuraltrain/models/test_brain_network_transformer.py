# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from . import brain_network_transformer as bnt


def test_bnt_returns_one_token_of_cluster_features() -> None:
    model = bnt.NtBrainNetworkTransformer(n_clusters=3).build(8)

    assert model(torch.randn(2, 8, 7)).shape == (2, 1, 8 * 3)


def test_cluster_centres_are_orthogonal_and_all_but_the_first_unit_norm() -> None:
    centers = bnt._orthonormal_centers(5, 9)

    expected = torch.diag(torch.cat([centers[0].square().sum()[None], torch.ones(4)]))
    torch.testing.assert_close(centers @ centers.T, expected, atol=1e-6, rtol=0)
