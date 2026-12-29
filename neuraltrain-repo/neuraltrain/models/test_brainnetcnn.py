# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from . import brainnetcnn


def test_brainnetcnn_returns_one_graph_token() -> None:
    model = brainnetcnn.NtBrainNetCNN().build(5)

    assert model(torch.randn(2, 5, 7)).shape == (2, 1, 256)


def test_edge_to_edge_adds_the_row_and_column_filters() -> None:
    layer = brainnetcnn._EdgeToEdge(1, 2, n_regions=4)
    x = torch.randn(1, 1, 4, 4)
    assert layer.row.bias is not None and layer.column.bias is not None

    row = torch.einsum("ik,ck->ci", x[0, 0], layer.row.weight[:, 0, 0])
    column = torch.einsum("kj,ck->cj", x[0, 0], layer.column.weight[:, 0, :, 0])
    bias = layer.row.bias + layer.column.bias
    expected = row[:, :, None] + column[:, None, :] + bias[:, None, None]
    torch.testing.assert_close(layer(x)[0], expected)
