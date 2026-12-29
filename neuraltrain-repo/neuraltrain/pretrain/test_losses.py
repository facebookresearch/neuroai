# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from .losses import CodeCrossEntropyLoss


def test_code_cross_entropy_is_a_weighted_mean_over_rows() -> None:
    loss = CodeCrossEntropyLoss(label_smoothing=0.1).build()
    logits = torch.randn(3, 2 * 5)
    codes = torch.randint(5, (3, 2))

    weighted = loss(logits, codes, torch.tensor([2.0, 0.0, 2.0]))

    torch.testing.assert_close(weighted, loss(logits[[0, 2]], codes[[0, 2]]))
