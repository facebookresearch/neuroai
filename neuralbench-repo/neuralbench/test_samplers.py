# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import logging
import typing as tp
from collections.abc import Callable

import pytest
import torch

from . import samplers
from .data import Data

_BMAE_EDGES = (0.0, 40.0, 90.0, 300.0, 600.0)


@pytest.mark.parametrize(
    "targets, expected",
    [
        # inverse frequency in the bins [0, 40), [40, 90), [90, 300), [300, 600]
        (
            [5, 10, 50, 100, 200, 400, 580, 590],
            [1 / 2, 1 / 2, 1] + [1 / 2] * 2 + [1 / 3] * 3,
        ),
        ([10, 40, 90, 600], [1, 1, 1, 1]),  # inner edges go up, the last one stays in
        ([10, 15, 400, 500], [0.5] * 4),  # empty bins
        ([-5, 100, 700, 1000], [0, 1, 0, 0]),  # out of range, as BinnedMAE
    ],
)
def test_make_regression_bin_sampler(mocker, targets, expected) -> None:
    # (N, 1) targets, as a scalar target extractor yields them
    column = torch.tensor(targets).float()[:, None]
    mocker.patch("neuralbench.utils.get_targets_from_dataset", return_value=column)
    sampler = samplers.make_regression_bin_sampler(
        mocker.MagicMock(), bin_edges=_BMAE_EDGES, logger=logging.getLogger("test")
    )
    assert sampler.replacement and sampler.num_samples == len(targets)
    weights = torch.as_tensor(sampler.weights).float()
    torch.testing.assert_close(weights, torch.tensor(expected).float())


def test_make_weighted_sampler_seeding(build_data: Callable[..., Data]) -> None:
    dataset: tp.Any = build_data(seed=0).prepare()["train"].dataset

    def indices(seed: int | None) -> list[int]:
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        sampler = samplers.make_weighted_sampler(
            dataset, logger=logging.getLogger("t"), generator=generator
        )
        return list(iter(sampler))

    assert indices(7) == indices(7) != indices(8)
    torch.manual_seed(123)
    global_rng = indices(None)
    torch.manual_seed(123)
    assert indices(None) == global_rng, "generator=None must follow the global RNG"
