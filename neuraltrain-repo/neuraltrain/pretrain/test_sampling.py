# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pandas as pd
import pytest

from .sampling import GroupSampler, Sampling


def test_shares() -> None:
    groups = pd.Series(["a"] * 900 + ["b"] * 100 + ["c"] * 25)
    natural = Sampling().shares(groups)[["a", "b", "c"]]
    np.testing.assert_allclose(natural, np.array([900, 100, 25]) / 1025)
    uniform = Sampling(exponent=0.0).shares(groups)
    np.testing.assert_allclose(uniform, [1 / 3] * 3)
    devices = {"meg": ["a", "b"], "eeg": ["c"]}
    shares = Sampling(exponent=0.5, subsets=devices).shares(groups)
    np.testing.assert_allclose(shares[["a", "b", "c"]], [0.375, 0.125, 0.5])
    weighted = Sampling(exponent=0.5, subsets=devices, subset_weights={"eeg": 2.0})
    np.testing.assert_allclose(
        weighted.shares(groups)[["a", "b", "c"]], [0.25, 1 / 12, 2 / 3]
    )
    with pytest.raises(ValueError, match="of no subset"):
        Sampling(subsets=devices, subset_weights={"ieeg": 2.0})
    with pytest.raises(ValueError, match="in no Sampling.subsets"):
        Sampling(subsets={"meg": ["a"]}).shares(groups)
    with pytest.raises(ValueError, match="in several Sampling.subsets"):
        Sampling(subsets={"meg": ["a", "b"], "eeg": ["b", "c"]})


def test_group_sampler() -> None:
    codes = np.array([0] * 90 + [1] * 10 + [-1] * 5)
    sampler = GroupSampler(codes, np.array([0.5, 0.5]), total_samples=20_000, seed=0)
    draws = np.array(list(sampler))
    assert len(draws) == len(sampler) == 20_000
    assert draws.max() < 100  # never the windows without a group
    assert abs((draws >= 90).mean() - 0.5) < 0.02
    sampler.set_epoch(1)
    assert list(sampler)[:100] != draws[:100].tolist()
    fixed = [GroupSampler(codes, np.ones(2), 100, seed=0, fixed=True) for _ in range(2)]
    fixed[0].set_epoch(3)
    assert list(fixed[0]) == list(fixed[1])
