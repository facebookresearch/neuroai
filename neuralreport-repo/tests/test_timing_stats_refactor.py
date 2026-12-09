# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The fast float path must retain finite extreme-value correctness."""

import math

import pytest

from neuralreport.timings import _stats


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0.0, 0.0], 0.0),
        ([1.0, 2.0, 3.0], 2.0),
        ([1e308, 1e308], 1e308),
        ([0.0, 1e308, 1e308, 1e308], 7.5e307),
    ],
)
def test_float_mean_is_accurate_and_does_not_overflow(
    values: list[float],
    expected: float,
) -> None:
    stats = _stats(values)
    assert math.isfinite(stats.mean_s)
    assert stats.mean_s == pytest.approx(expected)
