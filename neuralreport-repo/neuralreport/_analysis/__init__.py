# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Encoding/decoding chains: an sklearn-style Analysis / Estimator split.

Cache uids come from field values rather than module paths, so moving a step
between modules does not invalidate cached results.
"""

import sys

if "neuralyze.chains" in sys.modules:
    # Both packages register exca's ``Hdf5DataArray`` handler and declare
    # ``Analysis`` / ``Prepare`` / ``ScatterDataset`` under the same
    # ``neuralset.Step`` discriminator, so exca rejects whichever loads second
    # and chain configs stop validating. Renaming ours is not an option: the
    # discriminator is part of the cache uid (``name=Analysis,...``), so it
    # would orphan every cached result.
    raise ImportError(
        "neuralyze.chains is already imported; it and neuralreport._analysis "
        "cannot share a process. Use one or the other -- neuralreport no longer "
        "needs neuralyze."
    )

from . import cache as _cache  # noqa: E402,F401  -- registers Hdf5DataArray
from .analysis import Analysis, Prepare, ScatterDataset  # noqa: E402
from .estimators import (  # noqa: E402
    Estimator,
    Mapper,
    SlidingWindow,
    StepwiseMapper,
    TimeGen,
    Trf,
)

__all__ = [
    "Prepare",
    "ScatterDataset",
    "Analysis",
    "Estimator",
    "Mapper",
    "StepwiseMapper",
    "Trf",
    "TimeGen",
    "SlidingWindow",
]
