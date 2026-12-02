# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A robust tqdm wrapper for the chains' inner loops."""

import typing as tp
from collections.abc import Iterable

from tqdm.auto import tqdm

T = tp.TypeVar("T")


def progress(
    iterable: Iterable[T], *, total: int | None = None, desc: str | None = None
) -> Iterable[T]:
    """Wrap ``iterable`` in a progress bar that behaves under distribution.

    - ``disable=None``: tqdm auto-disables when stderr is not a TTY, so per-step
      lines don't spam Slurm/subprocess logs (e.g. when ``Analysis.infra`` fans
      branches out to a cluster). Bars show on an interactive driver, where they
      are useful.
    - ``tqdm.auto``: picks the notebook widget vs the terminal bar automatically.
    - ``leave=False``: nested bars (Analysis CV -> SlidingWindow fit) erase on
      completion instead of piling up.
    """
    return tqdm(iterable, total=total, desc=desc, disable=None, leave=False)
