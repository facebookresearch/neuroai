# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sampling of the windows across groups of segments, e.g. studies.

By default :class:`~neuraltrain.pretrain.main.Data` shuffles the windows, so that each
study is drawn in proportion to its size and a large corpus dominates the batches (TUEG is
~90% of the joint MEG + EEG + TUEG windows). :class:`Sampling` gives each group a share of
the draws instead:

- ``exponent=1``: the natural proportions;
- ``0 < exponent < 1``: temperature sampling, shares proportional to
  ``size ** exponent``;
- ``exponent=0``: uniform over the groups.

With ``subsets`` (e.g. the device of each study), every subset gets an equal share
(times its ``subset_weights``), split among its groups as above.
"""

import collections
import logging
import math
import typing as tp

import numpy as np
import pandas as pd
import pydantic
import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

LOGGER = logging.getLogger(__name__)
# as in ``main.py``: the root logger stays at WARNING
_handler = logging.StreamHandler()
_handler.setFormatter(
    logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S")
)
if not LOGGER.handlers:
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)
_CHUNK = 1 << 16


class GroupSampler(DistributedSampler):
    """Draw ``total_samples`` windows with replacement: a group with probability
    ``shares``, then one of its windows uniformly.

    ``codes`` holds the group of every window of the dataset, ``-1`` for windows
    never drawn. Each rank draws ``total_samples / world_size`` windows from its own
    random stream, a new one every epoch unless ``fixed``. It is a
    ``DistributedSampler`` so that Lightning neither wraps nor re-splits it.
    """

    def __init__(
        self,
        codes: np.ndarray,
        shares: np.ndarray,
        total_samples: int,
        seed: int,
        fixed: bool = False,
    ) -> None:
        # not super().__init__(), which needs the process group that Lightning
        # only starts in ``fit``
        codes = np.asarray(codes)
        valid = np.flatnonzero(codes >= 0)
        self.windows = valid[np.argsort(codes[valid], kind="stable")]
        self.counts = np.bincount(codes[valid], minlength=len(shares))
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        shares = np.where(self.counts > 0, np.asarray(shares, dtype=float), 0.0)
        if not shares.sum() > 0:
            raise ValueError("no window to draw from the groups with a share")
        self.shares = shares / shares.sum()
        self.total_samples = total_samples
        self.seed = seed
        self.fixed = fixed
        self.shuffle = not fixed
        self.drop_last = False
        self.epoch = 0

    @staticmethod
    def _rank_and_world() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self) -> int:
        return math.ceil(self.total_samples / self._rank_and_world()[1])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> tp.Iterator[int]:
        rank, _ = self._rank_and_world()
        rng = np.random.default_rng([self.seed, 0 if self.fixed else self.epoch, rank])
        remaining = len(self)
        while remaining > 0:
            size = min(_CHUNK, remaining)
            groups = rng.choice(len(self.shares), size=size, p=self.shares)
            offsets = rng.integers(0, self.counts[groups])
            yield from self.windows[self.starts[groups] + offsets].tolist()
            remaining -= size


class Sampling(pydantic.BaseModel):
    """Draw the train and val windows with replacement, a share per group.

    An epoch draws ``train_samples`` windows (default: the size of the train split).
    Validation draws ``val_samples`` windows (default: the size of the val split)
    with the train shares, the same ones every epoch. Draws are seeded by the run's
    seed.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    #: trigger column whose values are the groups
    group_by: str = "study"
    #: subset -> its groups, every subset getting an equal share (e.g. device -> studies)
    subsets: dict[str, list[str]] | None = None
    #: subset -> its share relative to the others' (default 1)
    subset_weights: dict[str, float] | None = None
    exponent: float = pydantic.Field(default=1.0, ge=0.0)
    train_samples: int | None = pydantic.Field(default=None, ge=1)
    val_samples: int | None = pydantic.Field(default=None, ge=1)

    @pydantic.model_validator(mode="after")
    def _check_subsets(self) -> "Sampling":
        unknown = sorted(set(self.subset_weights or {}) - set(self.subsets or {}))
        if unknown:
            raise ValueError(f"Sampling.subset_weights of no subset: {unknown}")
        if any(weight <= 0 for weight in (self.subset_weights or {}).values()):
            raise ValueError(
                f"Sampling.subset_weights must be > 0: {self.subset_weights}"
            )
        if self.subsets is None:
            return self
        memberships = collections.Counter(
            group for subset_groups in self.subsets.values() for group in subset_groups
        )
        in_several = sorted(group for group, n in memberships.items() if n > 1)
        if in_several:
            raise ValueError(f"groups in several Sampling.subsets: {in_several}")
        return self

    def shares(self, groups: pd.Series, n_epochs: int | None = None) -> pd.Series:
        """Share of each group, from the group of every train window."""
        sizes = groups.value_counts()
        samples = self.train_samples or len(groups)
        budget = None if n_epochs is None else n_epochs * samples
        weights = sizes.astype(float) ** self.exponent
        group_subsets = None
        if self.subsets is None:
            shares = weights / weights.sum()
        else:
            subset_of_group = {
                group: subset
                for subset, subset_groups in self.subsets.items()
                for group in subset_groups
            }
            missing = sorted(set(sizes.index) - set(subset_of_group))
            if missing:
                raise ValueError(f"groups in no Sampling.subsets: {missing}")
            group_subsets = sizes.index.map(subset_of_group)
            subset_totals = weights.groupby(group_subsets).transform("sum")
            scale = {s: (self.subset_weights or {}).get(s, 1.0) for s in group_subsets}
            group_scale = group_subsets.map(scale).to_numpy(dtype=float)
            shares = weights / subset_totals * group_scale / sum(scale.values())
        summary = pd.DataFrame({"windows": sizes, "share": shares.round(4)})
        if group_subsets is not None:
            summary.insert(0, "subset", group_subsets)
        summary["passes"] = (shares * (budget or samples) / sizes).round(2)
        LOGGER.info(
            "Sampling shares by %s (passes over %s):\n%s",
            self.group_by,
            "the run" if budget else "an epoch",
            summary.to_string(),
        )
        return shares

    def build(self, groups: pd.Series, shares: pd.Series, split: str) -> GroupSampler:
        """Sampler of the windows of ``groups``, one of the ``train`` and ``val``
        splits."""
        if split not in ("train", "val"):
            raise ValueError(
                f"Sampling only draws the train and val windows, not {split!r}"
            )
        codes = pd.Categorical(groups, categories=shares.index).codes
        total = self.train_samples if split == "train" else self.val_samples
        return GroupSampler(
            codes=np.asarray(codes),
            shares=shares.to_numpy(),
            total_samples=total or len(groups),
            seed=torch.initial_seed(),
            fixed=split == "val",
        )
