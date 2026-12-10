# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import torch
from pydantic import Field, field_validator

import neuralset as ns
from neuralset.dataloader import SegmentDataset

from . import utils
from .metrics import _assign_bins

LOGGER = logging.getLogger(__name__)


class BaseSampler(ns.base.NamedModel):
    """Base configuration of the training DataLoader's sampler (``data.sampler``,
    e.g. ``{name: ClassificationSampler}``); validation and test order is set by
    the ``Data`` shuffle options."""

    def build(
        self,
        dataset: ns.dataloader.SegmentDataset,
        generator: torch.Generator | None = None,
    ) -> torch.utils.data.Sampler | None:
        """The sampler of the training *dataset*, drawing from *generator* (the
        global RNG when None), or ``None`` for the DataLoader's own order."""
        raise NotImplementedError


class ClassificationSampler(BaseSampler):
    """Inverse-class-frequency weighted sampler, for multi-class tasks with skewed
    labels (e.g. seizure detection): every class gets the same mass per epoch in
    expectation.  Multilabel targets are not supported."""

    def build(
        self,
        dataset: ns.dataloader.SegmentDataset,
        generator: torch.Generator | None = None,
    ) -> torch.utils.data.Sampler:
        return make_weighted_sampler(dataset, logger=LOGGER, generator=generator)


class RegressionBinSampler(BaseSampler):
    """The regression counterpart of :class:`ClassificationSampler`: every populated
    bin of the targets gets the same mass per epoch (see
    :func:`make_regression_bin_sampler`).

    Parameters
    ----------
    bin_edges
        Strictly increasing sequence of length ``>= 2`` defining the bins,
        e.g. ``[0.0, 40.0, 90.0, 300.0, 600.0]`` for the sleep-onset task.
    """

    bin_edges: list[float]

    @field_validator("bin_edges")
    @classmethod
    def _validate_bin_edges(cls, value: list[float]) -> list[float]:
        if len(value) < 2:
            raise ValueError(
                f"bin_edges must have length >= 2 to define at least one bin, "
                f"got {value}."
            )
        if any(value[i + 1] <= value[i] for i in range(len(value) - 1)):
            raise ValueError(f"bin_edges must be strictly increasing, got {value}.")
        return value

    def build(
        self,
        dataset: ns.dataloader.SegmentDataset,
        generator: torch.Generator | None = None,
    ) -> torch.utils.data.Sampler:
        return make_regression_bin_sampler(
            dataset, bin_edges=self.bin_edges, logger=LOGGER, generator=generator
        )


class MinSamplesSampler(BaseSampler):
    """Draw at least ``min_samples`` training examples per epoch.

    A smaller training set is repeated: in whole shuffled passes, or in more
    draws of ``sampler`` when it is weighted. A larger one is drawn by
    ``sampler`` unchanged. Drives the ``train_qty`` sweep, so that small train
    fractions still get optimizer steps.

    Parameters
    ----------
    min_samples
        Training examples drawn at least per epoch.
    sampler
        Sampler to draw with; ``None`` shuffles.
    """

    min_samples: int = Field(..., ge=1)
    sampler: BaseSampler | None = None

    def build(
        self,
        dataset: ns.dataloader.SegmentDataset,
        generator: torch.Generator | None = None,
    ) -> torch.utils.data.Sampler | None:
        inner = None
        if self.sampler is not None:
            inner = self.sampler.build(dataset, generator=generator)
        if len(dataset) >= self.min_samples:
            return inner
        if inner is None:
            return torch.utils.data.RandomSampler(
                dataset, num_samples=self.min_samples, generator=generator
            )
        if isinstance(inner, torch.utils.data.WeightedRandomSampler):
            return torch.utils.data.WeightedRandomSampler(
                inner.weights.tolist(), self.min_samples, generator=generator
            )
        raise ValueError(
            f"MinSamplesSampler cannot extend a {type(inner).__name__}: its sampler "
            "must build a WeightedRandomSampler, or be None."
        )


def make_weighted_sampler(
    dataset: SegmentDataset,
    logger: logging.Logger,
    generator: torch.Generator | None = None,
) -> torch.utils.data.WeightedRandomSampler:
    """Weighted sampler of *dataset* drawing each class with the same mass, from
    *generator* (the global RNG when None)."""
    loss_kwargs, y_true = utils.compute_class_weights_from_dataset(
        dataset,
        logger=logger,
        task="multiclass",
    )
    weights = loss_kwargs["weight"][y_true]
    return torch.utils.data.WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )


def make_regression_bin_sampler(
    dataset: SegmentDataset,
    bin_edges: tp.Sequence[float],
    logger: logging.Logger,
    generator: torch.Generator | None = None,
) -> torch.utils.data.WeightedRandomSampler:
    """Weighted sampler of *dataset* drawing every populated bin of its scalar
    regression targets with the same mass: each target weighs ``1 / count`` of
    its bin.

    Bins are those of :class:`~neuralbench.metrics.BinnedMAE`: ``[lo, hi)``, the
    upper edge closing the last bin (e.g. the cap of ``AddSleepOnsetTargets``),
    and targets outside ``[bin_edges[0], bin_edges[-1]]`` weigh zero.
    """
    targets = utils.get_targets_from_dataset(dataset)
    if targets.ndim == 2 and targets.shape[-1] == 1:
        targets = targets.squeeze(-1)
    if targets.ndim != 1:
        raise ValueError(f"Expected 1-D targets, got shape {tuple(targets.shape)}.")
    n_bins = len(bin_edges) - 1
    bin_idx = _assign_bins(targets, bin_edges)
    in_range = (targets >= bin_edges[0]) & (targets <= bin_edges[-1])
    counts = torch.bincount(bin_idx[in_range], minlength=n_bins)
    weights = torch.zeros(targets.shape[0], dtype=torch.float32)
    weights[in_range] = 1.0 / counts[bin_idx[in_range]].float()

    bin_labels = [
        f"[{bin_edges[i]:g}, {bin_edges[i + 1]:g}" + ("]" if i == n_bins - 1 else ")")
        for i in range(n_bins)
    ]
    logger.info(
        "Regression-bin sampler counts: %s (out-of-range: %d)",
        dict(zip(bin_labels, counts.tolist())),
        int((~in_range).sum().item()),
    )
    return torch.utils.data.WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
