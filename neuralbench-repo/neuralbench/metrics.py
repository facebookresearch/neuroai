# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Custom torchmetrics for neuralbench tasks.

Importing this module has the side-effect of registering the metric classes
defined here with the ``BaseMetric`` discriminated-union machinery from
``neuraltrain.metrics.base``, so they can be referenced by class name in
task YAML configs (e.g. ``name: BinnedMAE``).
"""

from collections.abc import Sequence

import torch
import torchmetrics

from neuraltrain.metrics.base import CONFIG_ONLY_FIELDS, BaseMetric
from neuraltrain.utils import convert_to_pydantic


def _assign_bins(targets: torch.Tensor, bin_edges: Sequence[float]) -> torch.Tensor:
    """Bin ``targets`` into ``[0, len(bin_edges) - 2]`` using a ``[lo, hi)`` convention.

    Out-of-range targets land in the end bins; callers mask them separately.
    """
    # Compared against Python floats: an edge tensor would be a blocking
    # host-to-device copy on every metric update.
    bins = torch.zeros_like(targets, dtype=torch.long)
    for edge in list(bin_edges)[1:-1]:
        bins += targets >= edge
    return bins


class BinnedMAE(torchmetrics.Metric):
    """Mean absolute error binned by ground-truth target value.

    Targets are partitioned into bins defined by ``bin_boundaries`` and the
    mean absolute error is computed inside each bin. The reported value is the
    mean of per-bin MAEs across non-empty bins, weighted by ``bin_weights``
    (W-bMAE) when given: ``sum(w * mae) / sum(w)`` over non-empty bins.

    Targets falling exactly on the upper boundary of the last bin are included
    in that bin (so the cap value of ``cap_s`` falls in the last bin); other
    bins use the standard ``[lo, hi)`` convention.

    Parameters
    ----------
    bin_boundaries : list of float, optional
        Strictly increasing list of ``n + 1`` floats defining ``n`` bins.
        Defaults to ``[0.0, 40.0, 90.0, 300.0, 600.0]``.
    bin_weights : list of float, optional
        One positive weight per bin. Defaults to equal weights.
    """

    higher_is_better: bool = False
    is_differentiable: bool = False
    full_state_update: bool = False

    sum_abs_err: torch.Tensor
    count: torch.Tensor

    def __init__(
        self,
        bin_boundaries: list[float] | None = None,
        bin_weights: list[float] | None = None,
    ) -> None:
        super().__init__()
        boundaries = (
            list(bin_boundaries)
            if bin_boundaries is not None
            else [0.0, 40.0, 90.0, 300.0, 600.0]
        )
        if len(boundaries) < 2:
            raise ValueError(
                f"`bin_boundaries` must have at least 2 entries; got {boundaries!r}"
            )
        if any(boundaries[i] >= boundaries[i + 1] for i in range(len(boundaries) - 1)):
            raise ValueError(
                f"`bin_boundaries` must be strictly increasing; got {boundaries!r}"
            )
        self.bin_boundaries = boundaries
        n_bins = len(boundaries) - 1
        weights = [1.0] * n_bins if bin_weights is None else list(bin_weights)
        if len(weights) != n_bins or any(w <= 0 for w in weights):
            raise ValueError(
                f"`bin_weights` must hold {n_bins} positive values, one per bin; "
                f"got {bin_weights!r}"
            )
        self.bin_weights = weights
        self.add_state(
            "sum_abs_err",
            default=torch.zeros(n_bins, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "count",
            default=torch.zeros(n_bins, dtype=torch.float64),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        t = target.flatten().to(self.sum_abs_err.dtype)
        e = (preds.flatten().to(self.sum_abs_err.dtype) - t).abs()
        bin_idx = _assign_bins(t, self.bin_boundaries)
        in_range = (t >= self.bin_boundaries[0]) & (t <= self.bin_boundaries[-1])
        # Masked by value, not by index: boolean indexing syncs the GPU.
        self.sum_abs_err.scatter_add_(0, bin_idx, torch.where(in_range, e, 0.0))
        self.count.scatter_add_(0, bin_idx, in_range.to(self.count.dtype))

    def compute(self) -> torch.Tensor:
        nonempty = self.count > 0
        if not bool(nonempty.any()):
            return torch.tensor(float("nan"), device=self.sum_abs_err.device)
        per_bin = self.sum_abs_err / self.count.clamp(min=1)
        weights = torch.tensor(
            self.bin_weights, dtype=per_bin.dtype, device=per_bin.device
        )
        weights = weights[nonempty]
        weighted = (weights * per_bin[nonempty]).sum() / weights.sum()
        return weighted.to(torch.float32)


_BinnedMAEConfig = convert_to_pydantic(
    BinnedMAE,
    "BinnedMAE",
    parent_class=BaseMetric,
    exclude_from_build=CONFIG_ONLY_FIELDS,
)
