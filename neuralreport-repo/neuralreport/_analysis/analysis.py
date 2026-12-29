# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-subject cross-validation as ``exca`` chain steps."""

import datetime
import json
import logging
import typing as tp
import uuid
from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch
import xarray as xr
from exca.steps.patterns import BranchResult, Scatter
from pydantic import Field

import neuralset as ns

from .._timing import stopwatch
from .._timing_record import parse_subject_timings
from . import estimators
from ._progress import progress
from .splitters import Cv, Splitters

logger = logging.getLogger(__name__)

_WORKER_ATTRS = frozenset(
    {
        "nr_computed_at",
        "nr_device",
        "nr_fit_s",
        "nr_load_s",
        "nr_measurement_id",
        "nr_num_workers",
        "nr_score_s",
    }
)

#: Gathered-scores attr: JSON ``{branch: {durations and measurement metadata}}``.
SUBJECT_TIMINGS_ATTR = "nr_subject_timings"


def subject_timings(scores: tp.Any) -> dict[str, dict[str, tp.Any]]:
    """Validated cached per-branch timings stored on gathered *scores*."""
    attrs = getattr(scores, "attrs", None)
    raw = attrs.get(SUBJECT_TIMINGS_ATTR) if isinstance(attrs, Mapping) else None
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            logger.warning("Skipping malformed subject timing JSON")
            return {}
    return parse_subject_timings(raw)


class Prepare(ns.Step):
    """Prepare the dataset's extractors (warm their content-addressed caches).

    Runs once on the driver across all subjects; the prepared dataset is passed
    in-memory to the next step, never cached. Inside a per-subject worker chain it
    re-prepares that subject's data -- a cache hit when extractors cache per
    segment or recording.
    """

    def _run(self, dset: ns.dataloader.SegmentDataset) -> ns.dataloader.SegmentDataset:
        dset.prepare()
        return dset


class ScatterDataset(Scatter, ns.Step):
    """Scatter a dataset over an events column (e.g. ``"subject"``), run ``body`` per branch.

    A native :class:`~exca.steps.patterns.Scatter` carried on the neuralset
    ``name``-discriminated :class:`~neuralset.base.Step` (so chains build from
    config): :meth:`branches` enumerates the distinct ``over`` values, :meth:`take`
    slices one value out of the dataset (``dset.select(...)``), and :meth:`gather`
    stacks the per-branch results along ``over``. Because the upstream steps stay
    inline, exca ships only the chain recipe to each worker and rebuilds the (large,
    unpicklable) dataset there; the one-time driver ``Prepare`` runs once before the
    fan-out, and the worker's own ``Prepare`` is a cache hit. Distribution is set
    via ``body.infra`` (a backend), not on the scatter itself.
    """

    body: ns.Step
    over: str
    inherit_upstream_branch_excludes: bool = False
    """Share per-branch caches across upstream selections.

    A per-branch result (e.g. one subject's cross-validated scores) depends only
    on that branch's own data and the analysis config -- not on which *other*
    branches an upstream selector (e.g. a study ``query`` picking a subject
    subset for a tier) happened to include. When ``True``, the fields an upstream
    :class:`~exca.steps.patterns.Scatter` already excludes from *its own* branch
    keys (``Study`` excludes ``query`` -- see its ``_branch_excludes``) are also
    dropped from *this* Scatter's per-branch cache keys, so e.g. subject 0 scored
    under ``query="subject_index < 3"`` and under no query share one cache entry.

    Only the per-branch caches are affected: the gathered output and this
    Scatter's own cache keep the full upstream identity (the backend keys them
    from the original upstream), so cohort-level blobs never collide across
    selections. This is only sound when nothing between the selecting Scatter and
    this fan-out pools data across the selected set (e.g. a label encoder or PCA
    fit over the whole cohort in a driver-side ``Prepare``); the caller must gate
    on that. Default ``False`` preserves the standard (selection-specific) keys.
    """

    CACHE_TYPE: tp.ClassVar[str | None] = "Hdf5DataArray"  # gathered DataArray

    def _branch_excludes(self) -> list[str]:
        # A meta-flag that steers cache-key derivation, not a branch selector:
        # keep it out of the per-branch identity so toggling it doesn't fork keys
        # beyond the intended upstream-selector stripping (exca's _UPSTREAM).
        excludes = ["inherit_upstream_branch_excludes"]
        if self.inherit_upstream_branch_excludes:
            excludes.append(self._UPSTREAM)
        return excludes

    def branches(self, dset: ns.dataloader.SegmentDataset) -> list:
        # Plain Python scalars (not numpy types) keep the per-branch cache uids clean.
        return [
            v.item() if hasattr(v, "item") else v
            for v in pd.unique(dset.triggers[self.over])
        ]

    def take(
        self, dset: ns.dataloader.SegmentDataset, key: tp.Any
    ) -> ns.dataloader.SegmentDataset:
        # Select after segmentation/prepare (faithful to the full segmentation),
        # rather than filtering events before the Segmenter.
        return dset.select(dset.triggers[self.over] == key)

    def gather(self, results: list[BranchResult]) -> xr.DataArray:
        # Each BranchResult is (branch, result): the ``over`` value and its DataArray.
        das = [br.result.expand_dims({self.over: [br.branch]}) for br in results]
        # Cv caps folds per branch (a sparse subject gets fewer); NaN-pad to align.
        split_sizes = {da.sizes["split"] for da in das if "split" in da.dims}
        if len(split_sizes) > 1:
            das = [da.reindex(split=np.arange(max(split_sizes))) for da in das]
        # Per-branch timing attrs (see ``Analysis._run``) would otherwise be
        # collapsed onto the first branch's values by concat.
        timings = {}
        for br, da in zip(results, das):
            own = {k: v for k, v in br.result.attrs.items() if k in _WORKER_ATTRS}
            if own:
                timings[str(br.branch)] = {k[3:]: v for k, v in own.items()}
            da.attrs = {
                k: v for k, v in br.result.attrs.items() if k not in _WORKER_ATTRS
            }
        # Temporal axes must agree before reusing the first branch's labels
        temporal_dims = ("time", "train_time", "test_time")
        for dim in temporal_dims:
            if not any(dim in da.dims for da in das):
                continue
            first = das[0].coords[dim] if dim in das[0].coords else None
            if (
                first is None
                or first.dims != (dim,)
                or first.dtype.kind not in "fiu"
                or not np.isfinite(first.values).all()
            ):
                raise ValueError(
                    f"Missing or invalid {dim!r} grid for {self.over} {results[0].branch!r}."
                )
            for br, da in zip(results[1:], das[1:], strict=True):
                coord = da.coords[dim] if dim in da.coords else None
                if (
                    coord is None
                    or coord.dims != (dim,)
                    or first.size != coord.size
                    or coord.dtype.kind not in "fiu"
                    or not np.isfinite(coord.values).all()
                    or not np.allclose(
                        first.values,
                        coord.values,
                        rtol=0,
                        atol=estimators._EPOCH_TIME_ATOL,
                    )
                ):
                    raise ValueError(
                        f"Incompatible {dim!r} grid for {self.over} {br.branch!r}; "
                        f"expected the same sample coordinates as {results[0].branch!r}."
                    )
        out = xr.concat(das, self.over, join="override")
        timings = parse_subject_timings(timings)
        if timings:
            out.attrs[SUBJECT_TIMINGS_ATTR] = json.dumps(timings, allow_nan=False)
        return out


def _synchronize_cuda(device: str | torch.device | None) -> None:
    """Finish queued work on the timed device; CPU paths never touch CUDA."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else None
    if device is not None and torch.device(device).type == "cuda":
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)


class Analysis(ns.Step):
    """Cross-validation driver: a ``SegmentDataset`` -> ``xarray.DataArray``.

    Owns the CV split loop, delegating ``load`` / ``fit`` / ``score`` to its
    :class:`~neuralreport._analysis.estimators.Estimator`. Runs once per branch inside a
    :class:`ScatterDataset` body, and standalone in a chain with no fan-out.
    """

    estimator: estimators.Estimator
    splitter: tp.Annotated[Splitters, Field(discriminator="name")] = Cv()

    # Per-branch result serializes as HDF5 when an ``infra`` (e.g. Cached) is set;
    # inside ScatterDataset the per-branch uid ``(upstream, key)`` gives each a
    # distinct key.
    CACHE_TYPE: tp.ClassVar[str | None] = "Hdf5DataArray"

    def _run(self, dset: ns.dataloader.SegmentDataset) -> xr.DataArray:
        est = self.estimator.model_copy()  # fresh learned state per subject
        # Do not initialize CUDA before load() creates DataLoader workers.
        # load() resolves "auto"; later boundaries use that resolved device.
        if torch.cuda.is_initialized():
            _synchronize_cuda(est.device)
        with stopwatch() as load:
            est.load(dset)  # load ONCE (uses est.num_workers)
            _synchronize_cuda(est._device)
        # The splitter and estimator index segments positionally (.iloc, 0..N-1),
        # so a non-contiguous triggers index (after a per-subject ``dset.select``)
        # is harmless -- no need to reset it.
        events = dset.triggers
        # Materialize splits to give the bar a total (Cv.build is a generator).
        splits = list(self.splitter.build(events))
        per_split = []
        fit_s = score_s = 0.0
        for split, (train, test) in progress(
            enumerate(splits),
            total=len(splits),
            desc=f"{type(self.estimator).__name__} CV",
        ):
            _synchronize_cuda(est._device)
            with stopwatch() as fit:
                est.fit(train, events)
                _synchronize_cuda(est._device)
            _synchronize_cuda(est._device)
            with stopwatch() as score:
                per_split.append(est.score(test, events).expand_dims(split=[split]))
                _synchronize_cuda(est._device)
            fit_s += fit.seconds
            score_s += score.seconds
        out = xr.concat(per_split, "split")
        # Cached with the result, so a cache hit reports when (and how fast) the
        # scores were actually computed, not this run's read.
        out.attrs.update(
            {
                "nr_device": str(est._device) if est._device is not None else "cpu",
                "nr_fit_s": fit_s,
                "nr_load_s": load.seconds,
                "nr_measurement_id": str(uuid.uuid4()),
                "nr_num_workers": est.num_workers,
                "nr_score_s": score_s,
                "nr_computed_at": datetime.datetime.now(datetime.UTC).isoformat(
                    timespec="seconds"
                ),
            }
        )
        return out
