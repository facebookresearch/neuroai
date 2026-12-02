# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# pylint: disable=super-init-not-called

import collections
import concurrent.futures
import dataclasses
import functools
import logging
import typing as tp
import warnings

import numpy as np
import pandas as pd
import pydantic
import torch
from pydantic import PositiveFloat

import neuralset as ns

from . import base
from .events import EventTypesHelper
from .extractors import BaseExtractor, batch_transforms
from .extractors import BaseExtractor as Feat

logger = logging.getLogger(__name__)


T = tp.TypeVar("T", bound="SegmentsMixin")


@dataclasses.dataclass(kw_only=True)
class SegmentsMixin:
    """Mixin class for segment-structured classes.

    Subclasses must implement ``_subselect`` so that ``.select()`` works.
    """

    segments: ns.segments.SegmentList

    def _duration_str(self) -> str:
        durations = self.segments.durations
        if not len(durations):
            return "no duration"
        low, high = durations.min(), durations.max()
        if low == high:
            return f"{low:.2f}s"
        return f"{low:.2f}-{high:.2f}s"

    def __post_init__(self):
        if not isinstance(self.segments, ns.segments.SegmentList):
            raise TypeError(f"segments must be a SegmentList, got {type(self.segments)}")

    def _subselect(self: T, idx: np.ndarray) -> T:
        """To be defined by subclass: how to subselect from an array of indices"""
        raise NotImplementedError

    def select(
        self: T,
        idx: int | list[int] | list[bool] | np.ndarray | pd.Series,
    ) -> T:
        """Subselect segments by integer indices or boolean mask.

        Parameters
        ----------
        idx
            One of:
            - ``int``: single segment index
            - ``list[int]`` or ``np.ndarray[int]``: positional indices
            - ``list[bool]``, ``np.ndarray[bool]``, or ``pd.Series[bool]``:
              boolean mask (must have length equal to the number of segments)
        """
        if isinstance(idx, pd.Series):
            idx = idx.to_numpy()  # type: ignore[assignment]
        indices = np.atleast_1d(idx)
        if indices.ndim != 1:
            raise ValueError(f"select indices must be 1-d, got shape {indices.shape}")
        if indices.dtype == bool:
            if len(indices) != len(self):
                raise ValueError(
                    f"Boolean mask length {len(indices)} != "
                    f"number of segments {len(self)}"
                )
            indices = np.where(indices)[0]
        elif indices.dtype.kind not in ("i", "u"):
            raise ValueError(f"select indices must be int or bool, got {indices.dtype}")
        if not len(indices):
            raise ValueError("Empty subselection")
        return self._subselect(indices.astype(np.int64))  # torch: uint8 would be a mask

    @property
    def triggers(self) -> pd.DataFrame:
        triggers, inverse = self.segments.unique_triggers()
        df = pd.DataFrame([t.to_dict() for t in triggers]).iloc[inverse]
        df.index = df.pop("Index")  # type: ignore
        return df

    @property
    def events(self) -> pd.DataFrame:
        """All of the events spanned by all the segments"""
        # TODO discuss should the trigger event be in events? Probably not
        return ns.segments._events_frame(self.segments.ns_events)

    def __len__(self) -> int:
        return len(self.segments)


@dataclasses.dataclass(kw_only=True)
class Batch(SegmentsMixin):
    """A collection of extracted features for a list of segments.

    Returned by the :class:`SegmentDataset` or ``DataLoader``, this object holds both
    the underlying segments and the computed tensor data ready for machine learning models.

    Attributes
    ----------
    data : dict of str to torch.Tensor
        The extracted feature tensors. Keys match the names of the extractors
        passed to the Segmenter. Tensors are always batched along the first dimension.
    segments : SegmentList
        The segments corresponding to this batch. Useful for debugging or custom logic.
    """

    data: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.data, dict):
            raise TypeError(f"'data' needs to be a dict, got: {type(self.data)}")
        if not self.data:
            raise ValueError(f"No data in {self}")
        # check batch dimension
        batch_size = next(iter(self.data.values())).shape[0]
        if len(self.segments) != batch_size:
            raise RuntimeError(
                f"Incoherent batch size {batch_size} for {len(self.segments)} segments in {self}"
            )

    def to(self, device: str | torch.device, non_blocking: bool = False) -> "Batch":
        """Creates a new instance on the appropriate device"""
        out = {
            name: d.to(device, non_blocking=non_blocking) for name, d in self.data.items()
        }
        return Batch(data=out, segments=self.segments)

    def pin_memory(self) -> "Batch":
        """A copy in page-locked memory, for ``DataLoader(pin_memory=True)``"""
        out = {name: d.pin_memory() for name, d in self.data.items()}
        return Batch(data=out, segments=self.segments)

    # pylint: disable=unused-argument
    def __getitem__(self, key: str) -> None:
        raise RuntimeError("Batch is not a dict, use batch.data instead")

    def __repr__(self) -> str:
        shapes = "; ".join(
            f"{k}: {', '.join(str(d) for d in v.shape)}" for k, v in self.data.items()
        )
        n = len(self.segments)
        return f"Batch({n} segments, {self._duration_str()}, shapes: {shapes})"

    def _subselect(self, idx: np.ndarray):
        """subselect the dataset through index or query"""
        data = {key: d[idx] for key, d in self.data.items()}
        return self.__class__(data=data, segments=self.segments[idx])


def _flatten_output(
    name: str, output: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    return {f"{name}.{k}" if k else name: v for k, v in output.items()}


def validate_extractors(extractors: tp.Mapping[str, Feat]) -> tp.Mapping[str, Feat]:
    """Validate the extractor container provided as input
    and map all cases to the more general a dict of list of sequences of extractors
    """
    if not extractors:
        return {}
    # use extractor names for list
    if not isinstance(extractors, collections.abc.Mapping):
        raise ValueError(f"Only dict of extractors are supported, got {type(extractors)}")
    if dotted := [name for name in extractors if "." in name]:
        msg = f"Extractor names cannot hold '.', which separates output keys: {dotted}"
        raise ValueError(msg)
    # single extractors are mapped to list to unify all cases
    return extractors


def prepare_extractors(
    extractors: tp.Sequence[BaseExtractor] | tp.Mapping[str, BaseExtractor],
    events: tp.Any,
) -> None:
    """Prepare the extractors using slurm in parallel, and the others sequentially.

    Parameters
    ----------
    extractors: list/dict of extractors
        the extractors to prepare
    events: DataFrame or list of events/segments
        The structure containing all the events, be it as a dataframe or list of events or list
        of segments.
    """
    from .events.utils import extract_events

    events = extract_events(events)
    extractor_list = list(
        extractors.values() if isinstance(extractors, dict) else extractors
    )
    extractors_using_slurm = [
        extractor
        for extractor in extractor_list
        if hasattr(extractor, "infra")
        and getattr(extractor.infra, "cluster", None) == "slurm"
    ]
    other_extractors = [
        extractor
        for extractor in extractor_list
        if extractor not in extractors_using_slurm
    ]
    slurm_names = ", ".join(
        extractor.__class__.__name__ for extractor in extractors_using_slurm
    )
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = []
        for extractor in extractors_using_slurm:
            futures.append(executor.submit(extractor.prepare, events))
            # for debugging:
            futures[-1].__dict__["_name"] = extractor.__class__.__name__
        if extractors_using_slurm:
            msg = f"Started parallel preparation of extractors {slurm_names} on slurm"
            logger.info(msg)
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()  # Raise any exception from the task
            except Exception as e:
                name = future.__dict__.get("_name", "UNKNOWN")
                logger.warning("Error occurred while preparing extractor %s: %s", name, e)
                raise
        # Some lightweight extractors wrap one of the Slurm extractors (notably
        # ChannelPositions -> MneRaw). Preparing them before the futures finish
        # recursively launches duplicate work for the same cache UID.
        for extractor in other_extractors:
            logger.info(f"Preparing extractor: {extractor.__class__.__name__}")
            extractor.prepare(events)


@dataclasses.dataclass
class SegmentDataset(torch.utils.data.Dataset[Batch], SegmentsMixin):
    """Dataset defined through :class:`~neuralset.segments.Segment` instances
    and :class:`~neuralset.extractors.BaseExtractor` instances.

    Batch transforms (padding, normalization, augmentation...) are configured
    per extractor via the
    :attr:`~neuralset.extractors.BaseExtractor.batch_transform` field and
    applied at collation time in :meth:`collate_fn`.

    Parameters
    ----------
    extractors: dict of :class:`~neuralset.extractors.BaseExtractor`
        extractors to be computed, returned in the Batch.data dictionary items
        (``name.key`` per output key, ``name`` for key ``""``)
    segments: :class:`~neuralset.segments.SegmentList`
        the segments defining the dataset
    remove_incomplete_segments: bool
        remove segments which do not contain events for one of the extractors

    Usage
    -----
    .. code-block:: python

        extractors = {"whatever": ns.extractors.Pulse()}
        ds = ns.SegmentDataset(extractors, segments)
        # one data item
        item = ds[0]
        assert item.data["whatever"].shape[0] == 1  # batch dimension is always added
        # through dataloader:
        dataloader = torch.utils.data.DataLoader(ds, collate_fn=ds.collate_fn, batch_size=2)
        batch = next(iter(dataloader))
        print(batch.data["whatever"])
        # batch.segments holds the corresponding segments

    """

    def __init__(
        self,
        extractors: tp.Mapping[str, Feat],
        segments: ns.segments.SegmentList,
        *,
        remove_incomplete_segments: bool = False,
    ) -> None:
        super().__init__(segments=segments)
        self.extractors = validate_extractors(extractors)
        self.remove_incomplete_segments = remove_incomplete_segments
        self.segments = _remove_incomplete_segments(
            segments, extractors, remove_incomplete_segments
        )

    def __getstate__(self) -> dict[str, tp.Any]:
        # store first: registered (spawn workers) before the segments look it up
        return {"_store": self.segments.store, **self.__dict__}

    def prepare(self) -> None:
        prepare_extractors(self.extractors, self.segments)

    def collate_fn(self, batches: list[Batch]) -> Batch:
        """Creates a new instance from several by stacking in a new first dimension
        for all attributes.  Per-extractor batch transforms are applied here
        before concatenation.
        """
        if not batches:
            return Batch(data={}, segments=self.segments[:0])
        if not batches[0].data:
            raise ValueError(f"No extractor in first batch: {batches[0]}")
        outputs: dict[str, batch_transforms.Outputs] = {n: {} for n in self.extractors}
        for field in batches[0].data:
            name, _, key = field.partition(".")
            outputs[name][key] = [row for b in batches for row in b.data[field]]
        data: dict[str, torch.Tensor] = {}
        for name, extractor in self.extractors.items():
            try:
                collated = extractor.collate(outputs[name])
            except ValueError as e:
                raise ValueError(f"Failed to collate {name!r}: {e}") from e
            data.update(_flatten_output(name, collated))
        segments = ns.segments.SegmentList.concatenate([b.segments for b in batches])
        return Batch(data=data, segments=segments)

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int | slice) -> Batch:
        if not isinstance(idx, (int, slice)):
            raise ValueError(f"idx must be int or slice, got {type(idx)}")
        if isinstance(idx, slice):
            indices = np.arange(len(self))[idx]
            if not len(indices):
                return self.collate_fn([])
            return self._subselect(indices).load_all()

        seg = self.segments[idx]
        events = seg.ns_events
        out: dict[str, torch.Tensor] = {}
        for name, extractor in self.extractors.items():
            output = extractor.extract(
                events,
                start=seg.start,
                duration=self._duration(name, seg),
                trigger=seg.trigger,
            )
            out.update(
                {k: v[None, ...] for k, v in _flatten_output(name, output).items()}
            )
        return Batch(data=out, segments=self.segments[[idx]])

    def build_dataloader(self, **kwargs: tp.Any) -> torch.utils.data.DataLoader:
        """Returns a dataloader for this dataset"""
        return torch.utils.data.DataLoader(self, collate_fn=self.collate_fn, **kwargs)

    def load_all(self, num_workers: int = 0, batch_size: int | None = None) -> Batch:
        """Returns a single batch with all the dataset data, un-shuffled

        Parameters
        ----------
        num_workers: int
            number of dataloader workers
        batch_size: int | None
            size of the batches collated before being gathered, which matters
            for extractors with a batch-level ``collate``. Defaults to a split
            for parallelism.
        """
        if not len(self):
            raise ValueError("cannot load_all an empty dataset (no segments)")
        num_workers = min(num_workers, len(self))
        if batch_size is None:
            batch_size = len(self)
            if num_workers > 1:
                batch_size = max(1, len(self) // (3 * num_workers))
        if num_workers == 1:
            num_workers = 0  # simplifies debugging
        loader = self.build_dataloader(
            num_workers=num_workers,
            batch_size=batch_size,
            shuffle=False,
        )
        batches = list(loader)
        # gathers collated batches: collation must not run twice
        data = {}
        for name in batches[0].data:
            tensors = [b.data[name] for b in batches]
            if len({t.shape[1:] for t in tensors}) > 1:
                shapes = sorted({tuple(t.shape[1:]) for t in tensors})
                msg = f"cannot gather {name!r} batches of per-segment shapes {shapes}: "
                msg += "its collate must produce the same shape for every batch "
                msg += "(or set batch_size to the dataset length, or use a fixed "
                msg += "Padding length)"
                raise ValueError(msg)
            data[name] = torch.cat(tensors)
        segments = ns.segments.SegmentList.concatenate([b.segments for b in batches])
        return Batch(data=data, segments=segments)

    def as_one_batch(self, num_workers: int = 0) -> Batch:
        """Deprecated: use :meth:`load_all` instead."""
        warnings.warn(
            "as_one_batch has been renamed to load_all",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.load_all(num_workers=num_workers)

    def __repr__(self) -> str:
        ext = ", ".join(self.extractors) or "none"
        n = len(self.segments)
        return f"SegmentDataset({n} segments, {self._duration_str()}, extractors: {ext})"

    def _duration(self, name: str, segment: ns.segments.Segment) -> float:
        """Duration that extractor ``name`` reads from the start of ``segment``."""
        return segment.duration

    def _subselect(self, idx: np.ndarray):
        """Subselect the dataset through trigger index or query"""
        return self.__class__(
            extractors=self.extractors,
            segments=self.segments[idx],
            # TODO this should be done in the dataset builder
            remove_incomplete_segments=self.remove_incomplete_segments,
        )


class Segmenter(base.Step):
    """Build a :class:`SegmentDataset` from an events DataFrame and extractors.

    Parameters
    ----------
    extractors: dict of :class:`~neuralset.extractors.BaseExtractor`
        extractors to be computed, returned in the Batch.data dictionary items.
        Batch transforms (e.g. padding) are configured per extractor via
        :attr:`~neuralset.extractors.BaseExtractor.batch_transform`.
    start: float
        Start time (in seconds) of the segment, with respect to the
        :term:`trigger` event (or stride). E.g. use -1.0 if you want the
        segment to start 1s before the event.
    duration: float or None
        Duration (in seconds) of the segment. Required: pass ``None`` to use each
        trigger event's own duration (``trigger_query`` only).
    trigger_query: optional Query
        Dataframe query selecting which events act as :term:`triggers <trigger>`
        — segments are time-locked to the matching events
        (see :data:`base.Query`).
        Required, also with ``stride``: e.g. ``trigger_query="type == 'Meg'"``
        tiles sliding windows across each recording.
    stride: optional float
        Stride (in seconds) to use to define sliding window segments within each
        trigger event (requires ``trigger_query``).
    stride_drop_incomplete: optional bool
        If True and stride is not None, drop segments that are not fully contained within the
        (start, stop) block.
    drop_incomplete: bool
        remove segments which do not contain events for one of the extractors
    drop_unused_events: bool
        remove events not used by the extractors before creating the segments.

    Usage
    -----
    .. code-block:: python

        extractors = {"whatever": ns.extractors.Pulse()}
        segmenter = ns.Segmenter(extractors=extractors)
        dset = segmenter.apply(events)
        # one data item
        item = dset[0]
        assert item.data["whatever"].shape[0] == 1  # batch dimension is always added
        # through dataloader:
        dataloader = torch.utils.data.DataLoader(dset, collate_fn=dset.collate_fn, batch_size=2)
        batch = next(iter(dataloader))
        print(batch.data["whatever"])
        # batch.segments holds the corresponding segments

    """

    # segments
    start: float = 0.0
    duration: PositiveFloat | None
    trigger_query: base.Query | None = None
    stride: PositiveFloat | None = None
    stride_drop_incomplete: bool = True
    # extractors
    extractors: dict[str, BaseExtractor]
    # dataset
    drop_incomplete: bool = False
    drop_unused_events: bool = True
    #
    model_config = pydantic.ConfigDict(extra="forbid")

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.trigger_query is None:
            msg = "trigger_query must be provided"
            if self.stride is not None:
                # stride alone yields no segments: windows are tiled within each
                # trigger event, so the events to tile must be selected explicitly
                msg += (
                    f" with stride={self.stride}: windows are tiled within each trigger"
                    " event, e.g. trigger_query=\"type == 'Meg'\" to tile each recording"
                )
            raise ValueError(msg + ".")

    def _run(self, events: pd.DataFrame) -> SegmentDataset:
        return self.apply(events)

    def apply(self, events: pd.DataFrame) -> SegmentDataset:
        # Segment the events based on stride and/or triggers
        if self.trigger_query is not None:
            trigger_idx = pd.Series(events.query(self.trigger_query).index)
            if not len(trigger_idx):
                raise RuntimeError(
                    f"the trigger query: {self.trigger_query} led to an empty set."
                )
        else:
            trigger_idx = pd.Series(dtype=int)

        # Drop events not used by extractors or triggers
        if self.drop_unused_events:
            event_types = []
            for extractor in self.extractors.values():
                event_types.extend(EventTypesHelper(extractor.event_types).names)
            event_types.extend(events.loc[trigger_idx].type.unique())
            keep = events.type.isin(event_types)
            rows = np.flatnonzero(keep)
            columns = [c for c in events if not events[c].array.take(rows).isna().all()]
            events = events.loc[keep, columns].copy()

        store = ns.segments._EventStore.from_dataframe(events)
        segments = self._windows(store, events.loc[trigger_idx])
        segments = _remove_incomplete_segments(
            segments, self.extractors, self.drop_incomplete
        )

        if not segments:
            raise RuntimeError(f"empty segments with {self!r}")

        return SegmentDataset(
            extractors=self.extractors,
            segments=segments,
            remove_incomplete_segments=False,
        )

    def _windows(
        self, store: ns.segments._EventStore, triggers: pd.DataFrame
    ) -> ns.segments.SegmentList:
        """Windows of the ``triggers`` events of ``store``."""
        return store.windows(
            triggers,
            start=self.start,
            duration=self.duration,
            stride=self.stride,
            stride_drop_incomplete=self.stride_drop_incomplete,
        )


def _remove_incomplete_segments(
    segments: ns.segments.SegmentList,
    extractors: tp.Mapping[str, Feat],
    drop_incomplete: bool,
) -> ns.segments.SegmentList:
    """Check that each segment has a least the events that correspond to each extractor"""
    missing = functools.cache(lambda event_type: ~segments.has_events(event_type))
    invalid = np.zeros(len(segments), dtype=bool)
    for extractor in extractors.values():
        # safe to skip slow scan
        if not drop_incomplete and extractor.allow_missing:
            continue
        classes = extractor._event_types_helper.classes
        invalids = np.zeros(len(segments), dtype=bool)
        for event_type in classes:
            invalids |= missing(event_type)
        if extractor.aggregation == "trigger":  # a trigger of event_types is read itself
            triggers, inverse = segments.unique_triggers()
            invalids &= ~np.array([isinstance(t, classes) for t in triggers])[inverse]
        if invalids.any():
            # Raise error if extractor requires these event types
            names = "/".join(c.__name__ for c in classes)
            msg = f"{invalids.sum()} segments are missing events of type {names}."
            if not drop_incomplete:
                msg += " Use `drop_incomplete=True` to remove them,"
                msg += f" or set {extractor} with `allow_missing=True`."
                raise ValueError(msg)
            invalid |= invalids

    if invalid.any():  # only reached with drop_incomplete
        logger.info(f"Removing {invalid.sum()} segments out of {len(segments)}")
        segments = segments[~invalid]
    return segments
