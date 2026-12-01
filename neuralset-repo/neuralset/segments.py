# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Segments: lightweight time-window views into a shared event store.

Create segments with :func:`list_segments`, then pass them to
:class:`~neuralset.dataloader.SegmentDataset` to feed extractors via a
PyTorch ``DataLoader``.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import itertools
import logging
import operator
import typing as tp
import uuid
import weakref

import numpy as np
import pandas as pd

from neuralset.events.etypes import Event

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# _EventStore
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _EventBucket:
    """Sorted arrays for one event-type group within a timeline."""

    starts: np.ndarray  # sorted event start times
    stops: np.ndarray  # start + duration (parallel to starts)
    events: list[Event]  # parallel to starts/stops
    max_dur: float  # max(duration) in this bucket
    type: str  # "": the merged small types

    @classmethod
    def from_events(
        cls, events: list[Event], min_bucket_size: int = 50
    ) -> list[_EventBucket]:
        """Build sorted buckets from events.

        Each bucket tracks its own ``max_dur`` so searchsorted windows
        stay tight (e.g. 0.3 s for Words vs 500 s for Stimulus). Types
        with fewer than ``min_bucket_size`` events are merged into one
        bucket since their scan cost is negligible regardless of window.
        """
        by_type: dict[str, list[Event]] = collections.defaultdict(list)
        for e in events:
            by_type[e.type].append(e)

        groups: dict[str, list[Event]] = {}
        merged: list[Event] = []
        for typ, typed in by_type.items():
            if len(typed) >= min_bucket_size:
                groups[typ] = typed
            else:
                merged.extend(typed)
        if merged:
            groups[""] = merged

        buckets: list[_EventBucket] = []
        for typ, typed in groups.items():
            typed.sort(key=lambda e: e.start)
            starts = np.array([e.start for e in typed])
            durations = np.array([e.duration for e in typed])
            buckets.append(
                cls(
                    starts=starts,
                    stops=starts + durations,
                    events=typed,
                    max_dur=float(durations.max()) if len(durations) else 0.0,
                    type=typ,
                )
            )
        return buckets

    def overlapping(self, start: float, stop: float) -> list[Event]:
        """Return events overlapping the ``[start, stop)`` window."""
        events = self.events
        # O(N) linear scan — faster for small buckets due to no Python overhead
        if len(self.starts) <= 150:
            mask = (self.starts < stop) & (self.stops > start)
            return list(itertools.compress(events, mask))
        # O(log N + k) searchsorted — widen lo by max_dur so we don't
        # miss long events that start early but extend into the window
        lo = int(np.searchsorted(self.starts, start - self.max_dur))
        hi = int(np.searchsorted(self.starts, stop))
        if lo >= hi:
            return []
        # Filter candidates whose actual end time overlaps the query start
        mask = self.stops[lo:hi] > start
        return list(itertools.compress(events[lo:hi], mask))

    def intervals(self, types: tp.Container[str]) -> tuple[np.ndarray, np.ndarray]:
        """Starts and stops of the events of ``types``, sorted by start."""
        if self.type in types:
            return self.starts, self.stops
        if self.type:  # another type
            return self.starts[:0], self.stops[:0]
        keep = np.array([e.type in types for e in self.events], dtype=bool)
        return self.starts[keep], self.stops[keep]


def _overlaps(
    starts: np.ndarray,
    stops: np.ndarray,
    sorted_starts: np.ndarray,
    sorted_stops: np.ndarray,
) -> np.ndarray:
    """Whether each ``[start, stop)`` overlaps one of the ``[sorted_start, sorted_stop)``
    (sorted by start), as :meth:`_EventBucket.overlapping` compares them."""
    reach = np.maximum.accumulate(sorted_stops)  # latest stop of those starting earlier
    before = np.searchsorted(sorted_starts, stops)  # how many start before each stop
    hit = before > 0
    hit[hit] = reach[before[hit] - 1] > starts[hit]
    return hit


class _EventStore:
    """Shared, read-only container for events and a fast overlap index.

    Built once from a DataFrame via :meth:`from_dataframe`; :meth:`windows` cuts
    a :class:`SegmentList` from it. Windows refer to it strongly in-process and by
    UUID across pickle.
    """

    # process-local registry; windows look up stores by UUID after unpickling
    _REGISTRY: tp.ClassVar[weakref.WeakValueDictionary[uuid.UUID, _EventStore]] = (
        weakref.WeakValueDictionary()
    )

    def __init__(
        self,
        events: list[Event],
        timeline_index: dict[str, list[_EventBucket]],
    ) -> None:
        self._id = uuid.uuid4()
        self._events = events  # flat list for trigger lookup (positional)
        self._timeline_index = timeline_index
        self.timelines = list(timeline_index)
        codes = {name: k for k, name in enumerate(self.timelines)}
        self._timeline_codes = np.array([codes[e.timeline] for e in events], np.int32)
        self._index = pd.Index([e._index for e in events])  # DataFrame index
        _EventStore._REGISTRY[self._id] = self

    def __setstate__(self, state: dict[str, tp.Any]) -> None:
        self.__dict__.update(state)
        _EventStore._REGISTRY[self._id] = self

    # --- construction -------------------------------------------------------

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> _EventStore:
        """Build a store from a validated events DataFrame."""
        if not hasattr(df, "stop"):
            raise ValueError("Run standardize_events on the DataFrame first")
        from neuralset.events import utils as ev_utils

        events = ev_utils.extract_events(df)

        by_timeline: dict[str, list[Event]] = collections.defaultdict(list)
        for event in events:
            by_timeline[event.timeline].append(event)

        timeline_index: dict[str, list[_EventBucket]] = {}
        for tl, tl_events in by_timeline.items():
            timeline_index[tl] = _EventBucket.from_events(tl_events)

        return cls(events, timeline_index)

    # --- public lookup ------------------------------------------------------

    def overlapping(self, start: float, duration: float, timeline: str) -> list[Event]:
        """Events overlapping [start, start + duration) on *timeline*."""
        buckets = self._timeline_index.get(timeline)
        if buckets is None:
            return []
        stop = start + duration
        result: list[Event] = []
        for bucket in buckets:
            result.extend(bucket.overlapping(start, stop))
        return result

    def __getitem__(self, pos: int) -> Event:
        return self._events[pos]

    def windows(
        self,
        triggers: pd.DataFrame,
        *,
        start: float = 0.0,
        duration: float | None = None,
        stride: float | None = None,
        stride_drop_incomplete: bool = True,
    ) -> SegmentList:
        """Windows of the ``triggers`` events of the store (see :func:`list_segments`)."""
        if not len(triggers):
            raise ValueError("Empty trigger events")
        # Two triggers of the same type starting at the same time on the same
        # timeline (e.g. two Fmri events differing only by metadata) define
        # ambiguous/duplicate segments and can corrupt train/test splits.
        keys = ["type", "timeline", "start"]
        collisions = triggers[triggers.duplicated(subset=keys, keep=False)]
        if len(collisions):
            raise ValueError(
                f"{len(collisions)} triggers of the same type start at the same time "
                f"on the same timeline:\n{collisions[keys]}\nNarrow the `triggers` mask."
            )
        positions = self._index.get_indexer(triggers.index)
        if (positions < 0).any():
            raise ValueError("triggers must be events of the store")
        starts = triggers["start"].to_numpy(dtype=float) + start
        durations = triggers["duration"].to_numpy(dtype=float)
        if duration is not None:
            durations = np.full(len(triggers), duration, dtype=float)
        if stride is not None:
            if duration is None:
                raise RuntimeError("duration must be provided for strided windows")
            stops = triggers["stop"].to_numpy(dtype=float)
            counts = _window_counts(
                starts, stops, stride, duration, stride_drop_incomplete
            )
            rank = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
            starts = np.repeat(starts, counts) + rank * stride
            durations = np.repeat(durations, counts)
            positions = np.repeat(positions, counts)
        return SegmentList(self, starts, durations, positions)


# ---------------------------------------------------------------------------
# Segment
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Segment:
    """A time window on the :term:`timeline` of its trigger, backed by a shared
    event store.

    Built by indexing a :class:`SegmentList` (from :func:`list_segments` or
    :class:`~neuralset.dataloader.Segmenter`); overlapping events are resolved on
    access via :attr:`ns_events`.

    Segments are **read-only**: :meth:`copy` derives a shifted or resized window
    (e.g. for jittering).

    The underlying event data is snapshotted at creation time — later
    modifications to the source DataFrame have no effect.
    """

    start: float
    duration: float
    _trigger_position: int = dataclasses.field(repr=False)
    _store: _EventStore = dataclasses.field(repr=False)

    @property
    def stop(self) -> float:
        """End time of the segment.

        Returns
        -------
        float
            The stop time, calculated as ``start + duration``.
        """
        return self.start + self.duration

    @property
    def trigger(self) -> Event:
        """The event that triggered this segment."""
        return self._store[self._trigger_position]

    @property
    def timeline(self) -> str:
        return self.trigger.timeline

    @functools.cached_property
    def ns_events(self) -> list[Event]:
        """Events overlapping this segment's ``[start, start + duration)`` window."""
        return self._store.overlapping(self.start, self.duration, self.timeline)

    @property
    def events(self) -> pd.DataFrame:
        """Events occurring within the segment.

        Returns
        -------
        pd.DataFrame
            DataFrame containing all events in this segment, with the
            original indices preserved.
        """
        return _events_frame(self.ns_events)

    def _to_extractor(self) -> dict[str, tp.Any]:
        """Dict that can be passed as ``**kwargs`` to extractors.

        Returns
        -------
        dict
            Keys: ``start``, ``duration``, ``events``, ``trigger``.
        """
        return {
            "start": self.start,
            "duration": self.duration,
            "events": self.ns_events,
            "trigger": self.trigger,
        }

    def copy(self, offset: float = 0.0, duration: float | None = None) -> Segment:
        """Create a copy of the current segment with optional offset and duration."""
        duration = self.duration if duration is None else duration
        return dataclasses.replace(self, start=self.start + offset, duration=duration)

    def __reduce__(self) -> tuple[tp.Any, ...]:  # as a SegmentList: store by UUID
        windows = SegmentList(
            self._store, [self.start], [self.duration], [self._trigger_position]
        )
        return operator.getitem, (windows, 0)


class SegmentList(tp.Sequence[Segment]):
    """Windows on the events of one store, kept as arrays.

    Indexing with an int returns a :class:`Segment`; with a slice, an int array or a
    boolean mask, a ``SegmentList``. Pickles the store by UUID: unpickle it where
    the store lives (e.g. a :class:`~neuralset.dataloader.SegmentDataset`).
    """

    def __init__(
        self,
        store: _EventStore,
        starts: tp.Any,
        durations: tp.Any,
        trigger_positions: tp.Any,
    ) -> None:
        self.store = store
        self.starts = np.asarray(starts, dtype=np.float64)
        self.durations = np.asarray(durations, dtype=np.float64)
        self.trigger_positions = np.asarray(trigger_positions, dtype=np.int32)
        lengths = {len(self.starts), len(self.durations), len(self.trigger_positions)}
        if len(lengths) > 1:
            raise ValueError(f"SegmentList arrays of different lengths {lengths}")

    @classmethod
    def concatenate(cls, parts: tp.Sequence[SegmentList]) -> SegmentList:
        """The windows of ``parts``, in order."""
        stores = {part.store._id for part in parts}
        if len(stores) != 1:
            msg = f"cannot concatenate windows of {len(stores)} event stores, "
            msg += "cut them from one (_EventStore.windows)"
            raise ValueError(msg)
        names = ("starts", "durations", "trigger_positions")
        arrays = (np.concatenate([getattr(p, n) for p in parts]) for n in names)
        return cls(parts[0].store, *arrays)

    def __len__(self) -> int:
        return len(self.starts)

    @tp.overload
    def __getitem__(self, idx: int) -> Segment: ...

    @tp.overload
    def __getitem__(self, idx: tp.Any) -> SegmentList: ...

    def __getitem__(self, idx: tp.Any) -> Segment | SegmentList:
        if isinstance(idx, (int, np.integer)):
            k = range(len(self))[idx]
            start, duration = float(self.starts[k]), float(self.durations[k])
            return Segment(start, duration, int(self.trigger_positions[k]), self.store)
        return SegmentList(
            self.store,
            self.starts[idx],
            self.durations[idx],
            self.trigger_positions[idx],
        )

    def copy(self, offset: float = 0.0, duration: float | None = None) -> SegmentList:
        """Copy with windows shifted by ``offset`` and, if given, of ``duration``."""
        durations = self.durations
        if duration is not None:
            durations = np.full(len(self), float(duration))
        return SegmentList(
            self.store, self.starts + offset, durations, self.trigger_positions
        )

    def has_events(self, event_type: type[Event]) -> np.ndarray:
        """Whether each window overlaps an event of ``event_type`` (or a subclass),
        as its :attr:`Segment.ns_events` would."""
        names = {n for n, cls in Event._CLASSES.items() if issubclass(cls, event_type)}
        hit = np.zeros(len(self), dtype=bool)
        for buckets, starts, stops, idx in self._by_timeline():
            for bucket in buckets:
                hit[idx] |= _overlaps(starts, stops, *bucket.intervals(names))
        return hit

    @property
    def ns_events(self) -> list[Event]:
        """Union of the windows' :attr:`Segment.ns_events`."""
        events: list[Event] = []
        for buckets, starts, stops, _ in self._by_timeline():
            order = np.argsort(starts, kind="stable")  # linear if already sorted
            starts, stops = starts[order], stops[order]
            for bucket in buckets:
                hit = _overlaps(bucket.starts, bucket.stops, starts, stops)
                events.extend(itertools.compress(bucket.events, hit))
        return events

    def unique_triggers(self) -> tuple[list[Event], np.ndarray]:
        """The distinct triggers, and the index of each window's trigger among them."""
        present = np.zeros(len(self.store._events), dtype=bool)
        present[self.trigger_positions] = True
        rank = np.cumsum(present, dtype=np.int32) - 1
        triggers = [self.store[p] for p in np.flatnonzero(present).tolist()]
        return triggers, rank[self.trigger_positions]

    def _by_timeline(
        self,
    ) -> tp.Iterator[
        tuple[list[_EventBucket], np.ndarray, np.ndarray, slice | np.ndarray]
    ]:
        """Buckets of each timeline, with the starts, stops and indices of its
        windows."""
        if not len(self):
            return
        codes = self.store._timeline_codes[self.trigger_positions]
        order = None
        bounds = np.flatnonzero(codes[1:] != codes[:-1]) + 1
        if len(bounds) + 1 > np.count_nonzero(np.bincount(codes)):  # split timelines
            order = np.argsort(codes, kind="stable")
            codes = codes[order]
            bounds = np.flatnonzero(codes[1:] != codes[:-1]) + 1
        for lo, hi in itertools.pairwise([0, *bounds.tolist(), len(codes)]):
            idx = slice(lo, hi) if order is None else order[lo:hi]
            starts = self.starts[idx]
            buckets = self.store._timeline_index[self.store.timelines[codes[lo]]]
            yield buckets, starts, starts + self.durations[idx], idx

    def __getstate__(self) -> dict[str, tp.Any]:
        return {**self.__dict__, "store": self.store._id}

    def __setstate__(self, state: dict[str, tp.Any]) -> None:
        self.__dict__.update(state)
        try:
            self.store = _EventStore._REGISTRY[state["store"]]
        except KeyError:
            raise RuntimeError(
                "_EventStore not found in this process: unpickle a SegmentList "
                "where its SegmentDataset (or another of its windows) lives"
            ) from None

    def __repr__(self) -> str:
        return f"SegmentList({len(self)} segments)"


# ---------------------------------------------------------------------------
# Segment creation
# ---------------------------------------------------------------------------


def list_segments(
    events: pd.DataFrame,
    triggers: pd.Series,
    *,
    start: float = 0.0,
    duration: float | None = None,
    stride: float | None = None,
    stride_drop_incomplete: bool = True,
) -> SegmentList:
    """Create segments based on events, sliding windows, or both.

    Parameters
    ----------
    events : pd.DataFrame
        DataFrame containing events, must be normalized first using :func:`~neuralset.events.standardize_events`.
    triggers : pd.Series
        Boolean mask of events to use for defining segments.
    start : float, optional
        Start offset (in seconds) of segments relative to reference events or stride.
        Use negative values to start before the reference. Default is 0.0.
    duration : float, optional
        Duration (in seconds) of each segment. If None, defaults to the duration of each event.
        Required when using strided windows. Default is None.
    stride : float, optional
        Step size (in seconds) for sliding window segmentation. Default is None.
    stride_drop_incomplete : bool, optional
        If True and stride is not None, drop segments not fully contained within
        the valid time range. Default is True.

    Returns
    -------
    SegmentList
        Segments with populated :attr:`ns_events` field and :attr:`trigger`
        containing the event that triggered the segment.

    Notes
    -----
    Two segmentation modes are supported:

    1. Single window: each event specified by `triggers` yields a single segment.
    2. Sliding window: for each event specified by `triggers`, create strided
       windows of duration `duration` and step size `stride`.

    Examples
    --------
    Single window segmentation:
    >>> seg = list_segments(events, triggers=events.type == "Image", start=-0.5, duration=2.0)

    Sliding window segmentation:
    >>> seg = list_segments(events, triggers=events.type == "Meg", stride=1, duration=3)
    """
    if not isinstance(triggers, pd.Series):
        raise TypeError(
            f"triggers must be a boolean pd.Series, got {type(triggers).__name__}"
        )
    store = _EventStore.from_dataframe(events)
    return store.windows(
        events.loc[triggers],
        start=start,
        duration=duration,
        stride=stride,
        stride_drop_incomplete=stride_drop_incomplete,
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _events_frame(events: list[Event]) -> pd.DataFrame:
    """``events`` as a DataFrame indexed by their original indices."""
    records = [e.to_dict() for e in events]
    for record in records:
        record.pop("Index", None)
    indices = [e._index for e in events]
    return pd.DataFrame(data=records, index=indices).sort_index()


def _window_counts(
    starts: np.ndarray,
    stops: np.ndarray,
    stride: float,
    duration: float,
    drop_incomplete: bool,
) -> np.ndarray:
    """Number of strided windows from each start: those ending before its stop with
    ``drop_incomplete`` (as :code:`mne.events_from_annotations` with
    :code:`chunk_duration`), else those starting before it."""
    span = (stops - duration if drop_incomplete else stops) - starts
    if (span < -1e-10).any():
        msg = f"Dropping all windows as asking window duration {duration} on shorter "
        msg += f"overall window duration {np.min(stops - starts)} and {drop_incomplete=}"
        raise RuntimeError(msg)
    ratio = span / stride
    counts = np.floor(ratio + 1e-9) + 1 if drop_incomplete else np.ceil(ratio - 1e-9)
    return np.maximum(counts, 0).astype(int)


def find_enclosed(
    df: pd.DataFrame, start: float, duration: float, tolerance: float = 0.0
) -> pd.Series:
    """Find events fully enclosed within a time window.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing events with 'start' and 'duration' columns.
    start : float
        Start time of the enclosing window.
    duration : float
        Duration of the enclosing window.
    tolerance : float, optional
        Tolerance (in seconds) for event start and end times. Default is 0.0.

    Returns
    -------
    pd.Series
        Series containing indices of events that are fully enclosed within
        the specified time window.

    Notes
    -----
    An event is considered enclosed if both its start and end times fall within
    the window: :code:`start - tolerance <= event_start` and :code:`event_end <= start + duration + tolerance`.

    Examples
    --------
    >>> enclosed = find_enclosed(events, start=5.0, duration=10.0)
    >>> events.loc[enclosed]  # Get fully enclosed events
    """
    estart = np.array(df.start)
    estop = estart + np.array(df.duration)
    is_enclosed = np.logical_and(
        estart >= start - tolerance, estop <= start + duration + tolerance
    )
    return pd.Series(df.index[is_enclosed])


def find_incomplete_segments(
    segments: SegmentList, event_types: tp.Sequence[type[Event]]
) -> list[int]:
    """Find segments missing required event types.

    Returns indices of segments that do not contain at least one event of each
    specified event type (or their subclasses).

    Parameters
    ----------
    segments : SegmentList
        Segments to check for completeness.
    event_types : sequence of Event classes
        Event types that must be present in each segment.

    Returns
    -------
    list of int
        Sorted list of indices of segments that are missing at least one
        required event type.

    Warnings
    --------
    Logs a warning for each event type indicating how many segments are incomplete.

    Examples
    --------
    >>> from neuralset.events.etypes import Image, Audio
    >>> incomplete = find_incomplete_segments(segments, [Image, Audio])
    >>> complete_segments = [s for i, s in enumerate(segments) if i not in incomplete]

    Notes
    -----
    An event type's subclasses also count as valid. For example, if checking for
    :class:`~neuralset.events.Image`, segments containing :class:`~neuralset.events.NaturalImage`
    would also be considered complete.
    """
    missing = np.zeros(len(segments), dtype=bool)
    for event_type in event_types:
        absent = ~segments.has_events(event_type)
        if absent.any():
            msg = f"{absent.sum()} segments out of {len(segments)} did not contain valid events for event type {event_type}"
            logger.warning(msg)
        missing |= absent
    return np.flatnonzero(missing).tolist()
