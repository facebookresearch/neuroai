# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
import warnings

import exca as xk
import numpy as np
import pandas as pd
import pydantic
import torch

import neuralset as ns
from neuralset import base, utils
from neuralset.base import Frequency as Frequency
from neuralset.base import TimedArray as TimedArray
from neuralset.events import Event, EventTypesHelper, etypes
from neuralset.segments import SegmentList

from . import batch_transforms

logger = logging.getLogger(__name__)
_OVERLAP_TOL = 1e-6  # s, float noise on summed event times
_PICKERS = ("trigger", "first", "middle", "last")  # aggregations keeping one event


class BaseExtractor(base.NamedModel, base._Module):
    """Base class for extracting features from :term:`events <event>` within a
    :class:`~neuralset.segments.Segment`.

    Subclasses define **what** data to extract (e.g. audio embeddings, EEG
    signals) while ``BaseExtractor`` handles event selection, temporal
    alignment, and multi-event aggregation.

    To create a custom extractor, subclass ``BaseExtractor`` and implement:

    * ``_get_data(events)`` — expensive per-event computation (typically
      cached via ``exca.MapInfra``).
    * ``_get_timed_arrays(events, start, duration)`` — return an iterable of
      :class:`~neuralset.base.TimedArray`, one per event.

    For extractors that produce a single static value per event (no time
    dimension), subclass :class:`BaseStatic` instead and override
    :meth:`~BaseStatic.get_static`.

    Parameters
    ----------
    event_types : str or tuple of str
        Event type name(s) this extractor operates on (e.g. ``"Audio"`` or
        ``("Image", "Text")``).  Must be set as a class-level default in
        every concrete subclass.  Tuples are sorted and deduplicated so that
        their order does not change the cache uid.
    aggregation : str
        Strategy for combining values when multiple matching events fall
        inside the same segment:

        * ``"single"`` — at most one event per output sample (raises on
          collision).
        * ``"sum"`` / ``"mean"`` — element-wise sum or mean.
        * ``"first"`` / ``"middle"`` / ``"last"`` — pick one event.
        * ``"cat"`` — concatenate along the first dimension.
        * ``"stack"`` — stack along a new first dimension.
        * ``"trigger"`` — the data at the trigger passed to ``__call__``: the
          trigger itself when it is of ``event_types``, otherwise, where
          supported, the extractor's events at the trigger (e.g. ``ToStatic``,
          ``HuggingFaceText``).
    allow_missing : bool
        If True, return a zero tensor when no matching event is found in the
        segment instead of raising.  Requires that
        :meth:`prepare` has been called first so the output shape is known.
    frequency : float or ``"native"``
        Output sampling rate in Hz.  Use ``"native"`` to keep the original
        sampling rate of the input data.  ``0`` requires a static extractor,
        i.e. one whose data has no time axis (e.g. :class:`BaseStatic`).
    batch_transform : Step, list of Step or None
        Transform applied at collation time (see :meth:`collate`) to the
        outputs of the collated segments, by key, e.g. padding to a uniform size,
        normalization or augmentation.  A list is converted to a chain applied
        in order.  See :mod:`neuralset.extractors.batch_transforms`.
        Experimental: batch transforms will probably evolve in form.
    """

    event_types: str | tuple[str, ...] = ""
    # eg: event_types: str | tuple[str, ...] = ("Image", "Text")

    aggregation: tp.Literal[
        "single",
        "sum",
        "mean",
        "first",
        "middle",
        "last",
        "cat",
        "stack",
        "trigger",
    ] = "single"
    # builds output even when no corresponding event is provided
    allow_missing: bool = False
    frequency: float | tp.Literal["native"] = 0.0
    batch_transform: base.Step | None = None

    # internal
    _CLASSES: tp.ClassVar[dict[str, type["BaseExtractor"]]] = {}
    _effective_frequency: float | None = pydantic.PrivateAttr(None)
    _event_types_helper: EventTypesHelper = pydantic.PrivateAttr()
    # key -> (default without time axis, frequency)
    _missing_default: dict[str, tuple[torch.Tensor, float]] = pydantic.PrivateAttr(
        default_factory=dict
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: tp.Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if any(
            "__call__" in c.__dict__
            for c in cls.__mro__[: cls.__mro__.index(BaseExtractor)]
        ):
            raise TypeError(
                f"{cls.__name__} overrides __call__: override extract instead"
            )
        # check params
        super().__init_subclass__()
        # add event requirements to the extractor requirements
        if not cls._can_be_instantiated():
            return
        name = cls.__name__
        BaseExtractor._CLASSES[name] = cls
        model_fields: dict[str, pydantic.FieldInfo] = cls.model_fields  # type: ignore
        event_types: tp.Any = model_fields["event_types"].default  # type:ignore
        if not event_types:
            msg = f"Default event_types must be specified for {cls.__name__}"
            raise RuntimeError(msg)
        # security checks for new _get_data
        legafuncs = [
            "_get_latents",
            "_get_latent",
            "_get_preprocessed_data",
            "_events_to_data",
            "_get_channel_positions",
        ]
        for func in legafuncs:
            if hasattr(cls, func):
                msg = f'In {name!r}, found function {func!r} which should be renamed to "_get_data"'
                raise RuntimeError(msg)
        infrafield = cls.model_fields.get("infra", None)
        if infrafield is not None and isinstance(infrafield.default, xk.MapInfra):
            method = infrafield.default._infra_method
            if method is None:
                raise RuntimeError(f"In {name!r}, infra must decorate _get_data")
            funcname = method.method.__name__
            if funcname != "_get_data":
                msg = f'In {name!r}, found infra decorating {funcname!r}, convention is "_get_data"'
                raise RuntimeError(msg)
        # security checks for new event_types
        if not isinstance(event_types, str):
            is_tuple = isinstance(event_types, tuple)
            if not (is_tuple and all(isinstance(d, str) for d in event_types)):
                msg = f"In {name!r}, event_types attribute must be a string "
                msg += f"or tuple of string, got {event_types}"
                raise TypeError(msg)
        type_helper = EventTypesHelper(event_types)
        for etype in type_helper.classes:
            cls.requirements = cls.requirements + etype.requirements

    @pydantic.field_validator("event_types", mode="after")
    @classmethod
    def _sort_event_types(cls, event_types: tp.Any) -> tp.Any:
        # a set would not do: exca dumps it as a list in (randomized) hash order
        if isinstance(event_types, tuple):
            return tuple(sorted(set(event_types)))
        return event_types

    def _is_static(self) -> bool:
        # no time axis in the data; may depend on the config (override)
        return False

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self._event_types_helper = EventTypesHelper(self.event_types)
        batch_steps = xk.utils.find_models(
            self.batch_transform, base.Step, include_private=False
        )
        cached = [name for name, step in batch_steps.items() if step.infra is not None]
        if cached:
            raise ValueError(f"batch_transform runs uncached, got infra on {cached}")
        name = self.__class__.__name__
        if self.frequency != "native" and self.frequency < 0.0:
            msg = f"{name}.frequency is neither 'native' nor >= 0 (got {self.frequency})."
            raise ValueError(msg)
        if not (self.frequency or self._is_static()):
            msg = f"{name}.frequency=0 requires a static extractor, whose data has "
            msg += "no time axis (did you mean 'native'?)"
            raise ValueError(msg)

    def _exclude_from_cache_uid(self) -> list[str]:
        # extractor convention from inheriting cache uid exclusion list
        return ["aggregation", "allow_missing", "batch_transform"]

    def prepare(self, obj: pd.DataFrame | tp.Sequence[Event] | SegmentList) -> None:
        """Pre-compute and cache extractor data for a collection of events.

        This method triggers ``_get_data`` on every matching event so that
        expensive computation (e.g. model inference) is done once and cached.
        It then calls the extractor on a single event to populate the output
        shape, which is needed when ``allow_missing=True``.

        Call ``prepare`` before using the extractor in a dataloader.

        Parameters
        ----------
        obj : DataFrame or sequence of Event or SegmentList
            The structure containing the events.  When calling ``prepare`` on
            several objects, prefer passing a list of events or a SegmentList
            over a DataFrame to avoid redundant conversion overhead.
        """
        events = self._filter_events(self._event_types_helper.extract(obj))
        if self.frequency == "native" and events and hasattr(events[0], "frequency"):
            freqs = {e.frequency for e in events}  # type: ignore
            cls = self.__class__.__name__
            if len(freqs) > 1:
                msg = f"frequency='native' in {cls} with several different frequencies: {freqs}"
                msg += "\n(all data will not be processing at the same frequency, "
                msg += "should you set the extractor frequency?"
                logger.warning(msg)
            elif len(freqs) == 1:
                cls = self.__class__.__name__
                freq = list(freqs)[0]
                msg = f"Processing to native frequency in {cls}.prepare: {freq}Hz"
                logger.info(msg)
        self._get_data(events)
        if events:  # run extractor on 1 event to populate shape
            self.extract(
                events[0],
                start=events[0].start,
                duration=0.001,
                trigger=events[0],
            )

    def _get_data(self, events: list[Event]) -> tp.Iterable[tp.Any]:
        """Put heavy computation steps here, and cache the result using exca.MapInfra"""
        for _ in events:
            yield None
        raise NotImplementedError

    def _get_timed_arrays(
        self, events: list[Event], start: float, duration: float
    ) -> tp.Iterable[TimedArray | dict[str, TimedArray | np.ndarray]]:
        """Per event, a timed array, or a dict of outputs by key: timed arrays, aligned
        with their own ``aggregation`` if set, unless the extractor's picks one event
        (e.g. ``"trigger"``), else the extractor's; or untimed arrays
        (with ``__array__``, e.g. cached memmaps), equal for all the events of a segment."""
        raise NotImplementedError

    def _get_trigger_timed_arrays(
        self, events: list[Event], trigger: Event | None, start: float, duration: float
    ) -> tp.Iterable[TimedArray | dict[str, TimedArray | np.ndarray]]:
        return self._get_timed_arrays(events, start=start, duration=duration)

    @tp.final
    def __call__(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> torch.Tensor:
        """Output of :meth:`extract` under key ``""``."""
        out = self.extract(events, start, duration, trigger)
        if "" not in out:
            msg = f"{self.name} has no output under key '' ({list(out)}): use extract"
            raise TypeError(msg)
        return out[""]

    def extract(
        self,
        events: tp.Any,  # too complex: pd.DataFrame | list | dict | ns.events.Event,
        start: float,
        duration: float,
        trigger: Event | pd.Series | dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """Outputs of the segment by key.

        Parameters
        ----------
        events : Event, dict, list of Event or pd.DataFrame
            The event(s) of the segment, each with a start and a duration.
        start : float
            Start of the segment, in the timeline of the events.
        duration : float
            Duration of the segment.
        trigger : Event, pd.Series, dict or None
            The event the segment is built around, for ``aggregation="trigger"``.
        """
        from neuralset.events.utils import extract_events

        # Check input
        start, duration = float(start), float(duration)
        if duration < 0.0:
            raise ValueError(f"duration must be >= 0, got {duration}")
        if trigger is not None and not isinstance(trigger, Event):
            triggers = extract_events(trigger)
            if len(triggers) != 1:
                msg = f"trigger must be a single event, got {len(triggers)} from {trigger!r}"
                raise TypeError(msg)
            trigger = triggers[0]

        ns_events = self._get_relevant_events(
            events, trigger, start=start, duration=duration
        )

        # If there is no valid event, return default values or raise error.
        if not ns_events:
            if self.allow_missing and self._missing_default:
                # Return default values if you can.
                out = {}
                for key, (default, freq) in self._missing_default.items():
                    if freq:
                        n_times = max(1, Frequency(freq).to_ind(duration))
                        default = (
                            default.clone().unsqueeze(-1).expand(*default.shape, n_times)
                        )
                    out[key] = default
                return out
            # Raise if you can't return default values.
            event_types = self._event_types_helper.classes
            found_types = {type(e) for e in extract_events(events)}
            msg = f"No {event_types} found in segment for extractor {self.name} "
            msg += f"(types found: {found_types} in {events!r}) "
            if not self.allow_missing:
                msg += (
                    f"(filter invalid segments or set allow_missing=True to {self.name})"
                )
            else:
                msg += "and extractor shape not populated "
                msg += '(you may need to call "prepare" on the extractor).'
            raise ValueError(msg)

        # Main part: get data from each event, as {output key: array}
        if self.aggregation == "trigger":
            yielded = self._get_trigger_timed_arrays(ns_events, trigger, start, duration)
        else:
            yielded = self._get_timed_arrays(ns_events, start=start, duration=duration)
        tarrays = [ta if isinstance(ta, dict) else {"": ta} for ta in yielded]
        keys = list(tarrays[0])
        key_sets = {frozenset(ta) for ta in tarrays}
        if self._missing_default:  # keys of the first call
            key_sets.add(frozenset(self._missing_default))
        if len(key_sets) > 1:
            raise ValueError(f"{self.name} yields outputs of different keys: {key_sets}")
        out = {}
        defaults: dict[str, tuple[torch.Tensor, float]] = {}
        for key in keys:
            arrays = [ta[key] for ta in tarrays]
            timed = [a for a in arrays if isinstance(a, TimedArray)]
            others = [a for a in arrays if not isinstance(a, TimedArray)]
            if any(not hasattr(a, "__array__") for a in others):
                msg = f"{self.name} yields {key!r} neither a TimedArray nor an array: "
                raise TypeError(msg + str({type(a).__name__ for a in others}))
            untimed = [np.asarray(a) for a in others]
            if (timed and untimed) or len({a.aggregation for a in timed}) > 1:
                msg = f"{self.name} yields {key!r} timed and untimed or of different "
                raise ValueError(msg + "aggregations across events")
            if untimed:
                if any(not np.array_equal(a, untimed[0]) for a in untimed[1:]):
                    msg = f"{self.name} yields untimed {key!r} differing across events"
                    raise ValueError(msg)
                freq = 0.0
                out[key] = torch.from_numpy(untimed[0])
            else:
                # TimedArray frequency for native, else declared frequency
                freq = float(
                    timed[0].frequency if self.frequency == "native" else self.frequency
                )
                if self.aggregation != "trigger" and freq * _OVERLAP_TOL >= 0.5:
                    msg = f"{freq=} Hz is too high for {self.name}: events overlapping "
                    msg += f"a window by less than {_OVERLAP_TOL}s are dropped, half a "
                    raise ValueError(msg + "sample or more here")
                # Align and combine the data of all events in the segment, with the
                # arrays' own aggregation if set, unless picking one event (e.g. trigger)
                own, aggregation = timed[0].aggregation, self.aggregation
                if own is not None and aggregation not in _PICKERS:
                    aggregation = own
                out[key] = self._tarrays_to_tensor(
                    timed, start, duration, freq, aggregation
                )
            # Default value: last dimension is time if frequency is not 0
            if key not in self._missing_default:
                shape = tuple(out[key].shape[: -1 if freq else None])
                defaults[key] = torch.zeros(shape, dtype=out[key].dtype), freq
        # once every output succeeded; a new dict, not shared with model copies
        self._missing_default = self._missing_default | defaults
        if self._effective_frequency is None and "" in self._missing_default:
            self._effective_frequency = self._missing_default[""][1]
        return out

    def collate(self, outputs: batch_transforms.Outputs) -> dict[str, torch.Tensor]:
        """Batches the outputs of several segments, as samples by key, along a new
        first dimension, through :attr:`batch_transform` if any."""
        if self.batch_transform is not None:
            outputs = self.batch_transform.run(outputs)
        return {k: batch_transforms.stack(v) for k, v in outputs.items()}

    def _filter_events(self, events: list[Event]) -> list[Event]:
        """The candidate events this extractor reads (all by default; e.g. those
        matching a ``query``), in :meth:`prepare` and for each segment."""
        return events

    def _get_relevant_events(
        self,
        events: tp.Any,
        trigger: Event | None,
        *,
        start: float,
        duration: float,
    ) -> list[Event]:
        """Select the extractor-relevant events for the segment window and aggregation."""
        # if trigger-aggregation, we only extract data from the trigger event
        if self.aggregation == "trigger":
            event_types = self._event_types_helper.classes
            if not isinstance(trigger, event_types):
                aggregation = self.aggregation
                msg = f"Extractor {self.name} has {aggregation=} but trigger is {trigger!r} (not {event_types})"
                raise ValueError(msg)
            events = [trigger]

        # make sure events is list[Event]
        ns_events = self._event_types_helper.extract(events)
        if self.aggregation != "trigger":  # the trigger is read as is
            ns_events = self._filter_events(ns_events)
        if ns_events and len(timelines := {e.timeline for e in ns_events}) > 1:
            msg = f"Multiple timelines {timelines} in events passed to extractor {self!r}: {ns_events}"
            raise ValueError(msg)

        if self.aggregation != "trigger":
            lo, hi = start + _OVERLAP_TOL, start + duration - _OVERLAP_TOL
            in_window = [
                e for e in ns_events if e.start < hi and e.start + e.duration > lo
            ]
            # fall back to full list when nothing overlaps, so raw-data events
            # (Meg, Audio, Fmri) called outside their nominal range still reach
            # the zero-fill in _tarrays_to_tensor.
            ns_events = in_window or ns_events

        if self.aggregation in ("first", "trigger"):
            ns_events = ns_events[:1]
        elif self.aggregation == "last":
            ns_events = ns_events[-1:]
        elif self.aggregation == "middle":
            ns_events = [ns_events[len(ns_events) // 2]]

        return ns_events

    @staticmethod
    def _tarrays_to_tensor(
        tarrays: list[TimedArray],
        start: float,
        duration: float,
        frequency: float,
        aggregation: str,
    ) -> torch.Tensor:
        """Combine a list of time array into a torch Tensor."""
        # picker modes: keep the chosen tarray and accumulate as sum
        if aggregation in _PICKERS:
            if len(tarrays) != 1:
                msg = f"Expected 1 tarray for {aggregation=!r}, got {tarrays}"
                raise RuntimeError(msg)
            if aggregation == "trigger" and not frequency:
                tarrays[0].start = start  # static trigger: fake an overlap
            aggregation = "sum"

        segment_info: dict[str, tp.Any] = {
            "start": start,
            "frequency": frequency,
            "duration": duration,
        }
        if aggregation in ("sum", "mean", "single"):
            tarray = TimedArray(aggregation=aggregation, **segment_info)  # type: ignore
            for ta in tarrays:
                tarray += ta
            data = tarray.data
        elif aggregation in ("cat", "stack"):
            arrays = []
            for ta in tarrays:
                buf = TimedArray(**segment_info)
                buf += ta
                arrays.append(buf.data)
            combine = np.concatenate if aggregation == "cat" else np.stack
            data = combine(arrays, axis=0)
        else:
            raise RuntimeError(f"unknown aggregation: {aggregation}")

        tensor = torch.from_numpy(data)
        if not tensor.ndim:
            tensor = tensor.unsqueeze(0)
        return tensor


class BaseStatic(BaseExtractor):
    """Base class for extractors that produce one feature vector per event.

    Subclasses implement :meth:`get_static` instead of the full
    dynamic pipeline.  ``frequency`` defaults to 0 (no time axis).
    """

    frequency: float = 0.0  # FIXME should be pydantic.PositiveFloat

    def _is_static(self) -> bool:
        return True

    def get_static(self, event: etypes.Event) -> torch.Tensor:
        """Return a single feature vector for the given event.

        Override this method in subclasses to produce a static (non-temporal)
        embedding for one event.  The returned tensor should have no time
        dimension — temporal wrapping is handled by ``BaseStatic``
        automatically.

        Parameters
        ----------
        event : Event
            The event to extract a feature from.

        Returns
        -------
        torch.Tensor
            A tensor of shape ``(*feature_shape,)`` (no time axis).
        """
        raise NotImplementedError

    def _get_timed_arrays(
        self, events: list[Event], start: float, duration: float
    ) -> tp.Iterable[TimedArray | dict[str, TimedArray | np.ndarray]]:
        for event in events:
            embedding = self.get_static(event)
            ta = TimedArray(
                frequency=0,
                duration=event.duration,
                start=event.start,
                data=embedding.numpy(),
            )
            yield ta


class Pulse(BaseStatic):
    """Constant-one extractor — returns a single 1.0 scalar for every event.

    Useful as a bias term or baseline feature in models that expect at
    least one extractor per event type.
    """

    event_types: str | tuple[str, ...] = "Event"

    def get_static(self, event: etypes.Event) -> torch.Tensor:
        return torch.ones(1, dtype=torch.float32)


class EventField(BaseStatic):
    """Extractor which extracts an int or float attribute from an event.

    `event_field` can be either an attribute of the event or a key in the event.extra dictionary.

    Parameters
    ----------
    event_types : str or tuple of str
        Type of event(s) to apply this extractor to.
    event_field : str
        Field to extract from the event.
    """

    event_types: str | tuple[str, ...] = "Event"
    event_field: str

    _dtype: torch.dtype | None = pydantic.PrivateAttr(None)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.event_types == "Event":
            warnings.warn(
                f"{self.name}: event_types has not been set, are you sure you want to apply this extractor to all events?"
            )

    def _get_field_values(
        self,
        obj: pd.DataFrame | tp.Sequence[Event] | SegmentList,
    ) -> set[tp.Any]:
        events = self._event_types_helper.extract(obj)
        if not events:
            raise ValueError(f"No events found for {self.name}")
        return {e._get_field_or_extra(self.event_field) for e in events}

    def prepare(self, obj: pd.DataFrame | tp.Sequence[Event] | SegmentList) -> None:
        events = self._event_types_helper.extract(obj)
        values = self._get_field_values(events)

        types = [type(v) for v in values]
        if len(set(types)) > 1:
            raise ValueError(
                f"Field {self.event_field} has different types in events for {self.__class__.__name__}: {types}"
            )

        # Enforce int or float types
        int_types = (int, np.int32, np.int64)
        float_types = (float, np.float32, np.float64)
        if types[0] not in (int_types + float_types):
            msg = f"Field {self.event_field} has type {types[0]}, which is not supported."
            raise ValueError(msg)
        self._dtype = torch.float32 if types[0] in float_types else torch.long
        self.extract(events[0], events[0].start, duration=0.001, trigger=events[0])

    def get_static(self, event: etypes.Event) -> torch.Tensor:
        if self._dtype is None:
            msg = f"{self.name}: Must call extractor.prepare(events) before using the extractor."
            raise ValueError(msg)
        return torch.tensor(
            [event._get_field_or_extra(self.event_field)],
            dtype=self._dtype,
        )


class LabelEncoder(EventField):
    """Encode a given field from an event, e.g. to be used as a label.

    Parameters
    ----------
    event_types : str or tuple of str
        Type of event(s) to apply this extractor to.
    event_field : str
        Field to encode from the event.
    allow_missing : bool
        If True, allow missing events without raising errors.
    treat_missing_as_separate_class: bool
        If True, treat missing events as a separate class with index -1, or one-hot vector with
        last index set to 1. This is only relevant if allow_missing is True.
        Note: If using LabelEncoder for a multilabel classification task, set this to False for
        missing labels to be represented by a vector of all zeros.
    return_one_hot : bool
        If True, return one-hot representation of the index. Otherwise, return an int in
        [0, n_unique_values - 1] (or the corresponding values provided in ``predefined_mapping``,
        and ``-1`` for missing events if ``treat_missing_as_separate_class=True``).
    predefined_mapping : dict, optional
        If provided, use this mapping from label to index instead of computing it from data. Values
        must be >= 0. If ``return_one_hot=True``, these indices MUST be contiguous and start from 0.
    """

    treat_missing_as_separate_class: bool = False
    return_one_hot: bool = False
    predefined_mapping: dict[str, int] | None = None

    _label_to_ind: dict[str, int] = {}
    _n_classes: int = 0

    def model_post_init(self, log__):
        super().model_post_init(log__)

        if (
            self.allow_missing
            and not self.return_one_hot
            and not self.treat_missing_as_separate_class
        ):
            msg = (
                "Missing events will be encoded using the default all-zero value "
                "(for example, 0 or a zero vector/tensor), which may be indistinguishable "
                "from a valid class if that class is also mapped to zeros. "
                "Set treat_missing_as_separate_class=True to avoid this."
            )
            logger.warning(msg)

        if self.predefined_mapping is not None:
            indices = set(self.predefined_mapping.values())
            if min(indices) < 0:
                msg = f"predefined_mapping values must be >= 0, got {min(indices)}."
                raise ValueError(msg)
            expected_indices = set(range(min(indices), min(indices) + len(indices)))
            if indices != expected_indices:
                msg = f"Label indices are not contiguous. Expected indices: {expected_indices}, "
                msg += f"but got: {indices}. This may cause issues with one-hot encoding "
                msg += "or class-based operations."
                logger.warning(msg)

            if (
                self.treat_missing_as_separate_class
                and "__missing__" in self.predefined_mapping
            ):
                msg = "Key '__missing__' is reserved when treat_missing_as_separate_class is True."
                raise ValueError(msg)

    def prepare(self, obj: pd.DataFrame | tp.Sequence[Event] | SegmentList) -> None:
        labels = self._get_field_values(obj)
        # Build mapping on first call; subsequent calls are no-ops if labels are known
        mapping = self._label_to_ind or self.predefined_mapping
        if mapping:
            unknown = labels - mapping.keys()
            if unknown:
                msg = (
                    f"Labels {unknown} are not in the existing mapping "
                    f"{sorted(mapping)}. If prepare() is called per-subject "
                    "after an initial full-data prepare(), this means new "
                    "labels appeared. Use predefined_mapping to fix the "
                    "mapping upfront."
                )
                raise ValueError(msg)
            if self._label_to_ind:
                return
            self._label_to_ind = dict(self.predefined_mapping)  # type: ignore[arg-type]
        else:
            if len(labels) < 2:
                logger.warning(
                    f"LabelEncoder has only found one label: {labels}. "
                    "This was probably not intended."
                )
            self._label_to_ind = {label: i for i, label in enumerate(sorted(labels))}

        self._n_classes = len(set(self._label_to_ind.values()))
        if self.treat_missing_as_separate_class:
            self._label_to_ind["__missing__"] = -1  # Register in dict for transparency
            self._n_classes += 1

            if self.return_one_hot:
                default = torch.nn.functional.one_hot(
                    torch.tensor([self._n_classes - 1], dtype=torch.long),
                    num_classes=self._n_classes,
                )[0]
            else:
                default = torch.tensor([-1], dtype=torch.long)
            self._missing_default = {"": (default, float(self.frequency))}

        events = self._event_types_helper.extract(obj)
        self.extract(
            events[0],
            events[0].start,
            duration=0.001,
            trigger=events[0],
        )

    def get_static(self, event: etypes.Event) -> torch.Tensor:
        if not self._label_to_ind:
            msg = f"{self.name}: Must call extractor.prepare(events) before using the extractor."
            raise ValueError(msg)
        inds = [self._label_to_ind[event._get_field_or_extra(self.event_field)]]
        label = torch.tensor(inds, dtype=torch.long)
        if self.return_one_hot:
            # Remove the batch dim
            label = torch.nn.functional.one_hot(label, num_classes=self._n_classes)[0]
        return label


class EventDetector(BaseExtractor):
    """Extracts time-aligned extractors from event annotations.

    Parameters
    ----------
    event_types: str
        the event type to detect (e.g., "Keystroke").
    frequency: float
        sampling frequency in Hz.
    mode: str
        mode of labeling ("dense", "start", "center", "duration").
    allow_missing: bool
        if True, missing events are allowed without raising errors.
    """

    event_types: str = "Event"
    frequency: float = 100.0
    mode: tp.Literal["dense", "start", "duration", "center"] = "dense"
    allow_missing: bool = True
    # freeze aggregation as it is bypassed
    aggregation: tp.Literal["sum"] = "sum"

    def _get_timed_arrays(self, events, start: float, duration: float):
        freq = Frequency(self.frequency)
        n_samples = max(1, freq.to_ind(duration))
        data = np.zeros((1, n_samples), dtype=np.float32)

        for event in events:
            idx_start = freq.to_ind(event.start - start)
            idx_end = freq.to_ind(event.start + event.duration - start)
            idx_center = freq.to_ind(event.start + event.duration / 2 - start)

            value = 1.0
            if self.mode == "dense":
                data[0, max(0, idx_start) : min(n_samples, idx_end)] = value
                continue
            elif self.mode == "start":
                idx = idx_start
            elif self.mode == "center":
                idx = idx_center
            elif self.mode == "duration":
                idx = idx_center
                value = min(event.duration / duration, 1.0)
            else:
                raise NotImplementedError(f"Mode {self.mode} is not implemented")

            if 0 <= idx < n_samples:
                data[0, idx] = value

        yield ns.base.TimedArray(
            data=data,
            start=start,
            duration=duration,
            frequency=self.frequency,
        )


_FLOAT, _BOOL = pydantic.TypeAdapter(float), pydantic.TypeAdapter(bool)


class ContextWindow(base.BaseModel):
    """Windows in which an extractor embeds long events: windows of ``duration``
    seconds start every ``stride = (1 - overlap) * duration`` seconds, and the last
    one ends at the event end (:func:`neuralset.utils.strided_windows`). The latents
    kept from the windows (``#``) cover the event once, the others (``.``) are only
    context::

        causal=True: each window keeps its latents after the previous window
        |##############################
        |                    ..........####################
        |                                        ..........####################
        |<---------- duration -------->
        |<----- stride -----><-overlap>

        causal=False: each window keeps its central latents
        |#########################.....
        |                    .....####################.....
        |                                        .....#########################

    Every kept latent thus sees at least ``min_context`` seconds of context (fewer
    at the edges of the event): ``overlap * duration`` of past if ``causal``, else
    ``overlap * duration / 2`` on each side, up to the rounding of the stride to
    the samples, tokens or words of the extractor.

    Parameters
    ----------
    duration :
        Duration (s) of the windows. None embeds each event at once.
    overlap :
        Fraction of ``duration`` shared by consecutive windows, in [0, 1)
        (0: back-to-back windows), for ``1 / (1 - overlap)`` times the computation.
    causal :
        Windows keep their latents after the end of the previous window (for causal
        models), instead of their central latents (for bidirectional ones).
    min_context_duration :
        Input only, exclusive with ``overlap``: ``min_context`` (s), converted to
        ``overlap``.

    Note
    ----
    In an extractor, the fields missing from a ``context`` input keep the values of
    the extractor's default (see :meth:`complete`).
    """

    duration: pydantic.PositiveFloat | None = None
    overlap: tp.Annotated[float, pydantic.Field(ge=0, lt=1)] = 0.5
    causal: bool = False
    # input-only alternatives to overlap -> window size they are expressed in
    _MIN_CONTEXT: tp.ClassVar[dict[str, str]] = {"min_context_duration": "duration"}

    @staticmethod
    def _context_share(causal: bool) -> float:
        return 1.0 if causal else 0.5  # all the overlap in the past, or half per side

    @pydantic.model_validator(mode="before")
    @classmethod
    def _min_context_to_overlap(cls, data: tp.Any) -> tp.Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        given = {k: data.pop(k) for k in cls._MIN_CONTEXT if k in data}
        given = {k: v for k, v in given.items() if v is not None}
        if not given:
            return data
        if len(given) > 1 or data.get("overlap") is not None:
            options = ", ".join(["overlap", *cls._MIN_CONTEXT])
            msg = f"Set only one of {options}, got overlap={data.get('overlap')} "
            raise ValueError(msg + f"and {given} (overlap=None to unset a preset's)")
        ((name, min_context),) = given.items()
        size_name = cls._MIN_CONTEXT[name]
        size, causal = data.get(size_name), data.get("causal")
        if size is None or causal is None:  # extractors complete them from defaults
            raise ValueError(f"{name}={min_context} requires {size_name} and causal")
        # raw inputs (e.g. causal="false"), coerced as by their fields
        size, min_context = (_FLOAT.validate_python(v) for v in (size, min_context))
        causal = _BOOL.validate_python(causal)
        max_context = size * cls._context_share(causal)
        if not 0 <= min_context < max_context:
            msg = f"{name}={min_context} must be in [0, {max_context}) with "
            raise ValueError(msg + f"{size_name}={size} and causal={causal}")
        data["overlap"] = min_context / max_context
        return data

    @property
    def _size(self) -> float | None:
        return self.duration

    @property
    def min_context(self) -> float | None:
        """Context every kept latent sees at least, in the unit of the window size
        (see the class docstring). None if events are embedded at once."""
        if self._size is None:
            return None
        return self.overlap * self._size * self._context_share(self.causal)

    def complete(self, value: tp.Any) -> tp.Any:
        """``value`` (a ContextWindow or its dict) with the fields it does not set
        taken from this window. Setting one of the window sizes (e.g. ``duration``)
        unsets the others, and so does setting one of ``overlap`` and
        ``min_context_*``. Extractors apply it to their ``context`` input."""
        if isinstance(value, ContextWindow):
            value = value.model_dump(include=value.model_fields_set)
        if not isinstance(value, dict):
            return value
        defaults = self.model_dump()
        for group in (set(self._MIN_CONTEXT.values()), {"overlap", *self._MIN_CONTEXT}):
            if group & value.keys():
                defaults = {k: v for k, v in defaults.items() if k not in group}
        return defaults | value

    def windows(self, n_samples: int, rate: float) -> list[tuple[int, int, int, int]]:
        """(start, stop, keep_start, keep_stop) sample indices of the windows over
        ``n_samples`` samples at ``rate`` samples per unit of the window size (e.g.
        per second): a single window if the size is None."""
        if self._size is None:
            return [(0, n_samples, 0, n_samples)]
        context = max(1, round(self._size * rate))
        stride = max(1, round((1 - self.overlap) * context))
        return [
            (start, min(start + context, n_samples), keep_start, keep_stop)
            for start, keep_start, keep_stop in utils.strided_windows(
                n_samples, context, stride, causal=self.causal
            )
        ]


class _ContextMixin(base.BaseModel):
    """``context`` field (see :class:`ContextWindow`) of the extractors embedding
    long events in windows (audio, ``HuggingFaceText``, ``HuggingFaceVideo``...),
    which override its default. The fields missing from a ``context`` input keep
    the values of the class default (see :meth:`ContextWindow.complete`)."""

    context: ContextWindow = ContextWindow()

    @pydantic.field_validator("context", mode="before")
    @classmethod
    def _complete_context(cls, value: tp.Any) -> tp.Any:
        return cls.model_fields["context"].default.complete(value)
