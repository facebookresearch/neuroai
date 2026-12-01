# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import logging
import typing as tp
from abc import abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic

from neuralset import utils
from neuralset.base import Frequency, _Module

E = tp.TypeVar("E", bound="Event")
logger = logging.getLogger(__name__)


class Event(_Module):
    """Base class for all event types.

    Every event has a time span (``start``, ``duration``) and belongs to a
    timeline. Concrete subclasses (``Meg``, ``Image``, ``Word``,
    ``Fmri``, …) add type-specific fields. Events are collected into a
    pandas DataFrame for bulk processing; the ``stop`` column
    (``start + duration``) is added by :func:`standardize_events`.

    When instantiated via :meth:`from_dict`, extra fields not in the
    schema are silently grouped under ``extra`` rather than raising.

    Parameters
    ----------
    start : float
        Start time of the event in seconds.
    timeline : str
        Timeline identifier to which this event belongs.
    duration : float, optional
        Duration of the event in seconds (default: 0.0).
    extra : dict, optional
        Dictionary for storing additional arbitrary fields (default: {}).

    .. admonition:: Design rationale — ``start``/``duration``, not ``onset``/``offset``

       Events use ``start``/``duration`` rather than ``onset``/``offset``
       because ``offset`` is ambiguous — it can mean "end time" or
       "time shift from a reference" (e.g. ``Video.offset``, fMRI HRF
       delays, MEG ``first_samp``). ``duration`` is unambiguous and is
       used directly to compute sample counts, rather than
       ``to_ind(stop) - to_ind(start)`` which can vary with alignment.
    """

    start: float
    timeline: str
    duration: pydantic.NonNegativeFloat = 0.0
    extra: dict[str, tp.Any] = {}
    type: tp.ClassVar[str] = "Event"
    _CLASSES: tp.ClassVar[dict[str, tp.Type["Event"]]] = {}  # noqa: UP006 (`type` is a field)
    _index: int | None = None  # records index in dataframe for debugging

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        # register all events
        cls.type = cls.__name__
        Event._CLASSES[cls.__name__] = cls

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if pd.isna(self.start):
            raise ValueError(f"Start time needs to be provided for {self!r}")

    @classmethod
    def from_dict(cls: tp.Type[E], row: tp.Any) -> E:  # noqa: UP006 (`type` is a field)
        """Create event from dictionary/row/named-tuple while grouping non-specified fields.

        Fields not defined in the event class schema are automatically grouped under the
        :code:`extra` dict attribute.

        Parameters
        ----------
        row : dict, NamedTuple, or pandas.Series
            Input data containing event fields. Must include a 'type' field indicating
            the event class name.

        Returns
        -------
        Event
            Instance of the appropriate Event subclass based on the 'type' field

        Notes
        -----
        - NaN values in the input are ignored
        - if the input has an Index attribute, it's stored in :code:`_index` for debugging

        Examples
        --------
        .. code-block:: python

            data = {'type': 'Word', 'start': 1.0, 'timeline': 'exp1', 'text': 'hello'}
            event = Event.from_dict(data)  # returns a Word instance
        """
        index: int | None = None
        if hasattr(row, "_asdict"):
            index = getattr(row, "Index", None)
            row = row._asdict()  # supports named tuples
        cls_ = cls._CLASSES[row["type"]]
        if not issubclass(cls_, cls):
            raise TypeError(f"{cls_} is not a subclass of {cls}")
        fs = set(cls_.model_fields)  # type: ignore
        kwargs: dict[str, tp.Any] = {}
        extra = {}
        for k, v in row.items():
            # pd.isna is elementwise on sequences (e.g. ndarray cells from parquet)
            if not isinstance(v, (list, tuple, np.ndarray)) and pd.isna(v):
                continue
            if k in fs:
                kwargs[k] = v
            elif k != "type":
                extra[k] = v
        kwargs.setdefault("extra", {}).update(extra)  # can bug if extra is a column
        try:
            out = cls_(**kwargs)
        except Exception as e:
            logger.warning(
                "Event.from_dict parsing failed for input %s\nmapped to %s\n with error: %s)",
                row.to_string() if hasattr(row, "to_string") else row,
                kwargs,
                e,
            )
            raise
        out._index = index
        return out

    def to_dict(self) -> dict[str, tp.Any]:
        """Export the event as a dictionary usable for CSV dump.

        The :code:`extra` dictionary field is flattened into separate fields to simplify
        queries through pandas DataFrames.

        Returns
        -------
        dict
            Flattened dictionary representation of the event with 'type' field included

        Examples
        --------
        .. code-block:: python

            event = Word(start=1.0, timeline="exp", text="hello")
            event_dict = event.to_dict()
            df = pd.DataFrame([event_dict])
        """
        out = dict(self.extra)
        out["type"] = self.type
        # avoid Path in exports
        tag = "extra"
        fields = {x: str(y) if isinstance(y, Path) else y for x, y in self if x != tag}
        out.update(fields)
        return out

    @property
    def stop(self) -> float:
        """Compute the end time of the event.

        Returns
        -------
        float
            The stop time calculated as start + duration
        """
        return self.start + self.duration

    def _get_field_or_extra(self, field: str) -> tp.Any:
        """Get a value from model fields or :attr:`extra`."""
        if field in type(self).model_fields:
            return getattr(self, field)
        if field in self.extra:
            return self.extra[field]
        raise ValueError(f"Field {field!r} not found in event: {self!r}")

    def __str__(self) -> str:
        core_fields = {k: v for k, v in self if k != "extra"}
        return ", ".join([f"{k}={v}" for k, v in core_fields.items()])


Event._CLASSES["Event"] = Event


class EventTypesHelper:
    """Computes and stores information about event types.

    Provides a unified interface for accessing event type information whether the input
    is an actual type, a type name, or a tuple of type names. Particularly useful for
    filtering dataframes by event types including their subclasses.

    Parameters
    ----------
    event_types : type, str, or tuple of str
        Event type specification - can be a class, a string name, or tuple of names

    Attributes
    ----------
    classes : tuple of type
        The Event classes specified (always as a tuple, even if only 1 type)
    names : list of str
        List of all event type names including subclasses, useful for filtering:
        :code:`events[events.type.isin(helper.names)]`
    specified : type, str, or tuple of str
        The original input specification

    Raises
    ------
    ValueError
        If an invalid event name is provided (not in Event._CLASSES)

    Examples
    --------
    .. code-block:: python

        helper = EventTypesHelper("Word")
        filtered_events = events[events.type.isin(helper.names)]

        # Multiple types
        helper = EventTypesHelper(("Word", "Sentence"))
        print(helper.classes)  # (Word, Sentence)
    """

    def __init__(self, event_types: str | type[Event] | tp.Sequence[str]) -> None:
        self.specified = event_types
        if inspect.isclass(event_types):
            self.classes: tuple[type[Event], ...] = (event_types,)
        else:
            if isinstance(event_types, str):
                event_types = (event_types,)
            try:
                self.classes = tuple(Event._CLASSES[x] for x in event_types)  # type: ignore
            except KeyError as e:
                avail = list(Event._CLASSES)
                msg = f"{event_types} is an invalid event name, use one of {avail}"
                raise ValueError(msg) from e
        items = Event._CLASSES.items()
        self.names = [x for x, y in items if issubclass(y, self.classes)]

    def extract(self, obj: tp.Any) -> list[Event]:
        from .utils import extract_events  # circular

        return extract_events(obj, self)


class BaseDataEvent(Event):
    """Base class for events whose data needs to be read from a file.

    This class handles file path validation and provides an abstract interface
    for reading data from files. Supports both regular file paths and method URIs
    for dynamic data loading.

    Parameters
    ----------
    filepath : Path or str
        Path to the data file or a method URI (format: :code:`method:<name>?timeline=<timeline>`)
    frequency : float, optional
        Sampling frequency in Hz (default: 0, auto-detected when possible)

    Raises
    ------
    ValueError
        If filepath is empty or if method URI is missing the timeline parameter

    Notes
    -----
    - File existence is checked unless the path contains a colon (e.g., method URIs)
    - Method URIs allow loading data through registered timeline methods
    - Subclasses must implement :code:`_read()` for actual file reading logic

    Examples
    --------
    .. code-block:: python

        # Regular file path
        event = Audio(start=0, timeline="t1", filepath="/path/to/audio.wav")

        # Method URI
        event = Audio(start=0, timeline="t1",
                     filepath="method:load_audio?timeline=experiment")
    """

    filepath: Path | str = ""
    frequency: float = 0
    _special_loader: tp.Any = None

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if not self.filepath:
            raise ValueError("A filepath must be provided")
        self._resolve_special_loader()
        self._check_filepath()

    def _resolve_special_loader(self) -> None:
        """Resolve SpecialLoader eagerly so the Study reference survives pickling.

        See "Pickle chain for subprocess registry population" in studies.md.
        """
        if self._special_loader is not None:
            return
        fp = str(self.filepath)
        if fp.startswith("{") and "cls" in fp:
            from . import study  # circular

            try:
                self._special_loader = study.SpecialLoader.from_json(fp)
            except KeyError:
                pass  # JSON filepath but not a SpecialLoader (e.g. finder pattern)

    def _check_filepath(self, error: bool = False) -> None:
        fp = str(self.filepath)
        self.filepath = fp
        if not any(c in str(fp) for c in ":{*"):  # deactivate check
            # make sure to store file as a string in dataframe
            if not Path(fp).exists():
                cls = self.__class__.__name__
                msg = f"File missing for {cls} event: {fp}"
                if error:
                    raise ValueError(msg)
                utils.warn_once(msg)

    def read(self) -> tp.Any:
        """Read and return the data from the file or method URI.

        Returns
        -------
        Any
            The loaded data (type depends on the specific Event subclass)

        Examples
        --------
        .. code-block:: python

            audio_event = Audio(start=0, timeline="t1", filepath="audio.wav")
            audio_tensor = audio_event.read()  # Returns torch.Tensor
        """
        self._resolve_special_loader()
        if self._special_loader is not None:
            return self._special_loader.load()
        return self._read()

    @abstractmethod
    def _read(self) -> tp.Any:
        """Implement file reading logic in subclasses.

        Returns
        -------
        Any
            The loaded data
        """
        return

    def _missing_duration_or_frequency(self) -> bool:
        return any(not x or pd.isna(x) for x in [self.duration, self.frequency])

    def study_relative_path(self) -> str:
        """Returns the filepath if 'study' is not in event.extra
        else returns the part of the filepath after the study directory if it is
        identified in the path
        """
        fp = str(self.filepath)
        if fp.startswith("{"):  # JSON (e.g. SpecialLoader), not a path
            return fp
        filepath = Path(fp)
        study: str | None = self.extra.get("study", None)
        if study is not None:
            study = study.lower()
            parts = filepath.parts
            for k, part in enumerate(parts):
                if part.lower() == study:
                    return "/".join(parts[k:])  # portable, 2x faster than str(Path)
        return str(filepath)


class BaseSplittableEvent(BaseDataEvent):
    """Base class for dynamic events (audio and video) which can be read in parts.

    Supports reading only a specific section [offset, offset + duration] of the file,
    enabling efficient partial loading of large media files.

    Parameters
    ----------
    offset : float, optional
        Start position within the file in seconds (relative to file start, not timeline)
        Default: 0.0

    Notes
    -----
    - offset is relative to the event file, not the absolute timeline
    - The :code:`_split()` method can divide an event into multiple sub-events

    Examples
    --------
    .. code-block:: python

        # Load only seconds 5-10 of an audio file
        audio = Audio(start=100, timeline="t1", filepath="long_audio.wav",
                     offset=5.0, duration=5.0)
        audio_data = audio.read()  # Only loads 5 seconds
    """

    offset: pydantic.NonNegativeFloat = 0.0

    def _splittable_event_uid(self) -> str:
        """Cache UID ``{study_relative_path}_{offset}_{duration}`` in milliseconds,
        suffixed with the samples this rounding loses, if any (e.g. ``_+1+0``)."""
        uid = f"{self.study_relative_path()}_{self.offset:.3f}_{self.duration:.3f}"
        freq = self.frequency
        lost_start = round(self.offset * freq) - round(round(self.offset, 3) * freq)
        lost_num = round(self.duration * freq) - round(round(self.duration, 3) * freq)
        if lost_start or lost_num:
            uid += f"_{lost_start:+d}{lost_num:+d}"
        return uid

    def _fill_from_file(self, frequency: float, file_duration: float) -> None:
        """Fill whichever of ``frequency`` and ``duration`` is missing from the file
        metadata. A provided duration is kept (only capped at the part of the file
        after ``offset``), and a missing one spans the file from ``offset``.
        """
        if not self.frequency or pd.isna(self.frequency):
            self.frequency = Frequency(frequency)
        remaining = max(file_duration - self.offset, 0.0)
        if not self.duration or pd.isna(self.duration):
            self.duration = remaining
        elif self.duration > remaining:
            if self.duration > remaining + 1 / self.frequency:
                logger.warning(
                    "%s event duration %.3fs (offset %.3fs) exceeds the %.3fs of %s, "
                    "capping it to the end of the file",
                    self.__class__.__name__,
                    self.duration,
                    self.offset,
                    file_duration,
                    self.filepath,
                )
            self.duration = remaining

    def _split(self, timepoints: list[float]) -> tp.Sequence["BaseSplittableEvent"]:
        """Given n ordered timepoints, returns n + 1 corresponding events for each section.
        Timepoints are relative to the event start, not the absolute timeline time.

        Parameters
        ----------
        timepoints : list of float
            Ordered list of split points in seconds (relative to event start)

        Returns
        -------
        list of BaseSplittableEvent
            List of new event instances representing each segment

        Note
        ----
        The chunks partition the data exactly (no gaps/overlaps). To this end,
        each timepoint is snapped to the sample grid via ``round()``, so a
        non-aligned value can shift by up to half a sample period.

        Examples
        --------
        .. code-block:: python

            audio = Audio(start=0, timeline="t1", filepath="audio.wav", duration=10.0)
            segments = audio._split([3.0, 7.0])
            # Returns 3 sounds: [0-3s], [3-7s], [7-10s]
        """
        # keep only timepoints strictly inside the event
        timepoints = [t for t in timepoints if 0 < t < self.duration]
        timepoints = sorted(set(timepoints))
        # Snap so that each chunk's ``read()`` does not round
        # offset/duration independently and drift by a sample
        if self.frequency:
            sr = Frequency(self.frequency)
            timepoints = sorted({sr.to_sec(sr.to_ind(t)) for t in timepoints})
            timepoints = [t for t in timepoints if 0 < t < self.duration]
        timepoints.append(self.duration)

        start = 0.0
        data = dict(self)
        cls = self.__class__
        events = []
        for stop in list(timepoints):
            if start >= stop:
                raise ValueError(
                    f"Timepoints should be strictly increasing (got {start} and {stop})"
                )
            data.update(
                start=self.start + start,
                duration=stop - start,
                offset=self.offset + start,
            )
            events.append(cls(**data))
            start = stop
        return events
