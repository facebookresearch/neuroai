# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
import typing as tp
import urllib.parse

import numpy as np
import pandas as pd
import pydantic

from neuralset import base
from neuralset import segments as _segs

from .. import etypes as ev
from ..study import EventsTransform
from ..utils import query_with_index
from .utils import validate_event_types

logger = logging.getLogger(__name__)


class RemoveMissing(EventsTransform):
    """Remove events of the given type(s) whose ``field`` is missing or empty.

    Parameters
    ----------
    event_types : str or sequence of str, default="Word"
        Type(s) of events to check for missing values.
    field : str, default="context"
        Column name in the events DataFrame to check for missing or empty values.
    """

    event_types: str | tp.Sequence[str] = "Word"
    field: str = "context"

    _check_event_types = pydantic.field_validator("event_types")(validate_event_types)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.field not in events.columns:
            msg = f"Field {self.field} not found in events dataframe, skipping RemoveMissing"
            logger.warning(msg)
            return events
        names = ev.EventTypesHelper(self.event_types).names
        data = events.loc[:, self.field]
        missing = data.fillna("").eq("")
        return events.loc[np.logical_or(~events.type.isin(names), ~missing)]


class AlignEvents(EventsTransform):
    """Create one timeline per distinct trigger (e.g. Image, Word), holding the
    trigger once and the events (e.g. Meg, Fmri) aligned to each of its occurrences.

    Parameters
    ----------
    trigger_type : str
        Event type of the triggers.
    trigger_field : str or tuple of str
        Field(s) whose values identify identical triggers, e.g. Image: ``"filepath"``,
        Word: ``"text"``, chunked Video: ``("filepath", "offset", "duration")``.
    types_to_align : str or tuple of str
        Event types aligned to each trigger occurrence.

    Notes
    -----
    - columns ``origin_index`` and ``origin_timeline`` are added to the dataframe
    - each created timeline has 1 trigger, at ``start=0``; other events are
      shifted to match this timing
    - the first occurrence (by timeline name) also keeps its overlapping
      non-trigger events of any type
    - this transform can be used to perform average experiments, for example with a MEG extractor using ``aggregation="mean"``

    Example::

        Timeline-1
        MEG   m1-raw.fif start=0
        Word  blublu     start=1
        Word  bla        start=3
        Timeline-2
        MEG   m2-raw.fif start=0
        Word  blublu     start=2

    ``AlignEvents(trigger_type="Word", trigger_field="text", types_to_align="Meg")``
    produces::

        AlignEvents:blublu
        Word  blublu     start=0
        MEG   m1-raw.fif start=-1
        MEG   m2-raw.fif start=-2
        AlignEvents:bla
        Word  bla        start=0
        MEG   m1-raw.fif start=-3
    """

    trigger_type: str
    trigger_field: str | tuple[str, ...]
    types_to_align: str | tuple[str, ...]

    _check_event_types = pydantic.field_validator("trigger_type", "types_to_align")(
        validate_event_types
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        tfields = self.trigger_field
        if isinstance(tfields, str):
            tfields = (tfields,)
        cls = ev.Event._CLASSES[self.trigger_type]
        missing = set(tfields) - set(cls.model_fields)
        if missing:
            logger.warning(
                "Event type %r has no fields %s — will look in event.extra at runtime",
                cls.__name__,
                missing,
            )

    def _trigger_hash(self, event: ev.Event) -> tuple[tp.Any, ...]:
        tfields = self.trigger_field
        if isinstance(tfields, str):
            tfields = (tfields,)
        return tuple(event._get_field_or_extra(f) for f in tfields)

    @staticmethod
    def _gen_timeline_name(h: tuple[tp.Any, ...]) -> str:
        parts = []
        suffix: list[str] = []
        for f in h:
            parts.append(str(f))
            if len(parts[-1]) > 18:
                parts[-1] = parts[-1][:8] + ".." + parts[-1][-8:]
                if not suffix:
                    suffix = [hashlib.sha256(str(h).encode()).hexdigest()[:8]]
        return ",".join(parts + suffix)

    def _run(self, df: pd.DataFrame) -> pd.DataFrame:
        store = _segs._EventStore.from_dataframe(df)
        trigger_cls = ev.EventTypesHelper(self.trigger_type).classes
        align_cls = ev.EventTypesHelper(self.types_to_align).classes
        triglist = [e for e in store._events if isinstance(e, trigger_cls)]
        triggers: dict[tuple[str, ...], list[ev.Event]] = {}
        for event in triglist:
            triggers.setdefault(self._trigger_hash(event), []).append(event)
        new_events = []
        for hash_, utriggers in triggers.items():
            uid = self._gen_timeline_name(hash_)
            utriggers.sort(key=lambda e: e.timeline)
            for k, ref in enumerate(utriggers):
                events = store.overlapping(ref.start, ref.duration, ref.timeline)
                if not k:
                    events = [ref] + [e for e in events if not isinstance(e, trigger_cls)]
                else:
                    events = [e for e in events if isinstance(e, align_cls)]
                for e in events:
                    if "origin_timeline" in e.extra:
                        msg = "Seemingly applying AlignEvents a 2nd time. "
                        msg += "This is not currently supported, please discuss your needs with maintainers."
                        raise RuntimeError(msg)
                    origin_index = e.index
                    e = ev.Event.from_dict(e.to_dict())
                    e.start -= ref.start
                    e.extra["origin_index"] = origin_index
                    e.extra["origin_timeline"] = e.timeline
                    e.timeline = f"{type(self).__name__}:{uid}"
                    new_events.append(e)
        return pd.DataFrame([e.to_dict() for e in new_events])


class QueryEvents(EventsTransform):
    """Filter events based on a pandas query, with auto-generated index columns.

    See :func:`query_with_index` for details on index column resolution.

    Example::

        # Filter by subject name
        QueryEvents(query='subject == "Subject1"')

        # Keep only the first 2 subjects
        QueryEvents(query="subject_index < 2")

        # Keep only the first timeline per subject
        QueryEvents(query="subject_timeline_index < 1")

    Parameters
    ----------
    query : Query | None
        A pandas query string (see :data:`base.Query`) that may reference
        ``*_index`` columns. If ``None``, returns events unchanged.
    """

    query: base.Query | None = None

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.query is None:
            return events
        return query_with_index(events, self.query)


class CreateColumn(EventsTransform):
    """Create a new column with a default value, and optionally update selected rows via a query.

    Parameters
    ----------
    column : str
        Name of the column to create.
    query_row : Query
        A pandas query string to select rows to update
        (see :data:`base.Query`).
    default_value : Any
        Value assigned to all rows before the query. If None, only the rows selected
        by the query are assigned (other rows of a new column are NaN).
    query_value : Any
        Value to assign to rows selected by the query.
    query_column_name : str | None
        If provided instead of ``query_value``, the rows selected by the query are
        assigned the values from this column.
    on_column_exists : Literal["raise", "warn", "ignore"]
        Behavior if the column already exists.
    """

    column: str
    query_row: base.Query
    default_value: tp.Any = None
    query_value: tp.Any = None
    query_column_name: str | None = None
    on_column_exists: tp.Literal["raise", "warn", "ignore"] = "raise"

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        if not (self.query_value is not None) ^ (self.query_column_name is not None):
            raise ValueError(
                "Exactly one of query_value or query_column_name must be provided, got "
                f"query_value={self.query_value!r}, "
                f"query_column_name={self.query_column_name!r}"
            )

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if self.column in events:
            if self.on_column_exists == "raise":
                raise ValueError(f"Column {self.column} already exists in events.")
            if self.on_column_exists == "warn":
                logger.warning(f"Overwriting existing column {self.column}.")
            elif self.on_column_exists == "ignore":
                pass

        test_inds = events.query(self.query_row, engine="python").index
        if self.default_value is not None:
            events[self.column] = self.default_value
        if self.query_value is not None:
            events.loc[test_inds, self.column] = self.query_value
        else:
            events.loc[test_inds, self.column] = events.loc[
                test_inds, self.query_column_name
            ]

        return events


class SelectIdx(EventsTransform):
    """Select the events holding the ``idx``-th unique value(s) of a column,
    e.g. ``SelectIdx(column="timeline", idx=3)``.

    Parameters
    ----------
    column : str
        Name of the column whose unique values are indexed.
    idx : int | list
        Index or indices, in order of first appearance, of the unique values to keep.
    """

    column: str
    idx: pydantic.NonNegativeInt | list[pydantic.NonNegativeInt]

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        codes, _ = pd.factorize(events[self.column])
        sel = [self.idx] if isinstance(self.idx, int) else self.idx
        return events.loc[np.isin(codes, sel)]


class ConfigureEventLoader(EventsTransform):
    """Update the loading parameters of events with dynamic filepaths
    (``method:`` URIs and ``SpecialLoader`` JSON); plain filepaths are unchanged.

    Example::

        # select the Fmri space
        ConfigureEventLoader(event_types="Fmri", params={"space": "MNI"})

        # several event types
        ConfigureEventLoader(event_types=("Fmri", "Meg"), params={"preprocessing": "hp"})
    """

    event_types: str | tuple[str, ...]
    params: dict[str, str] = {}

    _check_event_types = pydantic.field_validator("event_types")(validate_event_types)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        if not self.params:
            logger.debug("ConfigureEventLoader called with empty params")
            return events

        events = events.copy()
        names = ev.EventTypesHelper(self.event_types).names
        mask = events["type"].isin(names)
        events.loc[mask, "filepath"] = events.loc[mask, "filepath"].map(
            self._update_filepath
        )
        return events

    def _update_filepath(self, fp: str) -> str:
        fp = str(fp)
        if fp.startswith("method:"):
            return self._update_method_uri(fp)
        if fp.startswith("{"):
            # circular import
            from ..study import SpecialLoader

            loader = SpecialLoader.from_json(fp)
            loader.kwargs.update(self.params)
            return loader.to_json()
        return fp

    def _update_method_uri(self, fp: str) -> str:
        parsed = urllib.parse.urlparse(fp)
        existing = dict(urllib.parse.parse_qsl(parsed.query))
        existing.update(self.params)
        new_query = urllib.parse.urlencode(existing)
        return urllib.parse.urlunparse(parsed._replace(query=new_query))
