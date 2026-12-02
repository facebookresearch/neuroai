# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import exca
import pydantic
import torch
from exca import steps

from neuralset import base
from neuralset.events import etypes, eventquery
from neuralset.extractors.base import BaseExtractor

from . import batch
from .base import Crop, Phases, Request, _to_static, find_steps


class EventSelector(base.BaseModel):
    """Which events an extractor reads: by type, then by event fields.

    Parameters
    ----------
    types : str | tuple[str, ...]
        Event class names, subclasses included. Mirrored as the
        extractor's ``event_types``.
    query : str | None
        Predicate on event fields and ``extra``, e.g. ``'space == "MNI"'``
        — see :func:`~neuralset.events.eventquery.compile_event_query`.
    aggregation : str
        How the events of a segment are picked or combined. Mirrored as the
        extractor's ``aggregation`` — see :class:`~neuralset.extractors.BaseExtractor`.
    """

    model_config = pydantic.ConfigDict(frozen=True)

    types: str | tuple[str, ...] = "Event"
    query: str | None = None
    aggregation: tp.Literal[
        "single", "sum", "mean", "first", "cat", "stack", "trigger"
    ] = "single"
    _helper: etypes.EventTypesHelper = pydantic.PrivateAttr()
    _predicate: tp.Callable[[etypes.Event], bool] | None = pydantic.PrivateAttr(None)

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._helper = etypes.EventTypesHelper(self.types)
        if self.query is not None:
            self._predicate = eventquery.compile_event_query(self.query)

    def __call__(
        self,
        obj: tp.Any,
        start: float | None = None,
        duration: float | None = None,
        trigger: etypes.Event | None = None,
    ) -> list[etypes.Event]:
        """Events matching types and query; given a window, those serving it."""
        if start is not None and self.aggregation == "trigger":
            if not isinstance(trigger, self._helper.classes):
                msg = f"aggregation='trigger' requires a {self._helper.names} trigger, "
                raise ValueError(msg + f"got {trigger!r}")
            return [trigger]
        events = self._helper.extract(obj)
        if self._predicate is not None:
            events = [event for event in events if self._predicate(event)]
        if start is None or duration is None:
            return events
        if len(timelines := {event.timeline for event in events}) > 1:
            raise ValueError(f"Multiple timelines {timelines} in events: {events}")
        stop = start + duration
        overlapping = [
            e for e in events if e.start < stop and e.start + e.duration > start
        ]
        events = overlapping or events  # raw-data events (Meg, Fmri) off-range: zero-fill
        return events[:1] if self.aggregation == "first" else events


class PipelineExtractor(BaseExtractor, base.Step):
    """Extractor whose work is a named, ordered pipeline of steps.

    Experimental: step pipelines will probably evolve in form.

    ``Crop`` splits the pipeline if present: steps before it run once per event under
    ``infra``, later ones per segment. ``Collate`` then opens the batch phase, run by
    :meth:`collate`.

    Parameters
    ----------
    pipeline : dict[str, Step]
        Patch of the subclass default, keyed by step name, following
        ``ConfDict`` semantics: patches merge, ``REPLACE`` swaps in a step
        with unrelated fields. A pre-``Crop`` step may carry its own
        ``infra`` to run on its own; post-``Crop`` and post-``Collate`` steps cannot.
        Dumps hold the whole pipeline under ``REPLACE``, so they do not depend on
        the default.
    infra : Backend | None
        Backend for the whole pre-``Crop`` phase, one item per event.

    Examples
    --------
    .. code-block:: python

        ops = exca.ConfDict.ops
        MyExtractor(pipeline={"clean.cutoff": 1.0})  # patch a field
        MyExtractor(pipeline={"clean": ops.DELETE})  # remove a step
        MyExtractor(pipeline={"roi": {ops.AFTER: "crop", "name": "Roi"}})  # insert
        MyExtractor(pipeline={ops.REPLACE: True, "read": Read()})  # ignore defaults
        MyExtractor(  # swap a step
            pipeline={"clean": {ops.REPLACE: True, "name": "OtherClean"}}
        )
    """

    model_config = pydantic.ConfigDict(validate_default=True)

    event_types: str | tuple[str, ...] = "Event"
    select: EventSelector = EventSelector()
    pipeline: dict[str, base.Step]
    _phases: Phases | None = pydantic.PrivateAttr(None)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: tp.Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        for field in ("event_types", "aggregation"):
            default = PipelineExtractor.model_fields[field].default
            if cls.model_fields[field].default != default:
                raise TypeError(f"{cls.__name__} must declare select, not {field}")

    @pydantic.model_validator(mode="before")
    @classmethod
    def _complete_select(cls, data: tp.Any) -> tp.Any:
        # fields left unset fall back to the class default, not EventSelector's
        if not isinstance(data, dict):
            return data
        select = data.get("select", {})
        if isinstance(select, EventSelector):
            select = select.model_dump(exclude_unset=True)
        default = cls.model_fields["select"].default.model_dump(exclude_unset=True)
        select = EventSelector(**(default | select))
        mirrored = {"event_types": select.types, "aggregation": select.aggregation}
        return mirrored | data | {"select": select}

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        for field, name in [("event_types", "types"), ("aggregation", "aggregation")]:
            if (value := getattr(self, field)) != (target := getattr(self.select, name)):
                msg = f"{self.name}.{field} mirrors select.{name}={target!r}"
                raise ValueError(f"{msg}, set select.{name} instead of {value!r}")
        if self.infra is not None and "keep_in_ram" not in self.infra.model_fields_set:
            self.infra.keep_in_ram = True
        name = type(self).__name__
        if self.batch_transform is not None:
            msg = f"{name}.batch_transform is not supported: add steps after Collate"
            raise ValueError(msg)
        # a static pipeline has no frequency to inherit (frequency > 0 broadcasts)
        if self.frequency == "native" and self._is_static():
            msg = f"{name}.frequency='native' expects 1 Crop with static=False"
            raise ValueError(msg)

    @property
    def phases(self) -> Phases:
        # phases clone the steps -> freeze first, so the clones cannot go stale
        if self._phases is None:
            exca.utils.recursive_freeze(self)
            self._phases = self._build_phases()
        return self._phases

    def _resolve_step(self) -> steps.Step:
        return self.phases.event

    def _exclude_from_cache_uid(self) -> list[str]:
        # cached per event: frequency and select act outside the event phase
        return super()._exclude_from_cache_uid() + ["frequency", "select"]

    def model_copy(
        self, *, update: tp.Mapping[str, tp.Any] | None = None, deep: bool = False
    ) -> tp.Self:
        copied = super().model_copy(update=update, deep=deep)
        copied._phases = None
        return copied

    def prepare(self, obj: tp.Any) -> None:
        events = self.select(obj)
        list(self.phases.event.run_many(events))
        if events:
            self.extract(
                events[0], start=events[0].start, duration=0.001, trigger=events[0]
            )

    def _get_relevant_events(
        self,
        events: tp.Any,
        trigger: etypes.Event | None,
        *,
        start: float,
        duration: float,
    ) -> list[etypes.Event]:
        return self.select(events, start, duration, trigger)

    def _get_timed_arrays(
        self, events: list[etypes.Event], start: float, duration: float
    ) -> tp.Iterable[base.TimedArray]:
        stream = self.phases.event.run_many(events)
        if self.phases.segment is not None:
            requests = (
                Request(value, event, start, duration)
                for event, value in zip(events, stream)
            )
            yield from self.phases.segment.run_many(requests)
            return
        for event, value in zip(events, stream):
            yield _to_static(value, event)

    def collate(self, outputs: batch.Outputs) -> dict[str, torch.Tensor]:
        """Run the batch phase if any, then stack."""
        if self.phases.batch is not None:
            outputs = self.phases.batch.run(outputs)
        return super().collate(outputs)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _patch_default_pipeline(cls, data: tp.Any) -> tp.Any:
        # dumped defaults, so that patches merge per ConfDict rules
        if not isinstance(data, dict) or not isinstance(data.get("pipeline"), dict):
            return data
        default = cls.model_fields["pipeline"].get_default()
        if not isinstance(default, dict):
            return data
        data = dict(data)
        patch = data["pipeline"]
        touched = {key.split(".", maxsplit=1)[0] for key in patch} & default.keys()
        default.update({name: default[name].model_dump() for name in touched})
        data["pipeline"] = exca.ConfDict(default)
        data["pipeline"].update(patch)
        return data

    @pydantic.field_serializer("pipeline", mode="wrap")
    def _dump_whole_pipeline(
        self, pipeline: dict[str, base.Step], handler: tp.Any
    ) -> dict[str, tp.Any]:
        return {exca.ConfDict.ops.REPLACE: True, **handler(pipeline)}

    def _exca_uid_dict_override(self) -> dict[str, tp.Any]:
        exporter = exca.utils.ConfigExporter(
            uid=True, exclude_defaults=True, ignore_first_override=True
        )
        output = exporter.apply(self)
        # list: step names are labels, not identity
        output["pipeline"] = [exporter.apply(step) for step in self.pipeline.values()]
        return output

    def _is_static(self) -> bool:
        # config, not self.phases: must not build phases during model_post_init
        crops = find_steps(self.pipeline, Crop)
        return all(crop.static for crop in crops.values())

    def _build_phases(self) -> Phases:
        return Phases.from_pipeline(self.pipeline, self.infra)
