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
from neuralset.events import etypes
from neuralset.extractors import batch_transforms


class Request(tp.NamedTuple):
    """Input of :class:`Crop`, per segment: the event's ``recording`` (output of the
    event phase), the ``event``, and the segment window (``start``, ``duration``).
    """

    recording: tp.Any  # TimedArray, or a raw value for a static Crop
    event: etypes.Event
    start: float
    duration: float


def _to_static(
    value: tp.Any, event: etypes.Event, offset: float = 0.0
) -> base.TimedArray:
    """Positions a value with no time axis at its event."""
    if isinstance(value, base.TimedArray):
        if value.frequency:
            msg = f"expected data with no time axis, got {value.frequency}Hz"
            raise ValueError(msg)
        value = value.data
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return base.TimedArray(
        frequency=0,
        start=event.start - offset,
        duration=event.duration,
        data=value,
    )


class Crop(base.Step):
    """Opens the segment phase: steps from here on run once per segment. Given
    outputs by key, crops the timed ones and passes the others through.

    Parameters
    ----------
    offset : float
        Delay of the recording against the event, in seconds: the window at ``t``
        reads the recording at ``t + offset``.
    static : bool
        Declares that the incoming data has no time axis, so there is
        nothing to slice: the value is positioned at the event instead.
    margin : int
        Temporary workaround, to be removed. Samples kept on each side of the
        window. The crop snaps to the sample grid and the segment tensor rounds
        the window again, so an exact crop can leave the tensor one sample short,
        zero-filling its last slot; with a margin, only the segment tensor
        decides which samples are kept.
    """

    offset: float = 0.0
    static: bool = False
    margin: int = 0

    def item_uid(self, request: Request) -> str:
        return str(id(request.event))  # never cached -> batch-local uniqueness suffices

    def _run(self, request: Request) -> tp.Any:
        if not isinstance(request.recording, dict):
            return self._crop(request)
        return {
            key: self._crop(request._replace(recording=value))
            if isinstance(value, base.TimedArray)
            else value
            for key, value in request.recording.items()
        }

    def _crop(self, request: Request) -> base.TimedArray:
        if self.static:
            return _to_static(request.recording, request.event, self.offset)
        recording = request.recording.copy(start=request.event.start - self.offset)
        margin = self.margin / recording.frequency if self.margin else 0.0
        return recording.overlap(request.start - margin, request.duration + 2 * margin)


class Collate(base.Step):
    """Opens the batch phase: steps from here on run once per batch of segments,
    on the per-segment outputs by key, within :meth:`~.pipeline.BaseStepExtractor.collate`.
    """

    def item_uid(self, values: batch_transforms.Outputs) -> str:
        return str(id(values))  # never cached -> batch-local uniqueness suffices

    def _run(self, values: batch_transforms.Outputs) -> batch_transforms.Outputs:
        return dict(values)


def find_steps[T: steps.Step](
    pipeline: tp.Mapping[str, steps.Step], step_type: type[T]
) -> dict[str, T]:
    return {name: step for name, step in pipeline.items() if isinstance(step, step_type)}


class Phases(pydantic.BaseModel):
    """Runtime split between cached event work and uncached segment and batch work."""

    model_config = pydantic.ConfigDict(frozen=True)

    event: steps.Step
    segment: steps.Chain | None = None
    batch: steps.Chain | None = None

    @classmethod
    def from_pipeline(
        cls,
        pipeline: tp.Mapping[str, steps.Step],
        infra: steps.backends.Backend | None,
    ) -> tp.Self:
        if not pipeline:
            raise ValueError("pipeline must contain at least one event step")
        for pivot in (Crop, Collate):
            if len(found := find_steps(pipeline, pivot)) > 1:
                msg = f"pipeline must contain at most one {pivot.__name__}, got {list(found)}"
                raise ValueError(msg)
            # dotted keys: a pivot buried in a step's own steps (chained, scattered...)
            found = exca.utils.find_models(dict(pipeline), pivot, include_private=False)
            buried = sorted({key.split(".")[0] for key in found if "." in key})
            if buried:
                msg = f"{pivot.__name__} must be a pipeline step of its own, got it nested in "
                raise ValueError(msg + f"{buried}")
        phases: dict[str, dict[str, steps.Step]] = {
            "event": {},
            "segment": {},
            "batch": {},
        }
        phase = "event"
        for name, step in pipeline.items():
            if isinstance(step, Crop):
                if phase == "batch":
                    raise ValueError("pipeline must place Crop before Collate")
                phase = "segment"
            elif isinstance(step, Collate):
                phase = "batch"
            phases[phase][name] = step.clone()  # detach: resets private attrs
        if not phases["event"]:
            raise ValueError("pipeline must contain an event step before Crop")
        for phase in ("segment", "batch"):
            inner = exca.utils.find_models(
                phases[phase], steps.Step, include_private=False
            )
            cached = sorted(
                {key.split(".")[0] for key, s in inner.items() if s.infra is not None}
            )
            if cached:
                raise ValueError(
                    f"the {phase} phase runs uncached, got infra on {cached}"
                )
        event = steps.Chain(steps=phases["event"], infra=infra)  # type: ignore[arg-type]
        uncached = {
            phase: steps.Chain(steps=phases[phase])  # type: ignore[arg-type]
            for phase in ("segment", "batch")
            if phases[phase]
        }
        return cls(event=event, **uncached)
