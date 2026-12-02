# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import exca
import numpy as np
import pytest
import torch

from neuralset import base as nsbase
from neuralset.events import etypes
from neuralset.extractors.steps import base
from neuralset.extractors.steps import batch as bt
from neuralset.extractors.steps.pipeline import EventSelector, PipelineExtractor

_REPLACE = exca.ConfDict.ops.REPLACE


def _uid(obj: tp.Any) -> str:
    return exca.ConfDict.from_model(obj, uid=True, exclude_defaults=True).to_uid()


class _Emit(nsbase.Step):
    def item_uid(self, event: etypes.Event) -> str:
        return str(event.start)

    def _run(self, event: etypes.Event) -> nsbase.TimedArray:
        return nsbase.TimedArray(
            data=np.arange(10, dtype=np.float32)[None],
            frequency=1.0,
            start=nsbase._UNSET_START,
            duration=10.0,
        )


class _Scale(nsbase.Step):
    factor: float = 2.0

    def _run(self, value: nsbase.TimedArray) -> nsbase.TimedArray:
        return value.copy(data=self.factor * np.asarray(value.data))


class _Pipeline(PipelineExtractor):
    select: EventSelector = EventSelector(types="Stimulus")
    frequency: tp.Literal["native"] = "native"
    pipeline: dict[str, nsbase.Step] = {
        "emit": _Emit(),
        "crop": base.Crop(),
        "scale": _Scale(),
    }


class _EmitStatic(nsbase.Step):
    def item_uid(self, event: etypes.Event) -> str:
        return str(event.start)

    def _run(self, event: etypes.Event) -> torch.Tensor:
        return torch.tensor([1.0, 2.0])


class _StaticPipeline(PipelineExtractor):
    select: EventSelector = EventSelector(types="Stimulus")
    frequency: float = 0.0
    pipeline: dict[str, nsbase.Step] = {"emit": _Emit()}


class _StaticCropPipeline(PipelineExtractor):
    select: EventSelector = EventSelector(types="Stimulus")
    frequency: float = 0.0
    pipeline: dict[str, nsbase.Step] = {
        "emit": _EmitStatic(),
        "crop": base.Crop(static=True),
        "scale": _Scale(),
    }


def test_pipeline_crops_the_window_after_the_offset() -> None:
    patch: dict[str, tp.Any] = {"crop.offset": 1.0}
    extractor = _Pipeline(pipeline=patch)
    event = etypes.Stimulus(start=0.0, duration=10.0, timeline="t")
    output = extractor(event, start=2.0, duration=3.0)
    np.testing.assert_array_equal(output, [[6.0, 8.0, 10.0]])


@pytest.mark.parametrize(
    "patch",
    [
        {"extra": {exca.ConfDict.ops.BEFORE: "crop", "name": "_Scale"}},
        {"scale": exca.ConfDict.ops.DELETE},
        {"scale": {exca.ConfDict.ops.BEFORE: "crop"}},
    ],
)
def test_pipeline_rebuilds_from_its_dump(patch: dict[str, tp.Any]) -> None:
    extractor = _Pipeline(pipeline=patch)
    dump = extractor.model_dump()
    yaml = exca.ConfDict.from_yaml(exca.ConfDict(dump).to_yaml())
    for config in (dump, yaml):
        assert list(_Pipeline(**config).pipeline) == list(extractor.pipeline)


def test_pipeline_uid_ignores_labels_segment_steps_and_select() -> None:
    default = _Pipeline()
    renamed: dict[str, tp.Any] = {_REPLACE: True}
    renamed.update(zip("abc", default.pipeline.values(), strict=True))
    assert _uid(_Pipeline(pipeline=renamed)) == _uid(default), "labels are not identity"
    rescale: dict[str, tp.Any] = {"scale.factor": 3.0}
    rescaled = _Pipeline(pipeline=rescale)
    assert _uid(rescaled) != _uid(default), "a segment step must rekey the extractor"
    event, rescaled_event = _uid(default.phases.event), _uid(rescaled.phases.event)
    assert event == rescaled_event, "a segment step must not rekey the cached event phase"
    select: tp.Any = {"query": 'code == "a"'}
    selected = _Pipeline.model_validate(_Pipeline(select=select).model_dump())
    assert selected.event_types == "Stimulus", "a select patch keeps the class types"
    assert _uid(selected.phases.event) == event, "select must not rekey the event phase"
    with pytest.raises(ValueError, match="set select.types"):
        _Pipeline(event_types="Word")


@pytest.mark.parametrize(
    "extractor_type,patch,error",
    [
        (_Pipeline, {_REPLACE: True}, "expects 1 Crop"),
        (_Pipeline, {"crop.static": True}, "expects 1 Crop"),
        (_StaticPipeline, {_REPLACE: True}, "at least one event step"),
        (_Pipeline, {_REPLACE: True, "crop": base.Crop()}, "event step before Crop"),
        (_Pipeline, {"scale.infra": {"backend": "Cached"}}, "runs uncached"),
        (
            _Pipeline,
            {
                "collate": base.Collate(),
                "pad": {"name": "Padding", "infra": {"backend": "Cached"}},
            },
            "runs uncached",
        ),
        (_Pipeline, {"a": base.Collate(), "b": base.Collate()}, "at most one Collate"),
        (
            _Pipeline,
            {"crop": {_REPLACE: True, "name": "Collate"}, "late": base.Crop()},
            "Crop before Collate",
        ),
        (
            _Pipeline,
            {"scale": [_Scale(), {"name": "_Scale", "infra": {"backend": "Cached"}}]},
            "runs uncached",
        ),
        (
            _StaticPipeline,
            {_REPLACE: True, "emit": [_Emit(), base.Crop()]},
            "Crop must be a pipeline step of its own",
        ),
        (_StaticPipeline, {"crop": {"name": "Crop"}}, "no time axis"),
    ],
)
def test_pipeline_rejects_invalid_layout(
    extractor_type: tp.Any, patch: tp.Any, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        extractor_type(pipeline=patch).phases


def test_batch_phase_pads_then_stacks() -> None:
    patch: dict[str, tp.Any] = {"collate": base.Collate(), "pad": bt.Padding()}
    extractor = _Pipeline(pipeline=patch)
    event = etypes.Stimulus(start=0.0, duration=10.0, timeline="t")
    samples = [extractor(event, start=s, duration=d) for s, d in [(0, 2), (2, 3)]]
    outputs: bt.Outputs = {"": samples, "mask": [torch.ones_like(s) for s in samples]}
    out = {k: v.tolist() for k, v in extractor.collate(outputs).items()}
    expected = {"": [[[0, 2, 0]], [[4, 6, 8]]], "mask": [[[1, 1, 0]], [[1, 1, 1]]]}
    assert out == expected, "side outputs go through the batch phase"
    with pytest.raises(ValueError, match="add steps after Collate"):
        _Pipeline(batch_transform=bt.Padding())


def test_static_crop_positions_the_value_at_the_event() -> None:
    event = etypes.Stimulus(start=0.0, duration=10.0, timeline="t")
    output = _StaticCropPipeline()(event, start=2.0, duration=3.0)
    np.testing.assert_array_equal(output, [2.0, 4.0])
    broadcast = _StaticCropPipeline(frequency=1.0)(event, start=2.0, duration=3.0)
    assert broadcast.shape == (2, 3), "frequency > 0 repeats the value over the window"
    value = nsbase.TimedArray(data=np.ones(2), frequency=0, start=0.0, duration=1.0)
    assert isinstance(base._to_static(value, event).data, np.ndarray)
    timed: dict[str, tp.Any] = {"emit": {_REPLACE: True, "name": "_Emit"}}
    with pytest.raises(ValueError, match="no time axis"):
        _StaticCropPipeline(pipeline=timed)(event, start=2.0, duration=3.0)


@pytest.mark.parametrize(
    "select,starts",
    [
        ({}, [1.0, 2.0]),
        ({"aggregation": "first"}, [1.0]),
        ({"aggregation": "trigger"}, [0.0]),
        ({"query": 'description == "b"'}, [2.0]),
        ({"query": 'description == "z"'}, []),
    ],
)
def test_select_serves_the_window(select: dict[str, tp.Any], starts: list[float]) -> None:
    events = [
        etypes.Stimulus(start=s, duration=1.0, timeline="t", description=d)
        for s, d in [(0.0, "a"), (1.0, "a"), (2.0, "b")]
    ]
    selector = EventSelector(types="Stimulus", **select)
    picked = selector(events, start=1.5, duration=1.0, trigger=events[0])
    assert [event.start for event in picked] == starts


@pytest.mark.parametrize(
    "infra,ram",
    [({"backend": "Cached"}, True), ({"backend": "Cached", "keep_in_ram": False}, False)],
)
def test_event_cache_defaults_to_ram(infra: tp.Any, ram: bool) -> None:
    extractor = _Pipeline(infra=infra)
    assert extractor.infra is not None and extractor.infra.keep_in_ram is ram


def test_phases_build_lazily_then_freeze() -> None:
    extractor = _Pipeline()
    extractor.frequency = "native"  # mutable until phases are built
    extractor.phases
    with pytest.raises(RuntimeError, match="frozen"):
        extractor.frequency = "native"
