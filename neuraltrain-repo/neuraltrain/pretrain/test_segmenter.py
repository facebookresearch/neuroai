# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pandas as pd
import pydantic
import pytest
import torch

import neuralset as ns
from neuralset.events import standardize_events

from .dataloader import pack
from .segmenter import DeviceSegmentDataset, DeviceSegmenter

# a 20 s span of an EEG recording and a 100 s span of an fNIRS one (Text: any event
# type; launch.py's runs trigger on PretrainSpan events)
_ROWS = [
    dict(type="Text", start=0.0, duration=20.0, timeline="a", text="t"),
    dict(type="Text", start=0.0, duration=100.0, timeline="b", text="t"),
]
_TRIGGERS = "type == 'Text'"


def _events() -> pd.DataFrame:
    events = standardize_events(pd.DataFrame(_ROWS))
    events["pretrain_device"] = ["Eeg", "Fnirs"]
    return events


class _Zeros(ns.extractors.BaseExtractor):
    """Zeros at 1 Hz over any segment, whatever its events."""

    event_types: str | tuple[str, ...] = "Event"
    frequency: float = 1.0
    allow_missing: bool = True

    def prepare(self, obj: tp.Any) -> None:
        pass

    def extract(
        self, events: tp.Any, start: float, duration: float, trigger: tp.Any = None
    ) -> dict[str, torch.Tensor]:
        return {"": torch.zeros(int(duration))}


class _Stim(_Zeros):
    """Ones at 1 Hz over the segments of ``timelines``, zeros elsewhere; a mask of
    ones as side output."""

    timelines: tuple[str, ...] = ()

    def extract(
        self, events: tp.Any, start: float, duration: float, trigger: tp.Any = None
    ) -> dict[str, torch.Tensor]:
        value = float(trigger.timeline in self.timelines)
        return {
            "": torch.full((int(duration),), value),
            "mask": torch.ones(int(duration)),
        }


class _Device(_Zeros):
    """``channels`` rows of the window start at 1 Hz over the windows of
    ``timelines``, else ``missing`` rows of zeros."""

    timelines: tuple[str, ...] = ()
    channels: int = 2
    missing: int = 1

    def extract(
        self, events: tp.Any, start: float, duration: float, trigger: tp.Any = None
    ) -> dict[str, torch.Tensor]:
        if trigger.timeline in self.timelines:
            return {"": torch.full((self.channels, int(duration)), float(start))}
        return {"": torch.zeros(self.missing, int(duration))}


class _Positions(_Device):
    """First axis padded with -1, as channel positions."""

    def collate(
        self, outputs: ns.extractors.batch_transforms.Outputs
    ) -> dict[str, torch.Tensor]:
        padding = ns.extractors.batch_transforms.Padding(dim=0, value=-1.0)
        return super().collate(padding.run(outputs))


def _extractors(stim: tuple[str, ...]) -> dict[str, ns.extractors.BaseExtractor]:
    padding = ns.extractors.batch_transforms.Padding()
    return {
        "eeg": _Zeros(event_types="Eeg"),
        "fnirs": _Zeros(event_types="Fnirs"),
        "stim": _Stim(timelines=stim, batch_transform=padding),
        "stim_time_positions": ns.extractors.SampleTimes(
            frequency=1.0, allow_missing=True
        ),
    }


def _dataset(
    windows: dict, query: str = _TRIGGERS, stim: tuple[str, ...] = ("a",)
) -> ns.SegmentDataset:
    segmenter = DeviceSegmenter(
        trigger_query=query,
        duration=8.0,
        stride=4.0,
        extractors=_extractors(stim),
        windows=windows,
    )
    return segmenter.apply(_events())


def test_device_windows_and_the_durations_their_extractors_read() -> None:
    dataset = _dataset({"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0)})
    assert isinstance(dataset, DeviceSegmentDataset)
    segments = sorted((s.timeline, s.start, s.duration) for s in dataset.segments)
    # windows of 30 s every 15 s that the 100 s span holds whole
    assert segments == [("a", start, 8.0) for start in (0.0, 4.0, 8.0, 12.0)] + [
        ("b", start, 30.0) for start in (0.0, 15.0, 30.0, 45.0, 60.0)
    ]
    batch = dataset.collate_fn([dataset[i] for i in range(len(dataset))])
    assert batch.data["eeg"].shape == (9, 8)
    assert batch.data["fnirs"].shape == (9, 30)
    # stimuli in the EEG windows only: held as long as these
    assert batch.data["stim"].shape == batch.data["stim.mask"].shape == (9, 8)
    assert batch.data["stim_time_positions"][..., 1].sum().item() == 9 * 8
    # stimuli in the fNIRS windows too: every window whole, its padding flagged
    both = _dataset({"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0)}, stim=("a", "b"))
    batch = both.collate_fn([both[i] for i in range(len(both))])
    assert batch.data["stim"].shape == (9, 30)
    real = batch.data["stim_time_positions"][..., 1].sum(dim=1).tolist()
    assert real == [s.duration for s in batch.segments]
    subset = dataset.select([0])
    assert isinstance(subset, DeviceSegmentDataset)
    assert subset.durations == dataset.durations


def test_tied_extractors_read_their_device_windows() -> None:
    # e.g. a tied high-gamma envelope beside its device's extractor
    extractors = {**_extractors(("a",)), "eeg_highgamma": _Zeros(event_types="Eeg")}
    dataset = DeviceSegmenter(
        trigger_query=_TRIGGERS,
        duration=8.0,
        stride=4.0,
        extractors=extractors,
        windows={"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0)},
        tied={"eeg_highgamma": "eeg"},
    ).apply(_events())
    assert isinstance(dataset, DeviceSegmentDataset)
    assert dataset.durations["eeg_highgamma"] == 8.0
    assert "stim" not in dataset.durations
    items = [dataset[i] for i in range(len(dataset))]
    assert dataset.collate_fn(items).data["eeg_highgamma"].shape == (9, 8)
    packed = dataset.packed_collate_fn(items)
    assert packed.data["eeg_highgamma"].shape[-1] == 8


@pytest.mark.parametrize("stim", [(), ("a",), ("a", "b")])
def test_packed_collate_fn_is_the_packed_dense_batch(stim: tuple[str, ...]) -> None:
    padding = ns.extractors.batch_transforms.Padding(dim=0)
    extractors = {
        **_extractors(stim),
        "eeg": _Device(
            event_types="Eeg", timelines=("a",), missing=3, batch_transform=padding
        ),
        "fnirs": _Positions(event_types="Fnirs", timelines=("b",)),
    }
    dataset = DeviceSegmenter(
        trigger_query=_TRIGGERS,
        duration=8.0,
        stride=4.0,
        extractors=extractors,
        windows={"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0)},
    ).apply(_events())
    assert isinstance(dataset, DeviceSegmentDataset)
    items = [dataset[i] for i in range(len(dataset))]
    dense = pack(dataset.collate_fn(items))
    packed = dataset.packed_collate_fn(items)
    shape = packed.data["eeg"].shape
    assert shape == (3, 3, 8), f"EEG windows at 4-12 s as wide as fNIRS ones, got {shape}"
    assert {k: r.tolist() for k, r in packed.rows.items()} == {
        k: r.tolist() for k, r in dense.rows.items()
    }
    expected = dense.to("cpu").data
    for key, x in packed.to("cpu").data.items():
        assert x.dtype == expected[key].dtype and torch.equal(x, expected[key]), key
    assert packed.data.keys() == expected.keys()


def test_without_windows_or_with_a_device_without_triggers() -> None:
    reference = ns.Segmenter(
        trigger_query=_TRIGGERS, duration=8.0, stride=4.0, extractors={}
    ).apply(_events())
    expected = sorted((s.timeline, s.start, s.duration) for s in reference.segments)
    plain = _dataset({})
    assert sorted((s.timeline, s.start, s.duration) for s in plain.segments) == expected
    only_fnirs = _dataset(
        {"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0)}, f"{_TRIGGERS} and timeline == 'b'"
    )
    assert len(only_fnirs) == 5


def test_rejects_triggers_without_window_and_windows_without_extractor() -> None:
    with pytest.raises(ValueError, match="Fnirs"):
        _dataset({"eeg": (8.0, 4.0)})
    with pytest.raises(ValueError, match="meg"):
        _dataset({"eeg": (8.0, 4.0), "fnirs": (30.0, 15.0), "meg": (8.0, 4.0)})


def test_validates_from_a_config_dict() -> None:
    adapter = pydantic.TypeAdapter(ns.Segmenter)
    segmenter = adapter.validate_python(
        {
            "name": "DeviceSegmenter",
            "trigger_query": _TRIGGERS,
            "duration": 8.0,
            "stride": 4.0,
            "extractors": {},
            "windows": {"fnirs": [30.0, 15.0]},
        }
    )
    assert isinstance(segmenter, DeviceSegmenter)
    with pytest.raises(pydantic.ValidationError, match="trigger_query"):
        adapter.validate_python(
            {
                "name": "DeviceSegmenter",
                "stride": 1.0,
                "duration": 8.0,
                "extractors": {},
                "windows": {"a": (30, 15)},
            }
        )
