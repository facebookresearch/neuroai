# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Segmenters of the joint models: windows of a device's own duration."""

import typing as tp

import numpy as np
import pandas as pd
import pydantic
import torch

import neuralset as ns

from . import dataloader


class DeviceSegmenter(ns.Segmenter):
    """:class:`~neuralset.Segmenter` cutting the triggers of each device into windows
    of the device's own duration and stride, e.g. 30 s fNIRS windows for hemodynamic
    responses beside the 8 s windows of M/EEG.

    ``windows`` maps the extractor of each device to the ``(duration, stride)`` of its
    windows, which its triggers hold whole: the triggers whose ``type_column`` is one of
    the extractor's ``event_types`` (e.g. the ``pretrain_device`` of
    ``PretrainSpans``). Every trigger must
    belong to one device. Segments keep their own duration, and the extractor of
    each device reads its window's duration from each segment start
    (:class:`DeviceSegmentDataset`), so that it returns tensors of one shape
    whatever the device of the segment (zeros for the other devices' segments), as do
    the extractors ``tied`` to it (e.g. its high-gamma envelope: extractor -> device). The
    other extractors read the whole segment: those with a time axis need a
    ``Padding`` batch transform (and :class:`~neuralset.extractors.SampleTimes`
    positions to flag it), and batches hold them as long as their longest segment
    that carries data (:meth:`DeviceSegmentDataset.collate_fn`).
    """

    windows: dict[str, tuple[pydantic.PositiveFloat, pydantic.PositiveFloat]] = {}
    tied: dict[str, str] = {}
    type_column: str = "pretrain_device"

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.windows and self.trigger_query is None:
            raise ValueError("windows need a trigger_query")
        untied = sorted(set(self.tied.values()) - set(self.windows))
        if untied:
            raise ValueError(f"tied to devices without windows: {untied}")

    def apply(self, events: pd.DataFrame) -> ns.SegmentDataset:
        dataset = super().apply(events)
        if not self.windows:
            return dataset
        return DeviceSegmentDataset(
            extractors=dataset.extractors,
            segments=dataset.segments,
            durations={
                **{name: duration for name, (duration, _) in self.windows.items()},
                **{name: self.windows[device][0] for name, device in self.tied.items()},
            },
        )

    def _windows(
        self, store: ns.segments._EventStore, triggers: pd.DataFrame
    ) -> ns.segments.SegmentList:
        if not self.windows:
            return super()._windows(store, triggers)
        unknown = sorted((set(self.windows) | set(self.tied)) - set(self.extractors))
        if unknown:
            raise ValueError(f"windows of no extractor: {unknown}")
        types = {name: self._event_types(name) for name in self.windows}
        known = {t for names in types.values() for t in names}
        orphans = set(triggers[self.type_column]) - known
        if orphans:
            raise ValueError(
                f"triggers of {self.type_column}={sorted(orphans)} have no window: "
                f"windows cover {sorted(known)}"
            )
        parts = []
        for name, (duration, stride) in self.windows.items():
            selected = triggers[triggers[self.type_column].isin(types[name])]
            if len(selected):
                windows = store.windows(
                    selected,
                    start=self.start,
                    duration=duration,
                    stride=stride,
                    stride_drop_incomplete=True,
                )
                parts.append(windows)
        return ns.segments.SegmentList.concatenate(parts)

    def _event_types(self, name: str) -> list[str]:
        event_types = self.extractors[name].event_types
        return [event_types] if isinstance(event_types, str) else list(event_types)


class DeviceSegmentDataset(ns.SegmentDataset):
    """:class:`~neuralset.SegmentDataset` whose extractors named in ``durations`` read
    that duration from each segment start, whatever the segment's duration."""

    def __init__(
        self,
        extractors: tp.Mapping[str, ns.extractors.BaseExtractor],
        segments: ns.segments.SegmentList,
        *,
        durations: dict[str, float],
        remove_incomplete_segments: bool = False,
    ) -> None:
        super().__init__(
            extractors, segments, remove_incomplete_segments=remove_incomplete_segments
        )
        self.durations = durations

    def _duration(self, name: str, segment: ns.segments.Segment) -> float:
        return self.durations.get(name, segment.duration)

    def collate_fn(self, batches: list[ns.dataloader.Batch]) -> ns.dataloader.Batch:
        """Collates after cropping what the extractors without a ``durations`` entry
        read over whole segments (e.g. stimuli and their ``SampleTimes``) to the
        longest segment in which they carry data: rows without any are all zeros."""
        return super().collate_fn(self._cropped(batches))

    def packed_collate_fn(
        self, batches: list[ns.dataloader.Batch]
    ) -> dataloader.PackedBatch:
        """:func:`~neuraltrain.pretrain.dataloader.pack` of :meth:`collate_fn`,
        collating only the rows it keeps of the extractors whose ``collate`` pads each
        row on its own (``batch_transform`` ``None`` or ``Padding``)."""
        batches = self._cropped(batches)
        segments = ns.segments.SegmentList.concatenate([b.segments for b in batches])
        size = len(segments)
        data, rows = {}, {}
        fields: dict[str, dict[str, str]] = {}  # extractor name -> output key -> field
        for field in batches[0].data:
            name, _, key = field.partition(".")
            fields.setdefault(name, {})[key] = field
        for name, keys in fields.items():
            extractor = self.extractors[name]
            outputs: ns.extractors.batch_transforms.Outputs = {
                k: [row for b in batches for row in b.data[f]] for k, f in keys.items()
            }
            transform = extractor.batch_transform
            rowwise = transform is None or isinstance(
                transform, ns.extractors.batch_transforms.Padding
            )
            if len(outputs) == 1 and rowwise and size > 1:  # collate the rows it keeps
                ((key, values),) = outputs.items()
                # count_nonzero: no bool copy
                kept = [i for i, v in enumerate(values) if v.count_nonzero()]
                if len(kept) == size:
                    data[keys[key]] = extractor.collate(outputs)[key]
                    continue
                if values[0].ndim >= 1:
                    # an all-zero row of each shape: padded as in the whole batch
                    zeros = {values[i].shape: i for i in range(size) if i not in kept}
                    idx = [*kept, *zeros.values()]
                    x = extractor.collate({key: [values[i] for i in idx]})[key]
                    if not x[len(kept) :].count_nonzero():  # zero rows stay zeros
                        data[keys[key]] = x[: len(kept)]
                        rows[keys[key]] = torch.tensor(kept, dtype=torch.long)
                        continue
            collated = {keys[k]: t for k, t in extractor.collate(outputs).items()}
            packed = dataloader.pack(
                ns.dataloader.Batch(data=collated, segments=segments)
            )
            data.update(packed.data)
            rows.update(packed.rows)
        return dataloader.PackedBatch(data=data, rows=rows, size=size, segments=segments)

    def _cropped(self, batches: list[ns.dataloader.Batch]) -> list[ns.dataloader.Batch]:
        axes = {
            name: axis
            for name, extractor in self.extractors.items()
            if name not in self.durations and (axis := _time_axis(extractor)) is not None
        }
        rows = [
            (
                batch.segments[[i]],
                {name: value[i : i + 1] for name, value in batch.data.items()},
            )
            for batch in batches
            for i in range(len(batch.segments))
        ]
        if not axes or not rows:
            return batches
        times = ns.extractors.SampleTimes
        data = [name for name in axes if not isinstance(self.extractors[name], times)]
        durations = [float(segments.durations[0]) for segments, _ in rows]
        carrying = [
            duration
            for duration, (_, values) in zip(durations, rows)
            if any(values[name].count_nonzero() for name in data)
        ]
        target = max(carrying, default=min(durations))
        cropped = []
        for segments, values in rows:
            for name, axis in axes.items():
                frequency = self.extractors[name].frequency
                samples = ns.base.Frequency(frequency).to_ind(target)  # type: ignore[arg-type]
                main = values[name]
                length = min(samples, main.shape[axis])
                # with the side outputs aligned to it (as Padding pads them)
                for field in [f for f in values if f.partition(".")[0] == name]:
                    value = values[field]
                    if value.ndim == main.ndim and value.shape[axis] == main.shape[axis]:
                        values[field] = value.narrow(axis, 0, length)
            cropped.append(ns.dataloader.Batch(data=values, segments=segments))
        return cropped

    def _subselect(self, idx: np.ndarray) -> "DeviceSegmentDataset":
        return self.__class__(
            extractors=self.extractors,
            segments=self.segments[idx],
            durations=self.durations,
            remove_incomplete_segments=self.remove_incomplete_segments,
        )


def _time_axis(extractor: ns.extractors.BaseExtractor) -> int | None:
    """Batched time axis of an extractor reading segments of several durations."""
    if isinstance(extractor, ns.extractors.SampleTimes):
        return 1
    transform = extractor.batch_transform
    if isinstance(transform, ns.extractors.batch_transforms.Padding):
        return transform.dim + 1 if transform.dim >= 0 else transform.dim
    return None
