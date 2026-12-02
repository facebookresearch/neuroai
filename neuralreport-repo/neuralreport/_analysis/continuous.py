# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile  # type: ignore[import-untyped]

import neuralset as ns
from neuralset.extractors import audio


class _FmriAudioSegmenter(ns.Segmenter):
    neuro_key: tp.Literal["x", "y"]

    def apply(self, events: pd.DataFrame) -> ns.dataloader.SegmentDataset:
        dset = super().apply(events)
        neuro = self.extractors[self.neuro_key]
        assert isinstance(neuro, ns.extractors.FmriExtractor)
        feature_key = "y" if self.neuro_key == "x" else "x"
        feature = self.extractors[feature_key]
        if not isinstance(feature, audio.BaseAudio):
            raise ValueError(
                "Continuous fMRI heard audio requires a time-resolved audio extractor."
            )
        rates: set[float] = set()
        recordings_to_check = []
        frame = events.copy()
        for segment in dset.segments:
            recordings = neuro._filter_fmri_events(
                tp.cast(
                    list[ns.events.etypes.Fmri],
                    ns.events.EventTypesHelper("Fmri").extract(segment.ns_events),
                )
            )
            if len(recordings) != 1:
                raise ValueError(
                    "Continuous fMRI audio needs exactly one selected recording per segment."
                )
            recording = recordings[0]
            recording_rate = recording.frequency
            if not math.isfinite(recording_rate) or recording_rate <= 0:
                raise ValueError(
                    f"Continuous fMRI audio needs finite positive recording frequency, got {recording_rate!r}."
                )
            rates.add(recording_rate)
            start = recording.start - neuro.offset
            if (
                segment.start < start - 1e-7
                or segment.start + segment.duration > start + recording.duration + 1e-7
            ):
                raise ValueError(
                    "Continuous fMRI audio segment must be inside the selected recording."
                )
            selected_audio = feature._filter_events(
                feature._event_types_helper.extract(segment.ns_events)
            )
            if (
                len(selected_audio) != 1
                or selected_audio[0] is not segment.trigger
                or selected_audio[0].start > segment.start + 1e-7
                or selected_audio[0].start + selected_audio[0].duration
                < segment.start + segment.duration - 1e-7
            ):
                raise ValueError(
                    "Continuous fMRI audio requires the selected audio trigger to cover its segment; overlapping or substituted events are unsupported."
                )
            _check_audio_source(tp.cast(ns.events.etypes.Audio, selected_audio[0]))
            recordings_to_check.append(recording)
            frame.loc[segment.trigger._index, "nr_recording"] = repr(
                (recording.subject, _source_id(str(recording.filepath)))
            )
        rate = neuro.frequency
        if rate == "native":
            if len(rates) != 1:
                raise ValueError(
                    f"Mixed native fMRI frequencies {sorted(rates)}: set an explicit neuro frequency."
                )
            rate = rates.pop()
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(
                f"Continuous fMRI audio needs finite positive neuro frequency, got {rate!r}."
            )
        if feature.frequency != "native" and not np.isclose(
            feature.frequency, rate, rtol=1e-10, atol=0
        ):
            raise ValueError(
                f"Audio frequency {feature.frequency!r} must match the effective neuro frequency {rate}."
            )
        validated_recordings = set()
        for recording in recordings_to_check:
            key = (
                _source_id(str(recording.filepath)),
                recording.offset,
                recording.duration,
                recording.frequency,
            )
            if key not in validated_recordings:
                _check_fmri_source(recording)
                validated_recordings.add(key)
        extractors = dict(self.extractors)
        extractors[feature_key] = type(feature).model_validate(
            feature.model_dump() | {"frequency": rate}
        )
        extractors["sample_times"] = ns.extractors.SampleTimes().build(neuro)
        config = {name: getattr(self, name) for name in ns.Segmenter.model_fields}
        config["extractors"] = extractors
        return ns.Segmenter(**config).apply(frame)


def _source_id(value: str) -> str:
    path = Path(value)
    return value if ":" in value and not path.is_absolute() else str(path.resolve())


def _check_fmri_source(event: ns.events.etypes.Fmri) -> None:
    import nibabel

    paths = [str(event.filepath)]
    if "hemi-L" in paths[0]:
        paths.append(paths[0].replace("hemi-L", "hemi-R"))
    required = round(event.offset * event.frequency) + round(
        event.duration * event.frequency
    )
    if not paths[0].lower().endswith((".nii", ".nii.gz", ".mgh", ".mgz")):
        native = event.model_copy(update={"offset": 0.0, "duration": 0.0}).read()
        if native.shape[-1] < required:
            raise ValueError(
                "Native fMRI source support disagrees with the recording metadata."
            )
        return
    for path in paths:
        try:
            image = nibabel.load(path, mmap=True)
        except (OSError, nibabel.filebasedimages.ImageFileError) as exc:
            raise ValueError(
                "Continuous fMRI/audio needs readable native volume metadata."
            ) from exc
        shape = tp.cast(nibabel.dataobj_images.DataobjImage, image).shape
        count = shape[0] if path.endswith(".dtseries.nii") else shape[-1]
        if count < required:
            raise ValueError(
                "Native fMRI source support disagrees with the recording metadata."
            )


def _check_audio_source(event: ns.events.etypes.Audio) -> None:
    try:
        source = soundfile.info(event.filepath)
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            "Continuous fMRI audio requires readable file-backed source metadata."
        ) from exc
    if (
        not np.isfinite([event.frequency, event.offset, event.duration]).all()
        or event.frequency <= 0
    ):
        raise ValueError("Audio source timing/rate metadata must be finite and positive.")
    required = round(event.offset * event.frequency) + round(
        event.duration * event.frequency
    )
    if (
        not np.isfinite(source.samplerate)
        or source.samplerate <= 0
        or source.frames < required
    ):
        raise ValueError(
            "Audio source sample coverage/rate disagrees with the declared event; resizing must not hide missing source samples."
        )


def _verify_fmri_audio_support(dset: ns.dataloader.SegmentDataset) -> None:
    seen = set()
    for segment in dset.segments:
        for extractor in (dset.extractors["x"], dset.extractors["y"]):
            event_type = (
                "Fmri" if isinstance(extractor, ns.extractors.FmriExtractor) else "Audio"
            )
            events: tp.Sequence[ns.events.etypes.Event] = ns.events.EventTypesHelper(
                event_type
            ).extract(segment.ns_events)
            if isinstance(extractor, ns.extractors.FmriExtractor):
                events = extractor._filter_fmri_events(
                    tp.cast(list[ns.events.etypes.Fmri], events)
                )
            elif isinstance(extractor, audio.BaseAudio):
                events = extractor._filter_events(list(events))
            for event in events:
                if not isinstance(event, (ns.events.etypes.Audio, ns.events.etypes.Fmri)):
                    raise ValueError(
                        "Continuous fMRI audio requires Audio/Fmri source events."
                    )
                key = (
                    event_type,
                    event.to_dict().get("subject"),
                    event.filepath,
                    event.start,
                    event.duration,
                    event.offset,
                )
                if key in seen:
                    continue
                seen.add(key)
                if isinstance(event, ns.events.etypes.Audio):
                    _check_audio_source(event)
                else:
                    _check_fmri_source(event)
                rate = (
                    event.frequency
                    if extractor.frequency == "native"
                    else float(extractor.frequency)
                )
                count = round(event.duration * rate)
                if event_type == "Fmri" and extractor.frequency not in (
                    "native",
                    event.frequency,
                ):
                    native_count = round(event.duration * event.frequency)
                    count = len(
                        np.arange(
                            0, native_count / event.frequency - 1 / rate, step=1 / rate
                        )
                    )
                arrays = list(extractor._get_data([event]))
                if (
                    len(arrays) != 1
                    or arrays[0].data.shape[-1] != count
                    or not np.isclose(arrays[0].frequency, rate, rtol=1e-10, atol=0)
                ):
                    raise ValueError(
                        f"{event_type} sample support disagrees with recording metadata/grid; expected {count} samples at {rate} Hz."
                    )
