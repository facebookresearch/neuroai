# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import hashlib
import typing as tp

import numpy as np
import torch

import neuralbench.transforms  # noqa: F401  # registers SleepOnsetMarker
import neuralset as ns
from neuralset.base import TimedArray
from neuralset.events import etypes
from neuralset.events.utils import extract_events


class TriggerChannel:
    """Mixin emitting, as ``(1, T)``, only the channel its trigger names, for events
    of one channel of a multichannel recording, such as an HFO.

    The recording is preprocessed and cached whole, as by the extractor it is mixed
    into.  The channel is looked up among its recording's, so ``channel_order:
    per_recording`` holds a window to the recording's own channels rather than
    every channel of the study.

    Parameters
    ----------
    channel_field : str
        Trigger field holding the name of a channel of the recording.
    """

    channel_field: str = "channel"

    def _max_channel_slots(self) -> int:  # the width models are built for
        return 1

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        out = super().extract(events, start, duration, trigger)  # type: ignore[misc]
        index = self._trigger_channel(events, start, duration, trigger)
        return out if index is None else {k: v[index : index + 1] for k, v in out.items()}

    def _trigger_channel(
        self: tp.Any, events: tp.Any, start: float, duration: float, trigger: tp.Any
    ) -> int | None:
        """Row of the channel *trigger* names, ``None`` for the recording itself."""
        if trigger is None:
            raise ValueError(
                f"{type(self).__name__} reads its channel off the trigger's "
                f"{self.channel_field!r}, so it needs a trigger"
            )
        (event,) = (
            [trigger] if isinstance(trigger, etypes.Event) else extract_events(trigger)
        )
        # ``prepare`` warms the cache with the recording itself as trigger
        if isinstance(event, (etypes.MneRaw, etypes.Spikes)):
            return None
        name = str(event._get_field_or_extra(self.channel_field))
        recordings = self._get_relevant_events(
            events, event, start=start, duration=duration
        )
        if not recordings:  # allow_missing: any row of the zero default
            return 0
        (recording,) = recordings
        ch_names = ns.extractors.channels._ch_names(next(self._get_data([recording])))
        if name not in ch_names:
            # a name another recording has would otherwise give a zero signal
            raise ValueError(
                f"{event.type} at {event.start:.3f} s on {event.timeline!r} names "
                f"channel {name!r}, absent from the {len(ch_names)} channels picked "
                f"({self.picks}) in its recording; check the study's channel naming"
            )
        return self._get_channels(ch_names)[ch_names.index(name)]


class TriggerChannelIeeg(TriggerChannel, ns.extractors.IeegExtractor):
    """``IeegExtractor`` of the one contact its trigger names (:class:`TriggerChannel`)."""


class _TriggerChannelRows:
    """Mixin keeping, of a per-channel extractor's rows, the one channel a
    :class:`TriggerChannel` emits."""

    _neuro: tp.Any

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        rows = super().extract(events, start, duration, trigger)  # type: ignore[misc]
        if not isinstance(self._neuro, TriggerChannel):
            raise ValueError(
                f"{type(self).__name__} follows a TriggerChannel, got "
                f"{type(self._neuro).__name__}; use its parent class instead"
            )
        index = self._neuro._trigger_channel(events, start, duration, trigger)
        return (
            rows if index is None else {k: v[index : index + 1] for k, v in rows.items()}
        )


class TriggerChannelPositions(_TriggerChannelRows, ns.extractors.ChannelPositions):
    """``ChannelPositions`` of the one channel a :class:`TriggerChannel` emits, as ``(1, D)``."""


class TriggerChannelTypes(_TriggerChannelRows, ns.extractors.ChannelType):
    """``ChannelType`` of the one channel a :class:`TriggerChannel` emits, as ``(1,)``."""


class TriggerChannelRegions(_TriggerChannelRows, ns.extractors.ChannelRegions):
    """``ChannelRegions`` of the one channel a :class:`TriggerChannel` emits, as
    ``(1, MAX_CODES)``."""


class TriggerChannelSpectra(_TriggerChannelRows, ns.extractors.ChannelSpectra):
    """``ChannelSpectra`` of the one channel a :class:`TriggerChannel` emits, as
    ``(1, 2, n_bins)``."""


_TRIGGER_CHANNEL_ROWS: dict[type, type] = {
    ns.extractors.ChannelPositions: TriggerChannelPositions,
    ns.extractors.ChannelType: TriggerChannelTypes,
    ns.extractors.ChannelRegions: TriggerChannelRegions,
    ns.extractors.ChannelSpectra: TriggerChannelSpectra,
}


def follow_trigger_channel(extractor: ns.extractors.BaseExtractor) -> tp.Any:
    """*extractor*'s counterpart for the one channel a :class:`TriggerChannel`
    emits, e.g. :class:`TriggerChannelTypes` for a ``ChannelType``.

    Models name per-channel features in their own config, which knows nothing
    of a task's trigger channel.
    """
    if isinstance(extractor, _TriggerChannelRows):
        return extractor
    counterpart = _TRIGGER_CHANNEL_ROWS.get(type(extractor))
    if counterpart is None:
        raise ValueError(
            f"{type(extractor).__name__} has no TriggerChannel counterpart, so "
            f"its rows would not line up with the one channel emitted; pick from "
            f"{[cls.__name__ for cls in _TRIGGER_CHANNEL_ROWS]}"
        )
    # model_dump keeps the discriminator whatever its exclude
    return counterpart(**{**extractor.model_dump(), "name": counterpart.__name__})


class PopulationSpikes(ns.extractors.SpikesExtractor):
    """``SpikesExtractor`` emitting, as ``(1, T)``, its recording's units pooled.

    For studies whose units never recur across recordings, where a per-unit
    target would span the study-wide union of units.

    Parameters
    ----------
    reduction : {"sum", "mean"}
        ``"mean"`` gives a per-unit rate, comparable across recordings holding
        different numbers of units; ``"sum"`` the total count.
    """

    reduction: tp.Literal["sum", "mean"] = "mean"

    def _get_timed_array(
        self, event: etypes.Spikes, start: float, duration: float
    ) -> TimedArray:
        timed = super()._get_timed_array(event, start, duration)
        header = next(self._get_data([event])).header
        assert header is not None
        rows = timed.data[self._get_channels(header["ch_names"].split(","))]
        pooled = rows.sum(0) if self.reduction == "sum" else rows.mean(0)
        timed.data = pooled[None].astype(np.float32)
        return timed


class SleepOnsetTargetExtractor(ns.extractors.BaseStatic):
    """Time to N2 onset of a segment, ``clip(n2_onset - segment.stop, 0, cap_s)``,
    read off its ``SleepOnsetMarker``
    (:class:`~neuralbench.transforms.AddSleepOnsetTargets`): computed from the
    segment's own bounds, it matches the window whatever the segmenter's
    ``duration`` and ``stride``.

    Parameters
    ----------
    event_types : str or tuple of str
        Type of event(s) to read the ``n2_onset`` field from.  Defaults to
        ``"SleepOnsetMarker"``.
    cap_s : float
        Maximum target value; values larger than this are clipped (matches
        the competition spec where targets are capped at 10 minutes
        pre-onset).
    """

    event_types: str | tuple[str, ...] = "SleepOnsetMarker"
    cap_s: float = 600.0

    def prepare(self, obj: tp.Any) -> None:
        pass

    def _get_timed_arrays(
        self, events: list[ns.events.Event], start: float, duration: float
    ) -> tp.Iterable[ns.base.TimedArray]:
        stop = start + duration
        for event in events:
            n2_onset = float(event._get_field_or_extra("n2_onset"))
            time_to_onset = np.clip(n2_onset - stop, 0.0, self.cap_s)
            yield ns.base.TimedArray(
                frequency=0,
                duration=event.duration,
                start=event.start,
                data=np.array([time_to_onset], dtype=np.float32),
            )


class WindowStimulusId(ns.extractors.BaseStatic):
    """Id of the moment of a continuous stimulus (``Audio``, ``Video``) a window shows.

    Windows share an id when they show the same time of the same file, e.g.
    two subjects watching one scene: the file the trigger plays, and the
    trigger's ``offset`` plus the window's delay from the trigger, rounded to
    ``decimals`` decimals of a second. Ids are hashes of
    ``"<filepath>@<seconds>s"``, stable across processes.

    With ``aggregation="first"``, the window is placed in the first continuous
    event it overlaps instead of in its trigger: windows locked to a Word start
    at a given time of the Audio, so each word token gets its own id.
    """

    event_types: str | tuple[str, ...] = ("Audio", "Video")
    aggregation: tp.Literal["trigger", "first"] = "trigger"
    decimals: int = 0

    def prepare(self, obj: tp.Any) -> None:
        pass

    def _get_timed_arrays(
        self, events: list[ns.events.Event], start: float, duration: float
    ) -> tp.Iterable[ns.base.TimedArray]:
        for event in events:
            if not isinstance(event, etypes.BaseSplittableEvent):
                raise ValueError(
                    "WindowStimulusId needs a continuous trigger (Audio, Video) to "
                    f"place a window within its file, got a {type(event).__name__} "
                    f"at {event.start:.3f} s; identify it by text or filepath instead"
                )
            time = (
                round(event.offset + start - event.start, self.decimals) + 0.0
            )  # no -0.0
            key = f"{event.filepath}@{time:.{max(self.decimals, 0)}f}s"
            digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
            yield ns.base.TimedArray(
                frequency=0,
                duration=event.duration,
                start=event.start,
                data=np.array([int.from_bytes(digest, "little", signed=True)]),
            )
