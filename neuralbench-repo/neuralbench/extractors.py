# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import hashlib
import typing as tp

import mne.baseline  # type: ignore
import numpy as np
import pydantic
import torch
from exca import MapInfra

import neuralbench.transforms  # noqa: F401  # registers SleepOnsetMarker
import neuralset as ns
from neuralset import quantize
from neuralset.base import Frequency, TimedArray
from neuralset.events import etypes
from neuralset.events.utils import extract_events


class TriggerChannelIeeg(ns.extractors.IeegExtractor):
    """``IeegExtractor`` emitting, as ``(1, T)``, only the channel its trigger names.

    For events detected on one contact of a multichannel recording, such as an
    HFO.  The recording is preprocessed and cached whole, as by the parent.
    The channel is looked up among its recording's, so ``channel_order:
    per_recording`` holds a window to the recording's own channels rather than
    every channel of the study.

    Parameters
    ----------
    channel_field : str
        Trigger field holding the name of an ``Ieeg`` channel.
    """

    channel_field: str = "channel"

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        out = super().extract(events, start, duration, trigger)
        index = self._trigger_channel(events, start, duration, trigger)
        return out if index is None else {k: v[index : index + 1] for k, v in out.items()}

    def _trigger_channel(
        self, events: tp.Any, start: float, duration: float, trigger: tp.Any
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
        if isinstance(event, etypes.MneRaw):
            return None
        name = str(event._get_field_or_extra(self.channel_field))
        recordings = self._get_relevant_events(
            events, event, start=start, duration=duration
        )
        if not recordings:  # allow_missing: any row of the zero default
            return 0
        (recording,) = recordings
        ch_names = next(self._get_data([tp.cast(etypes.MneRaw, recording)])).ch_names
        if name not in ch_names:
            # a name another recording has would otherwise give a zero signal
            raise ValueError(
                f"{event.type} at {event.start:.3f} s on {event.timeline!r} names "
                f"channel {name!r}, absent from the {len(ch_names)} channels picked "
                f"({self.picks}) in its recording; check the study's channel naming"
            )
        return self._get_channels(ch_names)[ch_names.index(name)]


class _TriggerChannelRows:
    """Mixin keeping, of a per-channel extractor's rows, the one channel
    :class:`TriggerChannelIeeg` emits."""

    _neuro: tp.Any

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        rows = super().extract(events, start, duration, trigger)  # type: ignore[misc]
        if not isinstance(self._neuro, TriggerChannelIeeg):
            raise ValueError(
                f"{type(self).__name__} follows a TriggerChannelIeeg, got "
                f"{type(self._neuro).__name__}; use its parent class instead"
            )
        index = self._neuro._trigger_channel(events, start, duration, trigger)
        return (
            rows if index is None else {k: v[index : index + 1] for k, v in rows.items()}
        )


class TriggerChannelPositions(_TriggerChannelRows, ns.extractors.ChannelPositions):
    """``ChannelPositions`` of the one channel :class:`TriggerChannelIeeg` emits, as ``(1, D)``."""


class TriggerChannelTypes(_TriggerChannelRows, ns.extractors.ChannelType):
    """``ChannelType`` of the one channel :class:`TriggerChannelIeeg` emits, as ``(1,)``."""


class TriggerChannelRegions(_TriggerChannelRows, ns.extractors.ChannelRegions):
    """``ChannelRegions`` of the one channel :class:`TriggerChannelIeeg` emits, as
    ``(1, MAX_CODES)``."""


class TriggerChannelSpectra(_TriggerChannelRows, ns.extractors.ChannelSpectra):
    """``ChannelSpectra`` of the one channel :class:`TriggerChannelIeeg` emits, as
    ``(1, 2, n_bins)``."""


_TRIGGER_CHANNEL_ROWS: dict[type, type] = {
    ns.extractors.ChannelPositions: TriggerChannelPositions,
    ns.extractors.ChannelType: TriggerChannelTypes,
    ns.extractors.ChannelRegions: TriggerChannelRegions,
    ns.extractors.ChannelSpectra: TriggerChannelSpectra,
}


def follow_trigger_channel(extractor: ns.extractors.BaseExtractor) -> tp.Any:
    """*extractor*'s counterpart for the one channel :class:`TriggerChannelIeeg`
    emits, e.g. :class:`TriggerChannelTypes` for a ``ChannelType``.

    Models name per-channel features in their own config, which knows nothing
    of a task's trigger channel.
    """
    if isinstance(extractor, _TriggerChannelRows):
        return extractor
    counterpart = _TRIGGER_CHANNEL_ROWS.get(type(extractor))
    if counterpart is None:
        raise ValueError(
            f"{type(extractor).__name__} has no TriggerChannelIeeg counterpart, so "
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


class SpectrogramMixin(ns.base.BaseModel):
    """Mixin turning an ``MneRaw`` extractor into a short-time Fourier spectrogram,
    emitted as ``(channels * frequencies, frames)``.

    Each recording is preprocessed at ``raw_frequency`` by the extractor the mixin
    precedes (e.g. ``EegSpectrogram(SpectrogramMixin, EegExtractor)``), then
    transformed once and cached as ``(channels, frequencies, frames)``, which
    windows slice.
    ``frequency`` is the frame rate: a frame is the spectrum of a Hann window
    centered on its own ``1 / frequency`` s, e.g. 0.5 s windows every 100 ms.
    Windows reaching past the recording's ends are zero-padded, and their power
    divided by the share of the taper's energy they cover.
    ``scale_factor`` and ``clamp`` act on the signal, before the transform;
    ``baseline`` on the spectrogram.

    Parameters
    ----------
    raw_frequency : "native" or float
        Sampling rate of the signal the transform runs on; it must be an integer
        multiple of ``frequency``.
    context : float
        Seconds of the recording read, and preprocessed, on each side of a part
        of it (e.g. from ``ChunkEvents``), so that the windows at the part's
        edges cover its real neighboring signal: half a window suffices.
    hop_to_window_duration_ratio : float
        Hop over window duration: ``1.0`` for disjoint windows, ``0.2`` for
        0.5 s windows every 100 ms.
    n_fft : int, optional
        FFT size, the window size by default.
    fmin, fmax : float, optional
        Inclusive limits of the frequencies kept.
    bands : list of (float, float), optional
        If set, the frequencies kept are averaged within each ``[low, high)``
        band, after ``power`` and ``log``.
    power : float
        Exponent of the FFT magnitudes: 1 for magnitude, 2 for power.
    log : bool
        If True, emit ``log(spectrum + eps)``.
    eps : float
        Floor of the log.
    """

    raw_frequency: tp.Literal["native"] | float = "native"
    context: float = pydantic.Field(0.0, ge=0)
    hop_to_window_duration_ratio: float = pydantic.Field(0.5, gt=0, le=1)
    n_fft: pydantic.PositiveInt | None = None
    fmin: float = pydantic.Field(0.0, ge=0)
    fmax: float | None = None
    bands: list[tuple[float, float]] | None = None
    power: float = pydantic.Field(2.0, gt=0)
    log: bool = True
    eps: float = pydantic.Field(1e-8, gt=0)
    # MneRaw's, so as to redeclare _get_data: same cache folder and item uids
    infra: MapInfra = MapInfra(timeout_min=120, cpus_per_task=10, version="1")

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.fmax is not None and self.fmax <= self.fmin:
            raise ValueError(f"fmax={self.fmax} must exceed fmin={self.fmin}")
        if any(low >= high for low, high in self.bands or []):
            raise ValueError(
                f"bands must be (low, high) with low < high, got {self.bands}"
            )
        if self.raw_frequency != "native":  # else checked on each recording
            self._frames(float(self.raw_frequency))

    def _frames(self, sample_rate: float) -> tuple[float, int, int]:
        """Frame rate, hop and window sizes (in samples) for a *sample_rate* signal."""
        host: tp.Any = self  # the MneRaw extractor the mixin precedes
        rate = sample_rate if host.frequency == "native" else float(host.frequency)
        hop = round(sample_rate / rate)
        if hop < 1 or not np.isclose(sample_rate / hop, rate):
            raise ValueError(
                f"frequency={rate:g} Hz is not an integer fraction of the "
                f"{sample_rate:g} Hz signal; set raw_frequency to a multiple of it"
            )
        window = max(hop, round(hop / self.hop_to_window_duration_ratio))
        if window < 3:  # np.hanning's ends are zero: no energy left below 3 samples
            raise ValueError(
                f"{window}-sample window at {sample_rate:g} Hz: a Hann window needs "
                "at least 3; raise raw_frequency or lower hop_to_window_duration_ratio"
            )
        return rate, hop, window

    def _exclude_from_cache_uid(self) -> list[str]:
        prev = super()._exclude_from_cache_uid()  # type: ignore[misc]
        return [name for name in prev if name not in ("scale_factor", "clamp")]

    @infra.apply(
        item_uid=lambda e: e._splittable_event_uid(),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: tp.Sequence[tp.Any]) -> tp.Iterator[tp.Any]:
        """``MneRaw._get_data``, reading each part once with its context."""
        host: tp.Any = self  # the MneRaw extractor the mixin precedes
        for event in events:
            ta = self._preprocess_raw(self._read_with_context(event), event)
            if host.store_dtype == "float16":
                ta.data = quantize.Float16StoredArray(ta.data)
            yield ta

    def _read_with_context(self, event: etypes.MneRaw) -> tp.Any:
        if not (self.context and event.duration):
            return event.read()
        offset = max(0.0, event.offset - self.context)
        extent = event.offset - offset + event.duration + self.context
        # read() crops to the recording
        return event.model_copy(update={"offset": offset, "duration": extent}).read()

    def _preprocess_raw(self, raw: tp.Any, event: etypes.MneRaw) -> tp.Any:
        host: tp.Any = self  # the MneRaw extractor the mixin precedes
        sr = Frequency(raw.info["sfreq"])
        n_before, n_part = 0, raw.n_times  # samples of raw before and in the part
        if self.context and event.duration:  # see _read_with_context
            n_before = sr.to_ind(event.offset) - sr.to_ind(
                max(0.0, event.offset - self.context)
            )
            n_part = min(sr.to_ind(event.duration), raw.n_times - n_before)
        context, duration = n_before / sr, n_part / sr
        # its preprocessing resamples to ``frequency``, here the frame rate
        signal = self.model_copy(update={"frequency": self.raw_frequency})
        ta = super(SpectrogramMixin, signal)._preprocess_raw(raw, event)  # type: ignore[misc]
        data = np.asarray(ta.data, dtype=np.float32)
        if host.scale_factor is not None:
            data = data * host.scale_factor
        if host.clamp is not None:
            data = np.clip(data, -host.clamp, host.clamp)
        sample_rate = float(ta.frequency)
        rate, hop, window = self._frames(sample_rate)
        n_fft = self.n_fft or window
        if n_fft < window:
            raise ValueError(f"n_fft={n_fft} is shorter than the {window}-sample window")
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        keep = (freqs >= self.fmin) & (freqs <= (self.fmax or np.inf))
        if not keep.any():
            raise ValueError(
                f"fmin={self.fmin}, fmax={self.fmax} hold no FFT frequency: bins every "
                f"{sample_rate / n_fft:g} Hz up to {sample_rate / 2:g} Hz (n_fft={n_fft})"
            )
        freqs = freqs[keep]
        masks = [(freqs >= low) & (freqs < high) for low, high in self.bands or []]
        if empty := [b for b, m in zip(self.bands or [], masks) if not m.any()]:
            raise ValueError(
                f"bands {empty} hold none of the {freqs.tolist()} Hz frequencies "
                f"of a {window}-sample window (n_fft={n_fft}) at {sample_rate:g} Hz"
            )
        n_frames = max(1, Frequency(rate).to_ind(duration))
        # frame k's window is centered on samples [k * hop, (k + 1) * hop) of the part
        first = round(context * sample_rate) - (window - hop) // 2
        pre = max(0, -first)
        post = max(0, first + (n_frames - 1) * hop + window - data.shape[-1])
        covered = np.pad(np.ones(data.shape[-1], dtype=np.float32), (pre, post))
        data = np.pad(data, [(0, 0), (pre, post)])
        frames = slice(first + pre, first + pre + n_frames * hop, hop)
        view = np.lib.stride_tricks.sliding_window_view
        taper = np.hanning(window).astype(np.float32)
        windows = view(data, window, axis=-1)[:, frames] * taper
        # share of the taper's energy on the recording, below 1 past its ends
        coverage = (view(covered, window)[frames] * taper) ** 2
        coverage = coverage.sum(-1, keepdims=True) / (taper**2).sum()
        spec = np.abs(np.fft.rfft(windows, n=n_fft, axis=-1)[..., keep]) ** self.power
        spec /= coverage ** (self.power / 2)
        if self.log:
            spec = np.log(spec + self.eps)
        if self.bands is not None:
            spec = np.stack([spec[..., m].mean(-1) for m in masks], axis=-1)
        ta.header["spectrogram"] = {
            "frequencies": freqs.astype(np.float32),  # of the FFT, before bands
            "window_size": window,
            "hop_size": hop,
            "n_fft": n_fft,
        }
        return type(ta)(
            data=np.moveaxis(spec, -1, 1).astype(np.float32),
            frequency=rate,
            start=ta.start + context,
            header=ta.header,
        )

    def _get_timed_array(
        self, event: etypes.MneRaw, start: float, duration: float
    ) -> TimedArray:
        """``MneRaw._get_timed_array`` on the cached ``(channels, frequencies,
        frames)``, flattened channel-major to ``(channels * frequencies, frames)``."""
        host: tp.Any = self  # the MneRaw extractor the mixin precedes
        start += host.offset
        window_start, window_stop = start, start + duration
        if host.baseline is not None:
            window_start = min(window_start, start + host.baseline[0])
            window_stop = max(window_stop, start + host.baseline[1])
        ta = next(host._get_data([event]))
        ch_names = ta.ch_names
        tdata = ta.copy(start=event.start).overlap(
            start=window_start, duration=window_stop - window_start
        )
        tdata.data = np.asarray(tdata.data)
        if host.baseline is not None:
            low, high = host.baseline
            base = tdata._overlap_slice(start + low, high - low)
            if base is not None and base[2] is not None:
                sl = base[2]
                tdata.data = mne.baseline.rescale(
                    tdata.data,
                    np.arange(tdata.data.shape[-1], dtype=float),
                    (sl.start, sl.stop - 1),
                    mode=host.baseline_mode,
                    verbose=False,
                )
        tdata = tdata.overlap(start=start, duration=duration)
        timed_out = host._slot_channels(tdata, ch_names)
        timed_out.start -= host.offset
        # explicit rows: a window past the part leaves it no frames to infer them from
        channels, frequencies, frames = timed_out.data.shape
        timed_out.data = timed_out.data.reshape(channels * frequencies, frames)
        return timed_out


class EegSpectrogram(SpectrogramMixin, ns.extractors.EegExtractor):
    """``EegExtractor`` emitting a spectrogram, see :class:`SpectrogramMixin`."""


class MegSpectrogram(SpectrogramMixin, ns.extractors.MegExtractor):
    """``MegExtractor`` emitting a spectrogram, see :class:`SpectrogramMixin`."""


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
