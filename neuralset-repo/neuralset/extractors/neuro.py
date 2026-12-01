# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import functools
import hashlib
import inspect
import logging
import os
import secrets
import socket
import time
import typing as tp
import warnings
from collections import defaultdict
from difflib import get_close_matches
from itertools import compress
from pathlib import Path

import mne
import mne.baseline  # type: ignore
import numpy as np
import pandas as pd
import pydantic
import sklearn.preprocessing
import torch
from exca import MapInfra
from exca.cachedict import DumpContext
from exca.helpers import DiscriminatedModel
from mne._fiff.pick import _VALID_CHANNEL_TYPES  # type: ignore
from mne.annotations import _annotations_starts_stops  # type: ignore
from tqdm import tqdm

import neuralset as ns
from neuralset import base, quantize, utils
from neuralset.base import TimedArray
from neuralset.events import etypes, eventquery

from .base import BaseExtractor, BaseStatic

logger = logging.getLogger(__name__)
DataframeOrEventsOrSegments = (
    pd.DataFrame | tp.Sequence[etypes.Event] | tp.Sequence[ns.segments.Segment]
)
BaselineMode = tp.Literal["mean", "ratio", "logratio", "percent", "zscore", "zlogratio"]

FSAVERAGE_SIZES = {
    "fsaverage3": 642,
    "fsaverage4": 2562,
    "fsaverage5": 10242,
    "fsaverage6": 40962,
    "fsaverage7": 163842,
}
HCP_CIFTI_91K_SIZE = 91282


def _overlap(
    start1: float,
    duration1: float,
    start2: float,
    duration2: float,
) -> tuple[float, float]:
    """
    Computes the overlap times between two windows
    """
    starts = (start1, start2)
    stops = tuple(s + d for s, d in zip(starts, (duration1, duration2)))
    start = max(starts)
    stop = min(stops)
    return start, max(0, stop - start)


@functools.cache
def _fir_n_samples(sfreq: float, l_freq: float | None, h_freq: float | None) -> int:
    """Length of the FIR design MNE builds."""
    return len(mne.filter.create_filter(None, sfreq, l_freq, h_freq, verbose=False))


def _scaler_header(scaler: tp.Any) -> dict[str, np.ndarray | None]:
    """Fitted per-channel stats, such that ``x = x_scaled * scale + center``."""
    if scaler is None:
        return {"scaler_center": None, "scaler_scale": None}
    center = scaler.center_ if hasattr(scaler, "center_") else scaler.mean_
    return {
        "scaler_center": np.asarray(center, dtype=np.float32),
        "scaler_scale": np.asarray(scaler.scale_, dtype=np.float32),
    }


@DumpContext.register
class MneTimedArray(TimedArray):
    """TimedArray subclass for MNE data with convenience accessors for channel info.

    Replaces MneRawFif: avoids 1-3s FIF open overhead per recording (seek/decompress).
    """

    header: dict[str, tp.Any]  # always set by from_native / __load_from_info__

    @classmethod
    def from_native(cls, raw: mne.io.Raw, start: float | None = None) -> "MneTimedArray":
        """Build from an mne.io.Raw, extracting channel header.

        Parameters
        ----------
        raw: mne.io.Raw
        start: optional float
            Timeline start. Defaults to ``raw.first_samp / sfreq``.
        """
        data = raw.get_data().astype(np.float32)
        if any("," in name for name in raw.ch_names):
            raise ValueError("Channel names must not contain commas")
        ch_locs = np.array([ch["loc"] for ch in raw.info["chs"]])
        dev_head_t = raw.info["dev_head_t"]
        header: dict[str, tp.Any] = {
            # comma-sep: 0.18ms init vs 0.73ms for JSON list
            "ch_names": ",".join(raw.ch_names),
            "ch_types": ",".join(raw.get_channel_types()),
            # e.g. tells OPM magnetometers apart, which MNE topomaps rely on
            "ch_coil_types": ",".join(
                str(int(ch["coil_type"])) for ch in raw.info["chs"]
            ),
            "ch_locs": ch_locs,
            # stored even when None, to tell apart caches written before this key
            "dev_head_t": None if dev_head_t is None else np.array(dev_head_t["trans"]),
            "highpass": raw.info["highpass"],
            "lowpass": raw.info["lowpass"],
        }
        if start is None:
            start = float(raw.first_samp / raw.info["sfreq"])
        return cls(
            data=data,
            frequency=raw.info["sfreq"],
            start=start,
            header=header,
        )

    @property
    def ch_names(self) -> list[str]:
        # 0.31ms vs 5.41ms via to_info().ch_names (mne.create_info is ~3.3ms/call)
        return self.header["ch_names"].split(",")

    @property
    def ch_types(self) -> list[str]:
        return self.header["ch_types"].split(",")

    def to_info(self) -> mne.Info:
        """Reconstruct an ``mne.Info`` from the stored header.

        Includes ch_names, ch_types, coil types, sfreq, channel locations,
        ``dev_head_t`` and highpass/lowpass. Rich fields (bads, projs, filter
        history, …) are not preserved. Caches written before coil types were
        stored keep ``mne.create_info``'s default coil per channel type.
        """
        info = mne.create_info(
            self.ch_names, sfreq=float(self.frequency), ch_types=self.ch_types
        )
        ch_locs: np.ndarray = self.header["ch_locs"]
        coil_types = self.header.get("ch_coil_types")
        coils = coil_types.split(",") if coil_types else None
        for i, ch in enumerate(info["chs"]):
            ch["loc"][:] = ch_locs[i]
            if coils is not None:
                ch["coil_type"] = int(coils[i])
        with info._unlock():
            info["highpass"] = self.header["highpass"]
            info["lowpass"] = self.header["lowpass"]
        dev_head_t = self.header.get("dev_head_t")
        if dev_head_t is not None:
            info["dev_head_t"] = mne.transforms.Transform(
                "meg", "head", np.array(dev_head_t, dtype=np.float64)
            )
        return info

    def to_native(self) -> mne.io.RawArray:
        """Reconstruct a minimal ``mne.io.RawArray`` from the stored data and header."""
        first_samp = int(round(self.start * float(self.frequency)))
        return mne.io.RawArray(
            self.data, self.to_info(), first_samp=first_samp, verbose=False
        )


@DumpContext.register
class FmriTimedArray(TimedArray):
    """TimedArray subclass for fMRI with spatial metadata for plotting.

    Header always contains ``space`` (output coordinate system, e.g.
    ``"fsaverage5"`` after surface projection, or the event's original
    space when unprojected) and ``preproc``.

    Optional extra key: ``affine`` (4×4 ndarray) — present only for
    unprojected volumetric data, enables ``to_native()``.
    """

    header: dict[str, tp.Any]  # narrow down typing (not optional)

    def to_native(self, time_index: int | None = None) -> tp.Any:
        """Reconstruct the NIfTI image as read. Unprojected volumetric data only."""
        affine = self.header.get("affine")
        if affine is None:
            raise ValueError(
                f"No affine in header={self.header}"
                " — data was projected or is surface input"
            )
        import nibabel

        data = np.asarray(self.data)
        if time_index is not None:
            data = data[..., time_index]
        return nibabel.Nifti1Image(data, affine)


class BaseReference(DiscriminatedModel, discriminator_key="name"):
    """Base class for MNE referencing schemes.

    Subclasses must implement :meth:`apply`.
    """

    def apply(self, raw: mne.io.Raw) -> mne.io.Raw:
        raise NotImplementedError


class BipolarReference(BaseReference):
    """Bipolar reference via explicit or auto-derived anode/cathode pairs.

    If ``anodes`` and ``cathodes`` are provided, they are used directly via
    ``mne.set_bipolar_reference``. If omitted, pairs are auto-derived from
    adjacent contacts on the same probe — only valid when every picked channel
    is sEEG. Cross-probe pairs are skipped; if a neighboring contact is missing
    the next available one is used.

    Parameters
    ----------
    anodes : list of str, optional
        Anode channel names. Must be provided together with ``cathodes``.
    cathodes : list of str, optional
        Cathode channel names. Must be the same length as ``anodes``.
    ch_types : tuple of str, optional
        Channel types to auto-derive pairs from, leaving other channels
        untouched, e.g. ``("seeg",)`` on a raw mixing sEEG and ECoG; a raw
        without these types is left unchanged. Defaults to every channel.
        Not allowed with explicit anodes/cathodes.

    Notes
    -----
    Auto-derivation (no anodes/cathodes) can only be applied to sEEG channels
    and nothing else: pairs are derived from every channel of ``ch_types``, so
    mixed types (e.g. sEEG + ECoG) would pair across them whenever the
    names share a nonnumeric prefix. It expects that ``raw.ch_names`` are
    ordered by probe with ascending contact numbers, and that each name
    consists of the probe label followed by the contact position, e.g.::

        ['OF1', 'OF2', ..., 'OF14', 'H1', 'H2', ..., 'H15', ...]

    If the neighboring contact is missing (e.g. rejected before referencing),
    the next available contact on the same probe is used instead.
    """

    anodes: list[str] | None = None
    cathodes: list[str] | None = None
    ch_types: tuple[str, ...] | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        if (self.anodes is None) != (self.cathodes is None):
            raise ValueError("anodes and cathodes must both be provided or both be None")
        if self.anodes is not None and self.ch_types is not None:
            raise ValueError(
                "ch_types only applies to auto-derived pairs, not explicit anodes"
            )
        if self.anodes is not None and len(self.anodes) != len(self.cathodes):  # type: ignore[arg-type]
            raise ValueError(
                f"anodes and cathodes must have equal length, "
                f"got {len(self.anodes)} and {len(self.cathodes)}"  # type: ignore[arg-type]
            )

    def apply(self, raw: mne.io.Raw) -> mne.io.Raw:
        if self.anodes is not None:
            return mne.set_bipolar_reference(
                raw, self.anodes, self.cathodes, verbose="WARNING"
            )

        types = dict(zip(raw.ch_names, raw.get_channel_types()))
        reference_ch = [
            ch for ch, t in types.items() if self.ch_types is None or t in self.ch_types
        ]
        if self.ch_types is not None and not reference_ch:
            return raw
        present_types = {types[ch] for ch in reference_ch}
        if present_types != {"seeg"}:
            raise ValueError(
                "BipolarReference with no anodes/cathodes requires seeg-only channels, "
                f"got {sorted(present_types)}; adjacent-contact pairs are derived from "
                "every channel of ch_types, so mixing types would pair across them. Set "
                "ch_types=('seeg',), or provide explicit anodes and cathodes."
            )
        logger.info("Applying bipolar reference")
        logger.warning(
            "Assumes raw.ch_names are ordered by probe, with ascending order for each probe, "
            "and the names consists of the probe name followed by the probe position."
        )
        logger.warning(
            "WATCH-OUT: Taking the closest electrode on the probe... If the neighboring "
            "electrode is missing (e.g., rejected before applying the reference) then the "
            "next electrode will be used as the reference."
        )
        anodes = reference_ch[0:-1]
        cathodes = reference_ch[1:]
        to_del = []
        # allow constructions that are on the same probe
        #  (e.g., HA 5-HA 6 or HA 5-HA 7 if contact HA 6 is turned off)
        # don't allow constructions across probes
        #  (e.g., HA 5 with FA 6, or RT2c 2 with RT1c 1)
        for i, (a, c) in enumerate(zip(anodes, cathodes)):
            if a.rstrip("0123456789") != c.rstrip("0123456789"):
                to_del.append(i)
        for idx in to_del[::-1]:
            del anodes[idx]
            del cathodes[idx]
        if not anodes:
            raise ValueError(
                f"No same-probe adjacent contact pairs found in {reference_ch}; "
                "provide explicit anodes and cathodes."
            )
        return mne.set_bipolar_reference(raw, anodes, cathodes, verbose="WARNING")


class CommonAverageReference(BaseReference):
    """Common-average reference, computed independently per channel type.

    Each CAR-eligible channel type present in the raw (``eeg``, ``ecog``,
    ``seeg``, ``dbs``) is referenced to its own average via
    ``mne.set_eeg_reference``. Not supported on ``MegExtractor``,
    ``EmgExtractor``, or ``FnirsExtractor``.

    Parameters
    ----------
    ch_types : tuple of str, optional
        CAR-eligible channel types to reference, leaving other channels
        untouched, e.g. ``("ecog",)``; a raw without these types is left
        unchanged. Defaults to every eligible type.
    """

    _CAR_ELIGIBLE: tp.ClassVar[tuple[str, ...]] = ("eeg", "ecog", "seeg", "dbs")
    ch_types: tuple[str, ...] | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        if self.ch_types is not None and not set(self.ch_types) <= set(
            self._CAR_ELIGIBLE
        ):
            raise ValueError(
                "CommonAverageReference ch_types must be among "
                f"{list(self._CAR_ELIGIBLE)}, got {self.ch_types}"
            )

    def apply(self, raw: mne.io.Raw) -> mne.io.Raw:
        present_types = set(raw.get_channel_types())
        candidates = self.ch_types or self._CAR_ELIGIBLE
        eligible = [t for t in candidates if t in present_types]
        if self.ch_types is not None and not eligible:
            return raw
        if not eligible:
            raise ValueError(
                f"CommonAverageReference requires at least one of {list(candidates)}, "
                f"got {sorted(present_types)}."
            )
        logger.info("Applying CAR reference per channel type: %s", eligible)
        # Per-type loop, not ch_type=eligible: list ch_type with projection=False
        # applies a union average (https://github.com/mne-tools/mne-python/issues/13913).
        for ch_type in eligible:
            raw, _ = mne.set_eeg_reference(
                raw,
                ref_channels="average",
                ch_type=ch_type,
                projection=False,
                copy=False,
                verbose="WARNING",
            )
        return raw


Reference = (
    BipolarReference
    | CommonAverageReference
    | list[BipolarReference | CommonAverageReference]
    | None
)


class MneRaw(BaseExtractor):
    """
    Feature extractor for raw MNE data files.

    This class handles loading, preprocessing, and caching of continuous MNE
    raw recordings. Extractor preparation and caching are executed with extractor.prepare()

    The steps of preprocessing, if specified, are ordered as follows:
    1. Channel selection
    2. Drop bad channels
    3. Applying projectors
    4. Referencing (Bipolar, Car, None)
    5. Notch filtering
    6. Band-pass filtering
    7. Hilbert transform
    8. Resampling
    9. Scaling
    10. Baseline correction (applied on segments)
    11. Clamp (applied on segments)

    Parameters
    ----------
    baseline : tuple of float, optional
        If provided as a tuple ``(start, end)``, defines the start and end
        times (in seconds) relative to the **beginning of the analysis window**
        — note this differs from MNE's convention, which defines baseline
        relative to the epoch onset. Used for baseline correction.
    baseline_mode : {"mean", "ratio", "logratio", "percent", "zscore", "zlogratio"}, default="mean"
        Baseline correction mode passed to ``mne.baseline.rescale`` when
        ``baseline`` is provided. ``"mean"`` preserves the historical behavior
        and is appropriate for signed EEG/MEG. ``"ratio"`` and ``"logratio"``
        are commonly used for non-negative power or amplitude envelopes, such
        as iEEG high-gamma with ``apply_hilbert=True``.
    picks : str or tuple of str
        Channels to pick from the raw data. Can be channel types (e.g. `'meg'`,
        `'eeg'`), channel names (e.g. `'MEG 0111'`), `"all"` for all channels,
        or `"data"` for data channels. Regular expressions are supported for
        selecting channel names automatically (e.g. `'MEG ...1'`).
    frequency : "native" or float, default="native"
        Target sampling frequency. If `"native"`, uses the frequency of the
        input recording.
    offset : float, default=0.0
        Time offset (in seconds) to apply to the event (typically for aligning with the response)
    apply_proj : bool, default=False
        Whether to apply projectors stored in the MNE raw object. They are defined on the
        sensor signals, so they are applied right after channel selection, before any
        referencing, filtering or scaling.
    filter : tuple of (float or None, float or None), optional
        Band-pass filter limits as ``(l_freq, h_freq)``. If None, no band-pass
        filtering is applied.
    on_filter_too_long : {"raise", "drop"}, default="raise"
        What to do when the highpass and/or lowpass of ``filter`` needs an FIR
        design longer than the recording (its longest segment between ``EDGE`` /
        ``BAD_ACQ_SKIP`` annotations), so the output would be dominated by edge
        artifacts: ``"raise"`` raises a ``ValueError``; ``"drop"`` warns and
        skips only the offending cutoff(s), applying the other one.
    apply_hilbert : bool, default=False
        If True, applies the Hilbert transform to extract the signal envelope.
    notch_filter : float or list of float, optional
        Frequencies (in Hz) to apply a notch filter at. For a single frequency (as
        float) or a list of frequencies (as list of float), all harmonics of specified
        frequencies up to 300 Hz will be filtered out.
    drop_bads : bool, default=False
        Whether to drop channels marked as bad in the MNE info structure.
    mne_cpus : int, default=-1
        Number of CPUs to use for multiprocessing in MNE operations.
    scaler : {"RobustScaler", "StandardScaler"}, optional
        Optional scaling strategy to normalize channel data using scikit-learn
        scalers. The fitted stats are cached in the header as ``scaler_center``
        and ``scaler_scale`` (``x = x_cached * scale + center``; exact only
        without ``apply_proj``, and before post-load steps like ``scale_factor``).
    store_dtype : {"float32", "float16"}, default="float32"
        Cache dtype. Reads always return float32.
    scale_factor : float, optional
        Optional multiplicative factor applied to the data after scaling, but before clamping. E.g,
        can be used to convert from V to mV or uV.
    clamp : float, optional
        Maximum absolute value for clamping the data after preprocessing.
    fill_non_finite : float or None, optional
        If a float, any non-finite values (NaN / +inf / -inf) found after
        preprocessing are replaced with this value and a warning is logged.
        If None (the default), no replacement is performed.
    reference : BaseReference | list of BaseReference | None, default=None
        Optional referencing scheme applied after channel selection and bad
        channel dropping. Use ``BipolarReference(anodes=[...], cathodes=[...])``
        for explicit bipolar referencing, ``BipolarReference()`` for auto-derived
        adjacent-contact bipolar pairs (sEEG-only picks), or
        ``CommonAverageReference()`` for common-average referencing.
        ``CommonAverageReference`` is not supported on ``MegExtractor``,
        ``EmgExtractor``, or ``FnirsExtractor``.
        A list is applied in order, e.g. bipolar sEEG and CAR ECoG::

            [
                BipolarReference(ch_types=("seeg",)),
                CommonAverageReference(ch_types=("ecog",)),
            ]

        Each entry must set ``ch_types``, without overlap across entries.
    channel_order: ["unique", "original"]
        `if self.channel_order=="original"`
        Assigns channel indices for each raw file (doesn't match channel names across files).
        Allows use of a subject layer of fixed dimension across subjects.
        Prevents building a too large channel dimension when many subjects.

        `else`: is default behavior (unique)
        channels are numbered based on unique names across all subjects.
    allow_maxshield : bool, default=False
        If True, allow processing of Elekta/MEGIN MEG data recorded with
        Internal Active Shielding (MaxShield). Such recordings contain
        compensation signals that should normally be removed via SSS/tSSS
        (MaxFilter) before analysis. Does not affect the cache uid.

    """

    event_types: tp.Literal["Meg", "Eeg", "Ecg", "Emg", "Fnirs", "Ieeg"] = "Meg"

    frequency: tp.Literal["native"] | float = "native"
    offset: float = 0.0
    baseline: tuple[float, float] | None = None
    baseline_mode: BaselineMode = "mean"
    picks: str | tuple[str, ...] = pydantic.Field(("data",), min_length=1)
    apply_proj: bool = False
    filter: tuple[float | None, float | None] | None = None
    on_filter_too_long: tp.Literal["raise", "drop"] = "raise"
    apply_hilbert: bool = False
    notch_filter: float | list[float] | None = None
    drop_bads: bool = False
    mne_cpus: int = -1
    infra: MapInfra = MapInfra(
        timeout_min=120,
        cpus_per_task=10,
        version="1",
    )
    scaler: None | tp.Literal["RobustScaler", "StandardScaler"] = None
    store_dtype: tp.Literal["float32", "float16"] = "float32"
    scale_factor: float | None = None
    clamp: float | None = None
    fill_non_finite: float | None = None
    reference: Reference = None
    channel_order: tp.Literal["unique", "original"] = "unique"
    allow_maxshield: bool = False

    _channels: dict[str, int] = {}

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        prev = super()._exclude_from_cls_uid()
        return prev + ["mne_cpus", "allow_maxshield"]

    def _exclude_from_cache_uid(self) -> list[str]:
        prev = super()._exclude_from_cache_uid()
        return prev + [
            "baseline",
            "baseline_mode",
            "offset",
            "scale_factor",
            "clamp",
            "channel_order",
        ]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # check baseline
        if self.baseline is not None:
            issue = len(self.baseline) != 2
            issue |= not all(isinstance(b, float) for b in self.baseline)
            issue |= self.baseline[1] <= self.baseline[0]
            if issue:
                msg = f"baseline must be None or 2 floats, got {self.baseline}"
                raise ValueError(msg)
        if isinstance(self.reference, list):
            seen: set[str] = set()
            for ref in self.reference:
                if ref.ch_types is None:
                    raise ValueError(
                        f"Each reference in a list must set ch_types, got {ref!r}"
                    )
                if overlap := seen & set(ref.ch_types):
                    raise ValueError(
                        f"Reference list ch_types overlap on {sorted(overlap)}"
                    )
                seen |= set(ref.ch_types)

    def _references(self) -> list[BipolarReference | CommonAverageReference]:
        if self.reference is None:
            return []
        return self.reference if isinstance(self.reference, list) else [self.reference]

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        """Specify how to load and preprocess the event.
        Can be overridden by user.
        """
        events: list[etypes.MneRaw]
        events = self._event_types_helper.extract(obj)  # type: ignore
        for ta in self._get_data(events):
            self._update_channels(ta.ch_names)
        if events:
            self(events[0], start=events[0].start, duration=0.001, trigger=events[0])

    @staticmethod
    def _pick_channels(
        raw: mne.io.Raw, picks_or_regexp: str | tuple[str, ...]
    ) -> mne.io.Raw:
        if isinstance(picks_or_regexp, str) and picks_or_regexp not in [
            "all",
            "data",
            "meg",
            "ref_meg",
        ] + list(_VALID_CHANNEL_TYPES):
            sel = mne.pick_channels_regexp(raw.ch_names, picks_or_regexp)
            picks = [raw.ch_names[i] for i in sel]
        else:
            picks = picks_or_regexp  # type: ignore
        return raw.pick(picks, verbose=False)

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        if raw.info.get("maxshield", False) and not self.allow_maxshield:
            raise ValueError(
                f"Data for {event!r} was recorded with Elekta MaxShield "
                "(Internal Active Shielding). These recordings contain "
                "compensation signals that corrupt brain data unless removed "
                "by SSS/tSSS (MaxFilter). Set apply_sss='maxshield' on "
                "MegExtractor to remove them, or allow_maxshield=True to proceed "
                "anyway."
            )
        raw = self._pick_channels(raw, self.picks)

        if self.drop_bads:
            raw.load_data()
            raw = raw.drop_channels(raw.info["bads"])

        if self.apply_proj:
            raw.load_data()
            raw.apply_proj()

        for ref in self._references():
            raw.load_data()
            raw = ref.apply(raw)

        if self.notch_filter is not None:
            raw.load_data()
            raw = self._notch_filter(raw, self.notch_filter, self.mne_cpus)

        if self.filter is not None:
            raw.load_data()
            raw = self._band_filter(raw, self.filter, event)

        if self.apply_hilbert:
            raw.load_data()
            raw = raw.apply_hilbert(picks="all", envelope=True)

        if self.frequency not in ("native", event.frequency):
            raw.load_data()
            raw = raw.resample(float(self.frequency), n_jobs=self.mne_cpus, verbose=False)

        scaler = None
        if self.scaler is not None:
            raw.load_data()
            scaler = getattr(sklearn.preprocessing, self.scaler)()
            raw._data = scaler.fit_transform(raw._data.T).T

        if self.fill_non_finite is not None:
            raw.load_data()
            if not np.all(np.isfinite(raw._data)):
                n_nonfinite = np.count_nonzero(~np.isfinite(raw._data))
                val = self.fill_non_finite
                logger.warning(
                    "Non-finite values (NaN/inf) detected in %s data for "
                    "event %s (%d values). Replacing with %s before caching.",
                    self.event_types,
                    event,
                    n_nonfinite,
                    val,
                )
                raw._data = np.nan_to_num(raw._data, nan=val, posinf=val, neginf=val)

        ta = MneTimedArray.from_native(raw)
        ta.header.update(_scaler_header(scaler))
        return ta

    @infra.apply(
        item_uid=lambda e: e._splittable_event_uid(),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: tp.Sequence[etypes.MneRaw]) -> tp.Iterator[MneTimedArray]:
        for event in events:
            ta = self._preprocess_raw(event.read(), event)
            # not in _preprocess_raw, which subclasses override without super()
            if self.store_dtype == "float16":
                ta.data = quantize.Float16StoredArray(ta.data)  # type: ignore[assignment]
            yield ta

    def _get_timed_arrays(
        self, events: list[etypes.MneRaw], start: float, duration: float
    ) -> tp.Iterable[TimedArray]:
        for event in events:
            yield self._get_timed_array(event, start, duration)

    def _get_timed_array(
        self, event: etypes.MneRaw, start: float, duration: float
    ) -> TimedArray:
        start += self.offset

        # Extend window in case of disjoint baseline
        window_start, window_stop = start, start + duration
        if self.baseline is not None:
            if self.baseline[0] >= self.baseline[1]:
                msg = f"unexpected baseline:{self.baseline}"
                raise RuntimeError(msg)
            window_start = min(window_start, start + self.baseline[0])
            window_stop = max(window_stop, start + self.baseline[1])

        ta = next(self._get_data([event]))
        freq = ta.frequency
        ch_names = ta.ch_names

        ta = ta.copy(start=event.start)
        tdata = ta.overlap(start=window_start, duration=window_stop - window_start)
        # exca caches return ContiguousMemmap which needs
        # materializing to operate upon:
        tdata.data = np.asarray(tdata.data)
        if self.scale_factor is not None:
            tdata.data = tdata.data * self.scale_factor

        if self.baseline is not None:
            baseline_duration = self.baseline[1] - self.baseline[0]
            base = tdata._overlap_slice(start + self.baseline[0], baseline_duration)
            if base is not None and base[2] is not None:
                sl = base[2]
                # sample-index times make MNE's inclusive mask match the overlap slice
                tdata.data = mne.baseline.rescale(
                    tdata.data,
                    np.arange(tdata.data.shape[-1], dtype=float),
                    (sl.start, sl.stop - 1),
                    mode=self.baseline_mode,
                    verbose=False,
                )
        tdata = tdata.overlap(start=start, duration=duration)

        # initialize output
        channel_idx = self._get_channels(ch_names)
        timed_out = TimedArray(frequency=freq, start=start, duration=duration)
        out_shape = (max(self._channels.values()) + 1, timed_out.data.shape[-1])
        out = np.zeros(out_shape, dtype=np.float32)
        if tdata.start == start and tdata.duration == duration:
            timed_out = tdata  # bypass copy for efficiency
        else:
            timed_out += tdata
        if self.clamp is not None:
            timed_out.data = np.clip(timed_out.data, a_min=-self.clamp, a_max=self.clamp)
        out[channel_idx, :] = timed_out.data
        timed_out.start -= self.offset
        timed_out.data = out
        return timed_out

    def _update_channels(self, ch_names: list[str]) -> None:
        """
        Update the indices assigned to channels based on unique indices across the dataset
        or based on original (per raw file) channel order.

        Example::

            `self.channel_order == "original"`

            Stack based on original channel order only:
            subject1: [a, b, c,]; subject2: [a, d, e]
            self._channel: {a: 0, b: 1, c: 2}
            self._channel: {a: 0, b: 1, c: 2, d: 1, e: 2}
            Allows use of a subject layer of fixed dimension across subjects
            Prevents building a too large channel dimension when many subjects

        Example::

            `self.channel_order = "unique"` (default behavior)

            Unique channel stacking: we loop across all mne channels.
            If this channel is not known, we create a new dimension for it:
            dimension = len(self._channels)
            subject1: [a, b, c,]; subject2: [a, d, e]
            self._channel: {a: 0, b: 1, c: 2}
            self._channel: {a: 0, b: 1, c: 2, d: 3, e: 4}
        """
        match self.channel_order:
            case "original":
                for i, ch in enumerate(ch_names):
                    self._channels[ch] = i

            case "unique":
                for ch in ch_names:
                    if ch not in self._channels:
                        self._channels[ch] = len(self._channels)

    def _get_channels(self, ch_names: list[str]) -> list[int]:
        if not self._channels:
            self._update_channels(ch_names)
        try:
            channel_idx = [self._channels[ch] for ch in ch_names]
        except KeyError as e:
            msg = f"Channel {e} not found in the channel mapping, likely because "
            msg += "this dataset contains recordings with different sets of channel "
            msg += "names. Try calling self.prepare on the whole events dataframe."
            raise KeyError(msg) from e
        return channel_idx

    @staticmethod
    def _notch_filter(
        raw: mne.io.Raw, notch_filter: float | list[float], mne_cpus: int
    ) -> mne.io.Raw:
        notch_filter = [notch_filter] if isinstance(notch_filter, float) else notch_filter
        notch_freqs: list[float] = []
        for freq in notch_filter:
            notch_freqs.extend(
                np.arange(freq, min(raw.info["sfreq"] / 2, 301), freq).tolist()  # type: ignore
            )

        if len(notch_freqs) == 0:
            logger.info("Not applying notch filter as no valid frequencies were found.")
        else:
            logger.info("Applying notch filter with notch_freqs=%s", sorted(notch_freqs))
            raw = raw.notch_filter(
                notch_freqs,
                picks="all",  # see the picks note in _band_filter
                phase="zero",
                filter_length="auto",
                n_jobs=mne_cpus,
            )
        return raw

    def _band_filter(
        self,
        raw: mne.io.Raw,
        freqs: tuple[float | None, float | None],
        event: etypes.MneRaw,
    ) -> mne.io.Raw:
        l_freq, h_freq = freqs
        sfreq = raw.info["sfreq"]
        # Ignore lowpass filter if cutoff is higher than Nyquist frequency
        if h_freq is not None and h_freq >= sfreq / 2:
            logger.warning(
                "Lowpass filter cutoff frequency is higher than or equal to the Nyquist frequency. "
                "Setting it to None."
            )
            h_freq = None
        # raw.filter filters each span between these annotations separately
        skip_by_annotation = ("edge", "bad_acq_skip")
        onsets, ends = _annotations_starts_stops(raw, skip_by_annotation, invert=True)
        n_times = (ends - onsets).max(initial=0)
        # bandpass FIR length is the max of the two one-sided lengths
        n_fir = {
            "highpass": _fir_n_samples(sfreq, l_freq, None),
            "lowpass": _fir_n_samples(sfreq, None, h_freq),
        }
        too_long = {side: n for side, n in n_fir.items() if n > n_times}
        if too_long:
            culprits = ", ".join(
                f"{side} ({n / sfreq:.1f} s FIR)" for side, n in too_long.items()
            )
            if self.on_filter_too_long == "raise":
                raise ValueError(
                    f"filter=({l_freq}, {h_freq}): {culprits} longer than the "
                    f"{n_times / sfreq:.1f} s longest contiguous segment of "
                    f"{event!r}; the result would be dominated by edge artifacts. "
                    f"Move the highpass cutoff away from 0 or the lowpass cutoff "
                    f"away from Nyquist, or set on_filter_too_long='drop' to skip "
                    f"them."
                )
            logger.warning(
                "Dropping %s of filter=(%s, %s) for %r: longer than the %.1f s "
                "longest contiguous segment.",
                culprits,
                l_freq,
                h_freq,
                event,
                n_times / sfreq,
            )
            if "highpass" in too_long:
                l_freq = None
            if "lowpass" in too_long:
                h_freq = None
        if l_freq is None and h_freq is None:
            return raw
        # picks="all": _pick_channels already narrowed to self.picks, and MNE's
        # default would re-narrow to "data", skipping ecg/eog/emg/misc picks
        return raw.filter(
            l_freq,
            h_freq,
            picks="all",
            skip_by_annotation=skip_by_annotation,
            n_jobs=self.mne_cpus,
            verbose=False,
        )


class Whitening(base.BaseModel):
    """Spatial (ZCA) whitening of each recording: channels become uncorrelated with
    unit variance, each staying tied to its sensor.

    Parameters
    ----------
    shrinkage : float, default=1e-3
        Shrinkage of the covariance towards its mean variance, in (0, 1]: it bounds
        the amplification of the weakest spatial patterns (smaller is stronger).
    duration : "all" or float, default="all"
        Part of the recording on which the covariance is computed: all of it, or
        its first seconds (e.g. a calibration period).
    """

    shrinkage: float = pydantic.Field(1e-3, gt=0, le=1)
    duration: tp.Literal["all"] | pydantic.PositiveFloat = "all"


class MegExtractor(MneRaw):
    """
    MEG feature extractor.

    Parameters
    ----------
    picks: default = ("meg",)
        pick "meg" channels by default. On systems whose files carry
        gradient-compensation information (CTF, but not Elekta or KIT), MNE
        resolves ``"meg"`` to the reference channels as well: 300 rather than
        272 on a CTF-275. Those sit away from the head and measure the room,
        so pass ``("mag", "grad")`` to get head sensors only on every system.
    apply_sss : bool or "maxshield", default=False
        Detect bad channels and apply Maxwell filtering (SSS) before any other
        preprocessing, on Elekta/MEGIN recordings only: on all of them (True),
        or only on those made with Internal Active Shielding (MaxShield), which
        require it ("maxshield"). Recordings from other systems, or already
        Maxwell-filtered, are left untouched.
        Fine-calibration and cross-talk files are taken from the BIDS
        ``acq-calibration`` / ``acq-crosstalk`` siblings of the raw file when
        present.
    compensation_grade : int, optional
        Gradient compensation grade applied before channel selection, on
        recordings carrying compensation information (CTF); ignored on other
        systems. It needs the reference channels, which ``("mag", "grad")``
        picks then drop.
    whitening : Whitening or dict, optional
        Spatial whitening of each recording after the other preprocessing steps
        (see ``Whitening``); ``{}`` uses its defaults.
    """

    event_types: tp.Literal["Meg"] = "Meg"
    picks: str | tuple[str, ...] = pydantic.Field(("meg",), min_length=1)
    apply_sss: bool | tp.Literal["maxshield"] = False
    compensation_grade: int | None = None
    whitening: Whitening | None = None

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        grade = self.compensation_grade
        # Elekta/KIT report grade 0 without any compensation matrix
        if grade is not None and raw.info["comps"] and raw.compensation_grade != grade:
            # lazily, picking out the reference channels would drop the compensation
            raw.load_data()
            raw.apply_gradient_compensation(grade, verbose=False)
        if self._needs_sss(raw):
            raw = self._maxwell_filter(raw)
        elif raw.info.get("maxshield", False) and self.allow_maxshield:
            utils.warn_once(
                "Processing MaxShield recordings without SSS: their active-shielding "
                "compensation signals are left in the data. Set apply_sss='maxshield' "
                "on MegExtractor to remove them."
            )
        ta = super()._preprocess_raw(raw, event)
        if self.whitening is not None:
            duration = self.whitening.duration
            stop = None if duration == "all" else int(duration * ta.frequency)
            if stop is not None and stop < 2:
                raise ValueError(
                    f"whitening.duration={duration}s gives {stop} samples at "
                    f"{ta.frequency} Hz; need at least 2"
                )
            cov = np.cov(ta.data[:, :stop])
            n, g = len(cov), self.whitening.shrinkage
            cov = (1 - g) * cov + g * np.trace(cov) / n * np.eye(n)
            evals, evecs = np.linalg.eigh(cov)
            ta.data = (evecs * evals**-0.5) @ evecs.T @ ta.data
        return ta

    def _needs_sss(self, raw: mne.io.Raw) -> bool:
        info = raw.info
        if not self.apply_sss:
            return False
        # MaxShield recordings are unfiltered by definition (MaxFilter clears the flag)
        if self.apply_sss == "maxshield":
            return bool(info.get("maxshield", False))
        # Elekta/MEGIN Vectorview/TRIUX coils are the 30xx family
        meg = [
            ch for ch in info["chs"] if ch["kind"] == mne.io.constants.FIFF.FIFFV_MEG_CH
        ]
        if not any(ch["coil_type"] // 1000 == 3 for ch in meg):
            return False
        # Skip recordings already Maxwell-filtered (e.g. by MaxFilter at
        # acquisition), which MNE records in the processing history.
        if any(p.get("max_info", {}).get("sss_info") for p in info["proc_history"]):
            return False
        # Some exports drop the processing history (e.g. LibriBrain), so also
        # check the data rank: SSS output spans ~80 dimensions out of 306
        # sensors, while unfiltered data is full rank.
        picks = mne.pick_types(info, meg=True, exclude="bads")
        stop = min(raw.n_times, int(10 * info["sfreq"]))
        if stop <= len(picks):
            # too few samples to tell a reduced rank from a short chunk
            return True
        data = raw.get_data(picks=picks, stop=stop)
        sv = np.linalg.svd(data - data.mean(1, keepdims=True), compute_uv=False)
        return int((sv > sv[0] * 1e-6).sum()) > len(picks) // 2

    @staticmethod
    def _maxwell_filter(raw: mne.io.Raw) -> mne.io.Raw:
        raw.load_data()
        cal = ctc = None
        # raw.filenames is the file actually read, also behind special loaders
        if raw.filenames and raw.filenames[0] is not None:
            folder = Path(raw.filenames[0]).parent
            cal = next(folder.glob("*acq-calibration_meg.dat"), None)
            ctc = next(folder.glob("*acq-crosstalk_meg.fif"), None)
        frame = "head" if raw.info["dev_head_t"] is not None else "meg"
        kwargs: dict[str, tp.Any] = dict(
            calibration=cal, cross_talk=ctc, coord_frame=frame, verbose=False
        )
        noisy, flat = mne.preprocessing.find_bad_channels_maxwell(raw, **kwargs)[:2]
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(noisy) | set(flat))
        return mne.preprocessing.maxwell_filter(raw, **kwargs)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if any(isinstance(ref, CommonAverageReference) for ref in self._references()):
            raise ValueError(
                "CommonAverageReference is not supported for MEG; CAR is a reference "
                "manipulation for EEG-like data (eeg, ecog, seeg, dbs)."
            )


class EegExtractor(MneRaw):
    """
    EEG feature extractor.

    Parameters
    ----------
    picks: default = ("eeg",)
        pick "eeg" channels by default.
    """

    event_types: tp.Literal["Eeg"] = "Eeg"
    picks: tuple[str, ...] = pydantic.Field(("eeg",), min_length=1)


class EmgExtractor(MneRaw):
    """
    EMG feature extractor.

    Parameters
    ----------
    picks: default = ("emg",)
        pick "emg" channels by default.
    """

    event_types: tp.Literal["Emg"] = "Emg"
    picks: tuple[str, ...] = pydantic.Field(("emg",), min_length=1)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if any(isinstance(ref, CommonAverageReference) for ref in self._references()):
            raise ValueError(
                "CommonAverageReference is not supported for EMG; CAR is a reference "
                "manipulation for EEG-like data (eeg, ecog, seeg, dbs)."
            )


class EcgExtractor(MneRaw):
    """
    ECG feature extractor.

    Parameters
    ----------
    event_types: default = "Ecg"
        set ``"Eeg"`` or ``"Ieeg"`` when the cardiac lead is an auxiliary
        channel of an EEG/PSG or iEEG recording, which is how most studies carry
        it -- the study then emits no event of its own for the lead.
    picks: default = ("ecg",)
        pick "ecg" channels by default. A study that leaves its cardiac
        channel typed as ``eeg`` will not be picked up -- fix the channel type
        in the study rather than naming the channel here.
    """

    event_types: tp.Literal["Ecg", "Eeg", "Ieeg"] = "Ecg"
    picks: tuple[str, ...] = pydantic.Field(("ecg",), min_length=1)


class IeegExtractor(MneRaw):
    """
    Intracranial EEG feature extractor.

    Parameters
    ----------
    picks: default = ("seeg", "ecog", "dbs")
        pick "seeg", "ecog" and "dbs" (DBS-lead LFP) channels by default.
    reference : BaseReference | list of BaseReference | None, default=None
        Referencing scheme. Use ``BipolarReference()`` for auto-derived
        adjacent-contact bipolar pairs, which requires ``picks=("seeg",)`` or
        ``ch_types=("seeg",)``, ``BipolarReference(anodes=[...], cathodes=[...])``
        for explicit pairs, or ``CommonAverageReference()`` for common-average
        referencing. A list is applied in order, e.g. with
        ``picks=("seeg", "ecog")``::

            [
                BipolarReference(ch_types=("seeg",)),
                CommonAverageReference(ch_types=("ecog",)),
            ]

        See ``BipolarReference`` for assumptions on channel ordering.
    """

    event_types: tp.Literal["Ieeg"] = "Ieeg"
    picks: tuple[str, ...] = pydantic.Field(("seeg", "ecog", "dbs"), min_length=1)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        for ref in self._references():
            if not isinstance(ref, BipolarReference) or ref.anodes is not None:
                continue
            if (ref.ch_types or self.picks) != ("seeg",):
                raise ValueError(
                    "Auto-derived BipolarReference requires seeg-only picks or ch_types, "
                    f"got picks={self.picks} and ch_types={ref.ch_types}. Set "
                    "ch_types=('seeg',), or provide explicit anodes and cathodes."
                )

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        raw = self._pick_channels(raw, self.picks)

        if self.drop_bads:
            raw.load_data()
            raw = raw.drop_channels(raw.info["bads"])

        return super()._preprocess_raw(raw, event)


class SpikesExtractor(BaseExtractor):
    """Feature extractor for spike data in HDF5/NWB or pre-binned MNE format.

    Supports two input formats returned by :meth:`~neuralset.events.etypes.Spikes.read`:

    - **NWB/HDF5** (``h5py.File``): spike times are binned into a dense array
      of shape ``(n_units, n_time_bins)`` at the target frequency.
    - **MNE** (``mne.io.RawArray``): pre-binned continuous data; resampled with
      :meth:`mne.io.Raw.resample` when ``raw.info["sfreq"]`` differs from ``frequency``.

    The preprocessing steps, if specified, are ordered as follows:
    1. Spike binning or resampling to target frequency
    2. Scaling
    3. Baseline correction (applied on segments)
    4. Clamp (applied on segments)

    Parameters
    ----------
    frequency : "native" or float, default="native"
        Target sampling frequency (Hz). If ``"native"``, uses the frequency
        declared in the Spikes event (NWB) or ``raw.info["sfreq"]`` (MNE).
    offset : float, default=0.0
        Time offset (in seconds) applied to the segment window.
    baseline : tuple of float, optional
        If provided as ``(start, end)``, defines the baseline correction
        window in seconds relative to the segment start.
    scaler : {"RobustScaler", "StandardScaler"}, optional
        Scaling strategy to normalize channel data using scikit-learn scalers.
    store_dtype : {"float32", "float16"}, default="float32"
        Cache dtype. Reads always return float32.
    scale_factor : float, optional
        Multiplicative factor applied to the data after scaling but before clamping.
    clamp : float, optional
        Maximum absolute value for clamping after preprocessing.
    channel_order : {"unique", "original"}, default="unique"
        ``"unique"``: channels are numbered based on unique names across all
        recordings. ``"original"``: channel indices follow per-recording order,
        enabling a fixed-size channel dimension across subjects.
    """

    event_types: tp.Literal["Spikes"] = "Spikes"
    frequency: tp.Literal["native"] | float = "native"
    offset: float = 0.0
    baseline: tuple[float, float] | None = None
    scaler: None | tp.Literal["RobustScaler", "StandardScaler"] = None
    store_dtype: tp.Literal["float32", "float16"] = "float32"
    scale_factor: float | None = None
    clamp: float | None = None
    channel_order: tp.Literal["unique", "original"] = "unique"

    requirements: tp.ClassVar[tp.Any] = ("h5py",)

    infra: MapInfra = MapInfra(
        timeout_min=120,
        cpus_per_task=10,
        version="1",
    )

    _channels: dict[str, int] = {}

    def _exclude_from_cache_uid(self) -> list[str]:
        prev = super()._exclude_from_cache_uid()
        return prev + ["baseline", "offset", "scale_factor", "clamp"]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.baseline is not None:
            issue = len(self.baseline) != 2
            issue |= not all(isinstance(b, float) for b in self.baseline)
            issue |= self.baseline[1] <= self.baseline[0]
            if issue:
                msg = f"baseline must be None or 2 floats, got {self.baseline}"
                raise ValueError(msg)

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        events: list[etypes.Spikes]
        events = self._event_types_helper.extract(obj)  # type: ignore
        for ta in self._get_data(events):
            assert ta.header is not None
            self._update_channels(ta.header["ch_names"].split(","))
        if events:
            self(events[0], start=events[0].start, duration=0.001, trigger=events[0])

    @staticmethod
    def _bin_spikes(nwb_file: tp.Any, sfreq: float) -> tuple[np.ndarray, list[str]]:
        """Bin spike times from an open HDF5/NWB file into a dense array.

        Parameters
        ----------
        nwb_file : h5py.File
            Open HDF5 file following the NWB spikes convention
            (``units/id``, ``units/spike_times``, ``units/spike_times_index``).
        sfreq : float
            Sampling frequency for binning (Hz).

        Returns
        -------
        data : np.ndarray of shape (n_units, n_bins)
            Dense spike-count array.
        ch_names : list of str
            One name per unit.
        """
        units_id = nwb_file["units/id"][:]
        spikes = nwb_file["units/spike_times"][:]
        spike_times_index = nwb_file["units/spike_times_index"][:]

        max_time = float(np.max(spikes))
        n_bins = int(np.ceil(max_time * sfreq))
        data = np.zeros((len(units_id), n_bins), dtype=np.float32)

        for row_idx in range(len(units_id)):
            start_idx = 0 if row_idx == 0 else int(spike_times_index[row_idx - 1])
            stop_idx = int(spike_times_index[row_idx])
            unit_spikes = spikes[start_idx:stop_idx]
            bin_indices = np.floor(unit_spikes * sfreq).astype(int)
            bin_indices = np.clip(bin_indices, 0, n_bins - 1)
            np.add.at(data[row_idx, :], bin_indices, 1)

        if (
            "units/electrodes" in nwb_file
            and "general/extracellular_ephys/electrodes" in nwb_file
        ):
            unit_electrodes = nwb_file["units/electrodes"][:]
            electrode_ids = nwb_file["general/extracellular_ephys/electrodes/id"][:]
            ch_names = [
                f"unit_{uid}_{electrode_ids[unit_electrodes[i]]}"
                for i, uid in enumerate(units_id)
            ]
        else:
            ch_names = [f"unit_{uid}" for uid in units_id]

        return data, [str(n) for n in ch_names]

    def _preprocess_spikes(self, event: etypes.Spikes) -> TimedArray:
        import h5py  # type: ignore[import-untyped]

        sfreq = (
            float(event.frequency)
            if self.frequency == "native"
            else float(self.frequency)
        )

        h5py_or_raw = event.read()
        if isinstance(h5py_or_raw, h5py.File):
            data, ch_names = self._bin_spikes(h5py_or_raw, sfreq)
            h5py_or_raw.close()
        elif isinstance(h5py_or_raw, mne.io.RawArray):
            raw = h5py_or_raw
            loaded_sfreq = float(raw.info["sfreq"])
            ch_names = raw.ch_names
            if loaded_sfreq != sfreq:
                raw.load_data()
                raw = raw.resample(sfreq, verbose=False)
            data = raw.get_data()
        else:
            raise ValueError(f"Unsupported spike data type: {type(h5py_or_raw)}")

        scaler = None
        if self.scaler is not None:
            scaler = getattr(sklearn.preprocessing, self.scaler)()
            data = scaler.fit_transform(data.T).T

        header: dict[str, tp.Any] = {"ch_names": ",".join(ch_names)}
        header.update(_scaler_header(scaler))
        return TimedArray(data=data, frequency=sfreq, start=event.start, header=header)

    @infra.apply(
        item_uid=lambda e: str(e.study_relative_path()),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: tp.Sequence[etypes.Spikes]) -> tp.Iterator[TimedArray]:
        for event in events:
            ta = self._preprocess_spikes(event)
            if self.store_dtype == "float16":
                ta.data = quantize.Float16StoredArray(ta.data)  # type: ignore[assignment]
            yield ta

    def _get_timed_arrays(
        self, events: list[etypes.Spikes], start: float, duration: float
    ) -> tp.Iterable[TimedArray]:
        for event in events:
            yield self._get_timed_array(event, start, duration)

    def _get_timed_array(
        self, event: etypes.Spikes, start: float, duration: float
    ) -> TimedArray:
        start += self.offset

        window_start, window_stop = start, start + duration
        if self.baseline is not None:
            if self.baseline[0] >= self.baseline[1]:
                raise RuntimeError(f"unexpected baseline:{self.baseline}")
            window_start = min(window_start, start + self.baseline[0])
            window_stop = max(window_stop, start + self.baseline[1])

        ta = next(self._get_data([event]))
        freq = ta.frequency
        assert ta.header is not None
        ch_names = ta.header["ch_names"].split(",")

        ta = ta.copy(start=event.start)
        tdata = ta.overlap(start=window_start, duration=window_stop - window_start)
        tdata.data = np.asarray(tdata.data)
        if self.scale_factor is not None:
            tdata.data = tdata.data * self.scale_factor

        if self.baseline is not None:
            baseline_duration = self.baseline[1] - self.baseline[0]
            base = tdata.overlap(start + self.baseline[0], baseline_duration).data
            if base.size:
                tdata.data = tdata.data - base.mean(1, keepdims=True)
        tdata = tdata.overlap(start=start, duration=duration)

        channel_idx = self._get_channels(ch_names)
        timed_out = TimedArray(frequency=freq, start=start, duration=duration)
        out_shape = (max(self._channels.values()) + 1, timed_out.data.shape[-1])
        out = np.zeros(out_shape, dtype=np.float32)
        if tdata.start == start and tdata.duration == duration:
            timed_out = tdata
        else:
            timed_out += tdata
        if self.clamp is not None:
            timed_out.data = np.clip(timed_out.data, a_min=-self.clamp, a_max=self.clamp)
        out[channel_idx, :] = timed_out.data
        timed_out.start -= self.offset
        timed_out.data = out
        return timed_out

    def _update_channels(self, ch_names: list[str]) -> None:
        match self.channel_order:
            case "original":
                for i, ch in enumerate(ch_names):
                    self._channels[ch] = i
            case "unique":
                for ch in ch_names:
                    if ch not in self._channels:
                        self._channels[ch] = len(self._channels)

    def _get_channels(self, ch_names: list[str]) -> list[int]:
        if not self._channels:
            self._update_channels(ch_names)
        try:
            channel_idx = [self._channels[ch] for ch in ch_names]
        except KeyError as e:
            msg = f"Channel {e} not found in the channel mapping, likely because "
            msg += "this dataset contains recordings with different sets of channel "
            msg += "names. Try calling self.prepare on the whole events dataframe."
            raise KeyError(msg) from e
        return channel_idx


class FnirsExtractor(MneRaw):
    """
    Functional Near-Infrared Spectroscopy (fNIRS) feature extractor.

    Provides preprocessing and handling of fNIRS data using functions from mne.preprocessing.nirs,
    including channel selection, optical density conversion, haemodynamic response computation,
    and signal enhancement.

    The order of preprocessing, if specified, is as follows:
    1. Channel selection
    2. Drop bad channels
    3. Exclude channels based on source-detector distance
    4. Convert raw intensity data to optical density
    5. Exclude channels based on scalp coupling index
    6. Apply Temporal Derivative Distribution Repair (TDDR) to reduce motion artifacts
    7. Compute haemodynamic responses from optical density
    8. Band-pass filtering
    9. Enhance negatively correlated signals
    10. Resampling
    11. Scaling
    All steps executed with extractor.prepare()

    Parameters
    -----
    picks: default=("fnirs",)
        Channels to select for analysis, picks "fnirs" channels by default.
    distance_threshold: float | None, default=None
        Minimum source-detector distance for channel selection. Channels with
        distances below this threshold will be excluded.
    compute_optical_density: bool, default=False
        Whether to convert raw intensity data to optical density.
    scalp_coupling_index_threshold: float | None, default=None
        Minimum scalp coupling index for channel inclusion. Requires
        `compute_optical_density=True`.
    apply_tddr: bool, default=False
        Whether to apply Temporal Derivative Distribution Repair to reduce motion artifacts.
    compute_heamo_response: bool, default=False
        Whether to compute haemodynamic responses from optical density. Requires
        `compute_optical_density=True`.
    partial_pathlength_factor: float, default=0.1
        Partial pathlength factor used in the Beer-Lambert law for haemodynamic response calculation.
    enhance_negative_correlation: bool, default=False
        Whether to enhance negatively correlated signals. Requires
        `compute_heamo_response=True`.

    Notes
    -----
    - Filtering, resampling, scaling are applied if `filter` or `frequency` attributes are set (see parent class).
    """

    event_types: tp.Literal["Fnirs"] = "Fnirs"
    picks: tuple[str, ...] = pydantic.Field(("fnirs",), min_length=1)

    distance_threshold: float | None = None
    compute_optical_density: bool = False
    scalp_coupling_index_threshold: float | None = None
    apply_tddr: bool = False  # Apply temporal derivative distribution repair
    compute_heamo_response: bool = False
    partial_pathlength_factor: float = 0.1
    enhance_negative_correlation: bool = False

    requirements: tp.ClassVar[tp.Any] = ("mne-nirs",)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)

        if any(isinstance(ref, CommonAverageReference) for ref in self._references()):
            raise ValueError(
                "CommonAverageReference is not supported for fNIRS; CAR is a reference "
                "manipulation for EEG-like data (eeg, ecog, seeg, dbs)."
            )

        # Ensure preprocessing steps are consistent with one another
        if self.compute_heamo_response and not self.compute_optical_density:
            msg = "Computing haemodynamic response requires computing optical density first."
            raise ValueError(msg)
        if self.scalp_coupling_index_threshold is not None:
            if not self.compute_optical_density:
                raise ValueError(
                    "Thresholding with the SCI requires computing optical density first."
                )

        if self.enhance_negative_correlation and not self.compute_heamo_response:
            msg = "Applying negative correlation enhancement requires haemodynamic responses."
            raise ValueError(msg)

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        raw = self._pick_channels(raw, self.picks)

        if self.drop_bads:
            raw.load_data()
            raw = raw.drop_channels(raw.info["bads"])

        if self.distance_threshold is not None:
            dists = mne.preprocessing.nirs.source_detector_distances(raw.info)
            if np.isnan(dists).any():
                msg = "Some or all distances are nan, please fix montage information."
                raise ValueError(msg)
            picks = compress(raw.ch_names, dists > self.distance_threshold)
            raw = raw.pick(list(picks))

        if self.compute_optical_density:
            raw = mne.preprocessing.nirs.optical_density(raw)

        if self.scalp_coupling_index_threshold is not None:
            sci = mne.preprocessing.nirs.scalp_coupling_index(raw)
            picks = compress(raw.ch_names, sci > self.scalp_coupling_index_threshold)
            raw = raw.pick(list(picks))

        if self.apply_tddr:
            raw = mne.preprocessing.nirs.temporal_derivative_distribution_repair(raw)

        if self.compute_heamo_response:
            raw = mne.preprocessing.nirs.beer_lambert_law(
                raw, ppf=self.partial_pathlength_factor
            )

        if self.filter is not None:
            raw.load_data()
            raw = self._band_filter(raw, self.filter, event)

        if self.enhance_negative_correlation:
            import mne_nirs

            raw = mne_nirs.signal_enhancement.enhance_negative_correlation(raw)

        if self.frequency not in ("native", event.frequency):
            raw.load_data()
            raw = raw.resample(float(self.frequency), n_jobs=self.mne_cpus, verbose=False)

        scaler = None
        if self.scaler is not None:
            raw.load_data()
            scaler = getattr(sklearn.preprocessing, self.scaler)()
            raw._data = scaler.fit_transform(raw._data.T).T

        ta = MneTimedArray.from_native(raw)
        ta.header.update(_scaler_header(scaler))
        return ta


# ---------------------------------------------------------------------------
# FmriExtractor sub-configs
# ---------------------------------------------------------------------------


class FmriCleaner(pydantic.BaseModel):
    """Configuration for fMRI signal cleaning.


    Parameters
    ----------
    standardize : str | bool
        Standardization method forwarded to ``nilearn.signal.clean``.
    detrend : bool
        Whether to remove linear trends.
    low_pass : float | None
        Low-pass filter cutoff in Hz.
    high_pass : float | None
        High-pass filter cutoff in Hz.
    filter: tp.Literal["butterworth", "cosine"] | None
        Filter to use: "butterworth" or "cosine".
    ensure_finite: bool
        Whether to replace non-finite values (NaN, +/-Inf) with 0.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    standardize: tp.Literal["zscore_sample", "zscore", "psc"] | bool = "zscore_sample"
    detrend: bool = True
    high_pass: float | None = None
    low_pass: float | None = None
    filter: tp.Literal["butterworth", "cosine"] | None = None
    ensure_finite: bool = True

    @pydantic.model_validator(mode="after")
    def _require_filter_for_bandpass(self) -> "FmriCleaner":
        # ``filter=None`` maps to nilearn ``filter=False`` (no filtering), so a
        # high_pass/low_pass cutoff without an explicit filter would be silently
        # dropped.  Fail fast instead of losing the bandpass.
        if self.filter is None and (
            self.high_pass is not None or self.low_pass is not None
        ):
            raise ValueError(
                "high_pass/low_pass require an explicit filter "
                "('butterworth' or 'cosine'); filter=None disables bandpass."
            )
        return self

    def clean(self, data: np.ndarray, t_r: float) -> np.ndarray:
        if (
            self.detrend
            or self.standardize
            or self.ensure_finite
            or (self.high_pass is not None)
            or (self.low_pass is not None)
        ):
            import nilearn.signal

            data = data.T  # set time as first dim
            shape = data.shape
            data = nilearn.signal.clean(
                data.reshape(shape[0], -1),
                t_r=t_r,
                standardize=self.standardize,
                high_pass=self.high_pass,
                low_pass=self.low_pass,
                filter=self.filter if self.filter is not None else False,
                detrend=self.detrend,
                ensure_finite=self.ensure_finite,
            )
            data = data.reshape(shape).T
        return data


_DOWNLOAD_LOCK_TIMEOUT_S = 600.0
_DOWNLOAD_LOCK_STALE_S = 600.0
_DOWNLOAD_LOCK_POLL_S = 1.0


def _nilearn_data_dir() -> Path:
    """Writable directory where nilearn fetches land (usually ``~/nilearn_data``)."""
    from nilearn.datasets.utils import get_data_dirs

    return Path(get_data_dirs()[0])


@contextlib.contextmanager
def _nilearn_download_lock() -> tp.Iterator[None]:
    """Serialize nilearn fetches across processes, which share one temp dir per dataset.

    Best effort: a no-op on error, after the timeout, or over a stale lock.
    """
    try:
        data_dir = _nilearn_data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        lock = data_dir / ".neuralset_fetch.lock"
    except Exception as exc:  # cannot resolve/create the data dir: skip locking
        logger.debug("nilearn download lock disabled: %s", exc)
        yield
        return

    token = (
        f"{socket.gethostname()} {os.getpid()} {time.time():.3f} {secrets.token_hex(8)}"
    ).encode()
    held = False
    deadline = time.monotonic() + _DOWNLOAD_LOCK_TIMEOUT_S
    while True:
        try:
            # O_EXCL lock file, not flock: works on NFS/SMB
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, token)
            finally:
                os.close(fd)
            held = True
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > _DOWNLOAD_LOCK_STALE_S:
                    lock.unlink()
                    continue
            except OSError:
                pass
        except OSError as exc:  # share refuses the file: proceed without a lock
            logger.debug("nilearn download lock disabled: %s", exc)
            break
        if time.monotonic() >= deadline:
            logger.warning(
                "Timed out waiting for nilearn download lock %s; fetching anyway",
                lock,
            )
            break
        time.sleep(_DOWNLOAD_LOCK_POLL_S)
    try:
        yield
    finally:
        if held:
            try:
                if lock.read_bytes() == token:
                    lock.unlink()
            except OSError:
                pass


class BaseFmriProjector(DiscriminatedModel, discriminator_key="name"):
    """Base class for spatial projection sub-configs.

    Uses ``name`` as the pydantic discriminator key, following the
    ``NamedModel`` convention used throughout the codebase.

    Subclasses must implement :meth:`apply`.
    """

    def apply(self, rec: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        """Project a recording to the target space.

        Parameters
        ----------
        rec
            NIfTI-like recording (4-D volumetric or 2-D surface), or a 2-D
            surface array when no image geometry is involved.
        **kwargs
            Subclass-specific options (e.g. ``standardize`` for atlas maskers).

        Returns
        -------
        np.ndarray
            Projected data with shape ``(n_features, time)``.
        """
        raise NotImplementedError

    def apply_after_cache(self, data: np.ndarray) -> np.ndarray:
        """Cheap per-row transform applied to cached data after it is read.

        Default is the identity; override for projections that
        are deferred until after caching.
        """
        return data

    def after_cache_fields(self) -> list[str]:
        """Field names that only affect :meth:`apply_after_cache` and must
        therefore be excluded from the cache uid. Default: none.
        """
        return []


def _unit_sphere(mesh: str, hemi: str) -> np.ndarray:
    """Vertex positions of an fsaverage mesh's sphere, scaled to unit norm."""
    from nilearn import datasets, surface

    with _nilearn_download_lock():
        fsaverage = datasets.fetch_surf_fsaverage(mesh)
    xyz = surface.load_surf_mesh(fsaverage[f"sphere_{hemi}"]).coordinates
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz / np.linalg.norm(xyz, axis=1, keepdims=True)


def _cell_average(source: np.ndarray, target: np.ndarray) -> tp.Any:
    """``(n_target, n_source)`` sparse matrix averaging, for each target position, the
    source positions nearest to it (its Voronoi cell). A target whose cell is empty
    takes the value of its nearest source position."""
    from scipy import sparse
    from scipy.spatial import cKDTree

    _, cell = cKDTree(target).query(source)
    rows, cols = cell, np.arange(len(source))
    empty = np.flatnonzero(np.bincount(cell, minlength=len(target)) == 0)
    if empty.size:
        _, nearest = cKDTree(source).query(target[empty])
        rows, cols = np.concatenate([rows, empty]), np.concatenate([cols, nearest])
    counts = np.bincount(rows, minlength=len(target))
    shape = (len(target), len(source))
    return sparse.csr_matrix((1.0 / counts[rows], (rows, cols)), shape=shape)


@functools.cache
def _voronoi_matrix(source: str, target: str, hemi: str) -> tp.Any:
    """:func:`_cell_average` from one fsaverage mesh to another, on their spheres."""
    return _cell_average(_unit_sphere(source, hemi), _unit_sphere(target, hemi))


class SurfaceProjector(BaseFmriProjector):
    """Project data to an fsaverage surface mesh.

    For volumetric data, this uses ``nilearn.surface.vol_to_surf``. Surface data on a
    finer fsaverage mesh is brought to ``mesh`` with ``spatial_downsampling``:

    * ``"decimate"`` (default) keeps the first vertices of each hemisphere: coarser
      fsaverage meshes are prefixes of finer ones (icosahedral nesting), so this
      selects the target mesh's own vertices. Volumes are sampled on ``mesh``
      directly.
    * ``"mean"`` averages, for each target vertex, the source vertices closest to it
      on the sphere (its Voronoi cell: 16 vertices from fsaverage7 to fsaverage5).
      For volumetric data and a target coarser than fsaverage6, the volume is sampled
      on fsaverage6 and averaged in the same way.

    Fields beyond ``mesh`` and ``spatial_downsampling`` mirror the keyword arguments of
    ``nilearn.surface.vol_to_surf`` and are forwarded to it.

    Examples
    --------
    >>> SurfaceProjector(mesh="fsaverage5")
    >>> SurfaceProjector(mesh="fsaverage5", spatial_downsampling="mean")
    >>> SurfaceProjector(mesh="fsaverage6", radius=5.0, interpolation="nearest")
    """

    mesh: str
    radius: float = 3.0
    interpolation: tp.Literal["linear", "nearest"] = "linear"
    kind: tp.Literal["auto", "line", "ball"] = "auto"
    n_samples: int | None = None
    mask_img: tp.Any | None = None
    depth: list[float] | None = None
    spatial_downsampling: tp.Literal["decimate", "mean"] = "decimate"

    _mesh: tp.Any | None = pydantic.PrivateAttr(default=None)

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.mesh not in FSAVERAGE_SIZES:
            raise ValueError(f"mesh must be an fsaverage mesh (got {self.mesh!r})")

    def get_mesh(self) -> tp.Any:
        if self._mesh is None:
            from nilearn import datasets

            with _nilearn_download_lock():
                fsaverage = datasets.fetch_surf_fsaverage(self.mesh)
            self._mesh = fsaverage
        return self._mesh

    def apply(self, rec: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        if len(rec.shape) == 4:
            # 4-D volume data → use nilearn.surface.vol_to_surf
            mesh = self.get_mesh()
            from nilearn.surface import vol_to_surf

            sampled = self.mesh
            fine = FSAVERAGE_SIZES["fsaverage6"]
            if self.spatial_downsampling == "mean" and FSAVERAGE_SIZES[self.mesh] < fine:
                from nilearn import datasets

                sampled = "fsaverage6"
                with _nilearn_download_lock():
                    mesh = datasets.fetch_surf_fsaverage(sampled)
            hemis = [
                vol_to_surf(
                    rec,
                    surf_mesh=mesh[f"pial_{hemi}"],
                    inner_mesh=mesh[f"white_{hemi}"],
                    radius=self.radius,
                    interpolation=self.interpolation,
                    kind=self.kind,
                    n_samples=self.n_samples,
                    mask_img=self.mask_img,
                    depth=self.depth,
                )
                for hemi in ("left", "right")
            ]
            if sampled != self.mesh:
                hemis = [
                    _voronoi_matrix(sampled, self.mesh, hemi) @ data
                    for hemi, data in zip(("left", "right"), hemis)
                ]
            return np.vstack(hemis)

        if len(rec.shape) == 2:
            # 2-D surface data → downsample to target mesh resolution
            n_vertices = rec.shape[0] // 2
            if n_vertices not in list(FSAVERAGE_SIZES.values()) or rec.shape[0] % 2:
                msg = f"The detected number of vertices ({rec.shape[0]}) is not in {list(FSAVERAGE_SIZES.values())}"
                raise ValueError(msg)
            n_vertices_resampled = FSAVERAGE_SIZES.get(self.mesh)
            data = rec.get_fdata() if hasattr(rec, "get_fdata") else np.asarray(rec)
            if n_vertices < n_vertices_resampled:
                raise NotImplementedError(
                    f"Cannot upsample from {n_vertices} vertices to {n_vertices_resampled} vertices"
                )
            if n_vertices > n_vertices_resampled:
                left, right = data[:n_vertices], data[n_vertices:]
                if self.spatial_downsampling == "mean":
                    source = {v: k for k, v in FSAVERAGE_SIZES.items()}[n_vertices]
                    left = _voronoi_matrix(source, self.mesh, "left") @ left
                    right = _voronoi_matrix(source, self.mesh, "right") @ right
                else:
                    left = left[:n_vertices_resampled]
                    right = right[:n_vertices_resampled]
                data = np.concatenate([left, right], axis=0)
            return data
        raise ValueError(f"Unexpected shape {rec.shape} (should have 2 or 4 dimensions)")


class MaskProjector(BaseFmriProjector):
    """Apply a mask to volumetric images.
    This converts the volumetric data of shape [x, y, z, time] to [n_voxels, time];
    :meth:`unmask` rebuilds the volume.

    Parameters
    ----------
    mask: str
        Mask to load from nilearn.datasets, or ``MNI152NLin6Asym``: the brain mask
        of this TemplateFlow template (requires ``templateflow``).
    resolution: int
        Resolution of the mask in millimeters. Must be 1 or 2.
    """

    mask: tp.Literal[
        "mni152_brain", "mni152_gm", "mni152_wm", "subcortical", "MNI152NLin6Asym"
    ] = "mni152_gm"
    resolution: tp.Literal[1, 2] = 2
    _mask: tp.Any | None = pydantic.PrivateAttr(default=None)

    def get_mask(self) -> tp.Any:
        import nibabel as nib
        from nilearn import datasets

        if self._mask is None:
            if self.mask == "MNI152NLin6Asym":
                import templateflow.api as tflow

                mask = nib.load(
                    tflow.get(
                        self.mask,
                        desc="brain",
                        resolution=self.resolution,
                        suffix="mask",
                        extension="nii.gz",
                    )
                )
            elif self.mask == "subcortical":
                with _nilearn_download_lock():
                    atlas = datasets.fetch_atlas_harvard_oxford(
                        f"sub-maxprob-thr50-{self.resolution}mm"
                    )
                # CSF (lateral ventricles) is not subcortical grey matter
                excluded = ["Cortex", "White", "Stem", "Background", "Ventricle"]
                selected_indices = [
                    i
                    for i, label in enumerate(atlas.labels)
                    if any(exc.lower() in label.lower() for exc in excluded)
                ]
                mask_data = atlas.maps.get_fdata()
                mask_data[np.isin(mask_data, selected_indices)] = 0
                mask = nib.Nifti1Image(mask_data, atlas.maps.affine, atlas.maps.header)
            else:
                mask_func = getattr(datasets, f"load_{self.mask}_mask")
                with _nilearn_download_lock():
                    mask = mask_func(resolution=self.resolution)
            self._mask = mask
        return self._mask

    def apply(self, rec: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        if len(rec.shape) != 4:
            raise ValueError(f"Mask projection requires 4D data, got {rec.shape}")
        from nilearn.image import resample_to_img

        mask = self.get_mask()
        rec = resample_to_img(rec, mask, copy_header=True)
        return rec.get_fdata()[mask.get_fdata() > 0, :]

    def unmask(self, data: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Rebuild [x, y, z, time] from :meth:`apply`'s [n_voxels, time] output."""
        is_masked = self.get_mask().get_fdata() > 0
        volume = np.full((*is_masked.shape, data.shape[1]), fill, dtype=data.dtype)
        volume[is_masked] = data
        return volume


class AtlasProjector(BaseFmriProjector):
    """Project to atlas parcels via a nilearn masker.
    This converts volumetric data of shape [x, y, z, time] to [n_parcels, time],
    where each parcel is a weighted sum of voxels from the volumetric data.

    Parameters
    ----------
    atlas : str
        Atlas name; must match a ``nilearn.datasets.fetch_atlas_{atlas}`` function.
    atlas_kwargs : dict | None
        Keyword arguments forwarded to the nilearn fetch function.
        Validated against the function signature at init time.
    resampling_target : {"data", "labels"}
        Grid the masker resamples onto (nilearn ``NiftiLabelsMasker``).
        ``"data"`` (default) resamples the atlas down to each scan's grid, so a
        small parcel can vanish and the parcel count varies between scans.
        ``"labels"`` resamples each scan onto the fixed atlas grid, so every scan
        yields the same parcels -- required to stack ROI features across subjects
        (e.g. connectivity); pair with a low-resolution atlas (``resolution_mm=2``)
        to keep the resample affordable.

    Examples
    --------
    >>> AtlasProjector(atlas="schaefer_2018", atlas_kwargs={"n_rois": 400})
    >>> AtlasProjector(atlas="difumo", atlas_kwargs={"dimension": 64})
    """

    atlas: str
    atlas_kwargs: dict[str, tp.Any] | None = None
    resampling_target: tp.Literal["data", "labels"] = "data"
    _masker: tp.Any = pydantic.PrivateAttr(default=None)

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        import nilearn.datasets as nds

        func_name = f"fetch_atlas_{self.atlas}"
        if not hasattr(nds, func_name):
            raise ValueError(f"Atlas {self.atlas!r} not found in nilearn.datasets")
        if self.atlas_kwargs is not None:
            func = getattr(nds, func_name)
            params = inspect.signature(func).parameters
            for k in self.atlas_kwargs:
                if k not in params:
                    raise ValueError(f"Invalid {func_name} argument: {k!r}")

    def get_atlas(self) -> tp.Any:
        from nilearn import datasets

        atlas_func = getattr(datasets, f"fetch_atlas_{self.atlas}")
        with _nilearn_download_lock():
            atlas = atlas_func(**(self.atlas_kwargs or {}))
        return atlas

    def _get_masker(
        self,
    ) -> tp.Any:
        """Build (and cache) the nilearn atlas masker."""
        if self._masker is None:
            from nilearn.maskers import NiftiLabelsMasker, NiftiMapsMasker

            maps = self.get_atlas().maps
            if isinstance(maps, str):
                import nibabel as nib

                maps = nib.load(maps)
            if maps.get_fdata().ndim == 3:  # deterministic atlas
                masker = NiftiLabelsMasker(
                    labels_img=maps, resampling_target=self.resampling_target
                )
            else:  # probabilistic atlas: "labels" has no meaning, map it to "maps"
                target = "maps" if self.resampling_target == "labels" else "data"
                masker = NiftiMapsMasker(maps_img=maps, resampling_target=target)
            self._masker = masker
        return self._masker

    def apply(self, rec: tp.Any) -> np.ndarray:
        if len(rec.shape) != 4:
            raise ValueError(f"Atlas projection requires 4D data, got {rec.shape}")
        masker = self._get_masker()
        return masker.fit_transform(rec).T  # (n_parcels, time)


class _RoiSubsetProjector(BaseFmriProjector):
    """Base for projectors that keep a named subset of a cached ``(nodes, time)``
    array.

    Subclasses implement :meth:`_roi_nodes` (mapping each available region name
    to its node indices for a given input size). ``_roi_noun`` customizes error
    wording.
    """

    selected_rois: set[str]
    mode: tp.Literal["drop", "zero", "mean"] = "drop"
    subset_size: int | None = None
    subset_seed: int = 0
    _selected: dict[int, dict[str, np.ndarray]] = pydantic.PrivateAttr(
        default_factory=dict
    )
    _roi_noun: tp.ClassVar[str] = "ROIs"

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if not self.selected_rois:
            raise ValueError("selected_rois cannot be empty")
        if self.subset_size is not None and self.subset_size <= 0:
            raise ValueError("subset_size must be a positive integer")

    @property
    def ordered_rois(self) -> list[str]:
        """Selected ROI names in output-row order."""
        return sorted(self.selected_rois)

    def _roi_nodes(self, n_nodes: int) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def _unknown_rois_error(self, unknown: set[str], available: set[str]) -> str:
        available_sorted = sorted(available)
        suggestions = []
        for name in sorted(unknown):
            matches = get_close_matches(name, available_sorted, n=1)
            if matches:
                suggestions.append(f"{name!r} -> {matches[0]!r}")
        msg = f"Unknown {self._roi_noun}: {sorted(unknown)}."
        if suggestions:
            msg += f" Did you mean {', '.join(suggestions)}?"
        msg += f" Available {self._roi_noun}: {', '.join(available_sorted)}"
        return msg

    def _selected_nodes(self, n_nodes: int) -> dict[str, np.ndarray]:
        """Validated ``{selected roi -> node indices}`` for an input size."""
        if n_nodes not in self._selected:
            roi_nodes = self._roi_nodes(n_nodes)
            unknown = self.selected_rois - roi_nodes.keys()
            if unknown:
                raise ValueError(self._unknown_rois_error(unknown, set(roi_nodes)))
            selected = {roi: roi_nodes[roi] for roi in self.ordered_rois}
            if self.subset_size is not None:
                too_small = {
                    roi: len(nodes)
                    for roi, nodes in selected.items()
                    if len(nodes) < self.subset_size
                }
                if too_small:
                    sizes = ", ".join(
                        f"{roi}={size}" for roi, size in sorted(too_small.items())
                    )
                    raise ValueError(
                        f"subset_size={self.subset_size} exceeds selected ROI sizes: "
                        f"{sizes}"
                    )
                selected = {
                    roi: self._rng_for_roi(roi).choice(
                        nodes, size=self.subset_size, replace=False
                    )
                    for roi, nodes in selected.items()
                }
            self._selected[n_nodes] = selected
        return self._selected[n_nodes]

    def _rng_for_roi(self, roi: str) -> np.random.Generator:
        """Seed sampling per ROI so its subset is independent of other selected ROIs."""
        key = f"{self.subset_seed}\0{roi}".encode()
        seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        return np.random.default_rng(seed)

    def _get_mask(self, n_nodes: int) -> np.ndarray:
        mask = np.zeros(n_nodes, dtype=bool)
        for idx in self._selected_nodes(n_nodes).values():
            mask[idx] = True
        return mask

    def apply_after_cache(self, data: np.ndarray) -> np.ndarray:
        if data.ndim != 2:
            raise ValueError(
                f"{type(self).__name__} expects 2D (nodes, time) data, got {data.ndim}D"
            )
        data = np.asarray(data)
        if self.mode == "mean":
            nodes = self._selected_nodes(data.shape[0])
            return np.stack(
                [data[nodes[roi], :].mean(axis=0) for roi in self.ordered_rois]
            )
        mask = self._get_mask(data.shape[0])
        if self.mode == "drop":
            return data[mask, :]
        out = data.copy()
        out[~mask, :] = 0
        return out

    def after_cache_fields(self) -> list[str]:
        return ["selected_rois", "mode", "subset_size", "subset_seed"]

    def apply(self, rec: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        return rec.get_fdata()


# Visual/"dynamic" Glasser ROI preset (HCP-MMP1.0): the 41 visual areas from
# Fosco et al., ECCV 2024. Pass it as ``selected_rois`` to a projector, e.g.
# ``GlasserProjector(selected_rois=DYNAMIC_ROIS)``.
# https://blahner.github.io/BrainNetflixECCV/images/BrainGen_ECCV_2024_supplement.pdf
DYNAMIC_ROIS: frozenset[str] = frozenset(
    {
        "V1",
        "MST",
        "V6",
        "V2",
        "V3",
        "V4",
        "MT",
        "V8",
        "V3A",
        "RSC",
        "POS2",
        "V7",
        "IPS1",
        "FFC",
        "V3B",
        "LO1",
        "LO2",
        "PIT",
        "PCV",
        "STV",
        "7m",
        "POS1",
        "23d",
        "v23ab",
        "d23ab",
        "31pv",
        "LIPv",
        "VIP",
        "MIP",
        "PH",
        "TPOJ1",
        "TPOJ2",
        "TPOJ3",
        "IP2",
        "IP1",
        "IP0",
        "VMV1",
        "VMV3",
        "LO3",
        "VMV2",
        "VVC",
    }
)


def _with_bare_roi_names(
    hemi_nodes: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Add a bare (both-hemisphere) alias for every ``..._left``/``..._right`` name.

    Given a per-hemisphere ``name -> node indices`` map following the
    ``_left``/``_right`` naming convention, return it augmented so that e.g.
    ``"V1_left"`` and ``"V1_right"`` also yield a bare ``"V1"`` covering both.
    Hemisphere-less names (e.g. ``"brainstem"``) are passed through unchanged.
    """
    bare: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for name, idx in hemi_nodes.items():
        if name.endswith(("_left", "_right")):
            bare[name.rsplit("_", 1)[0]].append(idx)
    return hemi_nodes | {b: np.sort(np.concatenate(a)) for b, a in bare.items()}


class GlasserProjector(_RoiSubsetProjector):
    """Subset HCP grayordinates or fsaverage vertices to Glasser ROIs.

    Applies a spatial mask to keep only vertices belonging to the selected
    Glasser ROIs from the HCP MMP1.0 parcellation.
    CIFTI/HCP grayordinate inputs use the existing ``hcp_utils`` path;
    fsaverage surface inputs use the MNE HCP-MMP annotation.  Expects 2-D input
    of shape ``(nodes, time)``.

    Important
    ---------
    This projector masks vertices/grayordinates; it does **not** aggregate each
    ROI to a single time series.  The number of output features therefore
    depends on the input space and resolution.  For example, the same ROI can
    contain more vertices on fsaverage7 than grayordinates in HCP CIFTI space.

    Parameters
    ----------
    selected_rois : set[str]
        ROI names to keep. Use :meth:`available_rois` to list valid names, or
        pass the :data:`DYNAMIC_ROIS` preset (41 visual areas).
        A bare name (``"V1"``) selects both hemispheres; append ``_left``/
        ``_right`` (``"V1_left"``) to select a single hemisphere.
    mode : "drop" | "zero" | "mean"
        ``"drop"`` returns only selected vertices/grayordinates. ``"zero"``
        keeps the input shape and sets non-selected rows to zero. ``"mean"``
        collapses each selected ROI to its mean, returning one row per ROI
        (``(n_rois, time)``), ordered by ROI name (see :attr:`ordered_rois`).
    subset_size : int | None
        If set, randomly sample this many nodes from each selected ROI.
    subset_seed : int
        Random seed for subset sampling.

    Examples
    --------
    >>> GlasserProjector(selected_rois={"V1", "V2", "V3", "V4"})
    >>> GlasserProjector(selected_rois={"V1", "MT_left"})
    >>> GlasserProjector(selected_rois=DYNAMIC_ROIS)
    >>> GlasserProjector.available_rois()

    Config usage::

        "neuro": {
            "name": "FmriExtractor",
            "projection": {"name": "GlasserProjector", "selected_rois": ["V1", "V2"]},
            "from_space": "fsLR",
        }
    """

    _roi_noun: tp.ClassVar[str] = "Glasser ROIs"

    @classmethod
    def available_rois(cls) -> list[str]:
        """Return accepted Glasser ROI names.

        Returns the full HCP MMP1.0 cortical atlas, including bare bilateral
        names and ``_left``/``_right`` hemisphere-specific names. Uses
        ``hcp_utils`` when available and falls back to the MNE HCP-MMP
        annotation.
        """
        try:
            import hcp_utils  # noqa: F401  # availability probe; _cifti_roi_nodes re-imports
        except ModuleNotFoundError:
            return sorted(cls._fsaverage_roi_vertices())
        return sorted(cls._cifti_roi_nodes())

    @staticmethod
    def _roi_name(label: str) -> str:
        """Normalize an HCP-MMP label to its bare ROI name.

        Handles both the ``hcp_utils`` convention (``L_V1``) and the MNE
        annotation convention (``L_V1_ROI-lh``).
        """
        name = label.removesuffix("-lh").removesuffix("-rh").removesuffix("_ROI")
        return name[2:] if name.startswith(("L_", "R_")) else name

    @classmethod
    def _hemi_roi_name(cls, label: str) -> str:
        """``L_V1[_ROI-lh]`` -> ``"V1_left"``; ``R_V1[...]`` -> ``"V1_right"``."""
        hemi = "left" if label.startswith("L_") else "right"
        return f"{cls._roi_name(label)}_{hemi}"

    @classmethod
    def _fsaverage_roi_vertices(cls) -> dict[str, np.ndarray]:
        """Map each ROI name (bare and ``_left``/``_right``) to fsaverage7 global
        vertex indices.

        Right-hemisphere vertices are offset by ``n_vertices`` so the indices
        address the stacked ``(2 * n_vertices, time)`` surface. The MNE
        background/unknown label (``???``) is excluded.
        """
        n_vertices = FSAVERAGE_SIZES["fsaverage7"]
        hemi_nodes: dict[str, np.ndarray] = {}
        for label in cls._read_mne_hcp_labels():
            if cls._roi_name(label.name) == "???":
                continue
            vertices = np.asarray(label.vertices, dtype=int)
            if label.hemi == "rh":
                vertices = vertices + n_vertices
            hemi_nodes[cls._hemi_roi_name(label.name)] = vertices
        return _with_bare_roi_names(hemi_nodes)

    @classmethod
    def _read_mne_hcp_labels(cls) -> list[tp.Any]:
        configured_dir = mne.get_config("SUBJECTS_DIR")
        if configured_dir is not None:
            subjects_dir = Path(configured_dir).expanduser()
        else:
            mne_data = mne.get_config("MNE_DATA", str(Path.home() / "mne_data"))
            subjects_dir = Path(mne_data).expanduser() / "subjects"
        if not (subjects_dir / "fsaverage").exists():
            mne.datasets.fetch_fsaverage(subjects_dir=subjects_dir, verbose=True)
        mne.datasets.fetch_hcp_mmp_parcellation(
            subjects_dir=subjects_dir,
            accept=True,
            verbose=True,
            combine=False,
        )
        return mne.read_labels_from_annot(
            "fsaverage",
            "HCPMMP1",
            hemi="both",
            subjects_dir=subjects_dir,
        )

    @classmethod
    def _cifti_roi_nodes(cls) -> dict[str, np.ndarray]:
        import hcp_utils as hcp

        keys_by_name: defaultdict[str, list[int]] = defaultdict(list)
        for key, label in hcp.mmp.labels.items():
            # hcp.mmp.labels also includes background/subcortical labels;
            # keep only cortical HCP-MMP parcels here.
            if label.startswith(("R_", "L_")):
                keys_by_name[cls._hemi_roi_name(label)].append(key)
        hemi_nodes = {
            name: np.nonzero(np.isin(hcp.mmp.map_all, keys))[0]
            for name, keys in keys_by_name.items()
        }
        return _with_bare_roi_names(hemi_nodes)

    def _roi_nodes(self, n_nodes: int) -> dict[str, np.ndarray]:
        if n_nodes == 2 * FSAVERAGE_SIZES["fsaverage7"]:
            return self._fsaverage_roi_vertices()
        if n_nodes == HCP_CIFTI_91K_SIZE:
            return self._cifti_roi_nodes()
        raise ValueError(
            "Unsupported GlasserProjector input with "
            f"{n_nodes} nodes. Expected CIFTI/HCP grayordinates "
            f"({HCP_CIFTI_91K_SIZE} nodes) or full fsaverage7 surface "
            f"({2 * FSAVERAGE_SIZES['fsaverage7']} nodes)."
        )


class CiftiRoiProjector(_RoiSubsetProjector):
    """Subset a CIFTI's grayordinates to Glasser cortical ROIs and/or subcortical
    structures (via ``hcp_utils``).

    CIFTI-only; expects 2-D ``(nodes, time)`` input.  Nodes are masked, not
    aggregated, so the output feature count depends on the selection. Requires
    ``hcp_utils`` for CIFTI structure definitions.

    Parameters
    ----------
    selected_rois : set[str]
        Any mix of Glasser cortical ROI names and subcortical structure names.
        Both accept a bare name (``"V1"``/``"thalamus"`` = both hemispheres)
        or a ``_left``/``_right`` suffix (``"V1_left"``, ``"thalamus_left"``); the
        hemisphere-less ``"brainstem"`` is bare only.  See :meth:`available_rois`,
        or pass the :data:`DYNAMIC_ROIS` cortical preset (41 visual areas).
    mode : "drop" | "zero" | "mean"
        ``"drop"`` returns only selected nodes; ``"zero"`` keeps the input shape
        and zeroes non-selected rows; ``"mean"`` collapses each selected ROI to
        its mean, returning one row per ROI (``(n_rois, time)``), ordered by ROI
        name (see :attr:`ordered_rois`).
    subset_size : int | None
        If set, randomly sample this many nodes from each selected ROI.
    subset_seed : int
        Random seed for subset sampling.

    Examples
    --------
    >>> CiftiRoiProjector(selected_rois={"V1", "thalamus_left"})
    """

    _roi_noun: tp.ClassVar[str] = "CIFTI regions"

    @classmethod
    def available_rois(cls) -> list[str]:
        """All accepted region names: Glasser cortical ROIs and subcortical structures."""
        return sorted(cls._cifti_nodes())

    @classmethod
    def _cifti_nodes(cls) -> dict[str, np.ndarray]:
        """Merged Glasser cortical + subcortical node-index map (91k grayordinates)."""
        import hcp_utils as hcp

        skip = {"cortex_left", "cortex_right", "cortex", "subcortical", "all"}
        all_idx = np.arange(HCP_CIFTI_91K_SIZE)
        subcortical = {
            key.lower(): all_idx[selector]  # e.g. "brainStem" -> "brainstem"
            for key, selector in hcp.struct.items()
            if key not in skip and not key.startswith("cortex")
        }
        return {
            **GlasserProjector._cifti_roi_nodes(),
            **_with_bare_roi_names(subcortical),
        }

    def _roi_nodes(self, n_nodes: int) -> dict[str, np.ndarray]:
        if n_nodes != HCP_CIFTI_91K_SIZE:
            raise ValueError(
                "CiftiRoiProjector requires CIFTI/HCP grayordinate input "
                f"({HCP_CIFTI_91K_SIZE} nodes), got {n_nodes}. Subcortical "
                "structures exist only in grayordinate space; for fsaverage "
                "surfaces use GlasserProjector."
            )
        return self._cifti_nodes()


# ---------------------------------------------------------------------------
# FmriExtractor
# ---------------------------------------------------------------------------


class FmriExtractor(BaseExtractor):
    """fMRI feature extraction with optional projection, signal cleaning,
    and caching to a NumPy memmap.

    Input: a volumetric image of shape [x, y, z, time] or a surface image of shape [n_vertices, time].

    Preprocessing pipeline (each step is optional):

    1. **Spatial smoothing** (``fwhm``):
       If active, smooths the image with an isotropic Gaussian kernel.

    2. **Spatial projection** (``projection``):
       If active, projects the data to an array [n_features, time].
       There are three projection types: SurfaceProjector (-> [n_vertices, time]),
       MaskProjector (-> [n_voxels, time]), and AtlasProjector (-> [n_parcels, time]).

    3. **Signal cleaning** (``cleaning``):
       If active, cleans the data using ``nilearn.signal.clean``.

    4. **Temporal resampling** (``frequency``):
       If active, resamples the data to the target frequency, using np.interp.

    Parameters
    ----------
    offset : float
        Seconds to shift TRs forward to align delayed BOLD response.
    projection : BaseFmriProjector | None
        Spatial projection config — one of:

        * ``SurfaceProjector(mesh="fsaverage5")``
        * ``MaskProjector(mask="mni152_gm", resolution=2)``
        * ``AtlasProjector(atlas="schaefer_2018", atlas_kwargs={"n_rois": 400})``
        * ``None`` — keep raw volumetric / surface data
    cleaning : FmriCleaner | None
        Signal cleaning config, passed to ``nilearn.signal.clean``.
        ``None`` skips all cleaning.
    frequency : ``"native"`` | float
        Target sampling frequency.
    padding : int | ``"auto"`` | None
        Pad 1-D+T data to a uniform voxel count across subjects.
    query : Query | None
        Per-event predicate selecting which fMRI variant(s) to load, evaluated
        directly on ``Fmri`` event objects. This is a deliberate subset of the
        pandas ``QueryEvents`` dialect: it supports ``space``, ``preproc``, and
        ``study`` string conditions with ``==``, ``!=``, ``in``, and ``not in``
        combined with ``and``/``or``/``not``. Referenced names are validated at
        construction, so typos fail fast — including in short-circuited
        branches. For richer filters, use a
        ``QueryEvents`` transform upstream.
    from_space, from_preproc
        Deprecated compatibility aliases for older configs. Prefer ``query``;
        legacy selector fields remain in cache UIDs so old configs can keep
        using their existing cache namespace while they migrate.
        ``from_space="auto"`` additionally re-enables the deprecated
        projection-aware space selection (SurfaceProjector prefers fsaverage,
        GlasserProjector prefers fsLR, others prefer MNI); it has no ``query``
        equivalent and will be removed in a future release.
    fwhm : float | None
        Full width at half maximum (in mm) for isotropic spatial smoothing
        via ``nilearn.image.smooth_img``. Applied after masking and before
        projection. ``None`` skips smoothing.
    store_dtype : {"float32", "float16"}, default="float32"
        Cache dtype. Reads always return float32.
    """

    requirements: tp.ClassVar[tp.Any] = ("nilearn",)
    offset: float = 0.0
    event_types: tp.Literal["Fmri"] = "Fmri"
    projection: BaseFmriProjector | None = None
    cleaning: FmriCleaner | None = FmriCleaner()
    frequency: tp.Literal["native"] | float = "native"
    padding: int | tp.Literal["auto"] | None = None
    query: base.Query | None = None
    _QUERY_FIELDS: tp.ClassVar[frozenset[str]] = frozenset({"space", "preproc", "study"})
    from_space: str | None = None
    from_preproc: str | tuple[str, ...] | None = None
    fwhm: float | None = None
    store_dtype: tp.Literal["float32", "float16"] = "float32"
    infra: MapInfra = MapInfra(
        timeout_min=120,
        cpus_per_task=10,
        version="2",
    )
    _padding: int | None = None
    _query_predicate: tp.Callable[[etypes.Event], bool] | None = pydantic.PrivateAttr(
        default=None
    )
    _effective_query: str | None = pydantic.PrivateAttr(default=None)
    _effective_auto_space: bool = pydantic.PrivateAttr(default=False)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self._migrate_legacy_selectors()
        self._get_query_predicate()
        if isinstance(self.padding, int):
            self._padding = self.padding
        if not self.projection and self.infra.folder is not None:
            logger.warning(
                f"{self.name}: caching volumetric fMRI data (projection=None)"
                " may consume significant disk space. Consider setting"
                " infra.folder=None if preprocessing speed is sufficient for your workflow."
            )

    def _exclude_from_cache_uid(self) -> list[str]:
        excluded = super()._exclude_from_cache_uid() + [
            "offset",
            "padding",
            "query",
        ]
        if self.projection is not None:
            excluded += [f"projection.{f}" for f in self.projection.after_cache_fields()]
        return excluded

    def _migrate_legacy_selectors(self) -> None:
        self._effective_query = self.query
        if self.from_space is None and self.from_preproc is None:
            return
        if self.query is not None:
            raise ValueError(
                "Use either query or the deprecated from_space/from_preproc, not both"
            )
        parts = []
        if self.from_preproc is not None:
            preprocs = (
                (self.from_preproc,)
                if isinstance(self.from_preproc, str)
                else self.from_preproc
            )
            if not preprocs:
                raise ValueError("from_preproc must not be empty")
            parts.append(
                f"preproc == {preprocs[0]!r}"
                if len(preprocs) == 1
                else f"preproc in {list(preprocs)!r}"
            )
        if self.from_space == "auto":
            self._effective_auto_space = True
        elif self.from_space is not None:
            parts.append(f"space == {self.from_space!r}")
        if parts:
            self._effective_query = " and ".join(parts)
        if self._effective_auto_space:
            warnings.warn(
                "FmriExtractor auto space selection (from_space='auto') is "
                "deprecated and will be removed in a future release; set query to "
                "select an explicit space instead.",
                FutureWarning,
                stacklevel=2,
            )
        if parts:
            warnings.warn(
                "FmriExtractor.from_space/from_preproc are deprecated; "
                "use query instead.",
                FutureWarning,
                stacklevel=2,
            )

    def _get_query_predicate(self) -> tp.Callable[[etypes.Event], bool] | None:
        if self._effective_query is None:
            self._query_predicate = None
            return None
        if self._query_predicate is None:
            self._query_predicate = eventquery.compile_event_query(
                self._effective_query, fields=self._QUERY_FIELDS
            )
        return self._query_predicate

    def _filter_fmri_events(self, fmri_events: list[etypes.Fmri]) -> list[etypes.Fmri]:
        """Apply ``query``, then deprecated ``from_space='auto'`` space selection."""
        candidates = fmri_events
        available_spaces = {e.space for e in candidates}
        available_preprocs = {e.preproc for e in candidates}
        predicate = self._get_query_predicate()
        if predicate is not None:
            fmri_events = [e for e in fmri_events if predicate(e)]
        if candidates and not fmri_events:
            query_ctx = f"query={self._effective_query!r} matched no fMRI events. "
            raise ValueError(
                f"{query_ctx}Available spaces: {available_spaces}; "
                f"available preprocs: {available_preprocs}"
            )
        spaces = {e.space for e in fmri_events}
        if len(spaces) <= 1:
            return fmri_events
        if not self._effective_auto_space:
            raise ValueError(
                f"Multiple spaces found ({spaces}), set FmriExtractor.query "
                "to select a single space explicitly"
            )
        # deprecated from_space='auto': projection-aware heuristic
        if self.projection is None:
            raise ValueError(
                f"from_space='auto' requires a projection to choose among "
                f"{spaces}. Set query to select an explicit space, or configure "
                "a projection."
            )
        fs = "fsaverage"
        if isinstance(
            self.projection, SurfaceProjector
        ) and self.projection.mesh.startswith(fs):
            candidate_spaces = [f"{fs}{n}" for n in range(3, 8)] + [fs]
        elif isinstance(self.projection, GlasserProjector):
            candidate_spaces = [
                "fsLR",
                "fsaverage",
                "fsaverage7",
            ]
        elif isinstance(self.projection, CiftiRoiProjector):
            # CIFTI-only: subcortical structures exist only in grayordinate space.
            candidate_spaces = ["fsLR"]
        else:
            candidate_spaces = ["MNI152NLin2009cAsym"] + [s for s in spaces if "MNI" in s]
        best = next((c for c in candidate_spaces if c in spaces), None)
        if best is None:
            raise ValueError(
                f"No matching space for projection={self.projection!r} among "
                f"{spaces}. Set query to select an explicit space."
            )
        return [e for e in fmri_events if e.space == best]

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        all_events: list[etypes.Fmri] = self._event_types_helper.extract(obj)  # type: ignore[assignment]
        events = self._filter_fmri_events(all_events)
        if self.padding == "auto":
            # for padding, we first need everything to be preprocessed
            # but we need on an object without padding since missing_default filling
            # will apply the extractor on 1 event, and we'll need the padding length for that
            self.infra.clone_obj(padding=None).prepare(events)
            feature_counts = (
                (
                    self.projection.apply_after_cache(ta.data)
                    if self.projection is not None
                    else ta.data
                ).shape[0]
                for ta in self._get_data(events)  # type: ignore
            )
            self._padding = max(feature_counts)
            # (recompute prepare to just fill the missing default value)
        super().prepare(events)

    @staticmethod
    def _resample_trs(
        data: np.ndarray, orig_tr: float, new_tr: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resample TRs (i.e. in the time dimension) using np.interp.

        Since np.interp does not extrapolate, we cannot resample beyond the original time range.
        This means we likely lose one TR (or a few) at the very end of the timeline. These
        "invalid" TRs repeat the last original TR to keep the output data shape consistent
        with the original duration.
        """
        voxel_dims, n_trs = data.shape[:-1], data.shape[-1]

        trs = np.arange(n_trs) * orig_tr
        new_trs = np.arange(0, trs[-1] + orig_tr - new_tr, step=new_tr)

        flat_data = data.reshape(-1, n_trs)
        resamp_data = np.stack(
            [np.interp(new_trs, trs, voxel, right=voxel[-1]) for voxel in flat_data],
            axis=0,
        )
        resamp_data = resamp_data.reshape(*voxel_dims, -1)

        # Evaluate how many TRs were dropped at the end because of no extrapolation
        n_new_trs_without_extrapolation = int(trs[-1] / new_tr) + 1
        dropped_trs = len(new_trs) - n_new_trs_without_extrapolation
        if dropped_trs > 0:
            msg = (
                f"{dropped_trs} invalid TR(s) at the end of the timeline due to resampling without"
                f" extrapolation from T={orig_tr:0.2f}s to T={new_tr:0.2f}s. These invalid TRs "
                "repeat the last original TR."
            )
            logger.warning(msg)

        return resamp_data, new_trs

    def _get_relevant_events(
        self,
        events: tp.Any,
        trigger: etypes.Event | None,
        *,
        start: float,
        duration: float,
    ) -> list[etypes.Event]:
        """Filter Fmri events by query/space, then delegate aggregation to base."""
        fmri_events = self._filter_fmri_events(
            self._event_types_helper.extract(events),  # type: ignore[arg-type]
        )
        return super()._get_relevant_events(
            fmri_events, trigger, start=start, duration=duration
        )

    def _preprocess_event(self, event: etypes.Fmri) -> FmriTimedArray:
        rec = event.read()
        space_dims = 3 if len(rec.shape) == 4 else 1

        if space_dims == 3 and event.mask_filepath is not None:
            rec = utils.get_masked_bold_image(rec, event.read_mask())

        # --- spatial smoothing ---
        if self.fwhm is not None:
            if space_dims != 3:
                raise ValueError(
                    f"Spatial smoothing (fwhm={self.fwhm}) requires volumetric "
                    f"(4-D) data, but got {len(rec.shape)}-D input."
                )
            from nilearn.image import smooth_img

            rec = smooth_img(rec, self.fwhm)

        # --- spatial projection ---
        header: dict[str, tp.Any] = {"preproc": event.preproc, "space": event.space}
        if self.projection is not None:
            data = self.projection.apply(rec)
            if isinstance(self.projection, SurfaceProjector):
                header["space"] = self.projection.mesh
        else:
            data = rec.get_fdata(dtype=np.float32)
            if space_dims == 3:
                header["affine"] = np.array(rec.affine, dtype=np.float64)

        # --- signal cleaning ---
        if self.cleaning is not None:
            data = self.cleaning.clean(data, t_r=1 / event.frequency)

        # --- temporal resampling ---
        if self.frequency not in ("native", event.frequency):
            orig_tr = 1 / event.frequency
            new_tr = 1 / float(self.frequency)
            data, _ = self._resample_trs(data, orig_tr, new_tr)

        freq = event.frequency if self.frequency == "native" else self.frequency
        return FmriTimedArray(
            data=data.astype(np.float32),
            frequency=freq,
            start=base._UNSET_START,
            duration=event.duration,
            header=header,
        )

    @infra.apply(
        item_uid=lambda e: e._splittable_event_uid(),
        exclude_from_cache_uid=_exclude_from_cache_uid,
    )
    def _get_data(self, events: list[etypes.Fmri]) -> tp.Iterable[TimedArray]:
        for event in tqdm(events, disable=len(events) < 2, desc="Computing fmri data"):
            ta = self._preprocess_event(event)
            if self.store_dtype == "float16":
                ta.data = quantize.Float16StoredArray(ta.data)  # type: ignore[assignment]
            yield ta

    def _get_timed_arrays(
        self, events: list[etypes.Fmri], start: float, duration: float
    ) -> tp.Iterable[TimedArray]:
        if self.padding == "auto" and self._padding is None:
            raise RuntimeError("Fmri.prepare needs to be called to compute auto padding")
        for event, ta in zip(events, self._get_data(events)):
            out = ta.copy(start=event.start - self.offset)
            # memmap I/O: time-crop before row-mask projection, with a one-volume
            # margin: overlap() snaps the crop to the volume grid, so cropping to
            # the exact window could leave the segment tensor (which rounds the
            # window again) one volume short, zero-filling its last slot
            margin = 1 / out.frequency
            out = out.overlap(start - margin, duration + 2 * margin)
            if self.projection is not None:
                out.data = self.projection.apply_after_cache(out.data)
            if self._padding is not None:
                shape = out.data.shape
                if out.data.ndim != 2:
                    raise ValueError(f"Only 1D+T FMRI can be padded, got {shape=}")
                pad = self._padding - shape[0]
                if pad < 0:
                    raise ValueError(f"Padding to {self._padding} but got {shape=}")
                out.data = np.pad(out.data, [(0, pad), (0, 0)])
            yield out


class ChannelPositions(BaseStatic):
    """Channel positions in 2D or 3D, extracted from a Raw object's mne.Info.

    3D positions (``n_spatial_dims=3``) are returned by default in MNE's **head coordinate
    frame**, which is defined by the LPA, RPA, and nasion fiducial landmarks (origin at the
    midpoint of LPA–RPA, x-axis toward RPA, y-axis toward nasion, z-axis upward). This holds
    regardless of whether positions come from a named standard montage or from the raw data's
    channel locations. MNE stores MEG sensor locations in the **device** (helmet) frame; they are
    mapped to the head frame with the recording's ``dev_head_t`` unless ``coord_frame="device"``.
    See https://mne.tools/stable/documentation/implementation.html#coordinate-systems for details.

    Note
    ----
    Temporary: this standalone extractor will be replaced by per-channel features computed by
    the neuro extractor itself, so that positions no longer need a separate extractor kept
    aligned with it.

    Parameters
    ----------
    neuro:
        Extractor that defines the preprocessing steps applied to the Raw objects.
        This can either be specified in the config, or built with the `build` method.
    n_spatial_dims: int
        Number of spatial dimensions (i.e. coordinates) to extract for each channel. For
        `n_spatial_dims=2`, the 2D projection of the channel positions as obtained through
        `mne.Layout` will be used. For `n_spatial_dims=3`, the 3D positions are extracted from
        a standard `mne.Montage` or from the recording's channel locations.
    layout_or_montage_name:
        Name of the Layout or Montage to use. See `mne.channels.read_layout()` for a list of valid
        layouts and `mne.channels.get_builtin_montages()` for standard montages. If not provided,
        the function will look for a layout in the `Raw.info` object or for a montage in the `Raw`
        object.
        **Note**: MNE's standard montages are only for EEG systems; MEG montages must be loaded from
        the raw data.
    include_ref_eeg:
        If True, additionally try to extract the position of the anode of bipolar EEG channel (e.g.
        for the channel name "P3-Cz", return position of both "P3" and "Cz"), yielding and output
        of shape (n_channels, n_spatial_dims * 2). If True, `event_types` must be one of
        Eeg or Ieeg.
    normalize:
        Normalization of each recording's channel positions, computed over its valid channels.
        ``"min_max"`` rescales each dimension separately to [0, 1], which distorts the geometry.
        ``"center_and_scale"`` subtracts the mean position and divides by
        ``sqrt(n_spatial_dims * mean squared norm)``, as in BrainOmni (arXiv:2505.18185), which
        preserves the geometry. ``None`` keeps 2D positions in the arbitrary units of the
        mne.Layout projection and 3D positions in meters (approximately in [-0.1, 0.1]). Booleans
        are accepted for backward compatibility: ``True`` is ``"min_max"`` and ``False`` is
        ``None``.
    factor:
        Factor to scale the channel positions by, after ``normalize``. E.g. set it to 10.0 to get
        3D coordinates in decimeters, which yields values approximately in the range [-1, 1].
    coord_frame:
        Frame of 3D MEG sensor positions (``mag``, ``grad`` and ``ref_meg`` channels read from the
        recording's channel locations); other channels are always in the head frame. ``"head"``
        maps MEG sensors to the head frame with each recording's ``dev_head_t`` (positions through
        the full transform, coil orientations through its rotation), so that they follow the head
        pose and share the frame of EEG electrodes. Recordings without ``dev_head_t`` stay in the
        device frame, with a warning, and MEG neuro caches written before neuralset stored
        ``dev_head_t`` raise an error. ``"device"`` keeps the frame of the MEG helmet, in which a
        sensor has the same coordinates in every recording of a system, wherever the head sits.
    zero_unknown:
        If True, channels of the recording without a position are filled with 0 instead of
        ``INVALID_VALUE``. Padding channels (absent from the recording) keep ``INVALID_VALUE``.
    """

    event_types: tp.Literal["MneRaw", "Meg", "Eeg", "Ieeg"] = "MneRaw"
    neuro: MneRaw | None = None

    n_spatial_dims: tp.Literal[2, 3] = 2
    layout_or_montage_name: str | None = None
    include_ref_eeg: bool = False
    normalize: tp.Literal["min_max", "center_and_scale"] | None = "min_max"
    factor: float = 1.0
    coord_frame: tp.Literal["head", "device"] = "head"
    zero_unknown: bool = False

    _neuro: MneRaw = pydantic.PrivateAttr()

    # Value to use for channels that are not found in the layout
    INVALID_VALUE: tp.ClassVar[float] = -0.1

    infra: MapInfra = MapInfra(version="1")

    @pydantic.field_validator("normalize", mode="before")
    @classmethod
    def _normalize_from_bool(cls, value: tp.Any) -> tp.Any:
        if isinstance(value, bool):
            return "min_max" if value else None
        return value

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)

        if self.neuro is not None:
            if self.event_types not in {"MneRaw", self.neuro.event_types}:
                msg = f"event_types={self.event_types} must match "
                msg += f"neuro.event_types={self.neuro.event_types}."
                raise ValueError(msg)

            eegs = {"Eeg", "Ieeg"}
            if self.include_ref_eeg and self.neuro.event_types not in eegs:
                msg = "include_ref_eeg=True is only supported for events_types "
                msg += f"Eeg and Ieeg, got {self.event_types}."
                raise ValueError(msg)
            if self.n_spatial_dims == 2 and isinstance(self.neuro, MegExtractor):
                raise NotImplementedError(
                    "n_spatial_dims=2 is not supported for MEG data. "
                )
            self._neuro = self.neuro

    def build(self, neuro: MneRaw) -> "ChannelPositions":
        config = self.model_dump()
        config["neuro"] = neuro
        if config.get("include_ref_eeg") and neuro.event_types not in {"Eeg", "Ieeg"}:
            logger.warning(
                "include_ref_eeg=True is not supported for event_types=%s; "
                "overriding to False.",
                neuro.event_types,
            )
            config["include_ref_eeg"] = False
        return self.__class__(**config)

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        events = self._event_types_helper.extract(obj)
        if not hasattr(self, "_neuro"):
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        self._neuro.prepare(events)  # Ensure the Raw objects have been precomputed
        super().prepare(events)

    def _get_layout_positions(self, ta: MneTimedArray) -> dict[str, list[float]]:
        if self.layout_or_montage_name is not None:
            layout = mne.channels.read_layout(self.layout_or_montage_name)
        else:
            try:
                layout = mne.find_layout(ta.to_info())
            except RuntimeError as err:
                msg = "No valid layout found. Please specify a layout to load with argument "
                msg += "`layout_name` or explicitly set a montage in the study class (e.g. with "
                msg += "`raw.set_montage()`)."
                raise ValueError(msg) from err

        mapping = {name: pos[:2].tolist() for name, pos in zip(layout.names, layout.pos)}
        return mapping

    def _get_ch_locs(self, ta: MneTimedArray) -> np.ndarray:
        """Channel ``loc`` arrays of a cached recording, of shape ``(n_channels, 12)``, with MEG
        sensors in the frame set by ``coord_frame``."""
        ch_locs = np.array(ta.header["ch_locs"], dtype=np.float64)
        if self.coord_frame == "device":
            return ch_locs
        # MNE stores the loc of MEG sensors in the device frame, and that of other
        # channels in the head frame; [0, 0, 0] positions are unknown
        moved = np.isin(ta.ch_types, ("mag", "grad", "ref_meg"))
        moved &= ~np.all(ch_locs[:, :3] == 0, axis=1)
        if not moved.any():
            return ch_locs
        if "dev_head_t" not in ta.header:
            raise ValueError(
                "The cached header of this MEG recording has no dev_head_t, likely "
                "because it was written before neuralset stored it, so its sensors "
                "cannot be mapped to the head frame. Recompute the neuro extractor "
                "cache (e.g. by changing its infra.version), or set "
                'coord_frame="device".'
            )
        if ta.header["dev_head_t"] is None:
            utils.warn_once(
                "MEG recording without dev_head_t: its sensor locations stay in the "
                "device frame."
            )
            return ch_locs
        trans = np.array(ta.header["dev_head_t"], dtype=np.float64)
        ch_locs[moved, :3] = mne.transforms.apply_trans(trans, ch_locs[moved, :3])
        ch_locs[moved, 3:] = mne.transforms.apply_trans(
            trans, ch_locs[moved, 3:].reshape(-1, 3), move=False
        ).reshape(-1, 9)
        return ch_locs

    def _get_positions_from_ch_locs(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> dict[str, list[float]]:
        """Extract 3D channel positions from cached ch_locs, filtering out zero positions."""
        if ch_locs is None:
            ch_locs = self._get_ch_locs(ta)
        mapping: dict[str, list[float]] = {}
        for i, name in enumerate(ta.ch_names):
            loc = ch_locs[i, :3]
            # [0, 0, 0] means the position is unknown. This shouldn't happen for
            # MEG sensors or when ch_locs are properly set, but we filter
            # defensively for robustness.
            if not np.all(loc == 0):
                mapping[name] = loc.tolist()
        if not mapping:
            raise RuntimeError(
                "No valid channel positions found in the cached TimedArray header. "
                "Please specify a layout_or_montage_name."
            )
        return mapping

    def _get_montage_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> dict[str, list[float]]:
        if self.layout_or_montage_name is not None:
            montage = mne.channels.make_standard_montage(self.layout_or_montage_name)
            native_head_t = mne.channels.compute_native_head_t(montage)
            ch_pos = montage.get_positions()["ch_pos"]
            # Standard montages shouldn't contain [0, 0, 0] positions, but we
            # filter defensively for consistency with _get_positions_from_ch_locs.
            mapping = {
                name: mne.transforms.apply_trans(native_head_t["trans"], pos).tolist()
                for name, pos in ch_pos.items()
                if not np.all(pos == 0)
            }
            if not mapping:
                raise RuntimeError(
                    "No valid montage positions found (all positions were zero). "
                    "Please check the montage name."
                )
            return mapping
        return self._get_positions_from_ch_locs(ta, ch_locs)

    def _compute_positions(
        self, ta: MneTimedArray, ch_locs: np.ndarray | None = None
    ) -> torch.Tensor:
        """Get scaled channel positions from a cached MneTimedArray.

        Parameters
        ----------
        ta :
            Cached recording.
        ch_locs :
            Output of ``self._get_ch_locs(ta)``, computed if not provided.

        Returns
        -------
        torch.Tensor :
            Positions for each channel, of shape (n_channels, n_spatial_dims). When including
            reference channel (self.include_ref_eeg is True), output shape is
            (n_channels, n_spatial_dims * 2) where each row contains the coordinates of the cathode
            channel followed by the coordinates of the anode.
        """
        pos_mapping: dict[str, list[float]] = {}
        is_meg = isinstance(self._neuro, MegExtractor)
        if self.n_spatial_dims == 2:
            pos_mapping = self._get_layout_positions(ta)
        elif self.n_spatial_dims == 3:
            if is_meg:
                pos_mapping = self._get_positions_from_ch_locs(ta, ch_locs)
            else:
                pos_mapping = self._get_montage_positions(ta, ch_locs)

        ta_ch_names = ta.ch_names
        ch_names: list[str] = []
        for ch_name in ta_ch_names:
            if self.include_ref_eeg:
                parts = ch_name.split("-", 1)
                ch_names.append(parts[0])
                ch_names.append(parts[1] if len(parts) == 2 else "")
            elif ch_name in pos_mapping:
                ch_names.append(ch_name)
            else:
                ch_names.append(ch_name.split("-")[0])
        valid_inds = [i for i, n in enumerate(ch_names) if n in pos_mapping]
        invalid_names = [n for n in ch_names if n and n not in pos_mapping]

        if not valid_inds:
            raise ValueError(
                f"No channel has valid positions: {ta_ch_names}. Positions come "
                f"from {self.layout_or_montage_name or 'the recording ch_locs'}; "
                "set layout_or_montage_name to a montage naming these channels, "
                "or to None to read them off the recording."
            )

        if len(valid_inds) < 0.1 * len(ch_names):
            unique_invalid_names = set(invalid_names)
            msg = f"Fewer than 10% of the channels have valid positions: {unique_invalid_names}."
            logger.warning(msg)

        positions = np.array(
            [
                (
                    pos_mapping[name]
                    if name in pos_mapping
                    else [np.nan] * self.n_spatial_dims
                )
                for name in ch_names
            ]
        )

        if self.normalize == "min_max":
            ptp = np.nanmax(positions, axis=0, keepdims=True) - np.nanmin(
                positions, axis=0, keepdims=True
            )
            if (ptp == 0.0).any():
                ptp[ptp == 0.0] = 1.0
            positions = (positions - np.nanmin(positions, axis=0, keepdims=True)) / ptp
        elif self.normalize == "center_and_scale":
            valid = ~np.isnan(positions).any(axis=1)
            positions -= positions[valid].mean(axis=0)
            sq_norm = (positions[valid] ** 2).sum(axis=1).mean()
            positions /= np.sqrt(self.n_spatial_dims * sq_norm)

        positions *= self.factor
        unknown_value = 0.0 if self.zero_unknown else self.INVALID_VALUE
        positions = np.nan_to_num(positions, nan=unknown_value)

        n_spatial_dims = self.n_spatial_dims
        if self.include_ref_eeg:
            n_spatial_dims *= 2  # type: ignore
            positions = positions.reshape(len(ta_ch_names), n_spatial_dims)

        channel_idx = self._neuro._get_channels(ta_ch_names)
        n_channels = max(self._neuro._channels.values()) + 1
        out = torch.full((n_channels, n_spatial_dims), self.INVALID_VALUE)
        out[channel_idx, :] = torch.from_numpy(positions).float()

        return out

    def _exclude_from_cache_uid(self) -> list[str]:
        ex = super()._exclude_from_cache_uid()
        if not hasattr(self, "_neuro"):
            raise RuntimeError("Should not happen")
        neuro_ex = self._neuro._exclude_from_cache_uid()
        return ex + [f"neuro.{n}" for n in neuro_ex]

    @infra.apply(
        item_uid=lambda e: str(e.study_relative_path()),
        exclude_from_cache_uid="method:_exclude_from_cache_uid",
    )
    def _get_data(self, events: list[etypes.MneRaw]) -> tp.Iterator[torch.Tensor]:
        if not hasattr(self, "_neuro"):
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        for ta in self._neuro._get_data(events):
            yield self._compute_positions(ta)

    def get_static(self, event: etypes.MneRaw) -> torch.Tensor:
        return next(self._get_data([event]))


class HrfConvolve(BaseExtractor):
    """
    Convolve the output of an extractor by the Hemodynamic Response Function.

    Note that this extractor does not support timelines with events.start < 0.
    Note that this is stored by timeline. If the events change in a timeline,
    e.g. by using different transform with a similar, then there will be a silent
    bug.

    Parameters
    ----------
    extractor: BaseExtractor
        the extractor used for feature extraction
    frequency: Literal["native"]
        The frequency of the cropped extractor. Must be "native". Never used
    """

    event_types: str | tuple[str, ...] = "Event"
    extractor: BaseExtractor
    offset: float = 0
    duration: pydantic.PositiveFloat | None = None
    frequency: pydantic.PositiveFloat
    infra: MapInfra = MapInfra(keep_in_ram=True)
    aggregation: tp.Literal["mean"] = "mean"
    _device: tp.Literal["auto", "cuda", "cpu"] = "auto"

    requirements: tp.ClassVar[tuple[str, ...]] = ("nilearn",)

    def model_post_init(self, log__: tp.Any) -> None:
        if self.infra.keep_in_ram is False and self.infra.folder is None:
            msg = "HrfConvolve requires a cache (folder=my/cache or keep_in_ram=True)."
            raise ValueError(msg)

        if self.extractor.frequency == 0:
            msg = "HrfConvolve cannot convolve an extractor with no time axis."
            raise ValueError(msg)
        self.event_types = self.extractor.event_types
        super().model_post_init(log__)

    def prepare(self, obj: tp.Any) -> None:
        from neuralset.events.utils import extract_events

        # Prepare low-level extractors
        self.extractor.prepare(obj)

        # Group events by timeline
        events = extract_events(obj, types=self._event_types_helper)
        timelines_dict = defaultdict(list)
        for event in events:
            timelines_dict[event.timeline].append(event)
        timelines = list(timelines_dict.values())

        # Cache prepare each hrf-convolved timeline
        self._get_data(timelines)

        # Populate shape
        self(timelines[0], 0, duration=0.001, trigger=timelines[0][0])

        # TODO store somewhere a hash of the timeline events to avoid
        # silent bugs, e.g. on subset of the timeline events?

    @infra.apply(item_uid=lambda tl_events: tl_events[0].timeline)
    def _get_data(self, timelines: list[list[etypes.Event]]) -> tp.Iterator[TimedArray]:
        for events in timelines:
            if any(ev.start < 0 for ev in events):
                raise ValueError("HrfConvolve does not support events with start<0")
            if len({ev.timeline for ev in events}) > 1:
                raise ValueError("events should be grouped by timeline.")

        if self.extractor._effective_frequency is None:
            raise ValueError("hrf.extractor must be prepared.")

        for events in timelines:
            from nilearn.glm.first_level.hemodynamic_models import spm_hrf

            # Get timeline duration
            duration = 0.0
            for event in events:
                event_stop = event.start + event.duration
                if event_stop > duration:
                    duration = event_stop

            # get all dynamic extractors
            TIME_LENGTH = 32.0
            feature_data = self.extractor(
                events, 0, duration + TIME_LENGTH, trigger=None
            ).float()

            # shapes
            *batch_dims, n_times = feature_data.shape
            feature_flat = feature_data.reshape(-1, n_times)  # (N, n_times)

            # compute HRF (numpy array)
            dt = 1.0 / (self.extractor._effective_frequency)
            hrf = spm_hrf(dt, oversampling=1, time_length=TIME_LENGTH)

            # hrf amplitude
            kernel = torch.from_numpy(hrf).float().view(1, 1, len(hrf))
            kernel = torch.flip(kernel, dims=[2])  # pytorch compute corr not conv

            device = self._device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            # full convolution: pad on left by len(hrf) - 1
            conv = torch.nn.functional.conv1d(
                feature_flat.unsqueeze(1).to(device),  # (N, 1, n_times)
                kernel.to(device),
                padding=len(hrf) - 1,
            )  # (N, 1, n_times + len(hrf) - 1)

            # crop back to original time
            data = conv.squeeze(1)  # (N, n_times)

            # restore original batch dims
            yield TimedArray(
                frequency=self.frequency,
                start=0,
                data=data.reshape(*batch_dims, -1).cpu().numpy(),
            )

    def _get_timed_arrays(
        self, events: list[etypes.Event], start: float, duration: float
    ) -> tp.Iterator[TimedArray]:
        if self.extractor._effective_frequency is None:
            raise ValueError("You must first hrf.prepare(events).")
        yield from self._get_data([events])
