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
import tempfile
import time
import typing as tp
import urllib.request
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
from neuralset.events import etypes, eventquery, fmri_derivatives

from . import batch_transforms
from .base import BaseExtractor

logger = logging.getLogger(__name__)
DataframeOrEventsOrSegments = (
    pd.DataFrame | tp.Sequence[etypes.Event] | ns.segments.SegmentList
)
BaselineMode = tp.Literal["mean", "ratio", "logratio", "percent", "zscore", "zlogratio"]
ChannelOrder = tp.Literal["unique", "per_recording"]

FSAVERAGE_SIZES = {
    "fsaverage3": 642,
    "fsaverage4": 2562,
    "fsaverage5": 10242,
    "fsaverage6": 40962,
    "fsaverage7": 163842,
}
HCP_CIFTI_91K_SIZE = 91282
_CIFTI_91K_STRUCTURES = {  # grayordinate rows, as in hcp_utils.struct
    "cortex_left": slice(0, 29696),
    "cortex_right": slice(29696, 59412),
    "subcortical": slice(59412, HCP_CIFTI_91K_SIZE),
    "accumbens_left": slice(59412, 59547),
    "accumbens_right": slice(59547, 59687),
    "amygdala_left": slice(59687, 60002),
    "amygdala_right": slice(60002, 60334),
    "brainstem": slice(60334, 63806),
    "caudate_left": slice(63806, 64534),
    "caudate_right": slice(64534, 65289),
    "cerebellum_left": slice(65289, 73998),
    "cerebellum_right": slice(73998, 83142),
    "diencephalon_left": slice(83142, 83848),
    "diencephalon_right": slice(83848, 84560),
    "hippocampus_left": slice(84560, 85324),
    "hippocampus_right": slice(85324, 86119),
    "pallidum_left": slice(86119, 86416),
    "pallidum_right": slice(86416, 86676),
    "putamen_left": slice(86676, 87736),
    "putamen_right": slice(87736, 88746),
    "thalamus_left": slice(88746, 90034),
    "thalamus_right": slice(90034, HCP_CIFTI_91K_SIZE),
}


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


class _ChannelSlots:
    """Layout of a recording's channels onto the channel axis of the output tensor.

    Mixed into the extractors that scatter one recording at a time into a
    study-wide channel axis, so that they cannot drift apart.
    """

    channel_order: ChannelOrder

    _channels: dict[str, int]
    _max_recording_channels: int

    def _update_channels(self, ch_names: list[str]) -> None:
        """Register one recording's channels in the study-wide name map.

        ``_channels`` numbers each distinct name once, e.g. recordings
        ``[a, b, c]`` then ``[c, d]`` give ``{a: 0, b: 1, c: 2, d: 3}``. It is
        the channel-axis layout under ``"unique"`` only: ``"per_recording"``
        slots are positional (see :meth:`_get_channels`).
        """
        for ch in ch_names:
            if ch not in self._channels:
                self._channels[ch] = len(self._channels)
        self._max_recording_channels = max(self._max_recording_channels, len(ch_names))

    def _get_channels(self, ch_names: list[str]) -> list[int]:
        if not self._channels:
            self._update_channels(ch_names)
        if self.channel_order == "per_recording":
            return list(range(len(ch_names)))
        channels = self._channels  # one pydantic private-attribute read
        try:
            channel_idx = [channels[ch] for ch in ch_names]
        except KeyError as e:
            msg = f"Channel {e} not found in the channel mapping, likely because "
            msg += "this dataset contains recordings with different sets of channel "
            msg += "names. Try calling self.prepare on the whole events dataframe."
            raise KeyError(msg) from e
        return channel_idx

    def _n_channel_slots(self, n_recording_channels: int) -> int:
        """Width of the channel axis for a recording with ``n_recording_channels``."""
        if self.channel_order == "per_recording":
            return n_recording_channels
        return len(self._channels)

    def _slot_channels(self, tdata: TimedArray, ch_names: list[str]) -> TimedArray:
        """``tdata`` with its channels scattered onto the output channel axis."""
        channel_idx = self._get_channels(ch_names)  # before slots: registers channels
        shape = (self._n_channel_slots(len(ch_names)),) + tdata.data.shape[1:]
        out = np.zeros(shape, dtype=np.float32)
        out[channel_idx, ...] = tdata.data
        return TimedArray(frequency=tdata.frequency, start=tdata.start, data=out)

    def _max_channel_slots(self) -> int:
        """Widest first output axis over the recordings passed to ``prepare``."""
        if self.channel_order == "per_recording":
            return self._max_recording_channels
        return len(self._channels)

    def collate(self, outputs: batch_transforms.Outputs) -> dict[str, torch.Tensor]:
        if self.channel_order == "per_recording":  # side outputs: by subclasses
            outputs = outputs | batch_transforms.Padding(dim=0).run({"": outputs[""]})
        return super().collate(outputs)  # type: ignore[misc]


class MneRaw(_ChannelSlots, BaseExtractor):
    """
    Feature extractor for raw MNE data files.

    This class handles loading, preprocessing, and caching of continuous MNE
    raw recordings. Extractor preparation and caching are executed with extractor.prepare()

    The steps of preprocessing, if specified, are ordered as follows:
    1. Channel selection
    2. Drop bad channels
    3. Replacing non-finite values (``fill_non_finite``)
    4. Applying projectors
    5. Referencing (Bipolar, Car, None)
    6. Notch filtering
    7. Band-pass filtering
    8. Hilbert transform
    9. Resampling
    10. Scaling
    11. Baseline correction (applied on segments)
    12. Clamp (applied on segments)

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
        skips only the offending cutoff(s), applying the other one. Only for
        ``filter_method="fir"``.
    filter_method : {"fir", "iir"}, default="fir"
        ``"fir"``: MNE's default FIR design. ``"iir"``: a zero-phase IIR
        (forward-backward, MNE ``phase="zero"``) designed from ``iir_params``,
        which needs no minimum recording length, so every recording gets the same
        cutoffs.
    iir_params : dict, optional
        MNE ``iir_params`` for ``filter_method="iir"``, e.g. ``{"order": 3,
        "ftype": "butter", "output": "sos"}`` (MNE's default when None: order 4).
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
        If a float, non-finite values (NaN / +inf / -inf) are replaced with this
        value and a warning is logged, right after channel selection (before
        filtering or resampling, which would spread each of them over many
        samples), and again after preprocessing.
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
    channel_order : {"unique", "per_recording"}, default="unique"
        How each recording's channels are laid out on the channel axis.

        * ``"unique"``: one slot per distinct channel name in the study, so the
          axis is the union of all recordings. Channels shared across
          recordings land on the same slot, at the cost of an axis that grows
          with the number of subjects and is mostly zeros for each of them.
          Required by fixed-width models.
        * ``"per_recording"``: slot ``i`` holds the ``i``-th picked channel of
          the recording being extracted, so the axis is as wide as that
          recording. :meth:`collate` zero-pads a batch to its widest item, so
          batches grouped by subject carry no padding. Both the width and the
          channel identity of a slot vary across recordings: the model must
          accept a varying channel count and be given ``channel_positions`` (or
          a per-subject layer) to tell channels apart.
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
    filter_method: tp.Literal["fir", "iir"] = "fir"
    iir_params: dict[str, tp.Any] | None = None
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
    channel_order: ChannelOrder = "unique"
    allow_maxshield: bool = False

    _channels: dict[str, int] = {}
    _max_recording_channels: int = 0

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
            self.extract(
                events[0], start=events[0].start, duration=0.001, trigger=events[0]
            )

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

        # before any filter or resampling, which spread each NaN over many samples
        self._fill_non_finite(raw, event)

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
            raw = self._band_filter(
                raw,
                self.filter,
                self.on_filter_too_long,
                self.mne_cpus,
                self.filter_method,
                self.iir_params,
            )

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

        self._fill_non_finite(raw, event)  # values made non-finite by the steps above

        ta = MneTimedArray.from_native(raw)
        ta.header.update(_scaler_header(scaler))
        return ta

    def _fill_non_finite(self, raw: mne.io.Raw, event: etypes.MneRaw) -> None:
        """Replace non-finite values of ``raw`` with ``fill_non_finite`` (in place)."""
        if self.fill_non_finite is None:
            return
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
        if self.clamp is not None:
            tdata.data = np.clip(tdata.data, a_min=-self.clamp, a_max=self.clamp)
        timed_out = self._slot_channels(tdata, ch_names)
        timed_out.start -= self.offset
        return timed_out

    @staticmethod
    def _notch_filter(
        raw: mne.io.Raw, notch_filter: float | list[float], mne_cpus: int | None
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

    @staticmethod
    def _band_filter(
        raw: mne.io.Raw,
        freqs: tuple[float | None, float | None],
        on_too_long: tp.Literal["raise", "drop"],
        mne_cpus: int | None,
        method: tp.Literal["fir", "iir"],
        iir_params: dict[str, tp.Any] | None,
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
        if method == "iir":
            if l_freq is None and h_freq is None:
                return raw
            # zero-phase (forward-backward) IIR: no minimum length, no dropped cutoff
            return raw.filter(
                l_freq,
                h_freq,
                picks="all",
                method="iir",
                iir_params=None if iir_params is None else dict(iir_params),
                phase="zero",
                skip_by_annotation=skip_by_annotation,
                n_jobs=mne_cpus,
                verbose=False,
            )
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
            if on_too_long == "raise":
                raise ValueError(
                    f"filter=({l_freq}, {h_freq}): {culprits} longer than the "
                    f"{n_times / sfreq:.1f} s longest contiguous segment of "
                    f"{raw!r}; the result would be dominated by edge artifacts. "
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
                raw,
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
            n_jobs=mne_cpus,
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


class SpikesExtractor(_ChannelSlots, BaseExtractor):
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
    channel_order : {"unique", "per_recording"}, default="unique"
        Channel-axis layout, see :class:`MneRaw`.
    """

    event_types: tp.Literal["Spikes"] = "Spikes"
    frequency: tp.Literal["native"] | float = "native"
    offset: float = 0.0
    baseline: tuple[float, float] | None = None
    scaler: None | tp.Literal["RobustScaler", "StandardScaler"] = None
    store_dtype: tp.Literal["float32", "float16"] = "float32"
    scale_factor: float | None = None
    clamp: float | None = None
    channel_order: ChannelOrder = "unique"

    requirements: tp.ClassVar[tp.Any] = ("h5py",)

    infra: MapInfra = MapInfra(
        timeout_min=120,
        cpus_per_task=10,
        version="1",
    )

    _channels: dict[str, int] = {}
    _max_recording_channels: int = 0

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
            self.extract(
                events[0], start=events[0].start, duration=0.001, trigger=events[0]
            )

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
        item_uid=lambda e: e.study_relative_path(),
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
        if self.clamp is not None:
            tdata.data = np.clip(tdata.data, a_min=-self.clamp, a_max=self.clamp)
        timed_out = self._slot_channels(tdata, ch_names)
        timed_out.start -= self.offset
        return timed_out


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
    max_distance: float | None, default=None
        Maximum source-detector distance for channel selection. Channels with
        distances above it are excluded; with ``distance_threshold``, a band.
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
    max_distance: float | None = None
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

        # no fill before optical density: a constant intensity sample gives an
        # infinite optical density, which TDDR spreads over the whole channel

        if self.distance_threshold is not None or self.max_distance is not None:
            dists = mne.preprocessing.nirs.source_detector_distances(raw.info)
            if np.isnan(dists).any():
                msg = "Some or all distances are nan, please fix montage information."
                raise ValueError(msg)
            keep = np.ones(len(dists), dtype=bool)
            if self.distance_threshold is not None:
                keep &= dists > self.distance_threshold
            if self.max_distance is not None:
                keep &= dists < self.max_distance
            picks = compress(raw.ch_names, keep)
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
            raw = self._band_filter(
                raw,
                self.filter,
                self.on_filter_too_long,
                self.mne_cpus,
                self.filter_method,
                self.iir_params,
            )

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

        # non-finite intensities, or zero ones, leave non-finite channels
        self._fill_non_finite(raw, event)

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
    confounds: tp.Literal["friston24"] | None
        Head-motion regressors removed with the cleaning: C-PAC's 24 (Friston-24), from
        the motion parameters next to the BOLD file (its confounds table, or HCP's
        ``Movement_Regressors.txt``).
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    standardize: tp.Literal["zscore_sample", "zscore", "psc"] | bool = "zscore_sample"
    detrend: bool = True
    high_pass: float | None = None
    low_pass: float | None = None
    filter: tp.Literal["butterworth", "cosine"] | None = None
    ensure_finite: bool = True
    confounds: tp.Literal["friston24"] | None = None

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

    def clean(
        self, data: np.ndarray, t_r: float, event: etypes.Fmri | None = None
    ) -> np.ndarray:
        """``nilearn.signal.clean`` of ``data`` (features x time); ``confounds`` needs the
        recording's ``event``.
        """
        confounds = None
        if self.confounds is not None:
            if event is None:
                raise ValueError(
                    f"confounds={self.confounds!r} needs the recording's event"
                )
            confounds = _friston24(
                fmri_derivatives.motion_filepath(event), data.shape[-1]
            )
        filter_, high_pass = self.filter, self.high_pass
        if (
            self.detrend
            or self.standardize
            or self.ensure_finite
            or (self.high_pass is not None)
            or (self.low_pass is not None)
            or (confounds is not None)
        ):
            import nilearn.signal

            if confounds is not None and filter_ == "cosine" and high_pass is not None:
                # nilearn drops all its cosine terms if one resembles a confound
                frame_times = np.arange(data.shape[-1]) * t_r
                drift = nilearn.signal.create_cosine_drift(high_pass, frame_times)
                confounds = np.hstack([confounds, drift[:, :-1]])  # minus the constant
                filter_, high_pass = None, None
            data = data.T  # set time as first dim
            shape = data.shape
            data = nilearn.signal.clean(
                data.reshape(shape[0], -1),
                t_r=t_r,
                standardize=self.standardize,
                high_pass=high_pass,
                low_pass=self.low_pass,
                filter=filter_ if filter_ is not None else False,
                detrend=self.detrend,
                ensure_finite=self.ensure_finite,
                confounds=confounds,
            )
            data = data.reshape(shape).T
        return data


# the 6 rigid-body parameters in a confounds table
_MOTION_COLUMNS = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def _friston24(filepath: Path, n_volumes: int) -> np.ndarray:
    """C-PAC's 24 motion regressors (volumes x 24): the 6 rigid-body parameters x(t),
    x(t)^2, x(t-1), x(t-1)^2, with x(-1) = 0. HCP's rotations are in degrees and
    the confounds tables' in radians: a scale, which regression ignores.
    """
    if filepath.suffix == ".tsv":
        motion = pd.read_csv(filepath, sep="\t")[_MOTION_COLUMNS].to_numpy(float)
    else:
        motion = np.loadtxt(filepath, ndmin=2)[:, :6]
    if motion.shape != (n_volumes, 6) or not np.isfinite(motion).all():
        raise ValueError(
            f"{filepath}: {motion.shape} motion parameters for {n_volumes} volumes"
        )
    lagged = np.vstack([np.zeros((1, 6)), motion[:-1]])
    return np.hstack([motion, motion**2, lagged, lagged**2])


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
            return data if mask.all() else data[mask, :]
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


class CiftiProjector(_RoiSubsetProjector):
    """Subset a CIFTI's grayordinates to Glasser cortical ROIs and/or CIFTI
    structures (cortex, subcortical, or a single subcortical structure).

    CIFTI-only; expects 2-D ``(nodes, time)`` input.  Nodes are masked, not
    aggregated, so the output feature count depends on the selection. Glasser
    ROI names require ``hcp_utils``; structure names do not.

    Parameters
    ----------
    selected_rois : set[str]
        Any mix of Glasser cortical ROI names and structure names.
        Both accept a bare name (``"V1"``/``"thalamus"``/``"cortex"`` = both
        hemispheres) or a ``_left``/``_right`` suffix (``"V1_left"``,
        ``"thalamus_left"``); the hemisphere-less ``"brainstem"`` and
        ``"subcortical"`` (all non-cortical grayordinates, including brainstem and
        cerebellum) are bare only.  See :meth:`available_rois`, or pass the
        :data:`DYNAMIC_ROIS` cortical preset (41 visual areas).
    mode : "drop" | "zero" | "mean"
        ``"drop"`` returns only selected nodes; ``"zero"`` keeps the input shape
        and zeroes non-selected rows; ``"mean"`` collapses each selected ROI to
        its mean, returning one row per ROI (``(n_rois, time)``), ordered by ROI
        name (see :attr:`ordered_rois`).
    subset_size : int | None
        If set, randomly sample this many nodes from each selected ROI.
    subset_seed : int
        Random seed for subset sampling.
    standard_order : bool
        Before caching, sort each subcortical structure's voxels by k, then j,
        then i, as HCP's and recent fMRIPrep's files do (fMRIPrep 20.2 sorts them
        by i, then j, then k), so that a row is the same voxel in every file.

    Examples
    --------
    >>> CiftiProjector(selected_rois={"cortex"})
    >>> CiftiProjector(selected_rois={"V1", "thalamus_left"})
    """

    standard_order: bool = False
    _roi_noun: tp.ClassVar[str] = "CIFTI regions"

    def standard_rows(self, filepath: str) -> np.ndarray | None:
        """Rows of the CIFTI 91k file ``filepath`` in the ``standard_order``;
        None without it."""
        if not self.standard_order:
            return None
        import nibabel

        brain_models = nibabel.load(filepath).header.get_axis(1)  # type: ignore[attr-defined]
        structures = [rows for _, rows, _ in brain_models.iter_structures()]
        layout = [s.indices(len(brain_models))[:2] for s in structures]
        expected = [
            (s.start, s.stop)
            for name, s in _CIFTI_91K_STRUCTURES.items()
            if name != "subcortical"
        ]
        if layout != expected:
            raise ValueError(
                f"{filepath} does not hold the CIFTI 91k grayordinates: structures "
                f"at rows {layout}, expected {expected}"
            )
        rows = np.arange(HCP_CIFTI_91K_SIZE)
        for structure in structures[2:]:  # after the two cortices
            voxels = brain_models.voxel[structure]
            order = np.lexsort((voxels[:, 0], voxels[:, 1], voxels[:, 2]))
            rows[structure] = structure.start + order
        return rows

    @classmethod
    def available_rois(cls) -> list[str]:
        """All accepted region names: Glasser cortical ROIs and CIFTI structures."""
        return sorted(cls._cifti_nodes())

    @staticmethod
    def _structure_nodes() -> dict[str, np.ndarray]:
        rows = np.arange(HCP_CIFTI_91K_SIZE)
        return _with_bare_roi_names(
            {name: rows[selector] for name, selector in _CIFTI_91K_STRUCTURES.items()}
        )

    @classmethod
    def _cifti_nodes(cls) -> dict[str, np.ndarray]:
        """Merged Glasser cortical + structure node-index map (91k grayordinates)."""
        return {**GlasserProjector._cifti_roi_nodes(), **cls._structure_nodes()}

    def _roi_nodes(self, n_nodes: int) -> dict[str, np.ndarray]:
        if n_nodes != HCP_CIFTI_91K_SIZE:
            raise ValueError(
                "CiftiProjector requires CIFTI/HCP grayordinate input "
                f"({HCP_CIFTI_91K_SIZE} nodes), got {n_nodes}. Subcortical "
                "structures exist only in grayordinate space; for fsaverage "
                "surfaces use GlasserProjector."
            )
        structures = self._structure_nodes()
        if self.selected_rois <= structures.keys():
            return structures
        return self._cifti_nodes()


# ---------------------------------------------------------------------------
# CIFTI -> parcels
# ---------------------------------------------------------------------------

_PARCELLATION_CACHE = base.CACHE_FOLDER / "parcellations"


def _fetch_atlas_file(url: str, filename: str) -> str:
    """Download a pinned atlas file once into the parcellation cache."""
    _PARCELLATION_CACHE.mkdir(parents=True, exist_ok=True)
    destination = _PARCELLATION_CACHE / filename
    if not destination.exists():
        logger.info("Fetching atlas %s -> %s", url, destination)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".part",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
        try:
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(destination)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise ValueError(
                f"Failed to download atlas from {url}. "
                f"Pre-fetch it into {_PARCELLATION_CACHE} on a networked node."
            ) from exc
    return str(destination)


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
        * ``CiftiProjector(selected_rois={"cortex"})``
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
        elif isinstance(self.projection, CiftiProjector):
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

    def _filter_events(self, events: list[etypes.Event]) -> list[etypes.Event]:
        return self._filter_fmri_events(events)  # type: ignore[arg-type,return-value]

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
            elif isinstance(self.projection, CiftiProjector):
                rows = self.projection.standard_rows(str(event.filepath))
                if rows is not None:
                    data = data[rows]
        else:
            data = rec.get_fdata(dtype=np.float32)
            if space_dims == 3:
                header["affine"] = np.array(rec.affine, dtype=np.float64)

        # --- signal cleaning ---
        if self.cleaning is not None:
            data = self.cleaning.clean(data, t_r=1 / event.frequency, event=event)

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


class SampleTimes(BaseExtractor):
    """Time in seconds of each sample that ``neuro`` returns for a segment.

    The time counterpart of :class:`~neuralset.extractors.ChannelPositions`: it lets a
    model place each sample at its own time, also when recordings of different
    rates share a batch (``frequency="native"`` over studies with different TRs).
    ``neuro`` is an :class:`FmriExtractor` for now, set in the config or with
    :meth:`build`. ``frequency`` and ``allow_missing`` must be ``neuro``'s, and
    ``neuro`` needs a ``Padding()`` batch transform when windows of different lengths
    share a batch. Without ``neuro``, at a float ``frequency``, every sample of the
    segment is real, whatever its events: the times of an extractor reading segments
    of several durations at that rate (e.g. stimuli), padded at collation.

    A segment gives a ``(time, 2)`` tensor, one row per sample of ``neuro``'s output:
    the sample's time relative to the segment start, in the segment's clock
    (``neuro.offset`` included, with the same nearest-sample rounding as ``neuro``),
    and ``1`` for a sample of the recording, ``0`` otherwise. Collation pads
    shorter segments with zero rows, flagged as padding.
    """

    event_types: tp.Literal["Fmri"] = "Fmri"
    frequency: tp.Literal["native"] | float = "native"
    neuro: FmriExtractor | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.neuro is None:
            return
        for field in ("frequency", "allow_missing"):
            if getattr(self, field) != getattr(self.neuro, field):
                raise ValueError(
                    f"SampleTimes.{field}={getattr(self, field)!r} must be its neuro "
                    f"extractor's ({getattr(self.neuro, field)!r})"
                )

    def build(self, neuro: FmriExtractor) -> tp.Self:
        """Read ``neuro``'s samples, at its ``frequency`` and ``allow_missing``."""
        config = self.model_dump()
        config.update(
            neuro=neuro, frequency=neuro.frequency, allow_missing=neuro.allow_missing
        )
        return self.__class__(**config)

    def _neuro(self) -> FmriExtractor:
        if self.neuro is None:
            raise ValueError(
                "The neuro extractor is not set. Either set it in the config or call build."
            )
        return self.neuro

    def prepare(self, obj: DataframeOrEventsOrSegments) -> None:
        if self.neuro is None:
            return
        # nothing to cache: one call sets the shape of the allow_missing default
        events = self._neuro()._filter_fmri_events(
            self._event_types_helper.extract(obj)  # type: ignore[arg-type]
        )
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
        return self._neuro()._get_relevant_events(
            events, trigger, start=start, duration=duration
        )

    def _get_timed_arrays(  # type: ignore[override]
        self, events: list[etypes.Fmri], start: float, duration: float
    ) -> tp.Iterable[TimedArray]:
        offset = self._neuro().offset
        for event in events:
            rate = event.frequency
            orig_tr = 1 / event.frequency
            # assumes the event's duration spans its volumes, as Fmri fills it in
            times = np.arange(base.Frequency(rate).to_ind(event.duration)) * orig_tr
            valid = np.ones_like(times)
            if self.frequency not in ("native", event.frequency):
                # FmriExtractor._resample_trs's grid, so both have one length
                rate = float(self.frequency)
                resampled = np.arange(0, times[-1] + orig_tr - 1 / rate, step=1 / rate)
                valid = (resampled <= times[-1]).astype(float)
                times = resampled
            recording_start = event.start - offset
            data = np.stack([recording_start + times - start, valid]).astype(np.float32)
            timed = TimedArray(data=data, frequency=rate, start=recording_start)
            yield timed.overlap(start, duration)

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        if self.neuro is None:
            if self.frequency == "native":
                raise ValueError("SampleTimes without neuro needs a float frequency")
            samples = base.Frequency(self.frequency).to_ind(duration)
            times = torch.arange(samples, dtype=torch.float32) / self.frequency
            return {"": torch.stack([times, torch.ones_like(times)], dim=1)}
        # samples first
        return {"": super().extract(events, start, duration, trigger)[""].T}

    def collate(self, outputs: batch_transforms.Outputs) -> dict[str, torch.Tensor]:
        return super().collate(batch_transforms.Padding(dim=0).run(outputs))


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
        self.extract(timelines[0], 0, duration=0.001, trigger=timelines[0][0])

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
