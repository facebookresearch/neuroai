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
from types import SimpleNamespace

import mne
import mne.baseline  # type: ignore
import nibabel
import numpy as np
import pandas as pd
import pydantic
import scipy.signal
import sklearn.preprocessing
import torch
from exca import MapInfra
from exca.cachedict import DumpContext
from exca.helpers import DiscriminatedModel
from mne._fiff.pick import _VALID_CHANNEL_TYPES  # type: ignore
from mne.annotations import _annotations_starts_stops  # type: ignore
from scipy.sparse import csr_matrix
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
    """Start and duration of the overlap of two windows (duration 0 if disjoint)."""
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

    Cached in place of a FIF, avoiding its 1-3 s open overhead per recording
    (seek/decompress).
    """

    header: dict[str, tp.Any]  # always set by from_native / __load_from_info__

    @classmethod
    def from_native(cls, raw: mne.io.Raw, start: float | None = None) -> "MneTimedArray":
        """Build from an mne.io.Raw, extracting channel header.

        Parameters
        ----------
        raw : mne.io.Raw
        start : float, optional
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


class RawTransform(base.BaseModel):
    """A function applied to a loaded MNE ``Raw``, as ``name(raw, **params) -> raw``.

    Parameters
    ----------
    name : str
        Dotted import path of a module-level function (e.g.
        ``"mne.preprocessing.compute_current_source_density"``), resolved when
        the config is built.  To apply a ``Raw`` method, wrap it in a function.
    params : dict, default={}
        Keyword arguments passed to the function.
    code_hash : str
        Hash of the function's source code, recomputed on validation whatever
        value is passed.  It is part of the extractor's cache uid, so editing
        the function re-runs the extraction; editing the helpers it calls does
        not, so bump the extractor's ``infra.version`` after those.  Functions
        without Python source (builtins, C extensions) hash their ``name``.
    """

    name: str
    params: dict[str, tp.Any] = {}
    code_hash: str = ""
    _fn: tp.Callable[..., tp.Any] = pydantic.PrivateAttr()

    @pydantic.model_validator(mode="after")
    def _resolve(self) -> "RawTransform":
        self._fn = pydantic.TypeAdapter(pydantic.ImportString).validate_python(self.name)
        try:
            source = inspect.getsource(self._fn)
        except (OSError, TypeError):  # no Python source: see code_hash
            source = self.name
        self.code_hash = hashlib.sha256(source.encode()).hexdigest()[:12]
        return self

    def __call__(self, raw: mne.io.Raw) -> mne.io.Raw:
        out = self._fn(raw, **self.params)
        if out is None:
            raise TypeError(f"raw_preprocessing {self.name} returned None")
        return out


class BaseReference(DiscriminatedModel, discriminator_key="name"):
    """Base class for MNE referencing schemes.

    Subclasses must implement :meth:`apply`.
    """

    def apply(self, raw: mne.io.Raw) -> mne.io.Raw:
        raise NotImplementedError


class BipolarReference(BaseReference):
    """Bipolar reference via explicit or auto-derived anode/cathode pairs.

    Explicit ``anodes`` and ``cathodes`` go to ``mne.set_bipolar_reference`` as
    given; without them, pairs are derived from adjacent contacts on the same probe
    (see Notes).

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
    Auto-derivation (no anodes/cathodes) requires sEEG-only channels: pairs are
    derived from every channel of ``ch_types``, so mixed types (e.g. sEEG + ECoG)
    would pair across them whenever the names share a nonnumeric prefix. It expects
    ``raw.ch_names`` ordered by probe with ascending contact numbers, each name
    being the probe label followed by the contact position, e.g.::

        ['OF1', 'OF2', ..., 'OF14', 'H1', 'H2', ..., 'H15', ...]

    Cross-probe pairs are skipped; if the neighboring contact is missing (e.g.
    rejected before referencing), the next available contact on the same probe is
    used instead.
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
            "Bipolar pairs assume raw.ch_names ordered by probe with ascending contact "
            "numbers, each name being the probe label followed by the contact number."
        )
        logger.warning(
            "Bipolar pairs take the closest remaining contact on the probe: a missing "
            "neighbor (e.g. rejected before referencing) is replaced by the next one."
        )
        anodes = reference_ch[0:-1]
        cathodes = reference_ch[1:]
        to_del = []
        # same probe only: HA 5-HA 7 if HA 6 is off, not HA 5-FA 6 or RT2c 2-RT1c 1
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
        # per type, not ch_type=eligible: a list averages the union (mne-python#13913)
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
            msg = f"Channel {e} not in the channel mapping: its recording has channels "
            msg += "unseen by prepare. Call prepare on all the events, or set "
            msg += "channel_order='per_recording'."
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
    Feature extractor for continuous MNE raw recordings.

    Preprocessing steps, if specified, run in this order:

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
    11. Scale factor (applied on segments)
    12. Baseline correction (applied on segments)
    13. Clamp (applied on segments)

    Parameters
    ----------
    baseline : tuple of float, optional
        Baseline correction window ``(start, end)``, in seconds relative to the
        **beginning of the analysis window**, unlike MNE's baseline, which is
        relative to the epoch onset.
    baseline_mode : {"mean", "ratio", "logratio", "percent", "zscore", "zlogratio"}, default="mean"
        Baseline correction mode passed to ``mne.baseline.rescale`` when
        ``baseline`` is provided. ``"mean"`` suits signed EEG/MEG; ``"ratio"``
        and ``"logratio"`` suit non-negative power or amplitude envelopes, such as
        iEEG high-gamma with ``apply_hilbert=True``.
    picks : str or tuple of str, default=("data",)
        Channels to pick: channel types (e.g. ``"meg"``, ``"eeg"``), channel names
        (e.g. ``"MEG 0111"``), ``"all"`` for all channels, or ``"data"`` for data
        channels. A single string other than ``"all"``, ``"data"``, ``"meg"``,
        ``"ref_meg"`` or a channel type is a regular expression on channel names
        (e.g. ``"MEG ...1"``).
    frequency : "native" or float, default="native"
        Target sampling frequency. If ``"native"``, uses the frequency of the
        input recording.
    offset : float, default=0.0
        Time offset (in seconds) applied to the segment window (typically to align
        with the response).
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
        Notch frequencies (in Hz): each one and its harmonics up to 300 Hz (and
        below Nyquist) are filtered out.
    drop_bads : bool, default=False
        Whether to drop channels marked as bad in the MNE info structure.
    mne_cpus : int, default=-1
        Number of CPUs to use for multiprocessing in MNE operations.
    scaler : {"RobustScaler", "StandardScaler"}, optional
        scikit-learn scaler normalizing each channel. The fitted stats are cached
        in the header as ``scaler_center`` and ``scaler_scale``
        (``x = x_cached * scale + center``; exact only without
        ``MegExtractor.whitening``, and before post-load steps like
        ``scale_factor``).
    store_dtype : {"float32", "float16"}, default="float32"
        Cache dtype. Reads always return float32.
    scale_factor : float, optional
        Multiplicative factor applied after scaling, before baseline correction
        and clamping, e.g. to convert from V to mV or uV.
    clamp : float, optional
        Maximum absolute value for clamping the data after preprocessing.
    fill_non_finite : float or None, optional
        If a float, non-finite values (NaN / +inf / -inf) are replaced with this
        value and a warning is logged, right after channel selection (before
        filtering or resampling, which would spread each of them over many
        samples), and again after preprocessing.
        If None (the default), no replacement is performed.
    reference : BaseReference | list of BaseReference | None, default=None
        Referencing scheme: ``BipolarReference(anodes=[...], cathodes=[...])`` for
        explicit bipolar pairs, ``BipolarReference()`` for auto-derived
        adjacent-contact pairs (sEEG-only picks), or :class:`CommonAverageReference`.
        A list is applied in order, each entry setting ``ch_types`` without overlap
        across entries (example in :class:`IeegExtractor`).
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
    raw_preprocessing : list of RawTransform, default=[]
        Functions applied in order to each loaded ``Raw``, before channel picking
        and the steps above, e.g.
        ``[{"name": "mne.preprocessing.compute_current_source_density"}]`` with
        ``picks=("csd",)``: ``picks`` selects the channel types they return.
        Their source code is part of the cache uid (see :class:`RawTransform`).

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
    raw_preprocessing: list[RawTransform] = []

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
        if self.baseline is not None and self.baseline[1] <= self.baseline[0]:
            msg = f"baseline must be (start, stop) with start < stop, got {self.baseline}"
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
        """Cache the preprocessed recordings, register their channels and record the
        output shape."""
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

    def _transform_raw(self, raw: mne.io.Raw) -> mne.io.Raw:
        """Apply ``raw_preprocessing`` to a loaded recording."""
        if self.raw_preprocessing:
            raw.load_data()
        for transform in self.raw_preprocessing:
            raw = transform(raw)
        return raw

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
            ta = self._preprocess_raw(self._transform_raw(event.read()), event)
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

        ta = next(self._get_data([event]))
        ch_names = ta.ch_names

        ta = ta.copy(start=event.start)
        tdata = ta.overlap(start=start, duration=duration)
        # exca caches return a ContiguousMemmap: materialize
        tdata.data = np.asarray(tdata.data)
        if self.scale_factor is not None:
            tdata.data = tdata.data * self.scale_factor

        if self.baseline is not None:
            low, high = self.baseline
            base = np.asarray(ta.overlap(start + low, high - low).data)
            if base.size and tdata.data.size:
                if self.scale_factor is not None:
                    base = base * self.scale_factor
                # rescale reads baseline from the same array
                buf = np.concatenate([base, tdata.data], axis=-1)
                n = base.shape[-1]
                tdata.data = mne.baseline.rescale(
                    buf,
                    np.arange(buf.shape[-1], dtype=float),
                    (0, n - 1),  # inclusive mask
                    mode=self.baseline_mode,
                    copy=False,
                    verbose=False,
                )[..., n:]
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
        nyquist = raw.info["sfreq"] / 2
        for freq in notch_filter:
            harmonics = np.arange(freq, min(nyquist, 301), freq).tolist()  # type: ignore
            # MNE's notch stop band (f + f / 400 + 0.5 Hz) must end below Nyquist
            notch_freqs.extend(f for f in harmonics if f * 1.0025 + 0.5 < nyquist)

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
        if h_freq is not None and h_freq >= sfreq / 2:
            logger.warning(
                "Lowpass filter cutoff frequency is higher than or equal to the Nyquist frequency. "
                "Setting it to None."
            )
            h_freq = None
        if l_freq is not None and l_freq >= sfreq / 2:
            logger.warning(
                "Highpass filter cutoff frequency is higher than or equal to the Nyquist frequency. "
                "Setting it to None."
            )
            l_freq = None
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
        the amplification of the weakest spatial patterns (smaller shrinkage,
        stronger amplification).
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
    picks : str or tuple of str, default=("meg",)
        On systems whose files carry gradient-compensation information (CTF, but
        not Elekta or KIT), MNE resolves ``"meg"`` to the reference channels as
        well: 300 rather than 272 on a CTF-275. Those sit away from the head and
        measure the room, so pass ``("mag", "grad")`` to get head sensors only on
        every system.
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
        Spatial whitening of each recording after scaling, before the steps
        applied on segments (see :class:`Whitening`); ``{}`` uses its defaults.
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
        # already Maxwell-filtered (e.g. by MaxFilter at acquisition), per proc_history
        if any(p.get("max_info", {}).get("sss_info") for p in info["proc_history"]):
            return False
        # proc_history may be dropped (e.g. LibriBrain): SSS output has rank ~80/306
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
    picks : tuple of str, default=("eeg",)
    """

    event_types: tp.Literal["Eeg"] = "Eeg"
    picks: tuple[str, ...] = pydantic.Field(("eeg",), min_length=1)


class EmgExtractor(MneRaw):
    """
    EMG feature extractor.

    Parameters
    ----------
    picks : tuple of str, default=("emg",)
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
    event_types : {"Ecg", "Eeg", "Ieeg"}, default="Ecg"
        Set ``"Eeg"`` or ``"Ieeg"`` when the cardiac lead is an auxiliary
        channel of an EEG/PSG or iEEG recording, which is how most studies carry
        it: the study then emits no event of its own for the lead.
    picks : tuple of str, default=("ecg",)
        A cardiac channel that its study leaves typed as ``eeg`` is not picked:
        fix the channel type in the study rather than naming the channel here.
    """

    event_types: tp.Literal["Ecg", "Eeg", "Ieeg"] = "Ecg"
    picks: tuple[str, ...] = pydantic.Field(("ecg",), min_length=1)


class IeegExtractor(MneRaw):
    """
    Intracranial EEG feature extractor.

    Parameters
    ----------
    picks : tuple of str, default=("seeg", "ecog", "dbs")
        ``"dbs"``: DBS-lead LFP channels.
    reference : BaseReference | list of BaseReference | None, default=None
        As in :class:`MneRaw`; an auto-derived ``BipolarReference()`` requires
        ``picks=("seeg",)`` or ``ch_types=("seeg",)``. A list is applied in
        order, e.g. with ``picks=("seeg", "ecog")``::

            [
                BipolarReference(ch_types=("seeg",)),
                CommonAverageReference(ch_types=("ecog",)),
            ]

        See :class:`BipolarReference` for assumptions on channel ordering.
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


class SpectrogramMixin(base.BaseModel):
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
            raw = host._transform_raw(self._read_with_context(event))
            ta = self._preprocess_raw(raw, event)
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
        sr = base.Frequency(raw.info["sfreq"])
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
        n_frames = max(1, base.Frequency(rate).to_ind(duration))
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
        ta = next(host._get_data([event]))
        ch_names = ta.ch_names
        ta = ta.copy(start=event.start)
        tdata = ta.overlap(start=start, duration=duration)
        tdata.data = np.asarray(tdata.data)
        if host.baseline is not None:
            low, high = host.baseline
            base = np.asarray(ta.overlap(start + low, high - low).data)
            if base.size and tdata.data.size:
                # rescale reads baseline from the same array
                buf = np.concatenate([base, tdata.data], axis=-1)
                n = base.shape[-1]
                tdata.data = mne.baseline.rescale(
                    buf,
                    np.arange(buf.shape[-1], dtype=float),
                    (0, n - 1),  # inclusive mask
                    mode=host.baseline_mode,
                    copy=False,
                    verbose=False,
                )[..., n:]
        timed_out = host._slot_channels(tdata, ch_names)
        timed_out.start -= host.offset
        # explicit rows: a window past the part leaves it no frames to infer them from
        channels, frequencies, frames = timed_out.data.shape
        timed_out.data = timed_out.data.reshape(channels * frequencies, frames)
        return timed_out


class EegSpectrogram(SpectrogramMixin, EegExtractor):
    """``EegExtractor`` emitting a spectrogram, see :class:`SpectrogramMixin`."""


class IeegSpectrogram(SpectrogramMixin, IeegExtractor):
    """``IeegExtractor`` emitting a spectrogram, see :class:`SpectrogramMixin`."""


class MegSpectrogram(SpectrogramMixin, MegExtractor):
    """``MegExtractor`` emitting a spectrogram, see :class:`SpectrogramMixin`."""


def _nwb_unit_names(nwb_file: tp.Any) -> list[str]:
    """The channel name of each unit of an open NWB file, ``unit_<id>``, with its
    electrode's id (``unit_<id>_<electrode id>``) where the file names one."""
    units_id = nwb_file["units/id"][:]
    if (
        "units/electrodes" in nwb_file
        and "general/extracellular_ephys/electrodes" in nwb_file
    ):
        unit_electrodes = nwb_file["units/electrodes"][:]
        electrode_ids = nwb_file["general/extracellular_ephys/electrodes/id"][:]
        return [
            f"unit_{uid}_{electrode_ids[unit_electrodes[i]]}"
            for i, uid in enumerate(units_id)
        ]
    return [f"unit_{uid}" for uid in units_id]


class SpikesExtractor(_ChannelSlots, BaseExtractor):
    """Feature extractor for spike data in HDF5/NWB or pre-binned MNE format.

    Supports two input formats returned by :meth:`~neuralset.events.etypes.Spikes.read`:

    - **NWB/HDF5** (``h5py.File``): spike times are binned into a dense array
      of shape ``(n_units, n_time_bins)`` at the target frequency.
    - **MNE** (``mne.io.RawArray``): pre-binned continuous data. At a lower
      ``frequency``, the channels holding whole counts are summed over the bins
      each new bin spans (``raw.info["sfreq"]`` must be a multiple of it), the
      others resampled with :meth:`mne.io.Raw.resample`. At a higher ``frequency``,
      how each bin's spikes spread within it is unknown: its whole count goes to the
      new bin holding its middle, the other new bins get zero (the total count is
      kept), with a warning; the other channels are resampled likewise.

    Preprocessing steps, if specified, run in this order:

    1. Unit selection (``picks``, NWB only)
    2. Spike binning, or rebinning of pre-binned data, at the target frequency
    3. Scaling
    4. Scale factor (applied on segments)
    5. Baseline correction (applied on segments)
    6. Clamp (applied on segments)

    Parameters
    ----------
    picks : str, optional
        Units kept: a query on the columns of the NWB ``units`` table, as
        :meth:`pandas.DataFrame.eval` reads it, e.g. ``"~heldout"`` for the units
        the Neural Latents Benchmark holds in. All units if None.
    frequency : "native" or float, default="native"
        Target sampling frequency (Hz). If ``"native"``, uses the Spikes event's
        ``frequency``, for both formats.
    offset : float, default=0.0
        Time offset (in seconds) applied to the segment window.
    baseline : tuple of float, optional
        Baseline window ``(start, end)``, in seconds relative to the segment start,
        whose per-channel mean is subtracted.
    scaler : {"RobustScaler", "StandardScaler"}, optional
        scikit-learn scaler normalizing each channel.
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
    picks: str | None = None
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
        # channel_order lays the cached recordings out at call time, as for MneRaw
        return prev + ["baseline", "offset", "scale_factor", "clamp", "channel_order"]

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.baseline is not None and self.baseline[1] <= self.baseline[0]:
            msg = f"baseline must be (start, stop) with start < stop, got {self.baseline}"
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

        return data, _nwb_unit_names(nwb_file)

    @staticmethod
    def _rebin(raw: mne.io.BaseRaw, sfreq: float) -> np.ndarray:
        """The pre-binned data of *raw* at *sfreq*: channels of whole counts summed
        over the bins each new bin spans (a lower *sfreq*), or each bin's count put
        whole in the new bin holding its middle, the other new bins zero (a higher
        one, with a warning), the other channels resampled with
        :meth:`mne.io.Raw.resample`."""
        loaded_sfreq = float(raw.info["sfreq"])
        data = raw.get_data()
        if sfreq == loaded_sfreq:
            return data
        counts = np.all(data == np.round(data), axis=1)
        resampled = None
        if not counts.all():
            others = [name for name, c in zip(raw.ch_names, counts) if not c]
            resampled = raw.copy().pick(others).load_data()
            resampled = resampled.resample(sfreq, verbose=False).get_data()
        # mne.filter.resample's output length
        n_out = round(data.shape[1] * sfreq / loaded_sfreq)
        n_out = n_out if resampled is None else resampled.shape[1]
        out = np.empty((len(data), n_out), dtype=data.dtype)
        if resampled is not None:
            out[~counts] = resampled
        if counts.any() and sfreq > loaded_sfreq:
            warnings.warn(
                f"Pre-binned spike counts at {loaded_sfreq} Hz are binned at {sfreq} Hz "
                "without their timing within each bin: each bin's count is put in the "
                "new bin holding its middle",
                stacklevel=2,
            )
            # the middle of bin k, (k + 0.5) / loaded_sfreq, in new bin floor(t * sfreq)
            # (1e-9: a middle on a new bin's start falls in that bin despite rounding)
            middles = (np.arange(data.shape[1]) + 0.5) * sfreq / loaded_sfreq
            new_bins = np.minimum(np.floor(middles + 1e-9).astype(int), n_out - 1)
            placed = np.zeros((int(counts.sum()), n_out), dtype=data.dtype)
            np.add.at(placed.T, new_bins, data[counts].T)
            out[counts] = placed
        elif counts.any():
            factor = round(loaded_sfreq / sfreq)
            if not np.isclose(factor, loaded_sfreq / sfreq):
                raise ValueError(
                    f"Counts in bins of {loaded_sfreq} Hz do not tile bins of {sfreq} Hz"
                )
            # each new bin sums `factor` bins; the last one zero-padded or cut to n_out
            padded = np.zeros((int(counts.sum()), n_out * factor), dtype=data.dtype)
            n = min(data.shape[1], n_out * factor)
            padded[:, :n] = data[counts, :n]
            out[counts] = padded.reshape(len(padded), n_out, factor).sum(-1)
        return out

    @staticmethod
    def _pick_units(nwb_file: tp.Any, picks: str) -> np.ndarray:
        """Mask of the units of an NWB file that the query *picks* selects, on the
        columns of its ``units`` table holding one value per unit."""
        units = nwb_file["units"]
        n_units = len(units["id"])
        columns = {}
        for name, values in units.items():
            # ragged columns (spike_times, obs_intervals...) come with an index
            if name.endswith("_index") or f"{name}_index" in units:
                continue
            if values.ndim != 1 or len(values) != n_units:
                continue
            column = values[:]
            columns[name] = column.astype(str) if column.dtype.kind in "SO" else column
        keep = np.asarray(pd.DataFrame(columns).eval(picks), dtype=bool)
        if keep.shape != (n_units,):
            raise ValueError(f"picks={picks!r} gives no boolean per unit: {keep.shape}")
        return keep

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
            if self.picks is not None:
                keep = self._pick_units(h5py_or_raw, self.picks)
                data, ch_names = data[keep], list(compress(ch_names, keep))
            h5py_or_raw.close()
        elif self.picks is not None:
            raise ValueError("picks selects units of an NWB file, not of a Raw")
        elif isinstance(h5py_or_raw, mne.io.RawArray):
            ch_names = h5py_or_raw.ch_names
            data = self._rebin(h5py_or_raw, sfreq)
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

        ta = next(self._get_data([event]))
        assert ta.header is not None
        ch_names = ta.header["ch_names"].split(",")

        ta = ta.copy(start=event.start)
        tdata = ta.overlap(start=start, duration=duration)
        tdata.data = np.asarray(tdata.data)
        if self.scale_factor is not None:
            tdata.data = tdata.data * self.scale_factor

        if self.baseline is not None:
            low, high = self.baseline
            base = np.asarray(ta.overlap(start + low, high - low).data)
            if base.size:
                if self.scale_factor is not None:
                    base = base * self.scale_factor
                tdata.data = tdata.data - base.mean(1, keepdims=True)
        if self.clamp is not None:
            tdata.data = np.clip(tdata.data, a_min=-self.clamp, a_max=self.clamp)
        timed_out = self._slot_channels(tdata, ch_names)
        timed_out.start -= self.offset
        return timed_out


class FnirsExtractor(MneRaw):
    """
    Functional Near-Infrared Spectroscopy (fNIRS) feature extractor.

    Preprocessing uses ``mne.preprocessing.nirs`` and runs, if specified, in this
    order:

    1. Channel selection
    2. Drop bad channels
    3. Exclude channels based on source-detector distance
    4. Convert raw intensity data to optical density
    5. Exclude channels based on scalp coupling index
    6. Apply Temporal Derivative Distribution Repair (TDDR) to reduce motion artifacts
    7. Compute hemodynamic responses from optical density
    8. Band-pass filtering
    9. Enhance negatively correlated signals
    10. Resampling
    11. Scaling

    Parameters
    ----------
    picks : tuple of str, default=("fnirs",)
    distance_threshold : float | None, default=None
        Minimum source-detector distance (in meters): channels at or below it
        are excluded.
    max_distance : float | None, default=None
        Maximum source-detector distance (in meters): channels at or above it
        are excluded; with ``distance_threshold``, a band.
    compute_optical_density : bool, default=False
        Whether to convert raw intensity data to optical density.
    scalp_coupling_index_threshold : float | None, default=None
        Minimum scalp coupling index for channel inclusion. Requires
        ``compute_optical_density=True``.
    apply_tddr : bool, default=False
        Whether to apply Temporal Derivative Distribution Repair to reduce motion
        artifacts.
    compute_heamo_response : bool, default=False
        Whether to compute hemodynamic responses from optical density. Requires
        ``compute_optical_density=True``.
    partial_pathlength_factor : float, default=0.1
        Partial pathlength factor of the Beer-Lambert law (hemodynamic responses).
    enhance_negative_correlation : bool, default=False
        Whether to enhance negatively correlated signals (``mne_nirs``). Requires
        ``compute_heamo_response=True``.
    """

    event_types: tp.Literal["Fnirs"] = "Fnirs"
    picks: tuple[str, ...] = pydantic.Field(("fnirs",), min_length=1)

    distance_threshold: float | None = None
    max_distance: float | None = None
    compute_optical_density: bool = False
    scalp_coupling_index_threshold: float | None = None
    apply_tddr: bool = False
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
        fields = ("apply_proj", "apply_hilbert", "notch_filter", "reference")
        unsupported = [f for f in fields if getattr(self, f) not in (None, False)]
        if unsupported:
            msg = f"FnirsExtractor does not apply {unsupported}: unset them"
            raise ValueError(msg)

        # step prerequisites
        if self.compute_heamo_response and not self.compute_optical_density:
            msg = (
                "Computing hemodynamic response requires computing optical density first."
            )
            raise ValueError(msg)
        if self.scalp_coupling_index_threshold is not None:
            if not self.compute_optical_density:
                raise ValueError(
                    "Thresholding with the SCI requires computing optical density first."
                )

        if self.enhance_negative_correlation and not self.compute_heamo_response:
            msg = "Applying negative correlation enhancement requires hemodynamic responses."
            raise ValueError(msg)

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        raw = self._pick_channels(raw, self.picks)

        if self.drop_bads:
            raw.load_data()
            raw = raw.drop_channels(raw.info["bads"])

        # no fill before OD: constant intensity sample -> infinite OD, spread by TDDR
        if self.distance_threshold is not None or self.max_distance is not None:
            dists = mne.preprocessing.nirs.source_detector_distances(raw.info)
            if np.isnan(dists).any():
                msg = f"NaN source-detector distances for {event!r}: fix the montage."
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


class PairedFnirsExtractor(FnirsExtractor):
    """:class:`~neuralset.extractors.FnirsExtractor` whose HbO and HbR channels of
    each source-detector pair are consecutive: ``S1_D1 hbo``, ``S1_D1 hbr``,
    ``S1_D2 hbo``, ...

    MNE pairs a source-detector pair's wavelengths by name, whatever their order
    in the recording, and writes its HbO and HbR over them in place (HbO over the
    shortest wavelength), so the recording's order carries over: most deposits list
    every pair at one wavelength, then at the other, which puts each HbO channel
    half a montage away from its HbR. Sorting the channels by name first keeps the
    wavelengths of a pair, then its HbO and HbR, side by side, as
    ``SourceDetectorPairs`` reads them.

    ``max_pairs`` keeps, of a recording with more source-detector pairs (high-density
    montages: hundreds to over 8,000), that many spread over the montage: the
    farthest-point sample of their midpoints, from the pair farthest from the
    centroid. Windows of such recordings then load a fraction of their channels.

    A recording that holds HbO and HbR already, not light intensities (deposits
    such as Shin2018SimultaneousFnirs), skips optical density and Beer-Lambert:
    its other steps (TDDR, filter, resampling, scaling) are the same.

    ``distance_threshold`` / ``max_distance`` drop, among the ``picks``, the
    source-detector pairs whose measured separation lies outside them (e.g.
    short-separation channels), before ``max_pairs``. A pair without a measured
    separation (no optode positions, or the source and detector at one point:
    Shin2018SimultaneousFnirs stores one position per channel) stays: dropping it
    would wipe out its recording, where :class:`~neuralset.extractors.FnirsExtractor`
    raises on the first and drops the second.
    """

    max_pairs: int | None = pydantic.Field(default=None, ge=1)

    def _preprocess_raw(self, raw: mne.io.Raw, event: etypes.MneRaw) -> MneTimedArray:
        raw = self._pick_channels(raw, self.picks)
        # a space sorts before any digit: "S1_D1 760" < "S1_D1 850" < "S1_D10 760"
        raw = raw.reorder_channels(sorted(raw.ch_names))
        raw = self._distance_band(raw)
        if self.max_pairs is not None:
            raw = self._spread_pairs(raw, self.max_pairs)
        update: dict[str, tp.Any] = {
            "picks": "all",
            "distance_threshold": None,
            "max_distance": None,
        }
        fnirs = mne.pick_types(raw.info, fnirs=True)
        types = set(raw.get_channel_types(picks=fnirs)) if len(fnirs) else set()
        if self.compute_optical_density and types and types <= {"hbo", "hbr"}:
            update.update(compute_optical_density=False, compute_heamo_response=False)
        # picks and band applied: not again by the base class
        base = self.model_copy(update=update)
        return FnirsExtractor._preprocess_raw(base, raw, event)

    def _distance_band(self, raw: mne.io.Raw) -> mne.io.Raw:
        """``raw`` without the fNIRS channels whose measured source-detector
        separation lies outside ``distance_threshold`` / ``max_distance``; channels
        without one (NaN or 0) stay."""
        if self.distance_threshold is None and self.max_distance is None:
            return raw
        fnirs = mne.pick_types(raw.info, fnirs=True)
        dists = mne.preprocessing.nirs.source_detector_distances(raw.info, picks=fnirs)
        dists = np.where(np.isfinite(dists) & (dists > 0), dists, np.nan)
        outside = np.zeros(len(fnirs), dtype=bool)
        if self.distance_threshold is not None:
            outside |= dists <= self.distance_threshold
        if self.max_distance is not None:
            outside |= dists >= self.max_distance
        drop = [raw.ch_names[i] for i, out in zip(fnirs, outside) if out]
        return raw.drop_channels(drop) if drop else raw

    @staticmethod
    def _spread_pairs(raw: mne.io.Raw, max_pairs: int) -> mne.io.Raw:
        """``raw`` with the fNIRS channels of ``max_pairs`` source-detector pairs
        spread over its montage (pairs without a position last), in its order."""
        fnirs = [raw.ch_names[i] for i in mne.pick_types(raw.info, fnirs=True)]
        pairs: dict[str, list[str]] = {}
        for name in fnirs:
            pairs.setdefault(name.split(" ")[0], []).append(name)
        if len(pairs) <= max_pairs:
            return raw
        names = list(pairs)
        index = {name: i for i, name in enumerate(raw.ch_names)}
        mids = np.array([raw.info["chs"][index[pairs[n][0]]]["loc"][:3] for n in names])
        located = np.isfinite(mids).all(axis=1)
        located_names = [name for name, ok in zip(names, located) if ok]
        chosen = [located_names[i] for i in _farthest_points(mids[located], max_pairs)]
        if len(chosen) < max_pairs:  # too few located pairs: unlocated ones too
            unlocated = [name for name, ok in zip(names, located) if not ok]
            chosen += unlocated[: max_pairs - len(chosen)]
        drop = {ch for name in set(names) - set(chosen) for ch in pairs[name]}
        return raw.pick([ch for ch in raw.ch_names if ch not in drop])


def _farthest_points(points: np.ndarray, n: int) -> list[int]:
    """Indices of ``n`` of ``points`` spread by farthest-point sampling, from the
    point farthest from their centroid."""
    if len(points) <= n:
        return list(range(len(points)))
    first = int(((points - points.mean(axis=0)) ** 2).sum(axis=1).argmax())
    chosen = [first]
    distance = ((points - points[first]) ** 2).sum(axis=1)
    for _ in range(n - 1):
        nxt = int(distance.argmax())
        chosen.append(nxt)
        distance = np.minimum(distance, ((points - points[nxt]) ** 2).sum(axis=1))
    return chosen


# ---------------------------------------------------------------------------
# FmriExtractor sub-configs
# ---------------------------------------------------------------------------


class FmriCleaner(pydantic.BaseModel):
    """Configuration for fMRI signal cleaning.

    Parameters
    ----------
    standardize : {"zscore_sample", "zscore", "psc"} or bool, default="zscore_sample"
        Standardization method forwarded to ``nilearn.signal.clean``.
    detrend : bool, default=True
        Whether to remove linear trends.
    low_pass : float | None
        Low-pass filter cutoff in Hz.
    high_pass : float | None
        High-pass filter cutoff in Hz.
    filter : {"butterworth", "cosine"} | None
        Filter for ``high_pass``/``low_pass``, required by them.
    ensure_finite : bool, default=True
        Whether to replace non-finite values (NaN, +/-Inf) with 0.
    confounds : {"friston24"} | None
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
        if self.filter is None and (
            self.high_pass is not None or self.low_pass is not None
        ):
            raise ValueError(
                f"high_pass={self.high_pass}/low_pass={self.low_pass} require an "
                "explicit filter ('butterworth' or 'cosine'); filter=None disables "
                "bandpass filtering."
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
            Subclass-specific options (none in the built-in projectors).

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
            # 4-D volume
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
                msg = (
                    f"Surface data has {rec.shape[0]} rows, expected 2 x one of the "
                    f"fsaverage sizes {list(FSAVERAGE_SIZES.values())} (left + right)"
                )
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
    """Apply a mask to volumetric images: [x, y, z, time] -> [n_voxels, time];
    :meth:`unmask` rebuilds the volume.

    Parameters
    ----------
    mask : str, default="mni152_gm"
        ``"mni152_brain"``, ``"mni152_gm"`` or ``"mni152_wm"``: nilearn's
        ``load_<mask>_mask``; ``"subcortical"``: the Harvard-Oxford subcortical
        atlas (``sub-maxprob-thr50``) without cortex, white matter, brainstem and
        ventricles; ``"MNI152NLin6Asym"``: the brain mask of this TemplateFlow
        template (requires ``templateflow``).
    resolution : {1, 2}, default=2
        Resolution of the mask in millimeters.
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
                # CSF (lateral ventricles) is not subcortical gray matter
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
    """Project to atlas parcels via a nilearn masker: [x, y, z, time] ->
    [n_parcels, time], with ``NiftiLabelsMasker`` for deterministic atlases and
    ``NiftiMapsMasker`` for probabilistic ones.

    Parameters
    ----------
    atlas : str
        ``"schaefer400x7_tians3_buckner7"`` or ``"brainnetome246"`` (pinned
        downloads, no ``atlas_kwargs``), or the name of a
        ``nilearn.datasets.fetch_atlas_{atlas}`` function.
    atlas_kwargs : dict | None
        Keyword arguments forwarded to the nilearn fetch function.
        Validated against the function signature at init time.
    resampling_target : {"data", "labels"}
        Grid the masker resamples onto (nilearn ``NiftiLabelsMasker``).
        ``"data"`` (default) resamples the atlas down to each scan's grid, so a
        small parcel can vanish and the parcel count varies between scans.
        ``"labels"`` resamples each scan onto the fixed atlas grid, so every scan
        yields the same parcels: required to stack ROI features across subjects
        (e.g. connectivity); pair with a low-resolution atlas (``resolution_mm=2``)
        to keep the resample affordable.
    keep_all_labels : bool
        Deterministic atlases only: return one row per label of the atlas, in
        label order, all-zero for a label that is absent from the scan's grid
        (``resampling_target="data"``: e.g. a region outside the field of
        view). A row then always holds the same region, as with ``"labels"``
        but without resampling every scan: for models that tell regions apart
        by their row.

    Examples
    --------
    >>> AtlasProjector(atlas="schaefer_2018", atlas_kwargs={"n_rois": 400})
    >>> AtlasProjector(atlas="difumo", atlas_kwargs={"dimension": 64})
    """

    _NIFTI_ATLASES: tp.ClassVar[dict[str, dict[str, str]]] = {
        # Brain-Semantoks' atlas: Schaefer-400 (7 networks), Tian-S3, Buckner-7
        "schaefer400x7_tians3_buckner7": {
            "url": (
                "https://huggingface.co/SamGijsen/Brain-Semantoks/resolve/"
                "e7d7bcd8fada4a182204b0d78188ca47bd3f3eb6/"
                "schaefer400_tian50_buckner7_MNI152_2mm.nii.gz"
            ),
            "filename": "schaefer400_tian50_buckner7_MNI152_2mm.nii.gz",
        },
        # the Brainnetome atlas (Fan et al., Cereb Cortex 2016) that Brain-OF
        # parcellates fMRI with: 246 regions (210 cortical, 36 subcortical; odd labels
        # left), from the Brain-OF repository (Apache-2.0 code); the official release
        # (atlas.brainnetome.org) states no license and asks to cite Fan et al. 2016
        "brainnetome246": {
            "url": (
                "https://raw.githubusercontent.com/HanningGuo/BrainOF/"
                "7493659034c0aa289b5bea7e1dea7f7160b75dce/dataset_maker/"
                "Brainnetome%20Atlas/BN_Atlas_246_2mm.nii.gz"
            ),
            "filename": "BN_Atlas_246_2mm.nii.gz",
        },
    }
    atlas: str
    atlas_kwargs: dict[str, tp.Any] | None = None
    resampling_target: tp.Literal["data", "labels"] = "data"
    keep_all_labels: bool = False
    _masker: tp.Any = pydantic.PrivateAttr(default=None)
    _all_labels: tp.Any = pydantic.PrivateAttr(default=None)

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.atlas in self._NIFTI_ATLASES:
            if self.atlas_kwargs is not None:
                raise ValueError(f"Atlas {self.atlas!r} takes no atlas_kwargs")
            return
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
        if self.atlas in self._NIFTI_ATLASES:
            spec = self._NIFTI_ATLASES[self.atlas]
            return SimpleNamespace(maps=_fetch_atlas_file(spec["url"], spec["filename"]))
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
        signals = masker.fit_transform(rec).T  # (n_parcels, time)
        if self.keep_all_labels and not hasattr(masker, "maps_img"):  # labels
            signals = self._fill_absent_labels(masker, signals)
        return signals

    def _fill_absent_labels(self, masker: tp.Any, signals: np.ndarray) -> np.ndarray:
        """One row per atlas label, zero for those the fitted masker lost."""
        if self._all_labels is None:
            labels = np.unique(np.asarray(masker.labels_img.get_fdata()))
            self._all_labels = labels[labels != masker.background_label]
        all_labels = self._all_labels
        present = np.array(
            [v for k, v in masker.region_ids_.items() if k != "background"]
        )
        rows = np.searchsorted(all_labels, present)
        if len(present) != signals.shape[0] or not np.array_equal(
            all_labels[np.minimum(rows, len(all_labels) - 1)], present
        ):
            raise RuntimeError(
                f"{len(present)} parcel ids for {signals.shape[0]} rows, or ids "
                "missing from the atlas"
            )
        out = np.zeros((len(all_labels), signals.shape[1]), dtype=signals.dtype)
        out[rows] = signals
        return out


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


# visual/"dynamic" HCP-MMP1.0 ROIs of Fosco et al., ECCV 2024 (supplement):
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

    E.g. ``"V1_left"`` and ``"V1_right"`` also yield ``"V1"`` covering both;
    hemisphere-less names (e.g. ``"brainstem"``) pass through unchanged.
    """
    bare: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    for name, idx in hemi_nodes.items():
        if name.endswith(("_left", "_right")):
            bare[name.rsplit("_", 1)[0]].append(idx)
    return hemi_nodes | {b: np.sort(np.concatenate(a)) for b, a in bare.items()}


class GlasserProjector(_RoiSubsetProjector):
    """Subset HCP grayordinates or fsaverage7 vertices to Glasser ROIs.

    Keeps only the nodes of the selected ROIs of the HCP MMP1.0 parcellation, from
    2-D ``(nodes, time)`` input: CIFTI 91k grayordinates (via ``hcp_utils``) or the
    stacked fsaverage7 hemispheres (via the MNE HCP-MMP annotation).

    Important
    ---------
    Except with ``mode="mean"``, this projector masks vertices/grayordinates; it
    does **not** aggregate each ROI to a single time series. The number of output
    features therefore depends on the input space: e.g. the same ROI can contain
    more vertices on fsaverage7 than grayordinates in HCP CIFTI space.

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
            "query": "space == 'fsLR'",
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
            # cortical parcels only, not the background/subcortical labels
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

    CIFTI-only; expects 2-D ``(nodes, time)`` input. Except with ``mode="mean"``,
    nodes are masked, not aggregated, so the output feature count depends on the
    selection. Glasser ROI names require ``hcp_utils``; structure names do not.

    Parameters
    ----------
    selected_rois : set[str]
        Any mix of Glasser cortical ROI names and structure names.
        Both accept a bare name (``"V1"``/``"thalamus"``/``"cortex"`` = both
        hemispheres) or a ``_left``/``_right`` suffix (``"V1_left"``,
        ``"thalamus_left"``); the hemisphere-less ``"brainstem"`` and
        ``"subcortical"`` (all non-cortical grayordinates, including brainstem and
        cerebellum) are bare only. See :meth:`available_rois`, or pass the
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


def _dlabel_labels(dlabel: str) -> np.ndarray:
    """Load a dlabel as a canonical ``(91282,)`` integer label vector."""
    image = nibabel.load(dlabel)
    labels = np.asarray(image.get_fdata()).astype(np.int64).reshape(-1)  # type: ignore[attr-defined]
    if labels.size != HCP_CIFTI_91K_SIZE:
        raise ValueError(
            f"{dlabel} contains {labels.size} labels; expected a complete "
            f"{HCP_CIFTI_91K_SIZE}-grayordinate dlabel."
        )
    return labels


# one operator per dlabel: every recording shares the canonical 91k order
@functools.lru_cache(maxsize=4)
def _dlabel_avg_operator(dlabel: str) -> tp.Any:
    """Build a stable numbered-ROI averaging operator for a dlabel."""
    labels = _dlabel_labels(dlabel)
    n_labels = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n_labels).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts[labels]
    columns = np.arange(labels.size)
    return csr_matrix((weights, (labels, columns)), shape=(n_labels, labels.size))


class CiftiParcelAverageProjector(BaseFmriProjector):
    """Parcel-average canonical HCP 91k CIFTI data with a known dlabel atlas.

    Parameters
    ----------
    atlas : str
        Atlas, with its returned parcels in order: ``"schaefer400_tians3"``
        (Tian-S3, then Schaefer-400 with 17 networks), ``"schaefer400x7_tians3"``
        (Schaefer-400 with 7 networks, then Tian-S3) or ``"schaefer400x17"``
        (Schaefer-400 with 17 networks only).
    """

    _DLABEL_ATLASES: tp.ClassVar[dict[str, dict[str, tp.Any]]] = {
        "schaefer400_tians3": {
            "url": (
                "https://raw.githubusercontent.com/yetianmed/subcortex/"
                "dcad93421ea8021d6c5738df0a915a2223cd82aa/Group-Parcellation/3T/"
                "Cortex-Subcortex/"
                "Schaefer2018_400Parcels_17Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "filename": (
                "Schaefer2018_400Parcels_17Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "label_ranges": ((1, 451),),  # Tian-S3, then Schaefer-400
        },
        "schaefer400x7_tians3": {
            "url": (
                "https://raw.githubusercontent.com/yetianmed/subcortex/"
                "dcad93421ea8021d6c5738df0a915a2223cd82aa/Group-Parcellation/3T/"
                "Cortex-Subcortex/"
                "Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "filename": (
                "Schaefer2018_400Parcels_7Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "label_ranges": ((51, 451), (1, 51)),  # Schaefer-400, then Tian-S3
        },
        "schaefer400x17": {
            "url": (
                "https://raw.githubusercontent.com/yetianmed/subcortex/"
                "dcad93421ea8021d6c5738df0a915a2223cd82aa/Group-Parcellation/3T/"
                "Cortex-Subcortex/"
                "Schaefer2018_400Parcels_17Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "filename": (
                "Schaefer2018_400Parcels_17Networks_order_Tian_Subcortex_S3.dlabel.nii"
            ),
            "label_ranges": ((51, 451),),  # Schaefer-400 only
        },
    }
    atlas: str

    @pydantic.field_validator("atlas")
    @classmethod
    def _validate_atlas(cls, value: str) -> str:
        if value not in cls._DLABEL_ATLASES:
            raise ValueError(
                f"Unknown atlas {value!r}; choose from {sorted(cls._DLABEL_ATLASES)}"
            )
        return value

    def apply(self, rec: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        return self.project(rec.get_fdata())

    def project(self, data: np.ndarray) -> np.ndarray:
        """Parcel-average a ``(nodes, time)`` grayordinate array."""
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 2:
            raise ValueError(
                "CiftiParcelAverageProjector requires 2-D (nodes, time) grayordinate "
                f"data, got {data.shape}. Use a CIFTI input space (a ``.dtseries.nii``)."
            )
        if data.shape[0] != HCP_CIFTI_91K_SIZE:
            raise ValueError(
                "CiftiParcelAverageProjector requires CIFTI/HCP grayordinate input "
                f"({HCP_CIFTI_91K_SIZE} nodes), got {data.shape[0]}."
            )
        spec = self._DLABEL_ATLASES[self.atlas]
        path = _fetch_atlas_file(spec["url"], spec["filename"])
        parcelled = _dlabel_avg_operator(path) @ data
        rows = np.concatenate([np.arange(*bounds) for bounds in spec["label_ranges"]])
        if parcelled.shape[0] <= rows.max():
            raise ValueError(
                f"Atlas {self.atlas!r} provides only {parcelled.shape[0] - 1} "
                f"numbered labels; expected labels through {rows.max()}."
            )
        return np.asarray(parcelled[rows], dtype=np.float32)


# ---------------------------------------------------------------------------
# FmriExtractor
# ---------------------------------------------------------------------------


class FmriExtractor(BaseExtractor):
    """fMRI feature extraction with optional projection, signal cleaning,
    and caching to a NumPy memmap.

    Input: a volumetric image of shape [x, y, z, time] or a surface image of shape
    [n_vertices, time].

    Preprocessing pipeline (each step is optional):

    1. **Spatial smoothing** (``fwhm``): isotropic Gaussian kernel.
    2. **Spatial projection** (``projection``): to an array [n_features, time].
    3. **Signal cleaning** (``cleaning``): ``nilearn.signal.clean``.
    4. **Temporal resampling** (``frequency``): linear interpolation between bin
       centers (after a low-pass when downsampling, with ``antialias``).

    Parameters
    ----------
    offset : float
        Delay (in seconds) of the BOLD response: a segment starting at ``t`` reads
        the volumes acquired from ``t + offset``.
    projection : BaseFmriProjector | None
        Spatial projection config — one of:

        * ``SurfaceProjector(mesh="fsaverage5")`` (-> [n_vertices, time])
        * ``MaskProjector(mask="mni152_gm", resolution=2)`` (-> [n_voxels, time])
        * ``AtlasProjector(atlas="schaefer_2018", atlas_kwargs={"n_rois": 400})``
          (-> [n_parcels, time])
        * ``CiftiParcelAverageProjector(atlas="schaefer400_tians3")``
        * ``CiftiProjector(selected_rois={"cortex"})``
        * ``GlasserProjector(selected_rois={"V1"})``
        * ``None`` — keep raw volumetric / surface data
    cleaning : FmriCleaner | None
        Signal cleaning config, passed to ``nilearn.signal.clean``.
        ``None`` skips all cleaning.
    frequency : ``"native"`` | float
        Target sampling frequency; ``"native"`` keeps the recording's.
    antialias : bool
        Before downsampling, ``scipy.signal.decimate``'s zero-phase Chebyshev I
        low-pass (order 8, 0.05 dB, cut-off at 0.8 of the new Nyquist frequency).
    padding : int | ``"auto"`` | None
        Zero-pad the feature axis of 2-D (features, time) data to this size, or with
        ``"auto"`` to the largest over the events passed to :meth:`prepare`.
    query : Query | None
        Per-event predicate selecting which fMRI variant(s) to load, evaluated on
        ``Fmri`` events: a subset of the ``QueryEvents`` dialect, with ``space``,
        ``preproc`` and ``study`` string conditions using ``==``, ``!=``, ``in``
        and ``not in``, combined with ``and``/``or``/``not``. Referenced names are
        validated at construction, including in short-circuited branches. For
        richer filters, use a ``QueryEvents`` transform upstream.
    from_space, from_preproc
        Deprecated aliases of ``query``; they stay in the cache uid, so configs
        using them keep their cache. ``from_space="auto"`` also enables the
        deprecated projection-aware space selection (SurfaceProjector prefers
        fsaverage, GlasserProjector prefers fsLR, Cifti projectors require fsLR,
        others prefer MNI), which has no ``query`` equivalent.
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
    antialias: bool = False
    padding: int | tp.Literal["auto"] | None = None
    query: base.Query | None = None
    _QUERY_FIELDS: tp.ClassVar[frozenset[str]] = frozenset({"space", "preproc", "study"})
    from_space: str | None = None  # deprecated
    from_preproc: str | tuple[str, ...] | None = None  # deprecated
    fwhm: float | None = None
    store_dtype: tp.Literal["float32", "float16"] = "float32"
    infra: MapInfra = MapInfra(
        timeout_min=120,
        cpus_per_task=10,
        version="3",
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
        elif isinstance(self.projection, (CiftiProjector, CiftiParcelAverageProjector)):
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
            # cache via a padding=None clone: self's 1-event extract needs _padding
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
        super().prepare(events)  # data cached: only records the output shape

    @staticmethod
    def _antialias(data: np.ndarray, cutoff: float) -> np.ndarray:
        """``scipy.signal.decimate``'s zero-phase Chebyshev I low-pass (order 8, 0.05 dB,
        even padding) along the last axis; ``cutoff`` is a fraction of the Nyquist
        frequency (0.8 x new / old frequency before downsampling)."""
        sos = scipy.signal.cheby1(8, 0.05, cutoff, output="sos")
        return scipy.signal.sosfiltfilt(sos, data, axis=-1, padtype="even")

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
            new_frequency = float(self.frequency)
            if self.antialias and new_frequency < event.frequency:
                data = self._antialias(data, 0.8 * new_frequency / event.frequency)
            data = base._linear_resample(data, event.frequency, new_frequency)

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
            # crop first (memmap I/O)
            out = out.overlap(start, duration)
            if self.projection is not None:
                out.data = self.projection.apply_after_cache(out.data)
            if self._padding is not None:
                shape = out.data.shape
                if out.data.ndim != 2:
                    raise ValueError(f"Only 1D+T fMRI can be padded, got {shape=}")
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
    ``neuro`` is an :class:`FmriExtractor`, set in the config or with :meth:`build`.
    ``frequency`` and ``allow_missing`` must be ``neuro``'s, and ``neuro`` needs a
    ``Padding()`` batch transform when windows of different lengths share a batch.
    Without ``neuro``, ``frequency`` must be a float and every sample of the segment
    is flagged real, whatever its events: the times of an extractor reading segments
    of several durations at that rate (e.g. stimuli), padded at collation.

    A segment gives a ``(time, 2)`` tensor, one row per sample of ``neuro``'s output:
    the center of the sample's bin relative to the segment start, in the segment's
    clock (``neuro.offset`` included, with the same nearest-sample rounding as
    ``neuro``), and ``1`` for a sample of the recording, ``0`` otherwise. Collation
    pads shorter segments with zero rows, flagged as padding.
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
            rate = (
                event.frequency if self.frequency == "native" else float(self.frequency)
            )
            # volumes first: FmriExtractor resamples them, not the declared duration
            n_volumes = base.Frequency(event.frequency).to_ind(event.duration)
            n_samples = base.Frequency(rate).to_ind(n_volumes / event.frequency)
            recording_start = event.start - offset
            centers = recording_start + (np.arange(n_samples) + 0.5) / rate - start
            data = np.stack([centers, np.ones(n_samples)]).astype(np.float32)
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
            times = (torch.arange(samples, dtype=torch.float32) + 0.5) / self.frequency
            return {"": torch.stack([times, torch.ones_like(times)], dim=1)}
        # samples first
        return {"": super().extract(events, start, duration, trigger)[""].T}

    def collate(self, outputs: batch_transforms.Outputs) -> dict[str, torch.Tensor]:
        return super().collate(batch_transforms.Padding(dim=0).run(outputs))


class HrfConvolve(BaseExtractor):
    """Convolve the output of an extractor with the SPM hemodynamic response function.

    Events with ``start < 0`` are not supported. Results are cached per timeline:
    if a timeline's events change (e.g. through a different transform), the stale
    cache is used silently.

    Parameters
    ----------
    extractor : BaseExtractor
        Extractor whose output is convolved.
    frequency : float
        Frequency assigned to the output, which is computed at ``extractor``'s
        frequency without resampling: set it to that frequency.
    """

    event_types: str | tuple[str, ...] = "Event"
    extractor: BaseExtractor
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

        self.extractor.prepare(obj)
        events = extract_events(obj, types=self._event_types_helper)
        timelines_dict = defaultdict(list)
        for event in events:
            timelines_dict[event.timeline].append(event)
        timelines = list(timelines_dict.values())
        self._get_data(timelines)  # computes and caches every timeline
        event = timelines[0][0]
        self.extract(timelines[0], event.start, duration=0.001, trigger=event)  # shape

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

            # timeline duration
            duration = 0.0
            for event in events:
                event_stop = event.start + event.duration
                if event_stop > duration:
                    duration = event_stop

            TIME_LENGTH = 32.0
            # whole timeline + the HRF length, so the last events' responses are complete
            feature_data = self.extractor(
                events, 0, duration + TIME_LENGTH, trigger=None
            ).float()

            *batch_dims, n_times = feature_data.shape
            feature_flat = feature_data.reshape(-1, n_times)  # (N, n_times)

            dt = 1.0 / (self.extractor._effective_frequency)
            hrf = spm_hrf(dt, oversampling=1, time_length=TIME_LENGTH)

            kernel = torch.from_numpy(hrf).float().view(1, 1, len(hrf))
            kernel = torch.flip(kernel, dims=[2])  # conv1d is a cross-correlation

            device = self._device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"

            # full causal convolution, output k from inputs <= k
            conv = torch.nn.functional.conv1d(
                feature_flat.unsqueeze(1).to(device),  # (N, 1, n_times)
                kernel.to(device),
                padding=len(hrf) - 1,
            )  # (N, 1, n_times + len(hrf) - 1)

            data = conv.squeeze(1)  # (N, n_times + len(hrf) - 1)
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
