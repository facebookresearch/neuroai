# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers for building per-subject ERP/ERF evoked responses from the cached neuro extractor."""

from __future__ import annotations

import logging
import typing as tp

from .config import StudyValidation

if tp.TYPE_CHECKING:
    import mne
    import numpy as np
    import pandas as pd

    from .builders import _NeuroExtractorWithInfo

logger = logging.getLogger(__name__)


def _evoked_kind_label(neuro_event_type: str, info: mne.Info) -> str:
    """Return ``"ERP"``, ``"ERF"``, or ``"Evoked"`` from a modality cue.

    Priority:

    1. ``neuro_event_type`` (from :meth:`Study.neuro_types`) resolves
       most cases directly -- ``"Meg"`` -> ``"ERF"``, ``"Eeg"``/``"Ieeg"``
       -> ``"ERP"``.
    2. Otherwise fall back to the dominant channel type reported by
       :func:`mne.channel_type` across ``info["ch_names"]``.
    3. If nothing matches, return ``"Evoked"`` so the report still
       renders something meaningful.
    """
    import mne

    et = (neuro_event_type or "").strip()
    if et == "Meg":
        return "ERF"
    if et in {"Eeg", "Ieeg"}:
        return "ERP"

    try:
        types = [mne.channel_type(info, i) for i in range(len(info["ch_names"]))]
    except Exception:
        logger.debug(
            "channel-type probe failed; using generic 'Evoked' label", exc_info=True
        )
        return "Evoked"
    tset = set(types)
    if tset & {"mag", "grad"}:
        return "ERF"
    if tset & {"eeg", "seeg", "ecog"}:
        return "ERP"
    return "Evoked"


def _native_units_blocker(extractor: tp.Any) -> str | None:
    """Why the loaded values cannot be mapped back to native units, or ``None``.

    Without a scaler the cache is in native units (T, V); with one, the neuro
    cache stores each recording's fitted statistics (``scaler_center`` /
    ``scaler_scale``), so the filtered signal is
    ``x_cached * scale + center``. Either way ``scale_factor`` and the baseline
    are applied after loading. That only reverses when nothing mixes channels
    before the scaler and the baseline is a mean shift. ``clamp`` is allowed:
    values inside the bound map back exactly, and clipped samples stay at the
    bound (in native units); :func:`_to_native_units` logs how many there are.
    """
    if getattr(extractor, "scaler", None) is not None:
        if getattr(extractor, "apply_proj", False):
            return "apply_proj runs before the scaler and mixes channels"
    if getattr(extractor, "baseline", None) is not None:
        if getattr(extractor, "baseline_mode", "mean") != "mean":
            return f"baseline_mode={extractor.baseline_mode!r} is not a mean shift"
    return None


def _scaler_stats(
    neuro_extractor: _NeuroExtractorWithInfo,
    subj_events: pd.DataFrame,
    n_slots: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """Per-timeline ``(scale, center)`` laid out on the batch's channel axis.

    Read from each recording's cached header (a cache hit after ``prepare``).
    Returns ``None`` when a recording's cache predates the stored statistics.
    """
    import numpy as np

    stats = {}
    for event in neuro_extractor._event_types_helper.extract(subj_events):
        chunk = next(iter(neuro_extractor._get_data([event])), None)
        if chunk is None:  # e.g. an evicted or corrupt cache entry
            logger.warning("No cached data for %s; evoked stays in AU", event.timeline)
            return None
        header = chunk.header
        if header.get("scaler_scale") is None:
            return None
        idx = neuro_extractor._get_channels(header["ch_names"].split(","))
        scale, center = np.ones(n_slots), np.zeros(n_slots)
        scale[idx] = np.asarray(header["scaler_scale"], dtype=float)
        center[idx] = np.asarray(header["scaler_center"], dtype=float)
        stats[event.timeline] = (scale, center)
    return stats


def _to_native_units(
    neuro: np.ndarray,
    batch: tp.Any,
    neuro_extractor: _NeuroExtractorWithInfo,
    subj_events: pd.DataFrame,
) -> np.ndarray | None:
    """Map ``(n_trials, n_slots, n_times)`` back to native units.

    Undoes ``scale_factor`` and, with a scaler, the cached per-recording scaling.

    Returns ``None`` (keep arbitrary units) when the extractor config makes the
    inversion inexact or a recording's cache lacks the scaler statistics.
    """
    import numpy as np

    extractor = neuro_extractor._extractor
    blocker = _native_units_blocker(extractor)
    if blocker is not None:
        logger.info("Evoked kept in arbitrary units: %s.", blocker)
        return None
    stats = None
    if getattr(extractor, "scaler", None) is not None:
        stats = _scaler_stats(neuro_extractor, subj_events, neuro.shape[1])
        if stats is None:
            logger.info(
                "Evoked kept in arbitrary units: the neuro cache has no scaler "
                "statistics."
            )
            return None
    clamp = getattr(extractor, "clamp", None)
    if clamp is not None:
        clipped = float(np.mean(np.abs(neuro) >= clamp * (1 - 1e-6)))
        logger.info(
            "Evoked in native units; %.3f%% of samples were clipped at clamp=%g "
            "and stay at the bound.",
            100 * clipped,
            clamp,
        )
    scale_factor = getattr(extractor, "scale_factor", None) or 1.0
    # A mean baseline (applied after loading) removes the per-channel center.
    with_center = getattr(extractor, "baseline", None) is None
    out = neuro.astype(float) / scale_factor
    if stats is None:  # no scaler: the cache is in native units
        return out
    for i, segment in enumerate(batch.segments):
        scale, center = stats[segment.trigger.timeline]
        out[i] = out[i] * scale[:, None] + (center[:, None] if with_center else 0.0)
    return out


def _recording_infos(
    extractor: _NeuroExtractorWithInfo,
    events: pd.DataFrame,
    timelines: set[str] | None = None,
) -> list[mne.Info] | None:
    """Use one unambiguous cached source per relevant timeline."""
    from mne.io.constants import FIFF

    from neuralset.extractors.neuro import MneRaw

    if (
        not isinstance(extractor._extractor, MneRaw)
        or extractor.batch_transform is not None
    ):
        return None
    recordings = extractor._event_types_helper.extract(events)
    if timelines is not None:
        recordings = [event for event in recordings if event.timeline in timelines]
    if not recordings or len({event.timeline for event in recordings}) != len(recordings):
        return None
    if timelines is not None and {event.timeline for event in recordings} != timelines:
        return None
    infos = []
    for _, chunk in zip(recordings, extractor._get_data(recordings), strict=True):
        if not chunk.ch_names or len(set(chunk.ch_names)) != len(chunk.ch_names):
            return None
        info = chunk.to_info()
        if chunk.header.get("dev_head_t") is None:
            # MNE's reconstructed identity transform does not prove registration.
            info["dev_head_t"] = None
        for ch, kind in zip(info["chs"], info.get_channel_types(), strict=True):
            if kind in {"dbs", "ecog", "seeg"}:
                # The cached header does not preserve the original electrode frame.
                ch["coord_frame"] = FIFF.FIFFV_COORD_UNKNOWN
            elif kind in {"mag", "grad", "ref_meg"} and not chunk.header.get(
                "ch_coil_types"
            ):
                ch["coord_frame"] = FIFF.FIFFV_COORD_UNKNOWN
        infos.append(info)
    return infos


def _same_sensor_geometry(first: mne.Info, other: mne.Info) -> bool:
    """Compare ordered sensor identities and recorded geometry, not array shape."""
    import numpy as np

    if first.ch_names != other.ch_names:
        return False
    for left, right in zip(first["chs"], other["chs"], strict=True):
        if any(
            left[key] != right[key]
            for key in ("kind", "coil_type", "unit", "coord_frame")
        ):
            return False
        if not np.allclose(left["loc"], right["loc"], rtol=0, atol=1e-9, equal_nan=True):
            return False
    a, b = first["dev_head_t"], other["dev_head_t"]
    if a is None or b is None:
        return a is b
    return bool(
        (a["from"], a["to"]) == (b["from"], b["to"])
        and np.allclose(a["trans"], b["trans"], rtol=0, atol=1e-9)
    )


def _has_duplicate_onsets(events: pd.DataFrame, event_type: str) -> bool:
    triggers = events.loc[events["type"] == event_type]
    return bool(triggers.duplicated(subset=["timeline", "start"]).any())


def _build_subject_evoked(
    neuro_extractor: _NeuroExtractorWithInfo,
    events: pd.DataFrame,
    validation: StudyValidation,
    subject_id: str,
) -> tuple[mne.EvokedArray, str, bool] | None:
    """Build an ``mne.EvokedArray`` for one subject using the cached neuro extractor.

    Uses a :class:`~neuralset.dataloader.Segmenter` to slice the cached
    :class:`~neuralset.extractors.neuro.MneTimedArray` into epoch windows
    time-locked to ``validation.event_type``, then averages across trials.
    The :class:`mne.Info` is obtained via
    :meth:`~neuralfetch.utils.validation.builders._NeuroExtractorWithInfo.get_info`
    (a cache-hit call after :meth:`~neuralset.extractors.BaseExtractor.prepare`).

    No raw files are read from disk — all data comes from the extractor's
    exca cache, which is shared with the ``SlidingWindow`` decoding/encoding
    steps.

    The cached data is scaled per recording (e.g. ``RobustScaler``). Each trial
    is mapped back to native units (T for MEG, V for EEG/iEEG) with its own
    recording's scaler statistics from the cache header; see
    :func:`_to_native_units` for when that is not possible, in which case the
    evoked stays in arbitrary units.

    ``batch.data["neuro"]`` can have a global channel axis. Channel slots are
    always resolved against the cached recording names, even at equal widths.
    Ambiguous recording identities, geometry, and trigger onsets are withheld.

    Parameters
    ----------
    neuro_extractor : _NeuroExtractorWithInfo
        Prepared neuro extractor (``prepare()`` must have been called).
    events : pd.DataFrame
        Full events DataFrame (all subjects); filtered internally to ``subject_id``.
    validation : StudyValidation
        Validation config providing epoch window (``start``, ``stop``) and
        ``event_type``.
    subject_id : str
        Subject identifier to filter from ``events``.

    Returns
    -------
    tuple of (mne.EvokedArray, str, bool) or None
        The trial-averaged evoked response, its label (``"ERP"``, ``"ERF"``, or
        ``"Evoked"``), and whether it is in native units (``False``: arbitrary
        scaled units), or ``None`` if the subject has no usable data.
    """
    import mne

    import neuralset as ns

    subj_events = events.loc[events.subject == subject_id]
    if subj_events.empty:
        return None

    if _has_duplicate_onsets(subj_events, validation.event_type):
        logger.warning(
            "Evoked plot withheld for %s: simultaneous %s triggers are ambiguous.",
            subject_id,
            validation.event_type,
        )
        return None

    segmenter = ns.dataloader.Segmenter(
        start=validation.start,
        duration=validation.stop - validation.start,
        trigger_query=f'type=="{validation.event_type}"',
        extractors={"neuro": neuro_extractor._extractor},
        drop_incomplete=True,
    )
    try:
        dset = segmenter.apply(subj_events)
    except RuntimeError as exc:
        logger.warning("Evoked plot unavailable for %s: %s", subject_id, exc)
        return None
    if not len(dset):
        return None
    timelines = {trigger.timeline for trigger in dset.segments.unique_triggers()[0]}
    infos = _recording_infos(neuro_extractor, subj_events, timelines)
    if infos is None:
        logger.warning(
            "Evoked plot withheld for %s: recording source is ambiguous.", subject_id
        )
        return None
    info = infos[0]
    per_recording = neuro_extractor.channel_order == "per_recording"
    for other in infos[1:]:
        if set(other.ch_names) == set(info.ch_names) and not per_recording:
            picks = [other.ch_names.index(name) for name in info.ch_names]
            other = mne.pick_info(other, picks)
        if info["sfreq"] != other["sfreq"] or not _same_sensor_geometry(info, other):
            logger.warning(
                "Evoked plot withheld for %s: incompatible channel order, geometry or sampling rate.",
                subject_id,
            )
            return None

    dset.prepare()
    batch = dset.load_all()
    neuro = batch.data["neuro"].numpy()
    # Private NeuralSet slot lookup: this is the mapping MneRaw authenticated
    # for this batch, not a positional inference from the vector width.
    ch_idx = neuro_extractor._get_channels(info.ch_names)
    if (
        neuro.ndim != 3
        or len(ch_idx) != len(info.ch_names)
        or len(set(ch_idx)) != len(ch_idx)
        or any(i < 0 or i >= neuro.shape[1] for i in ch_idx)
    ):
        logger.warning("Evoked plot withheld for %s: invalid channel slots.", subject_id)
        return None
    native = _to_native_units(neuro, batch, neuro_extractor, subj_events)
    if native is not None:
        neuro = native
    neuro = neuro[:, ch_idx, :]

    evoked = mne.EvokedArray(
        neuro.mean(axis=0), info, tmin=validation.start, nave=neuro.shape[0]
    )

    raw_et = neuro_extractor.event_types
    et = raw_et[0] if isinstance(raw_et, tuple) else raw_et
    label = _evoked_kind_label(et, info)

    return evoked, label, native is not None
