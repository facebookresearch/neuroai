# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MNE Raw objects from fNIRS deposits that ship MATLAB arrays instead of BIDS,
so that ``FnirsExtractor`` reads them unchanged.

- :func:`cw_raw`: continuous-wave intensities as ``fnirs_cw_amplitude``
  channels named ``S<source>_D<detector> <wavelength>``, with optode positions
  and wavelengths in ``loc`` as ``mne.io.read_raw_snirf`` sets them.
- :func:`hb_raw`: HbO/HbR as ``hbo``/``hbr`` channels, for deposits that ship
  no intensities (:func:`hb_pairs_raw` when they give optode pairs).
- :func:`bbci_hb_raw`: HbO/HbR stored channel by channel (``ch1``, ``ch2``...)
  in a BBCI toolbox export.
- :func:`bbci_events`: the markers of a BBCI toolbox ``mrk`` structure.
- :func:`od_as_cw`: optical density as continuous-wave intensity, for
  deposits that ship optical density only.
- :func:`homer_nirs`: a Homer2 ``.nirs`` file (MATLAB v5 or v7.3) as an MNE
  Raw of its intensities and the ``Stimulus`` events of its ``s`` matrix.
- :func:`snirf_stimuli`: the ``Stimulus`` events of a SNIRF file's stim groups, as
  stored (for SNIRF deposits outside BIDS).
"""

import re
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.io.constants import FIFF

from neuralset.events import study

#: Homer ``SD.SpatialUnit`` -> meters.
_HOMER_UNITS: dict[str, float] = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}


def standard_positions(labels: tp.Sequence[str]) -> np.ndarray:
    """Positions (m) of 10-05 labels in MNE's template montage (colin27_1005),
    in the montage's native frame, not transformed to MNE's head frame."""
    builtin = mne.channels.get_builtin_montages()
    name = "colin27_1005" if "colin27_1005" in builtin else "standard_1005"
    positions = mne.channels.make_standard_montage(name).get_positions()["ch_pos"]
    return np.array([positions[label] for label in labels])


def cw_raw(
    data: np.ndarray,
    sfreq: float,
    sources: tp.Sequence[int],
    detectors: tp.Sequence[int],
    wavelengths: tp.Sequence[float],
    source_pos: tp.Mapping[int, np.ndarray],
    detector_pos: tp.Mapping[int, np.ndarray],
) -> mne.io.RawArray:
    """Continuous-wave intensities as an MNE Raw.

    *data* is (samples, measurements); measurement ``i`` is the light of
    *wavelengths*[i] nm from source *sources*[i] to detector *detectors*[i],
    whose positions (m) *source_pos* and *detector_pos* give. Channels are
    reordered pair by pair, wavelengths ascending, as MNE's fNIRS functions
    require.
    """
    pairs = list(dict.fromkeys(zip(sources, detectors)))
    order = sorted(
        range(len(wavelengths)),
        key=lambda i: (pairs.index((sources[i], detectors[i])), wavelengths[i]),
    )
    names = [f"S{sources[i]}_D{detectors[i]} {wavelengths[i]:g}" for i in order]
    info = mne.create_info(names, sfreq, "fnirs_cw_amplitude", verbose="ERROR")
    for channel, i in zip(info["chs"], order):
        src = np.asarray(source_pos[sources[i]], dtype=float)
        det = np.asarray(detector_pos[detectors[i]], dtype=float)
        channel["loc"][:3] = (src + det) / 2
        channel["loc"][3:6] = src
        channel["loc"][6:9] = det
        channel["loc"][9] = wavelengths[i]
    return mne.io.RawArray(np.asarray(data)[:, order].T, info, verbose="ERROR")


def hb_raw(
    hbo: np.ndarray,
    hbr: np.ndarray,
    sfreq: float,
    positions: np.ndarray,
    numbers: tp.Sequence[int] | None = None,
) -> mne.io.RawArray:
    """HbO and HbR, each (samples, channels) in mol/L, as an MNE Raw.

    Channel ``k`` (the deposit's channel *numbers*, else 1, 2...) is named
    ``S<k>_D<k> hbo``/``hbr``: MNE's fNIRS functions need source-detector
    names, and these deposits give channel positions (*positions*, (channels,
    3) in m, NaN when unknown), not optode pairs, so the source and detector
    positions are the channel's.
    """
    n_channels = hbo.shape[1]
    numbers = list(numbers) if numbers is not None else list(range(1, n_channels + 1))
    names = [f"S{k}_D{k} {kind}" for k in numbers for kind in ("hbo", "hbr")]
    types = ["hbo", "hbr"] * n_channels
    info = mne.create_info(names, sfreq, types, verbose="ERROR")
    for index, channel in enumerate(info["chs"]):
        channel["loc"][:9] = np.tile(positions[index // 2], 3)
    data = np.empty((2 * n_channels, hbo.shape[0]))
    data[0::2], data[1::2] = hbo.T, hbr.T
    return mne.io.RawArray(data, info, verbose="ERROR")


def hb_pairs_raw(
    hbo: np.ndarray,
    hbr: np.ndarray,
    sfreq: float,
    pairs: tp.Sequence[tuple[int, int]],
    source_pos: tp.Mapping[int, np.ndarray],
    detector_pos: tp.Mapping[int, np.ndarray],
) -> mne.io.RawArray:
    """HbO and HbR, each (samples, channels) in mol/L, of channels measured
    between the optode *pairs* (source, detector), as an MNE Raw with channels
    ``S<source>_D<detector> hbo``/``hbr`` and their optode positions (m)."""
    names = [f"S{s}_D{d} {kind}" for s, d in pairs for kind in ("hbo", "hbr")]
    info = mne.create_info(names, sfreq, ["hbo", "hbr"] * len(pairs), verbose="ERROR")
    for index, channel in enumerate(info["chs"]):
        source, detector = pairs[index // 2]
        src = np.asarray(source_pos[source], dtype=float)
        det = np.asarray(detector_pos[detector], dtype=float)
        channel["loc"][:3] = (src + det) / 2
        channel["loc"][3:6] = src
        channel["loc"][6:9] = det
    data = np.empty((2 * len(pairs), hbo.shape[0]))
    data[0::2], data[1::2] = hbo.T, hbr.T
    return mne.io.RawArray(data, info, verbose="ERROR")


def bbci_hb_raw(mat: dict[str, tp.Any], name: str) -> mne.io.RawArray:
    """HbO/HbR of a BBCI toolbox export holding one array per channel (``ch1``
    to ``ch<2n>``: the ``Ch<k>oxy`` channels, then the ``Ch<k>deoxy`` ones of
    the same channels, as ``nfo.clab`` lists them), scaled from ``dat.yUnit`` to mol/L (``mM*cm``:
    concentration times path length, scaled x 1e-3 and not divided by a path
    length). The exports carry no channel positions, so they are NaN; *name*
    labels errors."""
    labels = [str(label) for label in np.atleast_1d(mat["nfo"].clab)]
    n_channels = len(labels) // 2
    parsed = [re.fullmatch(r"Ch0*(\d+)(oxy|deoxy)", label) for label in labels]
    found = [(int(m.group(1)), m.group(2)) if m else (0, "") for m in parsed]
    numbers = [k for k, _ in found[:n_channels]]
    expected = [(k, kind) for kind in ("oxy", "deoxy") for k in numbers]
    if found != expected:
        raise ValueError(f"{name}: unexpected channels {labels}")
    unit = str(mat["dat"].yUnit)
    scale = {"mmol/L": 1e-3, "mM*cm": 1e-3}.get(unit)
    if scale is None:
        raise ValueError(f"{name}: unexpected unit {unit}")
    data = np.stack([mat[f"ch{k}"] for k in range(1, len(labels) + 1)], axis=1) * scale
    positions = np.full((n_channels, 3), np.nan)
    hbo, hbr = data[:, :n_channels], data[:, n_channels:]
    return hb_raw(hbo, hbr, float(mat["nfo"].fs), positions, numbers)


def od_as_cw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Optical density channels as continuous-wave intensity ``exp(-OD)``; any
    other recording unchanged.

    MNE's ``optical_density`` returns ``-log(I / mean(I))``, so on ``exp(-OD)``
    it gives back the shipped optical density plus a per-channel constant (the
    log of the channel's mean ``exp(-OD)``), which TDDR, band-pass filtering and
    the Beer-Lambert law (linear) carry as a constant offset: the CW
    preprocessing of ``FnirsExtractor`` then applies unchanged.
    """
    if "fnirs_od" not in raw.get_channel_types(unique=True):
        return raw
    raw = raw.copy().pick("fnirs_od").load_data()
    raw.apply_function(lambda od: np.exp(-od), picks="all", channel_wise=False)
    for channel in raw.info["chs"]:
        # set_channel_types would not convert the data: set the CW coil directly
        channel["coil_type"] = FIFF.FIFFV_COIL_FNIRS_CW_AMPLITUDE
        channel["unit"] = FIFF.FIFF_UNIT_V
    return raw


def bbci_events(
    mrk: tp.Any, labels: tp.Mapping[str, str], duration: float = 0.0
) -> pd.DataFrame:
    """``Stimulus`` events of a BBCI toolbox ``mrk`` structure: ``time`` in ms,
    the class of each marker from ``y`` (one row per class of ``className``),
    renamed by *labels*."""
    classes = np.atleast_1d(mrk.className)
    onehot = np.atleast_2d(mrk.y)
    if onehot.shape[0] != len(classes):  # a single class: y is a vector
        onehot = onehot.reshape(len(classes), -1)
    names = [str(classes[i]) for i in onehot.argmax(axis=0)]
    return pd.DataFrame(
        {
            "type": "Stimulus",
            "start": np.atleast_1d(mrk.time) / 1000.0,
            "duration": duration,
            "description": [labels.get(name, name) for name in names],
        }
    )


def device_event(
    method: tp.Callable[..., tp.Any], timeline: dict[str, tp.Any], **kwargs: tp.Any
) -> dict[str, tp.Any]:
    """The ``Fnirs`` event of a recording loaded by *method* (the study's
    ``_load_raw``, with *kwargs*)."""
    loader = study.SpecialLoader(method=method, timeline=timeline, **kwargs)
    return {"type": "Fnirs", "start": 0.0, "filepath": loader.to_json()}


def _text(value: tp.Any) -> str:
    """A MATLAB string: as scipy loads it (``str``), or as HDF5 stores it (UTF-16
    code units)."""
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if not array.size:  # an empty MATLAB string
        return ""
    if array.dtype.kind in "iuf":
        return "".join(map(chr, array.ravel().astype(int)))
    return str(array.item()) if array.size == 1 else ""


def _load_homer(path: Path) -> dict[str, tp.Any]:
    """``d``, ``t``, ``s``, ``SD`` (a dict) and ``CondNames`` (strings) of a Homer
    ``.nirs`` file, saved as MATLAB v5 or v7.3 (HDF5, arrays stored transposed)."""
    import scipy.io

    try:
        mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError:  # v7.3
        import h5py

        with h5py.File(path, "r") as nirs:
            group = nirs["SD"]
            names = []
            if "CondNames" in nirs:
                names = [_text(nirs[ref][()]) for ref in nirs["CondNames"][()].ravel()]
            return {
                "d": nirs["d"][()].T,
                "t": nirs["t"][()].ravel(),
                "s": nirs["s"][()].T if "s" in nirs else None,
                "CondNames": names,
                "SD": {
                    key: value[()].T
                    for key, value in group.items()
                    if isinstance(value, h5py.Dataset)
                },
            }
    sd = mat["SD"]
    names = mat.get("CondNames")
    return {
        "d": mat["d"],
        "t": np.ravel(mat["t"]),
        "s": mat.get("s"),
        "CondNames": [] if names is None else [_text(n) for n in np.atleast_1d(names)],
        "SD": {key: getattr(sd, key) for key in sd._fieldnames},
    }


def homer_nirs(
    path: str | Path, unit: str | None = None
) -> tuple[mne.io.RawArray, pd.DataFrame]:
    """A Homer2 ``.nirs`` file as an MNE Raw and the ``Stimulus`` events of its
    ``s`` matrix.

    The Raw holds the continuous-wave intensities ``d`` (:func:`cw_raw`), channels
    in ``SD.MeasList`` order, optode positions ``SD.SrcPos`` / ``SD.DetPos`` in
    ``SD.SpatialUnit`` (*unit* replaces a missing or wrong one). The events have
    one row per non-zero sample of a column of ``s``: ``description`` the column's
    ``CondNames`` entry (its 1-based number when the file names none), ``value``
    the matrix value, ``duration`` 0 (Homer stores onsets only), ``start`` in
    seconds from the first sample. ``aux``, ``procResult`` and ``tIncMan`` are not
    read."""
    nirs = _load_homer(Path(path))
    time = np.asarray(nirs["t"], dtype=float)
    data = np.atleast_2d(np.asarray(nirs["d"], dtype=float))
    if data.shape[0] != len(time):
        data = data.T
    sd = nirs["SD"]
    measurements = np.atleast_2d(np.asarray(sd["MeasList"])).astype(int)
    if measurements.shape[1] < 4:
        measurements = measurements.T
    wavelengths = np.atleast_1d(np.asarray(sd["Lambda"], dtype=float)).ravel()
    unit = unit or _text(sd.get("SpatialUnit", "")).strip()
    if unit not in _HOMER_UNITS:
        raise ValueError(f"{path}: unknown SD.SpatialUnit {unit!r}")
    scale = _HOMER_UNITS[unit]
    sources = np.atleast_2d(np.asarray(sd["SrcPos"], dtype=float)) * scale
    detectors = np.atleast_2d(np.asarray(sd["DetPos"], dtype=float)) * scale
    # wavelengths truncated and sfreq averaged as mne.io.read_raw_snirf does
    channels = [(int(m[0]), int(m[1]), int(wavelengths[m[3] - 1])) for m in measurements]
    raw = cw_raw(
        data,
        float(np.mean(1.0 / np.diff(time))),
        [s for s, _, _ in channels],
        [d for _, d, _ in channels],
        [w for _, _, w in channels],
        {k + 1: p for k, p in enumerate(sources)},
        {k + 1: p for k, p in enumerate(detectors)},
    )
    # the file's channel order, as mne.io.read_raw_snirf keeps a SNIRF file's
    raw.reorder_channels([f"S{s}_D{d} {w}" for s, d, w in channels])
    rows = []
    marks = nirs["s"]
    if marks is not None and np.asarray(marks).size > 1:
        marks = np.asarray(marks, dtype=float)
        if marks.ndim == 1:
            marks = marks[:, None]
        if marks.shape[0] != len(time):
            marks = marks.T
        names = nirs["CondNames"]
        for k in range(marks.shape[1]):
            name = names[k].strip() if k < len(names) and names[k].strip() else str(k + 1)
            for index in np.flatnonzero(marks[:, k]):
                rows.append((time[index] - time[0], name, marks[index, k]))
    events = pd.DataFrame(rows, columns=["start", "description", "value"])
    events.insert(0, "type", "Stimulus")
    events.insert(2, "duration", 0.0)
    return raw, events.sort_values("start", kind="stable", ignore_index=True)


def snirf_stimuli(path: str | Path) -> pd.DataFrame:
    """The ``Stimulus`` events of a SNIRF file's stim groups (``/nirs/stim<n>``), as
    stored: one row per row of a group's ``data`` (onset, duration, amplitude as
    ``value``), ``description`` the group's ``name``, ``start`` in seconds from the
    first sample (an ``ms`` ``TimeUnit`` scaled; any other read as seconds). Rows
    repeated exactly are kept once (Homer3 exports store each group twice, as
    ``stim1`` and ``stim01``). Unlike MNE's annotations, durations are not cut at
    the end of the recording."""
    import h5py

    rows = []
    with h5py.File(path, "r") as snirf:
        nirs = snirf["nirs"]
        unit = nirs.get("metaDataTags/TimeUnit")
        scale = 1e-3 if unit is not None and _bytes_text(unit) == "ms" else 1.0
        first = float(np.ravel(nirs["data1/time"][()])[0])
        groups = [key for key in nirs if re.fullmatch(r"stim\d+", key)]
        for key in sorted(groups, key=lambda key: int(key[4:])):
            data = np.atleast_2d(nirs[f"{key}/data"][()])  # one stimulus: a vector
            if data.shape[1] < 3:  # no stimulus
                continue
            name = _bytes_text(nirs[f"{key}/name"])
            for onset, duration, value in data[:, :3]:
                rows.append(((onset - first) * scale, duration * scale, name, value))
    events = pd.DataFrame(rows, columns=["start", "duration", "description", "value"])
    events = events.drop_duplicates(ignore_index=True)
    events.insert(0, "type", "Stimulus")
    return events.sort_values("start", kind="stable", ignore_index=True)


def _bytes_text(dataset: tp.Any) -> str:
    """The string of an HDF5 scalar or one-element string dataset."""
    value = np.ravel(dataset[()])[0]
    return value.decode() if isinstance(value, bytes) else str(value)
