# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generic studies of the OpenNeuro fNIRS datasets that have no dedicated class,
and their base class.

One ``BidsFnirs`` class per dataset, named after its accession number
(``Ds005777`` ...), so that a root holding every dataset folder
can be passed as ``path``. Events are the ``Fnirs`` recording and the rows of
its BIDS ``events.tsv`` (the SNIRF stimuli when there is none), without stimulus
features. Only the ``nirs`` recordings and the root sidecars are downloaded, so
EEG+fNIRS datasets load their fNIRS recordings only. Datasets with a dedicated class (e.g.
``Luke2021Analysis`` for ds005964, ``Yucel2025Quantifying`` for ds006377) are not
listed. SNIRF files whose metadata MNE rejects are read through a small overlay
(:func:`_snirf_fixes`), time-domain recordings as continuous-wave ones
(``TD_MOMENTS_AS_CW``). Recordings MNE still cannot read are skipped
(``SKIPPED_RECORDINGS``).

The base class (:class:`_OpenNeuroNemarFnirs`) and :func:`_make_class` also serve
datasets defined elsewhere: NEMAR repositories (``nm*``), private NEMAR copies
downloaded with the ``nemar`` CLI (``PRIVATE``), and estimated optode positions
(``positions_source``). ``DATASETS`` holds the repository metadata of each
dataset defined here.
"""

import json
import logging
import os
import re
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsFnirs
from neuralfetch.utils import fnirs_placement
from neuralset import utils as nutils
from neuralset.events import study

logger = logging.getLogger(__name__)

#: Files to download: the root sidecars and the ``nirs`` folders (essential root
#: files such as ``participants.tsv`` always come along).
INCLUDE: tuple[str, ...] = ("/*.json", "/sub-*/**/nirs/**")
#: Not downloaded from the private NEMAR copies: the source release as it was
#: downloaded, and the conversion code.
PRIVATE_EXCLUDE: tuple[str, ...] = ("sourcedata/**", "code/**")
#: NEMAR's estimated optode placements (fsaverage mm), read by the classes whose
#: ``positions_source`` is ``nemar-heuristic:<tier>``: per-recording tables
#: (tiers T1-T6) or the text placements of the dataset (``paper_optodes.tsv``, T7p).
MONTAGE_DERIVATIVE = "derivatives/fnirs-montage"
#: Plausible median source-detector distance (m) of an estimated montage.
_HEURISTIC_SD_RANGE = (0.015, 0.05)
#: A recording's median source-detector distance (m) under which its stored
#: positions are in a wrong unit (no montage's typical pair is that short), and the
#: separation the power-of-10 fix aims at (:func:`_fix_position_unit`).
_MIN_MEDIAN_SD, _TYPICAL_SD = 0.01, 0.03

#: SNIRF datasets over this size are linked, not copied, by :func:`_snirf_overlay`.
_LINK_BYTES = 1 << 20
#: Kernel Flow optode labels (``M016S02``: module 16, source 2) and the sources
#: and detectors of one module (Dubois et al. 2024, Sci. Rep. 14:17500).
_KERNEL_OPTODE = re.compile(r"M(\d+)([SD])(\d+)")
_KERNEL_MODULE = {"S": 3, "D": 6}
#: Spelled-out SNIRF length units and the symbols MNE reads.
_UNIT_SYMBOLS = {b"millimeter": b"mm", b"centimeter": b"cm", b"meter": b"m"}
#: BIDS ``NIRSCoordinateUnits`` -> meters.
_UNIT_METERS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}

#: Docstring note of the deposits whose SNIRF fiducials are fsaverage's.
_FSAVERAGE_NOTE = (
    "Positions: as MNE reads them from the SNIRF, with fiducials at fsaverage's MNI "
    "positions (LPA at -80.6, -29.1, -41.3 mm) labeled head frame, so the "
    "coordinates are fsaverage MNI, not a head frame fitted to the participant."
)

#: Class name (accession number) -> repository metadata: title, SPDX license,
#: version DOI, year and authors of the onboarded snapshot; ``placement``: the paper
#: placement of a deposit's flat probe drawing (:class:`~neuralfetch.utils.fnirs_placement.Placement`).
DATASETS: dict[str, dict[str, tp.Any]] = {
    "Ds005777": {
        "title": "Electrical_Morphine_Placebo_2018",
        "licence": "CC0-1.0",
        "doi": "10.18112/openneuro.ds005777.v1.0.1",
        "year": "2025",
        "authors": "Peng, Ke and Yücel, Meryem and Steele, Sarah and Bittner, Edward and Aasted, Christopher and Hoeft, Mark and Lee, Arielle and George, Edward and Boas, David and Becerra, Lino and Borsook, David",
        "notes": _FSAVERAGE_NOTE,
    },
}


def _fix_position_unit(raw: tp.Any, name: str = "") -> None:
    """Scale the stored channel positions of ``raw`` (``loc``: midpoint, source and
    detector) when its median measured source-detector distance lies under
    :data:`_MIN_MEDIAN_SD`: positions written in another unit than the file states
    (Ds005929, Nm000692, Nm000693, Nm000711, Nm000746: 3 mm, centimetres read as
    millimetres; Nm000783: 1.8 mm; Mokienko2026Eeg: 0.3 mm), by the power of 10 bringing
    it nearest :data:`_TYPICAL_SD`. Beer-Lambert and every distance threshold read
    these separations. Fiducials and digitized points stay."""
    picks = mne.pick_types(raw.info, fnirs=True)
    if not len(picks):
        return
    dists = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
    measured = dists[np.isfinite(dists) & (dists > 0)]
    if not len(measured) or np.median(measured) >= _MIN_MEDIAN_SD:
        return
    median = float(np.median(measured))
    factor = 10.0 ** round(float(np.log10(_TYPICAL_SD / median)))
    for index in picks:
        raw.info["chs"][index]["loc"][:9] *= factor
    logger.info(
        "%s: median source-detector distance %.2g mm, positions scaled by %g",
        name,
        1000 * median,
        factor,
    )


class _OpenNeuroNemarFnirs(BidsFnirs):
    dataset_name: tp.ClassVar[str]
    # sidecars of community datasets often name channels differently from the
    # SNIRF file (e.g. ``S1-D1-690.0`` for ``S1_D1 690``): keep the SNIRF channels
    ON_CH_MISMATCH: tp.ClassVar[str] = "warn"
    TD_MOMENTS_AS_CW: tp.ClassVar[bool] = True
    #: Private NEMAR copy: nemar-py downloads published versions only.
    PRIVATE: tp.ClassVar[bool] = False
    #: Where the optode positions come from: ``"recording"`` (as stored in the
    #: files), ``"nemar-heuristic:<tier>"`` (NEMAR's estimated placements in
    #: ``derivatives/fnirs-montage``, used for recordings without positions;
    #: tiers are defined in that derivative's README) or ``"none"`` (HbO/HbR
    #: copies without positions: usable, but not by models that embed positions).
    positions_source: tp.ClassVar[str] = "recording"
    #: Recordings skipped, by ``sub-<label>`` or BIDS basename: those MNE cannot read
    #: and those that break extraction (set per dataset by :func:`_make_class`).
    SKIPPED_RECORDINGS: tp.ClassVar[frozenset[str]] = frozenset()
    #: Paper placement of a deposit's flat probe drawing (its metadata's
    #: ``placement``), written into its recordings; ``None``: positions as stored.
    FNIRS_PLACEMENT: tp.ClassVar[fnirs_placement.Placement | None] = None

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self._placement() is not None:  # the placed positions: new events, caches
            self.version = f"placed-{fnirs_placement.PLACEMENT_VERSION}"

    def _placement(self) -> fnirs_placement.Placement | None:
        """The paper placement of a study whose deposit stores flat probe drawings
        (:attr:`FNIRS_PLACEMENT`), written into its recordings."""
        return self.FNIRS_PLACEMENT

    def _device_filepath(self, timeline: dict[str, tp.Any], fpath: Path) -> str:
        """A placed study's recordings load with their placement (a new cache key)."""
        if self._placement() is None:
            return super()._device_filepath(timeline, fpath)
        version = fnirs_placement.PLACEMENT_VERSION
        loader = study.SpecialLoader(
            method=self._load_raw, timeline=timeline, placement=version
        )
        return loader.to_json()

    def _download(self, overwrite: bool = False) -> None:
        if self.PRIVATE:
            heuristic = self.positions_source.startswith("nemar-heuristic")
            download.NemarCli(
                study=self.dataset_name,
                dset_dir=self.path,
                exclude=list(PRIVATE_EXCLUDE),
                include=[f"{MONTAGE_DERIVATIVE}/**"] if heuristic else [],
            ).download(overwrite=overwrite)
            return
        backend = (
            download.Nemar if self.dataset_name.startswith("nm") else download.Openneuro
        )
        backend(
            study=self.dataset_name, dset_dir=self.path, include=list(INCLUDE)
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Every recording but the skipped ones (:attr:`SKIPPED_RECORDINGS`)."""
        skipped = self.SKIPPED_RECORDINGS
        for timeline in super().iter_timelines():
            subject = f"sub-{timeline['subject']}"
            if subject in skipped or self._get_bids_path(timeline).basename in skipped:
                continue
            yield timeline

    def _parse_bids_events(self, events_path: tp.Any) -> pd.DataFrame:
        """BIDS events with string ``description``: numeric ``trial_type`` codes
        (``11``, or ``11.0`` once read as float) become labels (``"11"``)."""
        events = super()._parse_bids_events(events_path)
        if "description" in events:
            events["description"] = events["description"].map(_label)
        return events

    def _snirf_file(self, timeline: dict[str, tp.Any]) -> Path:
        """The recording's SNIRF file, or, when MNE rejects some of its metadata
        (:func:`_snirf_fixes`), an overlay of it under ``<path>/prepare/snirf``."""
        bids_path = self._get_bids_path(timeline)
        fpath = Path(bids_path.fpath)
        fixes = _snirf_fixes(fpath, str(bids_path.subject))
        if not fixes:
            return fpath
        relative = fpath.relative_to(self._timeline_bids_root(timeline))
        return _snirf_overlay(fpath, self.path / "prepare" / "snirf" / relative, fixes)

    def _read_snirf(self, timeline: dict[str, tp.Any]) -> tp.Any:
        with nutils.ignore_all():
            return mne.io.read_raw_snirf(self._snirf_file(timeline), verbose="ERROR")

    def _load_raw(
        self, timeline: dict[str, tp.Any], placement: str | None = None
    ) -> tp.Any:
        """``read_raw_bids``, or the SNIRF file alone when MNE rejects the file
        as it is (read through its overlay) or its sidecars are broken or retype
        the fNIRS channels (e.g. as ``MISC``): SNIRF files carry their own
        channel types and optode positions, in meters after a unit fix
        (:func:`_fix_position_unit`). Recordings without positions take NEMAR's
        estimated ones (``positions_source``), and Kernel Flow channels are named
        after their optodes (:func:`_kernel_channel_names`). With ``placement``
        (the events' loader argument), a flat drawing takes its paper placement
        (:meth:`_placement`, :func:`~neuralfetch.utils.fnirs_placement.place`)."""
        raw = self._load_recording(timeline)
        _fix_position_unit(raw, type(self).__name__)
        if self.positions_source.startswith("nemar-heuristic"):
            # before renaming: the estimated tables use the file's optode indices
            self._set_heuristic_positions(raw, timeline)
        placed = self._placement() if placement else None
        if placed is not None:  # head frame of fsaverage, its fiducials
            fnirs_placement.place(raw, placed)
        else:
            self._set_coordsystem_fiducials(raw, timeline)
        return _kernel_channel_names(raw, self._snirf_file(timeline))

    def _set_coordsystem_fiducials(
        self, raw: tp.Any, timeline: dict[str, tp.Any]
    ) -> None:
        """Replace the fiducials MNE gives a SNIRF file without landmarks (fsaverage's
        MNI ones, which hold only for optodes in MNI) with the nasion / LPA / RPA of the
        recording's BIDS ``*_coordsystem.json``, in the frame of its optodes (Ds007714,
        Ds007719: a digitizer frame with its origin at the inion)."""
        cardinal = {
            int(d["ident"]): d
            for d in raw.info["dig"] or []
            if int(d["kind"]) == mne.io.constants.FIFF.FIFFV_POINT_CARDINAL
        }
        fsaverage = mne.coreg.get_mni_fiducials("fsaverage", verbose=False)
        filled = {int(f["ident"]): f["r"] for f in fsaverage}
        if set(cardinal) != set(filled) or not all(
            np.allclose(cardinal[i]["r"], r, atol=1e-5) for i, r in filled.items()
        ):
            return
        landmarks = self._coordsystem_landmarks(timeline)
        if landmarks is not None:
            for ident, position in landmarks.items():
                cardinal[ident]["r"] = position

    def _coordsystem_landmarks(
        self, timeline: dict[str, tp.Any]
    ) -> dict[int, np.ndarray] | None:
        """FIFF ident (LPA 1, nasion 2, RPA 3) -> position (m) of the
        ``AnatomicalLandmarkCoordinates`` of *timeline*'s ``*_coordsystem.json`` (the
        one whose prefix its file name starts with), None without all three."""
        fpath = Path(self._get_bids_path(timeline).fpath)
        sidecars = [
            f
            for f in fpath.parent.glob("*_coordsystem.json")
            if fpath.name.startswith(f.name.removesuffix("coordsystem.json"))
        ]
        if not sidecars:
            return None
        sidecar = json.loads(max(sidecars, key=lambda f: len(f.name)).read_text("utf8"))
        coordinates = sidecar.get("AnatomicalLandmarkCoordinates") or {}
        names = {key.lower(): key for key in coordinates}
        keys = {
            1: "lpa",
            2: next((k for k in ("nz", "nas", "nasion") if k in names), ""),
            3: "rpa",
        }
        unit = sidecar.get("NIRSCoordinateUnits")
        if unit not in _UNIT_METERS or not all(k in names for k in keys.values()):
            return None
        return {
            ident: np.asarray(coordinates[names[key]], float) * _UNIT_METERS[unit]
            for ident, key in keys.items()
        }

    def _load_recording(self, timeline: dict[str, tp.Any]) -> tp.Any:
        """The recording as MNE reads it, channels named after the source and
        detector indices of the file (see :meth:`_load_raw`)."""
        fpath = self._get_bids_path(timeline).fpath
        snirf = self._snirf_file(timeline)
        with nutils.ignore_all():
            raw = self._as_cw(mne.io.read_raw_snirf(snirf, verbose="ERROR"))
        if snirf != Path(fpath):
            return raw  # read_raw_bids reads the file as it is
        try:
            bids_raw = super()._load_raw(timeline)
        except Exception as error:  # noqa: BLE001  (any sidecar parsing failure)
            logger.warning("Reading %s without its BIDS sidecars: %s", fpath, error)
            return raw
        if _n_fnirs(bids_raw) < _n_fnirs(raw):
            logger.warning(
                "Reading %s without its BIDS sidecars: fNIRS channels lost", fpath
            )
            return raw
        return bids_raw

    def _montage_table(self, timeline: dict[str, tp.Any]) -> Path:
        """NEMAR's estimated optode table of *timeline*'s recording: the
        per-recording ``*_space-fsaverage_optodes.tsv`` beside the raw
        ``*_optodes.tsv`` that applies to it (tiers T1-T6), else the dataset's
        ``paper_optodes.tsv`` (T7p)."""
        fpath = Path(self._get_bids_path(timeline).fpath)
        root = self._timeline_bids_root(timeline)
        derivative = root / MONTAGE_DERIVATIVE
        prefixes = [
            f.name.removesuffix("_optodes.tsv")
            for f in fpath.parent.glob("*_optodes.tsv")
            if fpath.name.startswith(f.name.removesuffix("optodes.tsv"))
        ]
        if prefixes:
            folder = derivative / fpath.parent.relative_to(root)
            table = folder / f"{max(prefixes, key=len)}_space-fsaverage_optodes.tsv"
            if table.exists():
                return table
        return derivative / "paper_optodes.tsv"

    def fsaverage_optodes(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        """NEMAR's estimated position (fsaverage, i.e. MNI305, in m) of each optode
        (``S1``, ``D1`` ...: the file's indices) of *timeline*'s montage
        (:meth:`_montage_table`)."""
        table = pd.read_csv(self._montage_table(timeline), sep="\t")
        return {
            str(row["name"]): np.array([row["x"], row["y"], row["z"]], float) / 1000
            for _, row in table.iterrows()
        }

    def _montage_distances(self, timeline: dict[str, tp.Any]) -> dict[str, float]:
        """Source-detector distance (m) of each channel of *timeline*'s montage
        that the derivative measured on the source's probe file
        (``sd_distance_kind`` other than ``template``)."""
        root = self._timeline_bids_root(timeline)
        derivative = root / MONTAGE_DERIVATIVE
        index = derivative / "montage_recordings.tsv"
        if not index.exists():
            return {}
        recording = Path(self._get_bids_path(timeline).fpath).relative_to(root)
        recordings = pd.read_csv(index, sep="\t", dtype=str)
        montage = recordings.loc[recordings["recording"] == str(recording), "montage_id"]
        if montage.empty:
            return {}
        table = derivative / "montages" / f"{montage.iloc[0]}_channels.tsv"
        if not table.exists():
            return {}
        channels = pd.read_csv(table, sep="\t", dtype={"sd_distance_mm": str})
        measured = ~channels["sd_distance_kind"].astype(str).str.startswith("template")
        distances = pd.to_numeric(channels["sd_distance_mm"], errors="coerce") / 1000
        keep = measured & distances.notna()
        return dict(zip(channels.loc[keep, "name"], distances[keep], strict=True))

    def _set_heuristic_positions(self, raw: tp.Any, timeline: dict[str, tp.Any]) -> None:
        """Place the optodes of a recording without positions at NEMAR's
        estimated placements (:meth:`_montage_table`), each channel keeping the
        separation measured on the source's probe file when the derivative gives
        it (:meth:`_montage_distances`); a recording with positions keeps them."""
        picks = mne.pick_types(raw.info, fnirs=True, exclude=[])
        if not len(picks):
            return
        distances = mne.preprocessing.nirs.source_detector_distances(raw.info, picks)
        if np.any(np.isfinite(distances) & (distances > 0)):
            return  # positions as recorded
        optodes = self.fsaverage_optodes(timeline)
        lengths = self._montage_distances(timeline)
        for index in picks:
            channel = raw.info["chs"][index]
            source, detector = channel["ch_name"].split(" ")[0].split("_")
            if source not in optodes or detector not in optodes:
                raise ValueError(
                    f"{type(self).__name__}: no estimated position for {source} or "
                    f"{detector} in {self._montage_table(timeline)}"
                )
            src, det = optodes[source], optodes[detector]
            middle = (src + det) / 2
            if channel["ch_name"] in lengths:  # the source probe's separation
                half = (
                    (det - src)
                    / np.linalg.norm(det - src)
                    * lengths[channel["ch_name"]]
                    / 2
                )
                src, det = middle - half, middle + half
            channel["loc"][:3], channel["loc"][3:6], channel["loc"][6:9] = (
                middle,
                src,
                det,
            )
        median = float(
            np.median(mne.preprocessing.nirs.source_detector_distances(raw.info, picks))
        )
        low, high = _HEURISTIC_SD_RANGE
        if not low <= median <= high:
            raise ValueError(
                f"{type(self).__name__}: estimated montage has an implausible median "
                f"source-detector distance ({1000 * median:.1f} mm)"
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """BIDS events (or SNIRF stimuli) on the recording's time axis, in
        seconds from its first sample, where MNE starts the recording.

        - ``events.tsv`` onsets that are 1-based sample indices (WashU HD-DOT:
          ds007473, ds008798) are converted to seconds, with their durations,
          when the SNIRF stimuli confirm it (:func:`_in_samples`).
        - SNIRF clocks can start after 0 (31 of the 690 ds006377 recordings
          start at 6-24 s). SNIRF stimuli are on the SNIRF clock, and so is an
          ``events.tsv`` that copies them (ds006377): those onsets are shifted.
          Other ``events.tsv`` onsets are relative to the first sample, as BIDS
          specifies (ds004830, whose SNIRF files carry no stimuli).
        """
        events = super()._load_timeline_events(timeline)
        first, step, n_samples, snirf_onsets = _snirf_clock(self._snirf_file(timeline))
        stimuli = events.type == "Stimulus"
        starts = pd.to_numeric(events.loc[stimuli, "start"], errors="coerce")
        if not len(snirf_onsets) or starts.isna().any():
            return events
        durations = pd.to_numeric(events.loc[stimuli, "duration"], errors="coerce")
        if _in_samples(starts, durations, n_samples, step, snirf_onsets - first):
            events.loc[stimuli, "start"] = (starts - 1) * step
            events.loc[stimuli, "duration"] = durations * step
            return events
        gaps = np.abs(starts.to_numpy()[:, None] - snirf_onsets[None, :]).min(axis=1)
        if first and (gaps < 1e-3).all():
            events.loc[stimuli, "start"] = starts - first
        return events


def _snirf_fixes(fpath: Path, subject: str) -> dict[str, tp.Any]:
    """HDF5 path -> value of the SNIRF metadata MNE (1.13) rejects, where the
    file and its BIDS sidecar determine the value:

    - 2-D ``probe/landmarkLabels`` (WashU HD-DOT: ds007473, ds008798):
      flattened;
    - spelled-out ``LengthUnit`` (``millimeter``): its symbol;
    - ``dimensionless`` ``dataUnit``: no unit, which MNE reads as a scale of 1;
    - no ``SubjectID``: the BIDS subject;
    - no ``TimeUnit``: ``s`` or ``ms``, whichever makes the sampling step match
      the ``SamplingFrequency`` of the BIDS sidecar within 1 %; none otherwise,
      and MNE still rejects the file.

    The Cambridge files (ds007714, ds007719) need the last four.
    """
    fixes: dict[str, tp.Any] = {}
    with h5py.File(fpath, "r") as snirf:
        nirs = snirf["nirs"]
        labels = nirs.get("probe/landmarkLabels")
        if labels is not None and labels.ndim > 1:
            fixes["/nirs/probe/landmarkLabels"] = labels[()].ravel()
        meta = nirs["metaDataTags"]
        length = _first(meta.get("LengthUnit"))
        if length in _UNIT_SYMBOLS:
            fixes["/nirs/metaDataTags/LengthUnit"] = np.bytes_(_UNIT_SYMBOLS[length])
        if _first(nirs.get("data1/measurementList1/dataUnit")) == b"dimensionless":
            fixes["/nirs/data1/measurementList1/dataUnit"] = np.bytes_(b"")
        if "SubjectID" not in meta:
            fixes["/nirs/metaDataTags/SubjectID"] = np.bytes_(subject.encode())
        if "TimeUnit" not in meta:
            unit = _time_unit(nirs["data1/time"], _sidecar_frequency(fpath))
            if unit is not None:
                fixes["/nirs/metaDataTags/TimeUnit"] = np.bytes_(unit)
    return fixes


def _first(dataset: tp.Any) -> tp.Any:
    return None if dataset is None else np.asarray(dataset[()]).ravel()[0]


def _sidecar_frequency(fpath: Path) -> float | None:
    sidecar = fpath.with_suffix(".json")
    if not sidecar.exists():
        return None
    frequency = json.loads(sidecar.read_text("utf8")).get("SamplingFrequency")
    return float(frequency) if isinstance(frequency, (int, float)) else None


def _time_unit(time: tp.Any, frequency: float | None) -> bytes | None:
    """``s`` or ``ms``, whichever makes the step of a SNIRF ``time`` vector (or
    its ``[start, step]`` pair) match *frequency* within 1 %."""
    if not frequency or len(time) < 2:
        return None
    step = float(time[1]) if len(time) == 2 else float(np.median(np.diff(time[:1000])))
    for unit, scale in ((b"s", 1.0), (b"ms", 1e3)):
        if step > 0 and abs(scale / step / frequency - 1) < 0.01:
            return unit
    return None


def _snirf_overlay(source: Path, overlay: Path, fixes: dict[str, tp.Any]) -> Path:
    """A SNIRF file with *fixes* that leaves *source* untouched: its datasets
    over ``_LINK_BYTES`` (the time series) are HDF5 external links to *source*,
    the rest is copied (linking it too makes MNE reopen *source* for every
    channel field: 137 s instead of 17 s to read a WashU HD-DOT header). Written
    once, rewritten when *source* moves or changes."""
    if overlay.exists() and overlay.stat().st_mtime >= source.stat().st_mtime:
        with h5py.File(overlay, "r") as existing:
            if existing.attrs.get("source") == str(source):
                return overlay
    overlay.parent.mkdir(parents=True, exist_ok=True)
    partial = overlay.with_name(f".{overlay.name}.{os.getpid()}")
    with h5py.File(source, "r") as src, h5py.File(partial, "w") as dst:
        big: list[str] = []
        src.visititems(
            lambda name, obj: (
                big.append(f"/{name}")
                if isinstance(obj, h5py.Dataset) and obj.nbytes > _LINK_BYTES
                else None
            )
        )
        rebuilt = set()  # groups holding a fixed or a linked dataset
        for path in [*fixes, *big]:
            parts = path.strip("/").split("/")[:-1]
            rebuilt |= {"/" + "/".join(parts[:i]) for i in range(len(parts) + 1)}
        for group in sorted(rebuilt, key=len):
            dst.require_group(group)
            for name in src[group]:
                path = f"{group.rstrip('/')}/{name}"
                if path in fixes or path in rebuilt:
                    continue
                if path in big:
                    dst[path] = h5py.ExternalLink(str(source), path)
                else:
                    src.copy(src[path], dst[group], name=name)
        for path, value in fixes.items():
            dst[path] = value
        dst.attrs["source"] = str(source)
    os.replace(partial, overlay)
    return overlay


def _in_samples(
    starts: pd.Series,
    durations: pd.Series,
    n_samples: int,
    step: float,
    snirf_onsets: np.ndarray,
) -> bool:
    """Whether ``events.tsv`` onsets and durations are counted in samples, onsets
    1-based: whole numbers, events running past the recording when read as
    seconds but inside it when read as samples, and onsets matching the SNIRF
    stimuli (*snirf_onsets*, in seconds from the first sample) within half a
    sample once converted."""
    values = pd.concat([starts, durations.fillna(0)]).to_numpy(dtype=float)
    if not len(starts) or not np.allclose(values, values.round()):
        return False
    ends = starts + durations.fillna(0)
    if ends.max() <= n_samples * step or starts.min() < 1 or ends.max() - 1 > n_samples:
        return False
    converted = (starts.to_numpy() - 1) * step
    gaps = np.abs(converted[:, None] - snirf_onsets[None, :]).min(axis=1)
    return bool((gaps < step / 2).all())


def _snirf_clock(fpath: tp.Any) -> tuple[float, float, int, np.ndarray]:
    """Time of the first sample of a SNIRF file, its sampling step and number of
    samples, and the onsets of its stimuli (times in seconds)."""
    with h5py.File(fpath, "r") as snirf:
        nirs = snirf["nirs"]
        time = nirs["data1/time"]
        first = float(time[0])
        n_samples = int(nirs["data1/dataTimeSeries"].shape[0])
        if len(time) == 2:  # [start, step]
            step = float(time[1])
        else:
            step = float(np.median(np.diff(time[:1000])))
        onsets = [
            np.atleast_2d(nirs[f"{key}/data"][()])[:, 0]
            for key in nirs
            if key.startswith("stim") and "data" in nirs[key]
        ]
        unit = nirs.get("metaDataTags/TimeUnit")
        unit = np.asarray(unit).ravel()[0] if unit is not None else b"s"
    scale = 1e-3 if unit in (b"ms", "ms") else 1.0
    stims = np.concatenate(onsets) if onsets else np.zeros(0)
    return first * scale, step * scale, n_samples, stims[np.isfinite(stims)] * scale


def _n_fnirs(raw: tp.Any) -> int:
    return len(mne.pick_types(raw.info, fnirs=True))


def _kernel_channel_names(raw: tp.Any, fpath: Path) -> tp.Any:
    """``raw`` with its Kernel Flow channels named after their optodes.

    MNE names a SNIRF channel after the indices of its source and detector in
    the file (``S50_D62 690``). Kernel exports list only the optodes that pass
    its quality checks (30 of the 98 ds006545 recordings miss some), so one
    name stands for different optodes in different recordings. Each optode is
    numbered by its module instead (:data:`_KERNEL_MODULE`): source ``M016S02``
    becomes ``S51`` (16 * 3 + 2 + 1) and detector ``M016D03`` ``D100``
    (16 * 6 + 3 + 1) in every recording. Recordings whose optode labels are not
    Kernel's, or number more optodes per module, come back unchanged.
    """
    numbers: dict[str, list[int]] = {}
    with h5py.File(fpath, "r") as snirf:
        probe = snirf["nirs/probe"]
        for kind, key in (("S", "sourceLabels"), ("D", "detectorLabels")):
            if key not in probe:
                return raw
            labels = [_text(label) for label in np.asarray(probe[key]).ravel()]
            found = [_KERNEL_OPTODE.fullmatch(label) for label in labels]
            per_module = _KERNEL_MODULE[kind]
            matches = [m for m in found if m and m[2] == kind and int(m[3]) < per_module]
            if len(matches) < len(labels):
                return raw
            numbers[kind] = [int(m[1]) * per_module + int(m[3]) + 1 for m in matches]
    mapping = {}
    for name in raw.ch_names:
        match = re.fullmatch(r"S(\d+)_D(\d+)(.*)", name)
        if match:
            source = numbers["S"][int(match[1]) - 1]
            detector = numbers["D"][int(match[2]) - 1]
            mapping[name] = f"S{source}_D{detector}{match[3]}"
    raw.rename_channels(mapping)
    return raw


def _text(value: tp.Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _label(value: tp.Any) -> tp.Any:
    """A ``trial_type`` value as a string label; whole numbers lose their
    ``.0``, missing values stay missing."""
    if isinstance(value, str) or pd.isna(value):
        return value
    if isinstance(value, (int, float, np.number)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _bibtex(dataset: str, url: str, meta: dict[str, str]) -> str:
    """The release as ``@misc``; for a private copy, the source release and
    its paper (``paper_*`` keys) as ``@article``."""
    publisher = meta.get("publisher") or (
        "NEMAR" if dataset.startswith("nm") else "OpenNeuro"
    )
    entries = [
        (
            "misc",
            dataset,
            {
                "author": meta.get("authors", ""),
                "title": meta.get("release_title") or meta["title"],
                "year": meta.get("year", ""),
                "doi": meta.get("doi", ""),
                "publisher": publisher,
                "url": url,
            },
        )
    ]
    if meta.get("paper_doi"):
        entries.append(
            (
                "article",
                f"{dataset}paper",
                {
                    "author": meta.get("paper_authors", ""),
                    "title": meta.get("paper_title", ""),
                    "journal": meta.get("paper_journal", ""),
                    "year": meta.get("paper_year", ""),
                    "doi": meta["paper_doi"],
                },
            )
        )
    text = ""
    for kind, key, fields in entries:
        body = ",\n".join(
            f"        {name}={{{val}}}" for name, val in fields.items() if val
        )
        text += f"\n    @{kind}{{{key},\n{body}\n    }}\n    "
    return text


def _make_class(
    name: str,
    meta: dict[str, tp.Any],
    module: str = __name__,
    base: type = _OpenNeuroNemarFnirs,
    skipped: tp.Iterable[str] = (),
) -> type:
    """The study class of dataset ``name``, defined in ``module`` (where it must be
    bound to its name), with the recordings in ``skipped`` left out."""
    dataset = name.lower()
    if meta.get("download") == "nemar-cli":
        source = "private NEMAR copy"
        url = meta.get("source_url") or f"https://nemar.org/dataset/{dataset}"
    elif dataset.startswith("nm"):
        source, url = "NEMAR", f"https://nemar.org/dataset/{dataset}"
    else:
        source, url = "OpenNeuro", f"https://openneuro.org/datasets/{dataset}"
    keys = ("dataset_name", "bibtex", "url", "licence", "description", "positions_source")
    notes = [meta[key] for key in ("notes", "stimuli") if meta.get(key)]
    if meta.get("placement") is not None:
        notes.append(
            "Positions: the deposit's probe layout is a flat drawing; the recordings "
            "carry its paper placement instead (``FNIRS_PLACEMENT``, "
            ":func:`~neuralfetch.utils.fnirs_placement.place`)."
        )
    if meta.get("positions") == "none":
        notes.append(
            'Positions: none (``positions_source = "none"``): the files carry no '
            "optode positions and NEMAR gives no estimate; models that embed channel "
            "positions should skip this study."
        )
    elif meta.get("positions"):
        notes.append(
            f'Positions: estimated (``positions_source = "{meta["positions"]}"``), '
            f"NEMAR's placements in ``{MONTAGE_DERIVATIVE}`` for the recordings "
            "without positions; not measured positions."
        )
    namespace: dict[str, tp.Any] = {
        "__module__": module,
        "__qualname__": name,
        "__annotations__": dict.fromkeys(keys, tp.ClassVar[str]),
        "__doc__": f"{meta['title']} ({source} {dataset}), fNIRS recordings and "
        "BIDS events."
        + (
            "\n\nNotes:\n" + "".join(f"    - {note}\n" for note in notes) if notes else ""
        ),
        "dataset_name": dataset,
        "bibtex": _bibtex(dataset, url, meta),
        "url": url,
        "licence": meta["licence"],
        "description": f"fNIRS recordings: {meta['title']}",
        "PRIVATE": meta.get("download") == "nemar-cli",
        "positions_source": meta.get("positions", "recording"),
        "SKIPPED_RECORDINGS": frozenset(skipped),
        "FNIRS_PLACEMENT": meta.get("placement"),
    }
    return type(name, (base,), namespace)


#: Datasets with their own base class, whose docstring is their ``stimuli`` note.
BASES: dict[str, type] = {}
#: Class names of the datasets defined here.
STUDIES: tuple[str, ...] = tuple(DATASETS)
for _name in STUDIES:
    _meta = DATASETS[_name]
    if _name in BASES:
        _meta = {**_meta, "stimuli": " ".join(str(BASES[_name].__doc__).split())}
    globals()[_name] = _make_class(
        _name, _meta, base=BASES.get(_name, _OpenNeuroNemarFnirs)
    )
