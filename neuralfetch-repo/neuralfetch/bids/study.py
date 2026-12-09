# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Source-neutral BIDS study bases.

Subclass :class:`BidsEeg`, :class:`BidsFmri`, :class:`BidsFnirs`,
:class:`BidsIeeg`, or :class:`BidsMeg` to define a named study. Import the bases from
``neuralfetch.bids``; they are not datasets in ``Study.catalog()``.

Install ``neuralfetch[bids]`` for the optional BIDS readers. Downloading is
separate: implement ``_download()`` or compose a source-specific mixin.
Protected hooks such as ``_bids_root()``, ``_load_raw()`` and
``_load_timeline_events()`` customize layout, loading and event mapping.
"""

import functools
import json
import logging
import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd
from mne.io.constants import FIFF

from neuralset import utils as nutils
from neuralset.events import fmri_derivatives, study

__all__ = ["BidsEeg", "BidsFmri", "BidsFnirs", "BidsIeeg", "BidsMeg"]

logger = logging.getLogger(__name__)


class _BidsMixin:
    """Mixin with modality-neutral BIDS logic (roots, event parsing).

    Not a ``study.Study`` subclass — concrete classes inherit from both
    ``_BidsMixin`` and ``study.Study``.

    File discovery and path construction are modality-specific: see
    :class:`_MneBidsMixin` and :class:`BidsFmri`. ``_bids_root()`` scans ``self.path`` and its direct children for a
    ``dataset_description.json`` to auto-detect the BIDS root even when the
    downloaded data lands in a subfolder (e.g. ``download/``), and
    ``_bids_roots()`` extends that to collections shipping one dataset per
    acquisition site.
    """

    path: Path  # provided by study.Study at runtime

    IGNORE: tp.ClassVar[tuple[str, ...]] = ()
    BIDS_DATATYPE: tp.ClassVar[str]
    BIDS_SUFFIX: tp.ClassVar[str]

    # -- BIDS root -----------------------------------------------------------

    @staticmethod
    def _is_raw_bids_root(candidate: Path) -> bool:
        """Whether *candidate* is a **raw** BIDS dataset root.

        Derivative trees ship their own ``dataset_description.json``, so the
        presence of that file alone doesn't identify raw data: a study path
        routinely holds several fMRIPrep/DeepPrep outputs beside the raw tree.
        BIDS marks them with ``DatasetType: "derivative"`` and defaults the
        field to ``"raw"`` when absent, so filter on that rather than on
        directory names (which are arbitrary: ``fmriprep-mni6cifti``, ...).
        """
        description = candidate / "dataset_description.json"
        if not description.exists():
            return False
        try:
            meta = json.loads(description.read_text("utf8"))
        except (OSError, json.JSONDecodeError):
            return True  # unreadable description: assume raw, as before
        return str(meta.get("DatasetType", "raw")).lower() != "derivative"

    def _bids_root_candidates(self) -> list[Path]:
        """Every raw BIDS root under ``self.path``, nearest level first.

        Searches ``self.path`` itself, then its direct children, then the
        children of ``self.path / "download"`` (the subfolder every
        ``neuralfetch`` downloader writes into). Stops at the first level that
        yields anything, so a raw root is never mixed with the sub-datasets
        nested inside it.
        """
        if not self.path.exists():
            return []
        if self._is_raw_bids_root(self.path):
            return [self.path]
        for parent in (self.path, self.path / "download"):
            if not parent.is_dir():
                continue
            found = [
                child
                for child in sorted(parent.iterdir())
                if child.is_dir()
                and self._is_raw_bids_root(child)
                and not any(
                    ignored in str(child.relative_to(self.path))
                    for ignored in self.IGNORE
                )
            ]
            if found:
                return found
        return []

    def _bids_root(self) -> Path:
        """Detect *the* BIDS root directory, for single-root datasets.

        Falls back to ``self.path / "download"`` when it exists and then to
        ``self.path``, matching the layout of datasets that ship no
        ``dataset_description.json``.

        Raises when the layout holds several raw roots (one dataset per
        acquisition site or accession number): there is no single root to
        return, and silently picking one would analyze a fraction of the data.
        Use :meth:`_bids_roots` for those, or override this to name the root
        that study-level files (``participants.tsv``, ``stimuli/``, ...) live
        under.

        Override for non-standard layouts.
        """
        candidates = self._bids_root_candidates()
        if len(candidates) > 1:
            raise ValueError(
                f"{type(self).__name__}: {self.path} holds {len(candidates)} raw "
                f"BIDS roots ({', '.join(c.name for c in candidates[:4])}...), so "
                f"there is no single _bids_root(). Iterate _bids_roots() instead, "
                f"or override _bids_root() to pick one."
            )
        if candidates:
            return candidates[0]
        download_dir = self.path / "download"
        if download_dir.is_dir():
            return download_dir
        return self.path

    def _bids_roots(self) -> list[Path]:
        """Every BIDS root to discover recordings under.

        One entry for the common single-root dataset, several for collections
        that ship one dataset per acquisition site (ABIDE, ADHD-200) or per
        accession number. Single-root datasets defer to :meth:`_bids_root` so
        that a subclass overriding it still controls discovery.
        """
        candidates = self._bids_root_candidates()
        if len(candidates) > 1:
            return candidates
        return [self._bids_root()]

    def _timeline_bids_root(self, timeline: dict[str, tp.Any]) -> Path:
        """The BIDS root *timeline* was discovered under.

        Multi-root discovery records its root in the timeline (relative to
        ``self.path``, so timelines stay portable across checkouts); anything
        else resolves the single root.
        """
        relative = timeline.get("bids_root")
        return self.path / relative if relative else self._bids_root()

    @staticmethod
    def _multi_root_keys(root: Path, subject: str) -> dict[str, str]:
        """Site-qualified identity for a recording under one of several roots.

        Subject labels are only unique within one BIDS dataset, so two sites
        can both ship ``sub-01``. Prefixing the root's name keeps them apart as
        participants (``CMU_a_01``); :meth:`_bids_subject` strips it again for
        path construction.
        """
        return {"site": root.name, "subject": f"{root.name}_{subject}"}

    @staticmethod
    def _bids_subject(timeline: dict[str, tp.Any]) -> str:
        """The on-disk BIDS ``sub-`` label of *timeline*, without any site prefix."""
        subject = str(timeline["subject"])
        site = timeline.get("site")
        return subject.removeprefix(f"{site}_") if site else subject

    # -- BIDS events parsing -------------------------------------------------

    def _find_events_tsv(self, data_fpath: Path) -> Path | None:
        """Locate the ``_events.tsv`` sidecar next to *data_fpath*.

        Works for any BIDS modality by stripping the data suffix
        (``_meg``, ``_eeg``, ``_ieeg``, ``_bold``, …) from the filename.
        """
        name = data_fpath.name
        if name.endswith(".nii.gz"):
            stem = name[: -len(".nii.gz")]
        else:
            stem = data_fpath.stem
        stripped = re.sub(r"_[a-zA-Z]+$", "", stem)
        candidates = [stripped]
        # Some datasets store data with acquisition entity but omit it
        # from the events sidecar name.
        no_acq = re.sub(r"_acq-[^_]+", "", stripped)
        if no_acq != stripped:
            candidates.append(no_acq)
        for base in candidates:
            events_path = data_fpath.parent / (base + "_events.tsv")
            if events_path.exists():
                return events_path
        return None

    def _parse_bids_events(self, events_path: Path) -> pd.DataFrame:
        """Read a BIDS ``_events.tsv`` and map columns to neuralset names."""
        df = nutils.read_bids_events(events_path)
        rename: dict[str, str] = {"onset": "start"}
        if "trial_type" in df.columns:
            rename["trial_type"] = "description"
        if "stim_file" in df.columns:
            rename["stim_file"] = "filepath"
        df = df.rename(columns=rename)
        df["type"] = "Stimulus"
        return df


class _MneBidsMixin(_BidsMixin):
    """BIDS discovery and path construction through ``mne_bids``.

    ``BIDSPath`` models the MEG/EEG/iEEG entities but none of the MRI-only
    ones, which is why :class:`BidsFmri` does not build on this.
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("mne-bids>=0.19",)

    # -- discovery (mne_bids) ------------------------------------------------

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        from mne_bids import find_matching_paths
        from mne_bids.config import ALLOWED_DATATYPE_EXTENSIONS

        # Multi-file formats (BrainVision .vhdr+.eeg+.vmrk, EEGLAB .set+.fdt,
        # ...) store one recording as several sidecars sharing a basename.
        # Without an `extensions` filter, find_matching_paths yields every
        # sidecar as its own "match" (e.g. 3x for BrainVision), and the
        # companion files (.eeg, .vmrk, .fdt) aren't valid entry points for
        # read_raw_bids/mne.io.read_raw. Restrict to the canonical entry-point
        # extension(s) for this datatype so each recording yields exactly one
        # timeline.
        extensions = ALLOWED_DATATYPE_EXTENSIONS.get(self.BIDS_DATATYPE)
        roots = self._bids_roots()
        for root in roots:
            paths = find_matching_paths(
                root=root,
                datatypes=self.BIDS_DATATYPE,
                suffixes=self.BIDS_SUFFIX,
                extensions=extensions,
                ignore_json=True,
                ignore_nosub=True,
            )
            for bp in paths:
                if any(ignored in str(bp.fpath) for ignored in self.IGNORE):
                    continue
                entities: dict[str, tp.Any] = {
                    "subject": str(bp.subject),
                    "session": bp.session,
                    "task": bp.task,
                    "run": bp.run,
                    "acquisition": bp.acquisition,
                    # BIDS 'split' file entity is stored under 'file_split' so that
                    # 'split' stays reserved for the train/test dataset split.
                    "file_split": bp.split,
                    "extension": bp.extension,
                }
                # Only multi-root layouts need the root to travel with the
                # timeline; adding the key unconditionally would change the
                # timeline identity of every existing single-root study.
                if len(roots) > 1:
                    entities["bids_root"] = str(root.relative_to(self.path))
                    entities.update(self._multi_root_keys(root, entities["subject"]))
                yield entities

    # -- path construction (mne_bids) ----------------------------------------

    def _get_bids_path(
        self,
        timeline: dict[str, tp.Any],
        datatype: str | None = None,
        suffix: str | None = None,
        recording: str | None = None,
    ) -> tp.Any:
        """Build a ``mne_bids.BIDSPath`` from a timeline dict.

        ``datatype``/``suffix``/``recording`` default to the class BIDS
        datatype and suffix with no ``recording`` entity; pass them to target a
        co-recorded modality that shares the same BIDS entities (e.g. a ``beh``
        audio file under ``recording-vocal``) without re-deriving the entity
        mapping. The BIDS ``split`` file entity is read from ``file_split``
        (``iter_timelines`` stores it there so ``split`` stays reserved for the
        train/test dataset split); do not read ``timeline["split"]`` here.
        """
        from mne_bids import BIDSPath

        tl = timeline
        return BIDSPath(
            subject=self._bids_subject(tl),
            session=tl.get("session"),
            task=tl.get("task"),
            run=tl.get("run"),
            acquisition=tl.get("acquisition"),
            split=tl.get("file_split"),
            recording=recording,
            root=self._timeline_bids_root(tl),
            datatype=datatype if datatype is not None else self.BIDS_DATATYPE,
            suffix=suffix if suffix is not None else self.BIDS_SUFFIX,
            extension=tl.get("extension"),
            check=False,
        )


class _BidsMneBase(_MneBidsMixin, study.Study):
    """Generic BIDS study for any MNE-backed modality.

    Does not assume any particular download source.  Subclasses set
    ``device``, ``BIDS_DATATYPE``, and ``BIDS_SUFFIX`` and provide
    ``_download()``, using a source-specific download backend.
    Recording events use a ``SpecialLoader`` to apply BIDS metadata through
    ``mne_bids.read_raw_bids``.
    """

    device: tp.ClassVar[str] = "MneRaw"
    # read_raw_bids's handling of channel names that differ between the raw file
    # and channels.tsv: "warn" keeps the raw channels and skips channels.tsv
    ON_CH_MISMATCH: tp.ClassVar[str] = "raise"

    # Map BIDS ``_channels.tsv`` types to MNE channel types.
    _BIDS_CH_TYPE_MAP: tp.ClassVar[dict[str, str]] = {
        "SEEG": "seeg",
        "ECOG": "ecog",
        "EEG": "eeg",
        "MISC": "misc",
        "ECG": "ecg",
        "EOG": "eog",
        "EMG": "emg",
        "TRIG": "stim",
        "DBS": "dbs",
    }

    def _load_raw(self, timeline: dict[str, tp.Any]) -> tp.Any:
        """Read the recording via ``read_raw_bids`` for full BIDS metadata.

        ``read_raw_bids`` is the appropriate reader: it applies channel types
        from ``_channels.tsv``, the electrode montage (``electrodes.tsv`` /
        ``coordsystem.json``), the power-line frequency, bad-channel ``status``
        and physical units — metadata that plain ``mne.io.read_raw`` would
        miss.
        """
        from mne_bids import read_raw_bids

        bp = self._get_bids_path(timeline)
        ext = (timeline.get("extension") or bp.extension or "").lower()
        extra_params: dict[str, tp.Any] = {}
        if ext == ".fif":
            # parity with etypes.MneRaw._read: keep maxshield FIFs loadable
            extra_params["allow_maxshield"] = True
        elif ext == ".ds":
            # strip CTF system-specific serial-number suffixes (e.g. MLT31-4408)
            extra_params["clean_names"] = True
        with nutils.ignore_all():
            return read_raw_bids(
                bp,
                extra_params=extra_params or None,
                on_ch_mismatch=self.ON_CH_MISMATCH,
                verbose="ERROR",
            )

    def _read_raw_with_sidecar_types(self, bids_path: tp.Any) -> mne.io.BaseRaw:
        """Plain ``mne.io.read_raw`` + channel types and bads from ``_channels.tsv``."""
        fpath = bids_path.fpath
        raw = mne.io.read_raw(fpath, verbose="ERROR")

        stem = fpath.name[: -len(fpath.suffix)]
        suffix = "_" + self.BIDS_SUFFIX
        stem = stem.removesuffix(suffix)
        channels_tsv = fpath.parent / (stem + "_channels.tsv")
        if channels_tsv.exists():
            ch_df = pd.read_csv(channels_tsv, sep="\t")
            ch_set = set(raw.ch_names)
            mapping = {
                str(name): self._BIDS_CH_TYPE_MAP[str(btype).upper()]
                for name, btype in zip(ch_df["name"], ch_df["type"])
                if str(name) in ch_set and str(btype).upper() in self._BIDS_CH_TYPE_MAP
            }
            if mapping:
                raw.set_channel_types(mapping, verbose="ERROR")
            if "status" in ch_df:
                bad = ch_df["name"][ch_df["status"].astype(str).str.lower() == "bad"]
                raw.info["bads"] = [str(n) for n in bad if str(n) in ch_set]
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        bp = self._get_bids_path(timeline)
        fpath = bp.fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")

        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,
                    start=0.0,
                    filepath=self._device_filepath(timeline, fpath),
                )
            ]
        )

        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is not None:
            bids_events = self._parse_bids_events(events_tsv)
            return pd.concat([device_row, bids_events], ignore_index=True)
        return device_row

    def _device_filepath(self, timeline: dict[str, tp.Any], fpath: Path) -> str:
        """Return the device-row ``filepath`` value.

        Routes the read through :meth:`_load_raw` (``read_raw_bids``) via a
        ``SpecialLoader`` so the full BIDS metadata — channel types, montage,
        line frequency, bad channels — is applied, rather than the bare
        ``mne.io.read_raw`` that a plain file path would trigger in
        ``etypes.MneRaw``. Subclasses may override to change this.
        """
        return study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()

    def _raw_first_time(self, fpath: Path) -> float:
        """Return ``raw.first_time`` (``first_samp / sfreq``) for *fpath*.

        Some acquisition systems (e.g. Elekta/Neuromag FIF with continuous head
        localization) start the recording at ``first_samp > 0``. BIDS
        ``_events.tsv`` onsets are relative to the first *data* sample, so
        studies that place the device row on the absolute axis
        (``start="auto"`` → ``first_samp / sfreq``) add this offset to their
        stimulus onsets to keep windows aligned to the evoked response. Returns
        ``0.0`` when the recording starts at ``t=0``.
        """
        extra: dict[str, tp.Any] = {}
        if fpath.suffix.lower() == ".fif":
            # parity with _load_raw: keep maxshield FIFs loadable
            extra["allow_maxshield"] = True
        with nutils.ignore_all():
            raw = mne.io.read_raw(str(fpath), preload=False, verbose="ERROR", **extra)
        return float(raw.first_time)


class BidsMeg(_BidsMneBase, register=False):
    """Base for named MEG studies stored in BIDS format.

    Subclass and provide ``_download()`` for the dataset source. Override
    ``_bids_root()`` for a non-standard layout and ``_load_timeline_events()``
    for study-specific events. Raw loading applies BIDS channel metadata.
    """

    device: tp.ClassVar[str] = "Meg"
    BIDS_DATATYPE: tp.ClassVar[str] = "meg"
    BIDS_SUFFIX: tp.ClassVar[str] = "meg"
    # Maxfilter auxiliaries mne_bids surfaces alongside real runs.  The entity
    # prefix keeps a task named e.g. "calibration" from matching too.
    IGNORE: tp.ClassVar[tuple[str, ...]] = (
        "emptyroom",
        "crosstalk",
        "acq-calibration",
    )


class BidsEeg(_BidsMneBase, register=False):
    """Base for named EEG studies stored in BIDS format.

    Subclass and provide ``_download()`` for the dataset source. Override
    ``_bids_root()`` for a non-standard layout and ``_load_timeline_events()``
    for study-specific events. Raw loading applies BIDS channel metadata.
    """

    device: tp.ClassVar[str] = "Eeg"
    BIDS_DATATYPE: tp.ClassVar[str] = "eeg"
    BIDS_SUFFIX: tp.ClassVar[str] = "eeg"


class BidsIeeg(_BidsMneBase, register=False):
    """Base for named intracranial EEG studies stored in BIDS format.

    Subclass and provide ``_download()`` for the dataset source. Override
    ``_bids_root()`` for a non-standard layout and ``_load_timeline_events()``
    for study-specific events. Raw loading applies BIDS channel metadata.
    """

    device: tp.ClassVar[str] = "Ieeg"
    BIDS_DATATYPE: tp.ClassVar[str] = "ieeg"
    BIDS_SUFFIX: tp.ClassVar[str] = "ieeg"

    # Fallback iEEG type for recordings that ship no channel-type metadata
    # (no ``_channels.tsv``), so their contacts would otherwise load as generic
    # ``eeg`` and be dropped by the default ``IeegExtractor`` picks.
    _DEFAULT_IEEG_TYPE: tp.ClassVar[str] = "seeg"

    def _default_ieeg_type(self, timeline: dict[str, tp.Any]) -> str:
        """Return the fallback iEEG channel type for an untyped recording.

        Defaults to :attr:`_DEFAULT_IEEG_TYPE`.  Subclasses can override to pick
        a per-recording type (e.g. an ECoG-only source) for the rare recordings
        that carry no ``_channels.tsv``.
        """
        return self._DEFAULT_IEEG_TYPE

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Read the iEEG recording with BIDS ``_channels.tsv`` channel types applied.

        Prefers ``mne_bids.read_raw_bids`` (also applies bads / montage / units),
        but that requires a ``task`` entity and a well-formed BIDS tree.  Falls
        back to a plain read plus manual channel-type assignment from the sidecar
        when ``task`` is absent or when ``read_raw_bids`` rejects the recording
        for dataset-quality reasons (e.g. a subject missing from
        ``participants.tsv``, a blank channel name in ``_channels.tsv``, or an
        ``_events.tsv`` with a negative annotation duration -- ``read_raw_bids``
        loads events as MNE annotations and ``Annotations.crop`` asserts every
        duration ``>= 0``).  Either way the ``seeg`` / ``ecog`` / ``misc`` types
        needed by downstream ``picks`` and the sidecar's bad channels are
        applied.  Events reach the pipeline via ``_parse_bids_events`` (not the
        raw's annotations), so the fallback dropping annotations is harmless.
        """
        from mne_bids import read_raw_bids

        bp = self._get_bids_path(timeline)
        with nutils.ignore_all():
            if bp.task is None:
                raw = self._read_raw_with_sidecar_types(bp)
            else:
                try:
                    # ``_channels.tsv`` may list the same channels in a different
                    # order than the raw file.  ``'reorder'`` permutes the raw to
                    # match the sidecar (which carries the canonical name->type
                    # mapping) instead of raising.
                    raw = read_raw_bids(bp, verbose=False, on_ch_mismatch="reorder")
                except (ValueError, RuntimeError, AssertionError):
                    # Malformed sidecar / participants.tsv, or an events.tsv with
                    # a negative annotation duration (asserted by
                    # ``Annotations.crop``); degrade gracefully to a plain read
                    # that still applies types by name match.
                    raw = self._read_raw_with_sidecar_types(bp)
            return self._coerce_untyped_ieeg(raw, timeline)

    def _coerce_untyped_ieeg(
        self, raw: mne.io.BaseRaw, timeline: dict[str, tp.Any]
    ) -> mne.io.BaseRaw:
        """Ensure an iEEG recording has ``seeg``/``ecog``/``dbs`` channels.

        A recording that ships no ``_channels.tsv`` loads every contact as
        generic ``eeg``, so the default ``IeegExtractor`` picks would select
        nothing.  When no intracranial type is present, reassign the plain
        ``eeg`` channels to the default from :meth:`_default_ieeg_type`
        (non-``eeg`` channels such as ``misc``/``ecg`` are left untouched).
        """
        types = set(raw.get_channel_types())
        if types & {"seeg", "ecog", "dbs"}:
            return raw
        eeg_names = [
            ch for ch, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg"
        ]
        if eeg_names:
            default_type = self._default_ieeg_type(timeline)
            raw.set_channel_types(dict.fromkeys(eeg_names, default_type), verbose="ERROR")
        return raw


class BidsFnirs(_BidsMneBase, register=False):
    """Base for named fNIRS studies stored in BIDS format (SNIRF).

    Subclass and provide ``_download()`` for the dataset source. Stimuli fall
    back to the SNIRF annotations when the recording's ``_events.tsv`` is
    missing or empty, as in many fNIRS exports. With ``TD_MOMENTS_AS_CW``,
    time-domain recordings load as continuous-wave ones
    (:func:`_td_moments_as_cw`), so that the CW preprocessing applies.
    """

    device: tp.ClassVar[str] = "Fnirs"
    BIDS_DATATYPE: tp.ClassVar[str] = "nirs"
    BIDS_SUFFIX: tp.ClassVar[str] = "nirs"
    TD_MOMENTS_AS_CW: tp.ClassVar[bool] = False

    def _load_raw(self, timeline: dict[str, tp.Any]) -> tp.Any:
        return self._as_cw(super()._load_raw(timeline))

    def _as_cw(self, raw: tp.Any) -> tp.Any:
        return _td_moments_as_cw(raw) if self.TD_MOMENTS_AS_CW else raw

    def _read_snirf(self, timeline: dict[str, tp.Any]) -> tp.Any:
        """The recording's SNIRF file alone, without its BIDS sidecars."""
        with nutils.ignore_all():
            return mne.io.read_raw_snirf(
                self._get_bids_path(timeline).fpath, verbose="ERROR"
            )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        if (events.type == "Stimulus").any():
            return events
        annotations = self._read_snirf(timeline).annotations
        stimuli = pd.DataFrame(
            {
                "type": "Stimulus",
                "start": annotations.onset,
                "duration": annotations.duration,
                "description": annotations.description,
            }
        )
        return pd.concat([events, stimuli], ignore_index=True)


def _td_moments_as_cw(raw: tp.Any) -> tp.Any:
    """The zeroth moments of a time-domain fNIRS recording as continuous-wave
    amplitude; any other recording unchanged.

    MNE (1.13) reads SNIRF time-domain moments (``dataType`` 301, orders in
    ``probe/momentOrders``) as ``fnirs_td_moments_intensity``, ``_mean`` and
    ``_variance`` channels for moments 0, 1 and 2, named e.g. ``S1_D1 690
    moment0``, with the wavelength in ``loc[9]`` and the order in ``loc[10]``.
    The zeroth moment is the photon count integrated over time of flight, what a
    CW device measures, so optical density, TDDR and Beer-Lambert apply to it
    as they are; the mean time of flight and its variance are dropped. Kernel
    Flow files (ds006545) hold the three moments at 690 and 905 nm.
    """
    if "fnirs_td_moments_intensity" not in raw.get_channel_types(unique=True):
        return raw
    raw = raw.copy().pick("fnirs_td_moments_intensity")
    raw.rename_channels(lambda name: name.removesuffix(" moment0"))
    for channel in raw.info["chs"]:
        # set_channel_types refuses the unitless TD channels: set the CW coil
        channel["coil_type"] = FIFF.FIFFV_COIL_FNIRS_CW_AMPLITUDE
        channel["unit"] = FIFF.FIFF_UNIT_V
    return raw


# ---------------------------------------------------------------------------
# fMRI
# ---------------------------------------------------------------------------

# Every entity BIDS allows on a raw `func/*_bold` file, under pybids' names,
# which are also the timeline keys. `mne_bids` can't parse these: `BIDSPath`
# models none of the MRI-only ones, so the ordered regex `find_matching_paths`
# builds from the entities it *does* know rejects every filename carrying one —
# silently, and to the tune of 0 of 2861 BOLD files on ds002685.
_BOLD_ENTITIES = frozenset(
    {
        "subject",
        "session",
        "task",
        "acquisition",
        "ceagent",
        "reconstruction",
        "direction",
        "run",
        "echo",
        "part",
        "chunk",
    }
)
# Always present in a parsed timeline (None when absent); the rest appear only
# where a dataset uses them, so it doesn't grow a column of "None" per event.
_CORE_BOLD_KEYS = ("subject", "session", "task", "acquisition", "run")


@functools.cache
def _pybids_entities() -> tuple[tp.Any, ...]:
    # Loaded once: `parse_file_entities` reloads the configs on every call
    # otherwise, at ~2 ms each.
    from bids.layout.models import Config  # type: ignore[import-untyped]

    return tuple(
        entity
        for name in ("bids", "derivatives")
        for entity in Config.load(name).entities.values()
    )


@functools.cache
def _bids_entities(name: str) -> tuple[dict[str, str], str, str] | None:
    """``(entities, suffix, extension)`` of a BIDS filename, or None if malformed.

    Entities use pybids' names (``subject``, ``direction``, ...).
    """
    from bids.layout import parse_file_entities  # type: ignore[import-untyped]

    # Only the filename: given a full path, pybids takes `sub-`/`ses-` from the
    # directories when they disagree with the name. It needs a separator
    # before the first entity, hence the "/".
    parsed = {
        key: str(value)
        for key, value in parse_file_entities(
            f"/{name}", entities=_pybids_entities()
        ).items()
    }
    suffix = parsed.pop("suffix", None)
    extension = parsed.pop("extension", None)
    # pybids silently skips segments it doesn't recognize; every one before
    # the suffix must have become an entity.
    if suffix is None or extension is None or len(parsed) != name.count("_"):
        return None
    return parsed, suffix, extension


def _parse_bold_entities(path: Path) -> dict[str, str | None] | None:
    """Timeline entities of a raw ``_bold`` file, or None if it isn't one.

    Keys are ``_BOLD_ENTITIES``; ``_CORE_BOLD_KEYS`` are always present.
    """
    parsed = _bids_entities(path.name)
    if parsed is None:
        return None
    entities, suffix, _ = parsed
    if suffix != "bold" or "subject" not in entities or set(entities) - _BOLD_ENTITIES:
        return None
    out: dict[str, str | None] = dict.fromkeys(_CORE_BOLD_KEYS)
    out.update(entities)
    return out


def _inherited_sidecars(
    data_path: Path, suffix: str, extension: str, stop: Path | None = None
) -> list[Path]:
    """Every ``<suffix>.<extension>`` file that applies to *data_path*, nearest first.

    Per the BIDS inheritance principle, a file applies when its entities are a
    subset of the data file's: the sibling, a subject- or session-level file
    without ``run``/``echo``, or a dataset-level ``task-<label>_bold.json``.
    Several can apply within one directory (``task-rest_bold.json`` beside
    ``task-rest_run-1_bold.json``); those are ordered most specific first.
    Walks up from the recording's own directory and stops at the dataset root
    or *stop*.
    """
    parsed = _bids_entities(data_path.name)
    if parsed is None:
        return []
    entities = parsed[0]
    found: list[Path] = []
    for parent in data_path.parents:
        level: list[tuple[int, Path]] = []
        for candidate in sorted(parent.glob(f"*{suffix}.{extension}")):
            c_parsed = _bids_entities(candidate.name)
            if c_parsed is None or c_parsed[1:] != (suffix, f".{extension}"):
                continue
            c_entities = c_parsed[0]
            if any(entities.get(key) != value for key, value in c_entities.items()):
                continue
            level.append((len(c_entities), candidate))
        found.extend(path for _, path in sorted(level, key=lambda item: -item[0]))
        if (parent / "dataset_description.json").exists() or parent == stop:
            break
    return found


class BidsFmri(_BidsMixin, study.Study, register=False):
    """BIDS study for fMRI data.

    Does not assume any particular download source.  Subclasses provide
    ``_download()``, using a source-specific download backend.
    The ``Fmri`` event class handles loading NIfTI files via ``nibabel``
    when ``filepath`` is set.  ``frequency`` (``1 / TR``) is resolved from
    the class-level ``TR`` attribute or the BIDS JSON sidecar.

    Discovery scans filenames rather than going through ``mne_bids``. Every
    BOLD file becomes its own timeline. Separate acquisitions (e.g.
    ``dir-ap``/``dir-pa`` runs) can have different event timing; echoes of one
    acquisition can share a run-level ``_events.tsv`` through inheritance.

    Derivatives of a run (fMRIPrep, DeepPrep, ...) are added by ``Study`` as one
    extra ``Fmri`` event per space and tree, next to the raw one (see
    :mod:`neuralset.events.fmri_derivatives`); select with
    ``FmriExtractor.query``, e.g. ``preproc == "fmriprep"``.
    """

    device: tp.ClassVar[str] = "Fmri"
    requirements: tp.ClassVar[tuple[str, ...]] = ("pybids",)
    BIDS_DATATYPE: tp.ClassVar[str] = "func"
    BIDS_SUFFIX: tp.ClassVar[str] = "bold"

    TR: tp.ClassVar[float | None] = None

    # BIDS permits uncompressed NIfTI and some datasets ship it.
    EXTENSIONS: tp.ClassVar[tuple[str, ...]] = (".nii.gz", ".nii")
    # `_BidsMixin.IGNORE` defaults to `()`; the MNE modalities get away with
    # that only because `find_matching_paths(ignore_nosub=True)` drops
    # `derivatives/` for them. A filesystem scan has to name it.
    IGNORE: tp.ClassVar[tuple[str, ...]] = ("derivatives", ".git")

    # Raw BIDS BOLD stays on the scanner's functional grid, not registered to
    # the T1w anatomy (fMRIPrep's `space-T1w` is a resampled output), so it has
    # no named space. Override only when the discovered runs are registered.
    SPACE: tp.ClassVar[str] = "custom"
    PREPROC: tp.ClassVar[str] = "custom"

    # -- discovery -----------------------------------------------------------

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        bold_suffixes = tuple(f"_bold{ext}" for ext in self.EXTENSIONS)
        roots = self._bids_roots()
        for root in roots:
            if not root.is_dir():
                continue
            # Raw BOLD lives only at `sub-*/[ses-*/]func/`. Globbing exactly
            # those levels never descends into `derivatives/`, `sourcedata/`
            # or `.git/`, which can dwarf the raw data.
            bold_files = sorted(
                fpath
                for pattern in ("sub-*/func/*", "sub-*/ses-*/func/*")
                for fpath in root.glob(pattern)
                if fpath.name.endswith(bold_suffixes)
            )
            for fpath in bold_files:
                fname = str(fpath)
                # Matched below the root only, so a study path that happens to
                # contain an ignored fragment doesn't hide every recording.
                relative = fpath.relative_to(root)
                if any(ignored in str(relative) for ignored in self.IGNORE):
                    continue
                if fmri_derivatives.is_unfetched(fpath):
                    continue
                parsed = _parse_bold_entities(fpath)
                if parsed is None:
                    logger.warning("Ignoring %s: not a BIDS BOLD filename.", fname)
                    continue
                session = parsed["session"]
                expected = (
                    f"sub-{parsed['subject']}",
                    *((f"ses-{session}",) if session else ()),
                    "func",
                )
                if relative.parts[:-1] != expected:
                    continue
                entities: dict[str, tp.Any] = {
                    key: value
                    for key, value in parsed.items()
                    if key in _CORE_BOLD_KEYS or value is not None
                }
                if len(roots) > 1:
                    entities["bids_root"] = str(root.relative_to(self.path))
                    entities.update(self._multi_root_keys(root, entities["subject"]))
                # Carry the file we actually found, relative to the study path
                # so timelines stay portable. Rebuilding the name later would
                # lose `dir`/`echo`/`part`, which `BIDSPath` can't represent.
                entities["bold_path"] = str(fpath.relative_to(self.path))
                yield entities

    def _bold_path(self, timeline: dict[str, tp.Any]) -> Path:
        """The BOLD file *timeline* was discovered from."""
        relative = timeline.get("bold_path")
        if relative is None:
            raise KeyError(
                f"{type(self).__name__}: timeline has no 'bold_path'. fMRI "
                f"timelines must come from iter_timelines(), which records the "
                f"discovered file: {timeline}"
            )
        fpath = self.path / relative
        if not fpath.exists():
            raise FileNotFoundError(f"BOLD file not found: {fpath}")
        return fpath

    # -- metadata ------------------------------------------------------------

    def _get_tr(self, timeline: dict[str, tp.Any]) -> float:
        """Return the repetition time in seconds.

        Reads from the class-level ``TR`` attribute, falling back to the BIDS
        JSON sidecars (``RepetitionTime`` field). Inherited sidecars are merged
        with the nearer one winning, so a run-level file carrying only
        ``SliceTiming`` still picks up a task-level ``RepetitionTime``.
        """
        if self.TR is not None:
            return self.TR
        bold_path = self._bold_path(timeline)
        meta: dict[str, tp.Any] = {}
        for json_path in reversed(
            _inherited_sidecars(bold_path, "bold", "json", stop=self.path)
        ):
            meta.update(json.loads(json_path.read_text("utf8")))
        if "RepetitionTime" in meta:
            return float(meta["RepetitionTime"])
        raise ValueError(
            f"Cannot determine TR for {bold_path}. "
            "Set the TR class variable or provide a BIDS JSON sidecar."
        )

    def _find_events_tsv(self, data_fpath: Path) -> Path | None:
        """The run's ``_events.tsv``, else an inherited one higher up the tree.

        Overridden here rather than widened in ``_BidsMixin``: the upward
        search only ever fires where there are no events at all, but for the
        MEG/EEG/iEEG studies sharing that mixin it would newly attach events
        to recordings that have none and move their asserted ``_info`` counts.
        """
        found = super()._find_events_tsv(data_fpath)
        if found is not None:
            return found
        # Tabular files are not merged across levels: the nearest one applies.
        inherited = _inherited_sidecars(data_fpath, "events", "tsv", stop=self.path)
        return inherited[0] if inherited else None

    # -- events --------------------------------------------------------------

    def _add_fmri_derivatives(
        self, timeline: dict[str, tp.Any], events: pd.DataFrame
    ) -> pd.DataFrame:
        # Several site datasets can share subject labels, and a shared tree
        # can't tell their outputs apart.
        if "site" in timeline:
            return events
        return super()._add_fmri_derivatives(timeline, events)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._bold_path(timeline)
        tr = self._get_tr(timeline)
        device_row = pd.DataFrame(
            [
                dict(
                    type="Fmri",
                    start=0.0,
                    filepath=str(fpath),
                    frequency=1.0 / tr,
                    space=self.SPACE,
                    preproc=self.PREPROC,
                ),
            ]
        )

        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is not None:
            bids_events = self._parse_bids_events(events_tsv)
            return pd.concat([device_row, bids_events], ignore_index=True)
        return device_row
