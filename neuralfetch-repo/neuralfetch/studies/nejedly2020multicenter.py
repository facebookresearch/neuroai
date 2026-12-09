# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsIeeg
from neuralfetch.utils import anatomy
from neuralset.events import study

# module-level: `SpecialLoader.from_json` rebuilds the Study for every clip
_RAW_BY_RUN: dict[str, tp.Any] = {}
_CLIPS_BY_RUN: dict[str, pd.DataFrame] = {}


class _Nejedly2020Multicenter(BidsIeeg):
    """Shared EEGDash download and clip parsing for the two institution releases.

    Both releases ship the same conversion of the same paper's segmented `.mat`
    archives, so they differ only in the dataset id, the mains frequency in
    `_CATEGORY_CODES`, and their per-release metadata.
    """

    licence: tp.ClassVar[str] = "CC0-1.0"
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "eegdash>=0.9.1")

    NEMAR_DATASET_ID: tp.ClassVar[str]
    # documentation only: the `code` -> `description` label space each release ships
    _CATEGORY_CODES: tp.ClassVar[dict[int, str]]
    # pinned: else `MneRaw.model_post_init` opens the run once per clip to autofill
    FREQUENCY: tp.ClassVar[float] = 5000.0
    CLIP_DURATION: tp.ClassVar[float] = 3.0

    def _download(self, overwrite: bool = False) -> None:
        download.Eegdash(
            study=self.NEMAR_DATASET_ID,
            dset_dir=self.path,
        ).download(overwrite=overwrite)

    def _nemar_root(self) -> Path:
        """Where the BIDS tree lives: ``<path>/download/<dataset_id>``."""
        return self.path / "download" / self.NEMAR_DATASET_ID

    def _bids_root(self) -> Path:
        # per-dataset-id nesting, one level deeper than `_BidsMixin` searches
        root = self._nemar_root()
        if not (root / "dataset_description.json").exists():
            raise FileNotFoundError(
                f"{root}: no dataset_description.json, so no BIDS tree here. Run "
                f"`Study.download()` first, or symlink an existing copy of "
                f"{self.NEMAR_DATASET_ID} there"
            )
        return root

    def _load_raw(self, timeline: dict[str, tp.Any]) -> tp.Any:
        """Parse the run once, then hand each of its clips a copy."""
        key = str(self._get_bids_path(timeline).fpath)
        raw = _RAW_BY_RUN.get(key)
        if raw is None:
            raw = super()._load_raw(timeline)
            if raw.info["sfreq"] != self.FREQUENCY:
                raise ValueError(
                    f"{key}: raw is {raw.info['sfreq']} Hz but every event built "
                    f"for {self.NEMAR_DATASET_ID} declares the pinned "
                    f"{self.FREQUENCY} Hz -- update FREQUENCY"
                )
            raw = self._set_regions(raw, timeline)
            _RAW_BY_RUN.clear()
            _RAW_BY_RUN[key] = raw
        # `MneRaw.read()` skips its own copy when a clip spans the whole run
        return raw.copy()

    def _set_regions(self, raw: tp.Any, timeline: dict[str, tp.Any]) -> tp.Any:
        """Record channel regions on a run, where the release labels them."""
        return raw

    def _run_clips(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """The run's whole clip table, cached across its clips."""
        fpath = self._get_bids_path(timeline).fpath
        events_path = self._find_events_tsv(fpath)
        if events_path is None:
            raise FileNotFoundError(
                f"{fpath}: no _events.tsv sidecar; every run in "
                f"{self.NEMAR_DATASET_ID} ships one, so re-run `Study.download()`"
            )
        key = str(events_path)
        clips = _CLIPS_BY_RUN.get(key)
        if clips is None:
            clips = self._parse_bids_events(events_path)
            if clips.empty:
                raise ValueError(
                    f"{events_path}: no clips parsed; every run in "
                    f"{self.NEMAR_DATASET_ID} ships a non-empty sidecar"
                )
            durations = clips["duration"].unique()
            if set(durations) != {self.CLIP_DURATION}:
                raise ValueError(
                    f"{events_path}: clip durations {durations} are not all "
                    f"{self.CLIP_DURATION} s, so one timeline per clip would not "
                    f"tile the run"
                )
            _CLIPS_BY_RUN.clear()
            _CLIPS_BY_RUN[key] = clips
        return clips

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """One timeline per 3 s clip, tagged with the ``contact`` its run holds."""
        for tl in super().iter_timelines():
            contact = self._get_bids_path(tl).basename
            for clip in range(len(self._run_clips(tl))):
                yield {**tl, "clip": clip, "contact": contact}

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One ``Ieeg`` and one span ``Stimulus``, both covering the whole clip."""
        clips = self._run_clips(timeline)
        clip = clips.iloc[timeline["clip"]].drop(labels="sample").to_dict()
        onset_in_run = clip.pop("start")
        clip["code"] = clip.pop("category_id")
        recording = {
            "type": self.device,
            "start": 0.0,
            "offset": onset_in_run,
            "duration": self.CLIP_DURATION,
            "frequency": self.FREQUENCY,
            "filepath": self._device_filepath(
                timeline, self._get_bids_path(timeline).fpath
            ),
        }
        return pd.DataFrame([recording, {**clip, "start": 0.0}])


class Nejedly2020MulticenterMayo(_Nejedly2020Multicenter):
    """Multicenter iEEG graphoelement dataset (MAYO): expert-labeled interictal iEEG clips.

    Intracranial EEG recorded overnight from people undergoing presurgical
    evaluation for drug-resistant epilepsy at Mayo Clinic (Rochester, MN), cut
    into 3 s single-contact clips labeled physiological activity,
    pathological/epileptic activity, power-line interference, or non-cerebral
    artifact. The companion St. Anne's University Hospital release is
    `Nejedly2020MulticenterFnusa`.

    Experimental Design:
        - iEEG recordings (257 contacts, one per BIDS run, 5000 Hz, Neuralynx
          Cheetah, downsampled from 32 kHz)
        - 24 participants, no sessions, 257 runs (one per participant x
          contact), 1-24 per participant
        - Paradigm: no task -- two hours of interictal iEEG between 1 AM and 3 AM
          on the first night after implantation, depth and subdural strip
          electrodes
        - 155182 clips of 3 s (15000 samples), ~129 hours; unbalanced --
          physiology 56730, powerline_60hz 41922, noise 41303, pathology 15227
        - One label per clip from three reviewers, so no inter-rater agreement

    Data Format:
        - iEEG-BIDS (BrainVision) converted by NEMAR from the authors' segmented
          `.mat` archives; samples unchanged from the released clips
        - One `_events.tsv` row per clip: `trial_type`, `category_id`,
          `segment_id`, `source_channel`, `reviewer_id`, `anatomy`, `soz`,
          `electrode_type`
        - `_electrodes.tsv` coordinates are `n/a`, so no montage; its FreeSurfer
          `anatomical_label` (e.g. `Right-Hippocampus`) gives the channel regions

    Notes:
        - Epoched, not continuous: runs are concatenated clips and every
          `_ieeg.json` declares `RecordingType: "epoched"`. `onset`/`sample` are
          gapless because they index the concatenated axis, so each clip is its
          own timeline and nothing can span a boundary. No continuous source
          exists -- the figshare MEF3 release (10.6084/m9.figshare.12192405)
          holds these same clips.
        - Category is confounded with contact and with participant: 102 of 257
          runs and 11 of 24 participants carry a single label, and none carries
          all four. A timeline is one clip, so splits must group on `contact`,
          never on the default `timeline`, and any participant subsample must be
          checked for class variety.
        - Paper/deposit discrepancies: per-institution clip totals are transposed
          (the paper assigns Mayo 193118, this release ships 155182), 24
          participants ship where the paper reports 25, `reviewer_id` alternates
          clip-by-clip against "reviewed by single reviewer" so a per-reviewer
          split must group on the clip, and `electrode_type` holds only `depth`
          and `strip` although grids are listed.
        - `Stimulus` carries the clip label although nothing was presented: it is
          a trial-level annotation, and `Artifact.state` literals cover neither
          `physiology` nor `pathology`.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("MAYO", "nm000182")
    bibtex: tp.ClassVar[str] = """
    @article{nejedly2020multicenter,
        title={Multicenter intracranial EEG dataset for classification of graphoelements and artifactual signals},
        author={Nejedly, Petr and Kremen, Vaclav and Sladky, Vladimir and Cimbalnik, Jan and Klimes, Petr and Plesinger, Filip and Mivalt, Filip and Travnicek, Vojtech and Viscor, Ivo and Pail, Martin and Halamek, Josef and Brinkmann, Benjamin H. and Brazdil, Milan and Jurak, Pavel and Worrell, Gregory},
        journal={Scientific Data},
        volume={7},
        number={1},
        pages={179},
        year={2020},
        doi={10.1038/s41597-020-0532-5},
        url={https://doi.org/10.1038/s41597-020-0532-5}
    }

    @misc{nejedly2020datamayo,
        author={Nejedly, Petr and Kremen, Vaclav and Sladky, Vladimir and Cimbalnik, Jan and Klimes, Petr and Plesinger, Filip and Mivalt, Filip and Travnicek, Vojtech and Viscor, Ivo and Pail, Martin and Halamek, Josef and Brinkmann, Benjamin H. and Brazdil, Milan and Jurak, Pavel and Worrell, Gregory},
        title={Multicenter iEEG dataset for classification of graphoelements and artifactual signals (MAYO)},
        year={2026},
        doi={10.82901/nemar.nm000182},
        publisher={NEMAR},
        url={https://nemar.org/dataset/nm000182}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000182"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 24 participants with drug-resistant epilepsy, "
        "cut into 155182 expert-labeled 3 s graphoelement and artifact clips."
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=155182,
        num_subjects=24,
        num_events_in_query=2,
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(1, 15000),
        frequency=5000.0,
    )

    NEMAR_DATASET_ID: tp.ClassVar[str] = "nm000182"
    # ~9.3 GB
    _CATEGORY_CODES: tp.ClassVar[dict[int, str]] = {
        0: "powerline_60hz",
        1: "noise",
        2: "pathology",
        3: "physiology",
    }

    def _set_regions(self, raw: tp.Any, timeline: dict[str, tp.Any]) -> tp.Any:
        tsv = self._get_bids_path(timeline).find_matching_sidecar(
            suffix="electrodes", extension=".tsv"
        )
        electrodes = pd.read_csv(tsv, sep="\t")
        regions = anatomy.channel_regions(
            raw,
            None,
            labels=dict(zip(electrodes.name, electrodes.anatomical_label)),
        )
        return anatomy.set_channel_regions(raw, regions)


class Nejedly2020MulticenterFnusa(_Nejedly2020Multicenter):
    """Multicenter iEEG graphoelement dataset (FNUSA): expert-labeled interictal iEEG clips.

    Intracranial EEG recorded in awake rest from people undergoing presurgical
    evaluation for drug-resistant epilepsy at St. Anne's University Hospital
    (Brno, Czech Republic), cut into 3 s single-contact clips labeled
    physiological activity, pathological/epileptic activity, power-line
    interference, or non-cerebral artifact. The companion Mayo Clinic release is
    `Nejedly2020MulticenterMayo`.

    Experimental Design:
        - iEEG recordings (632 contacts, one per BIDS run, 5000 Hz, M&I
          BrainScope, downsampled from 25 kHz)
        - 14 participants, no sessions, 632 runs (one per participant x
          contact), 6-86 per participant
        - Paradigm: no task -- 30 minutes of awake resting-state interictal iEEG,
          ALCIS depth electrodes only
        - 193118 clips of 3 s (15000 samples), ~161 hours; unbalanced --
          physiology 94560, pathology 52470, noise 32599, powerline_50hz 13489
        - One label per clip from three reviewers, so no inter-rater agreement

    Data Format:
        - iEEG-BIDS (BrainVision) converted by NEMAR from the authors' segmented
          `.mat` archives; samples unchanged from the released clips
        - One `_events.tsv` row per clip: `trial_type`, `category_id`,
          `segment_id`, `source_channel`, `reviewer_id`, `anatomy`, `soz`,
          `electrode_type`
        - `_electrodes.tsv` coordinates are `n/a`, so no montage and no spatial
          analysis

    Notes:
        - Epoched, not continuous: all 632 `_ieeg.json` declare
          `RecordingType: "epoched"` and `README.md` states the runs "should not
          be interpreted as real time-contiguous data across clip boundaries".
          `onset`/`sample` are gapless because they index the concatenated axis,
          so each clip is its own timeline and nothing can span a boundary. The
          authors' MEF3 archives hold the same clips, so no continuous source
          exists.
        - Category is confounded with contact and with participant: 347 of 632
          runs and 4 of 14 participants carry a single label, the first three
          participants among them. A timeline is one clip, so splits must group
          on `contact`, never on the default `timeline`, and any participant
          subsample must be checked for class variety.
        - Paper/deposit discrepancies: per-institution clip totals are transposed
          (the paper assigns FNUSA 155182, this release ships 193118), and
          `reviewer_id` alternates clip-by-clip against "reviewed by single
          reviewer" so a per-reviewer split must group on the clip.
        - `soz` carries a third code beyond inside/outside whose meaning the
          sidecar records as unspecified; `anatomy` is free-text Latin structure
          names, not a FreeSurfer atlas, and `n/a` for 16294 clips.
        - `Stimulus` carries the clip label although nothing was presented: it is
          a trial-level annotation, and `Artifact.state` literals cover neither
          `physiology` nor `pathology`.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("FNUSA", "nm000183")
    bibtex: tp.ClassVar[str] = """
    @article{nejedly2020multicenter,
        title={Multicenter intracranial EEG dataset for classification of graphoelements and artifactual signals},
        author={Nejedly, Petr and Kremen, Vaclav and Sladky, Vladimir and Cimbalnik, Jan and Klimes, Petr and Plesinger, Filip and Mivalt, Filip and Travnicek, Vojtech and Viscor, Ivo and Pail, Martin and Halamek, Josef and Brinkmann, Benjamin H. and Brazdil, Milan and Jurak, Pavel and Worrell, Gregory},
        journal={Scientific Data},
        volume={7},
        number={1},
        pages={179},
        year={2020},
        doi={10.1038/s41597-020-0532-5},
        url={https://doi.org/10.1038/s41597-020-0532-5}
    }

    @misc{nejedly2020datafnusa,
        author={Nejedly, Petr and Kremen, Vaclav and Sladky, Vladimir and Cimbalnik, Jan and Klimes, Petr and Plesinger, Filip and Mivalt, Filip and Travnicek, Vojtech and Viscor, Ivo and Pail, Martin and Halamek, Josef and Brinkmann, Benjamin H. and Brazdil, Milan and Jurak, Pavel and Worrell, Gregory},
        title={Multicenter iEEG dataset for classification of graphoelements and artifactual signals (FNUSA)},
        year={2026},
        doi={10.82901/nemar.nm000183},
        publisher={NEMAR},
        url={https://nemar.org/dataset/nm000183}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000183"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 14 participants with drug-resistant epilepsy, "
        "cut into 193118 expert-labeled 3 s graphoelement and artifact clips."
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=193118,
        num_subjects=14,
        num_events_in_query=2,
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(1, 15000),
        frequency=5000.0,
    )

    NEMAR_DATASET_ID: tp.ClassVar[str] = "nm000183"
    # ~11.6 GB
    _CATEGORY_CODES: tp.ClassVar[dict[int, str]] = {
        0: "powerline_50hz",
        1: "noise",
        2: "pathology",
        3: "physiology",
    }
