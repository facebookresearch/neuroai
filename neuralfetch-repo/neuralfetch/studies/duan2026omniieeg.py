# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsIeeg
from neuralfetch.utils import anatomy
from neuralset.events import study
from neuralset.extractors.channels import DKT_ATLAS

# _channels.tsv ``anatomical`` -> FreeSurfer aseg name, hemisphere-less
_ASEG_NAMES = {
    "WM": "Cerebral-White-Matter",
    "lateralventricle": "Lateral-Ventricle",
    "InferiorLateralVentricle": "Inf-Lat-Vent",
    "Cerebellum_WhiteMatter": "Cerebellum-White-Matter",
    "CerebellumCortex": "Cerebellum-Cortex",
    "thalamus": "Thalamus",
    "Thalamus": "Thalamus",
    "Caudate": "Caudate",
    "putamen": "Putamen",
    "Putamen": "Putamen",
    "Pallidum": "Pallidum",
    "Hippocampus": "Hippocampus",
    "amygdala": "Amygdala",
    "Vessel": "vessel",
}
_MIDLINE_NAMES = {
    "ThirdVentricle": "3rd-Ventricle",
    "FourthVentricle": "4th-Ventricle",
    "BrainStem": "Brain-Stem",
    "CerebrospinalFluid": "CSF",
}
_PARCEL_TYPOS = {
    "speriorfrontal": "superiorfrontal",
    "lateraloocipital": "lateraloccipital",
}
# no DKT counterpart, and no position to split a Desikan-only parcel by
_UNLABELLED = frozenset(
    {
        "-1",
        "0",
        "Outside",  # FreeSurfer's label 0: outside the brain
        "N.A.",
        "Lesion",
        "CerebralCortex",
        "bankssts",
        "frontalpole",
        "temporalpole",
        "inferioroccipital",
    }
)
_DKT_PARCELS = frozenset(
    label.removeprefix("ctx-lh-") for label in DKT_ATLAS if label.startswith("ctx-lh-")
)
_SIDES = {"L": ("lh", "Left"), "R": ("rh", "Right")}


def _region_label(anatomical: str, side: str | None) -> str | None:
    """FreeSurfer label of a ``_channels.tsv`` ``anatomical`` value, on hemisphere
    *side* (``"L"``/``"R"``), or hemisphere-less if ``None``."""
    if anatomical in _UNLABELLED:
        return None
    if anatomical in _MIDLINE_NAMES:
        return _MIDLINE_NAMES[anatomical]
    parcel = _PARCEL_TYPOS.get(anatomical, anatomical)
    if parcel in _DKT_PARCELS:
        return f"ctx-{_SIDES[side][0]}-{parcel}" if side else f"ctx-{parcel}"
    if anatomical in _ASEG_NAMES:
        name = _ASEG_NAMES[anatomical]
        return f"{_SIDES[side][1]}-{name}" if side else name
    raise ValueError(
        f"anatomical label {anatomical!r} is neither a DKT parcel nor one of the "
        f"known aseg / unlabelled values; add it to _ASEG_NAMES, _MIDLINE_NAMES "
        f"or _UNLABELLED"
    )


def set_hup_positions(raw: mne.io.BaseRaw, study_path: Path, subject: str) -> None:
    """Positions and regions of a HUP-cohort recording from ds004100 (Bernabei et al.
    2023, the same patients), whose fsaverage contacts match its contact names:
    bipolar channels at their contacts' midpoint, in MNI152, regions from the
    fsaverage voxel nearest. Nothing outside the HUP cohort."""
    ieeg = study_path / "ds004100" / f"sub-{subject.removeprefix('hup')}"
    contacts: dict[str, tp.Any] = {}
    for tsv in sorted(ieeg.glob("ses-*/ieeg/*_space-fsaverage_electrodes.tsv")):
        contacts.update(anatomy.fsaverage_contact_positions(tsv))
    if not contacts:
        return
    pairs = {
        ch: [anatomy.ieeg_org_contact(c) for c in ch.split("-")] for ch in raw.ch_names
    }
    montage = mne.channels.make_dig_montage(
        ch_pos=anatomy.contact_midpoints(pairs, contacts), coord_frame="mni_tal"
    )
    raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
    regions = anatomy.channel_regions(raw, anatomy.fsaverage_parcellation(study_path))
    anatomy.set_channel_regions(raw, regions)


def download_hup_sidecars(study_path: Path, overwrite: bool = False) -> None:
    """The ds004100 fsaverage ``_electrodes.tsv`` and ictal ``_events.tsv`` files, and
    fsaverage's aparc+aseg."""
    download.Openneuro(
        study="ds004100",
        dset_dir=study_path,
        folder="ds004100",
        include=[
            "sub-HUP*/ses-*/ieeg/*_space-fsaverage_electrodes.tsv",
            "sub-HUP*/ses-*/ieeg/*_task-ictal_*_events.tsv",
        ],
    ).download(overwrite=overwrite)
    anatomy.download_fsaverage_parcellation(study_path)


class Duan2026OmniIeeg(BidsIeeg):
    """Omni-iEEG: iEEG recordings from participants with drug-resistant epilepsy.

    Multi-center pre-surgical iEEG harmonized from 8 contributing cohorts, with
    clinical metadata (seizure onset zones, resections, surgical outcomes) and
    over 36K expert-validated HFO annotations.  The paper reports 302
    participants and 178 hours; the HuggingFace deposit ships more (see Notes).

    Experimental Design:
        - iEEG recordings (sEEG / ECoG, 1000 Hz)
        - 336 participants with drug-resistant epilepsy
        - Passive monitoring during presurgical evaluation; recordings labeled
          by context: ictal, interictal, interictalasleep, interictalawake,
          sleep (the Zurich cohort ships no ``task-`` entity; it is interictal,
          asleep in the exploratory sleep task)
        - HFO candidates detected with STE, MNI, and Hilbert algorithms and
          reviewed by four board-certified epileptologists

    Data Format:
        - BIDS-compliant structure hosted on HuggingFace (Omni-iEEG/Omni-iEEG)
        - HFO detections (without labels) in derivatives/hfo/<BIDS path>/*.csv
        - Expert-labeled HFO windows in derivatives/hfo_annotation/ (parquet),
          one file per recording; their channels and times are in the authors'
          annotation files (on request), so this study does not load them
        - Per-channel ``soz`` / ``resection`` / ``anatomical`` flags in each
          recording's ``_channels.tsv``; per-recording aggregates of the same in
          participants.tsv and derivatives/datasplit/final_split.csv
        - No ``_electrodes.tsv`` / ``_coordsystem.json``: the release ships no
          electrode coordinates, only ``anatomical`` region labels resolved
          through derivatives/datasplit/anatomical_mapping.csv
        - The exploratory tasks' recordings, labels and patient splits live in
          the Omni-iEEG code repository's ``exploratory_model/ictal_sleep/``
          CSVs, fetched into ``exploratory_splits/``; they reach the recording's
          ``Stimulus`` as ``ictal_period_label|split`` and
          ``sleep_awake_label|split``, ``None`` outside the task. The labels do not
          follow the BIDS ``task``: the sleep CSV calls 6 ``task-interictal``
          recordings sleep

    Notes:
        - 1049 EDF recordings (186 h) from 336 participants; participants.tsv
          has 328 rows, and 9 participants with recordings are absent from it
        - Participant IDs encode source center (e.g. hupHUP060, sourcesinkNIH1)
        - Every label this release carries is per-recording: the recording
          context (the BIDS ``task`` entity) is one ``Stimulus`` spanning the
          recording, and there is no per-trial contrast. The hup ictal clips are
          ds004100's (the same samples, re-referenced bipolar), whose ``sz onset``
          and ``sz offset`` markers become one ``Seizure(state="seiz")`` per clip;
          sub-hupHUP132's 5 clips are not in ds004100 and carry none
        - Channel regions (``info["description"]`` ``ch_regions``) are the
          openieeg cohort's ``anatomical`` labels (19870 contacts of
          Detroit and UCLA; the other cohorts mark every contact ``-1`` or
          ``0``) as FreeSurfer labels, hemisphere-less (``ctx-precentral``,
          ``Hippocampus``) but for the 18 UCLA recordings whose labeled contacts
          all carry an ``L``/``R`` depth-name prefix. ``temporalpole``,
          ``frontalpole`` and ``bankssts`` have no DKT parcel and stay unlabelled
        - The hup cohort are Bernabei et al. (2023)'s patients (ds004100), whose
          fsaverage contacts match its contact names: bipolar channels sit at their
          contacts' midpoint in MNI152 (``mni_tal``), with the fsaverage voxel
          nearest as region (``_download`` fetches those ``_electrodes.tsv``)
        - Benchmark tasks: (1) HFO classification, which needs the authors'
          annotation files (on request) and is not loaded here;
          (2) SOZ channel identification and (3) the exploratory anatomical
          task — a ``ChannelAnnotation`` per good channel carries its labels
          (also on the ``Ieeg`` row as ``soz_channels`` / ``resection_channels``
          / ``anatomical_channels``, see ``_channel_flags``); (2) and (3) read
          the recording's patient split off the ``Stimulus``'s ``soz_split`` /
          ``anatomical_split`` (``final_split.csv`` filtered as the code
          repository's ``channel_model/channel_model_train/features.py`` /
          ``exploratory_model/anatomical/feature.py``)
        - ``age`` and ``sex`` (``"female"`` / ``"male"``) of participants.tsv
          are on the ``Ieeg`` row, ``None`` where unknown (``-1``); its other
          columns are timeline fields
        - The release's two clinical metadata files disagree, and
          ``_channels.tsv`` is preferred because its names index the EDF's own
          channels: ``final_split.csv`` reports ``soz_count`` 8 where
          sub-hupHUP180's sidecar flags 13 channels, and ``has_anatomical``
          for the Multicenter cohort whose ``anatomical`` column is all ``0``
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("Omni-iEEG",)
    IGNORE: tp.ClassVar[tuple[str, ...]] = ("ds004100",)  # download_hup_sidecars
    bibtex: tp.ClassVar[str] = """
    @misc{duan2026omni,
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        year={2026},
        doi={10.48550/arXiv.2602.16072},
        url={https://arxiv.org/abs/2602.16072}
    }

    @inproceedings{duan2026omniicrl,
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        booktitle={International Conference on Learning Representations},
        year={2026},
        url={https://openreview.net/forum?id=rv9lQpY5cG}
    }

    @misc{duan2026omnidata,
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        year={2026},
        publisher={Hugging Face},
        url={https://huggingface.co/datasets/Omni-iEEG/Omni-iEEG}
    }
    """
    url: tp.ClassVar[str] = "https://huggingface.co/datasets/Omni-iEEG/Omni-iEEG"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "iEEG recordings from 336 participants with drug-resistant epilepsy across "
        "8 centers, with 36K expert HFO annotations, SOZ labels, and resection outcomes."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "huggingface_hub")
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1049,
        num_subjects=336,
        num_events_in_query=111,
        event_types_in_query={"ChannelAnnotation", "Ieeg", "Stimulus"},
        data_shape=(126, 142000),
        frequency=1000.0,
    )

    _EXPLORATORY_URL: tp.ClassVar[str] = (
        "https://raw.githubusercontent.com/Omni-iEEG/Omni-iEEG/"
        "57c22a75a59b5c3a98006806ad42000f6a3fa5b6/"
        "omni_ieeg/exploratory_model/ictal_sleep/{name}"
    )
    # exploratory task -> (CSV in the code repository, checksum)
    _EXPLORATORY_SPLITS: tp.ClassVar[dict[str, tuple[str, str]]] = {
        "ictal_period": (
            "ictal_split_cross.csv",
            "sha256:0ab5638d03dc80e2c1a0261979b608bf6ad3af8f3a59c510adb8e349053b74a9",
        ),
        "sleep_awake": (
            "sleep_split_cross.csv",
            "sha256:a968ea9d44e81d0457af3e06613109344878153f795341551ac6129e75da13d4",
        ),
    }

    def _download(self, overwrite: bool = False) -> None:
        download.Huggingface(
            org="Omni-iEEG", study="Omni-iEEG", dset_dir=self.path
        ).download(overwrite=overwrite)
        self._download_exploratory_splits(overwrite=overwrite)
        download_hup_sidecars(self.path, overwrite=overwrite)

    def _exploratory_dir(self) -> Path:
        return self.path / "download" / "exploratory_splits"

    def _download_exploratory_splits(self, overwrite: bool = False) -> None:
        """Fetch the exploratory tasks' CSVs from the Omni-iEEG code repository.

        Kept under their own success marker, so adding them does not invalidate
        the HuggingFace download.
        """
        folder = self._exploratory_dir()
        with download.success_writer(folder) as already_done:
            if already_done and not overwrite:
                return
            for name, file_hash in self._EXPLORATORY_SPLITS.values():
                download.download_file(
                    self._EXPLORATORY_URL.format(name=name),
                    folder / name,
                    show_progress=False,
                    file_hash=file_hash,
                )

    def _load_exploratory_splits(self) -> dict[str, pd.DataFrame]:
        """Each exploratory task's CSV, indexed by EDF path relative to the BIDS root."""
        out = {}
        for task, (name, _) in self._EXPLORATORY_SPLITS.items():
            csv_path = self._exploratory_dir() / name
            if not csv_path.exists():
                raise FileNotFoundError(
                    f"{csv_path}: the exploratory tasks' splits ship in the Omni-iEEG "
                    f"code repository, not the HuggingFace deposit; run "
                    f"`Study._download_exploratory_splits()`"
                )
            out[task] = pd.read_csv(csv_path).set_index("edf_file")
        return out

    @functools.cached_property
    def _participants(self) -> pd.DataFrame:
        """``participants.tsv`` keyed by bare subject ID (without ``sub-`` prefix)."""
        tsv_path = self._bids_root() / "participants.tsv"
        if not tsv_path.exists():
            raise FileNotFoundError(
                f"{tsv_path}: the Omni-iEEG deposit ships a participants.tsv at the "
                f"BIDS root; re-run `Study.download()`"
            )
        df = pd.read_csv(tsv_path, sep="\t")
        df["_subject"] = df["participant_id"].str.removeprefix("sub-")
        return df.set_index("_subject")

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Yield one timeline per BIDS EDF, enriched with ``participants.tsv`` metadata."""
        participants = self._participants
        unmatched = {
            task: set(df.index) for task, df in self._load_exploratory_splits().items()
        }
        for timeline in super().iter_timelines():
            for edfs in unmatched.values():
                edfs.discard(self._bids_relative_edf(timeline))
            subject = str(timeline.get("subject", ""))
            # 9 participants with recordings are absent from participants.tsv
            if subject in participants.index:
                # participants.tsv carries a `task` column whose per-participant value
                # would shadow the per-recording BIDS `task-` entity
                row = participants.loc[subject].drop(
                    ["participant_id", "age", "sex", *timeline], errors="ignore"
                )
                timeline.update(
                    {
                        str(k): v.item() if hasattr(v, "item") else v
                        for k, v in row.items()
                    }
                )
            yield timeline
        for task, edfs in unmatched.items():
            if edfs:
                raise ValueError(
                    f"{len(edfs)} {task} recordings of "
                    f"{self._EXPLORATORY_SPLITS[task][0]} match no BIDS EDF under "
                    f"{self._bids_root()}, e.g. {sorted(edfs)[0]!r}; re-run "
                    f"`Study.download()`"
                )

    def _bids_relative_edf(self, timeline: dict[str, tp.Any]) -> str:
        fpath = self._get_bids_path(timeline).fpath
        return fpath.relative_to(self._bids_root()).as_posix()

    def _channels_tsv(self, timeline: dict[str, tp.Any]) -> Path:
        fpath = self._get_bids_path(timeline).fpath
        return fpath.parent / (fpath.name.split("_ieeg.")[0] + "_channels.tsv")

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Read the recording, mark ``_channels.tsv`` ``good == 0`` channels as
        bad and attach its ``anatomical`` regions.

        The release flags channel quality in a non-BIDS ``good`` column (1 good,
        0 bad, -1 unknown) and ships no ``status`` column, so ``read_raw_bids``
        sets no bads.
        """
        raw = super()._load_raw(timeline)
        set_hup_positions(raw, self.path, str(timeline["subject"]))
        tsv = self._channels_tsv(timeline)
        if not tsv.exists():
            return raw
        df = pd.read_csv(tsv, sep="\t").astype({"name": str})
        if "good" in df:
            bad = df["name"][pd.to_numeric(df["good"], errors="coerce") == 0]
            raw.info["bads"] = sorted(
                set(raw.info["bads"]) | (set(bad) & set(raw.ch_names))
            )
        if "anatomical" in df:
            df = df[df["name"].isin(raw.ch_names)]
            anatomy.set_channel_regions(raw, self._channel_regions(df))
        return raw

    @staticmethod
    def _channel_regions(channels: pd.DataFrame) -> dict[str, str]:
        """FreeSurfer label of every ``_channels.tsv`` row with an ``anatomical`` one.

        The hemisphere comes from the ``L``/``R`` prefix of UCLA depth contacts
        (``LAH1``, ``RAMY2``), trusted only if every labeled contact of the
        recording carries one: grid and strip names (``G12``, ``LS3``) do not
        encode it.  Elsewhere the label is hemisphere-less, as ``ChannelRegions``
        reads it.
        """
        labelled = {
            name: anatomical
            for name, anatomical in zip(
                channels["name"], channels["anatomical"].astype(str)
            )
            if _region_label(anatomical, None) is not None
        }
        contacts = {name: re.sub(r"^(POL|EEG) |-Ref$", "", name) for name in labelled}
        lateral = bool(contacts) and all(
            re.match(r"[LR][A-Z]", contact) for contact in contacts.values()
        )
        return {
            name: str(_region_label(anatomical, contacts[name][0] if lateral else None))
            for name, anatomical in labelled.items()
        }

    def _channel_flags(self, timeline: dict[str, tp.Any]) -> dict[str, str]:
        """Per-channel clinical annotations from the recording's ``_channels.tsv``.

        These are the labels the paper's SOZ-channel identification benchmark
        needs; ``participants.tsv`` and ``final_split.csv`` carry only
        per-recording aggregates of them.  Channels are named as in the EDF, so
        they index the ``Ieeg`` event's own channel axis.
        """
        tsv = self._channels_tsv(timeline)
        flags = dict.fromkeys(
            (
                "channels_tsv",
                "soz_channels",
                "resection_channels",
                "anatomical_channels",
            ),
            "",
        )
        if not tsv.exists():
            return flags
        df = pd.read_csv(tsv, sep="\t").astype({"name": str})
        flags["channels_tsv"] = str(tsv)
        for col in ("soz", "resection"):
            if col in df:
                flags[f"{col}_channels"] = ",".join(df["name"][df[col] == 1])
        if "anatomical" in df:
            # unannotated contacts are sentinels, "-1" in some cohorts and "0" in others
            labels = df["anatomical"].astype(str)
            named = df[labels.str.contains("[A-Za-z]", regex=True, na=False)]
            flags["anatomical_channels"] = ",".join(
                f"{n}:{a}" for n, a in zip(named["name"], named["anatomical"])
            )
        return flags

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Emit the BIDS ``Ieeg`` row with the per-channel clinical flags attached,
        a ``Stimulus`` of the recording context spanning it, which carries the
        exploratory tasks' labels and splits, and the ``Seizure`` of a hup ictal clip.

        Field provenance:
            Ieeg.start              # constant: 0.0 (recordings are start-aligned)
            Ieeg.filepath           # file: SpecialLoader -> BidsIeeg._load_raw
            Ieeg.duration|frequency # autoload: neuralset reads the EDF
            Ieeg.channels_tsv       # file: path to the recording's _channels.tsv
            Ieeg.soz_channels       # file: _channels.tsv ``soz`` == 1, comma-joined
            Ieeg.resection_channels # file: _channels.tsv ``resection`` == 1, comma-joined
            Ieeg.anatomical_channels # file: _channels.tsv ``name:anatomical`` pairs
            Ieeg.age|sex            # file: participants.tsv, -1 -> None, sex 0/1 -> female/male
            Stimulus.start          # constant: 0.0
            Stimulus.duration       # file: EDF header
            Stimulus.description    # file: BIDS ``task`` entity + " recording" ("sleep recording" for Zurich)
            Stimulus.ictal_period_label|split # file: ictal_split_cross.csv, None outside it
            Stimulus.sleep_awake_label|split  # file: sleep_split_cross.csv, None outside it
            Stimulus.anatomical_split # file: final_split.csv ``split``, None outside the task
            Stimulus.soz_split      # file: final_split.csv ``split``, None outside the task
            Seizure.start|duration  # file: ds004100 ``_events.tsv`` sz onset/offset (hup ictal)
            ChannelAnnotation.*     # file: _channels.tsv + anatomical_mapping.csv
            ChannelAnnotation.epileptogenic # file: _channels.tsv + participants.tsv ``outcome``
        """
        edf = self._bids_relative_edf(timeline)
        exploratory: dict[str, tp.Any] = {
            f"{task}_{col}": df.at[edf, col] if edf in df.index else None
            for task, df in self._load_exploratory_splits().items()
            for col in ("label", "split")
        }
        # the deposit ships no _events.tsv, so super() returns the Ieeg row alone
        ieeg = (
            super()
            ._load_timeline_events(timeline)
            .assign(**self._channel_flags(timeline), **self._age_sex(timeline))
        )
        header = mne.io.read_raw(self._get_bids_path(timeline).fpath, verbose="error")
        context = {
            "type": "Stimulus",
            "start": 0.0,
            "duration": header.n_times / header.info["sfreq"],
            "description": f"{timeline.get('task') or 'sleep'} recording",
            **exploratory,
            "anatomical_split": self._anatomical_splits.get(edf),
            "soz_split": self._soz_splits.get(edf),
        }
        annotations = self._channel_annotations(
            timeline, header.ch_names, context["duration"]
        )
        return pd.concat(
            [ieeg, pd.DataFrame([context]), self._hup_seizure(timeline), annotations],
            ignore_index=True,
        )

    def _hup_seizure(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """The ``sz onset``-``sz offset`` span of the ds004100 run a hup ictal clip is."""
        subject = str(timeline["subject"])
        if (
            not subject.startswith("hup")
            or timeline.get("task") != "ictal"
            or subject == "hupHUP132"  # absent from ds004100
        ):
            return pd.DataFrame()
        ieeg = self.path / "ds004100" / f"sub-{subject.removeprefix('hup')}"
        tsvs = sorted(
            ieeg.glob(f"ses-*/ieeg/*_task-ictal_*_run-{timeline['run']}_events.tsv")
        )
        if len(tsvs) != 1:
            raise FileNotFoundError(
                f"{subject} ictal run {timeline['run']}: expected one ds004100 "
                f"_events.tsv under {ieeg}, found {tsvs}; re-run `Study.download()`"
            )
        markers = pd.read_csv(tsvs[0], sep="\t", encoding="utf-8-sig")
        if sorted(markers.trial_type) != ["sz offset", "sz onset"]:
            raise ValueError(
                f"{tsvs[0]}: expected one 'sz onset' and one 'sz offset' row, got "
                f"{markers.trial_type.tolist()}"
            )
        onset, offset = (
            markers.onset[markers.trial_type == name].item()
            for name in ("sz onset", "sz offset")
        )
        seizure = dict(type="Seizure", state="seiz", start=onset, duration=offset - onset)
        return pd.DataFrame([seizure])

    def _age_sex(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        if timeline["subject"] not in self._participants.index:
            return {"age": None, "sex": None}
        row = self._participants.loc[timeline["subject"]]
        return {
            "age": None if row.age == -1 else float(row.age),
            "sex": {0: "female", 1: "male"}.get(row.sex),
        }

    def _datasplit_dir(self) -> Path:
        return self._bids_root() / "derivatives" / "datasplit"

    @functools.cached_property
    def _channel_task_recordings(self) -> pd.DataFrame:
        """``final_split.csv`` rows of the interictal recordings over 900 Hz outside
        the Multicenter cohort, which the channel-level tasks draw from."""
        df = pd.read_csv(self._datasplit_dir() / "final_split.csv")
        return df[(df.dataset != "Multicenter") & df.interictal & (df.frequency > 900)]

    @functools.cached_property
    def _anatomical_splits(self) -> dict[str, str]:
        """Patient split of each recording of the exploratory anatomical task, keyed
        by EDF path relative to the BIDS root."""
        task = self._channel_task_recordings.query("length >= 302 and has_anatomical")
        return dict(zip(task.edf_name, task.split))

    @functools.cached_property
    def _soz_splits(self) -> dict[str, str]:
        """Patient split of each recording of the SOZ identification task, keyed by
        EDF path relative to the BIDS root."""
        task = self._channel_task_recordings.query("length >= 62")
        return dict(zip(task.edf_name, task.split))

    @functools.cached_property
    def _lobes(self) -> dict[str, str | None]:
        """``anatomical_mapping.csv`` ``subcategory`` of each ``anatomical`` label."""
        df = pd.read_csv(self._datasplit_dir() / "anatomical_mapping.csv", dtype=str)
        return {
            label: None if lobe == "-1" else lobe
            for label, lobe in zip(df.label, df.subcategory)
        }

    def _channel_annotations(
        self, timeline: dict[str, tp.Any], ch_names: list[str], duration: float
    ) -> pd.DataFrame:
        """A ``ChannelAnnotation`` per good EDF channel of ``_channels.tsv``."""
        tsv = self._channels_tsv(timeline)
        if not tsv.exists():
            return pd.DataFrame()
        df = pd.read_csv(tsv, sep="\t").astype({"name": str, "anatomical": str})
        df = df[df["name"].isin(ch_names) & (pd.to_numeric(df["good"]) != 0)]
        regions = df["anatomical"].where(df["anatomical"].str.contains("[A-Za-z]"))
        unknown = sorted(set(regions.dropna()) - set(self._lobes))
        if unknown:
            raise ValueError(
                f"{tsv}: anatomical labels {unknown} are absent from "
                f"{self._datasplit_dir() / 'anatomical_mapping.csv'}"
            )
        # 1 / 0, or -1 where the cohort does not say
        flags = {col: pd.to_numeric(df[col]) for col in ("soz", "resection")}
        spared = (flags["resection"] == 0) & (timeline.get("outcome") == 1)
        return pd.DataFrame(
            dict(
                type="ChannelAnnotation",
                start=0.0,
                duration=duration,
                channel=df["name"],
                region=regions,
                lobe=regions.map(self._lobes),
                **{f"in_{col}": (v == 1).where(v != -1) for col, v in flags.items()},
                epileptogenic=(~spared).where(spared | (flags["soz"] == 1)),
            )
        )
