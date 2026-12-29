# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import logging
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralset.events import study

logger = logging.getLogger(__name__)
logger.propagate = False

# non-EEG "type" values of the EEG _channels.tsv, mapped to MNE channel types
_EEG_CHTYPES: dict[str, str] = {"EOG": "eog", "EMG": "emg", "MISC": "misc"}


class _Zhang2025Large(study.Study):
    """Download, timeline and event plumbing shared by NOD-MEG and NOD-EEG."""

    _neuro_type: tp.ClassVar[str] = "MneRaw"
    TASK: tp.ClassVar[str] = "task-ImageNet"
    ACCESSION_NB_DICT: tp.ClassVar[dict] = {"Meg": "ds005810", "Eeg": "ds005811"}
    # Stimuli are identical for MEG and EEG; always sourced from the MEG accession
    _STIMULI_ACCESSION: tp.ClassVar[str] = "ds005810"

    bibtex: tp.ClassVar[str] = """
    @article{zhang2025large,
        title={A large-scale MEG and EEG dataset for object recognition in naturalistic scenes},
        author={Zhang, Guohao and Zhou, Ming and Zhen, Shuyi and Tang, Shaohua and Li, Zheng and Zhen, Zonglei},
        journal={Scientific Data},
        volume={12},
        number={1},
        pages={857},
        year={2025},
        doi={10.1038/s41597-025-05174-7},
        url={https://www.nature.com/articles/s41597-025-05174-7}
    }

    @misc{zhang2026nodmeg,
        author={Zhang, Guohao and Zhou, Ming and Zhen, Shuyi and Tang, Shaohua and Li, Zheng and Zhen, Zonglei},
        title={NOD-MEG},
        year={2026},
        doi={10.18112/openneuro.ds005810.v2.0.0},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds005810/versions/2.0.0}
    }

    @misc{zhang2026nodeeg,
        author={Zhang, Guohao and Zhou, Ming and Zhen, Shuyi and Tang, Shaohua and Li, Zheng and Zhen, Zonglei},
        title={NOD-EEG},
        year={2026},
        doi={10.18112/openneuro.ds005811.v1.0.9},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds005811/versions/1.0.9}
    }
    """
    licence: tp.ClassVar[str] = "CC0-1.0"

    def _download_stimuli(self) -> None:
        """Download stimuli via datalad to a shared location and symlink into download/.

        stimuli/ImageNet/ is not on S3. Stimuli are identical for MEG and EEG,
        so they are stored once under Zhang2025Large/ and each subclass's
        download/stimuli is a symlink to that shared copy.
        """
        # 80k immutable JPEGs behind git-annex: fetch once, never re-verify
        if not (self._shared_stimuli_dir / "ImageNet").exists():
            download.Datalad(
                study=self._STIMULI_ACCESSION,
                dset_dir=self.path.parent / "Zhang2025Large",
                repo_url=f"https://github.com/OpenNeuroDatasets/{self._STIMULI_ACCESSION}",
                include=["stimuli"],
            ).download()

        stimuli_link = self.path / "download" / "stimuli"
        if not stimuli_link.exists():
            stimuli_link.symlink_to(self._shared_stimuli_dir)
            logger.info(f"Symlinked {stimuli_link} -> {self._shared_stimuli_dir}.")

    def _download(self, overwrite: bool = False) -> None:
        """Download neural data via openneuro-py (S3) and stimuli via datalad."""
        access_nb = self.ACCESSION_NB_DICT[self._neuro_type]
        download.Openneuro(
            study=access_nb,
            dset_dir=self.path,
            # "/" anchors at root: bare "sub-*" also pulls derivatives/preprocessed/
            include=["/sub-*", "derivatives/detailed_events/"],
        ).download(overwrite=overwrite)
        self._download_stimuli()

    @property
    def _shared_stimuli_dir(self) -> Path:
        """Stimuli copy shared by both subclasses, under the MEG accession's clone."""
        return (
            self.path.parent
            / "Zhang2025Large"
            / "download"
            / self._STIMULI_ACCESSION
            / "stimuli"
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        folder = self.path / "download"
        globstr = {
            "Eeg": "sub-*/ses-ImageNet*/eeg/*_eeg.set",
            "Meg": "sub-*/ses-ImageNet*/meg/*_meg.fif",
        }
        for filename in sorted(folder.glob(globstr[self._neuro_type])):
            subject, session, _, run, _ = filename.stem.split("_")
            yield dict(subject=subject, session=session, run=run)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One neural event plus one Image event per presented photograph.

        Field provenance:
            Meg|Eeg.start                # constant: 0.0
            Meg|Eeg.filepath             # SpecialLoader -> _load_raw
            Meg|Eeg.duration|frequency   # autoload: neuralset reads the recording
            Image.start                  # file: <run>_events.tsv trial_type == "stim_on"
            Image.duration               # constant: 0.8 (events.tsv holds the 2 ms trigger)
            Image.filepath               # file: stimuli/ImageNet/<image_id>.JPEG
            Image.<trial fields>         # file: derivatives/detailed_events/<sub>_events.csv
            age|sex                      # file: participants.tsv
        """
        info = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        neuro_df = pd.DataFrame([dict(type=self._neuro_type, start=0.0, filepath=info)])
        neural = pd.concat([neuro_df, self._get_participant_info(timeline)], axis=1)
        img_events = self._load_image_events(timeline)
        return pd.concat([neural, img_events], axis=0)

    def _get_filename(self, filetype: str, timeline: dict[str, tp.Any]) -> Path:
        tl = timeline
        folder = self.path / "download"
        file_dir = folder / tl["subject"] / tl["session"] / self._neuro_type.lower()
        if not file_dir.exists():
            raise FileNotFoundError(f"Directory not found: {file_dir}")
        file_stem = f"{tl['subject']}_{tl['session']}_{self.TASK}_{tl['run']}"

        match filetype:
            case "Eeg":
                file_name = f"{file_stem}_eeg.set"
            case "Meg":
                file_name = f"{file_stem}_meg.fif"
            case "events":
                file_name = f"{file_stem}_events.tsv"
            case "info":
                file_name = f"{file_stem}_{self._neuro_type.lower()}.json"
            case "channels":
                file_name = f"{file_stem}_channels.tsv"
            case "participant_info":
                file_dir = folder
                file_name = "participants.tsv"
            case "detailed_events":
                file_dir = folder / "derivatives" / "detailed_events"
                file_name = f"{tl['subject']}_events.csv"
            case _:
                raise NotImplementedError(f"Unknown filetype: {filetype}")

        return file_dir / file_name

    def _get_participant_info(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        pt_df = pd.read_csv(
            self._get_filename("participant_info", timeline), sep="\t", index_col=0
        )
        pt_df = pt_df.replace("n/a", np.nan).dropna(axis=1, how="all")
        pt_info = pt_df.loc[timeline["subject"]]
        return pd.DataFrame(pt_info).T.reset_index(drop=True)

    def _load_image_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        tl = timeline
        events_df = pd.read_csv(self._get_filename("events", timeline), sep="\t")
        img_dir = self.path / "download" / "stimuli" / "ImageNet"
        img_events = events_df[events_df.trial_type == "stim_on"].reset_index(drop=True)
        img_events = img_events.rename(columns={"onset": "start"})
        img_events = img_events.drop(
            ["trial_type", "value", "StimulusPresentation", "sample"], axis=1
        )
        # Gets image and response details
        detail_file = self._get_filename("detailed_events", timeline)
        detail_df = pd.read_csv(detail_file)
        detail_df = detail_df.rename(
            columns={
                "class_id": "synset",
                "stim_is_animate": "correct_response",
                "resp_is_animate": "response",
                "resp_is_right": "is_correct",
                "RT": "response_time",
            }
        )
        response_dict = {
            False: 0.0,
            "False": 0.0,
            True: 1.0,
            "True": 1.0,
        }
        detail_df = detail_df.replace({"missing": np.nan})
        detail_df["response"] = detail_df.response.map(response_dict)
        detail_df["correct_response"] = detail_df.correct_response.map(response_dict)
        detail_df["is_correct"] = detail_df.is_correct.map(response_dict)
        ses_mask = detail_df.session == tl["session"].replace("ses-", "")
        run_mask = detail_df.run == int(tl["run"].replace("run-", ""))
        detail_df = detail_df[ses_mask & run_mask].reset_index(drop=True)
        detail_df = detail_df.drop(
            ["event_name", "task", "subject", "session", "run"], axis=1
        )
        # Adds image details to events
        output = pd.concat([img_events, detail_df], axis=1)
        output.insert(0, "type", "Image")
        output.insert(
            1, "filepath", output["image_id"].apply(lambda x: str(img_dir / f"{x}.JPEG"))
        )
        # Fix stimulus duration, see Zhang et al., 2025
        output["duration"] = 0.8  # 800 ms
        return output

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        raw_file = self._get_filename(self._neuro_type, timeline)
        if self._neuro_type == "Eeg":
            raw = mne.io.read_raw_eeglab(raw_file)  # Includes ch_names, pos, etc
        elif self._neuro_type == "Meg":
            raw = mne.io.read_raw_fif(raw_file)
        ch_file = self._get_filename("channels", timeline)
        if ch_file.exists():
            channel_df = pd.read_csv(ch_file, sep="\t")
            if self._neuro_type == "Eeg":
                # read_raw_eeglab types all channels "eeg", incl. HEO/VEO/EKG/EMG
                raw.set_channel_types(
                    {
                        name: _EEG_CHTYPES[chtype]
                        for name, chtype in zip(channel_df.name, channel_df.type)
                        if chtype != "EEG"
                    }
                )
            bads = list(channel_df.loc[channel_df.status != "good", "name"])
            raw.info["bads"].extend(bads)  # Sets bad channels, defined by study owner
            if len(bads) > 0:
                logger.warning(
                    f"Bad channels detected: {bads}. Adding to raw.info['bads']."
                )
        if self._neuro_type == "Meg":
            # strip CTF system-specific serial-number suffixes (e.g. MLC11-4504)
            raw.rename_channels(lambda name: name.split("-")[0])
        return raw


class Zhang2025LargeMeg(_Zhang2025Large):
    """Natural Object Dataset-MEG (NOD-MEG): MEG responses to naturalistic ImageNet scenes.

    Participants view ImageNet photographs and press a button to report whether the
    depicted object is animate. The same cohort was also recorded with EEG
    (:class:`Zhang2025LargeEeg`) and fMRI, so NOD spans three modalities over one
    stimulus set.

    Experimental Design:
        - MEG recordings (CTF DSQ3500 275-channel whole-head axial gradiometer, 1200 Hz,
          no online filters)
        - 30 participants
        - 9 participants completed 4 sessions (ses-ImageNet01: 2 runs, ses-ImageNet02: 2,
          ses-ImageNet03: 8, ses-ImageNet04: 8); the other 21 completed ses-ImageNet01 only
          (5 runs)
        - Paradigm: rapid presentation of natural scenes with an animacy judgment
            * 200 trials per run: 800 ms image, then a 700 +/- 200 ms fixation
            * 57,000 unique ImageNet images across the cohort

    Notes:
        - Three channels (MLF55, MRT23, MRT16) were unused due to equipment malfunction.
    """

    _neuro_type: tp.ClassVar[str] = "Meg"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NOD-MEG",)
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005810/versions/2.0.0"
    description: tp.ClassVar[str] = (
        "MEG recordings from 30 participants while viewing naturalistic ImageNet "
        "photographs and judging object animacy."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=285,
        num_subjects=30,
        num_events_in_query=201,
        event_types_in_query={"Image", "Meg"},
        data_shape=(301, 384000),
        frequency=1200.0,
    )


class Zhang2025LargeEeg(_Zhang2025Large):
    """Natural Object Dataset-EEG (NOD-EEG): EEG responses to naturalistic ImageNet scenes.

    Participants view ImageNet photographs and press a button to report whether the
    depicted object is animate. The cohort is the subset of
    :class:`Zhang2025LargeMeg` that also completed the EEG experiment, so NOD spans
    three modalities over one stimulus set.

    Experimental Design:
        - EEG recordings (62-channel plus HEO/VEO EOG, 500 Hz, NeuroScan SynAmps 2,
          extended 10/20 layout, no online filters)
        - 19 participants
        - 9 participants completed 4 sessions (ses-ImageNet01-04) and 10 completed 2
          (ses-ImageNet01-02), 8 runs each
        - Paradigm: rapid presentation of natural scenes with an animacy judgment
            * 125 trials per run (~190 s): 800 ms image, then a 700 +/- 200 ms fixation
            * 56,000 unique ImageNet images across the cohort; mean accuracy 83.7%

    Notes:
        - Participant ids are not contiguous (sub-01..14, 24, 26, 27, 29, 30); the gaps
          are participants who took part in NOD-MEG only.
        - Bad channels flagged by the depositors in `_channels.tsv` (1.34 per run on
          average, RANSAC-detected) are added to `raw.info["bads"]`.
        - No language content by design, so the decodable target is the image itself.
    """

    _neuro_type: tp.ClassVar[str] = "Eeg"
    aliases: tp.ClassVar[tuple[str, ...]] = ("NOD-EEG",)
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005811/versions/1.0.9"
    description: tp.ClassVar[str] = (
        "EEG recordings from 19 participants while viewing naturalistic ImageNet "
        "photographs and judging object animacy."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=448,
        num_subjects=19,
        num_events_in_query=126,
        event_types_in_query={"Eeg", "Image"},
        data_shape=(62, 95357),
        frequency=500.0,
    )
