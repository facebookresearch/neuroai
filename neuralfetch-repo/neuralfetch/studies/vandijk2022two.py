# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralset.events import study


class VanDijk2022Two(study.Study):
    url: tp.ClassVar[str] = "http://www.brainclinics.com/resources"
    """TDBRAIN: clinical resting-state EEG from psychiatric patients.

    A large-scale clinical EEG database of 1,274 psychiatric patients (ages 5-89)
    collected over two decades (2001-2021). Resting-state EEG was recorded in both
    eyes-open and eyes-closed conditions.

    Experimental Design:
        - EEG recordings (26-channel, 500 Hz)
        - 1,274 participants (psychiatric patients), 2,692 timelines
        - Eyes-open and eyes-closed resting-state sessions
        - Paradigm: resting-state EEG

    Download Requirements:
        - Requires login with ORCID and accepting a Data Use Agreement at
          https://brainclinics.com/resources
        - Downloads a password-protected zip file
        - Automated download not yet implemented

    Notes:
        - Population includes various psychiatric diagnoses:
            * Major Depressive Disorder (MDD; N=426)
            * Attention Deficit Hyperactivity Disorder (ADHD; N=271)
            * Subjective Memory Complaint (SMC; N=119)
            * Obsessive-Compulsive Disorder (OCD; N=75)
            * Other diagnoses (N=383)
    """

    aliases: tp.ClassVar[tuple[str, ...]] = (
        "Two Decades Brainclinics Research Archive for Insights in Neurophysiology",
        "TDBRAIN",
    )

    bibtex: tp.ClassVar[str] = """
        @article{vandijk2022two,
            title={The two decades brainclinics research archive for insights in neurophysiology (TDBRAIN) database},
            author={Van Dijk, Hanneke and Van Wingen, Guido and Denys, Damiaan and Olbrich, Sebastian and Van Ruth, Rosalinde and Arns, Martijn},
            journal={Scientific Data},
            volume={9},
            number={1},
            pages={333},
            year={2022},
            publisher={Nature Publishing Group UK London},
            doi={10.1038/s41597-022-01409-z},
            url={https://www.nature.com/articles/s41597-022-01409-z}
        }

        @misc{vandijk2022_data,
            url={http://www.brainclinics.com/resources}
        }
        """
    licence: tp.ClassVar[str] = "Custom"
    description: tp.ClassVar[str] = (
        "Lifespan database (5-89 years) containing raw rs-EEG of a heterogeneous collection of 1,274 psychiatric patients collected between 2001 to 2021."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2692,
        num_subjects=1274,
        num_events_in_query=2,
        event_types_in_query={"Eeg", "EyeState"},
        data_shape=(26, 60003),
        frequency=500.0,
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v1"  # v1: Eeg rows read through _load_eeg (volts)

    def _download(self, overwrite: bool = False) -> None:
        #  Requires login with ORCID and accepting DUA
        #  Downloads a password-protected zip file
        # download_url = "https://brainclinics.com/restricted-2/"
        raise NotImplementedError("Dataset not available to download yet.")

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        folder = self.path / "download" / "derivatives"
        for sub_dir in sorted(folder.iterdir()):
            for sess_dir in sorted(sub_dir.iterdir()):
                for file_path in sorted(sess_dir.rglob("*_eeg.csv")):
                    subject, session, task, _ = file_path.stem.split("_")
                    yield dict(subject=subject, session=session, task=task)

    def _get_eeg_filename(self, timeline: dict[str, tp.Any]) -> Path:
        tl = timeline
        eeg_file = (
            self.path
            / "download"
            / "derivatives"
            / tl["subject"]
            / tl["session"]
            / "eeg"
            / f"{tl['subject']}_{tl['session']}_{tl['task']}_eeg.csv"
        )
        return eeg_file

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        tl = timeline
        pt_info = self._get_participant_info(timeline)
        label = pt_info["label"]
        split = pt_info["split"]
        age = pt_info["age"]
        sex = pt_info["sex"]
        eye_state_dict = {"task-restEO": "open", "task-restEC": "closed"}
        # renamed from _load_raw: neuro caches key on this JSON, not on the version
        info = study.SpecialLoader(method=self._load_eeg, timeline=timeline).to_json()
        return pd.concat(
            [
                pd.DataFrame(
                    [
                        dict(
                            type="Eeg",
                            start=0.0,
                            filepath=info,
                            label=label,
                            split=split,
                            age=age,
                            sex=sex,
                        ),
                    ]
                ),
                pd.DataFrame(
                    [
                        dict(
                            type="EyeState",
                            start=0,
                            state=eye_state_dict[tl["task"]],
                            label=label,
                            split=split,
                            age=age,
                            sex=sex,
                        ),
                    ]
                ),
            ]
        )

    def _get_participant_info(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        tl = timeline
        # load
        file_name = f"{self.path}/download/TDBRAIN_participants_V2.tsv"
        info_df = pd.read_csv(file_name, sep="\t")
        info_df["indication"] = info_df["indication"].replace({"REPLICATION": ""})
        info_df["DISC/REP"] = info_df["DISC/REP"].replace(
            {"REPLICATION": "training", "DISCOVERY": "test"}
        )
        rows = info_df[info_df["participants_ID"] == tl["subject"]]
        # 70 participants get one row per session and their age differs between
        # those rows by up to 14 years, so resolve the session rather than
        # taking the participant's first row.
        if len(rows) > 1:
            by_session = rows[rows["sessID"] == float(str(tl["session"]).split("-")[-1])]
            rows = by_session if not by_session.empty else rows.iloc[:1]
        if rows.empty:
            return dict(label="", split="", age=None, sex="")

        row = rows.iloc[0]
        # age is written with a comma decimal separator ("28,09"); the sex
        # levels are the ones declared in TDBRAIN_participants_V2.json
        age = pd.to_numeric(str(row["age"]).replace(",", "."), errors="coerce")
        return dict(
            label=str(row["indication"]).lower() if pd.notna(row["indication"]) else "",
            split=str(row["DISC/REP"]).lower() if pd.notna(row["DISC/REP"]) else "",
            age=None if pd.isna(age) else float(age),
            sex={0.0: "female", 1.0: "male"}.get(row["gender"], ""),
        )

    def _load_eeg(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        # 26 channels, 10–10 electrode international system
        raw = pd.read_csv(self._get_eeg_filename(timeline))
        ch_names = list(raw.columns)
        s_freq = 500.0
        info = mne.create_info(ch_names=ch_names, sfreq=s_freq)
        eeg = mne.io.RawArray(raw.to_numpy().T * 1e-6, info)  # microvolts to volts
        return self._fix_ch_info(eeg)

    @staticmethod
    def _fix_ch_info(eeg: mne.io.RawArray) -> mne.io.RawArray:
        # Standard channels in 10-5 montage
        montage = mne.channels.make_standard_montage("standard_1005")

        ch_types = {}
        eyetrack_channels = ["HNHR", "HPHL", "VNVB", "VPVA", "OrbOcc"]
        for name in eeg.ch_names:
            if name == "Erbs":  # cervical bone
                ch_type = "ecg"
            elif name == "Mass":  # right masseter muscle
                ch_type = "emg"
            elif name in montage.ch_names:
                ch_type = "eeg"
            elif name in eyetrack_channels:
                # Dropped
                continue
            else:
                ch_type = "misc"
            ch_types[name] = ch_type

        eeg = eeg.drop_channels(eyetrack_channels)
        eeg = eeg.set_channel_types(ch_types)
        eeg = eeg.set_montage(montage, on_missing="ignore")

        return eeg
