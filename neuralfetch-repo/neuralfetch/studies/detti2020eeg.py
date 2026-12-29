# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from datetime import datetime

import mne
import pandas as pd

from neuralfetch import download
from neuralset.events import study


class Detti2020Eeg(study.Study):
    """Siena Scalp EEG Database (Siena-Scalp-EEG): EEG responses to epileptic seizure events.

    Scalp EEG recordings from 14 participants with epilepsy, acquired at the Unit of
    Neurology and Neurophysiology of the University of Siena. The dataset includes
    seizure annotations classified according to International League Against Epilepsy
    (ILAE) criteria, designed for seizure prediction and EEG synchronization analysis.

    Experimental Design:
        - EEG recordings (29 or 31 EEG channels plus auxiliary channels, 512 Hz)
        - 14 participants with epilepsy
        - 41 recordings across participants (variable runs per participant)
        - Paradigm: clinical seizure monitoring

    Notes:
        - Seizure onset and offset times are annotated per recording.
    """

    url: tp.ClassVar[str] = "https://physionet.org/content/siena-scalp-eeg/1.0.0/"

    aliases: tp.ClassVar[tuple[str, ...]] = (
        "Siena Scalp EEG Database",
        "Siena-Scalp-EEG",
    )

    licence: tp.ClassVar[str] = "CC-BY-4.0"
    bibtex: tp.ClassVar[str] = """
    @article{detti2020eeg,
        title={{{EEG Synchronization Analysis}} for {{Seizure Prediction}}: {{A Study}} on {{Data}} of {{Noninvasive Recordings}}},
        shorttitle={{{EEG Synchronization Analysis}} for {{Seizure Prediction}}},
        author={Detti, Paolo and Vatti, Giampaolo and {Zabalo Manrique de Lara}, Garazi},
        year=2020,
        month=jul,
        journal={Processes},
        volume={8},
        number={7},
        pages={846},
        publisher={Multidisciplinary Digital Publishing Institute},
        issn={2227-9717},
        doi={10.3390/pr8070846},
        copyright={http://creativecommons.org/licenses/by/3.0/},
        langid={english}
    }

    @misc{detti2020siena,
        title={Siena {{Scalp EEG Database}}},
        author={Detti, Paolo},
        year=2020,
        month=aug,
        publisher={PhysioNet},
        doi={10.13026/5D4A-J060},
        url={https://physionet.org/content/siena-scalp-eeg/1.0.0/}
    }
    """
    description: tp.ClassVar[str] = (
        "EEG recordings from 14 participants with epilepsy, with seizures classified "
        "by an expert clinician according to the International League Against "
        "Epilepsy criteria."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=41,
        num_subjects=14,
        num_events_in_query=2,
        event_types_in_query={"Eeg", "Seizure"},
        data_shape=(29, 1344000),
        frequency=512,
    )
    _SUBJECT_RUNS: tp.ClassVar[dict[str, list[str]]] = {
        "PN00": list(map(str, range(1, 5 + 1))),
        "PN01": list(map(str, range(1, 1 + 1))),
        "PN03": list(map(str, range(1, 2 + 1))),
        "PN05": ["2", "3", "4"],
        "PN06": list(map(str, range(1, 5 + 1))),
        "PN07": list(map(str, range(1, 1 + 1))),
        "PN09": list(map(str, range(1, 3 + 1))),
        "PN10": ["10", "1", "2", "3", "4.5.6", "7.8.9"],
        "PN11": list(map(str, range(1, 1 + 1))),
        "PN12": ["1.2", "3", "4"],
        "PN13": list(map(str, range(1, 3 + 1))),
        "PN14": list(map(str, range(1, 4 + 1))),
        "PN16": list(map(str, range(1, 2 + 1))),
        "PN17": list(map(str, range(1, 2 + 1))),
    }

    def _download(self, overwrite: bool = False) -> None:
        self.path.mkdir(exist_ok=True, parents=True)
        physionet = download.Physionet(
            study="siena-scalp-eeg",
            dset_dir=self.path,
            bucket="physionet-open",
            version="1.0.0",
        )
        if physionet.get_success_file().exists() and not overwrite:
            return
        physionet.download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for sub_id, run_ids in self._SUBJECT_RUNS.items():
            for run_id in run_ids:
                yield dict(subject=sub_id, run=run_id)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        raw = self._load_raw(timeline)
        raw_start_time = raw.info["meas_date"].replace(tzinfo=None)
        date = raw_start_time.date()

        tl = timeline
        sub_dir = self.path / "download" / tl["subject"]
        fname_events = sub_dir / f"Seizures-list-{tl['subject']}.txt"
        # Info before index 1 is channel-related
        events_text = fname_events.read_text("utf8").split("Seizure n")[1:]

        seizures = []
        mapping = {}
        if tl["subject"] == "PN01":
            mapping["sz_st_key"] = "Start time"
            mapping["sz_et_key"] = "End time"
        else:
            mapping["sz_st_key"] = "Seizure start time"
            mapping["sz_et_key"] = "Seizure end time"
        for seizure_text in events_text:
            # Index 0 contains the rest of the string info for the seizure
            seizure_lines = seizure_text.strip().split("\n")[1:]
            seizure = {}
            for line in seizure_lines:
                key = line.split(":")[0]
                # there's a case where the time includes : instead of .
                val = ".".join(line.split(":")[1:])
                # some lines have additional information, removing from parsing
                # one file has an errant whitespace in the time field
                if tl["subject"] == "PN10" and key == "Registration start time":
                    val = "".join(val.split()[:2])
                else:
                    val = val.split()[0]
                seizure[key] = val
            if tl["subject"] == "PN00" and seizure["Seizure end time"] == "19.29.29":
                seizure["Seizure end time"] = "18.29.29"  # typo: recording ends 18.57.13
            # source typos: "PNO6-1.edf", "PN11-.edf", PN01 has no per-seizure name
            filename = seizure.get("File name", f"{tl['subject']}.edf").replace("O", "0")
            expected = f"{tl['subject']}-{tl['run']}.edf"
            single_run = len(self._SUBJECT_RUNS[tl["subject"]]) == 1
            if filename == expected or (
                single_run and filename.startswith(tl["subject"])
            ):
                format_string = "%H.%M.%S"
                sz_info = {}
                for key, val in seizure.items():
                    if key.find("time") != -1:
                        sz_info[key] = datetime.combine(
                            date, datetime.strptime(val.strip(), format_string).time()
                        )

                seizure_info = {
                    "start": (sz_info[mapping["sz_st_key"]] - raw_start_time).seconds,
                    "duration": (
                        sz_info[mapping["sz_et_key"]] - sz_info[mapping["sz_st_key"]]
                    ).seconds,
                }
                seizures.append(seizure_info)

        seizures_df = pd.DataFrame(seizures)
        seizures_df["type"] = "Seizure"
        seizures_df["state"] = "seiz"

        info = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        eeg = dict(type="Eeg", filepath=info, start=0)
        events = pd.concat([pd.DataFrame([eeg]), seizures_df], ignore_index=True)

        return events

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.Raw:
        tl = timeline
        sub_dir = self.path / "download" / tl["subject"]
        fname_eeg = sub_dir / f"{tl['subject']}-{tl['run']}.edf"

        raw = mne.io.read_raw_edf(fname_eeg)
        # EKG, SPO2, HR, PLET and unlabeled aux channels would otherwise default to eeg
        raw.set_channel_types(
            {ch: "misc" for ch in raw.ch_names if not ch.startswith("EEG ")}
        )
        raw.rename_channels(lambda name: name.split()[-1])
        raw.set_montage("standard_1005", match_case=False, on_missing="ignore")

        return raw
