# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import mne_bids
import pandas as pd

from neuralfetch import download
from neuralset import utils as nutils
from neuralset.events import study

_EYE_STATES: dict[str, str] = {"EyesClosed": "closed", "EyesOpen": "open"}


class Getzmann2024Resting(study.Study):
    """Dortmund Vital Study (DVS) resting state: EEG with eyes closed and open,
    before and after a cognitive test battery, across the adult lifespan.

    Healthy adults aged 20-70 years were recorded at baseline (2016-2023) and,
    for a third of them, again at a follow-up about 5 years later (2021-2024).
    Each session holds four 3-min resting recordings: eyes closed then eyes
    open, before and again after a ~2-h block of five cognitive EEG tasks.

    Experimental Design:
        - EEG recordings (64-channel, 1000 Hz, BrainVision BrainAmp DC; FCz
          online reference, not stored; 250 Hz online low-pass, no high-pass)
        - 608 participants (age 20-70, mean 44.1; 376 female); 208 with a
          second session
        - 3,264 recordings, four per session: ``task`` EyesClosed / EyesOpen x
          ``acquisition`` pre / post (before / after the battery), ~3 min
          (181-294 s in the 28 recordings checked)
        - Paradigm: resting state; eyes closed always precedes eyes open

    Notes:
        - ``age`` is the participant's age at session 1 on every recording; no
          session-2 age ships. ``recording_year`` gives each session's year.
        - ``late_triggers`` is the participants.tsv per-session count of "late
          triggers", recordings the authors call "probably not continuous"
          (91 participants in session 1, 10 in session 2). In ``_events.tsv``
          they appear as extra ``boundary`` rows (new segments) or as runs of
          ``S127``... codes every ~200 ms; ``n_markers`` counts them per
          recording. No other markers ship, and none become events. sub-005
          ses-2 EyesClosed pre (``n_markers`` 5) lacks the eyes-closed alpha
          increase the other recordings checked show.
        - ``_events.tsv`` onsets are in milliseconds.
        - The README says to ignore the EDF physical min/max, which vary by
          file; read with them, signals are in volts (~9 uV 1-40 Hz median
          std, ~10 Hz eyes-closed alpha). The last EDF record is padded with
          the negative rail value (final ~40-160 ms).
        - Each EDF also carries a ``Status`` trigger channel. No
          ``electrodes.tsv`` ships; ``_load_raw`` applies the ``standard_1005``
          template, which matches every EEG label.
        - Handedness (Edinburgh inventory) is missing for two participants.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("Dortmund Vital Study resting-state EEG",)
    bibtex: tp.ClassVar[str] = """
    @article{getzmann2024resting,
        title={Resting-state EEG data before and after cognitive activity across the adult lifespan and a 5-year follow-up},
        author={Getzmann, Stephan and Gajewski, Patrick D. and Schneider, Daniel and Wascher, Edmund},
        journal={Scientific Data},
        volume={11},
        number={1},
        pages={988},
        year={2024},
        doi={10.1038/s41597-024-03797-w},
        url={https://www.nature.com/articles/s41597-024-03797-w}
    }

    @misc{getzmann2024data,
        author={Wascher, Edmund and Schneider, Daniel and Gajewski, Patrick D. and Getzmann, Stephan},
        title={Resting-state EEG data before and after cognitive activity across the adult lifespan and a 5-year follow-up},
        year={2024},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds005385.v1.0.3},
        url={https://openneuro.org/datasets/ds005385/versions/1.0.3}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005385"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "Resting-state EEG (eyes closed / open, before and after a 2-h cognitive "
        "battery) from 608 adults aged 20-70, 208 with a 5-year follow-up."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=3264,
        num_subjects=608,
        num_events_in_query=2,
        event_types_in_query={"Eeg", "EyeState"},
        data_shape=(64, 193000),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Openneuro(study="ds005385", dset_dir=self.path, nworkers=20).download(
            overwrite=overwrite
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for bp in mne_bids.find_matching_paths(
            root=self.path / "download",
            datatypes="eeg",
            suffixes="eeg",
            extensions=".edf",
            ignore_json=True,
            ignore_nosub=True,
        ):
            yield {
                "subject": str(bp.subject),
                "session": bp.session,
                "task": bp.task,
                "run": bp.run,
                "acquisition": bp.acquisition,
                "file_split": bp.split,  # "split" is the train/test split
                "extension": bp.extension,
            }

    def _bids_path(self, timeline: dict[str, tp.Any]) -> mne_bids.BIDSPath:
        return mne_bids.BIDSPath(
            subject=timeline["subject"],
            session=timeline["session"],
            task=timeline["task"],
            run=timeline["run"],
            acquisition=timeline["acquisition"],
            split=timeline["file_split"],
            root=self.path / "download",
            datatype="eeg",
            suffix="eeg",
            extension=timeline["extension"],
            check=False,
        )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        with nutils.ignore_all():
            raw = mne_bids.read_raw_bids(self._bids_path(timeline), verbose="ERROR")
        raw.set_montage("standard_1005")
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One Eeg row carrying the participant fields, plus one EyeState row.

        Field provenance:
            Eeg.start              # constant: 0.0
            Eeg.filepath           # SpecialLoader -> _load_raw (read_raw_bids + standard_1005)
            Eeg.duration|frequency # autoload: neuralset reads the EDF (skill 05 rule 9)
            Eeg.age                # file: participants.tsv `age` (years, at session 1)
            Eeg.sex                # file: participants.tsv `sex` (F / M)
            Eeg.handedness         # file: participants.tsv `handedness` (left / right / NaN)
            Eeg.recording_year     # file: sub-<id>_sessions.tsv `recording_year`
            Eeg.late_triggers      # file: participants.tsv `late_ses<session>`
            Eeg.n_markers          # file: _events.tsv rows after the leading `boundary`
            EyeState.start         # constant: 0.0 (one state per recording)
            EyeState.state         # file: BIDS `task` entity via _EYE_STATES
            subject/session/task/acquisition  # auto-added by neuralset from the timeline
        """
        tl = timeline
        root = self.path / "download"
        sub = f"sub-{tl['subject']}"
        participants = pd.read_csv(root / "participants.tsv", sep="\t")
        participant = participants[participants["participant_id"] == sub].iloc[0]
        sessions = pd.read_csv(root / sub / f"{sub}_sessions.tsv", sep="\t")
        years = dict(zip(sessions["session_id"], sessions["recording_year"]))
        bp = self._bids_path(tl)
        markers = pd.read_csv(
            bp.copy().update(suffix="events", extension=".tsv").fpath, sep="\t"
        )
        if markers["type"].iloc[0] != "boundary":
            raise ValueError(f"{bp.basename}: _events.tsv has no leading boundary")
        eeg = dict(
            type="Eeg",
            start=0.0,
            filepath=study.SpecialLoader(method=self._load_raw, timeline=tl).to_json(),
            age=int(participant["age"]),
            sex=participant["sex"],
            handedness=participant["handedness"],
            recording_year=int(years[f"ses-{tl['session']}"]),
            late_triggers=int(participant[f"late_ses{tl['session']}"]),
            n_markers=len(markers) - 1,
        )
        eye_state = dict(type="EyeState", start=0.0, state=_EYE_STATES[tl["task"]])
        return pd.DataFrame([eeg, eye_state])
