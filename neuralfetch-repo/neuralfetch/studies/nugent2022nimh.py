# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import typing as tp

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset import utils as nutils
from neuralset.events import study


class _Nugent2022NimhBase(BidsMeg):
    """NIMH Healthy Research Volunteer dataset (ds005752): CTF MEG of one task.

    Healthy adult volunteers characterized with clinical, psychometric and
    cognitive assessments, MRI and a fixed MEG battery recorded in a single
    session. Each subclass exposes one task of the battery, one timeline per
    (participant, run).

    Experimental Design:
        - MEG recordings (CTF-275, 272 axial gradiometers + 28 references,
          1200 Hz, 60 Hz power line)
        - 123 participants with MEG (20-64 years; 76 female, 44 male, 3 n/a)
        - 1 session; every task recorded once (two rest runs for 2 participants)
        - Paradigm: rest, auditory oddball, visual go/no-go, air-puff
          somatosensory oddball, Hariri faces/shapes matching, Sternberg
          working memory, movie watching (``Nugent2022NimhBattery`` only),
          plus artifact and empty-room scans (not exposed here)

    Data Format:
        - CTF ``.ds`` filesets; ``_events.tsv`` carry the CTF marker names as
          ``trial_type`` (the ``value`` column is a per-file index of the
          names present, so it is not used as a code)

    Notes:
        - ~45% of the recordings have an all-zero ``SCLK01`` system clock, on
          which ``read_raw_ctf`` finds no valid sample; it is ignored on read.
        - ``read_raw_bids`` is not used: every ``_channels.tsv`` lists an
          extra ``trigger`` channel absent from the ``.ds``.
        - 270-272 of the 272 axial gradiometers are present per recording.
        - ``age`` (years, "90+" read as 90) and ``sex`` come from
          ``participants.tsv`` and are the values at the baseline online
          screening, not at the MEG visit.
        - Stimulus onsets are the dataset's corrected markers (e.g. oddball
          tones +48 ms, air puffs +45 ms after the parallel-port trigger);
          the raw trigger markers (``tone1``, ``static``, ...) become
          ``Event``.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("NIMH-RV",)
    bibtex: tp.ClassVar[str] = """
    @article{nugent2022nimh,
        title={The NIMH intramural healthy volunteer dataset: A comprehensive MEG, MRI, and behavioral resource},
        author={Nugent, Allison C. and Thomas, Adam G. and Mahoney, Margaret and Gibbons, Alison and Smith, Jarrod T. and Charles, Antoinette J. and Shaw, Jacob S. and Stout, Jeffrey D. and Namyst, Anna M. and Basavaraj, Arshitha and Earl, Eric and Riddle, Travis and Snow, Joseph and Japee, Shruti and Pavletic, Adriana J. and Sinclair, Stephen and Roopchansingh, Vinai and Bandettini, Peter A. and Chung, Joyce},
        journal={Scientific Data},
        volume={9},
        pages={518},
        year={2022},
        doi={10.1038/s41597-022-01623-9},
        url={https://doi.org/10.1038/s41597-022-01623-9}
    }
    @misc{nugent2025data,
        author={Nugent, Allison C. and Thomas, Adam G. and Mahoney, Margaret and Gibbons, Alison and Smith, Jarrod and Charles, Antoinette and Shaw, Jacob S. and Stout, Jeffrey D. and Namyst, Anna M. and Basavaraj, Arshitha and Earl, Eric and Moraczewski, Dustin and Guinee, Emily and Liu, Michael and Riddle, Travis and Snow, Joseph and Japee, Shruti and Andrews, Morgan and Pavletic, Adriana and Sinclair, Stephen and Roopchansingh, Vinai and Bandettini, Peter A. and Chung, Joyce},
        title={The NIMH Healthy Research Volunteer Dataset},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds005752},
        url={https://openneuro.org/datasets/ds005752}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005752"
    licence: tp.ClassVar[str] = "CC0-1.0"

    _TASK: tp.ClassVar[str]  # BIDS task label
    _TASKS: tp.ClassVar[tuple[str, ...]] = ()  # several BIDS task labels, else _TASK
    _STIMULI: tp.ClassVar[tuple[str, ...]] = ()  # trial_types emitted as Stimulus
    _ACTIONS: tp.ClassVar[tuple[str, ...]] = ()  # participant responses
    _MARKERS: tp.ClassVar[tuple[str, ...]] = ()  # raw triggers and outcome flags

    # (participant, task): truncated .meg4, missing or task-less _events.tsv
    _SKIP: tp.ClassVar[frozenset[tuple[str, str]]] = frozenset(
        {
            ("ON98826", "rest"),
            ("ON97451", "oddball"),
            ("ON97451", "gonogo"),
            ("ON97451", "airpuff"),
            ("ON97451", "haririhammer"),
            ("ON09766", "gonogo"),
            ("ON25939", "airpuff"),
            ("ON48925", "sternberg"),
            ("ON87655", "sternberg"),
            ("ON97451", "sternberg"),
        }
    )

    def _download(self, overwrite: bool = False) -> None:
        # S3 rather than download.Openneuro: resumes per file, and the
        # full deposit (MRI, other MEG tasks) is ~715 GB
        top = ["dataset_description.json", "participants.tsv", "participants.json"]
        download.S3(
            study="ds005752",
            bucket="openneuro.org",
            prefix="ds005752/",
            dset_dir=self.path,
            include=[
                *top,
                "README",
                *(f"sub-*/ses-*/meg/*_task-{t}_*" for t in self._tasks),
            ],
            nworkers=16,
        ).download(overwrite=overwrite)

    @property
    def _tasks(self) -> tuple[str, ...]:
        return self._TASKS or (self._TASK,)

    @functools.cached_property
    def _participants(self) -> dict[str, dict[str, tp.Any]]:
        df = pd.read_csv(self._bids_root() / "participants.tsv", sep="\t", dtype=str)
        age = pd.to_numeric(df["age"].str.rstrip("+"), errors="raise")
        return {
            pid.removeprefix("sub-"): dict(age=a, sex=s, handedness=h)
            for pid, a, s, h in zip(
                df["participant_id"], age, df["sex"], df["handedness"]
            )
        }

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            if tl["task"] not in self._tasks or (tl["subject"], tl["task"]) in self._SKIP:
                continue
            yield tl

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self._get_bids_path(timeline).fpath
        with nutils.ignore_all():
            raw = mne.io.read_raw_ctf(
                fpath, system_clock="ignore", clean_names=True, verbose="ERROR"
            )
        raw.info["line_freq"] = 60.0
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        assert fpath.exists(), f"missing recording {fpath}"
        # on the device row, not the timeline dict: Study._load_one stringifies those
        device = dict(
            type="Meg",
            start=0.0,
            filepath=self._device_filepath(timeline, fpath),
            **self._participants[timeline["subject"]],
        )
        if not (self._STIMULI or self._ACTIONS or self._MARKERS):  # rest, battery
            return pd.DataFrame([device])
        events_tsv = self._find_events_tsv(fpath)
        assert events_tsv is not None, f"no _events.tsv for {fpath}"
        df = pd.read_csv(events_tsv, sep="\t")
        unknown = set(df["trial_type"]) - {*self._STIMULI, *self._ACTIONS, *self._MARKERS}
        assert not unknown, f"unmapped trial_type {unknown} in {events_tsv}"
        df = df.rename(columns={"onset": "start", "trial_type": "description"})
        df["type"] = "Event"
        df.loc[df["description"].isin(self._STIMULI), "type"] = "Stimulus"
        df.loc[df["description"].isin(self._ACTIONS), "type"] = "Action"
        df = df.drop(columns=["value", "sample"])
        return pd.concat([pd.DataFrame([device]), df], ignore_index=True)


class Nugent2022NimhRest(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: 6 min eyes-closed resting state."""

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 122 healthy adults during 6 min of "
        "eyes-closed rest, with age and sex."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=124,
        num_subjects=122,
        num_events_in_query=1,
        event_types_in_query={"Meg"},
        data_shape=(300, 432000),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "rest"


class Nugent2022NimhOddball(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: three-stimulus auditory oddball.

    Notes:
        - Low tone (``standard``, 210 per run), high tone (``target``, 45;
          button press) and white-noise burst (``distractor``, 45).
        - ``standard`` / ``target`` are only marked on correctly handled
          tones (``target`` count = ``resp_correct`` count), so 6 runs keep
          fewer than 40 of them (2 keep none); ``tone1`` / ``tone2`` /
          ``static`` mark every tone, at the trigger.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 111 healthy adults in an auditory "
        "oddball (standard / target / distractor)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=111,
        num_subjects=111,
        num_events_in_query=1246,
        event_types_in_query={"Action", "Event", "Meg", "Stimulus"},
        data_shape=(300, 408000),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "oddball"
    _STIMULI: tp.ClassVar[tuple[str, ...]] = ("standard", "target", "distractor")
    _ACTIONS: tp.ClassVar[tuple[str, ...]] = ("response", "resp_correct", "response_hit")
    _MARKERS: tp.ClassVar[tuple[str, ...]] = (
        "tone1",
        "tone2",
        "static",
        "tonestim",
        "beep",
        "noise",
        "response_miss",
    )


class Nugent2022NimhGonogo(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: visual go/no-go.

    Notes:
        - Shapes without (``go``, ~190 per run) or with an X (``nogo``,
          ~100); respond to go only. Outcome flags at stimulus onset
          (``response_correct_rejection``, ``response_miss``) become ``Event``.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 111 healthy adults in a visual go/no-go task."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=111,
        num_subjects=111,
        num_events_in_query=791,
        event_types_in_query={"Action", "Event", "Meg", "Stimulus"},
        data_shape=(300, 421800),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "gonogo"
    _STIMULI: tp.ClassVar[tuple[str, ...]] = ("go", "nogo")
    _ACTIONS: tp.ClassVar[tuple[str, ...]] = (
        "response",
        "response_hit",
        "response_false_alarm",
    )
    _MARKERS: tp.ClassVar[tuple[str, ...]] = (
        "response_correct_rejection",
        "response_miss",
        "trigger",
    )


class Nugent2022NimhAirpuff(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: air-puff somatosensory oddball.

    Notes:
        - Puffs to the right index finger every 0.5 s (``stim``, 425 per
          run) with omitted puffs (``missingstim``, 75); no response.
        - The 4 ``task-airpuffAltVer`` recordings are not included.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 114 healthy adults receiving finger air "
        "puffs with occasional omissions."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=114,
        num_subjects=114,
        num_events_in_query=501,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(300, 301200),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "airpuff"
    _STIMULI: tp.ClassVar[tuple[str, ...]] = ("stim", "missingstim")


class Nugent2022NimhHariri(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: Hariri faces/shapes matching.

    Notes:
        - Each trial shows a cue (``encode_face`` 90 / ``encode_shape`` 60
          per run), then 1.5 s later a probe pair (``probe_*``) to match by
          emotion or shape with a left/right button press.
        - A face cue also carries ``encode_<female|male>`` and
          ``encode_<happy|sad>`` at the same onset, and a face probe
          ``probe_match_<happy|sad>``, so face onsets hold 3 (cue) or 2
          (probe) ``Stimulus`` rows.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 115 healthy adults matching emotional "
        "faces or shapes (Hariri task)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=115,
        num_subjects=115,
        num_events_in_query=871,
        event_types_in_query={"Action", "Meg", "Stimulus"},
        data_shape=(300, 750000),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "haririhammer"
    _STIMULI: tp.ClassVar[tuple[str, ...]] = (
        "encode_face",
        "encode_shape",
        "encode_female",
        "encode_male",
        "encode_happy",
        "encode_sad",
        "probe_face",
        "probe_shape",
        "probe_match_happy",
        "probe_match_sad",
    )
    _ACTIONS: tp.ClassVar[tuple[str, ...]] = ("response_hit", "response_l", "response_r")
    _MARKERS: tp.ClassVar[tuple[str, ...]] = ("response_miss",)


class Nugent2022NimhSternberg(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: Sternberg working memory.

    Notes:
        - Each trial shows 4 (``encode4``) or 6 (``encode6``) letters for 2 s,
          then a 3 s blank retention, then a probe letter (``probe4`` /
          ``probe6``, with ``probe_in_set`` or ``probe_not_in_set`` at the
          same onset) answered with a left (in set) or right button press.
        - 8 blocks of 10 trials alternating set sizes 4 and 6, always
          starting with 4: the same order in every run (40 trials of each).
        - Outcome flags at the press (``response_hit``,
          ``response_correct_rejection``, ``response_false_alarm``) are
          ``Action``, as the side (``response_l``, ``response_r``);
          ``response_miss`` (no press) becomes ``Event``.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 113 healthy adults holding 4 or 6 "
        "letters in memory (Sternberg task)."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=113,
        num_subjects=113,
        num_events_in_query=399,
        event_types_in_query={"Action", "Event", "Meg", "Stimulus"},
        data_shape=(300, 724800),
        frequency=1200.0,
    )
    _TASK: tp.ClassVar[str] = "sternberg"
    _STIMULI: tp.ClassVar[tuple[str, ...]] = (
        "encode4",
        "encode6",
        "probe4",
        "probe6",
        "probe_in_set",
        "probe_not_in_set",
    )
    _ACTIONS: tp.ClassVar[tuple[str, ...]] = (
        "response_hit",
        "response_correct_rejection",
        "response_false_alarm",
        "response_l",
        "response_r",
    )
    _MARKERS: tp.ClassVar[tuple[str, ...]] = ("response_miss",)


class Nugent2022NimhBattery(_Nugent2022NimhBase):
    """NIMH Healthy Research Volunteer dataset: the recordings of six tasks of the
    battery, one timeline per (participant, task run), labeled by ``task``.

    Notes:
        - Tasks: eyes-closed rest, auditory oddball, visual go/no-go, air-puff,
          Sternberg and movie watching; the Hariri runs are left out.
        - Events: the recording alone (as ``Nugent2022NimhRest``); the task
          classes above carry each task's stimuli and responses.
        - The skipped runs of the task classes are skipped here too.
    """

    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 123 healthy adults in six tasks: rest, "
        "auditory oddball, go/no-go, air puffs, Sternberg and a movie."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=683,
        num_subjects=123,
        num_events_in_query=1,
        event_types_in_query={"Meg"},
        data_shape=(300, 301200),
        frequency=1200.0,
    )
    _TASKS: tp.ClassVar[tuple[str, ...]] = (
        "rest",
        "oddball",
        "gonogo",
        "airpuff",
        "sternberg",
        "movie",
    )
