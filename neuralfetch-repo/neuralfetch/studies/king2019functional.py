# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import json
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsFmri
from neuralset import utils
from neuralset.events import study

# ds002105 1.1.0 events.tsv labels; n-back +/- denotes possCorr target presence
_STIMULUS_CODES: dict[int, str] = {
    -100: "Instruct",
    1: "AnimatedMovie",
    2: "BiologicalMotion",
    3: "DigitJudgement",
    4: "FingerSeq",
    5: "FingerSimple",
    6: "Go",
    7: "HappyFaces",
    8: "IntervalTiming",
    9: "LandscapeMovie",
    10: "Math",
    11: "MentalRotEasy",
    12: "MentalRotHard",
    13: "MentalRotMed",
    14: "MotorImagery",
    15: "NatureMovie",
    16: "NoGo",
    17: "Object2Back-",
    18: "Object2Back+",
    19: "Objects",
    20: "PermutedRules",
    21: "PleasantScenes",
    22: "PredictScram",
    23: "PredictViol",
    24: "Prediction",
    25: "RespAltEasy",
    26: "RespAltHard",
    27: "RespAltMed",
    28: "Rest",
    29: "SadFaces",
    30: "ScrambledMotion",
    31: "SpatialImagery",
    32: "SpatialMapEasy",
    33: "SpatialMapHard",
    34: "SpatialMapMed",
    35: "StroopCon",
    36: "StroopIncon",
    37: "TheoryOfMind",
    38: "UnpleasantScenes",
    39: "VerbGen",
    40: "Verbal2Back-",
    41: "Verbal2Back+",
    42: "VideoActions",
    43: "VideoKnots",
    44: "VisualSearchEasy",
    45: "VisualSearchHard",
    46: "VisualSearchMed",
    47: "WordRead",
}

# task_description.tsv row identifiers; shared set-B taskName values add "2"
_TASK_ROWS = {
    "checkerBoard": 0,
    "motorImagery": 1,
    "stroop": 2,
    "nBack": 3,
    "intervalTiming": 4,
    "arithmetic": 5,
    "affective": 6,
    "emotional": 7,
    "GoNoGo": 8,
    "ToM": 9,
    "rest": 10,
    "nBackPic": 11,
    "verbGeneration": 12,
    "spatialNavigation": 13,
    "motorSequence": 14,
    "actionObservation": 15,
    "visualSearch": 16,
    "spatialMap": 17,
    "mentalRotation": 18,
    "emotionProcess": 19,
    "CPRO": 20,
    "prediction": 21,
    "respAlt": 22,
    "natureMovie": 23,
    "romanceMovie": 24,
    "landscapeMovie": 25,
}


class King2019Functional(download.OpenneuroMixin, BidsFmri):
    """Multi-Domain Task Battery (MDTB): fMRI responses to diverse tasks.

    Whole-brain recordings from healthy, right-handed adults span motor,
    cognitive, affective, and social domains. Two task sets share eight tasks
    and provide a common within-run baseline for cerebellar functional mapping.

    Experimental Design:
        - 3T Siemens Prisma multiband EPI; TR = 1 s, echo time = 30 ms
        - 24 participants; four task sessions (a1/a2/b1/b2), eight runs each;
          sub-20 is left out (``EXCLUDED_SUBJECTS``): 8 of its runs are sub-06's
          (identical files), one person under two IDs
        - Each run: 17 blocks, 5 s instructions then 30 s task performance
        - 26 unique tasks; paper models 47 conditions (29 A + 32 B - 14 shared)
        - English reading tasks; visual, auditory, and imagined-action paradigms

    Data Format:
        - OpenNeuro ds002105 snapshot 1.1.0; raw BIDS NIfTI and event TSVs
        - 736 task runs; 35 task-free runs in 17 participants (sub-12 has three)
        - Each acquisition retains its own timeline and sidecar TR; the raw BOLD
          stays ``space="custom"``.
        - fMRIPrep 24.1.1 outputs in ``download/derivatives`` (MNI152NLin6Asym and
          MNI152NLin2009cAsym res-2, fsLR 91k CIFTI, fsaverage, fsaverage5): one
          extra ``Fmri`` event per space for every acquisition, found by
          derivative discovery.

    Notes:
        - Stimulus spans retain TSV onset/duration, including ITIs. trial_duration
          preserves trialDur; CPRO has four overlapping 30 s TSV spans per block.
        - 45 task trial_type labels become 47 target-presence conditions by
          splitting both n-back tasks on possCorr. This is not a 0-back task:
          the supplement's table says 0-back, but experiment code runs 2-back.
          The published GLM splits A n-back by actual respMade and B by planned
          condition; both source fields remain available, distinct from targets.
        - Instructions have code -100 and inherit the following block/task_name.
          Rest blocks are labeled; task-free acquisitions remain Fmri-only.
        - response_time and source_condition retain source strings, avoiding
          per-file numeric/text dtype drift when combining the full cohort.
        - Stimulus content and per-word text are absent from this snapshot and
          the paper's MDTB-Cerebellum code repository. Knot filenames in condition
          are identifiers, not shipped video files; no media/text events are made.
        - License metadata says CC0; README says PDDL v1.0. No resolution inferred.
        - Snapshot 1.1.0 corrects a2 ordering for sub-18/sub-21; no second reordering.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("MDTB",)
    bibtex: tp.ClassVar[str] = """
    @article{king2019functional,
        title={Functional boundaries in the human cerebellum revealed by a multi-domain task battery},
        author={King, Maedbh and Hernandez-Castillo, Carlos R. and Poldrack, Russell A. and Ivry, Richard B. and Diedrichsen, Jörn},
        journal={Nature Neuroscience},
        volume={22},
        number={8},
        pages={1371--1378},
        year={2019},
        doi={10.1038/s41593-019-0436-x},
        url={https://www.nature.com/articles/s41593-019-0436-x}
    }
    @misc{king2020data,
        title={Multi-Domain Task Battery (MDTB), version 1.1.0},
        author={King, Maedbh and Hernandez-Castillo, Carlos and Poldrack, Russell A. and Walters, Jonathon and Ivry, Richard B. and Diedrichsen, Jörn},
        year={2020},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds002105.v1.1.0},
        url={https://openneuro.org/datasets/ds002105/versions/1.1.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds002105/versions/1.1.0"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "3T fMRI recordings from 24 participants performing a multi-domain task battery"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("openneuro-py>=2026.9.1",)
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=771,
        num_subjects=23,
        num_events_in_query=213,
        event_types_in_query={"Fmri", "Stimulus"},
        data_shape=(84, 84, 48, 601),
        frequency=1.0,
        fmri_spaces={
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "custom",
            "fsLR",
            "fsaverage",
            "fsaverage5",
        },
    )

    #: Subject IDs left out (see the docstring)
    EXCLUDED_SUBJECTS: tp.ClassVar[frozenset[str]] = frozenset({"20"})
    dataset_name: tp.ClassVar[str] = "ds002105"
    dataset_tag: tp.ClassVar[str | None] = "1.1.0"

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # + the fMRIPrep tree's events; v2: EXCLUDED_SUBJECTS left out
        self.version = "v2"

    def _download(self, overwrite: bool = False) -> None:
        """Verify and repair the full pinned snapshot for either overwrite value.

        Existing valid files are reused, not forcibly retransmitted. ``overwrite``
        is required by Study; its forced re-verification is also the default here.
        """
        import openneuro  # optional download dependency

        out = self.path / "download"
        if (out / "dataset_description.json").exists():
            self._bids_root()
        openneuro.download(
            dataset=self.dataset_name,
            tag=self.dataset_tag,
            target_dir=out,
            source="openneuro",
            verify_hash=True,
            max_concurrent_downloads=self.nworkers,
        )
        self._task_descriptions.cache_clear()

    def _bids_root(self) -> Path:
        root = super()._bids_root()
        metadata = json.loads((root / "dataset_description.json").read_text("utf8"))
        expected = f"10.18112/openneuro.{self.dataset_name}.v{self.dataset_tag}"
        if metadata.get("DatasetDOI") != expected:
            raise ValueError(
                f"Expected {expected}, got {metadata.get('DatasetDOI')!r} at {root}; "
                "use a separate folder for OpenNeuro snapshot 1.1.0."
            )
        return root

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def _task_descriptions(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, sep="\t", index_col=0, keep_default_na=False)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        participants = pd.read_csv(self._bids_root() / "participants.tsv", sep="\t")
        expected: set[tuple[str, str, str, str]] = set()
        for row in participants.to_dict("records"):
            subject = row["participant_id"].removeprefix("sub-")
            for session in ("a1", "a2", "b1", "b2"):
                expected.update(
                    (subject, session, session[0], str(run)) for run in range(1, 9)
                )
            if str(row["ses-rest"]).upper() == "TRUE":
                expected.update(
                    (subject, "rest", "rest", str(run))
                    for run in range(1, 4 if subject == "12" else 3)
                )
        timelines = list(super().iter_timelines())
        found = {
            tuple(tl[key] for key in ("subject", "session", "task", "run"))
            for tl in timelines
        }
        assert len(participants) == 24 and len(expected) == 805, (
            "Invalid MDTB 1.1.0 participant manifest; restore the pinned snapshot."
        )
        assert found == expected and len(timelines) == len(expected), (
            f"Incomplete MDTB 1.1.0: missing {sorted(expected - found)[:5]}, "
            f"unexpected {sorted(found - expected)[:5]}; finish/verify the full download."
        )
        yield from (tl for tl in timelines if tl["subject"] not in self.EXCLUDED_SUBJECTS)

    def _parse_bids_events(self, events_path: Path) -> pd.DataFrame:
        df = utils.read_bids_events(
            events_path, dtype={"condition": str, "response_time": str}
        )
        task = df["taskName"].str.removesuffix("2")
        instruction = task == "instruct"
        assert task[instruction | task.isin(_TASK_ROWS)].size == len(df), (
            f"Unknown taskName in {events_path}; check snapshot 1.1.0."
        )
        task_ids = task.map(_TASK_ROWS).bfill()
        assert task_ids.notna().all(), f"Unpaired instruction at end of {events_path}"
        descriptions = self._task_descriptions(self._bids_root() / "task_description.tsv")
        df["task_name"] = task_ids.map(descriptions["Task Name"].str.strip())
        df["task_description"] = task_ids.map(descriptions["Task Description"])
        df["response_hand"] = task_ids.map(descriptions["Hand Assignment"])
        df["block"] = df["blockNum"].bfill().astype(int)
        df["event_role"] = "task"
        df.loc[instruction, "event_role"] = "instruction"
        df.loc[task == "rest", "event_role"] = "baseline"
        df["description"] = df["trial_type"]
        nback = task.isin(("nBack", "nBackPic"))
        assert df.loc[nback, "possCorr"].isin((0, 1)).all(), (
            f"Missing/nonbinary n-back possCorr in {events_path}; restore events.tsv."
        )
        df.loc[nback, "description"] += df.loc[nback, "possCorr"].map({0: "-", 1: "+"})
        df["code"] = df["description"].map({v: k for k, v in _STIMULUS_CODES.items()})
        assert df["code"].notna().all(), f"Unknown trial_type in {events_path}"
        df["code"] = df["code"].astype(int)
        df["stimulus_modality"] = "visual"
        df.loc[task == "intervalTiming", "stimulus_modality"] = "audio"
        df.loc[
            task.isin(
                (
                    "motorImagery",
                    "spatialNavigation",
                    "natureMovie",
                    "romanceMovie",
                    "landscapeMovie",
                )
            ),
            "stimulus_modality",
        ] = None
        df.loc[instruction, "stimulus_modality"] = "visual"
        df["type"] = "Stimulus"
        return df.rename(
            columns={
                "onset": "start",
                "taskName": "source_task_name",
                "trialType": "source_trial_type",
                "condition": "source_condition",
                "trialDur": "trial_duration",
                "numTrial": "trial",
                "respMade": "response_count",
                "numCorr": "correct_count",
                "numErr": "error_count",
                "setSize": "set_size",
            }
        ).drop(columns=["startTRreal", "startTime", "startTimeReal", "timeOfTR"])

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Acquisition events with task-local labels."""
        if timeline["task"] != "rest":
            assert self._find_events_tsv(self._bold_path(timeline)) is not None, (
                f"Missing MDTB task events for {timeline}; finish the pinned download."
            )
        events = super()._load_timeline_events(timeline)
        events["task_set"] = timeline["task"].upper()
        if timeline["task"] == "rest":
            events["task_name"] = "Rest"
        return events
