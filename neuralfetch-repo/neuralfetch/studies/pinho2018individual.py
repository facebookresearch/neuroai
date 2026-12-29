# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsFmri
from neuralset.events import study

logger = logging.getLogger(__name__)

# IBC's conditions of the HCP protocols -> HCP-YA's block conditions (VanEssen2012HumanTask)
_HCP_BLOCKS: dict[str, dict[str, str]] = {
    "HcpEmotion": {"face": "fear", "shape": "neut"},
    "HcpGambling": {"reward": "win", "punishment": "loss"},
    "HcpLanguage": {"math": "math", "story": "story"},
    "HcpMotor": {
        "left_hand": "lh",
        "right_hand": "rh",
        "left_foot": "lf",
        "right_foot": "rf",
        "tongue": "t",
    },
    "HcpRelational": {"relational": "relation", "control": "match"},
    "HcpSocial": {"mental": "mental", "random": "rnd"},
    "HcpWm": {
        "0back_body": "0bk_body",
        "2back_body": "2bk_body",
        "0back_face": "0bk_faces",
        "2back_face": "2bk_faces",
        "0back_place": "0bk_places",
        "2back_place": "2bk_places",
        "0back_tools": "0bk_tools",
        "2back_tools": "2bk_tools",
    },
}


# Other protocols whose trials come in runs of one condition: block name per condition, and the
# longest pause (s) from a trial's end to the next trial's onset within a block. MathLanguage shows
# its written statements word by word: there, a block is one statement.
_MATH_LANGUAGE = [
    f"{content}_{modality}"
    for content in (
        "arithmetic_fact",
        "arithmetic_principle",
        "geometry_fact",
        "general",
        "theory_of_mind",
        "colorlessg",
        "wordlist",
        "context",
    )
    for modality in ("auditory", "visual")
]
_MOTION = [
    f"{field}_{kind}"
    for field in ("left", "right", "both")
    for kind in ("coherent_clock", "coherent_anti", "incoherent", "stationary")
]
_BLOCKS: dict[str, tuple[dict[str, str], float]] = {
    "Audi": (
        {
            c: c
            for c in (
                "alphabet",
                "animals",
                "cough",
                "envir",
                "human",
                "laugh",
                "music",
                "reverse",
                "silence",
                "speech",
                "suomi",
                "tear",
                "yawn",
            )
        },
        0.6,
    ),
    "BiologicalMotion1": (
        {
            c: c
            for c in (
                "global_upright",
                "global_inverted",
                "natural_upright",
                "natural_inverted",
            )
        },
        2.0,
    ),
    "BiologicalMotion2": (
        {
            c: c
            for c in (
                "modified_upright",
                "modified_inverted",
                "natural_upright",
                "natural_inverted",
            )
        },
        2.0,
    ),
    "MathLanguage": ({c: c for c in _MATH_LANGUAGE}, 0.3),
    "Motion": ({c: c for c in _MOTION}, 0.5),
    # left-side then right-side movements of one body part form a block ("sacaade" as shipped)
    "Moto": (
        {
            "finger_left": "finger",
            "finger_right": "finger",
            "hand_left": "hand",
            "hand_right": "hand",
            "foot_left": "foot",
            "foot_right": "foot",
            "tongue_left": "tongue",
            "tongue_right": "tongue",
            "saccade_left": "saccade",
            "sacaade_right": "saccade",
            "fixation_left": "fixation",
            "fixation_right": "fixation",
        },
        2.0,
    ),
}


def _blocks(events: pd.DataFrame, names: dict[str, str], max_gap: float) -> pd.DataFrame:
    """One ``Stimulus`` per block, with ``level="block"``: consecutive trials of one block
    name, at most ``max_gap`` s apart, from the first onset to the last trial's end."""
    trials = events[(events.type == "Stimulus") & events.description.isin(names)]
    trials = trials.sort_values("start").assign(
        stop=lambda x: x.start + x.duration, name=lambda x: x.description.map(names)
    )
    new = (trials.name != trials.name.shift()) | (
        trials.start > trials.stop.shift() + max_gap
    )
    blocks = trials.groupby(new.cumsum()).agg(
        start=("start", "min"), stop=("stop", "max"), description=("name", "first")
    )
    duration = blocks.pop("stop") - blocks.start
    return blocks.assign(type="Stimulus", duration=duration, level="block")


def _hcp_blocks(events: pd.DataFrame, task: str) -> pd.DataFrame:
    """One ``Stimulus`` per block of an HCP protocol run, with ``level="block"``.

    Language and Social events are blocks already. In the other protocols, a block is a
    sequence of back-to-back trials of one condition; gambling blocks mix outcomes and are
    named by the majority one. Cues and ``dummy`` events are not part of any block.
    """
    names = _HCP_BLOCKS[task]
    conditions = [*names, "neutral"] if task == "HcpGambling" else list(names)
    trials = events[(events.type == "Stimulus") & events.description.isin(conditions)]
    trials = trials.sort_values("start").assign(stop=lambda x: x.start + x.duration)
    if task in ("HcpLanguage", "HcpSocial"):
        new = pd.Series(True, index=trials.index)
    else:
        # trials of a block are contiguous; a cue or a fixation (0.9 s or more) ends it
        new = ~(trials.start <= trials.stop.shift() + 0.5)
        if task != "HcpGambling":
            new |= trials.description != trials.description.shift()

    def majority(trial_conditions: pd.Series) -> str:
        named = trial_conditions[trial_conditions.isin(names)]
        return names[str(named.value_counts().idxmax())]

    blocks = trials.groupby(new.cumsum()).agg(
        start=("start", "min"),
        stop=("stop", "max"),
        description=("description", majority),
    )
    duration = blocks.pop("stop") - blocks.start
    return blocks.assign(type="Stimulus", duration=duration, level="block")


class Pinho2018Individual(download.OpenneuroMixin, BidsFmri):
    """Individual Brain Charting (IBC): 3T fMRI responses to a battery of
    cognitive tasks.

    The same participants are scanned repeatedly on 70+ cognitive tasks, charting
    cognitive functions in individual brains at high resolution.

    Experimental Design:
        - 3T fMRI recordings (TR = 2 seconds)
        - 13 participants
        - Paradigm: 70+ cognitive tasks (Archi, HCP, RSVP, resting state, movie
          watching, etc.)

    Data Format:
        - Each raw BOLD run gets the fMRIPrep outputs found under ``derivatives/``
          by ``Study`` (see :mod:`neuralset.events.fmri_derivatives`), tagged with
          ``derivatives_folder``:
            * ``fmriprep-MNI152NLin2009cAsym-res-native-fsaverage-den-164k``:
              ``MNI152NLin2009cAsym`` and ``fsaverage``
            * ``fmriprep-MNI152NLin6Asym-res-2-fsLR-den-91k-cifti``:
              ``MNI152NLin6Asym`` (``res=2``) and ``fsLR`` (``den=91k``)
        - The events of the HCP protocols (``HcpEmotion``, ``HcpGambling``, ...)
          are mostly trials. Each run also gets one ``Stimulus`` per block,
          with ``level="block"`` and HCP-YA's condition name (``fear``,
          ``win``, ``0bk_body``, ...), spanning its first trial's onset to its
          last trial's end; select them with ``level == "block"``.
        - Blocks of other protocols get the same: ``Audi`` (one per sound),
          ``BiologicalMotion1`` / ``2``, ``Motion``, ``Moto`` (one per body
          part: ``finger``, ``hand``, ``foot``, ``tongue``, ``saccade``,
          ``fixation``) and ``MathLanguage`` (one per statement, heard or read
          word by word), named as their trials.
    """

    dataset_name: tp.ClassVar[str] = "ds002685"
    TR: tp.ClassVar[float | None] = 2.0
    # ``RestingState`` runs ship no ``_events.tsv``; the fmriprep trees are
    # already excluded as derivatives by ``_bids_root_candidates``.
    IGNORE: tp.ClassVar[tuple[str, ...]] = ("derivatives", ".git", "RestingState")
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds002685/versions/2.0.0"

    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "3T fMRI from 13 participants across 70+ cognitive tasks (TR=2s), a "
        "high-resolution dataset for cognitive mapping"
    )
    bibtex: tp.ClassVar[str] = """
    @article{pinho2018individual,
        title={Individual Brain Charting, a high-resolution fMRI dataset for cognitive mapping},
        author={Pinho, Ana Lu{\\'i}sa and Amadon, Alexis and Ruest, Torsten and Fabre, Murielle and Dohmatob, Elvis and Denghien, Isabelle and Ginisty, Chantal and Becuwe-Desmidt, S{\\'e}verine and Roger, S{\\'e}verine and Laurier, Laurence and Joly-Testault, V{\\'e}ronique and Mediouni-Cloarec, Ga{\\\"e}lle and Double, Christine and Martins, Bernadette and Pinel, Philippe and Eger, Evelyn and Varoquaux, Ga{\\\"e}l and Pallier, Christophe and Dehaene, Stanislas and Hertz-Pannier, Lucie and Thirion, Bertrand},
        journal={Scientific Data},
        volume={5},
        year={2018},
        doi={10.1038/sdata.2018.105},
        url={https://doi.org/10.1038/sdata.2018.105}
    }
    @misc{pinho2018data,
        title={IBC},
        author={Pinho, Ana Luisa Grilo and Hertz-Pannier, Lucie and Thirion, Bertrand},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds002685.v2.0.0},
        url={https://openneuro.org/datasets/ds002685/versions/2.0.0}
    }
    """

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2811,
        num_subjects=13,
        num_events_in_query=85,
        event_types_in_query={"Fmri", "Stimulus"},
        data_shape=(128, 128, 84, 262),
        frequency=0.5,
        fmri_spaces={
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "custom",
            "fsLR",
            "fsaverage",
        },
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v4"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        # One VisualSearch run ships negative durations, which break loading.
        negative = (events.type != "Fmri") & (events.get("duration", 0) < 0)
        if negative.any():
            logger.warning(
                "Dropping %d event(s) with a negative duration from %s",
                negative.sum(),
                timeline["bold_path"],
            )
        events = events[~negative]
        if timeline["task"] in _HCP_BLOCKS:
            blocks = _hcp_blocks(events, timeline["task"])
            events = pd.concat([events, blocks])
        elif timeline["task"] in _BLOCKS:
            blocks = _blocks(events, *_BLOCKS[timeline["task"]])
            events = pd.concat([events, blocks])
        return events.reset_index(drop=True)
