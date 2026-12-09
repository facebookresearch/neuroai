# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pandas as pd

from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs
from neuralset.events import study

#: ``trial_type`` (German or abbreviated block names) -> description: Schmerz (pain)
#: and Ruhe (rest) blocks before (1) and after (2) the interval training, its two
#: warm-up stages, intervals, Erholung (recovery) and cool-down.
_DESCRIPTIONS: dict[str, str] = {
    "Sch1": "pain",
    "Sch2": "pain",
    "Ruh1": "rest",
    "Ruh2": "rest",
    "Sitzen": "sitting",
    "WarmUp1": "warm_up",
    "WarmUp2": "warm_up",
    "Interv": "interval",
    "Erhol": "recovery",
    "CoolD": "cool_down",
}


class Geisler2026Profound(_OpenNeuroNemarFnirs):
    """Exercise-induced hypoalgesia: fNIRS responses to pressure pain and to
    high-intensity interval training, in endurance athletes and non-athletes.

    Geisler et al. (2026) study the cortical correlates of exercise-induced
    hypoalgesia: 22 endurance athletes and 20 non-athletes receive pressure pain
    before and after high-intensity interval training (HIIT) on a cycle ergometer,
    with fNIRS over the prefrontal, sensorimotor and posterior parietal cortices.
    Athletes rate the pain lower after HIIT, non-athletes do not.

    Experimental Design:
        - fNIRS recordings (NIRx, 56 source-detector pairs at 760 and 850 nm,
          7.63 Hz; 16 sources, 23 detectors)
        - 42 participants (22 endurance athletes, 20 non-athletes)
        - 1 recording per participant (36-50 min): pain test, HIIT, pain test
        - Paradigm: exercise-induced hypoalgesia
            * Pain tests: 5 pressure stimuli of 20 s at the thenar muscle (one hand
              before HIIT, the other after; 450 hPa for athletes, 400 hPa for
              non-athletes), each followed by 20 s of rest in which participants
              rate the pain (0-100)
            * HIIT: a 3 min warm-up (2 min at 20 % then 1 min at 40 % of peak power
              output), then three 4 min intervals at 70 % separated by 2 min of
              active recovery at 20 %

    Notes:
        - Labels: the release's block names are translated (Sch: Schmerz, pain;
          Ruh: Ruhe, rest; Sitzen: sitting; Erhol: Erholung, recovery; CoolD:
          cool-down); 1 / 2 are the blocks before / after HIIT for pain and rest,
          and the 20 % / 40 % warm-up stages, as their order in every recording
          shows. ``condition`` keeps the release's name and ``code`` its ``value``
          (CoolD 1, Erhol 2, Interv 3, Ruh1 4, Ruh2 5, Sch1 6, Sch2 7, Sitzen 8,
          WarmUp1 9, WarmUp2 10).
        - The HIIT and pain-test details come from the companion paper on the same
          protocol (Geisler et al. 2026, Front. Psychol.,
          doi:10.3389/fpsyg.2026.1953847); the 180 s sitting block before the
          warm-up and the 60 s cool-down are described in neither source available
          here.
        - Block counts differ in 4 recordings: VP39 has 4 post-HIIT pain and rest
          blocks, VP41 no second warm-up stage, VP43 3 recovery blocks, VP49 2
          sitting blocks.
        - ``_events.tsv`` onsets are its ``sample`` column divided by the sidecar's
          7.6278 Hz, while the SNIRF samples at 7.6294 Hz: they drift behind the
          SNIRF clock, by 0.45-0.63 s at a recording's last block (kept as released).
        - The README lists VP01-VP27 as athletes and VP29-VP53 as non-athletes;
          ``participants.tsv`` holds no values.
        - Positions: as MNE reads them from the SNIRF, the same in every recording
          (the files list NIRx's 300 10-05 landmarks), not digitized.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{geisler2026profound,
        title={Profound neuronal differences during exercise-induced hypoalgesia between athletes and non-athletes revealed by functional near-infrared spectroscopy},
        author={Geisler, Maria and Herbsleb, Marco and de la Cruz, Feliberto and von Au, Sabrina and Schumann, Andy and Croy, Ilona and B{\\"a}r, Karl-J{\\"u}rgen},
        journal={The Journal of Physiology},
        volume={604},
        number={7},
        pages={2738--2756},
        year={2026},
        doi={10.1113/JP289766},
        url={https://doi.org/10.1113/JP289766}
    }

    @misc{geisler2025data,
        title={Profound neuronal differences during Exercise-Induced Hypoalgesia between athletes and non-athletes revealed by functional near-infrared spectroscopy},
        author={Geisler, Maria and Herbsleb, Marco and de la Cruz, Feliberto and von Au, Sabrina and Schumann, Andy and Croy, Ilona and B{\\"a}r, Karl-J{\\"u}rgen},
        year={2025},
        doi={10.18112/openneuro.ds006902.v1.1.1},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds006902}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006902"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 42 participants (endurance athletes and non-athletes) "
        "receiving pressure pain before and after high-intensity interval training."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=42,
        num_subjects=42,
        num_events_in_query=30,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(112, 18404),
        frequency=7.629,
    )

    dataset_name: tp.ClassVar[str] = "ds006902"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording plus its ``_events.tsv`` blocks.

        Field provenance:
            Fnirs.start|filepath     # base: `_load_raw` (read_raw_bids, or the SNIRF)
            Fnirs.duration|frequency # autoload: neuralset reads the recording
            Stimulus.start|duration  # file: *_events.tsv onset / duration
            Stimulus.condition       # file: *_events.tsv trial_type
            Stimulus.code            # file: *_events.tsv value
            Stimulus.description     # constant: _DESCRIPTIONS
        """
        events = super()._load_timeline_events(timeline)
        stimuli = events["type"] == "Stimulus"
        events["condition"] = events.loc[stimuli, "description"]
        events["code"] = events.loc[stimuli, "value"].astype(int)
        events.loc[stimuli, "description"] = events.loc[stimuli, "condition"].map(
            lambda name: _DESCRIPTIONS.get(name, name)
        )
        # `sample` is the onset in samples of the sidecar's frequency (see Notes)
        return events.drop(columns=["value", "sample"])
