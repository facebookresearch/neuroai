# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pandas as pd

from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs
from neuralset.events import study

#: ``trial_type`` -> description. The release does not define the squeeze codes; the
#: authors' analysis code does (github mayucel/InclusionStudy, utils/calculate_tstats.m:
#: condition 1, the files' first stimulus group, named 2, is the left hand).
_DESCRIPTIONS: dict[str, str] = {"2": "left_hand", "3": "right_hand"}


class Yucel2025Quantifying(_OpenNeuroNemarFnirs):
    """InclusionStudy: fNIRS responses at rest and to cued ball squeezing, across
    participants' hair and skin characteristics.

    Yücel et al. (2025) relate fNIRS signal quality to the hair (color, density,
    thickness, ...) and skin pigmentation measured in 115 participants. Each
    participant has two resting-state runs, the first after a minimal cap fitting,
    the second after thorough cap and hair adjustment, then a run of cued left- and
    right-hand ball squeezing, recorded by two devices, one over each hemisphere.

    Experimental Design:
        - fNIRS recordings (two continuous-wave NIRx NIRSport2, one per hemisphere,
          26 source-detector pairs each at 760 and 850 nm, 10.17 Hz; ~30 mm long and
          ~8 mm short separations)
        - 115 participants
        - 6 recordings per participant: two 3 min rest runs and one 6 min
          ball-squeezing run, each recorded as two files, one per device (``*LH`` /
          ``*RH`` tasks)
        - Paradigm: cued left- or right-hand ball squeezing
            * 15 squeezes per hand in a fully randomized order, cued by written words
              and an audio signal; 5 s squeezes, 5-15 s rest
            * Rest: participants still and mentally idle

    Notes:
        - The squeeze codes (2 = left hand, 3 = right hand) come from the authors'
          analysis code, not the release; ``code`` keeps the file's value. The
          markers of the rest runs (two code-1 markers per file, and a code-0
          marker in sub-236's second rest run) are not defined and stay as they are.
        - ``_events.tsv`` gives every squeeze a 10 s duration; the paper describes
          5 s stimuli. sub-370's left-hemisphere ball-squeezing file holds 8
          squeezes per hand.
        - The LH and RH files of a run use the same channel names (``S1_D1 760``
          ...) over opposite hemispheres: ``hemisphere`` tells them apart. The paper
          analyses the right-hemisphere device (SiPD detectors) only; the left one
          has APD detectors.
        - 31 of the 690 SNIRF files start their clock 5-45 s after 0, and their
          ``_events.tsv`` copies the SNIRF stimuli: onsets are shifted to the first
          sample (base class).
        - ``participants.tsv`` holds per-region hair counts and thickness, skin
          pigmentation and head size: acquisition covariates, not labels.
        - Positions: as MNE reads them from the SNIRF, one set per device in every
          participant (the files list NIRx's 300 10-05 landmarks), not digitized;
          sub-400's two left-hemisphere rest files (re-saved by Homer3) carry other
          positions and no landmark labels.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("InclusionStudy",)
    bibtex: tp.ClassVar[str] = """
    @article{yucel2025quantifying,
        title={Quantifying the impact of hair and skin characteristics on fNIRS signal quality for enhanced inclusivity},
        author={Y{\\"u}cel, Meryem A. and Anderson, Jessica E. and Rogers, De'Ja and Hajirahimi, Parisa and Farzam, Parya and Gao, Yuanyuan and Kaplan, Rini I. and Braun, Emily J. and Mukadam, Nishaat and Duwadi, Sudan and Carlton, Laura and Beeler, David and Butler, Lindsay K. and Carpenter, Erin and Girnis, Jaimie and Wilson, John and Tripathi, Vaibhav and Zhang, Yiwen and Sorger, Bettina and von L{\\"u}hmann, Alexander and Somers, David C. and Cronin-Golomb, Alice and Kiran, Swathi and Ellis, Terry D. and Boas, David A.},
        journal={Nature Human Behaviour},
        volume={9},
        number={12},
        pages={2651--2668},
        year={2025},
        doi={10.1038/s41562-025-02274-7},
        url={https://doi.org/10.1038/s41562-025-02274-7}
    }

    @misc{yucel2025data,
        title={InclusionStudy},
        author={Y{\\"u}cel, Meryem A. and Anderson, Jessica E. and Rogers, De'Ja and Hajirahimi, Parisa and Farzam, Parya and Gao, Yuanyuan and Kaplan, Rini I. and Braun, Emily J. and Mukadam, Nishaat and Duwadi, Sudan and Carlton, Laura and Beeler, David and Butler, Lindsay K. and Carpenter, Erin and Girnis, Jaimie and Wilson, John and Tripathi, Vaibhav and Zhang, Yiwen and Sorger, Bettina and von L{\\"u}hmann, Alexander and Somers, David C. and Cronin-Golomb, Alice and Kiran, Swathi and Ellis, Terry D. and Boas, David A.},
        year={2025},
        doi={10.18112/openneuro.ds006377.v1.0.2},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds006377}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006377"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 115 participants at rest and squeezing a ball with the "
        "left or right hand, with measured hair and skin characteristics."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=690,
        num_subjects=115,
        num_events_in_query=3,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(52, 2969),
        frequency=10.173,
    )

    dataset_name: tp.ClassVar[str] = "ds006377"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording plus its ``_events.tsv`` markers.

        Field provenance:
            Fnirs.start|filepath     # base: `_load_raw` (read_raw_bids, or the SNIRF)
            Fnirs.duration|frequency # autoload: neuralset reads the recording
            Stimulus.start|duration  # file: *_events.tsv, on the first sample's clock
            Stimulus.code            # file: *_events.tsv trial_type
            Stimulus.description     # constant: _DESCRIPTIONS (other codes stay)
            hemisphere               # constant per task: the LH / RH device
        """
        events = super()._load_timeline_events(timeline)
        stimuli = events["type"] == "Stimulus"
        codes = events.loc[stimuli, "description"]
        events["code"] = codes.astype(int)
        events.loc[stimuli, "description"] = codes.map(
            lambda code: _DESCRIPTIONS.get(code, code)
        )
        events["hemisphere"] = "left" if timeline["task"].endswith("LH") else "right"
        # `value` is a constant 1 trigger level (0 on the code-0 marker)
        return events.drop(columns="value")
