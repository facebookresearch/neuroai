# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import pandas as pd

from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs
from neuralfetch.utils.fnirs_placement import Placement
from neuralset.events import study

#: ``trial_type`` -> name of its SNIRF stimulus group, in the order of Li et al.'s
#: Fig. 2 (a-e): observation simple / complex, execution simple / complex, control.
_CODES: dict[str, int] = {
    "EasyObservation": 1,
    "DifficultObservation": 2,
    "EasyExecution": 3,
    "DifficultExecution": 4,
    "Control": 5,
}
#: Li et al. 2020 (Sci Rep 10:10965), Table S2 "MNI coordinates and brain regions of
#: channels" (mm, on the cortex; AtlasViewer probe, AAL labels, Yale mni2tal): channel n
#: is the recordings' n-th pair, as Fig. 1b shows by leaving out the 8 mm channels
CHANNEL_COORDINATES: dict[str, tuple[float, float, float]] = {
    "S1_D1": (44, -67, 13),  # 1 Temporal_Mid_R
    "S1_D2": (63, -64, 18),  # 2 Temporal_Mid_R
    "S1_D7": (44, -62, 21),  # 3 Temporal_Mid_R
    "S1_D10": (51, -76, 28),  # 4 Occipital_Mid_R
    "S1_D11": (39, -50, 26),  # 5 Angular_R
    "S2_D2": (68, -51, 19),  # 6 Temporal_Mid_R
    "S2_D3": (56, -41, 17),  # 7 Temporal_Sup_R
    "S2_D11": (60, -50, 29),  # 8 SupraMarginal_R
    "S2_D12": (48, -42, 26),  # 9 SupraMarginal_R
    "S3_D3": (64, -23, 18),  # 10 SupraMarginal_R
    "S3_D4": (73, -12, 16),  # 11 Postcentral_R
    "S3_D8": (62, -15, 24),  # 12 SupraMarginal_R
    "S3_D12": (52, -21, 30),  # 13 SupraMarginal_R
    "S3_D13": (56, -11, 30),  # 14 SupraMarginal_R
    "S4_D4": (70, 2, 15),  # 15 Postcentral_R
    "S4_D5": (57, 10, 13),  # 16 Frontal_Inf_Oper_R
    "S4_D13": (60, 1, 30),  # 17 Postcentral_R
    "S4_D14": (64, 13, 28),  # 18 Precentral_R
    "S5_D5": (63, 21, 12),  # 19 Frontal_Inf_Oper_R
    "S5_D6": (63, 40, 12),  # 20 Frontal_Inf_Tri_R
    "S5_D9": (48, 22, 17),  # 21 Frontal_Inf_Oper_R
    "S5_D14": (58, 22, 26),  # 22 Frontal_Inf_Tri_R
    "S5_D15": (62, 39, 24),  # 23 Frontal_Inf_Tri_R
    "S6_D11": (58, -50, 43),  # 24 Angular_R
    "S6_D12": (45, -35, 41),  # 25 SupraMarginal_R
    "S7_D12": (61, -24, 47),  # 26 SupraMarginal_R
    "S7_D13": (59, -12, 45),  # 27 Postcentral_R
    "S7_D16": (45, -17, 44),  # 28 Postcentral_R
    "S8_D13": (53, 0, 40),  # 29 Precentral_R
    "S8_D14": (55, 13, 36),  # 30 Precentral_R
    "S9_D17": (-30, 30, 13),  # 31 Frontal_Inf_Tri_L
    "S9_D18": (-56, 19, 12),  # 32 Frontal_Inf_Oper_L
    "S9_D23": (-35, 16, 22),  # 33 Frontal_Inf_Oper_L
    "S9_D26": (-53, 36, 20),  # 34 Frontal_Inf_Tri_L
    "S9_D27": (-47, 21, 24),  # 35 Frontal_Inf_Tri_L
    "S10_D18": (-41, 6, 13),  # 36 Rolandic_Oper_L
    "S10_D19": (-56, -1, 10),  # 37 Rolandic_Oper_L
    "S10_D27": (-52, 10, 24),  # 38 Frontal_Inf_Oper_L
    "S10_D28": (-61, 4, 25),  # 39 Precentral_L
    "S11_D19": (-63, -16, 14),  # 40 Temporal_Sup_L
    "S11_D20": (-41, -24, 12),  # 41 Temporal_Sup_L
    "S11_D24": (-49, -20, 18),  # 42 Rolandic_Oper_L
    "S11_D28": (-46, -17, 24),  # 43 Postcentral_L
    "S11_D29": (-51, -25, 27),  # 44 SupraMarginal_L
    "S12_D20": (-47, -43, 14),  # 45 Temporal_Mid_L
    "S12_D21": (-40, -45, 14),  # 46 Temporal_Mid_L
    "S12_D29": (-43, -44, 25),  # 47 SupraMarginal_L
    "S12_D30": (-56, -55, 29),  # 48 SupraMarginal_L
    "S13_D21": (-37, -58, 14),  # 49 Temporal_Mid_L
    "S13_D22": (-37, -66, 11),  # 50 Occipital_Mid_L
    "S13_D25": (-42, -71, 23),  # 51 Occipital_Mid_L
    "S13_D30": (-40, -61, 25),  # 52 Angular_L
    "S13_D31": (-31, -66, 28),  # 53 Occipital_Mid_L
    "S14_D27": (-40, 11, 28),  # 54 Frontal_Inf_Oper_L
    "S14_D28": (-38, 3, 28),  # 55 Precentral_L
    "S15_D28": (-38, -16, 36),  # 56 Postcentral_L
    "S15_D29": (-44, -23, 37),  # 57 SupraMarginal_L
    "S15_D32": (-47, -23, 42),  # 58 Parietal_Inf_L
    "S16_D29": (-41, -40, 36),  # 59 SupraMarginal_L
    "S16_D30": (-51, -54, 39),  # 60 Parietal_Inf_L
}
#: Li et al. 2020, Table S1: mean digitized optodes (mm, n = 18, Polhemus frame), no 8 mm
#: detectors; rows 1-16: S1-S16, 17-40: D1-D6, D10-D15, D17-D22, D26-D31 (labels inferred
#: from the drawing; one mirror and scale fit them onto Table S2's midpoints: 4.5 mm median)
OPTODES: dict[str, tuple[float, float, float]] = {
    "S1": (62.64, 125.33, 63.03),  # 1
    "S2": (48.45, 122.39, 93.21),  # 2
    "S3": (45.61, 121.56, 124.34),  # 3
    "S4": (47.25, 123.55, 151.9),  # 4
    "S5": (55.27, 129.72, 180.03),  # 5
    "S6": (59.81, 90.96, 93.29),  # 6
    "S7": (57.78, 86.61, 125.45),  # 7
    "S8": (60.47, 92.55, 156.01),  # 8
    "S9": (207.32, 133.97, 178.53),  # 9
    "S10": (212.09, 130.5, 153.07),  # 10
    "S11": (214.49, 126.04, 121.7),  # 11
    "S12": (208.87, 126.27, 87.83),  # 12
    "S13": (191.21, 125.57, 59.01),  # 13
    "S14": (202.27, 99.56, 158.75),  # 14
    "S15": (207.91, 97.05, 125.61),  # 15
    "S16": (201.19, 94.55, 90.57),  # 16
    "D1": (68.13, 144.41, 52.01),  # 17
    "D2": (52.14, 139.44, 80.15),  # 18
    "D3": (42.55, 139.41, 107.41),  # 19
    "D4": (44.96, 141.15, 138.2),  # 20
    "D5": (47.64, 146.69, 163.16),  # 21
    "D6": (58.83, 148.3, 191.03),  # 22
    "D10": (82.29, 111.39, 49.16),  # 23
    "D11": (59.31, 108.33, 76.31),  # 24
    "D12": (49.23, 104.2, 110.35),  # 25
    "D13": (50.98, 103.77, 140.28),  # 26
    "D14": (54.61, 111.34, 168.23),  # 27
    "D15": (68.1, 117.61, 194.67),  # 28
    "D17": (201.94, 150.24, 191.32),  # 29
    "D18": (212.35, 147.25, 159.98),  # 30
    "D19": (214.44, 141.61, 134.07),  # 31
    "D20": (214.77, 139.62, 102.02),  # 32
    "D21": (203.4, 143.67, 78.05),  # 33
    "D22": (185.71, 146.67, 53.34),  # 34
    "D26": (195.52, 121.27, 191.65),  # 35
    "D27": (205.26, 114.32, 169.69),  # 36
    "D28": (211.37, 114.57, 139.17),  # 37
    "D29": (211.89, 110.25, 105.2),  # 38
    "D30": (196.7, 108.01, 72.67),  # 39
    "D31": (173.28, 109.89, 49.28),  # 40
}


class Li2020Brain(_OpenNeuroNemarFnirs):
    """Mirror Neuron Study: fNIRS responses to observing and executing a hand action
    at two levels of motor complexity.

    Li et al. (2020) compare the cortical responses to observing and to executing
    a simple or a complex right-hand action (placing a card into an open box, or
    inserting it through a narrow slot), with bilateral probes from the inferior
    frontal to the posterior parietal cortex. A control condition shows a video
    without hand action.

    Experimental Design:
        - fNIRS recordings (60 source-detector pairs at 690 and 830 nm, 25 Hz,
          TechEn CW7; 16 sources, 24 detectors at ~30 mm and 8 short-separation
          detectors at ~8 mm)
        - 21 participants
        - 3 runs per participant (4 for sub-6110), each a 15 s baseline then 35
          trials, 7 per condition (~350 s)
        - Paradigm: event-related, 4 s trials, 2-17 s inter-stimulus intervals on a
          gray screen with a fixation cross
            * Observation: video of an actor's right hand placing a card into an
              open box (``EasyObservation``) or inserting it through a narrow slot
              (``DifficultObservation``)
            * Execution: the same actions with the participant's right hand, cued by
              a number on the screen naming the box (``EasyExecution``,
              ``DifficultExecution``)
            * Control: a video with no hand action (``Control``)

    Notes:
        - ``description`` keeps the release's labels: Easy / Difficult are the
          paper's simple / complex hand action. ``code`` is the name of the
          condition's SNIRF stimulus group (1-5, in Fig. 2's order).
        - ``_events.tsv`` gives every trial a 5 s duration; the paper describes 4 s
          trials.
        - The SNIRF stimuli give 197 of the 2,240 trials an amplitude of -1 (1 for
          the others; ``_events.tsv`` has 1 for all); the release does not say what
          -1 means, and every trial is kept.
        - sub-6110's third run starts its SNIRF clock at 0.96 s and its
          ``_events.tsv`` copies the SNIRF stimuli: onsets are shifted to the first
          sample (base class).
        - Positions: the SNIRF holds only the probe's 2-D drawing
          (``sourcePos2D``, mm: the two hemispheres' patches side by side), which
          MNE reads with z = 0 under fsaverage's MNI fiducials, so they are not
          head positions. The participants' digitized positions are not released.
          The recordings carry instead the placement of the paper's Table S2
          (``FNIRS_PLACEMENT``): each channel's MNI coordinates, moved to the
          nearest scalp point, with Table S1's mean digitized optodes for the
          source-detector vectors.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{li2020brain,
        title={Brain correlates of motor complexity during observed and executed actions},
        author={Li, Xinge and Krol, Manon A. and Jahani, Sahar and Boas, David A. and Tager-Flusberg, Helen and Y{\\"u}cel, Meryem A.},
        journal={Scientific Reports},
        volume={10},
        number={1},
        pages={10965},
        year={2020},
        doi={10.1038/s41598-020-67327-5},
        url={https://doi.org/10.1038/s41598-020-67327-5}
    }

    @misc{li2025data,
        title={Mirror Neuron Study},
        author={Li, Xinge and Krol, Manon A. and Jahani, Sahar and Boas, David A. and Tager-Flusberg, Helen and Y{\\"u}cel, Meryem A.},
        year={2025},
        doi={10.18112/openneuro.ds005935.v1.0.0},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds005935}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005935"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 21 participants observing and executing simple and "
        "complex right-hand actions."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=64,
        num_subjects=21,
        num_events_in_query=36,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(120, 8675),
        frequency=25.0,
    )

    dataset_name: tp.ClassVar[str] = "ds005935"
    # lateral patches drawn side by side, each seen from its side: Table S2, not anchors
    FNIRS_PLACEMENT: tp.ClassVar[Placement | None] = Placement(
        frame="mni152_cortex", coordinates=CHANNEL_COORDINATES, optodes=OPTODES
    )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording plus its ``_events.tsv`` trials.

        Field provenance:
            Fnirs.start|filepath     # base: `_load_raw` (read_raw_bids, or the SNIRF)
            Fnirs.duration|frequency # autoload: neuralset reads the recording
            Stimulus.start|duration  # file: *_events.tsv onset / duration
            Stimulus.description     # file: *_events.tsv trial_type
            Stimulus.code            # constant: _CODES (the SNIRF stimulus groups)
        """
        events = super()._load_timeline_events(timeline)
        stimuli = events["type"] == "Stimulus"
        events["code"] = events.loc[stimuli, "description"].map(_CODES)
        # `value` is a constant 1
        return events.drop(columns="value")
