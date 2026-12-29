# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
import typing as tp

import mne
import numpy as np
import pandas as pd

from neuralfetch import bids, download
from neuralset.events import study

# BIDS task entity -> column stem of phenotype/cognitive_load.tsv
_LOAD_COLUMNS: dict[str, str] = {
    "mentalarithmetic": "Arithmetic",
    "nback": "Nback",
    "motorimagery": "MotorImagery",
    "passivemotor": "PassiveMotor",
    "activemotor": "ActiveMotor",
    "nbackarithmetic": "NbackArithmetic",
    "full": "Full",
}


#: Optode positions (m, fsaverage MNI; the SNIRF's cm stored as mm, times 10) of the
#: layout of 452 of the 519 recordings: 8 prefrontal sources and 2 detectors, then 8
#: sensorimotor sources and 2 detectors. 67 of the 74 active-motor recordings store
#: sources 9-16 and detectors 3-4 as copies of sources 1-8 and detectors 1-2 (the
#: prefrontal ones) with the same measurement list, so every recording takes these.
_SOURCES: tp.Final = (
    (0.070573, 0.042152, -0.038921),
    (0.074242, 0.0329, -0.001199),
    (0.035272, 0.07897, 0.016408),
    (0.029184, 0.085158, -0.013797),
    (-0.02923, 0.085182, -0.014189),
    (-0.035609, 0.078819, 0.016092),
    (-0.068536, 0.046263, -0.004366),
    (-0.071147, 0.04123, -0.039636),
    (0.071699, 0.022827, 0.037174),
    (0.078498, -0.046421, 0.048423),
    (0.055491, -0.047322, 0.081614),
    (0.050188, 0.026867, 0.067163),
    (-0.050962, 0.025976, 0.06686),
    (-0.055921, -0.048229, 0.08102),
    (-0.078435, -0.0477, 0.047624),
    (-0.07249, 0.021549, 0.036688),
)
_DETECTORS: tp.Final = (
    (0.054021, 0.069084, -0.017587),
    (-0.054498, 0.068788, -0.018293),
    (0.069701, -0.009782, 0.063617),
    (-0.070634, -0.011463, 0.063077),
)
_PAIR = re.compile(r"^S(\d+)_D(\d+) ")


class Ajra2026Multimodal(download.OpenneuroMixin, bids.BidsFnirs):
    """CMx7-MM: fNIRS responses to seven cognitive, motor and cognitive-motor tasks.

    Prefrontal and sensorimotor fNIRS from right-handed participants performing a
    hierarchy of seven 3-minute tasks in each of three sessions, from mental
    arithmetic and an auditory 2-back to motor imagery, passive and active arm
    movement, and their combination. Participants rate their mental load after
    every task. EEG, ECG, EMG and arm torque were recorded alongside and are not
    loaded.

    Experimental Design:
        - fNIRS recordings (16 channels, 10 Hz, Artinis OctaMon / OctaMon+; 16
          sources / 4 detectors at 760 / 850 nm, g.tec g.GAMMAcap)
        - 30 right-handed participants (12 male, 18 female)
        - 3 sessions of 7 tasks, one ~215 s recording per task, in random order
          with 30 s of rest in between
        - Paradigm: each task lasts 180 s from 25 s into the recording; auditory
          digits and beeps
            * Mental arithmetic: add or subtract each digit, keeping the result
              in 0-9 (72 digits, 2.5 s apart)
            * N-back: auditory 2-back on digits, button press on the 18 targets
            * Motor imagery: imagined right-arm movement on 18 beeps
            * Passive motor: right arm rotated by a Biodex, 18 movements of 2 s
            * Active motor: voluntary arm movement with the Biodex on 18 beeps
            * N-back arithmetic: 2-back on the running sum of the digits, button
              press on the 18 targets
            * Full: N-back arithmetic answered with an arm movement instead of a
              button press
        - Mental-load rating (1-9) after each task; Karolinska Sleepiness Scale
          before each session

    Notes:
        - ``read_raw_bids`` rejects the recordings: ``_channels.tsv`` gives both
          wavelengths of a channel the same name (``Ch1``), so the SNIRF is read
          directly.
        - The SNIRF declares ``LengthUnit`` mm but stores cm (3-4.5 mm
          source-detector separations instead of 30-45 mm). 452 of the 519
          recordings carry the same optode layout; 67 of the 74 active-motor
          recordings store the prefrontal positions for the sensorimotor optodes
          too (sources 9-16 and detectors 3-4 copy sources 1-8 and detectors 1-2),
          which made the active-motor class identifiable from positions alone.
          Every recording takes the shared layout (``_SOURCES``, ``_DETECTORS``).
        - Participant 008 has incomplete sessions (``participants.tsv``).
        - The data paper is submitted and not yet published; design facts are
          verified against the deposit README and sidecars.
        - Positions: as MNE reads them from the SNIRF, with fiducials at
          fsaverage's MNI positions (LPA at -80.6, -29.1, -41.3 mm) labeled
          head frame, so the coordinates are fsaverage MNI, not a head frame
          fitted to the participant.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("CMx7-MM",)
    bibtex: tp.ClassVar[str] = """
    @misc{ajra2026multimodal,
        title={Multimodal dataset from the CMx7-MM Experiment},
        author={Ajra, Zaineb and Vergotte, Gr{\\'e}goire and Perrey, St{\\'e}phane and Evra, Lilian and Pla, Simon and Dray, G{\\'e}rard and Montmain, Jacky and Xu, Binbin},
        year={2026},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds007554.v1.0.0},
        url={https://openneuro.org/datasets/ds007554}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds007554"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 30 participants performing seven cognitive, motor "
        "and cognitive-motor tasks over three sessions."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=519,
        num_subjects=30,
        num_events_in_query=21,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(32, 2151),
        frequency=10.0,
    )

    dataset_name: tp.ClassVar[str] = "ds007554"

    def _download(self, overwrite: bool = False) -> None:
        # Narrows the mixin's whole-dataset pull to the fNIRS: EEG, ECG, EMG and
        # torque make up most of its 4.5 GB.
        download.Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            nworkers=self.nworkers,
            include=[
                "/sub-*/ses-*/nirs/*",
                "/phenotype/*",
                "/participants.tsv",
                "/participants.json",
                "/dataset_description.json",
                "/README",
                "/nirs.json",
                "/task-*_events.json",
            ],
        ).download(overwrite=overwrite)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self._get_bids_path(timeline).fpath
        raw = mne.io.read_raw_snirf(fpath, verbose="ERROR")
        for ch in raw.info["chs"]:
            # midpoint, source, detector of the shared layout (see _SOURCES)
            match = _PAIR.match(ch["ch_name"])
            assert match is not None, ch["ch_name"]
            source = np.asarray(_SOURCES[int(match.group(1)) - 1])
            detector = np.asarray(_DETECTORS[int(match.group(2)) - 1])
            ch["loc"][:9] = np.concatenate([(source + detector) / 2, source, detector])
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording, its stimulus markers and one task block.

        Field provenance:
            Fnirs.start                # constant: 0.0
            Fnirs.filepath             # method: `_load_raw` on the `_nirs.snirf`,
                                       #   optodes rescaled
            Fnirs.duration|frequency   # autoload: neuralset reads the SNIRF
            Stimulus.start|duration    # file: nirs/*_events.tsv onset / duration;
                                       #   block: first onset, constant 180 s (README)
            Stimulus.description       # file: *_events.tsv trial_type
                                       #   (start / target / trigger); block: "block"
            Stimulus.cognitive_load    # file: phenotype/cognitive_load.tsv, the
                                       #   rating of this session and task (block only)
        """
        events = super()._load_timeline_events(timeline)
        onset = events.loc[events["type"] == "Stimulus", "start"].min()
        loads = pd.read_csv(
            self._bids_root() / "phenotype" / "cognitive_load.tsv",
            sep="\t",
            index_col="participant_id",
        )
        column = f"sess-{timeline['session']}_{_LOAD_COLUMNS[timeline['task']]}"
        block = dict(
            type="Stimulus",
            start=float(onset),
            duration=180.0,
            description="block",
            cognitive_load=loads.loc[f"sub-{timeline['subject']}", column],
        )
        return pd.concat([events, pd.DataFrame([block])], ignore_index=True)
