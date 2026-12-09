# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import fnirs_placement
from neuralfetch.utils.fnirs_mat import device_event, homer_nirs
from neuralset.events import study

#: Trigger code -> description (release README and dataset page).
_DESCRIPTIONS: dict[str, str] = {
    "A": "right_arm_vision",
    "B": "right_arm_no_vision",
    "C": "left_arm_vision",
    "D": "left_arm_no_vision",
    "R": "vibration_end",
}
#: Release folder -> file code letter.
_GROUPS: dict[str, str] = {"young": "A", "older": "B", "stroke": "C"}
#: Léger et al. 2026, Table 1: channel n's source and receiver -> its MNI coordinates (mm;
#: NIRS-SPM from a 3D digitizer, one participant, left channels mirrored to the right).
#: NIRS-SPM (an SPM5 tool) registers to SPM's MNI152 template; the points lie on the scalp
CHANNEL_COORDINATES: dict[str, tuple[float, float, float]] = {
    "S1_D1": (-70.3, -67.62, 45.53),  # 1
    "S2_D1": (-75.09, -65.65, 29.96),  # 2 (short)
    "S5_D1": (-76.62, -50.12, 45.47),  # 3
    "S1_D2": (-53.98, -70.47, 68.67),  # 4
    "S3_D2": (-37.2, -66.11, 83.74),  # 5
    "S4_D2": (-46.45, -56.71, 82.34),  # 6
    "S3_D3": (-22.38, -50.2, 94.6),  # 7
    "S4_D3": (-32.33, -37.53, 92.64),  # 8
    "S10_D3": (-20.09, -14.87, 94.63),  # 9
    "S1_D4": (-64.6, -57.68, 64.38),  # 10
    "S4_D4": (-54.05, -44.22, 79.55),  # 11
    "S5_D4": (-70.17, -38.15, 62.85),  # 12
    "S9_D4": (-62.92, -25.97, 71.72),  # 13
    "S6_D5": (-53.17, 46.46, 39.6),  # 14
    "S7_D5": (-42.89, 54.47, 44.78),  # 15 (short)
    "S6_D6": (-65.3, 42.44, 16.2),  # 16
    "S6_D7": (-59.3, 30.43, 46.87),  # 17
    "S8_D7": (-48.86, 21.03, 66.77),  # 18
    "S9_D7": (-57.75, 10.21, 63.15),  # 19
    "S4_D8": (-44.02, -30.75, 86.82),  # 20
    "S8_D8": (-40.69, 1.67, 81.28),  # 21
    "S9_D8": (-49.44, -11.73, 79.78),  # 22
    "S10_D8": (-30.81, -8.48, 89.45),  # 23
    "S11_D9": (37.2, -66.11, 83.74),  # 24
    "S13_D9": (53.98, -70.47, 68.67),  # 25
    "S14_D9": (46.45, -56.71, 82.34),  # 26
    "S12_D10": (75.09, -65.65, 29.96),  # 27 (short)
    "S13_D10": (70.3, -67.62, 45.53),  # 28
    "S15_D10": (76.62, -50.12, 45.47),  # 29
    "S11_D11": (22.38, -50.2, 94.6),  # 30
    "S14_D11": (32.33, -37.53, 92.64),  # 31
    "S19_D11": (20.09, -14.87, 94.63),  # 32
    "S13_D12": (64.6, -57.68, 64.38),  # 33
    "S14_D12": (54.05, -44.22, 79.55),  # 34
    "S15_D12": (70.17, -38.15, 62.85),  # 35
    "S20_D12": (62.92, -25.97, 71.72),  # 36
    "S16_D13": (48.86, 21.03, 66.77),  # 37
    "S18_D13": (59.3, 30.43, 46.87),  # 38
    "S20_D13": (57.75, 10.21, 63.15),  # 39
    "S17_D14": (42.89, 54.47, 44.78),  # 40 (short)
    "S18_D14": (53.17, 46.46, 39.6),  # 41
    "S18_D15": (65.3, 42.44, 16.2),  # 42
    "S14_D16": (44.02, -30.75, 86.82),  # 43
    "S16_D16": (40.69, 1.67, 81.28),  # 44
    "S19_D16": (30.81, -8.48, 89.45),  # 45
    "S20_D16": (49.44, -11.73, 79.78),  # 46
}


class Leger2026Cortical(study.Study):
    """VibraNIRS replication data: fNIRS responses to vibration-induced illusion of arm
    movement in healthy young and older adults and in participants with acute stroke.

    Frontoparietal and sensorimotor fNIRS while an 80 Hz vibration of the distal
    triceps brachii tendon induces an illusion of elbow movement, with or without
    vision of the vibrated arm. Healthy young and older participants receive the
    vibration on either arm; participants with acute stroke (a first
    right-hemisphere stroke with a left upper-limb motor deficit, 1-12 days
    before) on their left, paretic arm only. The paper reports no significant
    activation in the participants with acute stroke.

    Experimental Design:
        - fNIRS recordings (46 channels: 42 at 3 cm and 4 short ones at 1 cm,
          25 Hz, 760 / 842 nm; two Artinis continuous-wave systems, MKII and
          MKIII, with 20 sources and 16 receivers over bilateral frontoparietal
          and sensorimotor areas)
        - 81 participants: 28 healthy young (19-39 years), 30 healthy older (49-77
          years) and 23 with acute stroke (48-85 years)
        - 1 recording per participant (12-35 min)
        - Paradigm: 15 s tendon vibrations (80 Hz, 1-2 mm), each after 25-35 s of
          rest
            * 4 conditions: right arm with vision (``A``) or without (``B``), left
              arm with vision (``C``) or without (``D``); 6 vibrations each, in two
              blocks of 3, conditions in counterbalanced order
            * Healthy participants: the 4 conditions (24 vibrations); participants
              with acute stroke: ``C`` and ``D`` only (12 vibrations)

    Notes:
        - ``description`` maps the release's trigger codes (README and dataset
          page; ``condition`` keeps them): ``A`` / ``B`` / ``C`` / ``D`` as above,
          ``R`` the end of a vibration (``vibration_end``). The release says ``R``
          can be imprecise: it follows each vibration onset by 11.8-18.7 s.
          Vibrations last 15 s, the paper's vibration length.
        - ``group`` (``young``, ``older``, ``stroke``) is the release folder of
          each file. Subjects are the file codes (group letter ``A`` / ``B`` /
          ``C`` and folder number), as in the private NEMAR copy this class
          replaces (Nm000704); A16, A29, C01, C06, C13, C14, C20 and C27 are not
          in the release.
        - The release holds the paper's fNIRS sample: 4 of the 85 recruited
          participants (1 young, 3 with acute stroke) were excluded for rejected
          channels.
        - Positions: the files hold a flat drawing of the probe (``SD.SrcPos`` /
          ``SD.DetPos`` in cm, z = 0, one patch per hemisphere), not head
          positions. The recordings carry instead the placement of the paper's
          Table 1 (``FNIRS_PLACEMENT``): each channel's MNI coordinates (NIRS-SPM,
          digitized on one participant, left hemisphere mirrored to the right),
          read as MNI152, moved to MNI305 and to the nearest point of
          fsaverage's scalp; sources and receivers along the drawing.
        - The ``aux`` channels (26 per file) are not read.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{leger2026cortical,
        title={Cortical neuromodulation by vibration-induced illusion of movement is observed in older individuals, but not in individuals with acute stroke: a cross-sectional fNIRS study},
        author={L{\\'e}ger, Brieuc and Auzou, Pascal and Fourdrinoy, {\\'E}lodie and Sarrazin, Mathilde and Celot, Sylvine and Gay, C{\\'e}line and de Dieuleveult, Barbara and Cohen, Clara and {\\"O}zsancak, Canan and Perrey, St{\\'e}phane},
        journal={Journal of NeuroEngineering and Rehabilitation},
        volume={23},
        pages={254},
        year={2026},
        doi={10.1186/s12984-026-02129-w},
        url={https://doi.org/10.1186/s12984-026-02129-w}
    }

    @misc{leger2026data,
        title={Donn{\\'e}es de r{\\'e}plication pour : Cortical neuromodulation by vibration-induced illusion of movement is observed in older individuals, but not in acute stroke patients: A cross-sectional fNIRS study},
        author={L{\\'e}ger, Brieuc and Auzou, Pascal and Fourdrinoy, {\\'E}lodie and Sarrazin, Mathilde and Celot, Sylvine and Gay, C{\\'e}line and De Dieuleveult, Barbara and Cohen, Clara and {\\"O}zsancak, Canan and Perrey, St{\\'e}phane},
        year={2026},
        doi={10.57745/HNZBV9},
        publisher={Recherche Data Gouv},
        url={https://doi.org/10.57745/HNZBV9}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.57745/HNZBV9"
    licence: tp.ClassVar[str] = "etalab-2.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 81 participants (28 healthy young adults, 30 healthy "
        "older adults, 23 with acute stroke) during vibration-induced illusions of arm "
        "movement, with or without vision of the arm."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=81,
        num_subjects=81,
        num_events_in_query=49,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(92, 52979),
        frequency=25.0,
    )

    _SERVER: tp.ClassVar[str] = "https://entrepot.recherche.data.gouv.fr"
    _VERSION: tp.ClassVar[str] = "1.1"

    def _download(self, overwrite: bool = False) -> None:
        download.Dataverse(
            study=type(self).__name__,
            dset_dir=self.path,
            server=self._SERVER,
            persistent_id="doi:10.57745/HNZBV9",
            version=self._VERSION,
        ).download(overwrite=overwrite)

    def _file(self, timeline: dict[str, tp.Any]) -> Path:
        code = timeline["subject"]
        root = self.path / "download" / "datagouv_v2"
        return root / timeline["group"] / code[1:] / f"{code}.nirs"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self.path / "download" / "datagouv_v2"
        codes = {
            fpath.stem: group
            for group, letter in _GROUPS.items()
            for fpath in (root / group).glob(f"*/{letter}*.nirs")
        }
        for code in sorted(codes):
            yield dict(subject=code, task="vibration", group=codes[code])

    #: The placement of its flat drawing: the paper's Table 1 (MNI152, on the scalp)
    FNIRS_PLACEMENT: tp.ClassVar[fnirs_placement.Placement] = fnirs_placement.Placement(
        frame="mni152_cortex", coordinates=CHANNEL_COORDINATES
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: positions placed from the paper's Table 1 (FNIRS_PLACEMENT)
        self.version = f"placed-{fnirs_placement.PLACEMENT_VERSION}"

    def _load_raw(
        self, timeline: dict[str, tp.Any], placement: str | None = None
    ) -> mne.io.RawArray:
        """The Homer recording; with ``placement`` (the events' loader argument), its
        flat drawing placed from the paper's Table 1
        (:func:`~neuralfetch.utils.fnirs_placement.place`)."""
        raw = homer_nirs(self._file(timeline))[0]
        if placement:
            fnirs_placement.place(raw, self.FNIRS_PLACEMENT)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Field provenance:
        Fnirs.start              # constant: 0.0
        Fnirs.filepath           # method: `_load_raw` (homer_nirs, placed) on the .nirs file
        Fnirs.duration|frequency # autoload: neuralset reads the raw
        Stimulus.start           # file: .nirs `s` onsets, from the first sample
        Stimulus.condition       # file: .nirs CondNames of the `s` column
        Stimulus.description     # constant: _DESCRIPTIONS (release README)
        Stimulus.code            # none: the files number no condition (their `s`
                                 #   columns vary in order between files)
        Stimulus.duration        # constant: 15 s vibrations (paper), 0 for `R`
        group                    # timeline: the release folder
        """
        stimuli = homer_nirs(self._file(timeline))[1]
        stimuli["condition"] = stimuli["description"]
        stimuli["description"] = stimuli["condition"].map(_DESCRIPTIONS)
        stimuli["duration"] = stimuli["condition"].ne("R") * 15.0
        version = fnirs_placement.PLACEMENT_VERSION
        fnirs = pd.DataFrame([device_event(self._load_raw, timeline, placement=version)])
        # `value` is a constant 1 trigger level
        return pd.concat([fnirs, stimuli.drop(columns="value")], ignore_index=True)
