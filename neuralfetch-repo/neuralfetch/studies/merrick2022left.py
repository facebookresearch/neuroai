# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsIeeg
from neuralset.events import study

_UV_SUBJECTS = ("L3", "R4")  # UCI exports
_KINEMATICS_HZ = 100.0


class Merrick2022Left(BidsIeeg):
    """ECoG hemispheric asymmetry during reaching: instructed-delay reaches with each arm.

    Subdural ECoG from six people with intractable epilepsy, three with
    left-hemisphere (L1-L3) and three with right-hemisphere (R4-R6) implants,
    reaching to touchscreen targets with the ipsilateral or contralateral arm.
    Recorded at UCI, UCSF and California Pacific Medical Center (two each).

    Experimental Design:
        - Subdural grids and strips, Nihon Kohden or Tucker-Davis Technologies,
          released at 1000 Hz
        - 6 participants, 4 blocks each (2 per arm, 40 trials per block, arm
          order counterbalanced), 24 runs
        - Paradigm: center-out instructed-delay reaching on a touchscreen
        - Kinematics: reconstructed hand ``position`` and ``speed`` ``(time, 1)``,
          ``position_xyz`` ``(time, 3)`` and spherical ``theta_phi`` ``(time, 2)``
          at 100 Hz, units not released
        - Action: one per out-and-back reach (non-zero ``speed``, 30-38 per run),
          ``description`` ``reach_left``/``reach_right``, ``laterality`` of the arm
          to the implant (``participants.tsv``): ``contralateral``/``ipsilateral``

    Data Format:
        - iEEG-BIDS (BrainVision float32), NEMAR repackaging of Zenodo 4761390;
          ``DatasetType: derivative`` (authors' 1000 Hz exports, bad channels
          removed); ``acq`` is the arm (``lefthand``/``righthand``)
        - Hand kinematics at 100 Hz in ``_recording-kinematics_physio.tsv.gz``

    Notes:
        - No trial events are released (empty in the source), so reaches come from
          the kinematics; photodiode/button channels exist only in ``sourcedata/``.
        - Unit not released (``SDATA`` has no unit or gain field; Zenodo/GitHub
          README and article silent): UCSF (TDT) and CPMC values are of volt
          magnitude, UCI (L3, R4) values ~1e6 larger and scaled by 1e-6 on load.
        - All channels are typed ECoG; some names in L3 and R4-R6 look like
          depth electrodes.
        - No electrode coordinates.
        - Kinematics are beta-profile reconstructions from microswitch
          (digitized with the ECoG) and touchscreen times, not tracked; their
          start is taken as the export's (lengths agree 10:1 within one sample).
          ECoG high gamma locks to them in every participant: it rises within
          0.06 s of reach onset (L3, R4-R6) or peaks around the touch (L1, L2).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000412",)
    bibtex: tp.ClassVar[str] = """
    @article{merrick2022left,
        title={Left hemisphere dominance for bilateral kinematic encoding in the human brain},
        author={Merrick, Christina M and Dixon, Tanner C and Breska, Assaf and Lin, Jack and Chang, Edward F and King-Stephens, David and Laxer, Kenneth D and Weber, Peter B and Carmena, Jose and Knight, Robert Thomas and Ivry, Richard B},
        journal={eLife},
        volume={11},
        pages={e69977},
        year={2022},
        doi={10.7554/eLife.69977},
        url={https://doi.org/10.7554/eLife.69977}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000412"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "ECoG from 6 participants with left- or right-hemisphere grids during "
        "instructed-delay reaching with each arm."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "nemar-py>=0.3.1")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=24,
        num_subjects=6,
        num_events_in_query=39,
        event_types_in_query={"Action", "Ieeg", "Kinematics"},
        data_shape=(258, 276901),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        # ~4.3 GB
        download.Nemar(
            study="nm000412", dset_dir=self.path, exclude=["sourcedata/**"]
        ).download(overwrite=overwrite)

    def _bids_root(self) -> Path:
        return self.path / "download" / "nm000412"  # DatasetType: derivative

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = super()._load_raw(timeline)
        if timeline["subject"] not in _UV_SUBJECTS:
            return raw
        raw.load_data(verbose="ERROR")
        return raw.apply_function(lambda x: x * 1e-6, picks=["ecog", "seeg"])

    def _load_kinematics(self, timeline: dict[str, tp.Any]) -> dict[str, np.ndarray]:
        tsv = self._get_bids_path(timeline).update(
            suffix="physio", recording="kinematics", extension=".tsv.gz"
        )
        columns = ("position", "speed", "x", "y", "z", "theta", "phi")  # physio.json
        kin = pd.read_csv(tsv.fpath, sep="\t", header=None, names=columns)
        return {
            "position": kin[["position"]].to_numpy(),
            "speed": kin[["speed"]].to_numpy(),
            "position_xyz": kin[["x", "y", "z"]].to_numpy(),
            "theta_phi": kin[["theta", "phi"]].to_numpy(),
        }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        sidecar = self._get_bids_path(timeline).update(extension=".json").fpath
        kinematics = dict(
            type="Kinematics",
            start=0.0,
            duration=json.loads(sidecar.read_text("utf8"))["RecordingDuration"],
            frequency=_KINEMATICS_HZ,
            filepath=study.SpecialLoader(
                method=self._load_kinematics, timeline=timeline
            ).to_json(),
        )
        speed = self._load_kinematics(timeline)["speed"][:, 0]
        moving = np.r_[0, speed > 0, 0]
        starts, stops = (np.flatnonzero(np.diff(moving) == d) for d in (1, -1))
        arm = timeline["acquisition"].removesuffix("hand")
        participants = pd.read_csv(
            self._bids_root() / "participants.tsv", sep="\t", index_col="participant_id"
        )
        implant = participants.implant_hemisphere[f"sub-{timeline['subject']}"]
        reaches = pd.DataFrame(
            dict(
                type="Action",
                start=starts / _KINEMATICS_HZ,
                duration=(stops - starts) / _KINEMATICS_HZ,
                description=f"reach_{arm}",
                laterality="ipsilateral" if arm == implant else "contralateral",
            )
        )
        return pd.concat([events, pd.DataFrame([kinematics]), reaches], ignore_index=True)
