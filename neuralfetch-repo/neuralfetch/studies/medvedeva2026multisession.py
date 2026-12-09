# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.utils.fnirs_mat import device_event, od_as_cw
from neuralset import utils as nutils
from neuralset.events import study


class Medvedeva2026Multisession(study.Study):
    """Post-stroke motor recovery fNIRS-EEG, fNIRS part: fNIRS responses to cued intact- and paretic-hand movements.

    Participants in stroke rehabilitation squeeze with the intact or the paretic
    hand when a light flashes on that hand's side, and keep still when it
    flashes on the other side, over up to six sessions across their
    rehabilitation.

    Experimental Design:
        - fNIRS recordings (70 channels x 760/850 nm, 13.6 Hz), optical density
        - 16 participants with stroke (left or right paretic hand)
        - 3 to 6 sessions per participant, each with runs of left-hand and of
          right-hand responses (470 runs, one recording each)
        - Paradigm: 12 visual flashes per run, 6 on the run's hand side
          (``movement``) and 6 on the other side (``no_movement``)

    Notes:
        - Recordings are the deposit's FIF files (``FNIRS_FIF.zip``), named
          ``<paretic side>_<subject>_session<n>_<hand><run>``; the deposit
          also ships them as SNIRF, and the EEG, which are not loaded.
        - The files hold optical density only; it is loaded as intensity
          ``exp(-OD)`` (:func:`neuralfetch.utils.fnirs_mat.od_as_cw`), so that
          ``FnirsExtractor``'s CW preprocessing applies unchanged.
        - Event labels follow the README: in a run of hand H, a flash on side
          H (``flash_l``/``flash_r``) cues a movement of H, the other flash a
          no-movement trial. The flash side is kept in ``stimulus``. Event
          durations are not in the files (0 s: onsets).
        - The figshare record is licensed CC BY 4.0; the data paper is
          published under CC BY-NC-ND 4.0.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{medvedeva2026multisession,
        title={Multisession fNIRS-EEG data of Post-Stroke Motor Recovery. Recordings During Intact and Paretic Hand Movements},
        author={Medvedeva, Alexandra and Syrov, Nikolay and Yakovlev, Lev and Alieva, Yana and Berkmush-Antipova, Artemiy and Ivanova, Galina and Shusharina, Natalia and Kaplan, Alexander},
        journal={Scientific Data},
        volume={13},
        pages={448},
        year={2026},
        doi={10.1038/s41597-026-06803-5},
        url={https://doi.org/10.1038/s41597-026-06803-5}
    }

    @misc{medvedeva2026multisessiondata,
        title={Multisession fNIRS-EEG data of Post-Stroke Motor Recovery: Recordings During Intact and Paretic Hand Movements},
        author={Medvedeva, Alexandra and Syrov, Nikolay and Yakovlev, Lev and Alieva, Yana and Berkmush-Antipova, Artemiy and Ivanova, Galina and Shusharina, Natalia and Kaplan, Alexander},
        year={2026},
        doi={10.6084/m9.figshare.28904942.v1},
        publisher={figshare},
        url={https://doi.org/10.6084/m9.figshare.28904942.v1}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.6084/m9.figshare.28904942.v1"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Multi-session fNIRS recordings from 16 participants with stroke moving the "
        "intact or paretic hand on visual cues."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ()
    _info: tp.ClassVar[study.StudyInfo | None] = None

    _NAME: tp.ClassVar[re.Pattern[str]] = re.compile(
        r"([LR])_(\d+)_session(\d+)_(left|right)(\d+)\.fif"
    )

    def _download(self, overwrite: bool = False) -> None:
        # ~0.6 GB: the fNIRS FIF archive and the README
        download.Figshare(
            study="28904942", dset_dir=self.path, include=["FNIRS_FIF.zip", "README.txt"]
        ).download(overwrite=overwrite)
        archive = self.path / "download" / "FNIRS_FIF.zip"
        if archive.exists():
            download.extract_zip(archive, archive.parent / "FNIRS_FIF")

    def _file(self, timeline: dict[str, tp.Any]) -> Path:
        name = (
            f"{timeline['paretic']}_{timeline['subject']}_session{timeline['session']}"
            f"_{timeline['hand']}{timeline['run']}.fif"
        )
        return self.path / "download" / "FNIRS_FIF" / name

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        found = []
        for fpath in (self.path / "download" / "FNIRS_FIF").glob("*.fif"):
            match = self._NAME.fullmatch(fpath.name)
            if match:
                paretic, subject, session, hand, run = match.groups()
                found.append((subject, int(session), hand, int(run), paretic))
        for subject, session, hand, run, paretic in sorted(found):
            yield dict(
                subject=subject, paretic=paretic, session=session, hand=hand, run=run
            )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        with nutils.ignore_all():
            raw = mne.io.read_raw_fif(self._file(timeline), verbose="ERROR")
        return od_as_cw(raw)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        with nutils.ignore_all():
            annotations = mne.io.read_raw_fif(
                self._file(timeline), verbose="ERROR"
            ).annotations
        target = f"flash_{timeline['hand'][0]}"
        stimuli = pd.DataFrame(
            {
                "type": "Stimulus",
                "start": annotations.onset,
                "duration": annotations.duration,
                "description": [
                    "movement" if label == target else "no_movement"
                    for label in annotations.description
                ],
                "stimulus": list(annotations.description),
            }
        )
        fnirs = pd.DataFrame([device_event(self._load_raw, timeline)])
        return pd.concat([fnirs, stimuli], ignore_index=True)
