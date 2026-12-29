# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import typing as tp
from pathlib import Path

import mne
import pandas as pd
from scipy import io as sio

from neuralfetch import download
from neuralfetch.utils.fnirs_mat import (
    bbci_events,
    cw_raw,
    device_event,
    standard_positions,
)
from neuralset.events import study


class Shin2017OpenFnirs(study.Study):
    """Open access EEG+NIRS dataset (hBCI), NIRS part: fNIRS responses to motor imagery and mental arithmetic.

    The NIRS recordings of the TU Berlin open access EEG+NIRS dataset (EEG part:
    ``Shin2017OpenA``/``Shin2017OpenB`` from MOABB). Each participant performs
    three sessions of left- vs right-hand motor imagery (dataset A, task
    ``MI``) and three of mental arithmetic vs rest (dataset B, task ``MA``),
    alternating.

    Experimental Design:
        - fNIRS recordings (36 channels from 14 sources and 16 detectors,
          760 and 850 nm, 10 Hz), raw continuous-wave intensities
        - 29 participants
        - 6 sessions per participant: 3 MI and 3 MA, about 12 min each
        - Paradigm: cued 10 s task periods, 20 trials per session
            * MI: kinesthetic imagery of opening and closing the left or right
              hand (``left_hand``, ``right_hand``)
            * MA: serial subtraction (``subtraction``) vs resting (``rest``)

    Notes:
        - Optode positions are those of their 10-05 labels (``mnt.mat``) in
          MNE's template montage: source-detector distances of 29-39 mm.
        - Event durations are the 10 s task periods (MOABB's ``[0, 10]`` s
          trial interval of ``Shin2017OpenA``/``B``).
        - The deposit also ships artifact recordings (``cnt_artifact.mat``),
          which are not loaded.

    Download Requirements:
        - The data is distributed under the GNU GPL, accepted on the download
          page: set ``SHIN2017_ACCEPT_LICENCE=1``.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{shin2017open,
        title={Open Access Dataset for EEG+NIRS Single-Trial Classification},
        author={Shin, Jaeyoung and von L{\\"u}hmann, Alexander and Blankertz, Benjamin and Kim, Do-Won and Jeong, Jichai and Hwang, Han-Jeong and M{\\"u}ller, Klaus-Robert},
        journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering},
        volume={25},
        number={10},
        pages={1735--1745},
        year={2017},
        doi={10.1109/TNSRE.2016.2628057},
        url={https://doc.ml.tu-berlin.de/hBCI/}
    }
    """
    url: tp.ClassVar[str] = "https://doc.ml.tu-berlin.de/hBCI/"
    licence: tp.ClassVar[str] = "GPL-3.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 29 participants during left/right-hand motor "
        "imagery and mental arithmetic vs rest."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("scipy",)
    _info: tp.ClassVar[study.StudyInfo | None] = None

    _URL: tp.ClassVar[str] = "https://doc.ml.tu-berlin.de/hBCI/NIRS/NIRS_01-29.zip"
    #: cnt.mat/mrk.mat hold the 6 sessions alternately: MI, MA, MI, MA, MI, MA
    _TASKS: tp.ClassVar[tuple[str, ...]] = ("MI", "MA")
    _LABELS: tp.ClassVar[dict[str, str]] = {
        "LMI": "left_hand",
        "RMI": "right_hand",
        "MA": "subtraction",
        "BL": "rest",
    }
    _TRIAL_DURATION: tp.ClassVar[float] = 10.0

    def _download(self, overwrite: bool = False) -> None:
        folder = self.path / "download"
        if (folder / "subject 29" / "cnt.mat").exists() and not overwrite:
            return
        if os.environ.get("SHIN2017_ACCEPT_LICENCE", "").lower() not in (
            "1",
            "true",
            "yes",
        ):
            raise RuntimeError(
                f"{type(self).__name__} is distributed under the GNU GPL, accepted on "
                f"{self.url}: set SHIN2017_ACCEPT_LICENCE=1 to accept it and download."
            )
        archive = folder / "NIRS_01-29.zip"
        download.download_file(self._URL, archive)
        download.extract_zip(archive, folder)

    def _subject_dir(self, timeline: dict[str, tp.Any]) -> Path:
        return self.path / "download" / f"subject {timeline['subject']}"

    def _index(self, timeline: dict[str, tp.Any]) -> int:
        """Position of the timeline's session in cnt.mat and mrk.mat."""
        return 2 * (timeline["session"] - 1) + self._TASKS.index(timeline["task"])

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for folder in sorted((self.path / "download").glob("subject *")):
            for task in self._TASKS:
                for session in (1, 2, 3):
                    yield dict(
                        subject=folder.name.split()[-1], task=task, session=session
                    )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        folder = self._subject_dir(timeline)
        mat = dict(squeeze_me=True, struct_as_record=False)
        cnt = sio.loadmat(folder / "cnt.mat", **mat)["cnt"][self._index(timeline)]
        mnt = sio.loadmat(folder / "mnt.mat", **mat)["mnt"]
        # mnt.sd: 1-based (source, detector) per channel; cnt.x: low then high wavelength
        sources, detectors = mnt.sd[:, 0], mnt.sd[:, 1]
        src_labels, det_labels = list(mnt.source.clab), list(mnt.detector.clab)
        src_pos = dict(
            zip(
                sorted(set(sources)),
                standard_positions([src_labels[s - 1] for s in sorted(set(sources))]),
            )
        )
        det_pos = dict(
            zip(
                sorted(set(detectors)),
                standard_positions([det_labels[d - 1] for d in sorted(set(detectors))]),
            )
        )
        n_channels = len(sources)
        wavelengths = [float(w) for w in cnt.wavelengths for _ in range(n_channels)]
        return cw_raw(
            cnt.x,
            float(cnt.fs),
            [int(s) for s in sources] * 2,
            [int(d) for d in detectors] * 2,
            wavelengths,
            src_pos,
            det_pos,
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        mat = dict(squeeze_me=True, struct_as_record=False)
        mrk = sio.loadmat(self._subject_dir(timeline) / "mrk.mat", **mat)["mrk"]
        stimuli = bbci_events(
            mrk[self._index(timeline)], self._LABELS, self._TRIAL_DURATION
        )
        fnirs = pd.DataFrame([device_event(self._load_raw, timeline)])
        return pd.concat([fnirs, stimuli], ignore_index=True)
