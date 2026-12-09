# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import pandas as pd
from scipy import io as sio

from neuralfetch import download
from neuralfetch.utils.fnirs_mat import (
    bbci_events,
    device_event,
    hb_raw,
    standard_positions,
)
from neuralset.events import study


class Shin2018SimultaneousFnirs(study.Study):
    """Simultaneous EEG and NIRS during cognitive tasks, NIRS part: fNIRS responses to n-back, discrimination/selection response and word generation tasks.

    The NIRS recordings of the TU Berlin simultaneous EEG and NIRS dataset:
    each participant performs an n-back task (0-, 2- and 3-back), a
    discrimination/selection response task (DSR) and a word generation task
    (WG), three sessions of each, concatenated per task in the deposit.

    Experimental Design:
        - fNIRS recordings (NIRScout, 36 channels from 16 sources and 16
          detectors at 30 mm, 760 and 850 nm, downsampled to 10 Hz), HbO and
          HbR only
        - 26 participants
        - 3 timelines per participant, one per task (3 sessions each)
        - Paradigm: block designs
            * n-back: series of 0-, 2- and 3-back (``0-back``, ``2-back``,
              ``3-back`` series onsets)
            * DSR: session onsets only (``dsr``); the Go/No-go trial markers
              are in the EEG deposit only
            * WG: word generation vs baseline blocks (``word_generation``,
              ``baseline``)

    Notes:
        - The MATLAB deposit ships HbO and HbR (mmol/L, converted to mol/L
          here), not light intensities: use ``FnirsExtractor`` without
          optical density and Beer-Lambert. The raw NIRx intensities are in
          per-participant vendor archives (``NIRS/VP0XX.zip``), which are not
          loaded.
        - Channel ``k`` is named ``S<k>_D<k>``: the deposit gives channel
          positions (their 10-05 labels, placed with MNE's template montage),
          not optode pairs.
        - Event durations are not in the deposit (0 s: onsets).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{shin2018simultaneous,
        title={Simultaneous acquisition of EEG and NIRS during cognitive tasks for an open access dataset},
        author={Shin, Jaeyoung and von L{\\"u}hmann, Alexander and Kim, Do-Won and Mehnert, Jan and Hwang, Han-Jeong and M{\\"u}ller, Klaus-Robert},
        journal={Scientific Data},
        volume={5},
        pages={180003},
        year={2018},
        doi={10.1038/sdata.2018.3},
        url={https://doi.org/10.1038/sdata.2018.3}
    }

    @misc{shin2017simultaneous,
        title={Simultaneous Acquisition of EEG and NIRS during Cognitive Tasks for an Open Access Dataset},
        author={Shin, Jaeyoung and von L{\\"u}hmann, Alexander and Kim, Do-Won and Mehnert, Jan and Hwang, Han-Jeong and M{\\"u}ller, Klaus-Robert},
        year={2017},
        doi={10.14279/depositonce-5830},
        publisher={DepositOnce, TU Berlin},
        url={https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/}
    }
    """
    url: tp.ClassVar[str] = "https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS (HbO/HbR) recordings from 26 participants during n-back, "
        "discrimination/selection response and word generation tasks."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("scipy",)
    _info: tp.ClassVar[study.StudyInfo | None] = None

    _URL: tp.ClassVar[str] = (
        "https://doc.ml.tu-berlin.de/simultaneous_EEG_NIRS/NIRS/NIRS_01-26_MATLAB.zip"
    )
    _TASKS: tp.ClassVar[tuple[str, ...]] = ("nback", "dsr", "wg")
    #: mrk className -> description (Dataset description_MATLAB.pdf)
    _LABELS: tp.ClassVar[dict[str, str]] = {
        "0-back session": "0-back",
        "2-back session": "2-back",
        "3-back session": "3-back",
        "session": "dsr",
        "WG": "word_generation",
        "BL": "baseline",
    }

    def _download(self, overwrite: bool = False) -> None:
        folder = self.path / "download"
        if (folder / "VP026-NIRS" / "cnt_wg.mat").exists() and not overwrite:
            return
        archive = folder / "NIRS_01-26_MATLAB.zip"
        download.download_file(self._URL, archive)
        download.extract_zip(archive, folder)

    def _file(self, timeline: dict[str, tp.Any], kind: str) -> Path:
        folder = self.path / "download" / f"VP{timeline['subject']}-NIRS"
        return folder / f"{kind}_{timeline['task']}.mat"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for folder in sorted((self.path / "download").glob("VP*-NIRS")):
            for task in self._TASKS:
                yield dict(subject=folder.name[2:5], task=task)

    def _read(self, timeline: dict[str, tp.Any], kind: str) -> tp.Any:
        name = f"{kind}_{timeline['task']}"
        mat = sio.loadmat(
            self._file(timeline, kind), squeeze_me=True, struct_as_record=False
        )
        return mat[name]

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        cnt = self._read(timeline, "cnt")
        mnt = self._read(timeline, "mnt")
        if list(cnt.oxy.clab) != list(mnt.clab) or list(cnt.deoxy.clab) != list(mnt.clab):
            raise ValueError(f"{self._file(timeline, 'cnt')}: channels differ from mnt")
        scale = {"mmol/L": 1e-3}[str(cnt.oxy.yUnit)]  # to mol/L
        positions = standard_positions(list(mnt.clab))
        return hb_raw(
            cnt.oxy.x * scale, cnt.deoxy.x * scale, float(cnt.oxy.fs), positions
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        stimuli = bbci_events(self._read(timeline, "mrk"), self._LABELS)
        fnirs = pd.DataFrame([device_event(self._load_raw, timeline)])
        return pd.concat([fnirs, stimuli], ignore_index=True)
