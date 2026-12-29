# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsIeeg
from neuralfetch.utils import anatomy
from neuralset.events import study

# module-level: `SpecialLoader.from_json` rebuilds the Study for every trial
_RAW_BY_RUN: dict[str, tp.Any] = {}


class Moraresku2025Neural(BidsIeeg):
    """Memory-guided actions SEEG (MEMACT): bipolar iEEG epochs around object encoding.

    Single-trial SEEG from 9 adults with drug-resistant epilepsy (Motol Epilepsy
    Center, Prague) performing a delayed memory-guided reaching task, used to
    study dorsal/ventral visual stream interactions (IPL, VTC, hippocampus).

    Experimental Design:
        - SEEG (DIXI depth electrodes, 11-15 per participant), 109-190 bipolar
          channels, recorded at 2048 Hz, released at 512 Hz
        - 9 participants, one recording each, 170 trials (incl. training)
        - Paradigm: fixation (1.9-2.1 s), encoding (2 s) of the position of the
          object closer to a cross ("same": two circles; "different": square
          and triangle, also remember identity), delay (3.9-4.1 s), joystick
          reach to the remembered position (2 s)

    Data Format:
        - iEEG-BIDS (BrainVision float32, µV) repackaged by NEMAR from Zenodo
          ``10.5281/zenodo.13712628`` ``.mat``; epochs back to back, 5069
          samples at 512 Hz, -2.0..7.898 s around encoding onset
        - One timeline per trial (``trial`` key, 0-based row of ``_events.tsv``);
          ``Stimulus`` at encoding onset (2 s into the epoch), ``code`` =
          ``Condition`` (2 same, 3 different), plus ``Correct``,
          ``ResponseTime``, ``Training`` and the authors' ``Trials2Reject``

    Notes:
        - Authors' preprocessing: downsampled 2048 -> 512 Hz, 50 Hz notch and
          harmonics, bad / seizure-onset / heterotopic contacts removed,
          bipolar re-reference. No continuous recording is public.
        - Rejection flags (``Trials2Reject``, ``_channels.tsv:rejected_epochs``)
          are labels only; no epochs are dropped.
        - ``ResponseTime`` holds negative values in the source, kept as is.
        - Positions: one MNI (SPM12 ``IXI549Space``) point per bipolar channel from
          ``_electrodes.tsv``, attached as ``mni_tal``; regions are the fsaverage
          ``aparc+aseg`` parcel nearest each.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000376",)
    bibtex: tp.ClassVar[str] = """
    @article{moraresku2025neural,
        title={Neural Dynamics of Visual Stream Interactions During Memory-Guided Actions Investigated by Intracranial EEG},
        author={Moraresku, Sofiia and Hammer, Jiri and Dimakopoulos, Vasileios and Kajsova, Michaela and Janca, Radek and Jezdik, Petr and Kalina, Adam and Marusic, Petr and Vlcek, Kamil},
        journal={Neuroscience Bulletin},
        volume={41},
        number={8},
        pages={1347--1363},
        year={2025},
        doi={10.1007/s12264-025-01371-x},
        url={https://doi.org/10.1007/s12264-025-01371-x}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000376"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "SEEG from 9 participants during a delayed memory-guided reaching task, "
        "one 9.9 s bipolar epoch per trial."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "nemar-py>=0.3.1")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=1530,
        num_subjects=9,
        num_events_in_query=2,
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(190, 5069),
        frequency=512.0,
    )

    FREQUENCY: tp.ClassVar[float] = 512.0
    EPOCH_DURATION: tp.ClassVar[float] = 5069 / 512
    _CONDITIONS: tp.ClassVar[dict[int, str]] = {2: "same", 3: "different"}

    def _download(self, overwrite: bool = False) -> None:
        # ~4.7 GB; sourcedata/ (Zenodo .mat copies, ~9.1 GB) skipped
        download.Nemar(
            study="nm000376", dset_dir=self.path, exclude=["sourcedata/**"]
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)

    def _bids_root(self) -> Path:
        # DatasetType "derivative": skipped by the raw-root scan
        return self.path / "download" / "nm000376"

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def _read_trials(events_path: Path) -> pd.DataFrame:
        trials = pd.read_csv(events_path, sep="\t")
        epoch_starts = trials.onset - trials.epoch_onset
        if not (epoch_starts == 2.0).all():
            raise ValueError(f"{events_path}: encoding onsets not all 2 s into the epoch")
        return trials

    def _trials(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        events_path = self._find_events_tsv(fpath)
        if events_path is None:
            raise FileNotFoundError(f"{fpath}: no _events.tsv, re-run download()")
        return self._read_trials(events_path)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            for trial in range(len(self._trials(tl))):
                yield {**tl, "trial": trial}

    def _load_raw(self, timeline: dict[str, tp.Any]) -> tp.Any:
        key = str(self._get_bids_path(timeline).fpath)
        if key not in _RAW_BY_RUN:
            _RAW_BY_RUN.clear()
            raw = super()._load_raw(timeline)  # epoched: no read_raw_bids montage
            tsv = self._get_bids_path(timeline).find_matching_sidecar(
                suffix="electrodes", extension=".tsv"
            )
            xyz = pd.read_csv(tsv, sep="\t", index_col="name")[list("xyz")]
            montage = mne.channels.make_dig_montage(
                ch_pos=dict(zip(xyz.index, xyz.to_numpy() * 1e-3)), coord_frame="mni_tal"
            )
            raw.set_montage(montage, verbose="ERROR")
            regions = anatomy.channel_regions(
                raw, anatomy.fsaverage_parcellation(self.path)
            )
            _RAW_BY_RUN[key] = anatomy.set_channel_regions(raw, regions)
        return _RAW_BY_RUN[key]

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        trial = self._trials(timeline).iloc[timeline["trial"]]
        ieeg = dict(
            type=self.device,
            start=0.0,
            offset=trial.epoch_onset,
            duration=self.EPOCH_DURATION,
            frequency=self.FREQUENCY,
            filepath=self._device_filepath(timeline, fpath),
        )
        stim = dict(
            type="Stimulus",
            start=trial.onset - trial.epoch_onset,
            duration=trial.duration,
            code=trial.Condition,
            description=self._CONDITIONS[trial.Condition],
            Correct=trial.Correct,
            ResponseTime=trial.ResponseTime,
            Training=trial.Training,
            Trials2Reject=trial.Trials2Reject,
            epoch=trial.epoch,
        )
        return pd.DataFrame([ieeg, stim])
