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
from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralset.events import study

# module-level: `SpecialLoader.from_json` rebuilds the Study for every epoch
_RAW_BY_RUN: dict[str, mne.io.BaseRaw] = {}
_SWITCH_CODES = {"E-I": 1, "I-E": 2}


@functools.lru_cache(maxsize=1)
def _read_epochs(events_tsv: str) -> pd.DataFrame:
    return pd.read_csv(events_tsv, sep="\t")


class Hammer2024Antagonistic(BidsIeeg):
    """Internal-external attention switching (msSEI): SEEG epochs around task switches.

    Bipolar SEEG of default mode network (DMN) and dorsal attention network (DAN)
    channels from 25 people with drug-resistant epilepsy (Motol University
    Hospital, Prague) alternating between an external visual search task and an
    internal autobiographical memory task, cut by the authors into 8 s epochs
    centered on each task switch.

    Experimental Design:
        - SEEG recordings (11-64 bipolar DMN/DAN channels, 512 Hz, downsampled from
          2048 Hz, DIXI depth electrodes, Quantum/NeuroWorks)
        - 25 participants, one recording each, 91-136 epochs per participant
        - Paradigm: attention switching
            * External: find the T among 35 Ls on a 6x6 grid, report upper/lower half
            * Internal: yes/no answer to a statement about one's own past
            * Gamepad responses within 5 s, no pause between trials

    Data Format:
        - iEEG-BIDS (BrainVision float32), NEMAR conversion of Zenodo 12796062
          ``msSEI_exportTrials.zip``: epochs of 4097 samples (-4..+4 s around the
          switch) written back to back
        - ``_events.tsv``: one row per epoch at the switch, with ``epoch``,
          ``epoch_onset`` and ``rejected_fraction``; ``_channels.tsv`` gives the
          Yeo-7 ``network``; ``_electrodes.tsv`` MNI coordinates per bipolar channel,
          attached as ``mni_tal``

    Notes:
        - Epoched, not continuous: one timeline per epoch (``trial``, 0-based),
          read from the run with ``offset``. The switch is at 4 s into the epoch
          (epoch time 0); ``Stimulus`` marks it with ``code`` 1 = ``E-I``
          (external to internal), 2 = ``I-E``.
        - Epochs overlap (shared samples): the next switch follows within 8 s for
          2179 of the 3101 switches, within 4 s for 699, 0.9 s at the closest.
        - Authors' preprocessing: bipolar re-reference, 0.1 Hz high-pass, 50 Hz
          notch and harmonics; SOZ, irritative and broken channels removed. No
          continuous recordings exist.
        - Unit µV: in the release's ``code_pipeline.zip``, ``msSEI_exportTrials.m``
          writes ``D.trials`` unchanged from the trials that
          ``msSEI_fig_sCh_singleTrials_v2.m`` labels ``iEEG (µV)``.
        - Per-sample rejection masks live only in ``sourcedata/`` (not downloaded).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000404",)
    bibtex: tp.ClassVar[str] = """
    @article{hammer2024antagonistic,
        title={Antagonistic behavior of brain networks mediated by low-frequency oscillations: electrophysiological dynamics during internal-external attention switching},
        author={Hammer, Jiri and Kajsova, Michaela and Kalina, Adam and Krysl, David and Fabera, Petr and Kudr, Martin and Jezdik, Petr and Janca, Radek and Krsek, Pavel and Marusic, Petr},
        journal={Communications Biology},
        volume={7},
        number={1},
        pages={1105},
        year={2024},
        doi={10.1038/s42003-024-06732-2},
        url={https://doi.org/10.1038/s42003-024-06732-2}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000404"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "SEEG epochs around internal-external attention switches from 25 "
        "participants with epilepsy."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "nemar-py>=0.3.1")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=3101,
        num_subjects=25,
        num_events_in_query=2,
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(23, 4097),
        frequency=512.0,
    )

    # pinned: else `MneRaw.model_post_init` opens the run once per epoch
    FREQUENCY: tp.ClassVar[float] = 512.0
    EPOCH_SAMPLES: tp.ClassVar[int] = 4097

    def _download(self, overwrite: bool = False) -> None:
        # ~2.1 GB; sourcedata/ (~5.8 GB) holds the release .mat
        download.Nemar(
            study="nm000404", dset_dir=self.path, exclude=["sourcedata/**"]
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path)

    def _bids_root(self) -> Path:
        # DatasetType "derivative": skipped by the raw-root scan
        return self.path / "download" / "nm000404"

    def _epochs(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is None:
            raise FileNotFoundError(f"{fpath}: no _events.tsv, re-run Study.download()")
        return _read_epochs(str(events_tsv))

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            for trial in range(len(self._epochs(tl))):
                yield {**tl, "trial": trial}

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        key = str(self._get_bids_path(timeline).fpath)
        if key not in _RAW_BY_RUN:
            raw = super()._load_raw(timeline)
            n_epochs = len(self._epochs(timeline))
            if (raw.info["sfreq"], raw.n_times) != (
                self.FREQUENCY,
                n_epochs * self.EPOCH_SAMPLES,
            ):
                raise ValueError(
                    f"{key}: {raw.n_times} samples at {raw.info['sfreq']} Hz, expected "
                    f"{n_epochs} epochs of {self.EPOCH_SAMPLES} at {self.FREQUENCY} Hz"
                )
            tsv = self._get_bids_path(timeline).find_matching_sidecar(
                suffix="electrodes", extension=".tsv"
            )
            electrodes = pd.read_csv(tsv, sep="\t", index_col="name")
            xyz = electrodes[list("xyz")].dropna()
            montage = mne.channels.make_dig_montage(
                ch_pos=dict(zip(xyz.index, xyz.to_numpy() * 1e-3)), coord_frame="mni_tal"
            )
            raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
            regions = anatomy.channel_regions(
                raw,
                anatomy.fsaverage_parcellation(self.path),
                labels=electrodes["atlas_label_AAL3v1"].to_dict(),
                candidates=dkt_crosswalk.AAL3_DKT,
            )
            anatomy.set_channel_regions(raw, regions)
            _RAW_BY_RUN.clear()
            _RAW_BY_RUN[key] = raw
        return _RAW_BY_RUN[key]

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        epoch = self._epochs(timeline).iloc[timeline["trial"]]
        if epoch.trial_type not in _SWITCH_CODES:
            raise ValueError(f"{timeline}: unexpected trial_type {epoch.trial_type!r}")
        neural = dict(
            type=self.device,
            start=0.0,
            offset=epoch.epoch_onset,
            duration=self.EPOCH_SAMPLES / self.FREQUENCY,
            frequency=self.FREQUENCY,
            filepath=self._device_filepath(timeline, fpath),
        )
        switch = dict(
            type="Stimulus",
            start=epoch.onset - epoch.epoch_onset,
            duration=0.0,
            code=_SWITCH_CODES[epoch.trial_type],
            description=epoch.trial_type,
            rejected_fraction=epoch.rejected_fraction,
        )
        return pd.DataFrame([neural, switch])
