# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralfetch.utils import anatomy, dkt_crosswalk
from neuralset.events import study

_ACTION_CODES = {"rest": 0, "HoldL": 1, "HoldR": 2, "HoldB": 3, "MoveL": 4, "MoveR": 5}
_ARTIFACTS = ("bad_lfp", "bad_flp")  # bad_flp: upstream typo, 4 rows


class Rassoulou2024Exploring(download.OpenneuroMixin, BidsMeg):
    """Rest-Hold-Move PD: simultaneous MEG and STN LFP in Parkinson's disease.

    MEG recorded together with local field potentials from externalised deep
    brain stimulation leads in the subthalamic nucleus, a few days after lead
    implantation, OFF and ON dopaminergic medication.

    Experimental Design:
        - Elekta Neuromag 306-channel MEG, 2000 Hz, with 2 EOG
        - STN LFP (``Ieeg``): 8 or 16 contacts (4 or 8 per hemisphere)
        - Forearm EMG: 4 channels (5 in 4 runs)
        - 20 participants with Parkinson's disease, one session (``PeriOp``)
          recorded OFF (``acq-MedOff``) and ON (``acq-MedOn``) levodopa
        - Paradigm: 5 min rest followed by sustained forearm extension
          (``Hold``) or self-paced fist clenching (``Move``) of the left (L),
          right (R) or both (B) arms, with pauses; 2 participants rest only

    Data Format:
        - MEG-BIDS (FIF), split into ``split-01``/``split-02`` for long runs
        - ``_events.tsv`` blocks: ``rest``, ``Hold*``, ``Move*`` and
          ``bad_lfp`` LFP-artifact spans; split-02 onsets restart at 0
        - ``montage/*_montage.tsv`` maps ``EEG0xx`` inputs to
          ``LFP-<side>-<contact>``

    Notes:
        - LFP contacts are renamed per the montage and typed ``dbs``; unmapped
          ``EEG`` inputs are typed ``misc``. No contact positions ship: the FIF
          leaves the LFP locs at 0, set to NaN (unknown), as MNE does elsewhere.
        - Channel regions: each lead's contacts take their side's ``VentralDC``, from
          the study-level STN target (``dkt_crosswalk.TARGET_DKT``); no per-contact
          localization ships
        - ``Meg``, ``Ieeg`` and ``Emg`` rows all point at the same FIF.
        - ``participants.tsv`` lists 22 participants; ``BgojEx`` and
          ``zxEhes`` ship no recordings.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("ds004998", "on004998")
    bibtex: tp.ClassVar[str] = """
    @article{rassoulou2024exploring,
        title={Exploring the electrophysiology of Parkinson's disease with magnetoencephalography and deep brain recordings},
        author={Rassoulou, Fayed and Steina, Alexandra and Hartmann, Christian J. and Vesper, Jan and Butz, Markus and Schnitzler, Alfons and Hirschmann, Jan},
        journal={Scientific Data},
        volume={11},
        number={1},
        year={2024},
        doi={10.1038/s41597-024-03768-1},
        url={https://doi.org/10.1038/s41597-024-03768-1}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004998"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG with simultaneous STN LFP from 20 participants with Parkinson's disease "
        "at rest, holding and moving, OFF and ON levodopa."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=108,
        num_subjects=20,
        num_events_in_query=10,
        event_types_in_query={"Action", "Artifact", "Emg", "Ieeg", "Meg"},
        data_shape=(306, 1473000),
        frequency=2000.0,
    )

    dataset_name: tp.ClassVar[str] = "ds004998"  # ~174 GB
    IGNORE: tp.ClassVar[tuple[str, ...]] = BidsMeg.IGNORE + ("task-noise", "split-02")

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = super()._load_raw(timeline)
        root, sub, ses = self._bids_root(), timeline["subject"], timeline["session"]
        montage_tsv = (
            root / f"sub-{sub}/ses-{ses}/montage/sub-{sub}_ses-{ses}_montage.tsv"
        )
        montage = pd.read_csv(montage_tsv, sep="\t")
        rename = dict(zip(montage.right_contacts_old, montage.right_contacts_new))
        rename |= dict(zip(montage.left_contacts_old, montage.left_contacts_new))
        missing = set(rename) - set(raw.ch_names)
        assert not missing, f"{timeline}: montage contacts {missing} not in the recording"
        raw.rename_channels(rename)
        types = dict(zip(raw.ch_names, raw.get_channel_types()))
        raw.set_channel_types(
            {
                ch: "dbs" if ch in rename.values() else "misc"
                for ch, t in types.items()
                if t == "eeg"
            }
        )
        for ch in raw.info["chs"]:
            if ch["ch_name"] in rename.values():
                ch["loc"][:] = np.nan
        # the study-level target: every contact of a lead in its side's STN
        labels = dict.fromkeys(montage.right_contacts_new.dropna(), "right stn")
        labels |= dict.fromkeys(montage.left_contacts_new.dropna(), "left stn")
        regions = anatomy.channel_regions(
            raw, None, labels=labels, candidates=dkt_crosswalk.TARGET_DKT
        )
        return anatomy.set_channel_regions(raw, regions)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        raw = mne.io.read_raw_fif(fpath, allow_maxshield=True, verbose="ERROR")
        # (events.tsv, onset offset): split-02 onsets restart at 0
        sources = [(self._find_events_tsv(fpath), raw.first_time)]
        if timeline.get("file_split") is not None:
            split2 = fpath.with_name(fpath.name.replace("split-01", "split-02"))
            first_samp2 = mne.io.read_raw_fif(
                split2, allow_maxshield=True, verbose="ERROR"
            ).first_samp
            sources.append(
                (self._find_events_tsv(split2), first_samp2 / raw.info["sfreq"])
            )
        parts = []
        for tsv, offset in sources:
            if tsv is None:  # split-02 tails of gNX5yb MoveL and oLNpHd HoldL ship none
                continue
            df = self._parse_bids_events(tsv)
            df["start"] += offset
            parts.append(df)
        events = pd.concat(parts, ignore_index=True)
        unknown = set(events.description) - set(_ACTION_CODES) - set(_ARTIFACTS)
        assert not unknown, f"{timeline}: unexpected trial_type {unknown}"
        is_artifact = events.description.isin(_ARTIFACTS)
        events["type"] = "Action"
        events.loc[is_artifact, "type"] = "Artifact"
        events.loc[is_artifact, "state"] = "artf"
        events.loc[~is_artifact, "code"] = events.description.map(_ACTION_CODES)
        meg = dict(start="auto", filepath=self._device_filepath(timeline, fpath))
        neural = pd.DataFrame([meg | {"type": t} for t in ("Meg", "Ieeg", "Emg")])
        return pd.concat([neural, events], ignore_index=True)
