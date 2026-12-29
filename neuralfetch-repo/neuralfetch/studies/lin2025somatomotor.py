# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset.events import study

logger = logging.getLogger(__name__)

# MNE's ``mgh70`` montage of this 70-channel cap puts EEG 001-060 and EEG 065-074
# exactly on these standard_1005 sites (EEG 061-064 do not exist)
_MGH70_TO_1005: dict[str, str] = dict(
    zip(
        [f"EEG {i:03d}" for i in [*range(1, 61), *range(65, 75)]],
        (
            "Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT9 FT7 FC5 "
            "FC3 FC1 FCz FC2 FC4 FC6 FT8 FT10 T9 T7 C5 C3 C1 Cz C2 C4 C6 T8 T10 TP9 "
            "TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 P9 P7 P5 P3 P1 Pz P2 P4 P6 P8 "
            "P10 PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz"
        ).split(),
        strict=True,
    )
)


class Lin2025Somatomotor(download.OpenneuroMixin, BidsMeg):
    """Somatomotor (ds006035): simultaneous MEG/EEG responses to right
    median-nerve stimulation with left index-finger lift responses.

    Multi-modal (sMRI + MEG + EEG) dataset acquired on an Elekta system.
    Right median-nerve electrical stimuli were delivered at the wrist
    while participants responded by lifting their left index finger as
    quickly as possible after each stimulus.  The MEG and EEG channels
    are stored together in the BIDS ``meg/`` datatype as a single FIF
    file per run; the structural T1w MRI lives in a separate
    ``ses-mri`` session and is not parsed by this study class.

    Experimental Design:
        - MEG recordings (Elekta, 306-channel, ~1004 Hz) co-registered
          with 70-channel EEG and 2-channel EOG in the same FIF file
        - 5 participants (3 M, 2 F; ages 25-40)
        - 1 MEEG session per participant (``ses-meeg``), 3 runs of the
          ``somatomotor`` task (~276 s each)
        - Paradigm: right median-nerve electrical stimulation with
          left-hand motor response
            * Trigger 32 = somatosensory stimulus
            * Trigger 16 = finger-lift response
            * Trigger 0 rows in ``_events.tsv`` mark the trigger-line
              reset back to baseline (~14 ms after each stimulus/finger
              event) and are dropped during event loading.

    Notes:
        - This is a dataset-only OpenNeuro release at the time of
          onboarding; ``ReferencesAndLinks`` is empty in
          ``dataset_description.json`` and no peer-reviewed publication
          is yet attached.
        - A separate structural session ``ses-mri`` ships T1w MRI per
          participant.  ``BidsMeg`` only iterates the ``meg/`` datatype,
          so those files are not exposed as timelines here.
        - Only a ``Meg`` device event is emitted per run, since neuralset
          expects a single neural modality per timeline; the 70 EEG
          channels co-stored in the FIF are exposed by
          :class:`Lin2025SomatomotorEeg`.
        - ``start="auto"`` is used to resolve ``raw.first_samp / sfreq``
          on Elekta FIF files where the recording does not start at
          ``t=0``.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()

    bibtex: tp.ClassVar[str] = """
    @misc{lin2025somatomotor,
        author={Lin, Fa-Hsuan and Foxe von Pechmann, Deirdre and Lankinen, Kaisu and Ahlfors, Seppo and Rosen, Bruce and Ahveninen, Jyrki and H\u00e4m\u00e4l\u00e4inen, Matti and Raij, Tommi},
        title={somatomotor: multi-subject, multi-modal (sMRI+MEG+EEG) neuroimaging dataset for median nerve stimulation and motor responses},
        year={2025},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds006035.v1.0.0},
        url={https://openneuro.org/datasets/ds006035/versions/1.0.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006035/versions/1.0.0"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "Simultaneous MEG (306-channel Elekta) and EEG (70-channel) "
        "recordings from 5 participants performing a right median-nerve "
        "stimulation with left-hand finger-lift response task."
    )

    dataset_name: tp.ClassVar[str] = "ds006035"

    # num_events_in_query: 1 Meg device row + timeline 0's 81 non-zero trigger rows
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=15,
        num_subjects=5,
        num_events_in_query=82,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(306, 277000),
        frequency=1004.016,
    )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        # single Meg row: EEG shares the FIF and verify_events rejects mixed Meg+Eeg
        # drop value=0 rows: the STI line resetting ~14 ms later, not events
        bp = self._get_bids_path(timeline)
        fpath = bp.fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")

        device_rows = pd.DataFrame(
            [
                dict(
                    type="Meg",
                    start="auto",
                    filepath=self._device_filepath(timeline, fpath),
                )
            ]
        )

        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is None:
            return device_rows

        bids_events = self._parse_bids_events(events_tsv)
        if "value" in bids_events.columns:
            bids_events = bids_events.loc[bids_events["value"] != 0].reset_index(
                drop=True
            )

        # BIDS onsets are data-relative; start="auto" device rows use first_samp / sfreq
        if not bids_events.empty and "start" in bids_events.columns:
            first_time = self._raw_first_time(fpath)
            bids_events["start"] = (
                pd.to_numeric(bids_events["start"], errors="coerce") + first_time
            )

        # pair each stimulus (32) with the following finger-lift (16); unpaired stay NaN
        bids_events = bids_events.sort_values("start").reset_index(drop=True)
        bids_events["reaction_time"] = float("nan")
        if "value" in bids_events.columns:
            val = pd.to_numeric(bids_events["value"], errors="coerce")
            is_pair = (val == 32) & (val.shift(-1) == 16)
            rt = bids_events["start"].shift(-1) - bids_events["start"]
            bids_events.loc[is_pair, "reaction_time"] = rt[is_pair]

        return pd.concat([device_rows, bids_events], ignore_index=True)


class Lin2025SomatomotorEeg(Lin2025Somatomotor):
    """Somatomotor (ds006035): EEG responses to right median-nerve
    stimulation with left index-finger lift responses.

    EEG view of :class:`Lin2025Somatomotor`: same recordings, timelines and
    events, with the device event typed ``Eeg`` so EEG extractors read the
    EEG channels co-stored in each FIF.

    The ``EEG 0xx`` channels are renamed to their 10-05 sites on MNE's
    ``mgh70`` cap and placed on the ``standard_1005`` template rather than on
    the digitized positions, as sm06 and sm07 digitize no position for
    EEG 071-074 and seemingly shift EEG 065-070 by four electrodes.
    """

    description: tp.ClassVar[str] = (
        "EEG (70-channel) recordings from 5 participants performing a right "
        "median-nerve stimulation with left-hand finger-lift response task."
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=15,
        num_subjects=5,
        num_events_in_query=82,
        event_types_in_query={"Eeg", "Stimulus"},
        data_shape=(70, 277000),
        frequency=1004.016,
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v2"  # v2: device rows read through _load_eeg_raw

    def _device_filepath(self, timeline: dict[str, tp.Any], fpath: Path) -> str:
        # its own loader name, so neuro caches of the old channel names are not reused
        return study.SpecialLoader(method=self._load_eeg_raw, timeline=timeline).to_json()

    def _load_eeg_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = self._load_raw(timeline)
        raw.rename_channels(
            {old: new for old, new in _MGH70_TO_1005.items() if old in raw.ch_names}
        )
        raw.set_montage("standard_1005")
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        events["type"] = events["type"].replace("Meg", "Eeg")
        return events
