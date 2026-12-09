# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import bids, download
from neuralfetch.utils import fnirs_placement
from neuralset.events import study

# BIDS tree -> (task, group). Every tree restarts its `sub-` labels at 1, so the
# participant identity comes from `participants.tsv:original_id` instead.
_TREES: dict[str, tuple[str, str]] = {
    "Finger_Tapping_CTL": ("fingertapping", "CTL"),
    "Finger_Tapping_LC": ("fingertapping", "LC"),
    "Resting_State_CTL": ("rest", "CTL"),
    "Resting_State_LC": ("rest", "LC"),
}

# SNIRF stim-group names of the finger-tapping blocks -> tapped hand.
_TAPPED_HAND: dict[str, int] = {"L": 0, "R": 1}


#: The deposit's ``optodes_MNI_coordinates.csv`` (Zenodo 16429864): the 20 long channels'
#: MNI coordinates (mm) with AAL labels; Fig. 1c: one lateral patch per hemisphere
#: (S1-S5 / D1-D4 right, S6-S10 / D5-D8 left), drawn stacked, each seen from its side;
#: the 1.5 cm channels S2_D1, S7_D5 are not listed
CHANNEL_COORDINATES: dict[str, tuple[float, float, float]] = {
    "S1_D1": (77, 6, -8),  # 1 Temporal_Sup_R
    "S1_D2": (82, -13, 8),  # 2 Temporal_Sup_R
    "S3_D1": (73, 21, 4),  # 4 Frontal_Inf_Tri_R
    "S3_D2": (77, 2, 19),  # 5 Postcentral_R
    "S3_D4": (73, 11, 30),  # 6 Precentral_R
    "S4_D2": (78, -21, 38),  # 7 SupraMarginal_R
    "S4_D3": (63, -32, 67),  # 8 Postcentral_R
    "S4_D4": (73, -12, 48),  # 9 Postcentral_R
    "S5_D3": (53, -20, 75),  # 10 Postcentral_R
    "S5_D4": (64, 0, 56),  # 11 Precentral_R
    "S6_D5": (-77, 6, -8),  # 12 Temporal_Sup_L
    "S6_D6": (-82, -13, 8),  # 13 Temporal_Sup_L
    "S8_D5": (-73, 21, 4),  # 15 Frontal_Inf_Tri_L
    "S8_D6": (-77, 2, 19),  # 16 Postcentral_L
    "S8_D7": (-62, -9, 49),  # 17 Precentral_L
    "S9_D6": (-78, -21, 38),  # 18 SupraMarginal_L
    "S9_D7": (-73, -12, 48),  # 19 Postcentral_L
    "S9_D8": (-63, -32, 67),  # 20 Postcentral_L
    "S10_D7": (-64, 0, 56),  # 21 Precentral_L
    "S10_D8": (-53, -20, 75),  # 22 Postcentral_L
}


class MoralesCervantes2025Exploring(bids.BidsFnirs):
    """longCOVID-fNIRS-dataset: fNIRS responses to unilateral finger tapping and rest.

    Near-infrared spectroscopy over bilateral motor cortex in 37 participants, 9
    of whom have post-COVID-19 condition and 28 of whom are controls. Each
    participant contributes one finger-tapping run and one resting-state run.
    The accompanying paper classifies the two groups from the HbO time series
    with six machine-learning models.

    Experimental Design:
        - fNIRS recordings (44-channel, Artinis Brite MKII)  # codespell:ignore brite
        - 37 participants (9 with post-COVID-19 condition, 28 controls)
        - 2 runs per participant: finger tapping and resting state
        - Paradigm: cued unilateral finger tapping
            * 10 s blocks of left- or right-hand tapping in randomized order,
              ~20 per run (4 to 25 across participants)
            * Resting state: no task structure

    Data Format:
        - Four BIDS trees under ``download/BIDStarget/<tree>/bids_compatible``,
          one per (task, group); one SNIRF per participant and task.
        - Sampling rates are 25, 50 or 75 Hz depending on the participant and
          run, while every ``_nirs.json`` sidecar states 25 Hz. Epoching needs
          an explicit resample rate; ``FnirsExtractor``'s ``frequency="native"``
          yields segments of unequal length that cannot be collated.

    Notes:
        - Recordings are read straight from the SNIRF: ``_channels.tsv`` names
          the channels ``S1-D1_757`` where the file has ``S1_D1 757``, which
          ``read_raw_bids`` rejects. Two finger-tapping and seventeen
          resting-state recordings ship no ``_channels.tsv`` at all.
        - Blocks come from the SNIRF stim groups, which most recordings write
          twice (``stim01``/``stim1`` for L, ``stim02``/``stim2`` for R); the
          duplicates are dropped. ``_events.tsv`` sidecars exist only for 8 of
          the 9 ``Finger_Tapping_LC`` participants, under ``derivatives/``, and
          list a handful of the blocks each.
        - Resting-state runs get one unlabelled ``Stimulus`` marker: the run is
          the condition (see the ``task`` column). Their SNIRF annotations are
          dropped — a recording marker (``S``) for most, four stray ``L``/``R``
          markers for ``Resting_State_LC/sub-1``.
        - Optode coordinates are a flat schematic grid (all z = 0), so they
          locate channels relative to one another but not on a head. The
          recordings carry instead the placement of the deposit's
          ``optodes_MNI_coordinates.csv`` (``FNIRS_PLACEMENT``). The SNIRF
          declares ``LengthUnit`` mm but stores cm (1 to 3 mm source-detector
          separations instead of ~10-30 mm); positions are scaled by 10, except
          for ``Finger_Tapping_LC/sub-1``, whose file stores mm.
        - The paper's full text was not retrievable headlessly (MDPI serves a
          bot challenge); design facts are verified against the deposit and the
          abstract.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("longCOVID-fNIRS-dataset",)
    bibtex: tp.ClassVar[str] = """
    @article{moralescervantes2025exploring,
        title={Exploring New Horizons: fNIRS and Machine Learning in Understanding PostCOVID-19},
        author={Morales-Cervantes, Antony and Herrera, Victor and Zamora-Mendoza, Blanca Nohem{\\'i} and Flores-Ram{\\'i}rez, Rogelio and L{\\'o}pez-Cano, Aaron A. and Guevara, Edgar},
        journal={Machine Learning and Knowledge Extraction},
        volume={7},
        number={4},
        pages={129},
        year={2025},
        doi={10.3390/make7040129},
        url={https://www.mdpi.com/2504-4990/7/4/129}
    }

    @misc{moralescervantes2025data,
        title={longCOVID-fNIRS-dataset},
        author={Morales-Cervantes, Antony and Herrera, Victor and Zamora-Mendoza, Blanca Noem{\\'i} and Flores-Ram{\\'i}rez, Rogelio and L{\\'o}pez-Cano, Aaron A. and Guevara, Edgar},
        year={2026},
        publisher={Zenodo},
        doi={10.5281/zenodo.16429864},
        url={https://doi.org/10.5281/zenodo.16429864}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.5281/zenodo.16429864"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 37 participants, 9 of them with post-COVID-19 "
        "condition, during unilateral finger tapping and rest"
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=74,
        num_subjects=37,
        num_events_in_query=21,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(44, 16535),
        frequency=25.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Zenodo(
            study=type(self).__name__,
            record_id="22215562",
            dset_dir=self.path,
            include=["BIDStarget.zip"],  # the record's other zip is analysis scripts
        ).download(overwrite=overwrite)

    @staticmethod
    def _bids_subject(timeline: dict[str, tp.Any]) -> str:
        return str(timeline["bids_label"])

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tree, (task, group) in _TREES.items():
            root = self.path / "download" / "BIDStarget" / tree / "bids_compatible"
            participants = pd.read_csv(root / "participants.tsv", sep="\t")
            for row in participants.itertuples():
                label = str(row.participant_id).removeprefix("sub-")
                recording = (
                    root / f"sub-{label}" / "nirs" / f"sub-{label}_task-{task}_nirs.snirf"
                )
                assert recording.exists(), f"missing recording: {recording}"
                yield dict(
                    subject=str(row.original_id),
                    task=task,
                    group=group,
                    bids_label=label,
                    bids_root=str(root.relative_to(self.path)),
                    extension=".snirf",
                )

    #: The placement of its flat drawing: the deposit's MNI table (AAL labels: MNI152)
    FNIRS_PLACEMENT: tp.ClassVar[fnirs_placement.Placement] = fnirs_placement.Placement(
        frame="mni152_cortex", coordinates=CHANNEL_COORDINATES
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: positions placed from the deposit's MNI table (FNIRS_PLACEMENT); v2: from 2 s
        self.version = f"placed-{fnirs_placement.PLACEMENT_VERSION}-tmin2"

    def _device_filepath(self, timeline: dict[str, tp.Any], fpath: Path) -> str:
        loader = study.SpecialLoader(
            method=self._load_raw,
            timeline=timeline,
            placement=fnirs_placement.PLACEMENT_VERSION,
            tmin=2.0,  # every recording starts with near-zero intensity samples
        )
        return loader.to_json()

    def _load_raw(
        self, timeline: dict[str, tp.Any], placement: str | None = None, tmin: float = 0.0
    ) -> mne.io.BaseRaw:
        """The SNIRF recording from ``tmin``; with ``placement`` (the events' loader
        argument), its flat drawing placed from the deposit's MNI table
        (:func:`~neuralfetch.utils.fnirs_placement.place`)."""
        fpath = self._get_bids_path(timeline).fpath
        raw = mne.io.read_raw_snirf(fpath, verbose="ERROR").crop(tmin=tmin)
        # midpoint, source, detector: cm stored as mm, except in LC_001's tapping
        # recording, which stores mm (30 mm separations once read)
        separation = np.median(
            [np.linalg.norm(ch["loc"][3:6] - ch["loc"][6:9]) for ch in raw.info["chs"]]
        )
        if separation < 0.01:
            for ch in raw.info["chs"]:
                ch["loc"][:9] *= 10.0
        if placement:
            fnirs_placement.place(raw, self.FNIRS_PLACEMENT)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording plus one ``Stimulus`` per tapping block.

        Field provenance:
            Fnirs.start                 # autoload: the first sample `_load_raw` keeps
            Fnirs.filepath              # method: `_load_raw` on the participant's
                                        #   `_nirs.snirf` from 2 s, optodes rescaled
            Fnirs.duration|frequency    # autoload: neuralset reads the SNIRF
            Stimulus.start|duration     # file: SNIRF stim groups, seconds from
                                        #   the first sample (`/nirs/data1/time[0]`
                                        #   is 0 in every tapping recording)
            Stimulus.description        # file: stim-group name, `L` or `R`
            Stimulus.code               # file: `_TAPPED_HAND[description]`
        """
        events = super()._load_timeline_events(timeline)
        # first_samp / sfreq of the raw `_load_raw` crops
        events["start"] = events["start"].where(events["type"] != "Fnirs", "auto")
        if timeline["task"] == "rest":
            marker = pd.DataFrame([dict(type="Stimulus", start=0.0)])
            recording = events[events["type"] != "Stimulus"]
            return pd.concat([recording, marker], ignore_index=True)
        events = events.drop_duplicates(
            subset=["type", "start", "description"], ignore_index=True
        )
        stimuli = events["type"] == "Stimulus"
        codes = events["description"].map(_TAPPED_HAND)
        unknown = set(events.loc[stimuli & codes.isna(), "description"])
        assert not unknown, f"unknown stim groups in {timeline['subject']}: {unknown}"
        events.loc[stimuli, "code"] = codes
        return events
