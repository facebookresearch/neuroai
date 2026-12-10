# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import typing as tp

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset.events import study

logger = logging.getLogger(__name__)


class Pirrung2025Hypoactivation(download.OpenneuroMixin, BidsMeg):
    """MEG Major Depression & Probabilistic Learning Task (ds005356): MEG
    responses to reward feedback in major depressive disorder.

    Adults meeting SCID criteria for major depressive disorder (MDD) or for no
    Axis I disorder (controls) performed the training phase of a probabilistic
    selection task in the MEG; "Correct" / "Incorrect" feedback after each
    choice elicits the reward positivity analyzed in the paper.

    Experimental Design:
        - MEG recordings (Elekta Neuromag 306-channel, 1000 Hz, 0.1-330 Hz,
          continuous HPI; 71 or 125 concurrent EEG channels, unused in the
          paper)
        - 85 participants on disk (47 MDD, 38 controls per the deposit's
          ``Code/MEG MDD IDs and Quex.xlsx``); paper: 43 MDD, 38 controls with
          usable MEG
        - 1 session, 1 run (~20 min); long runs ship as two FIF splits
        - Paradigm: probabilistic selection task, training phase
            * 3 symbol pairs (AB 80/20, CD 70/30, EF 60/40 % reward), 40 trials
              each per presentation side (240 trials)
            * cue (up to 4 s), button press, 300-500 ms, then "Correct" (win)
              or "Incorrect" (loss) feedback for 1 s; misses show "No Response"
            * ~57 % win, ~43 % loss feedback across participants

    Notes:
        - ``participants.tsv`` has no group column and its sex/age columns are
          placeholders (all but one "M", ages 0-22). Diagnosis, sex and age
          come from the xlsx instead, joined on URSI = subject id minus
          ``M87100000`` (all 85 subjects match; its sex counts match the
          paper). Five xlsx MDD rows have no MEG.
        - Three subject folders hold an exact copy of another folder's
          recording (identical MEG data and FIF header, opposite group label):
          M87103557 = M87103382, M87146538 = M87146411, M87143893 = M87142864.
          The FIF header names M87103382 and M87146411 as the participant, so
          those keep their (control) label and the copies are skipped. The
          M87142864 recording's header names M87176537 and vice versa (both
          MDD, so the label holds either way); M87143893 is skipped.
        - Group is confounded with acquisition period: the xlsx ``Scanner``
          flag splits recordings into 2019-07..2020-03 (22 controls, 16 MDD)
          and 2020-10..2022-10 (16 controls, 31 MDD); sex also differs (MDD
          35/52 female, controls 21/38).
        - sub-M87144409 ships no ``_events.tsv`` and is skipped;
          sub-M87134159 has only 4 feedback events (trigger loss). 81
          participants remain (45 MDD, 36 controls).
        - Feedback rows carry ``feedback`` (``win`` / ``loss`` / ``none``);
          ``code`` is 1 for win, 0 for loss and -100 on other rows.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()

    bibtex: tp.ClassVar[str] = """
    @article{pirrung2025hypoactivation,
        title={Hypoactivation of the Ventromedial Frontal Cortex in Major Depressive Disorder: A Magnetoencephalography Study of the Reward Positivity},
        author={Pirrung, Christopher J. H. and Singh, Garima and Hogeveen, Jeremy and Quinn, Davin and Cavanagh, James F.},
        journal={Biological Psychiatry: Cognitive Neuroscience and Neuroimaging},
        volume={10},
        number={7},
        pages={750--758},
        year={2025},
        doi={10.1016/j.bpsc.2024.11.002},
        url={https://doi.org/10.1016/j.bpsc.2024.11.002}
    }
    @misc{cavanagh2025data,
        author={Cavanagh, James F.},
        title={MEG: Major Depression \\& Probabilistic Learning Task},
        year={2025},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds005356.v1.5.0},
        url={https://openneuro.org/datasets/ds005356/versions/1.5.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005356/versions/1.5.0"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG recordings from 85 adults (major depressive disorder and controls) "
        "receiving win/loss feedback in a probabilistic selection task."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("openpyxl",)

    dataset_name: tp.ClassVar[str] = "ds005356"

    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=81,
        num_subjects=81,
        num_events_in_query=480,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(306, 1355000),
        frequency=1000.0,
    )

    _GROUP_MAP: tp.ClassVar[dict[str, str]] = {
        "CTL": "healthy",
        "MDD": "major_depressive_disorder",
    }
    _URSI_OFFSET: tp.ClassVar[int] = 87100000

    # copies of another folder's recording, and the one run without events; see Notes
    _SKIP_SUBJECTS: tp.ClassVar[frozenset[str]] = frozenset(
        {"M87103557", "M87146538", "M87143893", "M87144409"}
    )

    _FEEDBACK: tp.ClassVar[dict[str, str]] = {
        "FB/win": "win",
        "FB/loss": "loss",
        "FB/noFB": "none",
    }

    def _download(self, overwrite: bool = False) -> None:
        # Code/anat: T1s outside BIDS, unused
        download.Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            exclude=["Code/anat/*"],
        ).download(overwrite=overwrite)

    @functools.cached_property
    def _demographics(self) -> dict[str, dict[str, tp.Any]]:
        """Diagnosis, sex and age per subject id, from the deposit's xlsx."""
        xlsx = self._bids_root() / "Code" / "MEG MDD IDs and Quex.xlsx"
        assert xlsx.exists(), f"missing group table {xlsx}; re-run download()"
        df = pd.read_excel(xlsx)
        df.columns = df.columns.str.strip()
        records: dict[str, dict[str, tp.Any]] = {}
        for _, row in df.iterrows():
            subject = f"M{int(row['URSI']) + self._URSI_OFFSET}"
            records[subject] = dict(
                diagnosis=self._GROUP_MAP[row["Group"].strip()],
                sex=row["Sex"].strip(),
                age=int(row["Age"]),
            )
        return records

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            # split-02 is read through split-01
            if tl.get("file_split") not in (None, "01"):
                continue
            if tl["subject"] in self._SKIP_SUBJECTS:
                continue
            yield {**tl, **self._demographics[tl["subject"]]}

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Meg row plus one Stimulus row per BIDS event.

        Field provenance:
            Meg.start           # file: "auto" -> raw.first_samp / sfreq
            Stimulus.start      # file: events.tsv onset + raw.first_time
            Stimulus.description # file: events.tsv trial_type (cue/AB, FB/win, ...)
            Stimulus.feedback   # file: trial_type FB/<win|loss|noFB>
            Stimulus.code       # constant: win=1, loss=0, else -100 (ignored)
        """
        bp = self._get_bids_path(timeline)
        fpath = bp.fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        # not the _BidsMne default: first_samp > 0, so start="auto"
        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,
                    start="auto",
                    filepath=self._device_filepath(timeline, fpath),
                )
            ]
        )
        events_tsv = bp.copy().update(split=None, suffix="events", extension=".tsv").fpath
        assert events_tsv.exists(), f"missing {events_tsv}"
        events = self._parse_bids_events(events_tsv)
        # BAD_ACQ_SKIP: acquisition gaps, not stimuli
        events = events[~events["description"].str.startswith("BAD")]
        events["start"] = events["start"].astype(float) + self._raw_first_time(fpath)
        events["feedback"] = events["description"].map(self._FEEDBACK)
        events["code"] = (
            events["feedback"].map({"win": 1, "loss": 0}).fillna(-100).astype(int)
        )
        return pd.concat([device_row, events], ignore_index=True)
