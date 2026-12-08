# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from functools import lru_cache
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset.events import study

logger = logging.getLogger(__name__)


class Fadeev2024Attenuated(download.OpenneuroMixin, BidsMeg):
    """Vowel perception MEG study (ds005234): MEG responses to synthetic vowel-like sounds in children with autism spectrum disorders and typically developing children.

    Children with autism spectrum disorders (ASD) and typically developing
    (TD) children passively listened to synthetic vowel-like sounds while
    watching a silent video. The paradigm contrasts periodicity and formant
    structure (vowels vs. non-vowels, periodic vs. non-periodic) to probe
    early cortical processing of vowel features.

    Experimental Design:
        - MEG recordings (Elekta VectorView Neuromag 306-channel, 1000 Hz, 0.1-330 Hz inbuilt filters)
        - 74 participants (35 ASD, 39 TD; ages ~7-13 years)
        - 1 session, 3 runs of ~9 minutes each (some participants have a different number of runs)
        - Paradigm: Passive listening while watching a silent video of choice
            * 4 stimulus classes (270 trials each, 1080 trials total per participant):
              periodic vowels (`dv`), non-periodic vowels (`rv`),
              periodic non-vowels (`mp`), non-periodic non-vowels (`mr`)
            * Stimuli: 812 ms each (10 ms rise/fall), 90 dB SPL, ISI 500-800 ms
            * Stimulus language: vowel-like sounds (Russian-context study; non-linguistic)

    Notes:
        - Population is children, not healthy adults; both ASD and TD groups
          are present. The `participants.tsv` `group` value is carried on the
          device row as ``diagnosis`` (``"asd"`` / ``"td"``); stimulus rows
          leave it unset.
        - T1w anatomical MRI and FreeSurfer derivatives are available under
          `derivatives/freesurfer/` but are not loaded by this class.
        - Run count varies across participants depending on subject tolerance.
        - 226 of the 228 `task-vowels` runs are exposed. sub-K0063 run-02 and
          run-03 are corrupt in the published dataset (truncated FIF tag
          directory, so MNE raises "buffer size must be a multiple of element
          size"); re-downloading yields byte-identical files. Both are skipped
          via `_SKIP_RUNS`, and sub-K0063 keeps its readable run-01.
    """

    bibtex: tp.ClassVar[str] = """
    @article{fadeev2024attenuated,
        title={Attenuated processing of vowels in the left temporal cortex predicts speech-in-noise perception deficit in children with autism},
        author={Fadeev, Kirill A and Romero Reyes, Ilacai V and Goiaeva, Dzerassa E and Obukhova, Tatiana S and Ovsiannikova, Tatiana M and Prokofyev, Andrey O and Rytikova, Anna M and Novikov, Artem Y and Kozunov, Vladimir V and Stroganova, Tatiana A and others},
        journal={Journal of Neurodevelopmental Disorders},
        volume={16},
        number={1},
        pages={67},
        year={2024},
        publisher={Springer}
    }
    @misc{fadeev2024data,
        author={Fadeev, Kirill A. and Romero Reyes, Ilacai V. and Goiaeva, Dzerassa D. and Obukhova, Tatyana S. and Ovsiannikova, Tatyana M. and Prokofyev, Andrey O. and Rytikova, Anna M. and Novikov, Artyom Y. and Kozunov, Vladimir V. and Stroganova, Tatyana A. and Orekhova, Elena V.},
        title={Perception of vowel sounds in children with autism spectrum disorders and typically developing children (MEG/ERF study)},
        year={2024},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds005234.v2.2.0},
        url={https://openneuro.org/datasets/ds005234/versions/2.2.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005234/versions/2.2.0"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG recordings from 74 children (35 with autism spectrum disorders, "
        "39 typically developing) passively listening to synthetic vowel-like sounds."
    )

    dataset_name: tp.ClassVar[str] = "ds005234"

    # BIDS trial_type prefix -> dense class label for ``Stimulus.code``
    _STIM_CLASS_CODE: tp.ClassVar[dict[str, int]] = {
        "dv": 0,  # periodic vowels
        "rv": 1,  # non-periodic vowels
        "mp": 2,  # periodic non-vowels
        "mr": 3,  # non-periodic non-vowels
    }

    # (subject, run) unreadable upstream; see Notes
    _SKIP_RUNS: tp.ClassVar[frozenset[tuple[str, str]]] = frozenset(
        {("K0063", "02"), ("K0063", "03")}
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=226,
        num_subjects=74,
        num_events_in_query=361,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(306, 690000),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        # skip derivatives/: unused, ~70 GB, and its sub-Z446 entry 404s the whole download
        download.Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            exclude=["derivatives/*"],
        ).download(overwrite=overwrite)

    @classmethod
    @lru_cache(maxsize=8)
    def _participants_table(cls, bids_root: Path) -> pd.DataFrame:
        """Load ``participants.tsv``, indexed by stripped subject id."""
        df = pd.read_csv(bids_root / "participants.tsv", sep="\t")
        df["subject"] = df["participant_id"].str.removeprefix("sub-")
        return df.set_index("subject")

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            if (tl["subject"], tl.get("run")) in self._SKIP_RUNS:
                logger.warning(
                    "Skipping upstream-corrupt recording sub-%s run-%s",
                    tl["subject"],
                    tl.get("run"),
                )
                continue
            yield tl

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        # not the _BidsMne default: first_samp > 0 here, so a start=0.0 device
        # row is rejected by the Meg event validator
        bp = self._get_bids_path(timeline)
        fpath = bp.fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")

        participants = self._participants_table(self._bids_root())
        diagnosis = participants.loc[timeline["subject"], "group"]
        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,
                    start="auto",
                    filepath=self._device_filepath(timeline, fpath),
                    diagnosis=diagnosis,
                )
            ]
        )

        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is None:
            return device_row

        bids_events = self._parse_bids_events(events_tsv)
        # events.tsv onsets are relative to the first data sample; the device
        # row is absolute (start="auto"), so shift onto the same axis
        if not bids_events.empty and "start" in bids_events.columns:
            first_time = self._raw_first_time(fpath)
            bids_events["start"] = (
                pd.to_numeric(bids_events["start"], errors="coerce") + first_time
            )

        # trial_type is '<class>/<vowel-or-id>', e.g. 'dv/a', 'mp/2'
        if "description" in bids_events.columns:
            stim_class = bids_events["description"].str.split("/").str[0]
            bids_events["stim_class"] = stim_class
            bids_events["code"] = (
                stim_class.map(self._STIM_CLASS_CODE).fillna(-100).astype("int64")
            )

        return pd.concat([device_row, bids_events], ignore_index=True)
