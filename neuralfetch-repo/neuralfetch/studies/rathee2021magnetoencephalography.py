# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset.events import study

logger = logging.getLogger(__name__)


class Rathee2021Magnetoencephalography(BidsMeg):
    """MEG-BCI (MI/CI): MEG responses during motor and cognitive imagery tasks.

    306-channel MEG dataset recorded from 17 healthy adults performing four
    mental-imagery BCI tasks (hand imagery, feet imagery, word generation
    imagery, and subtraction imagery) over two sessions on different days.

    Experimental Design:
        - MEG recordings (Elekta Neuromag 306-channel: 102 magnetometers and
          204 planar gradiometers, 1000 Hz, 0.01-300 Hz online filter)
        - 17 participants
        - 2 sessions per participant on separate days
        - Paradigm: visual-cue motor and cognitive imagery
            * 4 imagery classes: Hand (trigger 4), Feet (trigger 8),
              Word generation (trigger 16), Subtraction (trigger 32)
            * 50 trials per class per session (200 trials per session)
            * Trial timing: 2 s rest + 5 s imagery + 1.5-2 s ITI
            * Stimulus language: English

    Notes on event normalization:
        The BIDS conversion is inconsistent across subjects: some sessions
        contain only the curated 4/8/16/32 imagery triggers, others contain
        raw STI101 trigger-channel values where the imagery class is OR-ed
        with the rest/cue lines (yielding 5/9/17/33 or 6/10/18/34), and some
        contain both. There are also occasional value=255 file markers and a
        handful of stimulus events that occur before the MEG window starts
        (Elekta `first_samp` offset). To produce a uniform stimulus stream
        per timeline, ``_load_timeline_events`` keeps only the imagery
        triggers, maps their value to a canonical class code (0=Hand,
        1=Feet, 2=WordGen, 3=Subtraction) stored in ``code``, sets the
        ``description`` to the corresponding imagery class name, and drops
        events whose start falls before the MEG event window.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("MEG-BCI",)
    bibtex: tp.ClassVar[str] = """
    @article{rathee2021magnetoencephalography,
        title={A magnetoencephalography dataset for motor and cognitive imagery-based brain-computer interface},
        author={Rathee, Dheeraj and Raza, Haider and Roy, Sujit and Prasad, Girijesh},
        journal={Scientific Data},
        volume={8},
        number={1},
        pages={120},
        year={2021},
        doi={10.1038/s41597-021-00899-7},
        url={https://www.nature.com/articles/s41597-021-00899-7}
    }
    @misc{rathee2021data,
        author={Rathee, Dheeraj and Raza, Haider and Roy, Sujit and Prasad, Girijesh},
        title={A magnetoencephalography dataset for motor and cognitive imagery BCI},
        year={2021},
        doi={10.6084/m9.figshare.c.5101544},
        url={https://doi.org/10.6084/m9.figshare.c.5101544},
        publisher={figshare}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.6084/m9.figshare.c.5101544"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "MEG recordings from 17 participants performing motor and cognitive "
        "imagery BCI tasks (hand, feet, word generation, subtraction)"
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=34,
        num_subjects=17,
        num_events_in_query=201,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(306, 1973000),
        frequency=1000.0,
    )

    # trigger value -> dense class label; keys cover the three encoding
    # conventions used across the 34 MEG-BIDS sessions
    _IMAGERY_CODE_MAP: tp.ClassVar[dict[int, int]] = {
        4: 0,
        5: 0,
        6: 0,  # Both Hand Imagery
        8: 1,
        9: 1,
        10: 1,  # Both Feet Imagery
        16: 2,
        17: 2,
        18: 2,  # Word Generation Imagery
        32: 3,
        33: 3,
        34: 3,  # Subtraction Imagery
    }
    _IMAGERY_DESCRIPTION_MAP: tp.ClassVar[dict[int, str]] = {
        0: "Both Hand Imagery",
        1: "Both Feet Imagery",
        2: "Word Generation Imagery",
        3: "Subtraction Imagery",
    }

    def _download(self, overwrite: bool = False) -> None:
        dl_dir = self.path / "download"
        zip_path = dl_dir / "MEG_BIDS.zip"
        if (dl_dir / "MEG_BIDS").exists() and not overwrite:
            return
        if not zip_path.exists():
            download.Figshare(study="14176652", dset_dir=self.path).download(
                overwrite=overwrite
            )
        download.extract_zip(zip_path, destination=dl_dir, remove_after=True)

    def _bids_root(self) -> Path:
        return self.path / "download" / "MEG_BIDS"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        # not the _BidsMne default: first_samp is 7-1595 s here, and the BIDS
        # event encoding varies across subjects
        bp = self._get_bids_path(timeline)
        fpath = bp.fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")

        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,
                    start="auto",
                    filepath=self._device_filepath(timeline, fpath),
                )
            ]
        )

        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is None:
            return device_row

        bids_events = self._parse_bids_events(events_tsv)
        normalised = self._normalise_imagery_events(bids_events)
        if not normalised.empty and "start" in normalised.columns:
            # events.tsv onsets are relative to the first data sample; the device
            # row is absolute (start="auto"), so shift onto the same axis
            first_time = self._raw_first_time(fpath)
            normalised["start"] = (
                pd.to_numeric(normalised["start"], errors="coerce") + first_time
            )
        return pd.concat([device_row, normalised], ignore_index=True)

    def _normalise_imagery_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """Keep imagery triggers, remap to canonical 4-class codes/descriptions."""
        if "value" not in events.columns:
            return events
        values = events["value"]
        imagery_mask = values.isin(self._IMAGERY_CODE_MAP)
        out = events.loc[imagery_mask].copy()
        codes = out["value"].map(self._IMAGERY_CODE_MAP).astype("int64")
        out["code"] = codes
        out["description"] = codes.map(self._IMAGERY_DESCRIPTION_MAP)
        return out.reset_index(drop=True)
