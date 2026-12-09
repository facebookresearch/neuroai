# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsMeg
from neuralset import utils as nutils
from neuralset.events import study


class Teichmann2022Nature(BidsMeg):
    """Dynamic occlusion MEG (ds004011): objects moving in and out of sight.

    Participants fixated while a small abstract shape moved along an invisible
    circular trajectory around fixation. In occlusion runs it slid behind
    background-colored occluders in two quadrants and re-emerged; in
    disappearance runs it grew in, moved one quadrant and shrank away; in
    unpredictable-position runs it flashed at random positions on the circle.

    Experimental Design:
        - MEG recordings (CTF-275, 271 axial gradiometers + 28 references,
          1200 Hz, 60 Hz power line)
        - 22 participants (27 recruited, 5 excluded by the authors and not
          shipped), 1 session of 6 blocks
        - Each block (one BIDS run) holds, in fixed order, a disappearance
          run (~3 min), an unpredictable-position run (2 x ~40 s) and an
          occlusion run (~6 min)
        - Paradigm: shape (2 abstract shapes, inverted U and inverted T) x
          luminance (black / white) x direction (clockwise /
          counter-clockwise) x start position (4 diagonal positions)
            * Occlusion / disappearance: 96 trials per run plus 14-19 target
              trials (a striped object flashed for 100 ms, button press)
            * Unpredictable position: 2 x 256 flashes (33 ms, 133 ms SOA) at
              64 positions, plus 1-3 targets each surrounded by 7 fillers

    Data Format:
        - CTF ``.ds`` filesets; ``_events.tsv`` onsets are the parallel-port
          trigger at trial (dynamic runs) or flash (unpredictable runs) onset
        - ``value`` is a 9-digit code: block, condition, shape, luminance,
          direction, target, accuracy / press, position (2 digits)

    Notes:
        - Every recording has an all-zero ``SCLK01`` system clock, on which
          ``read_raw_ctf`` finds no valid sample; it is ignored on read.
        - Recordings last 12-15 min, except sub-21 to sub-27 (25 min, with the
          same trials followed by idle recording).
        - The photodiode (``UADC016``) rises a median ~36 ms after the
          trigger; onsets are kept at the trigger.
        - Which of ``object_shape`` 1 / 2 is the inverted U is not documented
          in the deposit.
        - ``position`` is the start position (1-4) in dynamic runs and the
          flash position (1-64) in unpredictable runs; ``direction`` is None
          in unpredictable runs.
        - ``correct`` is the target-detection accuracy in dynamic runs (no
          press on non-target trials counts as correct) and whether a press
          followed in unpredictable runs.
        - ``target`` is ``padding`` for the fillers around unpredictable-run
          targets.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("ds004011",)
    bibtex: tp.ClassVar[str] = """
    @article{teichmann2022nature,
        title={The nature of neural object representations during dynamic occlusion},
        author={Teichmann, Lina and Moerel, Denise and Rich, Anina N. and Baker, Chris I.},
        journal={Cortex},
        volume={153},
        pages={66--86},
        year={2022},
        doi={10.1016/j.cortex.2022.04.009},
        url={https://doi.org/10.1016/j.cortex.2022.04.009}
    }
    @misc{teichmann2022data,
        author={Teichmann, Lina and Moerel, Denise and Rich, Anina and Baker, Chris},
        title={The nature of neural object representations during dynamic occlusion},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds004011.v1.0.3},
        url={https://openneuro.org/datasets/ds004011}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004011"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "MEG recordings (CTF-275) from 22 participants viewing abstract shapes "
        "moving on a circular path, occluded or disappearing."
    )
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=132,
        num_subjects=22,
        num_events_in_query=801,
        event_types_in_query={"Meg", "Stimulus"},
        data_shape=(299, 907200),
        frequency=1200.0,
    )

    _CONDITIONS: tp.ClassVar[dict[str, str]] = {
        "1": "disappearance",
        "2": "unpredictable",
        "3": "occlusion",
    }
    _LUMINANCE: tp.ClassVar[dict[str, str]] = {"1": "black", "2": "white"}
    _DIRECTIONS: tp.ClassVar[dict[str, str | None]] = {
        "0": None,
        "1": "clockwise",
        "2": "counterclockwise",
    }
    _TARGETS: tp.ClassVar[dict[str, str]] = {"0": "no", "1": "yes", "2": "padding"}

    def _download(self, overwrite: bool = False) -> None:
        # derivatives (63 GB of preprocessed epochs) are skipped
        download.S3(
            study="ds004011",
            bucket="openneuro.org",
            prefix="ds004011/",
            dset_dir=self.path,
            include=[
                "dataset_description.json",
                "participants.tsv",
                "participants.json",
                "README",
                "CHANGES",
                "sub-*/meg/*",
                "sub-*/*_scans.tsv",
                "sourcedata/beh/*",
            ],
            nworkers=16,
        ).download(overwrite=overwrite)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self._get_bids_path(timeline).fpath
        with nutils.ignore_all():
            raw = mne.io.read_raw_ctf(
                fpath, system_clock="ignore", clean_names=True, verbose="ERROR"
            )
        raw.info["line_freq"] = 60.0
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        assert fpath.exists(), f"missing recording {fpath}"
        device = dict(
            type="Meg", start=0.0, filepath=self._device_filepath(timeline, fpath)
        )
        events_tsv = self._find_events_tsv(fpath)
        assert events_tsv is not None, f"no _events.tsv for {fpath}"
        df = pd.read_csv(events_tsv, sep="\t", dtype={"value": str}, encoding="utf-8-sig")
        codes = df["value"]
        assert codes.str.fullmatch(r"\d{9}").all(), f"unexpected codes in {events_tsv}"
        stim = pd.DataFrame(
            dict(
                type="Stimulus",
                start=df["onset"],
                duration=0.0,
                code=codes.astype(int),
                description=df["trial_type"],
                condition=codes.str[1].map(self._CONDITIONS),
                object_shape="shape" + codes.str[2],
                luminance=codes.str[3].map(self._LUMINANCE),
                direction=codes.str[4].map(self._DIRECTIONS),
                target=codes.str[5].map(self._TARGETS),
                correct=codes.str[6] == "1",
                position=codes.str[7:].astype(int),
            )
        )
        assert stim["condition"].notna().all() and stim["luminance"].notna().all()
        return pd.concat([pd.DataFrame([device]), stim], ignore_index=True)
