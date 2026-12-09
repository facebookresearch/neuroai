# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import pandas as pd

from neuralfetch import bids, download
from neuralset.events import study

logger = logging.getLogger(__name__)

# from the paper's section 2.1.4.2
_BLOCK_CODES: dict[int, str] = {
    1: "drawing alone",
    2: "first joint drawing",
    3: "second joint drawing",
    4: "collaborative activity",
}


class Moffat2026Longitudinal(download.OpenneuroMixin, bids.BidsFnirs):
    """InterGenSynchrony: fNIRS hyperscanning responses to solo and joint drawing.

    Both members of a dyad wear a mobile fNIRS cap while they draw alone, draw
    together, and solve a short collaborative activity, repeated weekly for six
    sessions. Dyads are either same-generation (two younger adults) or
    intergenerational (one younger and one older adult), so the release pairs a
    longitudinal within-dyad design with a between-dyad generation contrast.
    Participants are community-dwelling adults aged 18-35 and 69+.

    Experimental Design:
        - fNIRS recordings (52-channel, 4.98 Hz, Cortivision Photon Cap; 16
          sources / 10 detectors at 760 and 850 nm on a 10-5 cap, 8 short
          channels)
        - 122 participants (91 younger adults aged 18-35, 31 older adults aged
          69+) in 61 dyads: 30 same generation, 31 intergenerational
        - Up to 6 weekly sessions per participant, 723 usable runs
        - Paradigm: one ~28-minute recording per session holding four blocks
            * 5 min drawing alone, then two 5-min joint drawings on a shared
              sheet, then a 0.5-6 min collaborative activity that differs per
              session (sorting pastels, verbal fluency, jigsaw puzzle,
              alternative uses)
            * Participants were instructed not to talk during the drawings

    Notes:
        - ``_events.tsv`` marks each block with a 1 s trigger pulse, not its
          full span, so block durations are not recoverable from the events.
        - Three dyad-sessions were restarted mid-protocol and ship the first
          three blocks as ``run-01`` and the last as ``run-02``; two runs stop
          after the first block, and the two runs of dyad2010's second session
          record no trigger at all and are skipped.
        - Every recording carries its own sampling rate, 4.61-5.65 Hz around a
          4.98 Hz median, in both the SNIRF time vector and the ``_nirs.json``
          sidecar, so segments are only equal-length once an extractor pins a
          fixed ``frequency``.
        - The ``acq-dyad<NNNN>`` entity reaches the timelines as
          ``acquisition`` and identifies the dyad: it is the grouping unit for
          downstream splits, since the two members of a dyad share a recording
          session and a drawing. Ids 1001-1030 are same generation, 2001-2031
          intergenerational.
        - ``channels.tsv`` marks channels without a visible cardiac oscillation
          as bad; ``read_raw_bids`` applies them to ``raw.info["bads"]``.
        - ``sourcedata/`` ships the drawings, motion capture, coded behavior,
          self-report, and exit interviews (~78 GB) for the same sessions; only
          the dyad roster is downloaded here.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("InterGenSynchrony",)

    bibtex: tp.ClassVar[str] = """
    @article{moffat2026longitudinal,
        title={A longitudinal fNIRS hyperscanning dataset of same generation and intergenerational relationship development and collaboration},
        author={Moffat, Ryssa and Cross, Emily S.},
        journal={bioRxiv},
        year={2026},
        doi={10.64898/2026.06.26.734715},
        url={https://doi.org/10.64898/2026.06.26.734715}
    }

    @misc{moffat2026data,
        author={Moffat, Ryssa and Cross, Emily S.},
        title={InterGenSynchrony Dataset},
        year={2026},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds008192.v1.0.5},
        url={https://openneuro.org/datasets/ds008192}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds008192"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 122 participants drawing alone and with a partner "
        "over six weekly sessions in same generation and intergenerational dyads."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=723,
        num_subjects=122,
        num_events_in_query=5,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(52, 8484),
        frequency=4.975,
    )

    dataset_name: tp.ClassVar[str] = "ds008192"
    nworkers: tp.ClassVar[int] = 16

    def _download(self, overwrite: bool = False) -> None:
        download.Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            nworkers=self.nworkers,
            include=[
                "/sub-*/ses-*/nirs/*",
                "/participants.tsv",
                "/participants.json",
                "/dataset_description.json",
                "/README.md",
                "/sourcedata/hyperscanning/dyadList.csv",
                "/sourcedata/hyperscanning/dyadList.json",
            ],
        ).download(overwrite=overwrite)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for timeline in super().iter_timelines():
            events_path = self._find_events_tsv(self._get_bids_path(timeline).fpath)
            assert events_path is not None, f"no _events.tsv for {timeline}"
            if pd.read_csv(events_path, sep="\t").empty:
                logger.warning("Skipping %s: no trigger recorded", events_path.name)
                continue
            yield timeline

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Name the block each trigger opens, which ``_events.tsv`` leaves numeric.

        Field provenance:
            Fnirs.start                # constant: 0.0 (SNIRF recordings start at t=0)
            Fnirs.filepath             # file: SpecialLoader -> read_raw_bids, which
                                       #   applies channels.tsv bads + the optode montage
            Fnirs.duration|frequency   # autoload: neuralset reads the SNIRF
            Stimulus.start|duration    # file: nirs/*_events.tsv onset / duration
            Stimulus.code              # file: *_events.tsv trial_type
            Stimulus.description       # file: _BLOCK_CODES
            *.age_group                # file: participants.tsv age, "younger" (18-35)
                                       #   or "older" (69+)
            *.sex                      # file: participants.tsv sex, "F" / "M" (NaN for
                                       #   sub-146, "n/a" in the file)
        """
        events = super()._load_timeline_events(timeline)
        blocks = events["type"] == "Stimulus"
        codes = events.loc[blocks, "description"].astype(float).astype(int)
        unknown = sorted(set(codes) - set(_BLOCK_CODES))
        assert not unknown, f"trial_type {unknown} absent from _BLOCK_CODES: {timeline}"
        events["code"] = codes.reindex(events.index)
        events["description"] = codes.map(_BLOCK_CODES).reindex(events.index)
        participants = pd.read_csv(self._bids_root() / "participants.tsv", sep="\t")
        ages = dict(zip(participants["participant_id"], participants["age"]))
        age = int(ages[f"sub-{timeline['subject']}"])
        assert age <= 35 or age >= 69, f"age {age} outside the 18-35 / 69+ bands"
        events["age_group"] = "older" if age >= 69 else "younger"
        sexes = dict(zip(participants["participant_id"], participants["sex"]))
        events["sex"] = sexes[f"sub-{timeline['subject']}"]
        # `sample` and `value` restate start and trial_type in the raw's units.
        return events.drop(columns=["sample", "value"])
