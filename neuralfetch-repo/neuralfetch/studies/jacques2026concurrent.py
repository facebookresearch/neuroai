# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsIeeg
from neuralfetch.utils import anatomy, data, dkt_crosswalk
from neuralset.events import study


class Jacques2026Concurrent(BidsIeeg):
    """Face-selective VOTC activity (FPVS SEEG, 140 participants): SEEG responses to periodic faces.

    Stereotactic EEG from 140 people with refractory epilepsy (University
    Hospital of Nancy) during fast periodic visual stimulation, used to show
    concurrent face-selective activity across the ventral occipito-temporal
    cortex.

    Experimental Design:
        - SEEG recordings (Micromed; 512 Hz for 126 participants, 500 or 256 Hz
          otherwise), 22160 contacts in total
        - 140 participants, one run each holding 1-10 stimulation sequences
        - Paradigm: natural images of objects at 6 Hz with a face as every fifth
          image (1.2 Hz), sequences of 50-70 s

    Data Format:
        - iEEG-BIDS (BrainVision float32, µV), NEMAR derivative of OSF ``2qzym``
          (Letswave 5 files)
        - Each run holds its sequences back to back (one BrainVision segment per
          sequence, from 2 s before onset to 2 s after the end); one timeline per
          sequence (``sequence``)
        - ``_events.tsv``: the Letswave trigger events as stored
        - Talairach coordinates and the authors' anatomical labels per contact in
          ``_electrodes.tsv``; the montage converts them to MNI (inverse mni2tal,
          ~few mm)
        - Regions: the authors' ``anatomy_sub_region`` (e.g. ``antMTG``, ``HIP``),
          crosswalked to DKT (``dkt_crosswalk.STUDY_DKT``), else the fsaverage
          ``aparc+aseg`` parcel nearest the MNI position

    Notes:
        - Only the authors' Letswave export exists, cut into sequences, so the
          signal jumps at sequence boundaries.
        - ``Stimulus.description`` is the raw trigger code; per the release README
          codes are meaningless for most participants (mostly one trigger per
          image) and some runs carry triggers for their first sequence only.
        - Triggers outside their ``sequence``'s segment are dropped (30,802 of
          115,553, every one in 36 runs): past the cut at the segment end, or with
          latencies overrunning the sequence.
        - Partly overlaps the 28 participants of Jonas et al. (2016, NEMAR
          nm000403; same lab and paradigm); the mapping is not released.
        - Holds all 37 participants of Lochy et al. (2018, nm000485), 2 of
          Volfart et al. (2020, nm000475) and 23 of Cerrahoglu et al. (2025,
          nm000498): same contact names, and Talairach positions where released.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000487",)
    bibtex: tp.ClassVar[str] = """
    @article{jacques2026concurrent,
        title={Concurrent category-selective neural activity across the ventral occipito-temporal cortex supports a non-hierarchical view of human visual recognition},
        author={Jacques, Corentin and Jonas, Jacques and Colnat-Coulbois, Sophie and Rossion, Bruno},
        journal={eLife},
        volume={15},
        year={2026},
        doi={10.7554/eLife.109640},
        url={https://doi.org/10.7554/eLife.109640}
    }

    @misc{jacques2025data,
        title={Concurrent category-selective neural activity across ventral visual cortex supports a non-hierarchical view of human visual recognition},
        author={Jacques, Corentin and Jonas, Jacques and Colnat-Coulbois, Sophie and Rossion, Bruno},
        publisher={OSF},
        year={2025},
        doi={10.17605/OSF.IO/2QZYM},
        url={https://osf.io/2qzym/}
    }
    """
    url: tp.ClassVar[str] = "https://nemar.org/dataset/nm000487"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "SEEG from 140 participants viewing 6 Hz object images with a face as "
        "every fifth image."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne_bids", "nemar-py>=0.3.1")
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=452,
        num_subjects=140,
        num_events_in_query=301,
        event_types_in_query={"Ieeg", "Stimulus"},
        data_shape=(103, 27649),
        frequency=512.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        # ~11.2 GB; sourcedata/ (Letswave copies, ~7.2 GB) skipped
        download.Nemar(
            study="nm000487", dset_dir=self.path, exclude=["sourcedata/**"]
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)

    def _bids_root(self) -> Path:
        # DatasetType "derivative": skipped by the raw-root scan
        return self.path / "download" / "nm000487"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for tl in super().iter_timelines():
            bounds, _ = data.brainvision_segments(self._get_bids_path(tl).fpath)
            for sequence in range(1, len(bounds)):
                yield {**tl, "sequence": sequence}

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = super()._load_raw(timeline)
        bp = self._get_bids_path(timeline)
        tsv = bp.fpath.parent / f"sub-{bp.subject}_space-Talairach_electrodes.tsv"
        electrodes = pd.read_csv(tsv, sep="\t", index_col="name")
        xyz = electrodes[list("xyz")].dropna()
        mni = anatomy.talairach_to_mni(xyz.to_numpy()) * 1e-3
        montage = mne.channels.make_dig_montage(
            ch_pos=dict(zip(xyz.index, mni)), coord_frame="mni_tal"
        )
        raw.set_montage(montage, on_missing="ignore", verbose="ERROR")
        regions = anatomy.channel_regions(
            raw,
            anatomy.fsaverage_parcellation(self.path),
            labels=electrodes.anatomy_sub_region.to_dict(),
            candidates=dkt_crosswalk.STUDY_DKT["Jacques2026Concurrent"],
        )
        return anatomy.set_channel_regions(raw, regions)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        events = super()._load_timeline_events(timeline)
        bounds, sfreq = data.brainvision_segments(self._get_bids_path(timeline).fpath)
        sequence = timeline["sequence"]
        start, stop = bounds[sequence - 1], bounds[sequence]
        stim = events.type == "Stimulus"
        inside = (events.sequence == sequence) & events.start.between(
            start, stop, inclusive="left"
        )
        events = events[~stim | inside].drop(columns="sequence")
        stim = events.type == "Stimulus"
        events.loc[stim, "start"] -= start
        device = events.type == self.device
        events.loc[device, "offset"] = start
        events.loc[device, "duration"] = stop - start
        events.loc[device, "frequency"] = sfreq
        # an all-numeric trial_type column parses as float
        codes = events.description.astype(str).str.removesuffix(".0")
        events["description"] = codes.where(stim, events.description)
        events.loc[stim, "duration"] = 0.0
        return events.drop_duplicates(subset=["type", "start", "description"])
