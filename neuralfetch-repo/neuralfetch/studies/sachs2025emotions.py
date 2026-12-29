# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import csv
import json
import math
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import bids, download
from neuralset.events import study


class Sachs2025Emotions(download.OpenneuroMixin, bids.BidsFmri):
    """Music affective transitions: fMRI responses to commissioned instrumental music.

    Participants hear one version of each of two compositions. Reordered
    versions share motifs and are not independent songs.

    Experimental Design:
        - 3T Siemens Prisma fMRI recordings (TR = 1.5 seconds)
        - 43 released participants, two music runs per participant
        - Two compositions, each with 16 events and two reordered versions

    Data Format:
        - OpenNeuro BIDS: raw scanner-native BOLD, T1w anatomy and AP/PA field
          maps, no events.tsv
        - Whole-piece WAVs from OSF; headerless scan-order CSV from the authors'
          repository, giving the version heard in each run

    Notes:
        - Playback onset is Methods-derived (6 seconds), not hardware-logged.
          WAV duration is read from the file, without rounding or time stretching.
        - The paper analyzes 39 participants after technical, motion and ISC
          exclusions; this loader preserves all released music runs, not that QC set.
        - Movie functional-alignment runs (task-videvent) are not downloaded.
          Raw BOLD is not cleaned or registered; scoring requires preprocessing.
        - Raw BOLD is scanner-native. Registered products below download/ or
          derivatives/ are attached by the shared BIDS machinery, retaining all
          spaces/pipelines and reading their JSON StartTime independently.
        - Hold out composition/motif across versions and repetitions, not
          adjacent timepoints. Only whole-piece audio timing is onboarded.
        - License: CC0 covers the OpenNeuro data, but the OSF project hosting the
          WAVs (a57wu) sets none, so the study license is UNKNOWN.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{sachs2025emotions,
        title={Emotions in the Brain Are Dynamic and Contextually Dependent:
               Using Music to Measure Affective Transitions},
        author={Sachs, Matthew E. and Kozak, Mariusz S. and Ochsner, Kevin N.
                and Baldassano, Christopher},
        journal={eNeuro},
        volume={12},
        number={7},
        year={2025},
        doi={10.1523/ENEURO.0184-24.2025},
        url={https://pmc.ncbi.nlm.nih.gov/articles/PMC12243948/}
    }
    @misc{sachs2025data,
        title={Using Music to Measure Affective Transitions},
        author={Sachs, Matthew E. and Kozak, Mariusz S. and Ochsner, Kevin N.
                and Baldassano, Christopher},
        year={2025},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds006583.v1.0.0},
        url={https://openneuro.org/datasets/ds006583/versions/1.0.0}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds006583/versions/1.0.0"
    licence: tp.ClassVar[str] = "UNKNOWN"
    description: tp.ClassVar[str] = (
        "3T fMRI responses from 43 participants listening to commissioned music"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("nibabel", "soundfile")
    # The prepared copy: download plus fMRIPrep 25.1 derivatives (MNI, fsaverage5).
    # A bare download has 2 events in the query and only the "custom" space.
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=86,
        num_subjects=43,
        num_events_in_query=7,
        event_types_in_query={"Audio", "Fmri"},
        data_shape=(82, 82, 48, 607),
        frequency=0.667,
        fmri_spaces={
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "custom",
            "fsLR",
            "fsaverage5",
        },
    )

    dataset_name: tp.ClassVar[str] = "ds006583"

    _SCAN_ORDER: tp.ClassVar[tuple[str, str]] = (
        "https://raw.githubusercontent.com/sachsm53/music_events_rr/"
        "5f80e0fd9778a585aeedc9365417176da48bbe8a/musevent_scan_order_final.csv",
        "e5f73d173debf9587a539bb67ca77c9a90f501419b3137bdfa40fadbbf17ed06",
    )
    _AUDIO: tp.ClassVar[dict[str, tuple[str, str]]] = {
        "A1": (
            "6hefb",
            "8bf0f8f6f518a2e94c870e95a9779ebc533f277f316f50f049efd2bb9b8d6017",
        ),
        "A2": (
            "kd9hn",
            "4e9ab5e9475da256f409715252008b68f7e0bf7af28ea814a3560daf8345c1aa",
        ),
        "B1": (
            "5zery",
            "b2bd7afc9e3151fa341d76e03a76af1f8253740cc4da8c5f8644bd634626bd95",
        ),
        "B2": (
            "53jft",
            "3973db37ea18917f48c007b5d57a97fe536a1881aeb300a176943a4de718e611",
        ),
    }

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v1"  # v1: registered Fmri start at the acquisition onset

    def _download(self, overwrite: bool = False) -> None:
        """Music runs from OpenNeuro, then the scan order and the four WAVs."""
        # OpenNeuro first: its backend skips a download folder that already holds files
        download.Openneuro(
            study=self.dataset_name,
            dset_dir=self.path,
            exclude=["sub-*/func/*task-videvent*"],
            nworkers=self.nworkers,
        ).download(overwrite=overwrite)
        out = self.path / "download"
        url, digest = self._SCAN_ORDER
        csv_path = out / "musevent_scan_order_final.csv"
        jobs = [(url, csv_path, None, False, f"sha256:{digest}")]
        jobs += [
            (
                f"https://osf.io/download/{file_id}/",
                out / "stimuli" / f"{version}_fMRIMaster.wav",
                None,
                False,
                f"sha256:{digest}",
            )
            for version, (file_id, digest) in self._AUDIO.items()
        ]
        download.run_parallel(download.download_file, jobs, nworkers=len(jobs))

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Music runs, with the version heard from the scan-order CSV."""
        scan_order = self.path / "download" / "musevent_scan_order_final.csv"
        with scan_order.open(encoding="utf8") as stream:
            # headerless: sub-<label>, version of run 01, "rhap", version of run 02
            order = {
                row[0].removeprefix("sub-"): (row[1].upper(), row[3].upper())
                for row in csv.reader(stream)
            }
        for timeline in super().iter_timelines():
            if timeline["task"] != "musevent":
                continue
            versions = order[timeline["subject"]]
            if sorted(v[0] for v in versions) != ["A", "B"]:
                raise ValueError(f"Expected one version of each composition: {versions}")
            version = versions[int(timeline["run"]) - 1]
            yield dict(timeline, audio_version=version, composition=version[0])

    def _add_fmri_derivatives(
        self, timeline: dict[str, tp.Any], events: pd.DataFrame
    ) -> pd.DataFrame:
        """Attach available registered products, checking their time reference."""
        events = super()._add_fmri_derivatives(timeline, events)
        for index, row in events[events["type"] == "Fmri"].iterrows():
            if row.get("space", "custom") == "custom":
                continue
            path = Path(row["filepath"])
            metadata: dict[str, tp.Any] = {}
            for sidecar in reversed(
                bids.study._inherited_sidecars(path, "bold", "json", stop=self.path)
            ):
                metadata.update(json.loads(sidecar.read_text("utf8")))
            if not metadata:
                raise ValueError(f"Missing BIDS metadata for registered product: {path}")
            tr = float(metadata["RepetitionTime"])
            corrected = metadata.get("SliceTimingCorrected")
            if corrected is True and "StartTime" not in metadata:
                raise ValueError(f"Registered slice timing needs StartTime: {path}")
            if corrected not in (True, False):
                raise ValueError(f"Missing registered timing provenance: {path}")
            start = float(metadata.get("StartTime", 0.0))
            if tr != 1.5 or not math.isfinite(start) or not 0.0 <= start < tr:
                raise ValueError(
                    f"Invalid registered time reference: {path}, {start}, {tr}"
                )
            events.at[index, "frequency"] = 1.0 / tr
        return events

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Raw BOLD plus the whole-piece music, with scanner-relative timing.

        Field provenance:
            Fmri.*: inherited, raw scanner grid, RepetitionTime from the BIDS sidecar.
            Audio.start: Methods-derived 6 seconds, not measured playback logs.
            Audio.duration|frequency: autoload, actual WAV header.
            audio_version: file, scan-order CSV first/last columns -> runs 01/02.
            composition: inferred, A/B prefix groups reordered versions together.
        """
        version = timeline["audio_version"]
        audio = dict(
            type="Audio",
            start=6.0,
            filepath=str(
                self.path / "download" / "stimuli" / f"{version}_fMRIMaster.wav"
            ),
            modality="heard",
            onset_provenance="methods-derived",
            timing_source="10.1523/ENEURO.0184-24.2025",
        )
        events = super()._load_timeline_events(timeline)
        return pd.concat([events, pd.DataFrame([audio])], ignore_index=True)
