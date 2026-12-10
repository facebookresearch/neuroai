# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
import typing as tp
import zipfile
from pathlib import Path

import h5py
import pandas as pd

from neuralfetch import download
from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs
from neuralfetch.utils.fnirs_placement import Placement
from neuralset.events import study

#: The release's single archive.
_ARCHIVE = "https://www.nitrc.org/frs/download.php/23109/EEG_NIRS_FES.zip"
#: The BIDS root inside the archive (and under ``download/``).
_ROOT = "EEG_NIRS_FES/FES-BIDS"
#: Archive members loaded: the root sidecars and the ``nirs`` folders (no EEG,
#: no ``derivatives/homer`` .mat files).
_MEMBERS = re.compile(rf"{_ROOT}/([^/]+|sub-[^/]+/ses-[^/]+/nirs/[^/]+)")
#: ``events.tsv`` ``trial_type`` -> description.
_DESCRIPTIONS: dict[str, str] = {
    "Rest": "rest",
    "Left Hand MI": "left_hand",
    "Right Hand MI": "right_hand",
}


class Mokienko2026Eeg(_OpenNeuroNemarFnirs):
    """EEG_NIRS_FES: fNIRS responses to left- and right-wrist motor imagery with functional electrical stimulation feedback.

    Participants control a real-time three-class brain-computer interface (rest,
    left- or right-wrist motor imagery) whose feedback is functional electrical
    stimulation (FES) of the cued wrist's extensors. In a blind randomized
    comparison, the FES of one group is driven by an EEG classifier and that of
    the other by a hybrid EEG-fNIRS classifier; both groups wear the same EEG-fNIRS
    cap.

    Experimental Design:
        - fNIRS recordings (NIRx, 16 sources and 8 detectors, 760 and 850 nm,
          24 source-detector pairs (20 in 14 recordings), 12.5 Hz (3.9 Hz in 4
          recordings)), HbO and HbR as released, around C3 and C4
        - 16 participants
        - 5 BCI-FES sessions over 3 visits (1 + 2 + 2): 69 recordings, one per
          session with fNIRS
        - Paradigm: cued kinesthetic motor imagery of left or right wrist
          extension, alternating with rest (``left_hand``, ``right_hand``,
          ``rest``)
            * 7 blocks of 4 trials per session, each trial a rest period then
              an imagery period (2 trials per wrist per block), each period cued
              1.5 s ahead: 28 rest and 28 imagery periods of 8.8-9.2 s
            * FES of the cued wrist ramps up (16 mA/s) while the classifier
              recognizes the cued imagery and down otherwise; none during rest.
              The classifiers are trained after the first block of each session
              (no FES during it)

    Notes:
        - Loads the release's SNIRF files only (``FES-BIDS/sub-*/ses-*/nirs``):
          not the simultaneous 21-channel EEG (EDF) nor the Homer ``.mat``
          derivatives. ``_download`` extracts these members (0.2 GB) from the
          release's single archive (0.48 GB).
        - The release has EEG for 80 sessions and fNIRS for 69: none for the
          last 2 sessions of N02 and N03, the last 4 of N04 and the first 3 of
          N05. N01 has 4 sessions and N14 6 (the paper: 5 each). Participant
          labels N07 and N12 are not in the release.
        - Which participants' FES the hybrid classifier drove is not in the
          release.
        - HbO and HbR are kept as released, in the SNIRF ``dataUnit`` ``M``,
          though their median channel standard deviation (1.1e-3 HbO, 5.5e-4
          HbR) is about 1000 times usual concentration changes in M; the release
          states no scale or path-length factor.
        - Each SNIRF file stores its data block as ``/nirs1``, which MNE does not
          open: it is read through a copy naming it ``/nirs``
          (``prepare/snirf``). Recording dates are not in the files (MNE sets
          2000-01-01).
        - Stimuli are the ``_events.tsv`` rows (the SNIRF stimuli, each stored
          twice in the file). ``description`` maps the release's ``trial_type``
          (``Rest``, ``Left Hand MI``, ``Right Hand MI``); ``code`` keeps its
          ``value`` (1, 2, 3).
        - Emitters 1, 3, 4, 5 or 10 failed in some sessions and the others were
          moved to keep as many channels as possible: the files hold 3 probe
          layouts (41, 14 and 14 recordings) and 30 source-detector pair names,
          one of which (``S15_D8``) stands for two sites (in the 14 recordings
          of one layout).
        - Positions: the release's flat 2-D drawing (z = 0, labeled mm but
          spanning about 1.6 mm), not anatomical positions. The recordings carry
          instead its placement around C3 and C4, where the paper's Fig. 1b
          places the channels (``FNIRS_PLACEMENT``).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("EEG_NIRS_FES",)
    bibtex: tp.ClassVar[str] = """
    @article{mokienko2026eeg,
        title={EEG vs. Hybrid EEG--fNIRS BCI for FES Control in Healthy Subjects: A Blind Randomized Study and an Open Dataset},
        author={Mokienko, Olesya and Lukyanov, Evgeniy and Kim, Leonid and Isaev, Mikhail and Gabuzov, Gregory and Bobrov, Dmitry and Lyukmanov, Roman and Suponeva, Natalia and Ustinova, Ksenia and Bobrov, Pavel},
        journal={Sensors},
        volume={26},
        number={17},
        pages={5617},
        year={2026},
        doi={10.3390/s26175617},
        url={https://doi.org/10.3390/s26175617}
    }

    @misc{isaev2026data,
        title={A Multiple Session Dataset of NIRS+EEG Recordings From Healthy Subjects Controlling Brain--Computer Interface with FES feedback},
        author={Isaev, M.},
        year={2026},
        doi={10.25790/bml0cm.200},
        publisher={NITRC},
        url={https://www.nitrc.org/projects/eeg_nirs_fes}
    }
    """
    url: tp.ClassVar[str] = "https://www.nitrc.org/projects/eeg_nirs_fes"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 16 participants imagining left- or right-wrist "
        "extension in sessions of a BCI with functional electrical stimulation "
        "feedback."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("mne-bids>=0.19",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=69,
        num_subjects=16,
        num_events_in_query=57,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(48, 7480),
        frequency=12.5,
    )

    dataset_name: tp.ClassVar[str] = "eeg_nirs_fes"
    # Mokienko 2026 (Sensors 26:5617) Fig. 1b: channels around C3 and C4 (wrist MI)
    FNIRS_PLACEMENT: tp.ClassVar[Placement | None] = Placement(anchors=("C3", "C4"))

    def _download(self, overwrite: bool = False) -> None:
        folder = self.path / "download"
        if (folder / _ROOT / "participants.tsv").exists() and not overwrite:
            return
        archive = folder / "EEG_NIRS_FES.zip"
        download.download_file(_ARCHIVE, archive, show_progress=False)
        with zipfile.ZipFile(archive) as release:
            members = [m for m in release.namelist() if _MEMBERS.fullmatch(m)]
            release.extractall(folder, members=members)
        archive.unlink()

    def _bids_root(self) -> Path:
        return self.path / "download" / _ROOT

    def _get_bids_path(
        self,
        timeline: dict[str, tp.Any],
        datatype: str | None = None,
        suffix: str | None = None,
        recording: str | None = None,
    ) -> tp.Any:
        """The release's files spell the run ``run-01``; timelines keep ``1``."""
        run = timeline.get("run")
        if run is not None:
            timeline = {**timeline, "run": f"{int(run):02d}"}
        return super()._get_bids_path(timeline, datatype, suffix, recording)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Every recording, run ``1`` as in the generic ``Nm000641`` (NEMAR's
        BIDS copy), whose labels NeuralBench's splits were drawn on."""
        for timeline in super().iter_timelines():
            yield {**timeline, "run": str(int(timeline["run"]))}

    def _snirf_file(self, timeline: dict[str, tp.Any]) -> Path:
        """A copy of the recording's SNIRF file with its data block ``/nirs1``
        stored as ``/nirs`` (under ``prepare/snirf``), written once."""
        source = Path(self._get_bids_path(timeline).fpath)
        copy = self.path / "prepare" / "snirf" / source.relative_to(self._bids_root())
        if copy.exists() and copy.stat().st_mtime >= source.stat().st_mtime:
            return copy
        copy.parent.mkdir(parents=True, exist_ok=True)
        partial = copy.with_name(f".{copy.name}.{os.getpid()}")
        with h5py.File(source, "r") as src, h5py.File(partial, "w") as dst:
            for name in src:
                src.copy(src[name], dst, name="nirs" if name == "nirs1" else name)
        os.replace(partial, copy)
        return copy

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """The recording and its ``_events.tsv`` stimuli.

        Field provenance:
            Fnirs.filepath           # method: base `_load_raw` on the `/nirs` copy
            Fnirs.duration|frequency # autoload: neuralset reads the SNIRF
            Stimulus.start|duration  # file: nirs/*_events.tsv onset / duration
            Stimulus.description     # constant: _DESCRIPTIONS of trial_type
            Stimulus.code            # file: *_events.tsv value
        """
        events = super()._load_timeline_events(timeline)
        stimuli = events["type"] == "Stimulus"
        events.loc[stimuli, "description"] = events.loc[stimuli, "description"].map(
            _DESCRIPTIONS
        )
        events["code"] = events.loc[stimuli, "value"].astype(int)
        # `sample` is start x the sampling rate
        return events.drop(columns=["value", "sample"])
