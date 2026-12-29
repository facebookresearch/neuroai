# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import typing as tp
from pathlib import Path

import mne
import mne_bids
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils.montage import set_template_montage
from neuralset import utils as nutils
from neuralset.events import study


@functools.cache
def _video_info(filepath: str) -> tuple[float, float]:
    """Frame rate and duration (s) of a video, cached as each is shown many times."""
    from moviepy import VideoFileClip  # optional dependency: listed in requirements

    with VideoFileClip(filepath) as clip:
        return float(clip.fps), float(clip.duration)


class Gifford2026Large(study.Study):
    """EEG Moments Dataset (EMD): EEG responses to short naturalistic videos.

    Six participants watch 1,102 3-second naturalistic videos, presented with
    their audio track, while keeping central fixation; eye tracking is
    recorded alongside the EEG. The videos and their annotations are those of
    the BOLD Moments Dataset (``Lahner2024Modeling``), so the two datasets
    pair EEG and fMRI responses to the same stimuli.

    Experimental Design:
        - EEG recordings (128-channel, 1000 Hz, Brain Products actiCHamp Plus)
        - 6 participants
        - 8 sessions per participant, 16 runs per session, 66 trials per run
        - Paradigm: passive viewing of 3 s videos with central fixation
            * 1,000 train videos shown 6 times, 102 test videos shown 24 times
            * Trial: 1 s blank, 3 s video, 0.25 s blank, 1.5 s blink period
            * ~9% of trials end with an object, scene or action label to
              match against the video (``is_task``)

    Data Format:
        - BIDS EEG (BrainVision): 127 recorded channels referenced online to
          Fz; electrode positions from MNE's 10-05 template, as the ``.vhdr``
          header only holds the cap's idealized layout (O9 and O10, absent
          from the template, have none)
        - Eye tracking (``recording-eye1_physio``) and the preprocessed EEG /
          eye-tracking derivatives are downloaded but not loaded

    Download Requirements:
        - Manual step for the videos, which are not on OpenNeuro: accept the
          Moments in Time terms of use and unzip the BOLD Moments stimulus zip
          with the password they give; ``download()`` fetches the EEG, then
          raises an error with the steps and the folder layout if the videos
          are missing

    Notes:
        - sub-01 ses-03 run-10 lacks trial 1 (recording started late) and
          sub-05 ses-07 run-16 ends after trial 64; both ``events.tsv`` files
          already omit the missing trials.
        - The soundtrack is embedded in the ``.mp4`` (no separate audio file
          ships), so no ``Audio`` events are emitted; 34 videos are silent
          (``derivatives/stimuli_metadata/videos_with_no_audio.csv``).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("EMD",)
    bibtex: tp.ClassVar[str] = """
    @article{gifford2026large,
        title={A large dataset of human EEG responses to short naturalistic videos for studying dynamic visual event processing},
        author={Gifford, Alessandro T. and Oyarzo, Pablo and Zonneveld, Anne W. and Sartzetaki, Christina and Groen, Iris I. A. and Cichy, Radoslaw M.},
        journal={arXiv preprint arXiv:2608.28768},
        year={2026},
        doi={10.48550/arXiv.2608.28768},
        url={https://arxiv.org/abs/2608.28768}
    }

    @misc{gifford2026data,
        author={Gifford, Alessandro T. and Oyarzo, Pablo and Zonneveld, Anne W. and Sartzetaki, Christina and Groen, Iris I. A. and Cichy, Radoslaw M.},
        title={EEG Moments Dataset (EMD)},
        year={2026},
        doi={10.18112/openneuro.ds008257.v1.0.1},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds008257}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds008257"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings from 6 participants viewing 1,102 short naturalistic "
        "videos with audio."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("moviepy>=2.2.1",)
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=768,
        num_subjects=6,
        num_events_in_query=67,
        event_types_in_query={"Eeg", "Video"},
        data_shape=(127, 478080),
        frequency=1000.0,
    )

    _STIMULI_URL: tp.ClassVar[str] = (
        "https://boldmomentsdataset.csail.mit.edu/stimuli_metadata"
    )
    _N_TRAIN_VIDEOS: tp.ClassVar[int] = 1000  # stim_id <= 1000 -> train split

    def _download(self, overwrite: bool = False) -> None:
        download.Openneuro(study="ds008257", dset_dir=self.path).download(
            overwrite=overwrite
        )
        # open-source release: no automated download of the password-protected videos
        if not (self._stimuli_dir() / "train").exists():
            raise RuntimeError(self._manual_download_message())

    def _stimuli_dir(self) -> Path:
        """Folder of the ``train/`` and ``test/`` videos (``<stim_id:04d>.mp4``)."""
        return self.path / "download" / "stimuli" / "stimulus_set" / "stimuli"

    def _manual_download_message(self) -> str:
        """Steps to get the BOLD Moments videos by hand, and where the loader reads them."""
        return "\n".join(
            [
                "The EMD videos are not on OpenNeuro and are not downloaded "
                "automatically (the EEG is).",
                "1. Accept the BOLD Moments / Moments in Time terms of use at "
                f"{self._STIMULI_URL}/stimuli_access.txt, which give the zip password.",
                f"2. Download {self._STIMULI_URL}/stimulus_set.zip and unzip it with "
                f"that password into {self.path / 'download' / 'stimuli'}, so that the "
                "videos read:",
                f"   {self._stimuli_dir()}/train/<stim_id:04d>.mp4  (0001-1000)",
                f"   {self._stimuli_dir()}/test/<stim_id:04d>.mp4  (1001-1102)",
            ]
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for bp in mne_bids.find_matching_paths(
            root=self.path / "download",
            datatypes="eeg",
            suffixes="eeg",
            extensions=".vhdr",
            ignore_json=True,
            ignore_nosub=True,
        ):
            yield {
                "subject": str(bp.subject),
                "session": bp.session,
                "task": bp.task,
                "run": bp.run,
                "acquisition": bp.acquisition,
                "file_split": bp.split,  # "split" is the train/test split
                "extension": bp.extension,
            }

    def _bids_path(self, timeline: dict[str, tp.Any]) -> mne_bids.BIDSPath:
        return mne_bids.BIDSPath(
            subject=timeline["subject"],
            session=timeline["session"],
            task=timeline["task"],
            run=timeline["run"],
            acquisition=timeline["acquisition"],
            split=timeline["file_split"],
            root=self.path / "download",
            datatype="eeg",
            suffix="eeg",
            extension=timeline["extension"],
            check=False,
        )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        with nutils.ignore_all():
            raw = mne_bids.read_raw_bids(self._bids_path(timeline), verbose="ERROR")
        set_template_montage(raw)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Eeg row plus one ``Video`` event per trial.

        Field provenance:
            Eeg.filepath         # file: read_raw_bids + 10-05 template, via SpecialLoader
            Video.start          # file: events.tsv ``onset``
            Video.duration       # file: events.tsv ``duration``, capped at the .mp4 length
            Video.filepath       # file: stimuli/stimulus_set/stimuli/<split>/<stim_id>.mp4
            Video.frequency      # file: .mp4 frame rate (moviepy)
            Video.split          # computed: stim_id <= 1000 -> "train" (rule in events.json)
            Video.stim_id|trial_num|is_task|correct  # file: events.tsv
        """
        eeg_path = self._bids_path(timeline).fpath
        events_path = eeg_path.with_name(
            eeg_path.name.replace("_eeg.vhdr", "_events.tsv")
        )
        events = nutils.read_bids_events(events_path).rename(columns={"onset": "start"})
        assert len(events), f"no trials in {events_path}"
        stim_ids = events["stim_id"].astype(int)
        splits = np.where(stim_ids <= self._N_TRAIN_VIDEOS, "train", "test")
        stim_dir = self.path / "download" / "stimuli" / "stimulus_set" / "stimuli"
        filepaths = [
            str(stim_dir / split / f"{i:04d}.mp4") for split, i in zip(splits, stim_ids)
        ]
        fps, file_durations = zip(*(_video_info(fp) for fp in filepaths))
        events["type"] = "Video"
        events["split"] = splits
        events["filepath"] = filepaths
        events["frequency"] = fps
        # some files are a few frames shorter than the 3 s presentation
        events["duration"] = np.minimum(events["duration"], file_durations)
        eeg = {
            "type": "Eeg",
            "start": 0.0,
            "filepath": study.SpecialLoader(
                method=self._load_raw, timeline=timeline
            ).to_json(),
        }
        return pd.concat([pd.DataFrame([eeg]), events], ignore_index=True)
