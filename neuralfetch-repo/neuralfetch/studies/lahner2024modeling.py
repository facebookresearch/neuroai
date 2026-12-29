# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import pickle as pkl
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch import download
from neuralset.events import study
from neuralset.utils import get_bids_filepath, read_bids_events


class Lahner2024Modeling(study.Study):
    """BOLD Moments: 3T fMRI responses to short naturalistic videos.

    This study provides 3T BOLD fMRI data from 10 participants viewing brief (3-second)
    naturalistic video clips. The dataset is designed to study neural responses to
    dynamic visual events and includes rich metadata and annotations. The test set's high
    repetition count (10 reps) enables reliability analysis and within-subject
    generalization studies.

    Experimental Design:
        - 3T fMRI recordings (TR = 1.75 seconds)
        - 10 participants
        - 4 functional scanning sessions per subject (sessions 2-5)
        - Two sets of stimuli:
            * Training set: 1,000 unique 3-second video clips (10 runs)
            * Test set: 102 unique 3-second video clips (3 runs, 10 repetitions each)
        - Paradigm: passive viewing of naturalistic video clips
            - Oddball trials included for attention monitoring (excluded from analysis)

    Data Format:
        - BIDS-compliant dataset structure
        - fMRIPrep preprocessed data (version B recommended by authors)
        - Available in multiple spaces:
            * MNI152NLin2009cAsym (volumetric)
            * MNI152NLin6Asym (2 mm volumetric)
            * T1w (subject-native volumetric)
            * fsaverage (cortical surface, 163842 vertices per hemisphere)
            * fsnative (subject-specific cortical surface)
            * fsLR (CIFTI-2 grayordinates, 91k density)
        - Pre-computed GLM betas available for fsaverage space
        - Video stimuli
        - Event annotations:
            *  LLM-generated captions for middle frames of each video

    Download Requirements:
        - openneuro-py for fMRI data download
        - Stimuli downloaded from boldmomentsdataset.csail.mit.edu
        - Moderate dataset size (~several GB)
        - moviepy required for video processing
    """

    dataset_name: tp.ClassVar[str] = "BOLD Moments"
    bibtex: tp.ClassVar[str] = """
    @article{lahner2024modeling,
        title={Modeling short visual events through the BOLD moments video fMRI dataset and metadata},
        author={Lahner, Benjamin and Dwivedi, Kshitij and Iamshchinina, Polina and Graumann, Monika and Lascelles, Alex and Roig, Gemma and Gifford, Alessandro Thomas and Pan, Bowen and Jin, SouYoung and Ratan Murty, N. Apurva and Kay, Kendrick and Oliva, Aude and Cichy, Radoslaw},
        journal={Nature Communications},
        volume={15},
        number={1},
        year={2024},
        doi={10.1038/s41467-024-50310-3},
        url={https://doi.org/10.1038/s41467-024-50310-3}
    }
    @misc{lahner2024data,
        title={Modeling short visual events through the BOLD Moments video fMRI dataset and metadata},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds005165.v1.0.4},
        url={https://openneuro.org/datasets/ds005165}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds005165"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "3T fMRI from 10 participants viewing 1,000+ brief (3-second) naturalistic "
        "videos (BOLD Moments)"
    )

    requirements: tp.ClassVar[tuple[str, ...]] = (
        "moviepy>=2.1.2",  # as neuralset's Video events
        "pybids",
        "openneuro-py",
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=520,
        num_subjects=10,
        num_events_in_query=82,
        event_types_in_query={"Fmri", "Video"},
        data_shape=(76, 76, 54, 238),
        frequency=0.571,
        fmri_spaces={
            "custom",
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "T1w",
            "fsLR",
            "fsaverage",
            "fsnative",
        },
    )

    # 5 sessions in total but only 4 functional sessions
    NUM_SUBJECTS: tp.ClassVar[int] = 10
    NUM_RUNS_PER_SPLIT: tp.ClassVar[dict[str, int]] = {"train": 10, "test": 3}

    # Version B of derivatives is the one recommended by dataset's authors
    DERIVATIVES_FOLDER: tp.ClassVar[str] = "download/derivatives/versionB/fmriprep"

    N_TRIALS_TRAIN: tp.ClassVar[int] = 1000
    N_TRIALS_TEST: tp.ClassVar[int] = 102
    N_VOLUMES_TRAIN: tp.ClassVar[int] = 238
    N_VOLUMES_TEST: tp.ClassVar[int] = 268
    TR_FMRI_S: tp.ClassVar[float] = 1.75

    def _download(self, overwrite: bool = False) -> None:
        with download.success_writer(self.path / "download_all") as already_done:
            if already_done and not overwrite:
                return
            # Download the fMRI data
            download.Openneuro(study="ds005165", dset_dir=self.path).download(
                overwrite=overwrite
            )

            # Download and extract stimuli data
            url = "https://boldmomentsdataset.csail.mit.edu/stimuli_metadata/stimulus_set.zip"
            download.download_and_extract(url, self.path)

            # Check that no data is missing
            self._validate_downloaded_data()

    def _validate_downloaded_data(self) -> None:
        postfixs = [
            "_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz",
            "_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz",
            "_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz",
            "_hemi-R_space-fsaverage_bold.func.gii",
            "_hemi-L_space-fsaverage_bold.func.gii",
            "_space-fsLR_den-91k_bold.dtseries.nii",
        ]

        # To check that BOLD files have all been downloaded
        for tl in self.iter_timelines():
            subj, ses, split, run = tl["subject"], tl["session"], tl["split"], tl["run"]
            for postfix in postfixs:
                fp = (
                    self.path
                    / self.DERIVATIVES_FOLDER
                    / (
                        f"sub-{subj:02d}/ses-{ses:02d}/func/sub-{subj:02d}"
                        f"_ses-{ses:02d}_task-{split}_run-{run:01d}{postfix}"
                    )
                )
                if not fp.exists():
                    msg = f"{fp} is missing. Please download again"
                    raise RuntimeError(msg)

        # To check that fsaverage betas have all been downloaded
        for subj in range(1, self.NUM_SUBJECTS + 1):
            betas_root = (
                self.path / "download/derivatives/versionB/fsaverage/GLM/"
                f"sub-{subj:02}/prepared_betas/"
            )
            for split in ("train", "test"):
                for hemi in ("left", "right"):
                    fp = (
                        betas_root / f"sub-{subj:02}_organized_betas_task-{split}"
                        f"_hemi-{hemi}_normalized.pkl"
                    )
                    if not fp.exists():
                        msg = f"{fp} is missing. Please download again"
                        raise RuntimeError(msg)
                    with fp.open("rb") as f:
                        prepared_betas = pkl.load(f)
                        betas = prepared_betas[0]
                        n_trials = (
                            self.N_TRIALS_TEST if split == "test" else self.N_TRIALS_TRAIN
                        )
                        n_reps = 10 if split == "test" else 3
                        betas_shape = (n_trials, n_reps, 163842)
                        if betas.shape != betas_shape:
                            msg = f"Expected {betas_shape}, got {betas.shape}"
                            raise RuntimeError(msg)
                        stims = prepared_betas[1]
                        if len(stims) != n_trials:
                            msg = f"Expected {n_trials} stimuli, got {len(stims)}"
                            raise RuntimeError(msg)

        # To check that stimuli have all been downloaded
        root = self.path / "stimuli/stimulus_set/stimuli/"
        for split in ("train", "test"):
            num_expected = self.N_TRIALS_TRAIN if split == "train" else self.N_TRIALS_TEST
            num_found = len(list((root / split).iterdir()))
            if num_found != num_expected:
                msg = f"Expecting {num_expected} stimuli for split {split}"
                msg += f" but found {num_found}. Please download again"
                raise RuntimeError(msg)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for subj in range(1, self.NUM_SUBJECTS + 1):
            # Only 4 sessions are functional
            for ses in (2, 3, 4, 5):
                for split, n_runs in self.NUM_RUNS_PER_SPLIT.items():
                    for run in range(1, n_runs + 1):
                        yield dict(subject=subj, session=ses, split=split, run=run)

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        self.version = "v2"  # v2: Fmri bins centered at the first slice

    def _add_fmri_derivatives(
        self, timeline: dict[str, tp.Any], events: pd.DataFrame
    ) -> pd.DataFrame:
        """The authors' fMRIPrep tree is slice-time corrected to the first slice
        (``--slice-time-ref 0``): its events start half a TR early, so each bin is
        centered at its volume."""
        events = super()._add_fmri_derivatives(timeline, events)
        if "derivatives_folder" in events:
            authors = events.derivatives_folder == self.DERIVATIVES_FOLDER
            events.loc[authors, "start"] -= self.TR_FMRI_S / 2
        return events

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        tl = dict(timeline)  # copy to avoid side effects
        split = tl.pop("split")
        n_vols = self.N_VOLUMES_TRAIN if split == "train" else self.N_VOLUMES_TEST
        sub, ses, run = tl["subject"], tl["session"], tl["run"]
        bold = (
            self.path
            / f"download/sub-{sub:02d}/ses-{ses:02d}/func"
            / f"sub-{sub:02d}_ses-{ses:02d}_task-{split}_run-{run}_bold.nii"
        )
        # Raw BOLD: Study adds one event per derivative tree and space.
        fmri_event = dict(
            type="Fmri",
            start=0.0,
            filepath=str(bold),
            frequency=1.0 / self.TR_FMRI_S,
            duration=n_vols * self.TR_FMRI_S,
        )

        bids_events_df_fp = get_bids_filepath(
            root_path=self.path / "download",
            filetype="events",
            data_type="Fmri",
            run_padding="01",
            task=split,
            **tl,
        )
        bids_events_df = read_bids_events(bids_events_df_fp)

        # Oddball trials are only for checking participant focus, so we remove them
        bids_events_df = bids_events_df[bids_events_df.trial_type != "oddball"]
        ns_events_df = self._get_ns_img_events_df(bids_events_df, timeline)
        return pd.concat([pd.DataFrame([fmri_event]), ns_events_df], axis=0)

    def _get_ns_img_events_df(
        self, bids_events_df: pd.DataFrame, timeline: dict[str, tp.Any]
    ) -> pd.DataFrame:
        path_to_stimuli = self.path / "stimuli/stimulus_set/stimuli"

        # Retrieve middle-frame captions
        annot_path = (
            self.path / "download/derivatives/stimuli_metadata/llm_frame_annotations.json"
        )
        with annot_path.open("r", encoding="utf8") as f:
            middle_frame_captions = json.load(f)

        bids_events = bids_events_df.to_dict("records")
        ns_events = []
        for bids_event in bids_events:
            fp = Path(bids_event["stim_file"])
            filepath = str(path_to_stimuli / fp)
            captions = "\n".join(next(iter(middle_frame_captions[fp.stem].values())))
            ns_event = dict(
                type="Video",
                start=bids_event["onset"],
                filepath=filepath,
                middle_frame_captions=captions,
            )
            ns_events.append(ns_event)
        return pd.DataFrame(ns_events)
