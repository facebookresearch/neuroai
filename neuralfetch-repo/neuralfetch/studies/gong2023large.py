# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import subprocess
import typing as tp
from pathlib import Path

import nibabel
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralset.events import fmri_derivatives, study
from neuralset.utils import get_masked_bold_image

logger = logging.getLogger(__name__)
logger.propagate = False


class Gong2023Large(study.Study):
    """Natural Object Dataset (NOD): fMRI responses to naturalistic image viewing.

    Large-scale fMRI dataset of 30 participants viewing naturalistic images from
    ImageNet and COCO. Includes COCO image downloads for stimulus reconstruction.

    Experimental Design:
        - fMRI, TR = 2.0s
        - 30 participants, 792 timelines
        - Paradigm: viewing naturalistic images (ImageNet and COCO)
            * ImageNet: 57,000 images, each shown once to a single subject
              (sub-01 to sub-09: 4 sessions x 10 runs x 100 images;
              sub-10 to sub-30: 1 session x 10 runs x 100 images)
            * COCO: 120 images shown repeatedly to sub-01 to sub-09

    Notes:
        - Each ImageNet run starts with 16 s of fixation (8 volumes). The events
          files of 42 of the 57 ImageNet sessions count their onsets from the
          first trial rather than from the first volume, so these onsets are
          shifted by 16 s here (decoding of the image and its animacy from the
          BOLD signal peaks 4-6 s after the shifted onsets, as for the sessions
          whose onsets already include the fixation). The COCO events files
          all start at 0 s and are left unchanged (unverified: their images
          are not on disk).
        - The fMRI is read from fMRIPrep outputs in MNI152NLin2009aSym space
          (``derivatives/``, 1 mm), which ``_download`` does not fetch: the
          OpenNeuro derivatives are in native T1w and fsLR spaces.
        - Preprocessed trees under ``derivatives/`` (e.g. ``derivatives/fmriprep``:
          fsaverage, MNI152NLin6Asym 2 mm and fsLR 91k for every ImageNet run) add
          one Fmri event per space (see :meth:`_fmri_run`).
        - The three ses-imagenet05 runs of sub-01 have header-only events files,
          so they yield an Fmri event without Image events.
        - The COCO runs' images come from the COCO train2017 set, downloaded
          separately (not shipped on OpenNeuro).

    Download Requirements:
        - fMRI data downloaded via AWS CLI
        - COCO images downloaded separately
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("Natural Object Dataset", "NOD")

    DATASET_FOLDER: tp.ClassVar[Path] = Path("download") / "ds004496"
    SUBJECTS: tp.ClassVar[list] = [f"sub-{i}" for i in range(1, 31)]
    TR_FMRI_S: tp.ClassVar[float] = 2.0
    # fixation period before the first ImageNet trial of each run, which most
    # events files leave out of their onsets
    IMAGENET_LEAD_IN_S: tp.ClassVar[float] = 16.0
    SPACE: tp.ClassVar[str] = "MNI152NLin2009aSym"
    COCO_VERSION: tp.ClassVar[str] = "train2017"
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds004496/versions/2.1.2"
    licence: tp.ClassVar[str] = "CC0-1.0"

    bibtex: tp.ClassVar[str] = """
        @article{gong2023large,
            url = {http://dx.doi.org/10.1038/s41597-023-02471-x},
            title={A large-scale fMRI dataset for the visual processing of naturalistic scenes},
            volume={10},
            issn={2052-4463},
            url={http://dx.doi.org/10.1038/s41597-023-02471-x},
            doi={10.1038/s41597-023-02471-x},
            number={1},
            journal={Scientific Data},
            publisher={Springer Science and Business Media LLC},
            author={Gong,  Zhengxin and Zhou,  Ming and Dai,  Yuxuan and Wen,  Yushan and Liu,  Youyi and Zhen,  Zonglei},
            year={2023},
            month=aug
        }

        @misc{gong2023large_data,
            author={Zhengxin Gong AND Ming Zhou AND Yuxuan Dai AND Yushan Wen AND Youyi Liu AND Zonglei Zhen},
            title={"A large-scale fMRI dataset for the visual processing of naturalistic scenes"},
            year={2023},
            doi={10.18112/openneuro.ds004496.v2.1.2},
            publisher={OpenNeuro},
            url={https://openneuro.org/datasets/ds004496/versions/2.1.2},
        }
        """

    description: tp.ClassVar[str] = (
        "Large-scale fMRI dataset containing responses to 57,120 naturalistic images from 30 participants that underwent the same task with fMRI, MEG, and EEG."
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=792,
        num_subjects=30,
        num_events_in_query=136,
        event_types_in_query={"Fmri", "Image", "Keystroke"},
        data_shape=(197, 233, 189, 241),
        frequency=0.5,
        fmri_spaces={
            "custom",
            "MNI152NLin2009aSym",
            "MNI152NLin6Asym",
            "fsaverage",
            "fsLR",
        },
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: the preprocessed trees under derivatives/ add one Fmri event per space
        self.version = "v1"

    def _download(self, overwrite: bool = False, *, profile="saml") -> None:
        """Download with aws s3; download.OpenNeuro not working"""
        output_dir = self.path / self.DATASET_FOLDER
        with download.success_writer(output_dir, overwrite=overwrite) as already_done:
            if not already_done:
                output_dir.mkdir(exist_ok=True, parents=True)
                subprocess.run(
                    f"aws s3 --profile {profile} sync --no-sign-request"
                    f" s3://openneuro.org/ds004496 {output_dir} --exclude 'derivatives/*'",
                    shell=True,
                )
                logger.info(f"Downloaded files to {output_dir}.")
        # Download COCO images
        coco_dir = self.path / "download" / "coco" / self.COCO_VERSION
        with download.success_writer(coco_dir) as already_done:
            if not already_done:
                coco_dir.mkdir(exist_ok=True, parents=True)
                subprocess.run(
                    f"wget http://images.cocodataset.org/zips/{self.COCO_VERSION}.zip {coco_dir}",
                    shell=True,
                )
                logger.info(f"Downloaded COCO images to {coco_dir}.")
                subprocess.run(
                    f"wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip {coco_dir}",
                    shell=True,
                )
                logger.info(f"Downloaded COCO image annotations to {coco_dir}.")
                subprocess.run(
                    f"unzip {coco_dir}/{self.COCO_VERSION}.zip {coco_dir}/annotations_trainval2017.zip",
                    shell=True,
                )
                logger.info(
                    f"Unzipped annotations_trainval2017.zip. {self.COCO_VERSION}.zip"
                )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        folder = self.path / self.DATASET_FOLDER
        for filename in sorted(folder.rglob("sub-*/ses-*/func/*_bold.nii.gz")):
            subject, session, task, run, _ = filename.stem.split("_")
            yield dict(subject=subject, session=session, task=task, run=run)

    def _fmri_run(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        """The run's BIDS entities, so preprocessed trees under ``derivatives/`` attach."""
        keys = ("subject", "session", "task", "run")
        return {
            "entities": {key: timeline[key].split("-", 1)[1] for key in keys},
            "start": 0.0,
            "frequency": 1.0 / self.TR_FMRI_S,
        }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        tl = timeline
        info = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        bold_df = pd.DataFrame(
            [
                dict(
                    type="Fmri",
                    filepath=info,
                    start=0.0,
                    frequency=1.0 / self.TR_FMRI_S,
                    duration=self._get_fmri_image("bold", timeline).shape[-1]
                    * self.TR_FMRI_S,
                ),
            ]
        )
        pt_info = self._get_participant_info(timeline)
        events = pd.concat([bold_df, pt_info], axis=1)
        if tl["task"] == "task-imagenet":
            task_df = self._get_imagenet_events(timeline)
            events = pd.concat([events, task_df], axis=0)
        elif tl["task"] == "task-coco":
            events = pd.concat([events, self._load_coco_events(timeline)], axis=0)
        return events

    def _get_filename(self, filetype: str, timeline: dict[str, tp.Any]) -> Path:
        tl = timeline
        folder = self.path / self.DATASET_FOLDER
        prefix = f"{tl['subject']}_{tl['session']}_{tl['task']}_{tl['run']}"

        match filetype:
            case "bold" | "bold_mask":
                if self.SPACE is None:
                    raise ValueError("SPACE must be set for bold/bold_mask filetypes")
                file_dir = (
                    self.path / "derivatives" / tl["subject"] / tl["session"] / "func"
                )
            case _:
                file_dir = folder / tl["subject"] / tl["session"] / "func"

        match filetype:
            case "bold":
                suffix = f"_space-{self.SPACE}_res-1_desc-preproc_bold.nii.gz"
            case "bold_mask":
                suffix = f"_space-{self.SPACE}_res-1_desc-brain_mask.nii.gz"
            case "raw_bold":
                suffix = "_bold.nii.gz"
            case "events":
                suffix = "_events.tsv"
            case _:
                raise ValueError(f"Unsupported filetype: {filetype}")

        return file_dir / f"{prefix}{suffix}"

    def _get_participant_info(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Adds age/sex and group info"""
        file_name = self.path / self.DATASET_FOLDER / "participants.tsv"
        pt_df = pd.read_csv(file_name, sep="\t", index_col=0)
        pt_df = pt_df.replace("n/a", np.nan).dropna(axis=1, how="all")
        pt_info = pt_df.loc[timeline["subject"]]
        return pd.DataFrame(pt_info).T.reset_index(drop=True)

    def _get_imagenet_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        stim_dir = self.path / self.DATASET_FOLDER / "stimuli"
        events_df = pd.read_csv(self._get_filename("events", timeline), sep="\t")
        if events_df.empty:  # e.g. sub-01 ses-imagenet05: header-only events files
            return pd.DataFrame()
        if events_df.onset.min() < self.IMAGENET_LEAD_IN_S / 2:
            # onsets counted from the first trial instead of the first volume
            events_df["onset"] += self.IMAGENET_LEAD_IN_S
        # Adds Image events
        img_df = events_df.dropna(subset="stim_file")
        img_df = img_df.drop(
            [col for col in ["response", "response_time"] if col in events_df.columns],
            axis=1,
        )
        img_df = img_df.rename(
            columns={
                "onset": "start",
                "stim_file": "filepath",
            }
        )
        img_df["synset"] = img_df["filepath"].str.split("/").apply(lambda x: x[1])
        img_df["filepath"] = img_df["filepath"].apply(lambda x: str(stim_dir / x))
        img_df.insert(0, "type", "Image")
        word_df = self._get_image_concept(list(img_df.synset))
        img_df = pd.concat([img_df, word_df], axis=1)
        # Adds CategoricalEvent events for categorical decoding
        # (if responses recorded, seems to be captured for first session/run)
        if "response" not in events_df.columns:
            return img_df
        stim_df = events_df.drop("stim_file", axis=1).rename(
            columns={
                "onset": "start",
                "response": "code",
            }
        )
        stim_df["description"] = stim_df.code.map({-1: "inanimate", 1: "animate"})
        stim_df.insert(0, "type", "CategoricalEvent")
        return pd.concat([img_df, stim_df], axis=0)

    def _load_synset_words(
        self, kind: tp.Literal["short_synset_words", "synset_words"]
    ) -> pd.DataFrame:
        """Retrieves the concepts associated with all synonym sets (synsets)."""
        file_dir = self.path / self.DATASET_FOLDER / "stimuli" / "imagenet" / "info"
        fn = file_dir / f"{kind}.txt"
        parsed_data = []
        with fn.open(encoding="utf8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                parsed_data.append(parts)
        return pd.DataFrame(parsed_data, columns=["synset", "concept"]).set_index(
            "synset"
        )

    def _get_image_concept(self, synsets: list[str]) -> pd.DataFrame:
        """Retrieves the concepts associated with a synonym set (synset)."""
        output = pd.DataFrame(columns=["short_synset_words", "synset_words"])
        for kind in ["short_synset_words", "synset_words"]:
            synset_df = self._load_synset_words(kind)  # type: ignore
            words: list[tp.Any] = []
            for s in synsets:
                try:
                    words.append(synset_df.loc[s, "concept"])
                except KeyError:
                    words.append(np.nan)
            output[kind] = words
        return output

    def _load_coco_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        coco_dir = self.path / "download" / "coco" / "train2017"
        events_df = pd.read_csv(self._get_filename("events", timeline), sep="\t")
        # Adds image events
        img_df = events_df.dropna(subset="condition")
        img_df = img_df.drop(["response", "response_time"], axis=1)
        img_df = img_df.rename(
            columns={
                "onset": "start",
                "condition": "filepath",
                "trial_type": "code",
            }
        )
        filepaths = img_df.filepath.str.split("/").apply(lambda x: f"{coco_dir}/{x[1]}")
        img_df["filepath"] = filepaths
        img_df.insert(0, "type", "Image")
        # Adds button-press events, change of fixation cross color detected
        button_df = events_df[events_df.response == 1]
        button_df = button_df.drop(["condition", "trial_type"], axis=1)
        button_df = button_df.rename(
            columns={
                "onset": "start",
                "response": "button",
            }
        )
        button_df["text"] = "button_press"
        button_df.insert(0, "type", "Keystroke")
        return pd.concat([img_df, button_df], axis=0)

    def _load_raw(self, timeline: dict[str, tp.Any]) -> nibabel.Nifti1Image:
        return get_masked_bold_image(
            self._get_fmri_image("bold", timeline),
            self._get_fmri_image("bold_mask", timeline),
        )

    def _fmri_motion_filepath(self, timeline: dict[str, tp.Any]) -> Path | None:
        return fmri_derivatives.confounds_filepath(self._get_filename("bold", timeline))

    def _get_fmri_image(
        self, filetype: str, timeline: dict[str, tp.Any]
    ) -> nibabel.Nifti1Image:
        fmri_file = self._get_filename(filetype=filetype, timeline=timeline)
        return nibabel.load(fmri_file, mmap=True)  # type: ignore
