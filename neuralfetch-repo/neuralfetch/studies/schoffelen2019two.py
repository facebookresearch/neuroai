# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


"""MOUS dataset (Schoffelen et al., 2019): resting-state MEG, and the base the MOUS
study classes share."""

import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download, utils
from neuralset.events import study

MOUS_FOLDER = "MOUS"

# All study class names that share the MOUS data directory
MOUS_STUDY_NAMES: tuple[str, ...] = (
    "Schoffelen2019TwoMeg",
    "Schoffelen2019TwoBold",
    "Schoffelen2019TwoRead",
    "Schoffelen2019TwoListen",
    "Schoffelen2019TwoRest",
)


def create_mous_symlinks(studies_root: Path | None = None) -> None:
    """Create ``<studies_root>/<name> -> MOUS`` symlinks for all MOUS sub-studies.

    All Schoffelen2019Two* classes share one physical MOUS data directory.
    Symlinks let neuralset's path auto-resolution find the data for each class
    without requiring manual setup on each machine. ``studies_root`` defaults to
    :func:`neuralfetch.utils.root_study_folder`.
    """
    if studies_root is None:
        studies_root = utils.root_study_folder()
    for name in MOUS_STUDY_NAMES:
        download.ensure_study_symlink(
            studies_root, link_name=name, target_name=MOUS_FOLDER
        )


# Donders Repository collection of the MOUS data
MOUS_COLLECTION = "DSC_3011020.09_236"


def _manual_download_message(studies_root: Path) -> str:
    """Steps to get MOUS by hand, and the layout the MOUS classes read."""
    data = studies_root / MOUS_FOLDER / "download"
    return "\n".join(
        [
            "The MOUS classes do not download MOUS automatically.",
            "1. Create a Donders Repository account (https://data.ru.nl) and accept "
            f"the data use agreement of collection {MOUS_COLLECTION} "
            f"({_BaseSchoffelen2019Two.url}).",
            "2. Download the collection yourself and put its content, as released, in "
            f"{data}/, so that these exist:",
            f"   {data}/participants.tsv",
            f"   {data}/sub-<id>/meg/sub-<id>_task-rest_meg.ds  (resting state)",
            f"   {data}/sub-<id>/meg/<task>.ds  (reading / listening task)",
            "Each MOUS class folder links to that shared folder (made by this call, "
            "or by create_mous_symlinks):",
            *(f"   {studies_root / name} -> {MOUS_FOLDER}" for name in MOUS_STUDY_NAMES),
        ]
    )


# ---------------------------------------------------------------------------
# Study classes
# ---------------------------------------------------------------------------


class _BaseSchoffelen2019Two(study.Study):
    """MOUS: MEG and fMRI responses to sentence and word-list processing in Dutch.

    A multimodal neuroimaging dataset of 204 participants performing visual
    reading or auditory listening tasks with Dutch sentences and scrambled
    word lists. Each subject contributed both a MEG session (120 stimuli,
    273-channel CTF, 1200 Hz) and an fMRI session (60 stimuli, 3T BOLD,
    TR = 2.0 s). Timelines are indexed per (subject, modality) pair.

    Experimental Design:
        - 204 subjects total; MEG: 195 retained; fMRI: 201 retained
        - MEG: 273-channel, 1200 Hz, CTF
        - fMRI: 3T, TR = 2.0 s, preprocessed with fmriprep (MNI152NLin2009cAsym)
        - Paradigm: sentence and word-list comprehension in Dutch
            * Stimulus language: Dutch
        - Half subjects read (visual), half listened (auditory)

    Download Requirements:
        - Manual: a Donders Repository account and the collection's data use
          agreement; ``download()`` raises an error that lists the steps and the
          folder layout under ``<studies_root>/MOUS/download/``

    Notes:
        - Task MEG subjects with duplicate runs or missing data are excluded.
        - fMRI: sub-A2051 excluded due to inconsistent sound durations.
        - Uses fmriprep preprocessed data for fMRI.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("MOUS", "MOUS-MEG", "MOUS-fMRI")

    bibtex: tp.ClassVar[str] = """
    @article{schoffelen2019204,
        title={A 204-subject multimodal neuroimaging dataset to study language processing},
        author={Schoffelen, Jan-Mathijs and Oostenveld, Robert and Lam, Nietzsche HL and Udd{\\'e}n, Julia and Hult{\\'e}n, Annika and Hagoort, Peter},
        journal={Scientific data},
        volume={6},
        number={1},
        pages={17},
        year={2019},
        doi={10.1038/s41597-019-0020-y}
    }

    @dataset{janmathijs_schoffelen_2019_mother_of_unificatio,
        author = {Schoffelen, J.M. and Oostenveld, R. and Nietzsche Lam and Julia Udden and Annika Hult{\\'e}n and Hagoort, P.},
        title = {{Mother of unification studies, a 204-subject multimodal neuroimaging dataset to study language processing}},
        year = 2019,
        publisher = {Radboud University},
        version = 1,
        doi = {10.34973/37n0-yc51},
        url = {https://doi.org/10.34973/37n0-yc51}
    }
    """
    url: tp.ClassVar[str] = "https://data.ru.nl/collections/di/dccn/DSC_3011020.09_236"
    licence: tp.ClassVar[str] = "Donders"
    description: tp.ClassVar[str] = (
        "MEG and fMRI recordings from 204 participants reading or listening to "
        "Dutch sentences and word lists (MOUS dataset)."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = (
        "scipy",
        "praatio",
    )

    def _download(self, overwrite: bool = False) -> None:
        studies_root = self.path.parent
        if (
            self.path.is_dir()
            and not self.path.is_symlink()
            and not any(self.path.iterdir())
        ):
            self.path.rmdir()  # empty folder Study.download made: becomes a MOUS symlink
        create_mous_symlinks(studies_root)
        # open-source release: no automated download of data behind a login and a DUA
        if not (studies_root / MOUS_FOLDER / "download" / "participants.tsv").exists():
            raise RuntimeError(_manual_download_message(studies_root))

    # --- MEG loading ---

    def _meg_file(self, timeline: dict[str, tp.Any]) -> str:
        meg_folder = self.path / "download" / timeline["subject"] / "meg"
        meg_files = list(meg_folder.glob("*.ds"))
        meg_files = [x for x in meg_files if "rest" not in x.name]
        if not meg_files:
            if not meg_folder.exists():
                raise RuntimeError(
                    f"No MEG folder for recording {timeline['subject']} at path\n{meg_folder}"
                )
            raise RuntimeError(f"No MEG file for recording {timeline['subject']}")
        return str(meg_files[-1])

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.RawArray:
        """Loads raw MEG file from the dataset."""
        raw = mne.io.read_raw_ctf(
            self._meg_file(timeline), clean_names=True, preload=False
        )
        if raw.info["sfreq"] != 1200:
            raise RuntimeError(
                "Raw has an unexpected sample rate, breaking code assumptions"
            )
        picks = mne.pick_types(
            raw.info, meg=True, eeg=False, stim=False, eog=False, ecg=False
        )[28 : (28 + 273)]
        raw.pick(picks)
        return raw


class Schoffelen2019TwoRest(_BaseSchoffelen2019Two):
    """MOUS MEG — resting state of every participant with one.

    Notes:
        - One eyes-open resting-state recording per participant, before the
          task (``*_task-rest_meg.ds``), which the reading / listening classes
          leave out; 199 of the 204 participants have one (sub-V1001/1002/1003/
          1005 and sub-A2119 do not).
        - ``participants.tsv`` ``sex`` and ``age`` are carried on the Meg row.
    """

    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=199,
        num_subjects=199,
        num_events_in_query=1,
        event_types_in_query={"Meg"},
        data_shape=(273, 363479),
        frequency=1200.0,
    )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for folder in sorted((self.path / "download").glob("sub-*")):
            if (folder / "meg" / f"{folder.name}_task-rest_meg.ds").exists():
                yield dict(subject=folder.name, task="rest")

    def _meg_file(self, timeline: dict[str, tp.Any]) -> str:
        subject = timeline["subject"]
        return str(
            self.path / "download" / subject / "meg" / f"{subject}_task-rest_meg.ds"
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        participants = pd.read_csv(
            self.path / "download" / "participants.tsv", sep="\t"
        ).set_index("participant_id")
        row = participants.loc[timeline["subject"]]
        info = study.SpecialLoader(method=self._load_raw, timeline=timeline).to_json()
        return pd.DataFrame(
            [dict(type="Meg", filepath=info, start=0, sex=row["sex"], age=row["age"])]
        )
