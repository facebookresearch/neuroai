# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import typing as tp
from pathlib import Path

import pandas as pd

from neuralfetch.utils import data
from neuralset.events import study

logger = logging.getLogger(__name__)


class Jack2008Alzheimers(study.Study):
    """ADNI: Resting-state fMRI from the Alzheimer's Disease Neuroimaging Initiative.

    ADNI is a longitudinal multicenter study designed to develop clinical,
    imaging, genetic, and biochemical biomarkers for the early detection and
    tracking of Alzheimer's disease.

    Experimental Design:
        - Resting-state fMRI (eyes open), multiple sites and scanner protocols
        - TR varies across sites (typically ~3 s, up to ~6 s at some centers)
        - Longitudinal: multiple sessions per participant (baseline + follow-ups)
        - Participants: healthy controls (CN), subjective memory concern (SMC),
          early/late MCI (EMCI/LMCI), and Alzheimer's disease (AD)

    Data Setup (manual — ADNI requires registration and data-use agreement):
        1. Download raw DICOM files from https://adni.loni.usc.edu/ into
           ``download/`` using the LONI Image & Data Archive.  Recommended
           search filters on LONI:

           - Resting-state fMRI: ``*Rest*``, ``*rsfMRI*``, ``*fcMRI*``
           - Structural (T1w): ``*MPRAGE*``, ``*IR*SPGR*``

        2. Convert the DICOMs into a valid BIDS dataset (fMRIPrep requires
           BIDS input): run ``dcm2niix`` for the NIfTI conversion, then
           organize the outputs into the BIDS layout.
        3. Run fMRIPrep requesting every space downstream models need

               --output-spaces MNI152NLin2009cAsym:res-2 MNI152NLin6Asym:res-2 \
                               fsaverage fsnative func
               --cifti-output 91k

        4. Place the fMRIPrep output under ``{study_path}/derivatives`` following
           the BIDS-derivatives convention: one named pipeline subdir per run,
           each containing ``sub-*/ses-*/func`` (so ``{study_path}/derivatives``
           must resolve to the *container*, not to a single pipeline):

           - ``derivatives/fmriprep/``            -> ``MNI152NLin2009cAsym``
             volume (+ brain mask) and ``fsaverage`` surface (``hemi-{L,R}``
             GIFTIs).
           - ``derivatives/fmriprep-cifti-mni6/`` -> ``MNI152NLin6Asym`` volume
             (+ brain mask) and ``fsLR`` ``den-91k`` CIFTI (``.dtseries.nii``).

           ``Study``'s derivative discovery finds both trees: each (subject,
           session) gets one ``Fmri`` event per output file, tagged with its
           ``derivatives_folder`` and ``spec`` (``res``, ``den``); missing
           spaces or a missing pipeline are skipped. A recipe keeps one tree
           per space with a ``QueryEvents`` step on ``derivatives_folder``.

    Notes:
        - Raw data is DICOM, not BIDS; scan-type names vary across sites and
          protocol versions.
        - Demographics (age, sex, diagnosis) are loaded from the
          ``ALL_REST_AND_ANAT_*.csv`` image inventory file exported from LONI,
          which should be placed directly under ``{study_path}/``.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = (
        "ADNI",
        "Alzheimer's Disease Neuroimaging Initiative",
    )

    DERIVATIVES_DIR: tp.ClassVar[str] = "derivatives"
    # The primary fMRIPrep tree, ``derivatives/fmriprep/sub-*``: its
    # MNI152NLin2009cAsym BOLD defines the timelines and their TR.
    FMRIPREP_DIR: tp.ClassVar[str] = "fmriprep"
    BRAINMARKS_DATASET: tp.ClassVar[str] = "adni.schaefer400"
    _MNI_BOLD_GLOB: tp.ClassVar[str] = (
        "*task-rest*space-MNI152NLin2009cAsym*desc-preproc_bold.nii.gz"
    )

    bibtex: tp.ClassVar[str] = """
    @article{jack2008alzheimer,
        title={The Alzheimer's disease neuroimaging initiative (ADNI): MRI methods},
        author={Jack Jr, Clifford R and Bernstein, Matt A and Fox, Nick C and Thompson, Paul and Alexander, Gene and Harvey, Danielle and Borowski, Bret and Britson, Paula J and L. Whitwell, Jennifer and Ward, Chadwick and others},
        journal={Journal of Magnetic Resonance Imaging},
        volume={27},
        number={4},
        pages={685--691},
        year={2008},
        doi={10.1002/jmri.21049}
    }
    """
    url: tp.ClassVar[str] = "https://adni.loni.usc.edu/"
    licence: tp.ClassVar[str] = "Custom"
    description: tp.ClassVar[str] = (
        "Resting-state fMRI from participants in the Alzheimer's Disease Neuroimaging Initiative (ADNI)."
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=2499,
        num_subjects=947,
        # First timeline emits 4 spaces: fsaverage surface + MNI2009c volume
        # (fmriprep tree) and MNI6 volume + fsLR CIFTI (fmriprep-cifti-mni6
        # tree). Timelines missing the CIFTI/MNI6 tree emit fewer.
        num_events_in_query=4,
        event_types_in_query={"Fmri"},
        data_shape=(327684, 140),  # fsaverage (both hemispheres) comes first
        # Sampling frequency (1/TR) of the first query timeline. TR is not
        # constant across ADNI: sites/protocols range from ~3 s to ~6 s, so this
        # is representative of the first timeline only (here ~6 s -> 0.166 Hz),
        # not a study-wide constant.
        frequency=0.166,
        fmri_spaces={
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "fsaverage",
            "fsLR",
        },
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: events from Study's derivative discovery (derivatives_folder + spec)
        self.version = "v1"

    def _download(self, overwrite: bool = False) -> None:
        raise NotImplementedError(
            "ADNI data must be downloaded manually from https://adni.loni.usc.edu/ "
            "after registration and data-use agreement approval. "
            "See the class docstring for the full setup steps."
        )

    def _get_brainmarks_split(self) -> dict[str, str]:
        """Return a cached subject-ID -> split mapping from Brainmarks.

        Keys are in Brainmarks format (``NNN S NNNN`` without underscores or
        the ``ADNI`` prefix, e.g. ``002S0295``).  Returns an empty dict if
        ``BRAINMARKS_DATASET`` is unset or the Arrow shards are not found.
        """
        if not hasattr(self, "_brainmarks_split_cache"):
            self._brainmarks_split_cache: dict[str, str] = (
                data.load_brainmarks_split(self.BRAINMARKS_DATASET)
                if self.BRAINMARKS_DATASET
                else {}
            )
        return self._brainmarks_split_cache

    @staticmethod
    def _bids_subject_to_adni(bids_sub: str) -> str:
        """Convert BIDS subject ID (``ADNI002S0295``) back to ADNI format (``002_S_0295``)."""
        raw = bids_sub.removeprefix("ADNI")  # e.g. "002S0295"
        return f"{raw[:3]}_{raw[3]}_{raw[4:]}"

    def _load_phenotypic(self) -> dict[str, dict[str, tp.Any]]:
        """Return per-subject demographics from the ``ALL_REST_AND_ANAT_*.csv`` file.

        Returns a dict keyed by ADNI subject ID (``002_S_0295``) with fields:
        ``sex`` (``"male"``/``"female"``), ``age`` (int at first available scan),
        and ``diagnosis`` (ADNI group label: CN/MCI/EMCI/LMCI/AD/SMC).

        Returns an empty dict when no readable CSV is found (non-fatal).
        """
        if hasattr(self, "_phenotypic_cache"):
            return self._phenotypic_cache
        matches = sorted(self.path.glob("ALL_REST_AND_ANAT_*.csv"))
        candidate = data.latest_existing_file(matches)
        result: dict[str, dict[str, tp.Any]] = {}
        if candidate is None:
            logger.warning(
                "No readable ALL_REST_AND_ANAT_*.csv found under %s (broken links: %s); "
                "demographics will be absent from timelines.",
                self.path,
                [p.name for p in matches if not p.is_file()],
            )
        else:
            df = pd.read_csv(candidate)
            df = df.dropna(subset=["Subject", "Sex", "Age", "Group"])
            # One row per subject: keep the smallest age (earliest visit)
            df = df.sort_values("Age").drop_duplicates(subset=["Subject"], keep="first")
            for _, row in df.iterrows():
                result[str(row["Subject"])] = dict(
                    sex="female" if str(row["Sex"]).strip().upper() == "F" else "male",
                    age=int(row["Age"]),
                    diagnosis=str(row["Group"]).strip(),
                )
        self._phenotypic_cache: dict[str, dict[str, tp.Any]] = result
        return result

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        primary = self._pipeline_root(self.FMRIPREP_DIR)
        if primary is None:
            raise RuntimeError(
                f"fMRIPrep derivatives not found under "
                f"{self.path / self.DERIVATIVES_DIR}. "
                "See the class docstring for the full setup steps."
            )
        for sub_dir in sorted(primary.iterdir()):
            if not sub_dir.is_dir() or not sub_dir.name.startswith("sub-"):
                continue
            bids_sub = sub_dir.name[4:]  # strip "sub-", e.g. "ADNI002S0295"
            for ses_dir in sorted(sub_dir.iterdir()):
                if not ses_dir.is_dir() or not ses_dir.name.startswith("ses-"):
                    continue
                session = ses_dir.name[4:]  # strip "ses-"
                func_dir = ses_dir / "func"
                if not func_dir.exists():
                    continue
                # One canonical MNI152NLin2009cAsym rest BOLD per (subject,
                # session); skip sessions fmriprep produced no such volume for.
                if next(func_dir.glob(self._MNI_BOLD_GLOB), None) is not None:
                    yield dict(subject=bids_sub, session=session)

    def _get_bold_path(self, timeline: dict[str, tp.Any]) -> Path:
        primary = self._pipeline_root(self.FMRIPREP_DIR)
        if primary is None:
            raise RuntimeError(
                f"fMRIPrep derivatives not found under "
                f"{self.path / self.DERIVATIVES_DIR}. "
                "See the class docstring for the full setup steps."
            )
        func_dir = self._func_prefix(primary, timeline).parent
        matches = sorted(func_dir.glob(self._MNI_BOLD_GLOB))
        assert len(matches) == 1, (
            f"expected exactly one MNI152NLin2009cAsym rest BOLD in {func_dir}, "
            f"found {len(matches)}: {[m.name for m in matches]}"
        )
        return matches[0]

    def _pipeline_root(self, pipeline: str) -> Path | None:
        root = (self.path / self.DERIVATIVES_DIR).resolve() / pipeline
        return root if root.exists() else None

    def _func_prefix(self, root: Path, timeline: dict[str, tp.Any]) -> Path:
        sub, ses = f"sub-{timeline['subject']}", f"ses-{timeline['session']}"
        return root / sub / ses / "func" / f"{sub}_{ses}_task-rest"

    @staticmethod
    def _get_tr(bold_path: Path) -> float:
        """Read TR in seconds from the fmriprep JSON sidecar."""
        sidecar = bold_path.with_suffix("").with_suffix(".json")
        if sidecar.exists():
            return float(json.loads(sidecar.read_text("utf8"))["RepetitionTime"])
        raise FileNotFoundError(f"No JSON sidecar found alongside {bold_path.name}")

    def _fmri_run(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
        # preprocessed only; TR varies by site (3-6 s): read from the MNI2009c sidecar
        adni_sub = self._bids_subject_to_adni(timeline["subject"])  # "002_S_0295"
        # Brainmarks keys drop the ADNI prefix and underscores (e.g. "002S0295").
        brainmarks_key = timeline["subject"].removeprefix("ADNI")
        return {
            "entities": {
                "subject": timeline["subject"],
                "session": timeline["session"],
                "task": "rest",
            },
            "start": 0.0,
            "frequency": 1.0 / self._get_tr(self._get_bold_path(timeline)),
            "modality": "rsfmri",
            **self._load_phenotypic().get(adni_sub, {}),
            "brainmarks_split": self._get_brainmarks_split().get(brainmarks_key),
        }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        # Every event is an Fmri event added by Study from ``_fmri_run``.
        return pd.DataFrame()
