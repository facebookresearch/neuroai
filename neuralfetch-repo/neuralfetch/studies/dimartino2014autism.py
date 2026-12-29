# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp
from pathlib import Path

import nibabel as nib
import pandas as pd

from neuralfetch import download
from neuralfetch.bids.study import _parse_bold_entities
from neuralfetch.utils.data import load_brainmarks_split
from neuralset.events import study

logger = logging.getLogger(__name__)

PHENOTYPIC_VARS: dict[str, str] = {
    "DX_GROUP": "diagnosis",
    "AGE_AT_SCAN": "age",
    "SEX": "sex",
    "HANDEDNESS_CATEGORY": "handedness",
}

PHENOTYPIC_TRANSFORMS: dict[str, dict] = {
    "DX_GROUP": {1: "ASD", 2: "Control"},
    "SEX": {1: "male", 2: "female"},
    "HANDEDNESS_CATEGORY": {
        # ABIDE-II participants.tsv: numeric codes (pandas reads them as
        # 1.0/2.0/3.0, which match these int keys under numeric equality).
        "-9999": None,
        -9999: None,
        1: "right",
        2: "left",
        3: "ambidextrous",
        # ABIDE-I Phenotypic CSV: string codes. Normalize to the same vocabulary
        # so both studies emit right / left / ambidextrous. "Mixed" and "L->R"
        # (converted handedness) are grouped with ambidextrous as non-lateralized.
        "R": "right",
        "L": "left",
        "Ambi": "ambidextrous",
        "Mixed": "ambidextrous",
        "L->R": "ambidextrous",
    },
}


class _AbideBase(study.Study):
    """Shared logic for ABIDE-I and ABIDE-II.

    Subclasses set S3_BUCKET, S3_PREFIX, and _STUDY_NAME.
    Phenotypic data is a single composite CSV at the root of the S3 prefix
    with columns SUB_ID, SITE_ID, DX_GROUP (1=ASD, 2=Control), AGE_AT_SCAN,
    SEX, HANDEDNESS_CATEGORY, and ASD-specific behavioral measures.
    """

    S3_BUCKET: tp.ClassVar[str] = "fcp-indi"
    S3_PREFIX: tp.ClassVar[str]
    PHENOTYPIC_CSV: tp.ClassVar[str]
    PHENOTYPIC_S3_KEY: tp.ClassVar[str]
    IGNORE_DIRS: tp.ClassVar[tuple[str, ...]] = ()
    BRAINMARKS_DATASET: tp.ClassVar[str] = ""  # e.g. "abide1.flat"
    #: Subject IDs left out
    EXCLUDED_SUBJECTS: tp.ClassVar[frozenset[str]] = frozenset()

    requirements: tp.ClassVar[tuple[str, ...]] = (
        "boto3",
        "botocore",
        "nibabel",
        "pybids",
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v2"

    def _download(self, overwrite: bool = False) -> None:
        name = self.__class__.__name__
        with download.success_writer(self.path / "download_all") as already_done:
            if not already_done or overwrite:
                download.S3(
                    study=name,
                    bucket=self.S3_BUCKET,
                    prefix=self.S3_PREFIX,
                    anonymous=True,
                    dset_dir=self.path,
                ).download(overwrite=overwrite)
        self._download_phenotypic()

    def _download_phenotypic(self) -> None:
        """Download the composite phenotypic CSV from the S3 project root."""
        name = self.__class__.__name__
        dest = self.path / "download" / self.PHENOTYPIC_CSV
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            download.S3(
                study=name,
                bucket=self.S3_BUCKET,
                anonymous=True,
                dset_dir=self.path,
                files_with_destinations=[(self.PHENOTYPIC_S3_KEY, str(dest))],
            ).download()

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        for site_dir in sorted(dl_dir.iterdir()):
            if not site_dir.is_dir():
                continue
            if site_dir.name.startswith(".") or site_dir.name in self.IGNORE_DIRS:
                continue
            for bold in sorted(site_dir.rglob("*_bold.nii.gz")):
                entities = _parse_bold_entities(bold)
                if entities is None or entities["subject"] in self.EXCLUDED_SUBJECTS:
                    continue
                timeline = dict(
                    subject=entities["subject"],
                    task=entities["task"],
                    site=site_dir.name,
                    bold_path=str(bold),
                )
                # optional entities: absent in ABIDE-I filenames, present in ABIDE-II
                for key, value in (
                    ("session", entities["session"]),
                    ("acq", entities["acquisition"]),
                    ("run", entities["run"]),
                ):
                    if value is not None:
                        timeline[key] = value
                yield timeline

    def _get_tr(self, bold_path: Path) -> float:
        """Read TR in seconds from the NIfTI header (pixdim[4])."""
        img = nib.load(str(bold_path))
        zooms = img.header.get_zooms()  # type: ignore[union-attr, attr-defined]
        if len(zooms) < 4:
            raise ValueError(f"NIfTI file at {bold_path.name} is not 4D (zooms={zooms})")
        return float(zooms[3])

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        bold_path = Path(timeline["bold_path"])
        tr = self._get_tr(bold_path)
        # Raw BOLD: Study adds one event per space of the derivatives/ tree.
        rows: list[dict[str, tp.Any]] = [
            dict(
                type="Fmri",
                start=0.0,
                frequency=1.0 / tr,
                filepath=str(bold_path),
                space="custom",
                preproc="custom",
            ),
        ]

        result = pd.DataFrame(rows)
        phenotype = self._get_subject_phenotype(timeline["subject"])
        for key, value in phenotype.items():
            result[key] = value
        split_map = self._get_brainmarks_split()
        result["brainmarks_split"] = split_map.get(timeline["subject"])
        return result

    # ------------------------------------------------------------------
    # Phenotypic data (single composite CSV at the root of the download)
    # ------------------------------------------------------------------

    def _get_brainmarks_split(self) -> dict[str, str]:
        """Return a cached subject-ID -> split mapping from Brainmarks.

        Returns an empty dict if ``BRAINMARKS_DATASET`` is not set or the
        Arrow shards cannot be found (see ``load_brainmarks_split``).
        """
        if not hasattr(self, "_brainmarks_split_cache"):
            self._brainmarks_split_cache: dict[str, str] = (
                load_brainmarks_split(self.BRAINMARKS_DATASET)
                if self.BRAINMARKS_DATASET
                else {}
            )
        return self._brainmarks_split_cache

    def _load_phenotypic(self) -> pd.DataFrame:
        csv_path = self.path / "download" / self.PHENOTYPIC_CSV
        if not csv_path.exists():
            logger.warning("Phenotypic CSV not found: %s", csv_path)
            return pd.DataFrame()
        return pd.read_csv(csv_path)

    def _get_subject_phenotype(self, subject_id: str) -> dict[str, tp.Any]:
        if not hasattr(self, "_phenotypic_cache"):
            self._phenotypic_cache: pd.DataFrame = self._load_phenotypic()
        pheno = self._phenotypic_cache
        if pheno.empty:
            return {}
        try:
            sid = int(subject_id)
        except ValueError:
            return {}
        rows = pheno.loc[pheno["SUB_ID"] == sid]
        if rows.empty:
            logger.debug("No phenotypic data for subject %s", subject_id)
            return {}
        row = rows.iloc[0]
        result = {}
        for col in PHENOTYPIC_VARS:
            if col not in row.index or pd.isna(row[col]):
                continue
            val = row[col]
            transforms = PHENOTYPIC_TRANSFORMS.get(col, {})
            val = transforms.get(val, val)
            if val is None:
                continue
            result[PHENOTYPIC_VARS[col]] = val
        return result


class DiMartino2014Autism(_AbideBase):
    """ABIDE-I: Resting-state fMRI for autism spectrum disorder research.

    The Autism Brain Imaging Data Exchange I (ABIDE-I) aggregates resting-state
    fMRI, structural MRI, and phenotypic data from 1112 participants (539 with
    ASD, 573 typical controls) across 17 international sites.

    Experimental Design:
        - 3T resting-state fMRI (TR varies by site)
        - 1112 participants (539 ASD, 573 Control), ages 7-64 (median 14.7 years);
          1104 after the 8 left-out IDs (see Notes)
        - 17 sites: Caltech, CMU, KKI, Leuven, MaxMun, NYU, OHSU, Olin,
          Pitt, SBL, SDSU, Stanford, Trinity, UCLA (x2), UM (x2), USM, Yale
        - Paradigm: eyes-open or eyes-closed resting state (varies by site)

    Notes:
        - Diagnosis: ASD (DX_GROUP=1) vs. typical controls (DX_GROUP=2).
        - TR and eyes-open/closed protocol vary by site.
        - Released August 2012 via INDI/NITRC.
        - 8 IDs are left out (``EXCLUDED_SUBJECTS``): scans released twice under two
          IDs, and persons scanned at two sites under two IDs (same anatomy).
        - In lieu of running fmriprep, alternate preprocessed data available at:
            - http://preprocessed-connectomes-project.org/abide/

    Derivatives:
        Each run emits its raw BOLD (``space="custom"``); ``Study`` adds the
        fMRIPrep 24.1.1 outputs of ``derivatives/``, one tree for all sites (see
        :mod:`neuralset.events.fmri_derivatives`): ``MNI152NLin2009aSym``
        (``res=1``), ``MNI152NLin2009cAsym`` and ``MNI152NLin6Asym`` (native
        resolution, and ``res=2``), ``fsaverage`` and ``fsLR`` (``den=91k``).
        ``spec`` tells the two resolutions of a space apart.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("ABIDE", "ABIDE-I", "ABIDE_I")

    bibtex: tp.ClassVar[str] = """
    @article{dimartino2014autism,
        title={The autism brain imaging data exchange: towards a large-scale
               evaluation of the intrinsic brain architecture in autism},
        author={Di Martino, Adriana and Yan, Chao-Gan and Li, Qingyang and
                Denio, Erin and Castellanos, Francisco X and Alaerts, Kaat and
                Anderson, Jeffrey S and Assaf, Michal and Bookheimer, Susan Y and
                Dapretto, Mirella and others},
        journal={Molecular Psychiatry},
        volume={19},
        number={6},
        pages={659--667},
        year={2014},
        publisher={Nature Publishing Group},
        doi={10.1038/mp.2013.78},
        url={https://www.nature.com/articles/mp201378}
    }
    """
    url: tp.ClassVar[str] = "https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html"
    licence: tp.ClassVar[str] = "CC-BY-NC-SA-3.0"
    description: tp.ClassVar[str] = (
        "Resting-state fMRI from 1112 participants (539 ASD, 573 Control), ages 7-64, "
        "across 17 sites for ASD research (ABIDE-I); 8 duplicate IDs left out (1104 "
        "subjects)"
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1155,
        num_subjects=1104,
        num_events_in_query=8,
        event_types_in_query={"Fmri"},
        data_shape=(64, 64, 29, 200),
        frequency=0.667,
        fmri_spaces={
            "MNI152NLin2009aSym",
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "custom",
            "fsLR",
            "fsaverage",
        },
    )

    S3_PREFIX: tp.ClassVar[str] = "data/Projects/ABIDE/RawDataBIDS/"
    PHENOTYPIC_CSV: tp.ClassVar[str] = "Phenotypic_V1_0b_preprocessed1.csv"
    PHENOTYPIC_S3_KEY: tp.ClassVar[str] = (
        "data/Projects/ABIDE/Phenotypic_V1_0b_preprocessed1.csv"
    )
    # abide.flat covers 826 ABIDE-I subjects; ~286 ABIDE-I subjects without
    # a Brainmarks entry will have brainmarks_split = NaN.
    BRAINMARKS_DATASET: tp.ClassVar[str] = "abide.flat"
    EXCLUDED_SUBJECTS: tp.ClassVar[frozenset[str]] = frozenset(
        {
            # the same scan under two IDs with opposite diagnoses: both left out
            "0050805",
            "0050808",
            "0050578",
            "0050602",
            # the same scan as 0050279's
            "0050286",
            # the same persons as 0050645, 0050041 and 0051326 (same anatomy, other sites)
            "0050003",
            "0050658",
            "0051330",
        }
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        self.version = "v3"  # v3: EXCLUDED_SUBJECTS left out
