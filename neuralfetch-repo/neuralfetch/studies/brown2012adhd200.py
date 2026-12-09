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
from neuralset.events import study

logger = logging.getLogger(__name__)


class Brown2012Adhd200(study.Study):
    """ADHD-200: Resting-state fMRI for ADHD classification across multiple sites.

    The ADHD-200 Sample aggregates resting-state fMRI and phenotypic data from
    973 participants across 8 international imaging sites, released as part of
    the ADHD-200 Global Competition.

    Experimental Design:
        - 3T fMRI recordings (TR varies by site: 1.5-2.5 seconds)
        - 973 participants (776 training + 197 test) across 8 sites
        - Paradigm: eyes-open resting state
            * 1–3 resting-state runs per participant (varies by site)
        - Sites: Brown, KKI, NeuroIMAGE, NYU, OHSU, Peking (3 cohorts),
          Pittsburgh, WashU

    Notes:
        - Participants include children and adolescents (ages 7–21).
        - Diagnosis labels: ADHD-Combined, ADHD-Inattentive,
          ADHD-Hyperactive, TDC (typically developing control).
        - TR varies by site; read from each NIfTI header.
        - 2 IDs are left out (``EXCLUDED_SUBJECTS``): persons released under two IDs
          (same anatomy), 0010082 = 0010010 and 3653737 = 0010103.
        - 973 enrolled; 961 have a participants.tsv entry; 955 have BOLD files
          on S3 (6 NYU subjects have metadata but no BOLD in the S3 release).
        - Each run emits a raw Fmri event (the BIDS BOLD under ``download/``,
          ``space="custom"``) first, so ``_info.data_shape`` reflects the raw image;
          ``Study`` then adds the outputs of the site's fMRIPrep 24.1.1 tree
          ``derivatives/<site>`` (one tree per site, named by
          ``derivatives_folder``; see :mod:`neuralset.events.fmri_derivatives`):
          ``MNI152NLin2009aSym`` (``res=1``), ``MNI152NLin2009cAsym`` (``res=2``),
          ``MNI152NLin6Asym`` (``res=2``), ``fsaverage`` and ``fsLR``
          (``den=91k``), with brain masks for the volumes. Subject labels are
          unique across sites, so a run only matches its own site's tree.

    Missing phenotypic data:
        - Brown test-set (26 subjects): diagnosis was "pending" at release and
          was never updated; age/sex/handedness are present.

    Known data issues (see https://fcon_1000.projects.nitrc.org/indi/adhd200/):
        - Structural images for 73 participants (Peking_1, NYU, OHSU) had x/z
          dimensions reversed; does not affect BOLD data we load.
        - Phenotypic gender/age errors for 49 participants (Peking_1, KKI, NYU,
          OHSU) were corrected in the S3 release.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("ADHD-200", "ADHD200")

    bibtex: tp.ClassVar[str] = """
    @article{brown2012adhd200,
        title={ADHD-200 Global Competition: diagnosing ADHD using personal
               characteristic data can outperform resting state fMRI
               measurements},
        author={Brown, Matthew R. and Sidhu, Gagan S. and Greiner, Russell and
                Asgarian, Nasimeh and Bastani, Meysam and Silverstone, Peter H.
                and Greenshaw, Andrew J. and Dursun, Serdar M.},
        journal={Frontiers in Systems Neuroscience},
        volume={6},
        pages={69},
        year={2012},
        publisher={Frontiers},
        doi={10.3389/fnsys.2012.00069},
        url={https://www.frontiersin.org/articles/10.3389/fnsys.2012.00069/full}
    }
    """
    url: tp.ClassVar[str] = "https://fcon_1000.projects.nitrc.org/indi/adhd200/index.html"
    licence: tp.ClassVar[str] = "CC-BY-NC-SA-3.0"
    description: tp.ClassVar[str] = (
        "Resting-state fMRI from 973 participants (children/adolescents, "
        "ages 7–21) across 8 sites for ADHD classification"
    )
    requirements: tp.ClassVar[tuple[str, ...]] = (
        "boto3",
        "botocore",
        "nibabel",
        "pybids",
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1398,
        num_subjects=953,  # 6 NYU subjects have TSV entries but no BOLD on S3
        query="subject == 'Brown2012Adhd200/0026001'",
        num_events_in_query=6,  # raw + 5 fmriprep spaces
        event_types_in_query={"Fmri"},
        data_shape=(64, 64, 35, 251),  # raw BIDS BOLD, subject 0026001 (Brown site)
        frequency=0.5,  # TR=2.0s
        fmri_spaces={
            "custom",
            "MNI152NLin2009aSym",
            "MNI152NLin2009cAsym",
            "MNI152NLin6Asym",
            "fsaverage",
            "fsLR",
        },
    )

    S3_BUCKET: tp.ClassVar[str] = "fcp-indi"
    S3_PREFIX: tp.ClassVar[str] = "data/Projects/ADHD200/RawDataBIDS/"

    #: Subject IDs left out: second IDs of persons released twice (same anatomy)
    EXCLUDED_SUBJECTS: tp.ClassVar[frozenset[str]] = frozenset({"0010082", "3653737"})

    # Non-identity dx label remappings from participants.tsv
    _DX_LABELS: tp.ClassVar[dict[str, str]] = {
        "Typically Developing Children": "TDC",
        "ADHD-Hyperactive/Impulsive": "ADHD-Hyperactive",
    }

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # derivatives attached by Study; v2: EXCLUDED_SUBJECTS left out
        self.version = "v2"

    def _download(self, overwrite: bool = False) -> None:
        with download.success_writer(self.path / "download_all") as already_done:
            if already_done and not overwrite:
                return
            download.S3(
                study="Brown2012Adhd200",
                bucket=self.S3_BUCKET,
                prefix=self.S3_PREFIX,
                anonymous=True,
                dset_dir=self.path,
            ).download(overwrite=overwrite)

    def _build_split_map(self) -> dict[int, str]:
        """Return mapping of numeric subject ID → split ('train' or 'test')."""
        if not hasattr(self, "_phenotypic_cache"):
            self._phenotypic_cache: pd.DataFrame = self._load_phenotypic()
        pheno = self._phenotypic_cache
        if pheno.empty or "split" not in pheno.columns:
            return {}
        valid = pheno[pheno["participant_id"].notna() & pheno["split"].notna()]
        return dict(zip(valid["participant_id"].astype(int), valid["split"]))

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        dl_dir = self.path / "download"
        split_map = self._build_split_map()
        for site_dir in sorted(dl_dir.iterdir()):
            if not site_dir.is_dir() or site_dir.name.startswith("."):
                continue
            for bold in sorted(site_dir.rglob("*_bold.nii.gz")):
                entities = _parse_bold_entities(bold)
                if entities is None or entities["subject"] in self.EXCLUDED_SUBJECTS:
                    continue
                subject = entities["subject"]
                assert subject is not None
                tl: dict[str, tp.Any] = dict(
                    subject=subject,
                    session=entities["session"],
                    task=entities["task"],
                    run=entities["run"],
                    site=site_dir.name,
                    bold_path=str(bold),
                )
                if int(subject) in split_map:
                    tl["split"] = split_map[int(subject)]
                yield tl

    def _get_tr(self, bold_path: Path) -> float:
        """Read TR in seconds from the NIfTI header (pixdim[4])."""
        img = nib.load(str(bold_path))
        tr = float(img.header.get_zooms()[3])  # type: ignore[union-attr, attr-defined]
        expected_trs = [1.5, 1.96, 2.0, 2.5, 3.0]
        if not any(abs(tr - t) < 1e-4 for t in expected_trs):
            raise ValueError(f"Unexpected TR {tr} in {bold_path}")
        return tr

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        # raw BOLD only; Study attaches derivatives/<site> (fMRIPrep 24.1.1)
        bold_path = Path(timeline["bold_path"])
        result = pd.DataFrame(
            [
                dict(
                    type="Fmri",
                    start=0.0,
                    frequency=1.0 / self._get_tr(bold_path),
                    filepath=str(bold_path),
                    space="custom",
                    preproc="custom",
                )
            ]
        )
        for key, value in self._get_subject_phenotype(timeline["subject"]).items():
            result[key] = value
        return result

    def _load_test_ids(self) -> set[int]:
        """Return subject IDs belonging to the competition test set.

        Derived from ``*_TestRelease_phenotypic.csv`` and
        ``allSubs_testSet_phenotypic_dx.csv``.  The two sources partially
        overlap; their union covers all 197 test subjects.  The
        ``participants.tsv`` files do not carry split information.
        """
        dl_dir = self.path / "download"
        ids: set[int] = set()
        for p in sorted(dl_dir.glob("*_TestRelease_phenotypic.csv")):
            ids.update(pd.read_csv(p).iloc[:, 0].dropna().astype(int))
        allsubs = dl_dir / "allSubs_testSet_phenotypic_dx.csv"
        if allsubs.exists():
            ids.update(pd.read_csv(allsubs)["ID"].dropna().astype(int))
        return ids

    def _load_phenotypic(self) -> pd.DataFrame:
        """Load per-site ``participants.tsv`` files tagged with train/test split."""
        dl_dir = self.path / "download"
        tsvs = sorted(dl_dir.glob("*/participants.tsv"))
        if not tsvs:
            return pd.DataFrame()
        test_ids = self._load_test_ids()
        frames = []
        for tsv in tsvs:
            df = pd.read_csv(tsv, sep="\t", encoding="latin1")
            df["site"] = tsv.parent.name
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined["split"] = combined["participant_id"].apply(
            lambda x: "test" if int(x) in test_ids else "train"
        )
        return combined

    @staticmethod
    def _normalize_handedness(raw: tp.Any) -> str | None:
        """Map raw handedness to 'right', 'left', or 'ambidextrous'.

        Most sites use word labels; NYU uses continuous EHI scores (−1 to +1)
        with −999 as a missing sentinel.
        """
        s = str(raw).strip()
        if s in ("", "nan"):
            return None
        sl = s.lower()
        if sl in ("right", "r"):
            return "right"
        if sl in ("left", "l"):
            return "left"
        if sl in ("ambidextrous", "ambi"):
            return "ambidextrous"
        try:
            val = float(s)
        except ValueError:
            return None
        if val == -999:
            return None
        return "right" if val > 0 else ("left" if val < 0 else "ambidextrous")

    def _get_subject_phenotype(self, subject_id: str) -> dict[str, tp.Any]:
        if not hasattr(self, "_phenotypic_cache"):
            self._phenotypic_cache = self._load_phenotypic()
        pheno = self._phenotypic_cache
        if pheno.empty:
            return {}
        rows = pheno.loc[pheno["participant_id"] == int(subject_id)]
        if rows.empty:
            logger.debug("No phenotypic data for subject %s", subject_id)
            return {}
        row = rows.iloc[0]
        result: dict[str, tp.Any] = {}
        if "age" in row.index and pd.notna(row["age"]):
            result["age"] = row["age"]
        if "gender" in row.index and pd.notna(row["gender"]):
            result["sex"] = str(row["gender"]).lower()
        if "dx" in row.index and pd.notna(row["dx"]):
            dx = str(row["dx"]).strip()
            result["diagnosis"] = self._DX_LABELS.get(dx, dx)
        if "handedness" in row.index and pd.notna(row["handedness"]):
            handedness = self._normalize_handedness(row["handedness"])
            if handedness is not None:
                result["handedness"] = handedness
        return result
