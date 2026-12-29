# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


"""HCP 1200 — Human Connectome Project Young Adult 3T resting-state fMRI.

``VanEssen2012HumanRest`` loads the WU-Minn HCP 1200 Subjects Release's 3T
resting-state fMRI (4 runs per participant): CIFTI-2 grayordinate timeseries
(91282 vertices, TR = 0.72 s) in MSMSulc and MSMAll registration variants.
``_BaseHCP`` and ``_BaseHCP3T`` hold what the HCP-YA fMRI studies share.

HCP data requires accepting the WU-Minn HCP Open Access Data Use Terms, so the files
are downloaded manually: ``study.download()`` raises an error that gives the steps and
the folder layout the loader reads.
Demographics CSV must be obtained separately from BALSA
(https://balsa.wustl.edu/project?project=HCP_YA) and placed in ``{path}/metadata/``.

HCP naming caveat: rfMRI files include ``hp2000_clean`` in the name (ICA-FIX
denoised); tfMRI files use ``_Atlas.dtseries.nii`` and ``_Atlas_MSMAll.dtseries.nii``
(ICA-FIX is absent from the HCP-YA 1200 for task fMRI).

Reference
---------
Van Essen DC, Smith SM, Barch DM, et al. The WU-Minn Human Connectome
Project: An overview. NeuroImage. 2013;80:62-79.

Data: https://www.humanconnectome.org/study/hcp-young-adult
"""

import functools
import json
import logging
import os
import typing as tp
from pathlib import Path

import nibabel
import numpy as np
import pandas as pd
import requests

from neuralset.events import study

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HCP — shared constants and helpers
# ---------------------------------------------------------------------------

S3_PREFIX = "s3://hcp-openaccess/HCP_1200"

# Per-subject phenotypic columns merged from the HCP BALSA export
# (``HCP_YA_subjects_*.csv`` under ``{study_path}/metadata/``). Includes
# demographics + NIH Toolbox cognitive composites and tasks + emotion/affect
# + NEO-FFI personality proxies. Restricted columns (handedness, race, etc.)
# require a separate DUC and are not loaded here.
PHENO_COLS = (
    # Demographics
    "Age",
    "Gender",
    # NIH Toolbox composites (core cognition)
    "CogFluidComp_AgeAdj",
    "CogCrystalComp_AgeAdj",
    "CogTotalComp_AgeAdj",
    # NIH Toolbox cognitive tasks
    "Flanker_AgeAdj",
    "CardSort_AgeAdj",
    "ListSort_AgeAdj",
    "PicVocab_AgeAdj",
    "ProcSpeed_AgeAdj",
    # Emotion / affect
    "PercStress_Unadj",
    "LifeSatisf_Unadj",
    "EmotSupp_Unadj",
    # Fluid reasoning (Penn Progressive Matrices) and the unadjusted Flanker score
    "PMAT24_A_CR",
    "Flanker_Unadj",
    # Personality (NEO-FFI proxies)
    "NEOFAC_A",
    "NEOFAC_C",
    "NEOFAC_E",
    "NEOFAC_O",
    "NEOFAC_N",
    # Sleep quality (Pittsburgh Sleep Quality Index, global score 0-21)
    "PSQI_Score",
)

_TR_3T = 0.72
_HCP_REGISTRATIONS = ("msmsulc", "msmall")
_REG_TO_DESC = {"msmsulc": "MSMSulc", "msmall": "MSMAll"}


_REST_RUNS = (
    "rfMRI_REST1_LR",
    "rfMRI_REST1_RL",
    "rfMRI_REST2_LR",
    "rfMRI_REST2_RL",
)


def _iter_subjects(study_path: Path) -> tp.Iterator[str]:
    """Yield 6-digit HCP subject IDs found under ``{study_path}/fmri/``."""
    fmri_dir = study_path / "fmri"
    if not fmri_dir.exists():
        return
    for sub_dir in sorted(fmri_dir.iterdir()):
        if sub_dir.is_dir() and sub_dir.name.isdigit() and len(sub_dir.name) == 6:
            yield sub_dir.name


def _hcp_run_dir(study_path: Path, subject: str, run: str) -> Path:
    return study_path / "fmri" / subject / "MNINonLinear" / "Results" / run


def _resolve_cifti_filepath(
    study_path: Path, subject: str, run: str, registration: str, *, ica_fix: bool
) -> Path | None:
    """Resolve the HCP CIFTI grayordinate file for a given registration.

    Rest data is ICA-FIX denoised (``hp2000_clean`` suffix); task data uses
    the minimally preprocessed variant (no ``hp2000_clean``). Returns
    ``None`` if the expected file is not on disk.
    """
    base = _hcp_run_dir(study_path, subject, run)
    if registration == "msmall":
        suffix = (
            "_Atlas_MSMAll_hp2000_clean.dtseries.nii"
            if ica_fix
            else "_Atlas_MSMAll.dtseries.nii"
        )
    else:  # msmsulc
        suffix = "_Atlas_hp2000_clean.dtseries.nii" if ica_fix else "_Atlas.dtseries.nii"
    fp = base / f"{run}{suffix}"
    return fp if fp.exists() else None


# folder name of the fsaverage derivatives already resampled from the CIFTI
_FSAVERAGE_DERIVATIVES = "brainai-fsaverage"


def _fsaverage_dir(study_path: Path, subject: str, run_name: str) -> Path:
    """Path to the BIDS-derivatives fsaverage directory for one (subject, run)."""
    return (
        study_path
        / "derivatives"
        / _FSAVERAGE_DERIVATIVES
        / "fmri"
        / subject
        / "MNINonLinear"
        / "Results"
        / run_name
    )


def _resolve_fsaverage_filepath(
    study_path: Path, subject: str, run: str, registration: str
) -> Path | None:
    """Existence check for the left-hemisphere fsaverage GIFTI derivative.

    Returns the path to the hemi-L file if both the hemi-L data and the
    matching validROI siblings should be present.
    """
    desc = _REG_TO_DESC[registration]
    fp = (
        _fsaverage_dir(study_path, subject, run)
        / f"{run}_space-fsaverage_desc-{desc}_hemi-L.func.gii"
    )
    return fp if fp.exists() else None


def _load_fsaverage_gifti(
    path: Path,
    subject: str,
    run_name: str,
    registration: str,
) -> nibabel.Nifti2Image:
    """Load L+R fsaverage GIFTI, apply validROI masks, return vertices x time.

    Vertices marked invalid by the BIDS-derivatives ``_validROI.func.gii``
    sibling (typically the medial wall) are zeroed in the returned array so
    they don't contaminate downstream barycentric resamplings or per-vertex
    statistics. Shared by the fsaverage loaders of the HCP studies.
    """
    desc = _REG_TO_DESC[registration]
    base = _fsaverage_dir(path, subject, run_name)
    hemispheres = []
    for hemi in ("L", "R"):
        gii: tp.Any = nibabel.load(
            base / f"{run_name}_space-fsaverage_desc-{desc}_hemi-{hemi}.func.gii",
            mmap=True,
        )
        data = np.column_stack([da.data for da in gii.darrays])
        roi_path = (
            base / f"{run_name}_space-fsaverage_desc-{desc}_hemi-{hemi}_validROI.func.gii"
        )
        if roi_path.exists():
            roi: tp.Any = nibabel.load(roi_path)
            mask = roi.darrays[0].data.astype(bool)
            data[~mask] = 0.0
        hemispheres.append(data)
    return nibabel.Nifti2Image(np.concatenate(hemispheres, axis=0), np.eye(4))


@functools.lru_cache(maxsize=8)
def _load_behavioral_csv(study_path: Path) -> "pd.DataFrame | None":
    """Load the HCP phenotypic CSV, indexed by subject ID.
    Looks for ``{study_path}/metadata/HCP_YA_subjects*.csv``. Returns
    ``None`` if no file is present.
    """
    candidates = sorted((study_path / "metadata").glob("HCP_YA_subjects*.csv"))
    if not candidates:
        logger.info(
            "No HCP demographics CSV found under %s/metadata/. "
            "Export 'All non-restricted columns' from BALSA "
            "(https://balsa.wustl.edu/) and drop the file in metadata/.",
            study_path,
        )
        return None
    df = pd.read_csv(candidates[-1], dtype={"Subject": str})
    duplicates = df["Subject"][df["Subject"].duplicated()].unique()
    if len(duplicates):
        raise ValueError(
            f"Duplicate Subject IDs in {candidates[-1].name}: "
            f"{', '.join(duplicates)}. The BALSA export must have exactly one row "
            "per subject."
        )
    return df.set_index("Subject")


def _get_n_vols(fp: Path) -> int:
    """Return the number of timepoints in a CIFTI dtseries (header read only)."""
    import nibabel

    img = nibabel.load(str(fp), mmap=True)
    # CIFTI on-disk shape is (time, nodes); take the first axis.
    return int(img.shape[0])  # type: ignore[attr-defined]


CONFOUND_FILES: tuple[str, ...] = (
    "Movement_Regressors.txt",
    "Movement_Regressors_dt.txt",
)


# ---------------------------------------------------------------------------
# HCP — general base class (shared by the 3T and 7T studies)
# ---------------------------------------------------------------------------


class _BaseHCP(study.Study):
    """Shared base for ALL HCP 1200 Young Adult fMRI studies (3T + 7T).

    Carries the dataset-wide metadata (bibtex, url, license, requirements)
    and the shared infrastructure: BALSA phenotype loading
    (:func:`_load_behavioral_csv`, :func:`_get_phenotype`) and the fsaverage GIFTI loader
    (:func:`_load_fsaverage_gifti`) that applies the ``_validROI.func.gii``
    mask before concatenating hemispheres. :class:`_BaseHCP3T` is the
    intermediate 3T-specific base.
    """

    bibtex: tp.ClassVar[str] = """
    @article{van2012human,
        title={The WU-Minn human connectome project: an overview},
        author={Van Essen, David C and Smith, Stephen M and Barch, Deanna M
                and Behrens, Timothy EJ and Yacoub, Essa and Ugurbil, Kamil
                and WU-Minn HCP Consortium},
        journal={NeuroImage},
        volume={80},
        pages={62--79},
        year={2013},
        publisher={Elsevier},
        doi={10.1016/j.neuroimage.2013.05.041},
        url={https://pmc.ncbi.nlm.nih.gov/articles/PMC3724347/}
    }
    """
    url: tp.ClassVar[str] = "https://www.humanconnectome.org/study/hcp-young-adult"
    licence: tp.ClassVar[str] = "WU-Minn HCP Open Access Data Use Terms"
    # 20 groups of unrelated participants (each family in one group; 1,098 participants),
    # built from HCP's restricted family IDs with a grouped split (MIT license, pinned
    # commit); saved in the study's metadata folder
    FAMILY_GROUPS_URL: tp.ClassVar[str] = (
        "https://raw.githubusercontent.com/MedARC-AI/Brainmarks/"
        "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d/datasets/HCP-YA/metadata/"
    )
    FAMILY_GROUPS: tp.ClassVar[str] = "hcpya_subject_batch_splits.json"

    @classmethod
    @functools.cache
    def _read_family_groups(cls, path: Path) -> dict[str, int]:
        """Family group (0-19) of each participant in the groups file."""
        filepath = path / "metadata" / cls.FAMILY_GROUPS
        if not filepath.exists():
            response = requests.get(cls.FAMILY_GROUPS_URL + cls.FAMILY_GROUPS, timeout=60)
            response.raise_for_status()
            filepath.parent.mkdir(parents=True, exist_ok=True)
            tmp = filepath.with_name(f"{filepath.name}.{os.getpid()}.tmp")  # atomic
            tmp.write_bytes(response.content)
            tmp.replace(filepath)
        with filepath.open(encoding="utf8") as f:
            groups = json.load(f)
        return {
            sub: int(name.split("-")[-1]) for name, subs in groups.items() for sub in subs
        }

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: fsaverage derivatives regenerated (new registration); the version is part
        # of the fsaverage loader key, so a bump also renews the extracted features
        # v2: PMAT24_A_CR, Flanker_Unadj and family_group added to the phenotype columns
        # (PSQI_Score was added later without a bump, to keep the HCP features: caches built
        # before it lack the column; the same for the optional MNI152NLin6Asym volume rows
        # and the movie study's phenotype columns)
        self.version = "v2"

    def _get_phenotype(self, subject: str) -> dict[str, tp.Any]:
        """Return a dict of available BALSA phenotype columns for *subject*.

        Returns an empty dict (silently) when the CSV is missing entirely —
        that case is already surfaced by :func:`_load_behavioral_csv` and the
        post-download warning in :meth:`_download`, so we don't double-log it
        per timeline. The subject-missing case logs at ``DEBUG`` so individual
        gaps are discoverable without flooding the default logger.
        """
        pheno: dict[str, tp.Any] = {}
        group = self._read_family_groups(self.path).get(subject)
        if group is not None:  # participants added after the groups were built have none
            pheno["family_group"] = group
        df = _load_behavioral_csv(self.path)
        if df is None:
            return pheno
        if subject not in df.index:
            logger.debug("No BALSA phenotype row for subject %s", subject)
            return pheno
        return pheno | {c: df.loc[subject, c] for c in PHENO_COLS if c in df.columns}


class _BaseHCP3T(_BaseHCP):
    """Shared intermediate base for the HCP 1200 3T studies (rest and task fMRI).

    Both subclasses emit one Fmri row per ``(space, registration)``
    combo that exists on disk:

    - ``space="CIFTI"``: HCP grayordinate ``.dtseries.nii`` (msmsulc + msmall).
      For Rest, the ICA-FIX denoised (``hp2000_clean``) variant is loaded;
      for Task, the minimally preprocessed Atlas variant is loaded (no
      ICA-FIX exists for HCP task data).
    - ``space="fsaverage"``: optional BIDS-derivative GIFTI on the fsaverage
      surface, resampled from the CIFTI (not part of the HCP release).
      Loaded only if the derivative is present on disk.
    - ``space="MNI152NLin6Asym"``: optional HCP ``MNINonLinear`` volume
      (FSL's MNI152 template at 2 mm, ``spec={"res": "2"}``), the same frames
      as the CIFTI. Loaded only if it was downloaded (``volumes=True``).

    The registration variant is carried in ``Fmri.spec={"registration":
    "msmsulc" | "msmall"}`` — the canonical upstream variant marker.
    ``standardize_events`` auto-encodes it into the ``spec`` DataFrame
    column as the string ``"registration=msmsulc"`` / ``"registration=msmall"``
    for downstream filtering.

    Subclasses set the ``_PREPROC`` and ``_USES_ICAFIX`` class variables.
    """

    tr_fmri_s: tp.ClassVar[float] = _TR_3T

    # Subclasses override:
    _PREPROC: tp.ClassVar[str] = "hcp"
    _USES_ICAFIX: tp.ClassVar[bool] = True
    _DOWNLOAD_EVS: tp.ClassVar[bool] = False
    _CIFTI_SUFFIXES: tp.ClassVar[tuple[str, ...]] = ()
    _VOLUME_SUFFIX: tp.ClassVar[str] = ""

    def _run_ids(self) -> tp.Sequence[str]:
        raise NotImplementedError

    def _download(self, overwrite: bool = False, **kwargs: tp.Any) -> None:
        # open-source release: no automated download of data behind a data use agreement
        raise RuntimeError(self._manual_download_message())

    def _manual_download_message(self) -> str:
        """Steps to get the HCP files by hand, and the layout ``iter_timelines`` reads."""
        run_dir = f"{self.path}/fmri/<subject>/MNINonLinear/Results/<run>"
        files = [f"<run>{suffix}" for suffix in self._CIFTI_SUFFIXES]
        files += list(CONFOUND_FILES) + (["EVs/*.txt"] if self._DOWNLOAD_EVS else [])
        lines = [
            f"{type(self).__name__} does not download HCP data automatically.",
            "1. Create a ConnectomeDB account (https://db.humanconnectome.org) and "
            "accept the WU-Minn HCP Open Access Data Use Terms.",
            "2. Download the HCP 1200 Subjects Release files yourself (ConnectomeDB, or "
            f"HCP's {S3_PREFIX} S3 bucket with the AWS keys ConnectomeDB gives you), "
            "keeping HCP's own relative paths, so that each run reads:",
            *(f"   {run_dir}/{name}" for name in files),
        ]
        if self._VOLUME_SUFFIX:
            lines.append(
                f"   {run_dir}/<run>{self._VOLUME_SUFFIX}  (optional MNI volume)"
            )
        lines += [
            f"   <subject>: 6-digit HCP ID; <run>: {', '.join(self._run_ids())}",
            "3. Optional: export 'All non-restricted columns' from BALSA "
            f"(https://balsa.wustl.edu/) to {self.path}/metadata/HCP_YA_subjects_<date>.csv",
        ]
        return "\n".join(lines)

    def _has_bold(self, subject: str, run: str) -> bool:
        return any(
            _resolve_cifti_filepath(
                self.path, subject, run, reg, ica_fix=self._USES_ICAFIX
            )
            is not None
            for reg in _HCP_REGISTRATIONS
        )

    def _fmri_rows(self, timeline: dict[str, tp.Any]) -> list[dict[str, tp.Any]]:
        """Emit one Fmri row per (space, registration) combo gated by file existence.

        Up to 4 rows per timeline: ``{CIFTI, fsaverage} × {msmsulc, msmall}``.
        Duration is computed once from the first available CIFTI header
        (CIFTI and fsaverage GIFTI derivatives share the same time axis).
        """
        subject = timeline["subject"]
        run = timeline["run"]

        # n_vols is identical across all variants of a run; read it once
        # from any available CIFTI header (cheap, mmap'd).
        n_vols: int | None = None
        for reg in _HCP_REGISTRATIONS:
            cifti = _resolve_cifti_filepath(
                self.path, subject, run, reg, ica_fix=self._USES_ICAFIX
            )
            if cifti is not None:
                n_vols = _get_n_vols(cifti)
                break
        if n_vols is None:
            # No CIFTI exists; gated by _has_bold so shouldn't happen.
            return []
        duration = n_vols * self.tr_fmri_s
        frequency = 1.0 / self.tr_fmri_s

        rows: list[dict[str, tp.Any]] = []
        for reg in _HCP_REGISTRATIONS:
            cifti = _resolve_cifti_filepath(
                self.path, subject, run, reg, ica_fix=self._USES_ICAFIX
            )
            if cifti is not None:
                rows.append(self._make_cifti_row(cifti, reg, duration, frequency))
            if _resolve_fsaverage_filepath(self.path, subject, run, reg) is not None:
                rows.append(self._make_fsaverage_row(timeline, reg, duration, frequency))
        volume = _hcp_run_dir(self.path, subject, run) / f"{run}{self._VOLUME_SUFFIX}"
        if self._VOLUME_SUFFIX and volume.exists():
            rows.append(
                {
                    "type": "Fmri",
                    "filepath": str(volume),
                    "space": "MNI152NLin6Asym",
                    "preproc": self._PREPROC,
                    "spec": {"res": "2"},
                    "start": 0.0,
                    "duration": duration,
                    "frequency": frequency,
                }
            )
        return rows

    def _make_cifti_row(
        self,
        fp: Path,
        registration: str,
        duration: float,
        frequency: float,
    ) -> dict[str, tp.Any]:
        return {
            "type": "Fmri",
            "filepath": str(fp),
            "space": "CIFTI",
            "preproc": self._PREPROC,
            "spec": {"registration": registration},
            "start": 0.0,
            "duration": duration,
            "frequency": frequency,
        }

    def _make_fsaverage_row(
        self,
        timeline: dict[str, tp.Any],
        registration: str,
        duration: float,
        frequency: float,
    ) -> dict[str, tp.Any]:
        return {
            "type": "Fmri",
            "filepath": study.SpecialLoader(
                method=self._load_raw_fsaverage,
                timeline=timeline,
                registration=registration,
                study_version=self.version,
            ).to_json(),
            "space": "fsaverage",
            "preproc": self._PREPROC,
            "spec": {"registration": registration},
            "start": 0.0,
            "duration": duration,
            "frequency": frequency,
        }

    def _load_raw_fsaverage(
        self,
        timeline: dict[str, tp.Any],
        registration: tp.Literal["msmsulc", "msmall"] = "msmall",
        study_version: str = "",  # loader key only
    ) -> nibabel.Nifti2Image:
        return _load_fsaverage_gifti(
            self.path,
            timeline["subject"],
            timeline["run"],
            registration,
        )

    def _fmri_motion_filepath(self, timeline: dict[str, tp.Any]) -> Path:
        run_dir = _hcp_run_dir(self.path, timeline["subject"], timeline["run"])
        return run_dir / "Movement_Regressors.txt"


# ---------------------------------------------------------------------------
# 3T HCP — resting-state fMRI
# ---------------------------------------------------------------------------


class VanEssen2012HumanRest(_BaseHCP3T):
    """HCP 1200: 3T resting-state fMRI.

    Each participant completed 4 ~14.4-minute resting-state runs across 2
    sessions with alternating phase encoding (LR/RL). The unified study
    loads the ICA-FIX-denoised grayordinate CIFTI for both MSMSulc and
    MSMAll registrations, plus matching fsaverage GIFTI derivatives if
    they are on disk (resampled from the CIFTI; HCP does not release them).

    Per-timeline event rows:

    - 2 ``Fmri`` rows in CIFTI grayordinates (msmsulc + msmall, ICA-FIX)
    - 2 ``Fmri`` rows in fsaverage surface (msmsulc + msmall) — optional
    - 1 ``Fmri`` row in the MNI152NLin6Asym 2 mm volume (ICA-FIX) — optional

    Each Fmri row carries the BALSA phenotype columns of ``PHENO_COLS`` (21 columns:
    demographics + NIH Toolbox + emotion + NEO-FFI + PSQI).

    Experimental design:

    - 3T fMRI, TR = 0.72s, Siemens Skyra, 1200 timepoints per run
    - 4 runs: ``REST1_LR``, ``REST1_RL``, ``REST2_LR``, ``REST2_RL``
    - Paradigm: eyes-open fixation on a projected crosshair

    Download:

    - Manual: accept the WU-Minn HCP Open Access Data Use Terms on ConnectomeDB and
      download the files yourself; ``download()`` raises an error that lists the
      files and the folder layout under ``{path}/fmri/``
    - Phenotypic CSV must be downloaded manually from BALSA and placed in
      ``{path}/metadata/HCP_YA_subjects_<timestamp>.csv``
    """

    aliases: tp.ClassVar[tuple[str, ...]] = (
        "Human Connectome Project (Rest)",
        "HCP Rest",
    )
    description: tp.ClassVar[str] = (
        "3T resting-state fMRI from the HCP 1200 Subjects Release "
        "(4 runs per participant, TR=0.72s). Loads ICA-FIX-denoised "
        "CIFTI for MSMSulc + MSMAll registrations and optional "
        "fsaverage GIFTI derivatives for each."
    )

    _PREPROC: tp.ClassVar[str] = "hcp-icafix"
    _USES_ICAFIX: tp.ClassVar[bool] = True
    _CIFTI_SUFFIXES: tp.ClassVar[tuple[str, ...]] = (
        "_Atlas_hp2000_clean.dtseries.nii",
        "_Atlas_MSMAll_hp2000_clean.dtseries.nii",
    )
    _VOLUME_SUFFIX: tp.ClassVar[str] = "_hp2000_clean.nii.gz"
    n_runs: tp.ClassVar[int] = 4

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=4233,
        num_subjects=1096,
        num_events_in_query=5,  # 2 CIFTI, 2 fsaverage and 1 MNI152NLin6Asym rows
        event_types_in_query={"Fmri"},
        data_shape=(91282, 1200),
        frequency=1.0 / _TR_3T,
        fmri_spaces=("CIFTI", "fsaverage", "MNI152NLin6Asym"),
    )

    def _run_ids(self) -> tp.Sequence[str]:
        return _REST_RUNS

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for subject in _iter_subjects(self.path):
            for run in _REST_RUNS:
                if self._has_bold(subject, run):
                    yield {"subject": subject, "run": run, "task": "rest"}

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        rows = self._fmri_rows(timeline)
        pheno = self._get_phenotype(timeline["subject"])
        if pheno:
            for row in rows:
                row.update(pheno)
        return pd.DataFrame(rows)
