# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""LAION-fMRI: measured image events and separate BOLD derivative events."""

import json
import typing as tp
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from neuralset.events import study

_SUBJECTS = ("sub-01", "sub-03", "sub-05", "sub-06", "sub-07")
_SESSIONS = tuple(f"ses-{i:02d}" for i in range(1, 31))
_RUNS = tuple(f"{i:02d}" for i in range(1, 13))


def _prefix(subject: str, session: str) -> str:
    return f"{subject}_{session}_task-images"


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing LAION-fMRI asset: {path}")
    return path


def _json(path: Path) -> dict[str, tp.Any]:
    return json.loads(_require(path).read_text("utf8"))


def _volume(path: Path, mask: Path) -> tp.Any:
    image = nib.load(_require(path))
    if not isinstance(image, nib.Nifti1Image) or image.ndim != 4:
        raise ValueError(f"Expected four-dimensional NIfTI: {path}")
    reference: tp.Any = nib.load(_require(mask))
    if image.shape[:3] != reference.shape or not np.allclose(
        image.affine, reference.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f"Native recording and mask grid differ: {path}")
    return image


def _tedana(path: Path, mask: Path) -> dict[str, tp.Any]:
    tr = float(_json(path.with_suffix("").with_suffix(".json"))["RepetitionTime"])
    return dict(
        type="Fmri",
        start=0,
        duration=_volume(path, mask).shape[-1] * tr,
        frequency=1 / tr,
        filepath=str(path),
        mask_filepath=str(mask),
        space="T1w",
        preproc="tedana",
        derivatives_folder="download/derivatives/tedana",
    )


def _prepare_images(root: Path, names: tp.Iterable[str] | None = None) -> None:
    """Source image-name mapping and displayed RGB, including RGBA over grey."""
    from laion_fmri.stimuli import (  # type: ignore[import-not-found, import-untyped]
        load_stimuli,
    )
    from PIL import Image

    dest = root / "prepare" / "stimuli"
    dest.mkdir(parents=True, exist_ok=True)
    with load_stimuli(data_dir=root / "download") as stimuli:
        for name in stimuli.metadata.image_name if names is None else names:
            if Path(name).name != name:
                raise ValueError(f"Invalid stimulus label: {name!r}")
            path = dest / f"{name}.png"
            if path.is_file():
                with Image.open(path) as cached:
                    cached.verify()
                continue
            tmp = path.with_suffix(".part")
            stimuli.images.get(name, as_displayed=True).save(tmp, format="PNG")
            tmp.replace(path)


class _Zerbe2026LaionBase(study.Study):
    """LAION-fMRI: natural-image recognition with measured events and BOLD.

    Experimental Design:
        - 5 participants, 30 main image sessions, 12 acquisition runs per session
        - 7T acquisition TR=1.9 s; released tedana resampled to TR=1 s
        - Old/new recognition with interleaved blanks and measured image duration

    Notes:
        - Image duration is stim_duration; the source duration includes the ISI.
        - Original images require the source DUA; no automatic consent.
        - One Fmri event per product: released native-T1w tedana and locally
          prepared fMRIPrep surfaces (not a LAION release). Select by preproc,
          space and derivatives_folder.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @misc{zerbe2026laion,
        title={LAION-fMRI: A densely sampled 7T-fMRI dataset providing broad coverage of natural image diversity},
        author={Zerbe, Josefine and Roth, Johannes and Mell, Maggie Mae and Herholz, Peer and Knapen, Tomas and Hebart, Martin N.},
        year={2026},
        note={VSS 2026, Talk 25.11},
        url={https://www.visionsciences.org/talk-sessions?id=642}
    }
    """
    url: tp.ClassVar[str] = "https://laion-fmri.hebartlab.com/"
    licence: tp.ClassVar[str] = "Custom"
    description: tp.ClassVar[str] = (
        "7T fMRI responses to natural images with measured timing and distinct BOLD derivative events."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("laion-fmri>=0.2.0", "pillow")

    def _download(self, overwrite: bool = False) -> None:
        """Direct official-client calls with an explicit destination, never global config.

        Imaging is public; original-image access remains the client's user DUA flow.
        This downloads the full main release, not a smoke-sized subset.
        """
        from laion_fmri._laion_fmri_fetch import (  # type: ignore[import-not-found, import-untyped]
            fetch_laion_fmri,
            fetch_laion_fmri_raw,
        )
        from laion_fmri._s3_engine import (  # type: ignore[import-not-found, import-untyped]
            sync_prefix,
        )
        from laion_fmri.download import (  # type: ignore[import-not-found, import-untyped]
            download_stimuli,
        )

        if overwrite:
            raise NotImplementedError(
                "The source client refreshes by size, not forced overwrite."
            )
        data = self.path / "download"
        data.mkdir(parents=True, exist_ok=True)
        for sub in _SUBJECTS:
            fetch_laion_fmri(
                data_dir=data,
                subject=sub,
                ses=list(_SESSIONS),
                task="images",
                desc=["SingletrialBetas", "GLMsingle"],
                suffix=["statmap", "trials", "summary"],
                include_anatomical=True,
            )
            fetch_laion_fmri_raw(
                data_dir=data,
                subject=sub,
                ses=list(_SESSIONS),
                task="images",
                suffix="events",
                extension="tsv",
            )
            self._mask_path(sub)
            for ses in _SESSIONS:
                func = data / "derivatives/glmsingle-tedana" / sub / ses / "func"
                for suffix in (
                    "desc-SingletrialBetas_trials.tsv",
                    "desc-GLMsingle_summary.json",
                    "space-T1w_stat-effect_desc-SingletrialBetas_statmap.nii.gz",
                    "space-T1w_stat-effect_desc-SingletrialBetas_statmap.json",
                ):
                    _require(func / f"{_prefix(sub, ses)}_{suffix}")
                # laion-fmri 0.2.0 fetch skips tedana
                sync_prefix("laion-fmri", f"derivatives/tedana/{sub}/{ses}/", data)
                for run in _RUNS:
                    stem = f"{_prefix(sub, ses)}_run-{run}"
                    func = data / "derivatives/tedana" / sub / ses / "func"
                    for extension in ("nii.gz", "json"):
                        _require(func / f"{stem}_space-T1w_desc-optcom_bold.{extension}")
                    _require(data / sub / ses / "func" / f"{stem}_events.tsv")
        download_stimuli(data_dir=data)
        _prepare_images(self.path)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for sub in _SUBJECTS:
            for ses in _SESSIONS:
                for run in _RUNS:
                    yield dict(subject=sub, session=ses, run=run, task="images")

    def _func(self, product: str, tl: dict[str, tp.Any]) -> Path:
        return (
            self.path
            / "download/derivatives"
            / product
            / tl["subject"]
            / tl["session"]
            / "func"
        )

    def _mask_path(self, subject: str) -> Path:
        return _require(
            self.path
            / "download/derivatives/anatomical"
            / subject
            / "ses-PrismaAnat/anat"
            / f"{subject}_ses-PrismaAnat_space-T1w_res-1pt8_desc-brain_mask.nii.gz"
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        sub, ses, run = (str(timeline[k]) for k in ("subject", "session", "run"))
        stem = _prefix(sub, ses)
        path = _require(
            self.path / "download" / sub / ses / "func" / f"{stem}_run-{run}_events.tsv"
        )
        events = pd.read_csv(path, sep="\t")
        if events.empty or not events.onset.is_monotonic_increasing:
            raise ValueError(f"Empty or unordered measured events: {path}")
        rows: list[dict[str, tp.Any]] = []
        for row in tp.cast(list[dict[str, tp.Any]], events.to_dict("records")):
            onset, duration = float(row.pop("onset")), float(row.pop("duration"))
            if not np.isfinite([onset, duration]).all() or onset < 0 or duration <= 0:
                raise ValueError(f"Invalid measured timing: {path}")
            if row["trial_type"] == "blank":
                rows.append(
                    dict(
                        type="Stimulus",
                        start=onset,
                        duration=duration,
                        code=0,
                        description="blank",
                        modality="visual",
                        **row,
                    )
                )
            else:
                image_duration = float(row["stim_duration"])
                if not np.isfinite(image_duration) or not 0 < image_duration <= duration:
                    raise ValueError(f"Invalid image duration: {path}")
                image_path = _require(
                    self.path / "prepare/stimuli" / f"{row['stim_name']}.png"
                )
                rows.append(
                    dict(
                        type="Image",
                        start=onset,
                        duration=image_duration,
                        filepath=str(image_path),
                        caption=str(row["stim_name"]),
                        trial_duration=duration,
                        **row,
                    )
                )

        return pd.DataFrame(rows)


class Zerbe2026Laion(_Zerbe2026LaionBase):
    """Continuous BOLD: released tedana (T1w) and local fMRIPrep surfaces.

    fMRIPrep outputs (``fmriprep/preprocessing_scripts/preprocess_zerbe2026laion.py``,
    fsaverage6 and fsLR 91k CIFTI at TR=1.9 s) are discovered under ``derivatives/``
    and take the duration of the run's tedana series.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("LAION-fMRI",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1800,
        num_subjects=5,
        num_events_in_query=97,
        event_types_in_query={"Fmri", "Image", "Stimulus"},
        data_shape=(143, 143, 143, 304),
        frequency=1,
        fmri_spaces={"T1w", "fsaverage6", "fsLR"},
    )

    def _tedana(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        sub, ses, run = (str(timeline[k]) for k in ("subject", "session", "run"))
        name = f"{_prefix(sub, ses)}_run-{run}_space-T1w_desc-optcom_bold.nii.gz"
        return _tedana(self._func("tedana", timeline) / name, self._mask_path(sub))

    def _fmri_run(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
        return dict(
            entities=dict(
                subject=str(timeline["subject"]).removeprefix("sub-"),
                session=str(timeline["session"]).removeprefix("ses-"),
                task="images",
                run=str(timeline["run"]),
            ),
            start=0,
            frequency=1 / 1.9,
            duration=self._tedana(timeline)["duration"],
        )

    def _add_fmri_derivatives(
        self, timeline: dict[str, tp.Any], events: pd.DataFrame
    ) -> pd.DataFrame:
        events = super()._add_fmri_derivatives(timeline, events)
        return pd.concat(
            [pd.DataFrame([self._tedana(timeline)]), events], ignore_index=True
        )


class Zerbe2026LaionBetas(_Zerbe2026LaionBase):
    """GLMsingle TYPED trial amplitudes, not continuous BOLD.

    Run-local beta_index and cumulative run counts select session volumes, checked
    against measured image identity. frequency=duration=1 is one storage bin, not
    scanner TR. Use offset=0 and cleaning=None; do not HRF-shift, detrend, interpolate
    or impute fitted amplitudes. Source units describe regularized GLMsingle weights.
    """

    description: tp.ClassVar[str] = (
        "7T fMRI GLMsingle TYPED trial amplitudes with verified trial-to-volume mapping."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=1800,
        num_subjects=5,
        num_events_in_query=181,
        event_types_in_query={"Fmri", "Image", "Stimulus"},
        data_shape=(143, 143, 143, 1),
        frequency=1,
        fmri_spaces={"T1w"},
    )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        stimuli = super()._load_timeline_events(timeline)
        rows = tp.cast(list[dict[str, tp.Any]], stimuli.to_dict("records"))
        sub, ses, run = (str(timeline[k]) for k in ("subject", "session", "run"))
        stem = _prefix(sub, ses)
        mask = self._mask_path(sub)
        # GLMsingle beta_index restarts per run
        func = self._func("glmsingle-tedana", timeline)
        trials = pd.read_csv(
            _require(func / f"{stem}_desc-SingletrialBetas_trials.tsv"),
            sep="\t",
            dtype={"run": str},
        )
        summary = _json(func / f"{stem}_desc-GLMsingle_summary.json")
        order = [uri.split("_run-")[1].split("_")[0] for uri in summary["EventFiles"]]
        counts = summary["TrialsPerRun"]
        if (
            len(order) != len(counts)
            or len(set(order)) != len(order)
            or run not in order
            or not (trials.session == ses).all()
            or trials.run.drop_duplicates().tolist() != order
        ):
            raise ValueError("Invalid GLMsingle run manifest")
        for recorded_run, count in zip(order, counts, strict=True):
            if count <= 0 or trials[
                trials.run == recorded_run
            ].beta_index.tolist() != list(range(count)):
                raise ValueError("Invalid run-local GLMsingle beta indices")
        images = [r for r in rows if r["type"] == "Image"]
        selected = trials[trials.run == run]
        if selected.label.tolist() != [r["stim_name"] for r in images]:
            raise ValueError(
                "GLMsingle trial indices/labels do not match measured images"
            )
        path = func / f"{stem}_space-T1w_stat-effect_desc-SingletrialBetas_statmap.nii.gz"
        if _volume(path, mask).shape[-1] != sum(counts) or len(trials) != sum(counts):
            raise ValueError("GLMsingle response shape/grid does not match its manifest")
        first = sum(counts[: order.index(run)])
        units = _json(path.with_suffix("").with_suffix(".json"))["Units"]
        for index, image in enumerate(images):
            volume = first + index
            image.update(beta_index=index, beta_volume_index=volume)
            rows.append(
                dict(
                    type="Fmri",
                    subject=sub,
                    start=image["start"],
                    offset=volume,
                    duration=1,
                    frequency=1,
                    filepath=str(path),
                    mask_filepath=str(mask),
                    space="T1w",
                    preproc="glmsingle",
                    response_axis="trial",
                    response_units=units,
                    beta_index=index,
                    beta_volume_index=volume,
                    stim_name=image["stim_name"],
                    sample_duration_semantics="one storage bin",
                )
            )
        return pd.DataFrame(rows)
