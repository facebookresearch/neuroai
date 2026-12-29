# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import nibabel
import numpy as np
import pandas as pd

from neuralset.events import fmri_derivatives, study

RUN = "sub-01_ses-01_task-x_run-1"


def _tree(
    folder: Path, func_dir: str, names: list[str], kind: str = "derivative"
) -> None:
    folder.mkdir(parents=True)
    (folder / "dataset_description.json").write_text(
        json.dumps({"DatasetType": kind}), encoding="utf8"
    )
    func = folder / func_dir
    func.mkdir(parents=True)
    for name in names:
        (func / f"{RUN}_{name}").touch()


def test_confounds_filepath() -> None:
    bold = "sub-01_task-a_echo-2_space-MNIPediatricAsym_cohort-1_desc-preproc_bold.nii.gz"
    expected = Path("sub-01_task-a_desc-confounds_timeseries.tsv")
    assert fmri_derivatives.confounds_filepath(bold) == expected


def test_discovery(tmp_path: Path) -> None:
    volume = "space-T1w_desc-preproc_bold.nii.gz"
    surface = [
        "hemi-L_space-fsaverage_bold.func.gii",
        "hemi-R_space-fsaverage_bold.func.gii",
    ]
    _tree(tmp_path / "download/raw", "sub-01/ses-01/func", ["bold.nii.gz"], kind="raw")
    _tree(tmp_path / "download/fmriprep", "sub-01/ses-01/func", [volume, *surface])
    # kept: no folder excluded by name, a failed run with outputs is a tree too
    _tree(tmp_path / "download/fmriprep-failed-1", "sub-01/ses-01/func", [volume])
    # ignored: only download/ and derivatives/ are scanned
    _tree(tmp_path / "fmriprep", "sub-01/ses-01/func", [volume])
    # ignored: workflow folders are not subject folders
    _tree(tmp_path / "derivatives/work", "sub-01_wf/ses-01/func", [volume])
    deepprep = tmp_path / "derivatives/deepprep"
    _tree(
        deepprep,
        "sub-01/BOLD/sub-01/ses-01/func",
        [volume, "space-T1w_desc-brain_mask.nii.gz"],
    )
    # kept: a symlinked view of a tree is a tree of its own
    (deepprep / "bids").mkdir()
    (deepprep / "bids/sub-01").symlink_to("../sub-01/BOLD/sub-01")

    trees = fmri_derivatives.find_derivatives(tmp_path)
    assert [(t.folder, t.preproc, t.func_dir) for t in trees] == [
        (
            "derivatives/deepprep",
            "deepprep",
            "sub-{subject}/BOLD/sub-{subject}/ses-{session}/func",
        ),
        ("derivatives/deepprep/bids", "deepprep", "sub-{subject}/ses-{session}/func"),
        ("download/fmriprep", "fmriprep", "sub-{subject}/ses-{session}/func"),
        ("download/fmriprep-failed-1", "fmriprep", "sub-{subject}/ses-{session}/func"),
    ]


def test_augment_events(tmp_path: Path) -> None:
    _tree(
        tmp_path / "download/fmriprep",
        "sub-01/ses-01/func",
        ["space-T1w_desc-preproc_bold.nii.gz", "space-T1w_desc-brain_mask.nii.gz"],
    )
    raw = tmp_path / f"download/raw/sub-01/ses-01/func/{RUN}_bold.nii.gz"
    raw.parent.mkdir(parents=True)
    nibabel.save(nibabel.Nifti1Image(np.zeros((2, 2, 2, 5), "float32"), np.eye(4)), raw)
    events = pd.DataFrame(
        [
            dict(type="Fmri", start=0.0, filepath=str(raw), frequency=0.5, split="test"),
            dict(type="Word", start=1.0, text="hello"),
        ]
    )
    trees = fmri_derivatives.find_derivatives(tmp_path)
    out = fmri_derivatives.augment_events(events, trees)
    added = out.iloc[len(events) :]
    columns = ["space", "preproc", "derivatives_folder", "split", "frequency", "duration"]
    assert added[columns].to_dict("records") == [
        dict(
            space="T1w",
            preproc="fmriprep",
            derivatives_folder="download/fmriprep",
            split="test",
            frequency=0.5,
            duration=10.0,
        )
    ]
    assert added.mask_filepath.iloc[0].endswith(f"{RUN}_space-T1w_desc-brain_mask.nii.gz")
    derived = added.reset_index(drop=True)
    msg = "events without a raw BOLD event must be returned unchanged"
    assert fmri_derivatives.augment_events(derived, trees) is derived, msg
    msg = "events already including a derivative must be returned unchanged"
    assert fmri_derivatives.augment_events(out, trees) is out, msg


def test_study_without_raw_bold_declares_its_run(tmp_path: Path) -> None:
    func = tmp_path / "derivatives/fmriprep/sub-01/ses-01/func"
    func.mkdir(parents=True)
    volume = func / f"{RUN}_space-T1w_desc-preproc_bold.nii.gz"
    nibabel.save(
        nibabel.Nifti1Image(np.zeros((2, 2, 2, 4), "float32"), np.eye(4)), volume
    )
    (func / f"{RUN}_space-T1w_desc-preproc_bold.json").touch()
    (func / "sub-01_ses-01_task-x_run-2_space-T1w_desc-preproc_bold.nii.gz").touch()
    # another tree pads the run number: run-01 is run-1
    padded = tmp_path / "derivatives/fsaverage/sub-01/ses-01/func"
    padded.mkdir(parents=True)
    for hemi in ("L", "R"):
        (
            padded
            / f"sub-01_ses-01_task-x_run-01_hemi-{hemi}_space-fsaverage_bold.func.gii"
        ).touch()

    class _DerivativesOnly(study.Study):
        def _fmri_run(self, timeline: dict[str, tp.Any]) -> dict[str, tp.Any]:
            # no session: an entity not given matches any value
            entities = {k: timeline[k] for k in ("subject", "task", "run")}
            return {"entities": entities, "start": 0.0, "frequency": 0.5}

    inst = object.__new__(_DerivativesOnly)
    object.__setattr__(inst, "path", tmp_path)
    timeline = {"subject": "01", "task": "x", "run": 1}
    events = pd.DataFrame([dict(type="Word", start=1.0, text="hello")])
    out = inst._add_fmri_derivatives(timeline, events)
    fmri = out[out.type == "Fmri"]
    assert fmri[["space", "derivatives_folder", "duration"]].to_dict("records") == [
        dict(space="T1w", derivatives_folder="derivatives/fmriprep", duration=8.0),
        dict(space="fsaverage", derivatives_folder="derivatives/fsaverage", duration=8.0),
    ]
    assert fmri.filepath.iloc[0] == str(volume)
