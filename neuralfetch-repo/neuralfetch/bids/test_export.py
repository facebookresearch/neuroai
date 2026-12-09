# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from neuralfetch import bids
from neuralset.events import etypes, study

from . import export


def _make_fake_raw(device: str = "Eeg") -> mne.io.RawArray:
    ch_type = "eeg" if device in ("Eeg", "Ieeg") else "mag" if device == "Meg" else "eeg"
    info = mne.create_info(["CH 001"], sfreq=250.0, ch_types=ch_type)
    return mne.io.RawArray(np.zeros((1, 250)), info, verbose=False)


def _make_fake_events(
    fif_path: Path,
    device: str = "Eeg",
    subject: str = "01",
    task: str = "auditory",
) -> pd.DataFrame:
    # built from an event, so its fields are what Eeg.from_dict expects
    device_cls = getattr(etypes, device)
    device_event = device_cls(
        start=0.0,
        duration=1.0,
        timeline="tl_0",
        subject=subject,
        filepath=str(fif_path),
        frequency=250.0,
    )
    device_row = {**device_event.to_dict(), "session": None, "task": task, "run": None}

    return pd.DataFrame(
        [
            device_row,
            {
                "type": "Stimulus",
                "start": 0.1,
                "duration": 0.5,
                "timeline": "tl_0",
                "subject": subject,
                "filepath": None,
                "frequency": 250.0,
                "session": None,
                "task": task,
                "run": None,
                "description": "left_audio",
            },
        ]
    )


def _make_study(
    events: pd.DataFrame,
    path: Path = Path("."),
):
    _events = events

    class _FakeStudy(study.Study):
        # the real run() maps over timelines: "No timeline found" here
        def run(self, value: tp.Any = None) -> pd.DataFrame:
            return _events

        def iter_timelines(self) -> tp.Iterator[dict]:
            return iter([])

        def _load_timeline_events(self, timeline: dict) -> pd.DataFrame:
            return pd.DataFrame()

    return _FakeStudy(path=path)


def _run_study_to_bids(
    tmp_path: Path,
    device: str = "Eeg",
    task_param: str | None = "auditory",
    task_in_events: str = "auditory",
    subject: str = "01",
    overwrite: bool = False,
    anonymize: dict | None = None,
    extra_rows: list[dict] | None = None,
) -> Path:
    raw = _make_fake_raw(device)
    fif_path = tmp_path / "source_fake_raw.fif"
    raw.save(str(fif_path), overwrite=True, verbose=False)

    events = _make_fake_events(
        fif_path, device=device, subject=subject, task=task_in_events
    )
    if extra_rows:
        events = pd.concat([events, pd.DataFrame(extra_rows)], ignore_index=True)

    fake = _make_study(events, path=tmp_path)

    return export.study_to_bids(
        fake,
        tmp_path,
        device=device,
        task=task_param,
        overwrite=overwrite,
        anonymize=anonymize,
    )


def test_annotation_descriptions() -> None:
    df = pd.DataFrame(
        [
            {"type": "EyeState", "description": "open", "state": "open", "stage": "W"},
            {"type": "SleepStage", "description": None, "state": "closed", "stage": "N2"},
            {"type": "Artifact", "description": None, "state": None, "stage": "R"},
            {"type": "Stimulus"},
        ]
    )
    assert export._annotation_descriptions(df).tolist() == [
        "EyeState/open",
        "SleepStage/closed",
        "Artifact/R",
        "Stimulus",
    ], "description first, then state, then stage, else the type alone"


@pytest.mark.parametrize("device", ["Fmri", "Fnirs"])
def test_study_to_bids_invalid_device(tmp_path: Path, device: str) -> None:
    fake = _make_study(pd.DataFrame(), path=tmp_path)
    with pytest.raises(ValueError, match="not supported"):
        export.study_to_bids(fake, tmp_path, device=device, task="task")


def test_study_to_bids(tmp_path: Path) -> None:
    kwargs: dict[str, tp.Any] = dict(
        subject="StudyName/01",
        task_param="mytask",
        task_in_events="other",
        anonymize={"daysback": 200},
    )
    assert _run_study_to_bids(tmp_path, **kwargs) == tmp_path
    assert (tmp_path / "dataset_description.json").exists()
    assert (tmp_path / "sub-01").is_dir(), "the study prefix is stripped from the subject"
    assert list(tmp_path.rglob("*task-mytask*")), "the task parameter beats the column"
    with pytest.raises(Exception):
        _run_study_to_bids(tmp_path, **kwargs)  # without overwrite
    _run_study_to_bids(tmp_path, overwrite=True, **kwargs)


def test_study_to_bids_task_from_column(tmp_path: Path) -> None:
    _run_study_to_bids(tmp_path, task_param=None, task_in_events="columntask")
    assert list(tmp_path.rglob("*task-columntask*"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="[Tt]ask"):
        _run_study_to_bids(empty, task_param=None, task_in_events="")


def _stim_row(etype: str, filepath: Path, start: float) -> dict:
    return {
        "type": etype,
        "start": start,
        "duration": 0.2,
        "timeline": "tl_0",
        "subject": "01",
        "filepath": str(filepath),
        "frequency": 250.0,
        "session": None,
        "task": "auditory",
        "run": None,
    }


def _events_tsv(bids_root: Path) -> pd.DataFrame:
    (fname,) = bids_root.rglob("*_events.tsv")
    return pd.read_csv(fname, sep="\t")


def test_study_to_bids_stimuli(tmp_path: Path) -> None:
    stim = tmp_path / "stim"
    contents = {"a/img.png": b"a", "b/img.png": b"b", "tone.wav": b"RIFF"}
    rows = []
    for i, (rel, content) in enumerate(contents.items()):
        (stim / rel).parent.mkdir(parents=True, exist_ok=True)
        (stim / rel).write_bytes(content)
        etype = "Audio" if rel.endswith(".wav") else "Image"
        rows.append(_stim_row(etype, stim / rel, 0.2 + 0.3 * i))
    bids_root = tmp_path / "bids_out"
    bids_root.mkdir()
    _run_study_to_bids(bids_root, overwrite=True, extra_rows=rows)
    for rel, content in contents.items():
        copied = (bids_root / "stimuli" / rel).read_bytes()
        assert copied == content, f"{rel}: same basenames must be kept apart"
    stim_files = set(_events_tsv(bids_root)["stim_file"].dropna())
    assert set(contents) <= stim_files, "stim_file is relative to stimuli/"
    (stim / "a/img.png").write_bytes(b"new")
    _run_study_to_bids(bids_root, overwrite=True, extra_rows=rows)
    assert (bids_root / "stimuli/a/img.png").read_bytes() == b"new", "stale stimulus"


def test_study_to_bids_colliding_timelines_get_distinct_runs(tmp_path: Path) -> None:
    # timelines differing only in a non-BIDS field
    fif_path = tmp_path / "source_fake_raw.fif"
    _make_fake_raw().save(str(fif_path), overwrite=True, verbose=False)
    blocks = []
    for block in range(2):
        df = _make_fake_events(fif_path)
        df["timeline"] = f"tl_block{block}"
        df["block"] = block
        blocks.append(df)
    fake = _make_study(pd.concat(blocks, ignore_index=True), path=tmp_path)
    bids_root = tmp_path / "bids_out"
    export.study_to_bids(fake, bids_root, device="Eeg", task="auditory")

    runs = sorted(p.name for p in bids_root.rglob("*_eeg.vhdr"))
    assert runs == [
        "sub-01_task-auditory_run-01_eeg.vhdr",
        "sub-01_task-auditory_run-02_eeg.vhdr",
    ]


def test_bids_export_public_module() -> None:
    assert bids.BidsExporter is export.BidsExporter
    assert bids.study_to_bids is export.study_to_bids
    assert export.__all__ == ["BidsExporter", "study_to_bids"]
    assert not hasattr(bids, "OpenneuroMixin")
