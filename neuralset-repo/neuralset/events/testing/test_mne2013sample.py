# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import pytest

from neuralset.events.testing.mne2013sample import Fake2025Meg, Mne2013Sample


@pytest.fixture
def data_path_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the MNE sample downloader by a fake that only creates the folder tree
    (no network, no 1.65 GB download); return the list of its (root, verbose) calls."""
    calls: list = []

    def _fake(path, *args, verbose=None, **kwargs):
        calls.append((Path(path), verbose))
        out = Path(path) / "MNE-sample-data"
        (out / "MEG" / "sample").mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(mne.datasets.sample, "data_path", _fake)
    return calls


def test_download_and_read_share_single_root(
    tmp_path: Path, data_path_calls: list
) -> None:
    timelines: tp.Any = {"infra": None}
    study = Mne2013Sample(path=tmp_path, timelines=timelines)
    root = study._download_root()

    study._download()  # writer
    data_path = study._get_data_path()  # reader

    msg = "writer and reader must resolve the same root"
    assert {called_root for called_root, _ in data_path_calls} == {root}, msg
    assert root == (tmp_path / "Mne2013Sample" / "download").absolute()
    assert data_path == root / "MNE-sample-data" / "MEG" / "sample"
    msg = "a single copy of the dataset must be created"
    assert len(list(tmp_path.rglob("MNE-sample-data"))) == 1, msg
    msg = "verbose=True must be forwarded (progress bar)"
    assert all(verbose is True for _, verbose in data_path_calls), msg


def test_fake2025meg_iter_timelines_uses_same_root(
    tmp_path: Path, data_path_calls: list
) -> None:
    timelines: tp.Any = {"infra": None}
    study = Fake2025Meg(path=tmp_path, timelines=timelines)
    list(study.iter_timelines())  # pre-download hook before concurrent loading
    assert {called_root for called_root, _ in data_path_calls} == {study._download_root()}
    assert all(verbose is True for _, verbose in data_path_calls)
