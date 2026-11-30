# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import requests
from scipy.io import loadmat

import neuralset as ns
from neuralfetch import utils
from neuralfetch.studies.brennan2019hierarchical import Brennan2019Hierarchical
from neuralfetch.studies.moabb2025 import Reichert2020Impact
from neuralfetch.studies.zyma2019electroencephalograms import (
    Zyma2019Electroencephalograms,
)
from neuralset.events import study as _study_mod

INFO_STUDIES = [n for n, c in ns.Study.catalog().items() if c._info is not None]


def test_neuralfetch_discovery() -> None:
    fetch_studies = {
        name: cls
        for name, cls in ns.Study.catalog().items()
        if cls.__module__.startswith("neuralfetch.")
    }
    assert fetch_studies, (
        "neuralfetch is installed but no studies were discovered. "
        "Check the neuralset.studies entry point in pyproject.toml."
    )


def test_physionet_study_download_root(tmp_path: Path) -> None:
    study = Zyma2019Electroencephalograms(path=tmp_path)
    # the study subfolder, then Physionet's download/<study>/<version>/
    expected_root = (
        tmp_path
        / "Zyma2019Electroencephalograms"
        / "download"
        / study._PHYSIONET_STUDY  # noqa: SLF001
        / study._PHYSIONET_VERSION  # noqa: SLF001
    )

    assert study._download_root() == expected_root  # noqa: SLF001
    assert study._get_eeg_filename(  # noqa: SLF001
        {"subject": "Subject01", "run": "1"}
    ) == (expected_root / "Subject01_1.edf")


@pytest.mark.parametrize("name", INFO_STUDIES)
def test_study_info(name: str, tmp_path: Path) -> None:
    try:
        folder = utils.root_study_folder(name, test_folder=tmp_path)
    except RuntimeError as e:
        pytest.skip(str(e))
    if not folder.exists():
        pytest.skip(f"Missing folder {folder} for study {name}")
    study = _study_mod.STUDIES[name](path=folder)
    if not study.path.exists():
        pytest.skip(f"Study data not found for {name} in {study.path}")
    assert study._info is not None
    try:
        actual = utils.compute_study_info(name, folder)
    except requests.exceptions.ConnectionError:
        pytest.skip(f"Network error loading {name}")
    except ModuleNotFoundError as e:
        pytest.skip(f"Missing optional dependency for {name}: {e}")
    except FileNotFoundError as e:
        pytest.skip(f"Data not available locally for {name}: {e}")
    except RuntimeError as e:
        # e.g. MOABB, until a licence is accepted
        if "licence" in str(e).lower() or "license" in str(e).lower():
            pytest.skip(f"Licence not accepted for {name}: {e}")
        raise
    mismatches: list[str] = []
    for key, val in actual.items():
        exp = getattr(study._info, key)
        if isinstance(val, set):  # compute_study_info's types are the reference
            exp = set(exp)
        if isinstance(val, float):
            if val != pytest.approx(exp, rel=0.01):  # type: ignore
                mismatches.append(key)
        elif val != exp:
            mismatches.append(key)
    if mismatches:
        expected_info = {k: getattr(study._info, k) for k in actual}
        expected_str = utils.format_study_info(expected_info)
        actual_str = utils.format_study_info(actual)
        msg = (
            f"For {name}\nExpected:\n{expected_str}\n"
            f"Mismatched keys: {mismatches}\n"
            f"Actual:\n{actual_str}\n"
            f'Auto-fix: python -c "from neuralfetch.utils import update_source_info;'
            f" update_source_info('{name}')\""
        )
        raise AssertionError(msg)


_FAKE_STUDY_SOURCE = """\
import typing as tp
import pandas as pd
from neuralset.events import study

class DummyUpdateTest2099(study.Study):
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo()
    def iter_timelines(self):
        yield from ({"subject": f"s{i}"} for i in range(2))
    def _load_timeline_events(self, timeline):
        return pd.DataFrame([{"type": "Stimulus", "start": 0, "duration": 1, "code": 1}])
"""


def test_gifford_split_isolation() -> None:
    try:
        folder = utils.root_study_folder()
    except RuntimeError as e:
        pytest.skip(str(e))
    if not folder.exists():
        pytest.skip("Skipping as we are not on cluster")
    evts = ns.Study(
        name="Gifford2022Large", path=folder, query="timeline_index < 2"
    ).run()
    # NaN for non-stimulus events: np.intersect1d cannot sort them
    train_descs = evts.loc[evts.split == "train", "description"].dropna().astype(str)
    test_descs = evts.loc[evts.split == "test", "description"].dropna().astype(str)
    assert not len(np.intersect1d(train_descs, test_descs)), (
        "train and test share stimuli"
    )


def test_reichert2020_impact_eeg_layout() -> None:
    try:
        folder = utils.root_study_folder()
    except RuntimeError as e:
        pytest.skip(str(e))
    if not folder.exists():
        pytest.skip("Skipping as we are not on cluster")

    timeline = {"subject": 1, "session": "0", "run": "0"}
    study = Reichert2020Impact(path=folder)
    # MOABB resolves the file, fetching it if absent: raises offline
    try:
        mat_path = study._mat_path(timeline)  # noqa: SLF001
    except Exception as exc:  # noqa: BLE001 - any resolution failure means "no data here"
        pytest.skip(f"Reichert2020Impact data unavailable: {exc}")
    if not mat_path.exists():
        pytest.skip(f"Reichert2020Impact data not downloaded at {mat_path}")

    raw = study._load_raw(timeline)  # noqa: SLF001
    data = np.asarray(
        loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)["bciexp"].data
    )
    n_channels, n_samples, n_trials = data.shape

    expected = (
        data.transpose(0, 2, 1).reshape(n_channels, n_samples * n_trials) * 1e-6
    )  # MOABB scales uV -> V
    np.testing.assert_allclose(
        raw._data[:n_channels],  # noqa: SLF001
        expected,
        atol=1e-12,
        err_msg="not trial-major: MOABB < 1.6 interleaved the trials",
    )


def test_update_source_info(tmp_path: Path) -> None:
    study_file = tmp_path / "dummy_study.py"
    study_file.write_text(_FAKE_STUDY_SOURCE)
    spec = importlib.util.spec_from_file_location("dummy_study", study_file)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    sys.modules["dummy_study"] = mod
    try:
        actual = utils.update_source_info("DummyUpdateTest2099", folder=tmp_path)
        assert actual["num_timelines"] == 2
        new_source = study_file.read_text("utf8")
        for key in actual:
            assert f"{key}=" in new_source, f"{key} missing from rewritten source"
    finally:
        _study_mod.STUDIES.pop("DummyUpdateTest2099", None)
        sys.modules.pop("dummy_study", None)


def test_brennan2019_timeline_count(tmp_path: Path) -> None:
    study = Brennan2019Hierarchical(path=tmp_path)
    timelines = list(study.iter_timelines())
    assert len(timelines) == study._info.num_timelines == 33  # noqa: SLF001
    subjects = {t["subject"] for t in timelines}
    no_proc = {"S28", "S29", "S31", "S33", "S46", "S47", "S49"}
    assert subjects.isdisjoint(no_proc), "subjects without a timelock .mat file"
