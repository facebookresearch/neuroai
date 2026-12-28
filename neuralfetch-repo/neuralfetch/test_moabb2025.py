# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for moabb2025 module-level helpers and _BaseMoabb behavior."""

import sys
import typing as tp
from pathlib import Path
from unittest.mock import MagicMock, patch

import mne
import numpy as np
import pytest
from exca.steps import backends

from neuralfetch.studies import moabb2025
from neuralset.events.study import STUDIES


class _SyntheticMoabb(moabb2025._BaseMoabb):
    aliases: tp.ClassVar[tuple[str, ...]] = ("synthetic",)
    event_id: tp.ClassVar[dict[str, int]] = {"left_hand": 1, "right_hand": 2}


def test_get_cached_moabb_data_lru(tmp_path: Path) -> None:
    """_get_cached_moabb_data uses lru_cache(maxsize=2) and evicts correctly."""
    moabb2025._get_cached_moabb_data.cache_clear()

    fake_data = {1: {"ses": {"run": "raw1"}}}
    mock_moabb_base = MagicMock()

    with (
        patch.dict(
            sys.modules,
            {
                "moabb": MagicMock(),
                "moabb.datasets": MagicMock(),
                "moabb.datasets.base": mock_moabb_base,
            },
        ),
        patch.object(moabb2025, "find_dataset_in_moabb") as mock_find,
        patch.object(moabb2025, "temp_mne_data") as mock_ctx,
    ):
        mock_ds = MagicMock()
        mock_ds.get_data.return_value = fake_data
        mock_find.return_value = mock_ds
        mock_ctx.return_value.__enter__ = MagicMock()
        mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

        result = moabb2025._get_cached_moabb_data("ds", tmp_path, 1)
        assert result == fake_data
        assert moabb2025._get_cached_moabb_data.cache_info().misses == 1

        moabb2025._get_cached_moabb_data("ds", tmp_path, 1)
        assert moabb2025._get_cached_moabb_data.cache_info().hits == 1

    assert moabb2025._get_cached_moabb_data.cache_info().maxsize == 2
    moabb2025._get_cached_moabb_data.cache_clear()


def test_basemoabb_disables_processpool(tmp_path: Path) -> None:
    # an explicit ProcessPool is downgraded to Cached (inline) to avoid ENOLCK
    study = _SyntheticMoabb(
        path=tmp_path,
        timelines={"infra": {"backend": "ProcessPool"}},  # type: ignore[arg-type]
    )
    assert isinstance(study._body().infra, backends.Cached)
    assert not study.path.exists(), "constructing must not create the study folder"


def test_events_back_at_their_recorded_onsets(tmp_path: Path) -> None:
    # MOABB annotates each event at onset + interval[0], in whole samples
    sfreq, interval_start = 100.0, -0.205
    info = mne.create_info(["C3"], sfreq, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((1, 1000)), info, verbose=False)
    onsets = np.array([2.0, 5.0])
    raw.set_annotations(mne.Annotations(onsets - 0.2, 0.8, ["left_hand", "right_hand"]))
    study = _SyntheticMoabb(path=tmp_path)
    assert study.version == "onsets", "events changed: the cache needs a new uid"
    with (
        # a bound method: the Eeg row serializes it
        patch.object(_SyntheticMoabb, "_load_raw", lambda self, timeline: raw),
        patch.object(moabb2025, "_moabb_interval_start", return_value=interval_start),
    ):
        events = study._load_timeline_events({"subject": 1, "session": "0", "run": "0"})
    starts = events.loc[events.type == "Stimulus", "start"].to_numpy(dtype=float)
    np.testing.assert_allclose(starts, onsets)


def test_a_licence_is_checked_before_any_subject_downloads(tmp_path: Path) -> None:
    # MOABB fetches each subject's files before checking ``accept``
    ds = MagicMock(accept=False, subject_list=[1, 2])
    with (
        patch.dict(sys.modules, {"moabb.datasets.base": MagicMock()}),
        patch.object(_SyntheticMoabb, "_get_dataset", return_value=ds),
        pytest.raises(RuntimeError, match="MOABB_ACCEPT_LICENCE=1"),
    ):
        _SyntheticMoabb(path=tmp_path)._download()
    ds.get_data.assert_not_called()


_MOABB_STUDIES = sorted(
    (c for c in STUDIES.values() if issubclass(c, moabb2025._BaseMoabb)),
    key=lambda c: c.__name__,
)


@pytest.mark.parametrize("study_cls", _MOABB_STUDIES, ids=lambda c: c.__name__)
def test_basemoabb_download_creates_moabb_folder(
    tmp_path: Path, study_cls: type[moabb2025._BaseMoabb]
) -> None:
    # download() creates the moabb/ level, but still needs the data folder itself
    root = tmp_path / "data"
    study = study_cls(path=root)
    assert study.path == root / "moabb" / study_cls.__name__
    study._download = lambda: (study.path / "timelines.csv").touch()  # type: ignore
    with patch.object(study_cls, "_check_requirements"):
        with pytest.raises(RuntimeError, match="must exist first"):
            study.download()
        assert not root.exists(), "a missing data folder must not be created"
        root.mkdir()
        study.download()
    assert (study.path / "timelines.csv").is_file()


@pytest.mark.parametrize("study_cls", _MOABB_STUDIES, ids=lambda c: c.__name__)
def test_basemoabb_download_needs_a_given_moabb_folder(
    tmp_path: Path, study_cls: type[moabb2025._BaseMoabb]
) -> None:
    # a path that already holds moabb/ is the data folder itself: download() needs
    # it to exist (e.g. an unmounted share), as for any other study
    for given in (tmp_path / "moabb", tmp_path / "moabb" / "data"):
        given.parent.mkdir(exist_ok=True)
        study = study_cls(path=given)
        assert study.path == given / study_cls.__name__
        study._download = lambda: (study.path / "timelines.csv").touch()  # type: ignore
        with patch.object(study_cls, "_check_requirements"):
            with pytest.raises(RuntimeError, match="must exist first"):
                study.download()
        assert not given.exists(), "a missing data folder must not be created"
