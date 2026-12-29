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
import pandas as pd
import pytest
from exca.steps import backends

from neuralfetch.studies import moabb2025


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


def test_load_raw_does_not_hand_out_the_cached_raw(tmp_path: Path) -> None:
    """Preprocessing a loaded raw in place must not change the next load."""
    raw = mne.io.RawArray(np.ones((2, 100)), mne.create_info(["C3", "C4"], 100.0, "eeg"))
    synthetic = _SyntheticMoabb(path=tmp_path)
    (synthetic.path / "download").mkdir(parents=True)
    romani = moabb2025.Romani2025Brainform(path=tmp_path)
    eeg_dir = romani._bids_root() / "sub-P01" / "ses-1" / "eeg"  # noqa: SLF001
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-P01_ses-1_task-ERP_eeg.edf").touch()
    events = pd.DataFrame({"onset": [0.5], "duration": [0.1], "value": [1]})
    events.to_csv(eeg_dir / "sub-P01_ses-1_task-ERP_events.tsv", sep="\t", index=False)
    modules = ["moabb", "moabb.datasets", "moabb.datasets.base"]
    moabb2025._get_cached_moabb_data.cache_clear()
    with (
        patch.dict(moabb2025._moabb_data_cache, clear=True),
        patch.dict(sys.modules, {name: MagicMock() for name in modules}),
        patch.object(moabb2025, "temp_mne_data"),
        patch.object(moabb2025, "find_dataset_in_moabb") as mock_find,
        patch.object(mne.io, "read_raw_edf", lambda *a, **k: raw.copy()),
    ):
        mock_find.return_value.get_data.return_value = {1: {"0": {"0": raw}}}
        for study, timeline in [
            (synthetic, {"subject": 1, "session": "0", "run": "0"}),
            (romani, {"subject": 0, "session": "1", "run": "1calibration"}),
        ]:
            first = study._load_raw(timeline)  # noqa: SLF001
            first.pick(["C3"])._data[:] = 0.0  # in place, as MneRaw preprocessing does
            second = study._load_raw(timeline)  # noqa: SLF001
            assert second.ch_names == ["C3", "C4"]
            assert np.all(second.get_data() == 1.0)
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
