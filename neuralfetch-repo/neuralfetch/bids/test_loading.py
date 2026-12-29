# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path
from unittest.mock import Mock

import mne
import mne_bids
import numpy as np
import pandas as pd
import pytest

from neuralfetch import bids

from .test_study import _inst


def _raw(types: list[str]) -> mne.io.RawArray:
    info = mne.create_info(["contact", "scalp", "heart"], 100, types)
    return mne.io.RawArray(np.zeros((3, 10)), info, verbose=False)


def _write_channels_tsv(recording: Path, suffix: str) -> None:
    recording.parent.mkdir(parents=True, exist_ok=True)
    stem = recording.stem.removesuffix(f"_{suffix}")
    pd.DataFrame(
        {
            "name": ["heart", "contact", "scalp"],
            "type": ["ECG", "SEEG", "EEG"],
            "status": ["good", "bad", "good"],
        }
    ).to_csv(recording.with_name(f"{stem}_channels.tsv"), sep="\t", index=False)


@pytest.mark.parametrize(
    "cls,extension,extra_params",
    [
        (bids.BidsEeg, ".edf", None),
        (bids.BidsMeg, ".ds", {"clean_names": True}),
        (bids.BidsMeg, ".fif", {"allow_maxshield": True}),
    ],
)
def test_mne_loading_uses_bids_metadata(
    cls: tp.Any,
    extension: str,
    extra_params: dict[str, bool] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = _inst(cls, tmp_path)
    timeline = {"subject": "01", "task": "rest", "extension": extension}
    reader = Mock()
    monkeypatch.setattr(mne_bids, "read_raw_bids", reader)
    assert instance._load_raw(timeline) is reader.return_value
    reader.assert_called_once_with(
        instance._get_bids_path(timeline),
        extra_params=extra_params,
        on_ch_mismatch="raise",
        verbose="ERROR",
    )


def test_ieeg_loading_preserves_typed_channels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw(["ecog", "eeg", "ecg"])
    raw.info["bads"] = ["contact"]
    reader = Mock(return_value=raw)
    monkeypatch.setattr(mne_bids, "read_raw_bids", reader)
    instance = _inst(bids.BidsIeeg, tmp_path)
    timeline = {"subject": "01", "task": "rest", "extension": ".edf"}
    assert instance._load_raw(timeline) is raw
    assert raw.get_channel_types() == ["ecog", "eeg", "ecg"]
    assert raw.info["bads"] == ["contact"]
    reader.assert_called_once_with(
        instance._get_bids_path(timeline), verbose=False, on_ch_mismatch="reorder"
    )


@pytest.mark.parametrize("missing_task", [False, True])
def test_ieeg_fallback_applies_sidecar_types_and_bads(
    missing_task: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw(["eeg", "eeg", "ecg"])
    instance = _inst(bids.BidsIeeg, tmp_path)
    timeline = {"subject": "01", "extension": ".edf"}
    if not missing_task:
        timeline["task"] = "rest"
    _write_channels_tsv(instance._get_bids_path(timeline).fpath, "ieeg")
    reader = Mock(side_effect=ValueError("malformed sidecar"))
    monkeypatch.setattr(mne_bids, "read_raw_bids", reader)
    monkeypatch.setattr(mne.io, "read_raw", Mock(return_value=raw))
    assert instance._load_raw(timeline) is raw
    assert raw.get_channel_types() == ["seeg", "eeg", "ecg"]
    assert raw.info["bads"] == ["contact"]
    assert reader.call_count == (0 if missing_task else 1)


@pytest.mark.parametrize("cls", [bids.BidsEeg, bids.BidsMeg, bids.BidsIeeg])
def test_shared_sidecar_reader_preserves_types_and_bads(
    cls: tp.Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw(["eeg", "eeg", "ecg"])
    instance = _inst(cls, tmp_path)
    extension = ".fif" if cls is bids.BidsMeg else ".edf"
    path = instance._get_bids_path(
        {"subject": "01", "task": "rest", "extension": extension}
    )
    _write_channels_tsv(path.fpath, cls.BIDS_SUFFIX)
    reader = Mock(return_value=raw)
    monkeypatch.setattr(mne.io, "read_raw", reader)
    assert instance._read_raw_with_sidecar_types(path) is raw
    assert raw.get_channel_types() == ["seeg", "eeg", "ecg"]
    assert raw.info["bads"] == ["contact"]
    assert "_read_raw_with_sidecar_types" not in cls.__dict__


@pytest.mark.parametrize("cls", [bids.BidsEeg, bids.BidsMeg])
def test_shared_reader_does_not_enable_implicit_fallback(
    cls: tp.Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = Mock(side_effect=ValueError("malformed sidecar"))
    fallback = Mock()
    monkeypatch.setattr(mne_bids, "read_raw_bids", reader)
    monkeypatch.setattr(cls, "_read_raw_with_sidecar_types", fallback)
    with pytest.raises(ValueError, match="malformed sidecar"):
        _inst(cls, tmp_path)._load_raw(
            {"subject": "01", "task": "rest", "extension": ".edf"}
        )
    fallback.assert_not_called()
