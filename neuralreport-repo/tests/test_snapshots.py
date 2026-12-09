# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import collections
import json
import typing as tp
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest
from helpers import STAMP, report_rel, write_snapshot

from neuralreport import _snapshots


def test_stamp_and_report_filename() -> None:
    moment = datetime(2026, 10, 27, 13, 6, 0, tzinfo=UTC)
    assert _snapshots.format_stamp(moment) == "20261027T130600Z", "UTC, to the second"
    elsewhere = moment.astimezone(timezone(timedelta(hours=-4)))
    assert _snapshots.format_stamp(elsewhere) == "20261027T130600Z", "an offset instant"
    name = _snapshots.report_filename("bom2025large_audio_light", "20261027T130600Z")
    assert name == "bom2025large_audio_light_20261027T130600Z_validation.html"
    msg = "key + stamp -> filename -> (key, stamp), task / tier suffixes included"
    assert _snapshots.parse_report_stem(Path(name).stem) == (
        "bom2025large_audio_light",
        "20261027T130600Z",
    ), msg
    key, stamp = _snapshots.parse_report_stem("bom2025large_validation")
    assert (key, stamp) == ("bom2025large", ""), "a report from before stamping"
    assert stamp < STAMP, "any stamped snapshot of its key supersedes it"


def test_snapshots_group_by_key_newest_first(tmp_path: Path) -> None:
    light = [
        write_snapshot(tmp_path, "bom_light", {"study": "Bom"}, stamp=stamp)
        for stamp in ("20260101T000000Z", "20260202T000000Z", "20260303T000000Z")
    ]
    write_snapshot(tmp_path, "bom_full", {"study": "Bom"}, stamp="20260101T000000Z")
    write_snapshot(tmp_path, "other", {"study": "Other"})
    latest, superseded = _snapshots.split_snapshots(tmp_path)
    assert [(s.key, s.stamp) for s in latest] == [
        ("bom_full", "20260101T000000Z"),
        ("bom_light", "20260303T000000Z"),
        ("other", STAMP),
    ], "one latest snapshot per key: each tier keeps its own"
    msg = "the older ones are superseded, oldest first"
    assert [s.stamp for s in superseded] == ["20260101T000000Z", "20260202T000000Z"], msg
    assert all(s.key == "bom_light" for s in superseded)
    snapshots = _snapshots.latest_study_snapshots(tmp_path, "bom")
    msg = "a caller that just ran one study sees its latest snapshots only"
    assert [(s.key, s.stamp) for s in snapshots] == [
        ("bom_full", "20260101T000000Z"),
        ("bom_light", "20260303T000000Z"),
    ], msg
    assert _snapshots.latest_study_snapshots(tmp_path, "never_run") == []
    folder = tmp_path / "bom"
    msg = "a new snapshot carries its key's newest record forward, not another key's"
    assert _snapshots.latest_record(folder, "bom_light") == light[-1], msg
    assert _snapshots.latest_record(folder, "bom") is None, "never run here"
    (folder / _snapshots.report_filename("bom_light", "20260303T000000Z")).unlink()
    latest, superseded = _snapshots.split_snapshots(tmp_path)
    msg = "a record without its HTML counts for neither list: the one before is live"
    assert light[1] in [s.record_path for s in latest], msg
    assert [s.record_path for s in superseded] == [light[0]], msg


def test_a_report_path_escaping_the_root_is_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    good = write_snapshot(tmp_path, "bom", {"study": "Bom"}, stamp="20260101T000000Z")
    (tmp_path / "secret.html").write_text("<html/>", encoding="utf-8")
    evil = tmp_path / "bom" / "bom_20260202T000000Z_validation.summary.json"
    evil.write_text(
        json.dumps({"index": {"study": "Bom", "report": "../secret.html"}}),
        encoding="utf-8",
    )
    with caplog.at_level("WARNING", logger="neuralreport._snapshots"):
        latest, superseded = _snapshots.split_snapshots(tmp_path)
    msg = "a crafted record would hide the study and get its valid report quarantined"
    assert [s.record_path for s in latest] == [good], msg
    assert superseded == [], msg
    assert "escapes" in caplog.text


@pytest.mark.parametrize("indexed", [False, True])
def test_source_closure_reuses_mapping_and_visits_cycles_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool
) -> None:
    for key, source, repetitions in (("first", "second", 2), ("second", "first", 1)):
        write_snapshot(
            tmp_path,
            key,
            {
                "study": key,
                "sources": [{"report": "../" + report_rel(source)}] * repetitions,
            },
        )
    latest, _superseded = _snapshots.split_snapshots(tmp_path)
    by_report = {s.report_path: s for s in latest}
    available: tp.Any = iter(latest)
    if indexed:
        available = collections.UserDict(by_report)
        available.get = mock.Mock(wraps=available.get)
        for method in ("__iter__", "items", "keys", "values"):
            monkeypatch.setattr(
                collections.UserDict,
                method,
                mock.Mock(
                    side_effect=AssertionError("The provided index must not be rebuilt")
                ),
            )
    closure, records = _snapshots.source_snapshot_closure(tmp_path, latest[:1], available)
    assert closure == latest
    assert records == {s.record_path for s in latest}
    if indexed:
        assert available.get.call_args_list == [
            mock.call(latest[1].report_path),
            mock.call(latest[1].report_path),
            mock.call(latest[0].report_path),
        ]
