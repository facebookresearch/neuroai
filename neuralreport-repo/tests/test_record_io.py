# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import errno
import os
from pathlib import Path

import pytest
from helpers import write_snapshot

from neuralreport import _snapshots, _utils, cache_graph, treeshake
from neuralreport.export import collect_export_files
from neuralreport.index import discover_reports


@pytest.mark.parametrize("base_is_loop", [False, True])
def test_contained_path_rejects_symlink_loops(tmp_path: Path, base_is_loop: bool) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.symlink_to(second)
    second.symlink_to(first)
    base, relative = (first, "file") if base_is_loop else (tmp_path, "first/file")
    assert _utils.contained_path(base, relative) is None


def test_looping_report_reference_does_not_hide_valid_reports(tmp_path: Path) -> None:
    output = tmp_path / "reports"
    good = write_snapshot(output, "good", {"study": "Good", "device": "MEG"})
    bad = write_snapshot(output, "bad", {"study": "Bad", "device": "MEG"})
    report = bad.with_suffix("").with_suffix(".html")
    report.unlink()
    report.symlink_to(report.name)

    assert [entry.study for entry in discover_reports(output)] == ["Good"]
    exported = collect_export_files(output)
    assert [entry.path for entry in exported.files if entry.kind == "report"] == [
        good.with_suffix("").with_suffix(".html")
    ]
    assert treeshake.collect_referenced(output).study_names == {"good"}
    assert report.is_symlink()


def test_discovery_and_single_study_use_regular_records(tmp_path: Path) -> None:
    record = write_snapshot(tmp_path, "study", {"study": "Study", "device": "MEG"})
    record.with_name("alias_validation.summary.json").symlink_to(record.name)
    record.with_name("empty_validation.summary.json").mkdir()

    assert [path for path, _ in _utils.iter_report_records(tmp_path)] == [record]
    assert [
        s.record_path for s in _snapshots.latest_study_snapshots(tmp_path, "study")
    ] == [record]


@pytest.mark.parametrize("failed_path", ["root", "exclude", "record"])
def test_record_scan_rejects_unresolvable_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_path: str
) -> None:
    output = tmp_path / "reports"
    record = write_snapshot(output, "good", {"study": "Good", "device": "MEG"})
    excluded = output / "cache"
    excluded.mkdir()
    target = {"root": output, "exclude": excluded, "record": record}[failed_path]
    resolve = Path.resolve

    def unresolvable(path: Path, strict: bool = False) -> Path:
        if path == target:
            raise RuntimeError("Symlink loop")
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", unresolvable)
    assert _utils.report_record_paths(output, excluded) == []


@pytest.mark.parametrize("helper", ["reduce_folder", "url_to_top", "rel_posix"])
def test_cache_path_helpers_reject_symlink_loops(tmp_path: Path, helper: str) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop.name)
    if helper == "reduce_folder":
        assert cache_graph.reduce_folder(loop, tmp_path) == (None, None)
    elif helper == "url_to_top":
        assert (
            treeshake._top_level_dir_for_url(
                "loop/file.svg", tmp_path, tmp_path, tmp_path
            )
            is None
        )
    else:
        assert treeshake._rel_posix(loop, tmp_path) is None


def test_short_lock_writes_complete_token_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "record.summary.json"
    lock = _utils._lock_path(record)
    write = os.write
    calls: list[bytes] = []

    def short_write(fd: int, data: bytes | memoryview) -> int:
        chunk = bytes(data[:3])
        calls.append(chunk)
        return write(fd, chunk)

    monkeypatch.setattr(_utils.os, "write", short_write)
    with _utils.record_lock(record) as locked:
        assert locked
        assert lock.read_bytes() == b"".join(calls)
        assert len(lock.read_text("utf8").split()) == 4
        assert len(calls) > 1
    assert not lock.exists()


@pytest.mark.parametrize("failure", ["raise", "partial-raise", "zero", "interrupt"])
def test_failed_lock_write_cleans_created_lock_and_closes_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    lock = tmp_path / ".record.lock"
    write = os.write
    seen: list[int] = []

    def failed_write(fd: int, data: bytes | memoryview) -> int:
        seen.append(fd)
        if failure == "zero":
            return 0
        if failure == "partial-raise" and len(seen) == 1:
            return write(fd, bytes(data[:3]))
        if failure == "interrupt":
            raise KeyboardInterrupt
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_utils.os, "write", failed_write)
    error = KeyboardInterrupt if failure == "interrupt" else OSError
    with pytest.raises(error):
        _utils._try_create_lock(lock, "complete-token")
    assert not lock.exists()
    assert seen
    with pytest.raises(OSError) as closed:
        os.fstat(seen[0])
    assert closed.value.errno == errno.EBADF


def test_existing_lock_is_never_written_or_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / ".record.lock"
    lock.write_text("foreign-token", encoding="utf8")

    def forbidden_write(_fd: int, _data: bytes | memoryview) -> int:
        raise AssertionError("An existing lock must not be written")

    monkeypatch.setattr(_utils.os, "write", forbidden_write)
    assert _utils._try_create_lock(lock, "my-token") is False
    assert lock.read_text("utf8") == "foreign-token"
