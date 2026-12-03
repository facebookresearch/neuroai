# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic matched-source sidecar validation; no shared reports are read."""

import json
import os
import signal
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_combine import source

from neuralreport import _output, combine, single_file
from neuralreport._utils import record_path_for


@pytest.fixture
def sources(tmp_path: Path):
    root = tmp_path / "served"
    root.mkdir()
    paths = [source(root, "video"), source(root, "action")]
    return root, paths


@pytest.mark.parametrize("inside", [False, True])
def test_sidecar_symlink_is_rejected_even_to_valid_record(sources, tmp_path, inside):
    root, paths = sources
    record = record_path_for(paths[0])
    target = (root if inside else tmp_path) / "other.json"
    target.write_bytes(record.read_bytes())
    original = target.read_bytes()
    record.unlink()
    record.symlink_to(target)
    with pytest.raises(OSError):
        combine._load(paths[0], root)
    assert target.read_bytes() == original


@pytest.mark.parametrize("kind", ["directory", "fifo"])
def test_nonregular_sidecar_is_rejected_without_blocking(sources, kind):
    root, paths = sources
    record = record_path_for(paths[0])
    record.unlink()
    if kind == "directory":
        record.mkdir()
    else:
        if not hasattr(os, "mkfifo") or not hasattr(signal, "setitimer"):
            pytest.skip("FIFO timeout guard requires POSIX")
        os.mkfifo(record)

    def blocked(_signum, _frame):
        raise AssertionError("Non-regular source read blocked")

    handler = signal.signal(signal.SIGALRM, blocked)
    timer = signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        with pytest.raises((OSError, ValueError)):
            combine._load(paths[0], root)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, *timer)


@pytest.mark.parametrize("value", [[], {}, {"index": []}])
def test_sidecar_requires_indexed_object(sources, value):
    root, paths = sources
    record_path_for(paths[0]).write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="indexed report record"):
        combine._load(paths[0], root)


@pytest.mark.parametrize(
    "reference", ["wrong", "absolute", "escape", "nul", "empty", "number"]
)
def test_reference_rejected_before_html_read(sources, monkeypatch, reference):
    root, paths = sources
    record_path = record_path_for(paths[0])
    record = json.loads(record_path.read_text("utf8"))
    values = {
        "wrong": paths[1].relative_to(root).as_posix(),
        "absolute": str(paths[0]),
        "escape": "../outside_validation.html",
        "nul": "study/\0_validation.html",
        "empty": "",
        "number": 7,
    }
    record["index"]["report"] = values[reference]
    record_path.write_text(json.dumps(record), encoding="utf-8")
    reads = []
    read = combine.read_text_at

    def observed(fd, name):
        reads.append(name)
        return read(fd, name)

    monkeypatch.setattr(combine, "read_text_at", observed)
    with pytest.raises(ValueError, match="does not identify this report"):
        combine._load(paths[0], root)
    assert reads == [record_path.name]


def test_explicit_root_checked_before_source_reads(sources, tmp_path, monkeypatch):
    root, paths = sources
    outside = tmp_path / "outside_validation.html"
    outside.write_text("outside sentinel", encoding="utf-8")
    forbidden = Mock(side_effect=AssertionError("Outside source must not be read"))
    monkeypatch.setattr(combine, "read_text_at", forbidden)
    with pytest.raises(ValueError, match="under the served root"):
        combine.combine_reports(
            [outside, paths[1]],
            root / "study" / "combined_validation.html",
            served_root=root,
        )
    assert not forbidden.called


def test_missing_source_parent_never_created(sources, monkeypatch):
    root, paths = sources
    missing = root / "missing" / "missing_validation.html"
    forbidden = Mock(
        side_effect=AssertionError("Source access must not create directories")
    )
    monkeypatch.setattr(_output.os, "mkdir", forbidden)
    with pytest.raises(FileNotFoundError):
        combine.combine_reports(
            [missing, paths[1]],
            root / "study" / "combined_validation.html",
            served_root=root,
        )
    assert not forbidden.called and not missing.parent.exists()


def test_parent_substitution_does_not_read_replacement(sources, tmp_path, monkeypatch):
    root, paths = sources
    parent = paths[0].parent
    parked = root / "study.saved"
    outside = tmp_path / "outside"
    outside.mkdir()
    for path in paths:
        (outside / path.name).write_text("replacement sentinel", encoding="utf-8")
        (outside / record_path_for(path).name).write_text(
            "replacement sentinel", encoding="utf-8"
        )
    read = combine.read_text_at
    triggered = False

    def substitute(fd, name):
        nonlocal triggered
        if not triggered:
            triggered = True
            parent.rename(parked)
            parent.symlink_to(outside, target_is_directory=True)
        assert os.fstat(fd).st_ino == parked.stat().st_ino
        return read(fd, name)

    monkeypatch.setattr(combine, "read_text_at", substitute)
    with pytest.raises((OSError, ValueError)):
        combine._load(paths[0], root)
    assert triggered
    assert all(
        path.read_text("utf8") == "replacement sentinel" for path in outside.iterdir()
    )


def test_html_replacement_after_sidecar_read_is_not_consumed(
    sources, tmp_path, monkeypatch
):
    root, paths = sources
    record_name = record_path_for(paths[0]).name
    target = tmp_path / "outside.html"
    target.write_text("replacement sentinel", encoding="utf-8")
    read = combine.read_text_at
    triggered = False
    reads = []

    def substitute(fd, name):
        nonlocal triggered
        reads.append(name)
        text = read(fd, name)
        if name == record_name:
            triggered = True
            paths[0].rename(paths[0].with_name(paths[0].name + ".saved"))
            paths[0].symlink_to(target)
        return text

    monkeypatch.setattr(combine, "read_text_at", substitute)
    with pytest.raises((OSError, ValueError)):
        combine._load(paths[0], root)
    assert triggered and reads == [record_name]
    assert target.read_text("utf8") == "replacement sentinel"


def test_valid_root_aliases_and_sources_preserved(sources, tmp_path):
    root, paths = sources
    originals = {
        p: p.read_bytes() for path in paths for p in (path, record_path_for(path))
    }
    alias = tmp_path / "home-alias"
    alias.symlink_to(root, target_is_directory=True)
    output = alias / "study" / "combined_validation.html"
    result = combine.combine_reports(
        [alias / p.relative_to(root) for p in paths], output, served_root=alias
    )
    assert result == root / "study" / output.name
    assert result.is_file()
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize("entrypoint", ["builder", "writer"])
def test_single_file_explicit_root_rejects_before_read(
    sources, tmp_path, monkeypatch, entrypoint
):
    root, _paths = sources
    outside = tmp_path / "outside_validation.html"
    outside.write_text("outside sentinel", encoding="utf-8")
    forbidden = Mock(side_effect=AssertionError("Outside source must not be consumed"))
    monkeypatch.setattr(_output, "read_text_at", forbidden)
    monkeypatch.setattr(single_file.html, "parse", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    operation = (
        single_file.build_single_file_html
        if entrypoint == "builder"
        else single_file.write_single_file
    )
    with pytest.raises(ValueError, match="outside"):
        operation(outside, served_root=root)
    assert not forbidden.called
