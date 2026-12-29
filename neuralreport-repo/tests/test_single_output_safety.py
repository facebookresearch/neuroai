# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unified offline export remains pinned, record-driven, and computation-free."""

import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from lxml import html
from test_combine import source

from neuralreport import _output, cli, combine, runner, single_file
from neuralreport._utils import _current_umask, record_path_for


@pytest.fixture
def presentation(tmp_path: Path):
    root = tmp_path / "served"
    root.mkdir()
    sources = [source(root, "video"), source(root, "action")]
    main = root / "preview" / "combined_validation.html"
    combine.combine_reports(sources, main, served_root=root)
    inputs = {
        p: p.read_bytes() for path in sources for p in (path, record_path_for(path))
    }
    inputs[main] = main.read_bytes()
    record = json.loads(record_path_for(main).read_text(encoding="utf-8"))
    return root, sources, main, inputs, record


def _single(main: Path) -> Path:
    return main.with_name(f"{main.stem}.single.html")


def _assert_output(path: Path, layout: str = "tabs") -> None:
    doc = html.fromstring(path.read_text(encoding="utf-8"))
    assert len(doc.xpath('//*[@role="tab"]')) == (2 if layout == "tabs" else 0)
    assert not doc.xpath("//script[@src]|//iframe|//*[@id='export-layout']")
    assert doc.xpath('//link[@rel="icon" and starts-with(@href,"data:image/")]')


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
@pytest.mark.parametrize("target_kind", ["outside", "index", "source", "source-record"])
def test_single_file_entry_replacement_preserves_link_targets(
    presentation, tmp_path, kind, target_kind
):
    root, sources, main, inputs, before = presentation
    output = _single(main)
    if target_kind.startswith("source"):
        target = sources[0] if target_kind == "source" else record_path_for(sources[0])
    else:
        target = (root if target_kind == "index" else tmp_path) / "target.html"
        target.write_bytes(b"target sentinel")
    old = target.read_bytes()
    if kind == "symlink":
        output.symlink_to(target)
    else:
        os.link(target, output)
    assert single_file.write_single_file(main, served_root=root) == output
    assert target.read_bytes() == old
    assert not output.is_symlink() and output.stat().st_ino != target.stat().st_ino
    _assert_output(output)
    assert all(p.read_bytes() == content for p, content in inputs.items())
    after = json.loads(record_path_for(main).read_text(encoding="utf-8"))
    assert after.pop("single_file_report") == output.relative_to(root).as_posix()
    assert after == before


@pytest.mark.parametrize("moment", ["before-pin", "after-pin"])
def test_single_parent_substitution_cannot_redirect_output_or_record(
    presentation, tmp_path, monkeypatch, moment
):
    root, _sources, main, _inputs, _before = presentation
    output = _single(main)
    parent = main.parent
    saved = parent.with_name("saved")
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / output.name
    sentinel.write_bytes(b"outside sentinel")
    record_sentinel = outside / record_path_for(main).name
    record_sentinel.write_bytes(b"outside record")
    triggered = False

    def substitute():
        nonlocal triggered
        triggered = True
        parent.rename(saved)
        parent.symlink_to(outside, target_is_directory=True)

    if moment == "before-pin":
        open_child = _output.open_child_directory

        def open_entry(fd, name):
            if name == parent.name and not triggered:
                substitute()
            return open_child(fd, name)

        monkeypatch.setattr(_output, "open_child_directory", open_entry)
    else:
        write = _output.write_text_at

        def write_entry(fd, name, content):
            if name == output.name and not triggered:
                substitute()
                assert os.fstat(fd).st_ino == saved.stat().st_ino
            return write(fd, name, content)

        monkeypatch.setattr(_output, "write_text_at", write_entry)
    if moment == "before-pin":
        with pytest.raises(OSError):
            single_file.write_single_file(main, served_root=root)
        assert not (saved / output.name).exists()
    else:
        single_file.write_single_file(main, served_root=root)
        _assert_output(saved / output.name)
        tracked = json.loads(
            (saved / record_path_for(main).name).read_text(encoding="utf-8")
        )
        assert tracked["single_file_report"] == "preview/" + output.name
    assert triggered
    assert sentinel.read_bytes() == b"outside sentinel"
    assert record_sentinel.read_bytes() == b"outside record"
    assert set(outside.iterdir()) == {sentinel, record_sentinel}


@pytest.mark.parametrize("failure", ["single", "record"])
def test_single_failure_restores_shared_umask_and_cleans_record_lock(
    presentation, monkeypatch, failure
):
    root, _sources, main, _inputs, _before = presentation
    root.chmod(0o2775)
    main.parent.chmod(0o2775)
    output = _single(main)
    write = _output.write_text_at

    def fail(fd, name, content):
        assert _current_umask() == 0o002
        if name == (output.name if failure == "single" else record_path_for(main).name):
            raise OSError("synthetic write failure")
        return write(fd, name, content)

    monkeypatch.setattr(_output, "write_text_at", fail)
    previous = os.umask(0o022)
    try:
        with pytest.raises(OSError, match="synthetic write failure"):
            single_file.write_single_file(main, served_root=root)
        assert _current_umask() == 0o022
    finally:
        os.umask(previous)
    assert not (main.parent / f".{record_path_for(main).name}.lock").exists()


@pytest.mark.parametrize("kind", ["record-link", "record-lock"])
def test_single_refuses_unsafe_or_busy_record_before_writing(
    presentation, tmp_path, kind
):
    root, _sources, main, _inputs, _before = presentation
    record = record_path_for(main)
    if kind == "record-link":
        target = tmp_path / "victim.json"
        target.write_text("{}", encoding="utf-8")
        record.unlink()
        record.symlink_to(target)
    else:
        target = main.parent / f".{record.name}.lock"
        target.write_text("another writer", encoding="utf-8")
    content = target.read_bytes()
    with pytest.raises(OSError):
        single_file.write_single_file(main, served_root=root)
    assert target.read_bytes() == content
    assert not _single(main).exists()


def test_unified_output_uses_no_computation_and_external_dest_is_not_tracked(
    presentation, tmp_path, monkeypatch
):
    root, _sources, main, inputs, before = presentation
    forbidden = Mock(side_effect=AssertionError("offline export must not compute"))
    monkeypatch.setattr(runner, "validate_study", forbidden)
    monkeypatch.setattr(runner, "route_study", forbidden)
    dest = tmp_path / "exports" / "nested"
    output = single_file.write_single_file(main, dest, served_root=root, layout="flat")
    assert output == dest / "preview" / _single(main).name
    _assert_output(output, "flat")
    assert not forbidden.called
    assert all(p.read_bytes() == content for p, content in inputs.items())
    assert json.loads(record_path_for(main).read_text(encoding="utf-8")) == before


def test_single_unsupported_platform_fails_closed(presentation, monkeypatch):
    root, _sources, main, _inputs, _before = presentation
    monkeypatch.setattr(_output, "_DIRECTORY_WRITES_SUPPORTED", False)
    with pytest.raises(OSError, match="no-follow directory handles"):
        single_file.write_single_file(main, served_root=root)
    assert not _single(main).exists()


def test_combine_has_no_second_export_interface(presentation):
    root, sources, main, _inputs, _before = presentation
    with pytest.raises(SystemExit):
        cli.main(
            [
                "combine",
                *map(str, sources),
                "--output",
                str(main),
                "--served-root",
                str(root),
                "--portable",
            ]
        )
