# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""External export roots preserve study folders and never follow derived links."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from lxml import html

from neuralreport._utils import record_path_for
from neuralreport.cli import _export
from neuralreport.single_file import write_single_file


def _report(root: Path, study: str, *, nested: bool = False) -> Path:
    parent = root / study
    if nested:
        parent /= "nested"
    parent.mkdir(parents=True)
    path = parent / "combined_validation.html"
    path.write_text(
        f"<html><head></head><body><main><p>{study}</p></main></body></html>",
        encoding="utf-8",
    )
    record_path_for(path).write_text(
        json.dumps({"index": {"report": path.relative_to(root).as_posix()}}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("layout", ["tabs", "flat"])
def test_equal_basenames_preserve_study_directories(tmp_path: Path, layout: str):
    root = tmp_path / "served"
    sources = [_report(root, study) for study in ("alpha", "beta")]
    original = {
        p: p.read_bytes() for source in sources for p in (source, record_path_for(source))
    }
    destination = tmp_path / "exports"
    manifest = SimpleNamespace(
        files=[
            SimpleNamespace(
                kind="report", path=p, rel_path=p.relative_to(root).as_posix()
            )
            for p in sources
        ]
    )
    rows = _export._write_single_files(
        manifest, root, str(destination), progress=False, layout=layout
    )
    assert all(row["error"] is None for row in rows)
    outputs = [Path(row["path"]) for row in rows]
    assert len(set(outputs)) == 2
    for study, output in zip(("alpha", "beta"), outputs):
        assert output == destination / study / "combined_validation.single.html"
        assert study in html.fromstring(output.read_text(encoding="utf-8")).text_content()
    assert all(p.read_bytes() == value for p, value in original.items())


def test_existing_destination_copies_can_be_replaced_independently(tmp_path):
    root = tmp_path / "served"
    first = _report(root, "alpha")
    second = _report(root, "beta")
    destination = tmp_path / "exports"
    a = write_single_file(first, destination, served_root=root)
    b = write_single_file(second, destination, served_root=root)
    old_b = b.read_bytes()
    first.write_text("<html><body><p>new alpha</p></body></html>", encoding="utf-8")
    assert write_single_file(first, destination, served_root=root) == a
    assert "new alpha" in a.read_text(encoding="utf-8")
    assert b.read_bytes() == old_b


@pytest.mark.parametrize("nested", [False, True])
def test_derived_destination_link_is_refused(tmp_path, nested):
    root = tmp_path / "served"
    report = _report(root, "alpha", nested=nested)
    destination = tmp_path / "exports"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if nested:
        (outside / "nested").mkdir()
    sentinel = outside / (
        "nested/combined_validation.single.html"
        if nested
        else "combined_validation.single.html"
    )
    sentinel.write_bytes(b"outside sentinel")
    (destination / "alpha").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        write_single_file(report, destination, served_root=root)
    assert sentinel.read_bytes() == b"outside sentinel"


def test_default_export_remains_adjacent_and_tracked(tmp_path):
    root = tmp_path / "served"
    report = _report(root, "alpha")
    output = write_single_file(report, served_root=root)
    assert output.parent == report.parent
    assert (
        json.loads(record_path_for(report).read_text(encoding="utf-8"))[
            "single_file_report"
        ]
        == output.relative_to(root).as_posix()
    )
