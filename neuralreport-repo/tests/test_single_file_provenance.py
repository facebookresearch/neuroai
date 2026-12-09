# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Untrusted HTML root hints and stale sidecars cannot expand export scope."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from neuralreport import single_file
from neuralreport._utils import record_path_for


def _page(path: Path, hint: str, *, module: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    control = (
        f'<script src="{hint}/report.js"></script>'
        if module
        else f'<button id="export-single-file" data-static-url="{hint}">Export</button>'
    )
    path.write_text(
        f'<html><head>{control}</head><body><img src="../../outside/private.png"></body></html>',
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "call", [single_file.build_single_file_html, single_file.write_single_file]
)
@pytest.mark.parametrize("module", [False, True])
@pytest.mark.parametrize("hint", ["../../../_static", "%2e%2e/%2e%2e/%2e%2e/_static"])
def test_static_hints_cannot_authorize_ancestor_file_reads(
    tmp_path, monkeypatch, call, module, hint
):
    path = tmp_path / "served" / "study" / "report_validation.html"
    _page(path, hint, module=module)
    outside = tmp_path / "outside" / "private.png"
    outside.parent.mkdir()
    outside.write_bytes(b"private image sentinel")
    read_bytes = Mock(
        side_effect=AssertionError("Untrusted root must not read raster files")
    )
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(ValueError, match="expands outside the report tree"):
        call(path)
    assert not read_bytes.called
    assert not path.with_name(path.stem + ".single.html").exists()


@pytest.mark.parametrize("hint", ["_static", "../_static"])
def test_standard_inferred_roots_still_export(tmp_path, hint):
    path = tmp_path / "served" / "study" / "report_validation.html"
    _page(path, hint)
    if hint.startswith("../"):
        with pytest.raises(ValueError, match="explicit trusted served_root"):
            single_file.build_single_file_html(path)
    else:
        assert single_file.build_single_file_html(path).startswith("<!DOCTYPE html>")
    assert single_file.build_single_file_html(
        path, served_root=tmp_path / "served"
    ).startswith("<!DOCTYPE html>")


@pytest.mark.parametrize(
    "reference",
    [None, "study/old_validation.html", "../elsewhere.html", "/elsewhere.html", "\x00"],
)
def test_adjacent_stale_record_is_rejected_before_output_writes(
    tmp_path, monkeypatch, reference
):
    root = tmp_path / "served"
    path = root / "study" / "renamed_validation.html"
    _page(path, "../_static")
    record = record_path_for(path)
    record.write_text(
        json.dumps({"index": {"report": reference}, "owned": "preserve"}),
        encoding="utf-8",
    )
    original = record.read_bytes()
    from neuralreport import _output

    write = Mock(side_effect=AssertionError("Sidecar mismatch must not publish output"))
    monkeypatch.setattr(_output, "write_text_at", write)
    with pytest.raises(ValueError, match="does not identify this report"):
        single_file.write_single_file(path, served_root=root)
    assert not write.called
    assert record.read_bytes() == original
    assert not path.with_name(path.stem + ".single.html").exists()
    assert not (path.parent / f".{record.name}.lock").exists()


def test_matched_sidecar_keeps_unrelated_record_fields(tmp_path):
    root = tmp_path / "served"
    path = root / "study" / "report_validation.html"
    _page(path, "../_static")
    record = record_path_for(path)
    fields = {
        "index": {"report": path.relative_to(root).as_posix()},
        "owned": {"entry": "preserve"},
    }
    record.write_text(json.dumps(fields), encoding="utf-8")
    output = single_file.write_single_file(path, served_root=root)
    result = json.loads(record.read_text(encoding="utf-8"))
    assert result.pop("single_file_report") == output.relative_to(root).as_posix()
    assert result == fields
