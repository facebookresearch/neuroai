# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Synthetic combined-output safety checks; races use deterministic hooks."""

import json
import os
from pathlib import Path

import pytest
from test_combine import source

from neuralreport import _assets, _output, combine
from neuralreport._utils import record_path_for


@pytest.fixture
def presentation(tmp_path: Path):
    root = tmp_path / "served"
    root.mkdir()
    paths = [source(root, "video"), source(root, "action")]
    output = root / "preview" / "combined_validation.html"
    output.parent.mkdir()
    originals = {
        p: p.read_bytes() for report in paths for p in (report, record_path_for(report))
    }
    return root, paths, output, originals


def _assert_sources(originals: dict[Path, bytes]) -> None:
    assert all(path.read_bytes() == content for path, content in originals.items())


def _outside(tmp_path: Path, output: Path) -> tuple[Path, dict[Path, bytes]]:
    outside = tmp_path / "outside"
    outside.mkdir()
    paths = [
        outside / name
        for name in ("sentinel", "report.js", output.name, record_path_for(output).name)
    ]
    for path in paths:
        path.write_bytes(b"outside sentinel")
    return outside, {path: path.read_bytes() for path in paths}


def _assert_outside(outside: Path, originals: dict[Path, bytes]) -> None:
    assert set(outside.iterdir()) == set(originals)
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("target_kind", ["index", "source", "source-record", "outside"])
def test_final_output_link_replaced_without_touching_target(
    presentation, tmp_path, target_kind
):
    root, paths, output, originals = presentation
    if target_kind == "source":
        target = paths[0]
    elif target_kind == "source-record":
        target = record_path_for(paths[0])
    else:
        target = (root if target_kind == "index" else tmp_path) / "index.html"
        target.write_bytes(b"target sentinel")
    target_bytes = target.read_bytes()
    output.symlink_to(os.path.relpath(target, output.parent))

    result = combine.combine_reports(paths, output, served_root=root)

    assert result == output
    assert not output.is_symlink()
    assert b"All task results" in output.read_bytes()
    assert target.read_bytes() == target_bytes
    assert json.loads(record_path_for(output).read_text("utf8"))["render_only"]
    _assert_sources(originals)


def test_sidecar_link_replaced_without_touching_target(presentation, tmp_path):
    root, paths, output, originals = presentation
    target = tmp_path / "sidecar-target"
    target.write_bytes(b"target sentinel")
    sidecar = record_path_for(output)
    sidecar.symlink_to(target)

    combine.combine_reports(paths, output, served_root=root)

    assert not sidecar.is_symlink()
    assert json.loads(sidecar.read_text("utf8"))["render_only"]
    assert target.read_bytes() == b"target sentinel"
    _assert_sources(originals)


@pytest.mark.parametrize("directory", ["assets", "static"])
@pytest.mark.parametrize("warm", [False, True])
def test_planted_asset_directories_rejected(presentation, tmp_path, directory, warm):
    root, paths, output, originals = presentation
    outside, outside_bytes = _outside(tmp_path, output)
    asset_root = output.parent / f"{output.stem}.assets"
    if warm:
        combine.combine_reports(paths, output, served_root=root)
    if directory == "static":
        asset_root.mkdir(exist_ok=True)
        planted = asset_root / "_static"
    else:
        planted = asset_root
    if planted.exists():
        planted.rename(planted.with_name(planted.name + ".saved"))
    planted.symlink_to(outside, target_is_directory=True)

    with pytest.raises((OSError, ValueError)):
        combine.combine_reports(paths, output, served_root=root)

    _assert_outside(outside, outside_bytes)
    _assert_sources(originals)


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
@pytest.mark.parametrize(
    "name", ["report.js", "single_file_export.js", _assets.EXPORT_MESSAGES_FILE]
)
def test_child_asset_links_replaced_not_followed(presentation, tmp_path, link_kind, name):
    root, paths, output, originals = presentation
    static = output.parent / f"{output.stem}.assets" / "_static"
    static.mkdir(parents=True)
    target = tmp_path / "asset-target"
    target.write_bytes(b"target sentinel")
    child = static / name
    if link_kind == "symlink":
        child.symlink_to(target)
    else:
        os.link(target, child)

    combine.combine_reports(paths, output, served_root=root)

    assert not child.is_symlink()
    assert child.read_text("utf8") == _assets.static_bundle_contents()[name]
    assert child.stat().st_ino != target.stat().st_ino
    assert target.read_bytes() == b"target sentinel"
    _assert_sources(originals)


def test_output_parent_substitution_before_walk_rejected(
    presentation, tmp_path, monkeypatch
):
    root, paths, output, originals = presentation
    outside, outside_bytes = _outside(tmp_path, output)
    parked = root / "preview.saved"
    publish = combine._write_presentation
    triggered = False

    def substitute(*args, **kwargs):
        nonlocal triggered
        triggered = True
        output.parent.rename(parked)
        output.parent.symlink_to(outside, target_is_directory=True)
        return publish(*args, **kwargs)

    monkeypatch.setattr(combine, "_write_presentation", substitute)
    with pytest.raises((OSError, ValueError)):
        combine.combine_reports(paths, output, served_root=root)
    assert triggered
    _assert_outside(outside, outside_bytes)
    _assert_sources(originals)


@pytest.mark.parametrize("directory", ["output-parent", "static"])
def test_directory_substitution_during_write_stays_pinned(
    presentation, tmp_path, monkeypatch, directory
):
    root, paths, output, originals = presentation
    outside, outside_bytes = _outside(tmp_path, output)
    static = output.parent / f"{output.stem}.assets" / "_static"
    replaced = output.parent if directory == "output-parent" else static
    parked = replaced.with_name(replaced.name + ".saved")
    write = combine.write_text_at
    triggered = False

    def substitute(directory_fd, name, text):
        nonlocal triggered
        if not triggered and name.endswith(".js"):
            triggered = True
            replaced.rename(parked)
            replaced.symlink_to(outside, target_is_directory=True)
            if directory == "static":
                assert os.fstat(directory_fd).st_ino == parked.stat().st_ino
        return write(directory_fd, name, text)

    monkeypatch.setattr(combine, "write_text_at", substitute)
    rejected = False
    try:
        combine.combine_reports(paths, output, served_root=root)
    except (OSError, ValueError):
        rejected = True
    assert triggered
    if not rejected:
        if directory == "output-parent":
            assert (parked / output.name).is_file()
            assert (parked / record_path_for(output).name).is_file()
        else:
            assert (parked / "report.js").read_text("utf8") == _assets.read_static(
                "report.js"
            )
            assert output.is_file()
    _assert_outside(outside, outside_bytes)
    _assert_sources(originals)


@pytest.mark.parametrize("link_kind", ["symlink", "hardlink"])
def test_exclusive_temporary_collision_preserves_target(tmp_path, monkeypatch, link_kind):
    directory = tmp_path / "directory"
    directory.mkdir()
    target = tmp_path / "target"
    target.write_bytes(b"target sentinel")
    planted = directory / ".report.js.fixed.tmp"
    if link_kind == "symlink":
        planted.symlink_to(target)
    else:
        os.link(target, planted)
    monkeypatch.setattr(_output.secrets, "token_hex", lambda _: "fixed")
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(FileExistsError):
            combine.write_text_at(fd, "report.js", "new bytes")
    finally:
        os.close(fd)
    assert target.read_bytes() == b"target sentinel"
    assert not (directory / "report.js").exists()


@pytest.mark.parametrize("kind", ["html", "record"])
def test_source_destination_rejected(presentation, kind):
    root, paths, _output, originals = presentation
    output = paths[0] if kind == "html" else record_path_for(paths[0])
    with pytest.raises(ValueError, match="overwrite"):
        combine.combine_reports(paths, output, served_root=root)
    _assert_sources(originals)


def test_root_alias_and_repeated_render_work(presentation, tmp_path):
    root, paths, output, originals = presentation
    alias = tmp_path / "home-alias"
    alias.symlink_to(root, target_is_directory=True)
    aliased_sources = [alias / path.relative_to(root) for path in paths]
    aliased_output = alias / output.relative_to(root)
    for _ in range(2):
        result = combine.combine_reports(
            aliased_sources, aliased_output, served_root=alias
        )
        assert result == output
        assert output.is_file() and not output.is_symlink()
        assert json.loads(record_path_for(output).read_text("utf8"))["render_only"]
    _assert_sources(originals)


def test_unsupported_directory_writes_fail_closed(presentation, monkeypatch):
    root, paths, output, originals = presentation
    monkeypatch.setattr(_output, "_DIRECTORY_WRITES_SUPPORTED", False)
    with pytest.raises(OSError, match="no-follow directory handles"):
        combine.combine_reports(paths, output, served_root=root)
    assert not output.exists()
    assert not (output.parent / f"{output.stem}.assets").exists()
    _assert_sources(originals)
