# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sharing permissions and umask restoration on synthetic output trees only."""

import json
import os
import stat
from pathlib import Path

import pytest
from test_combine import source

from neuralreport import _assets, combine, single_file
from neuralreport._utils import _current_umask, record_path_for


def _setup(tmp_path: Path, shared: bool):
    root = tmp_path / "served"
    root.mkdir()
    root.chmod(0o2775 if shared else 0o755)
    paths = [source(root, "video"), source(root, "action")]
    originals = {
        p: p.read_bytes() for report in paths for p in (report, record_path_for(report))
    }
    output = root / "derived" / "combined_validation.html"
    return root, paths, output, originals


@pytest.mark.parametrize("shared", [False, True])
def test_combined_outputs_inherit_sharing_permissions_and_restore_umask(tmp_path, shared):
    root, paths, output, originals = _setup(tmp_path, shared)
    assets = output.parent / f"{output.stem}.assets"
    static = assets / "_static"
    previous = os.umask(0o022)
    try:
        for _ in range(2):
            combine.combine_reports(paths, output, served_root=root)
            exported = single_file.write_single_file(output, served_root=root)
            assert _current_umask() == 0o022
            for directory in (output.parent, assets, static):
                mode = directory.stat().st_mode
                assert bool(mode & stat.S_IWGRP) is shared
                assert bool(mode & stat.S_ISGID) is shared
                assert directory.stat().st_gid == root.stat().st_gid
            files = [output, record_path_for(output), exported]
            files.extend(static / name for name in _assets.static_bundle_contents())
            for path in files:
                assert bool(path.stat().st_mode & stat.S_IWGRP) is shared
                assert path.stat().st_gid == root.stat().st_gid
            record = json.loads(record_path_for(output).read_text(encoding="utf-8"))
            assert record["single_file_report"] == exported.relative_to(root).as_posix()
    finally:
        os.umask(previous)
    assert _current_umask() == previous
    assert all(path.read_bytes() == content for path, content in originals.items())


@pytest.mark.parametrize("stage", ["asset", "html", "record"])
def test_shared_umask_restored_when_publication_fails(tmp_path, monkeypatch, stage):
    root, paths, output, originals = _setup(tmp_path, True)
    names = {
        "asset": "report.js",
        "html": output.name,
        "record": record_path_for(output).name,
    }
    write = combine.write_text_at
    triggered = False

    def fail(directory_fd, name, content):
        nonlocal triggered
        assert _current_umask() == 0o002
        if name == names[stage]:
            triggered = True
            raise OSError("synthetic publication failure")
        return write(directory_fd, name, content)

    monkeypatch.setattr(combine, "write_text_at", fail)
    previous = os.umask(0o022)
    try:
        with pytest.raises(OSError, match="synthetic publication failure"):
            combine.combine_reports(paths, output, served_root=root)
        assert triggered
        assert _current_umask() == 0o022
    finally:
        os.umask(previous)
    assert _current_umask() == previous
    assert all(path.read_bytes() == content for path, content in originals.items())
