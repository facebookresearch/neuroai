# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import typing as tp
from pathlib import Path

import pytest

from neuralreport._utils import (
    _current_umask,
    resolve_cache_dir,
    shared_umask,
    writes_shared_outputs,
)


def test_resolve_cache_dir_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out, env, explicit = tmp_path / "out", tmp_path / "env", tmp_path / "explicit"
    assert resolve_cache_dir(out) == out / ".cache"
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", "")  # empty counts as unset
    assert resolve_cache_dir(out) == out / ".cache"
    monkeypatch.setenv("NEURALREPORT_CACHE_DIR", str(env))
    assert resolve_cache_dir(out) == env
    assert resolve_cache_dir(out, explicit) == explicit


@pytest.fixture
def umask() -> tp.Iterator[tp.Callable[[int | None], int]]:
    """Set (or, with ``None``, read) the process umask; restored afterwards."""
    original = os.umask(0)
    os.umask(original)

    def _umask(value: int | None = None) -> int:
        current = os.umask(0 if value is None else value)
        if value is None:
            os.umask(current)
        return current

    yield _umask
    os.umask(original)


@pytest.mark.parametrize(
    ("dir_mode", "before", "inside", "log"),
    [
        (0o2775, 0o022, 0o002, "shared folder"),  # set up for sharing: adopt it
        (0o2775, 0o077, 0o007, "shared folder"),  # group bits cleared, others kept
        (0o2775, 0o002, 0o002, None),  # already sharing-friendly: nothing to do
        (0o775, 0o022, 0o022, "not setgid"),  # group-writable only: warn, no change
        (0o755, 0o022, 0o022, None),  # private folder: left alone
    ],
)
def test_shared_umask_follows_the_target_folder_and_restores(
    tmp_path: Path,
    umask: tp.Callable[[int | None], int],
    caplog: pytest.LogCaptureFixture,
    dir_mode: int,
    before: int,
    inside: int,
    log: str | None,
) -> None:
    folder = tmp_path / "reports"
    folder.mkdir()
    folder.chmod(dir_mode)
    umask(before)
    with caplog.at_level(logging.INFO, logger="neuralreport._utils"):
        # The cache itself may not exist yet: its nearest existing ancestor counts.
        with shared_umask(folder / ".cache" / "sub"):
            assert umask(None) == inside
    assert umask(None) == before  # a long-lived process is not left changed
    if log is None:
        assert not caplog.records
    else:
        assert log in caplog.text


def test_files_written_in_a_shared_folder_are_group_writable(
    tmp_path: Path, umask: tp.Callable[[int | None], int]
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o2775)
    umask(0o022)
    with shared_umask(shared):
        (shared / "report.html").write_text("x", encoding="utf8")
    assert (shared / "report.html").stat().st_mode & 0o777 == 0o664


def test_writes_shared_outputs_wraps_the_call(
    tmp_path: Path, umask: tp.Callable[[int | None], int]
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o2775)
    umask(0o022)

    @writes_shared_outputs
    def write(output_dir: Path, cache_dir: Path | None = None) -> int:
        return umask(None)

    assert write(shared) == 0o002
    assert umask(None) == 0o022


def test_current_umask_reads_without_changing_it(
    umask: tp.Callable[[int | None], int],
) -> None:
    umask(0o027)
    assert _current_umask() == 0o027
    assert umask(None) == 0o027
