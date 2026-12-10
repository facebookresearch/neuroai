# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import inspect
from pathlib import Path

import pytest

from neuralfetch.utils.runner import _clean_study_dirs, download_study
from neuralset.events import study

# bespoke _download signatures, which the CLI cannot drive with overwrite
_DEFERRED_CUSTOM_SIGNATURES = frozenset(
    {
        "VanEssen2012HumanMovie",
        "VanEssen2012HumanRest",
        "VanEssen2012HumanTask",
        "Shen2019Deep",
        "Zhou2023Large",
        "Gong2023Large",
        "Zhang2024Chisco",
    }
)


def _accepts_overwrite(func: object) -> bool:
    params = inspect.signature(func).parameters  # type: ignore[arg-type]
    if "overwrite" in params:
        return True
    return any(p.kind is p.VAR_KEYWORD for p in params.values())


def test_all_registered_studies_accept_overwrite() -> None:
    study._resolve_study("")  # full scan: populates STUDIES

    checked = 0
    failures: list[str] = []
    for name, cls in sorted(study.STUDIES.items()):
        if name in _DEFERRED_CUSTOM_SIGNATURES:
            continue
        checked += 1
        if not _accepts_overwrite(cls._download):
            module = getattr(cls, "__module__", "")
            sig = inspect.signature(cls._download)
            failures.append(f"{name} ({module}): _download{sig}")

    assert checked, "no studies were scanned -- registry scan failed?"
    assert not failures, (
        "these studies' _download() cannot accept overwrite=, so "
        "`neuralfetch download <Study>` (which always passes it) raises TypeError:\n  "
        + "\n  ".join(failures)
    )


def test_clean_study_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_study_dirs(tmp_path, assume_yes=False)  # nothing to clean: no prompt
    (tmp_path / "download").mkdir()
    (tmp_path / "download" / "sub-01.fif").write_text("data", encoding="utf8")
    (tmp_path / "prepare").mkdir()
    (tmp_path / "prepare" / "cache.tsv").write_text("cache", encoding="utf8")
    (tmp_path / "notes.md").write_text("keep me", encoding="utf8")
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    with pytest.raises(SystemExit):
        _clean_study_dirs(tmp_path, assume_yes=False)
    assert (tmp_path / "download").exists(), "deleted without confirmation"
    _clean_study_dirs(tmp_path, assume_yes=True)
    assert not (tmp_path / "download").exists()
    assert not (tmp_path / "prepare").exists()
    assert (tmp_path / "notes.md").exists()


def test_download_study_unknown_name_raises() -> None:
    with pytest.raises(ImportError, match="NotARealStudy2099"):
        download_study(name="NotARealStudy2099", path="/tmp/does-not-matter")
