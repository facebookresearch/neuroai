# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for moabb2025 module-level helpers and _BaseMoabb behaviour."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from exca.steps import backends

from neuralfetch.studies import moabb2025
from neuralfetch.studies.moabb2025 import Tangermann2012Review
from neuralset.events.study import STUDIES


def test_get_cached_moabb_data_lru(tmp_path: Path) -> None:
    """_get_cached_moabb_data uses lru_cache(maxsize=2) and evicts correctly."""
    moabb2025._get_cached_moabb_data.cache_clear()

    fake_data = {1: {"ses": {"run": "raw1"}}}
    mock_moabb_base = MagicMock()

    with (
        patch.dict(
            sys.modules,
            {
                "moabb": MagicMock(),
                "moabb.datasets": MagicMock(),
                "moabb.datasets.base": mock_moabb_base,
            },
        ),
        patch.object(moabb2025, "find_dataset_in_moabb") as mock_find,
        patch.object(moabb2025, "temp_mne_data") as mock_ctx,
    ):
        mock_ds = MagicMock()
        mock_ds.get_data.return_value = fake_data
        mock_find.return_value = mock_ds
        mock_ctx.return_value.__enter__ = MagicMock()
        mock_ctx.return_value.__exit__ = MagicMock(return_value=False)

        result = moabb2025._get_cached_moabb_data("ds", tmp_path, 1)
        assert result == fake_data
        assert moabb2025._get_cached_moabb_data.cache_info().misses == 1

        moabb2025._get_cached_moabb_data("ds", tmp_path, 1)
        assert moabb2025._get_cached_moabb_data.cache_info().hits == 1

    assert moabb2025._get_cached_moabb_data.cache_info().maxsize == 2
    moabb2025._get_cached_moabb_data.cache_clear()


def test_basemoabb_disables_processpool(tmp_path: Path) -> None:
    # an explicit ProcessPool is downgraded to Cached (inline) to avoid ENOLCK
    study = Tangermann2012Review(
        path=tmp_path,
        timelines={"infra": {"backend": "ProcessPool"}},  # type: ignore[arg-type]
    )
    assert isinstance(study._body().infra, backends.Cached)
    assert not study.path.exists(), "constructing must not create the study folder"


_MOABB_STUDIES = sorted(
    (c for c in STUDIES.values() if issubclass(c, moabb2025._BaseMoabb)),
    key=lambda c: c.__name__,
)


@pytest.mark.parametrize("study_cls", _MOABB_STUDIES, ids=lambda c: c.__name__)
def test_basemoabb_download_creates_moabb_folder(
    tmp_path: Path, study_cls: type[moabb2025._BaseMoabb]
) -> None:
    # download() creates the moabb/ level, but still needs the data folder itself
    root = tmp_path / "data"
    study = study_cls(path=root)
    assert study.path == root / "moabb" / study_cls.__name__
    study._download = lambda: (study.path / "timelines.csv").touch()  # type: ignore
    with patch.object(study_cls, "_check_requirements"):
        with pytest.raises(RuntimeError, match="must exist first"):
            study.download()
        assert not root.exists(), "a missing data folder must not be created"
        root.mkdir()
        study.download()
    assert (study.path / "timelines.csv").is_file()


@pytest.mark.parametrize("study_cls", _MOABB_STUDIES, ids=lambda c: c.__name__)
def test_basemoabb_download_needs_a_given_moabb_folder(
    tmp_path: Path, study_cls: type[moabb2025._BaseMoabb]
) -> None:
    # a path that already holds moabb/ is the data folder itself: download() needs
    # it to exist (e.g. an unmounted share), as for any other study
    for given in (tmp_path / "moabb", tmp_path / "moabb" / "data"):
        given.parent.mkdir(exist_ok=True)
        study = study_cls(path=given)
        assert study.path == given / study_cls.__name__
        study._download = lambda: (study.path / "timelines.csv").touch()  # type: ignore
        with patch.object(study_cls, "_check_requirements"):
            with pytest.raises(RuntimeError, match="must exist first"):
                study.download()
        assert not given.exists(), "a missing data folder must not be created"
