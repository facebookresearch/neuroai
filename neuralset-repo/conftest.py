# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import matplotlib
import pytest

import neuralset as ns

matplotlib.use("Agg")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "slow: end-to-end pipeline test (opt-in via `pytest -m slow`)"
    )


@pytest.fixture(scope="session")
def test_data_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Study-data folder shared by all tests: synthetic files are generated once,
    on the first ``Study.run()``.

    Holds one sub-folder per registered Test*/Fake* study, so ``path=test_data_path``
    resolves to the study's own sub-folder (``_identify_study_subfolder``). Use
    ``tmp_path`` for cache and infra folders that must stay isolated between tests.
    """
    root = tmp_path_factory.mktemp("test_data")
    for name in ns.Study.catalog():
        if name.startswith(("Test", "Fake")):
            (root / name).mkdir()
    return root
