# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared pytest fixtures for the neuralreport test suite.

Importing this module also registers the ``Test2023Meg`` toy study (via the
``test2023meg`` side-effect import) so ``study.STUDIES["Test2023Meg"]`` resolves
in every test module without each file repeating the registration import.
Reusable, importable test data/helpers live in :mod:`tests.helpers` instead --
pytest discourages importing symbols from a ``conftest`` module.
"""

import pytest

from neuralset.events.testing import test2023meg as _test2023meg  # noqa: F401

_SITE_SLURM_VARS = (
    "NEURALREPORT_DEFAULT_SLURM_PARTITION",
    "NEURALREPORT_DEFAULT_SLURM_QOS",
    "NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION",
    "NEURALREPORT_DEFAULT_SLURM_GPU_QOS",
    "NEURALREPORT_DEFAULT_SLURM_ACCOUNT",
)


@pytest.fixture(autouse=True)
def _offline_export_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a synthetic script for HTML tests, never the network."""
    from neuralreport import _assets

    monkeypatch.setattr(
        _assets,
        "export_alpine",
        lambda: '/*!\nExample license notice\n*/\nwindow.Alpine = {version:"3.14.1"};',
    )


@pytest.fixture(autouse=True)
def _no_site_slurm_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's site SLURM variables out of every test's infra."""
    for var in _SITE_SLURM_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _no_env_cache_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's ``NEURALREPORT_CACHE_DIR`` out of cache resolution."""
    monkeypatch.delenv("NEURALREPORT_CACHE_DIR", raising=False)


_DISPATCH_VARS = (
    "NEURALREPORT_TIMELINES_CLUSTER",
    "NEURALREPORT_TIMELINES_SLURM_MIN",
    "NEURALREPORT_WORKER_MEM_GB",
)


@pytest.fixture(autouse=True)
def _local_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make dispatch independent of the machine running the tests.

    No ``sbatch`` (CI has none, a SLURM login node does), no cgroup memory bound,
    none of the developer's dispatch variables, and a fresh timeline-loading
    decision memo. Tests that exercise these opt back in explicitly.
    """
    from neuralreport import _placement

    monkeypatch.setattr(_placement, "_slurm_reachable", lambda: False)
    monkeypatch.setattr(_placement, "_memory_bounded_workers", lambda *a, **k: None)
    monkeypatch.setattr(_placement, "_TIMELINES_CHOICE", {})
    for var in _DISPATCH_VARS:
        monkeypatch.delenv(var, raising=False)
