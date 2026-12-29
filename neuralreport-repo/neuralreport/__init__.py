# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Study validation runner.

Run a study's validation analysis and generate
a Furo-styled HTML report.  The CLI is the ``neuralreport``
console script (entry point :func:`neuralreport.cli.main`); see
:mod:`neuralreport.cli` for the ``neuralreport validate ...`` command.
"""

import getpass as _getpass
import os as _os
import tempfile as _tempfile

# SciPy latches Array API support at import time, including through MNE and
# sklearn. Seed it before any package imports; keep an explicit opt-out intact.
_os.environ.setdefault("SCIPY_ARRAY_API", "1")

# MNE keeps its config under ``~/.mne`` and guards reads/writes with a filelock
# (``mne/utils/config.py:_open_lock``) that only catches ``TimeoutError``.  On a
# shared NFS home, concurrent Slurm workers (or a read-only sandbox) tripping
# that lock raise ``OSError: [Errno 116] Stale file handle`` or
# ``OSError: [Errno 30] Read-only file system`` and kill the prep jobs.
# Redirecting the config to a per-user dir on node-local ``/tmp`` keeps the lock
# off NFS entirely.  This must be set before anything imports ``mne``;
# submitit exports the env to every worker so the cluster fan-out inherits it.
_os.environ.setdefault(
    "_MNE_FAKE_HOME_DIR",
    _os.path.join(_tempfile.gettempdir(), f"mne_home_{_getpass.getuser()}"),
)
_os.makedirs(_os.path.join(_os.environ["_MNE_FAKE_HOME_DIR"], ".mne"), exist_ok=True)

# Also seed the log level: with the key already in os.environ, get_config
# skips locking ~/.mne/mne-python.json entirely.
_os.environ.setdefault("MNE_LOGGING_LEVEL", "INFO")

from ._utils import shared_umask
from .ascii_summary import render_ascii_report, render_summary, sparkline
from .config import (
    ConnectivityConfig,
    DecodingConfig,
    EncodingConfig,
    EvokedConfig,
    FmriMetaConfig,
    Sensor3dConfig,
    StudyValidation,
    TaskConfig,
    TierOverlay,
    resolve_tier,
)
from .neural_report import NeuralReportResult, TaskResult, neural_report
from .report import generate_report
from .router import (
    RouteError,
    TaskRoute,
    build_validation,
    build_validation_data_config,
    classify,
    select,
    select_data_config,
    to_validation_toml,
)
from .runner import route_study_config, validate_study

# NOTE: verdict internals (build_summary/worst_verdict/modality_from_neuro/
# write_summary_json) are intentionally *not* re-exported here. They are
# implementation details of the summary/verdict machinery; import them from
# :mod:`neuralreport.verdict` directly when needed.

__all__ = [
    "shared_umask",
    "ConnectivityConfig",
    "DecodingConfig",
    "EncodingConfig",
    "EvokedConfig",
    "FmriMetaConfig",
    "Sensor3dConfig",
    "StudyValidation",
    "TaskConfig",
    "TierOverlay",
    "resolve_tier",
    "generate_report",
    "route_study_config",
    "validate_study",
    "neural_report",
    "NeuralReportResult",
    "TaskResult",
    "render_ascii_report",
    "render_summary",
    "sparkline",
    "build_validation",
    "build_validation_data_config",
    "classify",
    "select",
    "select_data_config",
    "to_validation_toml",
    "RouteError",
    "TaskRoute",
]
