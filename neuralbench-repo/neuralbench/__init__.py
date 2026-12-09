# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# imported for the config classes they register (baselines, models, metrics, steps)
from . import baselines, external, metrics, transforms
from .cli import run_benchmark, run_benchmark_cli
from .data import get_default_dataloaders
from .evaluate import check_model, evaluate_model
from .utils import SequenceLabelEncoder  # registers it for emg/typing/config.yaml

__all__ = [
    "SequenceLabelEncoder",
    "check_model",
    "evaluate_model",
    "get_default_dataloaders",
    "run_benchmark",
    "run_benchmark_cli",
]
