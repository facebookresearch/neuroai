# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib.metadata
import typing as tp

if tp.TYPE_CHECKING:
    from .cli import run_benchmark, run_benchmark_cli
    from .data import get_default_dataloaders
    from .evaluate import check_model, evaluate_model
    from .utils import SequenceLabelEncoder

    __version__: str

__all__ = [
    "SequenceLabelEncoder",
    "check_model",
    "evaluate_model",
    "get_default_dataloaders",
    "run_benchmark",
    "run_benchmark_cli",
]

# loaded on first use, so that the CLI's --help and --version need no torch
_LAZY = {
    "SequenceLabelEncoder": "utils",
    "check_model": "evaluate",
    "evaluate_model": "evaluate",
    "get_default_dataloaders": "data",
    "run_benchmark": "cli",
    "run_benchmark_cli": "cli",
}


def __getattr__(name: str) -> tp.Any:
    if name == "__version__":
        return importlib.metadata.version("neuralbench")
    if name in _LAZY:
        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
