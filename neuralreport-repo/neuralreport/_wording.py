# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Packaged plain report wording and configuration tables."""

import tomllib
import typing as tp
from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=3)
def _load(name: tp.Literal["descriptions", "verdict", "export"]) -> dict[str, tp.Any]:
    data = tomllib.loads(
        resources.files("neuralreport")
        .joinpath("report", f"{name}.toml")
        .read_text(encoding="utf-8")
    )
    if not all(isinstance(table, dict) for table in data.values()):
        raise ValueError(f"report/{name}.toml must contain named tables")
    return data


def wording(
    name: tp.Literal["descriptions", "verdict", "export"], table: str
) -> dict[str, str]:
    """Return a fresh plain-text table; numeric criteria are validated separately."""
    values = _load(name)[table]
    if not all(isinstance(value, str) for value in values.values()):
        raise ValueError(f"report/{name}.toml [{table}] must contain text values")
    return dict(values)
