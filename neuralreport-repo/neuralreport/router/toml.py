# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""TOML serialisation for routed configs."""

import typing as tp

import tomlkit

from .._utils import toml_clean
from ..config import ConfigMapping
from .build import build_validation_data_config
from .classify import GENERATED_MARKER


def to_validation_toml(study_name: str, device: str, task: str, **kwargs: tp.Any) -> str:
    """Route ``(device, task)`` and serialise the result to TOML text.

    The output is ready to write to a standalone ``<classname>.toml`` (run it
    via ``--config``) and is parseable by ``tomllib`` back into the same
    structure :func:`build_validation` produces.
    """
    data_config = build_validation_data_config(study_name, device, task, **kwargs)
    return _dumps_toml(data_config)


def _dumps_toml(data: ConfigMapping) -> str:
    cleaned = tp.cast(ConfigMapping, toml_clean(data))
    body = tomlkit.dumps(cleaned)
    return f"{GENERATED_MARKER}\n{body}"
