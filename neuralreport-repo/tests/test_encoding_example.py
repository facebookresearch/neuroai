# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The documented TRF example uses the supported encoding configuration."""

import tomllib
from pathlib import Path

from neuralreport.config import StudyValidation


def test_trf_example_uses_current_encoding_config():
    example = Path(__file__).parents[1] / "examples/trf.toml"
    validation = StudyValidation.model_validate(
        tomllib.loads(example.read_text(encoding="utf-8"))
    )
    assert validation.encoding is not None
    assert validation.encoding.method == "trf"
    assert validation.encoding.tmin == 0.0
    assert validation.encoding.tmax == 0.3
    assert validation.encoding.aggregation == "sum"
