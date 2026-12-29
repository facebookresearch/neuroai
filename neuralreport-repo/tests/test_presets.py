# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The router's shared presets: every selected preset is a neuralset preset, and an
unknown one raises."""

import pytest

from neuralreport.router import defaults
from neuralreport.router.classify import RouteError


def test_device_presets_are_listed() -> None:
    for device in defaults.CANONICAL_DEVICES:
        name = defaults.neural(device).get("preset")
        if name is not None:
            msg = f"{device}: preset {name!r} is not a preset of its extractor"
            assert (
                defaults.preset(name)["name"] == defaults.neural(device)["extractor"]
            ), msg


def test_unknown_preset_raises() -> None:
    with pytest.raises(RouteError, match="Unknown preset 'nope'"):
        defaults.preset("nope")
