# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
import torch

from neuralbench import registry
from neuralbench.external import check_forward
from neuraltrain.models.test_universal_brain import _checkpoint
from neuraltrain.models.universal_brain import RELEASE, UniversalBrain

DEVICES = ("eeg", "meg", "ieeg", "fmri", "fnirs")


def test_universal_brain_encoder_reads_channel_positions(tmp_path: Path) -> None:
    model = UniversalBrain(checkpoint=str(_checkpoint(tmp_path)))
    check_forward(model.build_from_context(None))  # type: ignore[arg-type]


@pytest.mark.parametrize("device", DEVICES)
def test_universal_brain_yaml_loras_the_encoder(device: str, tmp_path: Path) -> None:
    encoder = UniversalBrain(checkpoint=str(_checkpoint(tmp_path)))
    model = encoder.build_from_context(None)  # type: ignore[arg-type]
    linears = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    config = registry.load_model_config(f"universal_brain_{device}")
    targets = config["downstream_model_wrapper"]["lora_target_modules"]
    assert set(targets) <= linears, f"LoRA would find no {targets}"
    brain = config["brain_model_config"]
    assert (brain["checkpoint"], brain["device"]) == (RELEASE, device)
