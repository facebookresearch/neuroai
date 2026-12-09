# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn

from neuraltrain.models.brainsemantoks import loader
from neuraltrain.models.brainsemantoks.model import _BrainSemantoksBackbone
from neuraltrain.models.brainsemantoks.semantoks import BrainSemantoksEncoder


def test_short_input_without_cerebellum_gives_mask_padded_tokens():
    networks = loader.roi_networks()
    sizes = torch.bincount(networks).tolist()
    encoder = BrainSemantoksEncoder(sizes, embed_dim=16, depth=1, num_heads=4)
    backbone = _BrainSemantoksBackbone(encoder, networks[:450])

    assert backbone(torch.randn(2, 450, 7)).shape == (2, 1 + 9 * 5, 16)


def test_checkpoint_loads_the_teacher_strictly(tmp_path):
    encoder = nn.Linear(2, 2)
    teacher = {
        f"teacher_encoder.{k}": torch.ones_like(v)
        for k, v in encoder.state_dict().items()
    }
    student = {"student_encoder.weight": torch.zeros(2, 2)}
    torch.save({"model_state_dict": teacher | student}, tmp_path / "checkpoint.pth")

    loader.load_checkpoint(encoder, tmp_path / "checkpoint.pth")

    assert torch.equal(encoder.weight, torch.ones(2, 2))
