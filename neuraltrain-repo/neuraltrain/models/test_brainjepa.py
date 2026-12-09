# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
from unittest import mock

import pytest
import torch
from torch import nn

from neuraltrain.models.brainjepa import loader
from neuraltrain.models.brainjepa import model as brainjepa_model
from neuraltrain.models.brainjepa.vision_transformer import VisionTransformer


class _RecordingEncoder(nn.Module):
    def __init__(self, embed_dim: int = loader.EMBED_DIM) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.received: torch.Tensor | None = None

    def forward(self, x):
        self.received = x
        n_tokens = x.shape[2] * (x.shape[3] // loader.PATCH_SIZE)
        return x.new_empty((x.shape[0], n_tokens, self.embed_dim))


@pytest.mark.parametrize("n_times", [8, 160, 360])
def test_any_length_pads_only_the_last_patch(n_times: int):
    encoder = _RecordingEncoder(embed_dim=2)
    model = brainjepa_model._BrainJepaBackbone(encoder, n_rois=450)
    x = torch.randn(1, 450, n_times)

    output = model(x)

    n_patches = math.ceil(n_times / loader.PATCH_SIZE)
    assert output.shape == (1, 450 * n_patches, 2)
    assert encoder.received is not None
    prepared = encoder.received.squeeze(1)
    assert prepared.shape == (1, 450, n_patches * loader.PATCH_SIZE)
    torch.testing.assert_close(prepared[..., :n_times], x)
    torch.testing.assert_close(
        prepared[..., n_times:],
        x.mean(dim=-1, keepdim=True).expand(-1, -1, prepared.shape[-1] - n_times),
    )


def test_checkpoint_compatible_encoder_subset_names_shapes_and_forward():
    encoder = VisionTransformer(torch.randn(1, 2, 30), embed_dim=16, depth=1, num_heads=4)

    expected_shapes = {
        "gradient_pos_embed": (1, 2, 30),
        "patch_embed.proj.weight": (16, 1, 1, 16),
        "patch_embed.proj.bias": (16,),
        "pos_embed_proj.emb_h": (20, 8),
        "pos_embed_proj.predictor_pos_embed_proj.weight": (8, 30),
        "pos_embed_proj.predictor_pos_embed_proj.bias": (8,),
        "blocks.0.norm1.weight": (16,),
        "blocks.0.norm1.bias": (16,),
        "blocks.0.attn.qkv.weight": (48, 16),
        "blocks.0.attn.qkv.bias": (48,),
        "blocks.0.attn.proj.weight": (16, 16),
        "blocks.0.attn.proj.bias": (16,),
        "blocks.0.norm2.weight": (16,),
        "blocks.0.norm2.bias": (16,),
        "blocks.0.mlp.fc1.weight": (64, 16),
        "blocks.0.mlp.fc1.bias": (64,),
        "blocks.0.mlp.fc2.weight": (16, 64),
        "blocks.0.mlp.fc2.bias": (16,),
        "norm.weight": (16,),
        "norm.bias": (16,),
    }
    assert {
        name: tuple(value.shape) for name, value in encoder.state_dict().items()
    } == expected_shapes

    output = encoder(torch.randn(1, 1, 2, 160))

    assert output.shape == (1, 20, 16)


def test_time_embedding_slices_stored_table_and_extends_formula():
    encoder = VisionTransformer(torch.randn(1, 3, 30), embed_dim=16, depth=1, num_heads=4)
    pos = encoder.pos_embed_proj
    pos.emb_h.data.add_(1.0)
    stored = pos.emb_h.data.reshape(3, 10, 8)
    grid = pos.get_grid((3, 23))
    formula = torch.from_numpy(pos.get_1d_sincos_pos_embed_from_grid(8, grid[0]))

    assert torch.equal(pos.time_embedding(10), pos.emb_h)
    assert torch.equal(pos.time_embedding(2).reshape(3, 2, 8), stored[:, :2])
    long = pos.time_embedding(23).reshape(3, 23, 8)
    assert torch.equal(long[:, :10], stored)
    torch.testing.assert_close(long[:, 10:], formula.float().reshape(3, 23, 8)[:, 10:])
    assert encoder(torch.randn(2, 1, 3, 40)).shape == (2, 3 * 2, 16)


def _load_checkpoint(
    encoder: nn.Module, tensors: dict[str, torch.Tensor]
) -> mock.MagicMock:
    checkpoint = {"target_encoder": tensors}
    with mock.patch.object(loader.torch, "load", return_value=checkpoint) as load:
        loader.load_brain_jepa_checkpoint(encoder, "checkpoint.pt")
    return load


def test_checkpoint_loading_uses_target_encoder_and_skips_gradient_buffer():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, 2)
            self.register_buffer("gradient_pos_embed", torch.ones(1, 2, 30))

    encoder = Encoder()
    weight, bias = torch.full((2, 2), 3.0), torch.full((2,), 4.0)
    tensors = {"module.proj.weight": weight, "module.proj.bias": bias}

    load = _load_checkpoint(encoder, tensors)

    load.assert_called_once_with("checkpoint.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(encoder.proj.weight, weight)
    torch.testing.assert_close(encoder.proj.bias, bias)


@pytest.mark.parametrize(
    "tensors,error",
    [
        ({"module.weight": torch.ones(2, 2)}, "missing=.*bias"),
        ({"module.unused": torch.ones(1)}, "unexpected=.*unused"),
    ],
)
def test_checkpoint_loading_is_strict(tensors: dict[str, torch.Tensor], error: str):
    with pytest.raises(ValueError, match=error):
        _load_checkpoint(nn.Linear(2, 2), tensors)
