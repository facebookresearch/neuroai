# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch

from neuralset.extractors import ChannelPositions, MegChannelPositions

from .device_pos_embedding import (
    ChannelFeatureEmbeddings,
    MegSensorEmbeddings,
    _MegSensorXyzEmbeddingModule,
)
from .extractors import ChannelFeatures
from .named import NamedTensor
from .pos_embedding import ChannelPositionEmbeddings


def test_xyz_encoding_shares_the_position_code() -> None:
    hidden, invalid = 24, ChannelPositions.INVALID_VALUE
    torch.manual_seed(0)
    xyz = torch.randn(2, 3, 3) * 0.05  # meters, e.g. MNI
    sensor = torch.randn(2, 3, MegChannelPositions.N_FEATURES)
    sensor[..., :3] = xyz
    xyz[1, 2] = sensor[1, 2] = invalid  # a padding channel
    tokens = NamedTensor(
        torch.zeros(2, 3, 4, hidden), ("batch", "space", "time", "hidden")
    )

    def embed(module, positions: torch.Tensor) -> torch.Tensor:
        moved = tokens.like(tokens.tensor, dim_positions={"space": positions})
        return module.add(moved, "space").tensor

    meg = MegSensorEmbeddings(encoding="xyz", coordinate_scale=10.0).build(hidden)
    assert isinstance(meg, _MegSensorXyzEmbeddingModule)
    shared = ChannelPositionEmbeddings(n_spatial_dims=3, coordinate_scale=10.0)
    position_code = embed(shared.build(hidden), xyz)
    # the position term is exactly the shared embedding's
    torch.testing.assert_close(embed(meg.positions, xyz), position_code)
    # the rest is a learned term of direction and coil class, zero on padding
    sensor_term = embed(meg, sensor) - position_code
    expected = meg.sensor_proj(sensor[..., 3:]).detach()
    expected[1, 2] = 0.0
    torch.testing.assert_close(
        sensor_term.detach(), expected[:, :, None].expand_as(sensor_term)
    )


def test_unknown_positions_get_one_learned_code() -> None:
    hidden, invalid = 16, ChannelPositions.INVALID_VALUE
    positions = torch.tensor([[[0.01, -0.02, 0.09], [0.0, 0.0, 0.0], [invalid] * 3]])
    tokens = NamedTensor(torch.zeros(1, 3, hidden), ("batch", "space", "hidden"))
    moved = tokens.like(tokens.tensor, dim_positions={"space": positions})
    fourier = ChannelPositionEmbeddings(n_spatial_dims=3).build(hidden)
    module = ChannelPositionEmbeddings(n_spatial_dims=3, unknown_position=True)
    unknown = module.build(hidden)
    assert isinstance(unknown.unknown, torch.Tensor)
    out, base = unknown.add(moved, "space").tensor, fourier.add(moved, "space").tensor
    torch.testing.assert_close(out[0, 0], base[0, 0])  # a position: its Fourier code
    torch.testing.assert_close(out[0, 1], unknown.unknown.detach())  # all 0: unknown
    torch.testing.assert_close(out[0, 2], torch.zeros(hidden))  # padding: none


def test_ieeg_channels_without_a_position_get_the_unknown_code() -> None:
    hidden, invalid = 16, ChannelFeatures.INVALID_VALUE
    n = ChannelFeatures.N_FEATURES
    features = torch.full((1, 3, n), invalid)
    features[0, 0, :3] = torch.tensor([0.01, -0.02, 0.03])  # located contact
    features[0, 1, -1] = 0  # a typed contact without position or region
    tokens = NamedTensor(torch.zeros(1, 3, hidden), ("batch", "space", "hidden"))
    moved = tokens.like(tokens.tensor, dim_positions={"space": features})
    embed = ChannelFeatureEmbeddings(unknown_position=True).build(hidden)
    out = embed.add(moved, "space").tensor
    plain = ChannelFeatureEmbeddings().build(hidden)
    plain.load_state_dict(embed.state_dict(), strict=False)
    reference = plain.add(moved, "space").tensor
    positions = embed.positions
    assert isinstance(positions, torch.nn.Module)
    unknown = positions.unknown
    assert isinstance(unknown, torch.Tensor)
    torch.testing.assert_close(out[0, 0], reference[0, 0])
    torch.testing.assert_close(out[0, 1], reference[0, 1] + unknown.detach())
