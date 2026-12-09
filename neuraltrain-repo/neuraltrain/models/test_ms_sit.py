# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
from mne.surface import _get_ico_surface
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .ms_sit import MSSiTConfig, _Block, _net_order, _window_partition


def test_ms_sit_returns_the_final_tokens_of_both_hemispheres() -> None:
    config = MSSiTConfig(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1))
    model = config.build(n_temporal_samples=2, n_spatial_locations=2 * 10242)
    assert model(torch.randn(2, 2 * 10242, 2)).shape == (2, 2 * 80, 64)


def test_ms_sit_tells_the_hemispheres_apart() -> None:
    config = MSSiTConfig(
        embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1), concat_hemispheres=True
    )
    model = config.build(n_temporal_samples=2, n_spatial_locations=2 * 10242).eval()
    x = torch.randn(1, 2 * 10242, 2)
    swapped = x.view(1, 2, 10242, 2).flip(1).reshape(1, -1, 2)
    assert not torch.allclose(model(x).mean(1), model(swapped).mean(1))


def test_ms_sit_net_windows_are_connected() -> None:
    order = _net_order(5120).numpy()
    for stage, window in enumerate(MSSiTConfig().window_size):
        tris = _get_ico_surface(4 - stage)["tris"]
        tokens = (
            order.reshape(len(tris), -1)[:, 0] // 4**stage
        )  # triangles after the merges
        windows = _window_partition(torch.from_numpy(tokens)[None, :, None], window)
        for members in windows[..., 0].numpy():
            edges: dict[tuple[int, int], list[int]] = {}
            for i, t in enumerate(tris[members]):
                for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    edges.setdefault(tuple(sorted(e)), []).append(i)
            pairs = np.array([v for v in edges.values() if len(v) == 2])
            graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(window, window))
            assert connected_components(graph, directed=False)[0] == 1


def test_ms_sit_shifted_windows_roll_every_second_block() -> None:
    config = MSSiTConfig(
        embed_dim=8, depths=(2, 2, 2, 2), num_heads=(1, 1, 1, 1), shifted_attention=True
    )
    model = config.build(n_temporal_samples=2, n_spatial_locations=2 * 10242)
    shifts = [block.shift for block in model.modules() if isinstance(block, _Block)]
    assert shifts == [0, 16, 0, 16, 0, 16, 0, 20]
