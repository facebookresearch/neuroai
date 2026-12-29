# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from neuralset.extractors import ChannelPositions

from . import patching
from .named import NamedTensor


def _spatial_tensor(
    signal: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> NamedTensor:
    dim_positions = {} if positions is None else {"space": positions}
    return NamedTensor(
        signal.transpose(1, 2),
        ("batch", "hidden", "space"),
        dim_positions,
    )


def test_patchifier_token_frequency() -> None:
    patchifier = patching.NonOverlapping(dim=-1, patch_size=20)

    assert patchifier.token_frequency(200.0, (8, 100)) == 10.0
    assert patchifier.token_frequency(None, (8, 100)) is None


def test_select_patches_compiles_and_matches_eager() -> None:
    patchifier = patching.NonOverlapping(dim=1, patch_size=1)
    x = torch.randn(2, 6, 8)
    eager = patchifier.select_patches(_spatial_tensor(x), "space").tensor
    compiled = torch.compile(
        lambda t: patchifier.select_patches(_spatial_tensor(t), "space").tensor
    )(x)
    torch.testing.assert_close(compiled, eager)


def test_non_overlapping_folds_members_and_averages_positions() -> None:
    patchifier = patching.NonOverlapping(dim=1, patch_size=2)
    x = torch.randn(2, 6, 8)
    positions = torch.arange(6, dtype=torch.float32).reshape(1, 6, 1).repeat(2, 1, 1)

    patches = patchifier.select_patches(_spatial_tensor(x, positions), "space")

    expected = x.transpose(1, 2).reshape(2, 8, 3, 2).permute(0, 1, 3, 2).reshape(2, 16, 3)
    torch.testing.assert_close(patches.tensor, expected)
    torch.testing.assert_close(
        patches.dim_positions["space"],
        torch.tensor([[[0.5], [2.5], [4.5]]]).repeat(2, 1, 1),
    )


class _IrregularPatches(patching.Patchifier):
    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        del positions, training
        assert dim_size == 4
        return torch.tensor([[0, 2], [1, 3]])


def test_irregular_select_patches_uses_indexed_fallback() -> None:
    patchifier = _IrregularPatches(dim=1)
    positions = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1)
    data = NamedTensor(
        torch.arange(4).reshape(1, 1, 4),
        ("batch", "hidden", "space"),
        {"space": positions},
    )

    patches = patchifier.select_patches(data, "space")

    torch.testing.assert_close(patches.tensor, torch.tensor([[[0, 1], [2, 3]]]))
    torch.testing.assert_close(
        patches.dim_positions["space"], torch.tensor([[[1.0], [2.0]]])
    )


def test_disjoint_spatial_groups_are_complete_unique_and_batched() -> None:
    patchifier = patching.NonOverlappingSpatial(dim=1, patch_size=3)
    positions = torch.tensor(
        [
            [[float(i), float(i % 2), 0.0] for i in range(10)],
            [[float(i), float(i % 3), 1.0] for i in range(10)],
        ]
    )
    positions[1, -1] = ChannelPositions.INVALID_VALUE
    indices = patchifier.patch_indices(10, positions)

    assert indices.shape == (2, 3, 3)
    for batch_idx in range(2):
        flat = indices[batch_idx].flatten()
        assert flat.unique().numel() == flat.numel()
        if batch_idx == 1:
            assert not (flat == 9).any()

    signal = torch.arange(2 * 10 * 4).reshape(2, 10, 4)
    selected = patchifier.select_patches(_spatial_tensor(signal, positions), "space")
    batch = torch.arange(2)[:, None, None]
    expected = signal[batch, indices].permute(0, 3, 2, 1).reshape(2, 12, 3)
    torch.testing.assert_close(selected.tensor, expected)
    torch.testing.assert_close(
        selected.dim_positions["space"], positions[batch, indices].mean(dim=2)
    )

    altered = signal.clone()
    altered[0, indices[0, 0, 0]] += 1
    altered_selected = patchifier.select_patches(
        _spatial_tensor(altered, positions), "space"
    )
    changed_groups = (selected.tensor[0] != altered_selected.tensor[0]).any(dim=0)
    torch.testing.assert_close(changed_groups, torch.tensor([True, False, False]))


def test_disjoint_spatial_supports_arbitrary_group_sizes_and_drops_remainder() -> None:
    positions = torch.randn(1, 11, 3)

    for patch_size in (2, 3, 4):
        patchifier = patching.NonOverlappingSpatial(dim=1, patch_size=patch_size)
        indices = patchifier.patch_indices(11, positions)

        assert indices.shape == (1, 11 // patch_size, patch_size)
        assert indices.flatten().unique().numel() == indices.numel()
        assert indices.numel() == (11 // patch_size) * patch_size


def test_disjoint_spatial_patch_size_one_keeps_final_layout() -> None:
    positions = torch.randn(1, 6, 3)
    signal = torch.randn(1, 6, 8)
    patchifier = patching.NonOverlappingSpatial(dim=1, patch_size=1)

    patches = patchifier.select_patches(_spatial_tensor(signal, positions), "space")

    assert patches.tensor.shape == (1, 8, 6)
    indices = patchifier.patch_indices(6, positions)
    batch = torch.arange(1)[:, None, None]
    torch.testing.assert_close(
        patches.dim_positions["space"], positions[batch, indices].squeeze(2)
    )


def test_subsampling_keeps_random_valid_patches_with_a_fixed_eval_draw() -> None:
    patchifier = patching.NonOverlapping(
        dim=1, patch_size=2, pos_embed=None, num_sampled_patches=3
    )
    signal = torch.randn(2, 8, 3)
    positions = torch.arange(8.0).reshape(1, 8, 1).repeat(2, 1, 3)
    positions[1, 4:] = ChannelPositions.INVALID_VALUE
    data = _spatial_tensor(signal, positions)
    every = patching.NonOverlapping(dim=1, patch_size=2, pos_embed=None)
    full = every.select_patches(data, "space")

    draws = []
    for training in (True, False, False):
        sampled = patchifier.select_patches(data, "space", training, subsample=True)
        rows = sampled.dim_indices["space"]
        assert sampled.tensor.shape == (2, 6, 3)
        torch.testing.assert_close(
            sampled.tensor, full.tensor.gather(2, rows[:, None].expand(-1, 6, -1))
        )
        assert set(rows[1, :2].tolist()) == {0, 1}, "invalid patches are drawn last"
        draws.append(rows)
    torch.testing.assert_close(draws[1], draws[2])
    kept = patchifier.select_patches(data, "space", training=True)
    torch.testing.assert_close(kept.tensor, full.tensor)
    assert patchifier.patch_shape(8) == (4, 2)
    wider = patchifier.model_copy(update={"num_sampled_patches": 5})
    assert wider.select_patches(data, "space", True, subsample=True).sizes == {
        "batch": 2,
        "hidden": 6,
        "space": 4,
    }, "a draw wider than the table keeps every patch"
    with pytest.raises(ValueError, match="embeds token slots"):
        patching.NonOverlapping(dim=1, patch_size=2, num_sampled_patches=2)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
        ),
    ],
)
def test_eval_draw_without_positions_is_the_same_on_every_device(device: str) -> None:
    patchifier = patching.NonOverlapping(
        dim=1, patch_size=2, pos_embed=None, num_sampled_patches=3
    )
    data = _spatial_tensor(torch.randn(2, 16, 3, device=device))
    rows = patchifier.select_patches(data, "space", subsample=True).dim_indices["space"]
    scores = torch.rand(2, 8, generator=torch.Generator().manual_seed(0))
    expected = scores.topk(3, dim=1, largest=False).indices
    torch.testing.assert_close(rows.cpu(), expected)
