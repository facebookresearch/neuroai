# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from neuraltrain.models import base

from . import connectome


@pytest.mark.parametrize("n_regions", [1, 2, 4, 7])
def test_connectome_output_dimension(n_regions: int) -> None:
    output = connectome.NtConnectome().build()(torch.randn(3, n_regions, 8))

    assert output.shape == (3, 1, n_regions * (n_regions - 1) // 2)


def test_connectome_matches_symmetric_pearson_and_triangle_order() -> None:
    x = torch.tensor(
        [
            [
                [0.0, 1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 0.0, 4.0, 3.0],
                [4.0, 1.0, 3.0, 0.0, 2.0],
                [0.0, 2.0, 1.0, 4.0, 5.0],
            ]
        ],
        dtype=torch.float64,
    )
    reference = torch.corrcoef(x[0])
    expected = reference[
        torch.tensor([0, 0, 0, 1, 1, 2]),
        torch.tensor([1, 2, 3, 2, 3, 3]),
    ]

    output = connectome.NtConnectome().build()(x)

    torch.testing.assert_close(reference, reference.T)
    torch.testing.assert_close(output[0, 0], expected)


def test_connectome_is_finite_for_constant_regions() -> None:
    x = torch.tensor(
        [
            [
                [3.0, 3.0, 3.0, 3.0],
                [0.0, 1.0, 2.0, 3.0],
                [3.0, 1.0, 0.0, 2.0],
            ]
        ]
    )

    output = connectome.NtConnectome().build()(x)

    assert torch.isfinite(output).all()
    torch.testing.assert_close(output[0, 0, :2], torch.zeros(2))


def test_connectome_is_scale_invariant_for_tiny_nonconstant_signals() -> None:
    x = torch.tensor(
        [
            [
                [0.0, 1.0, 2.0, 3.0],
                [3.0, 1.0, 0.0, 2.0],
                [1.0, 4.0, 2.0, 0.0],
            ]
        ],
        dtype=torch.float64,
    )
    model = connectome.NtConnectome().build()

    torch.testing.assert_close(model(x * 1e-12), model(x))


def test_connectome_is_deterministic() -> None:
    x = torch.randn(2, 5, 9)
    model = connectome.NtConnectome().build()

    torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)


def test_connectome_is_parameter_free() -> None:
    model = connectome.NtConnectome().build()

    assert sum(parameter.numel() for parameter in model.parameters()) == 0


def test_connectome_rejects_direct_output_head() -> None:
    with pytest.raises(ValueError, match="downstream wrapper"):
        connectome.NtConnectome().build(n_outputs=3)


def test_connectome_builds_from_context_and_registry() -> None:
    registered = base.BaseBrainModelConfig._get_discriminated_subclasses()
    config = registered["NtConnectome"]()
    context = base.BrainModelBuildContext(
        n_spatial_locations=4,
        n_temporal_samples=6,
        n_outputs=None,
    )

    assert registered["NtConnectome"] is connectome.NtConnectome
    assert isinstance(config, connectome.NtConnectome)
    assert config.build_from_context(context)(torch.randn(2, 4, 6)).shape == (2, 1, 6)


def test_connectome_rejects_non_batched_input() -> None:
    with pytest.raises(ValueError, match=r"\(batch, regions, time\)"):
        connectome.NtConnectome().build()(torch.randn(3, 5))
