# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from neuraltrain.models import base

from . import identity


def test_identity_is_exact_time_major_passthrough() -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    output = identity.NtIdentity().build()(x)

    torch.testing.assert_close(output, x.transpose(1, 2), rtol=0, atol=0)
    assert output.shape == (2, 4, 3)
    assert output.is_contiguous()


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (1, 5, 7),
        (4, 3, 2),
    ],
)
def test_identity_preserves_batched_shape(shape: tuple[int, int, int]) -> None:
    output = identity.NtIdentity().build()(torch.randn(shape))

    assert output.shape == (shape[0], shape[2], shape[1])


def test_identity_is_parameter_free() -> None:
    model = identity.NtIdentity().build()

    assert sum(parameter.numel() for parameter in model.parameters()) == 0


def test_identity_rejects_direct_output_head() -> None:
    with pytest.raises(ValueError, match="downstream wrapper"):
        identity.NtIdentity().build(n_outputs=3)


def test_identity_builds_from_context_and_registry() -> None:
    registered = base.BaseBrainModelConfig._get_discriminated_subclasses()
    config = registered["NtIdentity"]()
    context = base.BrainModelBuildContext(
        n_spatial_locations=3,
        n_temporal_samples=5,
        n_outputs=None,
    )

    assert registered["NtIdentity"] is identity.NtIdentity
    assert isinstance(config, identity.NtIdentity)
    assert config.build_from_context(context)(torch.randn(2, 3, 5)).shape == (2, 5, 3)


def test_identity_rejects_non_batched_input() -> None:
    with pytest.raises(ValueError, match=r"\(batch, regions, time\)"):
        identity.NtIdentity().build()(torch.randn(3, 5))
