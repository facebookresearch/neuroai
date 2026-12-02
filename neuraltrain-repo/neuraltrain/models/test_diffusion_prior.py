# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import typing as tp

import pytest
import torch

from .diffusion_prior import DiffusionPrior, DiffusionPriorModel


# depth and timesteps only set loop lengths: small values cover the same code
@pytest.mark.parametrize("prior_learned_query_mode", ["pos_emb", "all_pos_emb"])
def test_diffusion_prior(prior_learned_query_mode: str) -> None:
    pytest.importorskip("dalle2_pytorch")
    batch_size, num_in_tokens, num_out_tokens, dim = 1, 257, 128, 768
    out_emb = torch.randn(batch_size, num_out_tokens, dim)
    in_emb = torch.randn(batch_size, num_in_tokens, dim)

    config_kwargs: tp.Any = {
        "depth": 2,
        "dim_head": 64,
        "prior_learned_query_mode": prior_learned_query_mode,
        "timesteps": 5,
        "cond_drop_prob": 0.2,
    }
    model = DiffusionPrior(**config_kwargs).build(
        dim=dim, num_in_tokens=num_in_tokens, num_out_tokens=num_out_tokens
    )
    assert isinstance(model, DiffusionPriorModel)

    # training mode
    model.train()
    out = model(text_embed=in_emb, image_embed=out_emb)

    assert out["pred"].shape == (batch_size, num_out_tokens, dim)
    assert out["target"].shape == (batch_size, num_out_tokens, dim)

    # testing mode
    model.eval()
    out = model(text_embed=in_emb)
    assert out.shape == (batch_size, num_out_tokens, dim)
