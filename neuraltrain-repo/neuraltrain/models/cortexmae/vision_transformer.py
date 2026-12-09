# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE's masked ViT encoder over flat-map clips.

Adapted from ``MaskedEncoder`` in ``src/cortex_mae/models_mae.py`` and ``Attention`` in
``src/cortex_mae/modules.py`` of https://github.com/MedARC-AI/CortexMAE at revision
``a2919e9f4018b16093c4e7b3114b814ef2132dab`` (Apache-2.0, copyright the CortexMAE
authors, MedARC), itself following timm's ``VisionTransformer`` and CAPI. The blocks are
timm's; the checkpoint's separate q, k and v projections are fused into timm's ``qkv`` at
load time (``loader.load_checkpoint``), the other tensor names follow the checkpoint.
Only the encoder is kept, with the visible patches fixed by the observed values instead
of random masking; the decoder, masking and losses are training machinery.
"""

import math

import torch
from timm.layers import LayerNorm
from timm.models import vision_transformer as timm_vit
from torch import nn
from torch.utils.checkpoint import checkpoint


class SeparablePosEmbed(nn.Module):
    """Learned temporal plus spatial position embeddings, as in MAE-ST."""

    def __init__(self, embed_dim: int, grid_size: tuple[int, int, int]) -> None:
        super().__init__()
        n_time, *spatial = grid_size
        self.weight_spatial = nn.Parameter(torch.zeros(1, math.prod(spatial), embed_dim))
        self.weight_temporal = nn.Parameter(torch.zeros(n_time, 1, embed_dim))

    def forward(self) -> torch.Tensor:
        return (self.weight_temporal + self.weight_spatial).flatten(0, 1)


class MaskedEncoder(nn.Module):
    """ViT over 3-D patches of ``(batch, 1, frames, height, width)`` clips.

    Patches without any observed value are dropped before the transformer, as
    in the authors' encoder; the others keep their raster order (time, row,
    column). Returns the patch tokens after the final norm, without the class
    token. In training, each block is recomputed in the backward pass (activation
    checkpointing), so that clips of several windows fine-tune within one GPU.
    """

    def __init__(
        self,
        img_size: tuple[int, int, int] = (16, 224, 560),
        patch_size: tuple[int, int, int] = (4, 16, 16),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = tuple(n // p for n, p in zip(img_size, patch_size, strict=True))
        self.patch_embed = nn.Linear(math.prod(patch_size), embed_dim)
        self.pos_embed = SeparablePosEmbed(embed_dim, self.grid_size)  # type: ignore[arg-type]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # timm's LayerNorm (eps 1e-6, as the authors), named: Block's default differs
        # between timm versions
        self.blocks = nn.ModuleList(
            timm_vit.Block(embed_dim, num_heads, qkv_bias=True, norm_layer=LayerNorm)
            for _ in range(depth)
        )
        self.norm = LayerNorm(embed_dim)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, 1, T, H, W)`` to ``(batch, patches, values)``, values in (t, h, w) order."""
        batch = x.shape[0]
        (n_t, n_h, n_w), (p_t, p_h, p_w) = self.grid_size, self.patch_size
        x = x.reshape(batch, n_t, p_t, n_h, p_h, n_w, p_w)
        return x.permute(0, 1, 3, 5, 2, 4, 6).reshape(batch, n_t * n_h * n_w, -1)

    def forward(self, x: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        patches = self.patchify(x * observed)
        # a patch is visible when any sample of the batch observes one of its values
        visible = self.patchify(observed).any(dim=-1).any(dim=0).nonzero().squeeze(1)
        tokens = self.patch_embed(patches) + self.pos_embed()
        tokens = tokens[:, visible]
        tokens = torch.cat([self.cls_token.expand(len(tokens), -1, -1), tokens], dim=1)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        return self.norm(tokens)[:, 1:]
