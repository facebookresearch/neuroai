# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-JEPA's pretrained target encoder for downstream feature extraction.

This implementation retains only the checkpoint-compatible ep300 ViT-B target
encoder: Brain-JEPA's patch and positional embeddings around timm's standard
transformer blocks, whose parameter names match the checkpoint. JEPA
pretraining, masking, the predictor, and EMA training machinery are
intentionally not included. The adapted code is under CC BY-NC 4.0 (I-JEPA, through
Brain-JEPA); ``NtBrainJepaVitB`` in ``model.py`` gives its sources.
"""

import math
from functools import partial

import numpy as np
import torch
from timm.models import vision_transformer as timm_vit
from torch import nn


class GradTs_2dPE(nn.Module):
    """Brain-JEPA gradient-and-time positional encoding."""

    def __init__(
        self,
        in_chan,
        embed_dim,
        grid_size,
    ) -> None:
        super().__init__()
        assert embed_dim % 2 == 0
        self.grid = self.get_grid(grid_size)
        self.emb_h = nn.Parameter(
            torch.zeros(grid_size[0] * grid_size[1], embed_dim // 2),
            requires_grad=False,
        )
        pos_emb_h = self.get_1d_sincos_pos_embed_from_grid(embed_dim // 2, self.grid[0])
        self.emb_h.data.copy_(torch.from_numpy(pos_emb_h).float())

        self.predictor_pos_embed_proj = nn.Linear(in_chan, embed_dim // 2)

    @staticmethod
    def get_grid(grid_size):
        grid_h = np.arange(grid_size[0], dtype=float)
        grid_w = np.arange(grid_size[1], dtype=float)
        grid = np.meshgrid(grid_w, grid_h)
        grid = np.stack(grid, axis=0)
        return grid.reshape([2, 1, grid_size[0], grid_size[1]])

    @staticmethod
    def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
        assert embed_dim % 2 == 0
        omega = np.arange(embed_dim // 2, dtype=float)
        omega /= embed_dim / 2.0
        omega = 1.0 / 10000**omega
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    def time_embedding(self, n_time_patches):
        """Sin/cos embedding of the temporal patch index, tiled over ROIs.

        Positions covered by the checkpoint's stored table are sliced from it
        (it differs from a fresh float64 computation by ~1e-5); positions
        beyond it come from the same fixed formula.
        """
        n_rois, n_stored = self.grid.shape[-2:]
        table = self.emb_h.reshape(n_rois, n_stored, -1)
        if n_time_patches > n_stored:
            grid = self.get_grid((n_rois, n_time_patches))
            dim = self.emb_h.shape[1]
            emb_h = self.get_1d_sincos_pos_embed_from_grid(dim, grid[0])
            extra = torch.from_numpy(emb_h).to(self.emb_h)
            extra = extra.reshape(n_rois, n_time_patches, -1)[:, n_stored:]
            table = torch.cat([table, extra], dim=1)
        return table[:, :n_time_patches].reshape(n_rois * n_time_patches, -1)

    def forward(self, gradient, n_time_patches):
        gradient_pos_embed = self.predictor_pos_embed_proj(gradient)
        emb_w = gradient_pos_embed.squeeze(0).repeat_interleave(n_time_patches, dim=0)
        span = (emb_w.max() - emb_w.min()).clamp_min(torch.finfo(emb_w.dtype).eps)
        emb_w = (emb_w - emb_w.min()) / span * 2 - 1
        emb_h = self.time_embedding(n_time_patches)
        return torch.cat([emb_h, emb_w], dim=1).unsqueeze(0)


class PatchEmbed(nn.Module):
    """Brain-JEPA's one-ROI-by-16-frame patch embedding."""

    def __init__(self, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            1, embed_dim, kernel_size=(1, patch_size), stride=(1, patch_size)
        )

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Checkpoint-compatible Brain-JEPA ep300 ViT-B target encoder.

    ``gradient_pos_embed`` is the ``(1, n_rois, 30)`` gradient mapping;
    ``n_frames`` sets the stored time-embedding grid (160 in the checkpoint).
    """

    def __init__(
        self,
        gradient_pos_embed,
        n_frames=160,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(patch_size, embed_dim)
        self.register_buffer("gradient_pos_embed", gradient_pos_embed)
        self.pos_embed_proj = GradTs_2dPE(
            gradient_pos_embed.shape[-1],
            embed_dim,
            (gradient_pos_embed.shape[1], n_frames // patch_size),
        )
        self.blocks = nn.ModuleList(
            [
                timm_vit.Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=4,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.init_std = 0.02
        self.apply(self._init_weights)
        self.fix_init_weight()

    def fix_init_weight(self):
        for layer_id, layer in enumerate(self.blocks):
            scale = math.sqrt(2.0 * (layer_id + 1))
            layer.attn.proj.weight.data.div_(scale)
            layer.mlp.fc2.weight.data.div_(scale)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        n_time_patches = x.shape[-1] // self.patch_embed.patch_size
        x = self.patch_embed(x)
        x = x + self.pos_embed_proj(self.gradient_pos_embed, n_time_patches)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
