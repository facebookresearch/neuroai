# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MS-SiT (Multiscale Surface Vision Transformer) model.

Implements the Multiscale Surface Vision Transformer of Dahan, Simon, et al.
"The Multiscale Surface Vision Transformer." MIDL 2024.  See
https://arxiv.org/abs/2303.11909

The network is adapted from ``models/ms_sit.py`` of
https://github.com/metrics-lab/surface-vision-transformers at revision
``377e5dd9fddb59344d673281e28d7bea13c305e3`` (copyright the authors, no license
stated): the classes ``MSSiT``, ``BasicLayer``, ``SwinTransformerBlock``,
``WindowAttention``, ``PatchMerging`` and ``MLP``, and the functions
``window_partition`` and ``window_reverse``.  The patches are SiT's
(:class:`~neuraltrain.models.sit.Tokenizer`).
"""

import typing as tp

import numpy as np
import torch
from einops.layers.torch import Rearrange
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth

from .base import BaseBrainModelConfig
from .common import get_1d_sincos_pos_embed
from .sit import _N_VERTICES_TO_DENSITY, Density, TokenizerConfig

# The 20 faces of MNE's icosahedron as the 5 strips of its net (a cap face, two band
# faces, a cap face): 4 consecutive faces are connected.
_NET_FACE_ORDER = (2, 11, 12, 18, 3, 13, 14, 19, 4, 5, 6, 15, 0, 7, 8, 16, 1, 9, 10, 17)


def _net_order(n_triangles: int) -> torch.Tensor:
    """Triangles of a subdivided MNE icosahedron, face by face in the net order.

    MNE numbers the children of triangle ``t`` from ``4t`` to ``4t + 3``, so the
    triangles inside face ``f`` are one block of ``n_triangles / 20``; the order
    keeps each block, and with it every coarser triangle's children, together.
    """
    block = n_triangles // 20
    return torch.cat([torch.arange(f * block, (f + 1) * block) for f in _NET_FACE_ORDER])


def _window_partition(
    x: torch.Tensor, window_size: int, strided: bool = False
) -> torch.Tensor:
    """``(B, L, C)`` cut into ``(B * L / window_size, window_size, C)`` windows of
    consecutive tokens.

    With ``strided``, as in the authors' released code, the sequence is first
    transposed as a ``(L / window_size, window_size)`` grid, so that a window
    takes tokens ``window_size`` apart.
    """
    if strided:
        batch, length, dim = x.shape
        x = x.view(batch, length // window_size, window_size, dim).transpose(1, 2)
    return x.reshape(-1, window_size, x.shape[-1])


def _window_reverse(windows: torch.Tensor, length: int) -> torch.Tensor:
    """Windows back to ``(B, L, C)``, in window order: the inverse of
    :func:`_window_partition` for consecutive windows.  As in the authors' code,
    a strided partition is not undone (a token receives the attention output of
    another token)."""
    return windows.reshape(-1, length, windows.shape[-1])


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class _WindowAttention(nn.Module):
    """Self-attention inside each window, with a relative position bias.

    The authors' code computes an output projection but discards it, so there
    is none.
    """

    relative_position_index: torch.Tensor

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool,
        qk_scale: float | None,
        attention_dropout: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5 if qk_scale is None else qk_scale
        self.attention_dropout = attention_dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(2 * window_size - 1, num_heads)
        )
        coords = torch.arange(window_size)
        self.register_buffer(
            "relative_position_index",
            coords[:, None] - coords[None, :] + window_size - 1,
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, dim // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        # (num_heads, window_size, window_size)
        bias = self.relative_position_bias_table[self.relative_position_index]
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.permute(2, 0, 1).unsqueeze(0),
            dropout_p=self.attention_dropout if self.training else 0.0,
            scale=self.scale,
        )
        return x.transpose(1, 2).reshape(batch, length, dim)


class _Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        drop_path: float,
        config: "MSSiTConfig",
        shift: int = 0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.strided = config.window_order == "released"
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attention = _WindowAttention(
            dim,
            window_size,
            num_heads,
            config.qkv_bias,
            config.qk_scale,
            config.attention_dropout,
        )
        self.drop_path: nn.Module = (
            StochasticDepth(drop_path, "row") if drop_path > 0 else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim, int(dim * config.mlp_ratio), config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # the authors' shifted windows: roll the sequence, unless one window covers it
        roll = self.shift if x.shape[1] > self.window_size else 0
        if roll:
            h = torch.roll(h, roll, dims=1)
        h = _window_reverse(
            self.attention(_window_partition(h, self.window_size, self.strided)),
            x.shape[1],
        )
        if roll:
            h = torch.roll(h, -roll, dims=1)
        x = x + self.drop_path(h)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _PatchMerging(nn.Module):
    """Concatenates every 4 consecutive tokens, then halves their width."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.merging = Rearrange("b (v h) n -> b v (h n)", h=4)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduction(self.norm(self.merging(x)))


class _Stage(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        drop_paths: list[float],
        merge: bool,
        config: "MSSiTConfig",
    ) -> None:
        super().__init__()
        shift = (
            window_size // config.window_size_factor if config.shifted_attention else 0
        )
        self.blocks = nn.ModuleList(
            [
                _Block(dim, num_heads, window_size, p, config, shift if i % 2 else 0)
                for i, p in enumerate(drop_paths)
            ]
        )
        self.downsample = _PatchMerging(dim) if merge else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x if self.downsample is None else self.downsample(x)


class MSSiTConfig(BaseBrainModelConfig):
    """MS-SiT (Multiscale Surface Vision Transformer) encoder configuration [1].

    A Swin Transformer on the sphere.  The tokens are SiT's patches
    (:class:`~neuraltrain.models.sit.Tokenizer`): the vertices inside each
    triangle of an icosphere, with the frames as channels.  Each stage attends
    within windows of tokens, then merges every 4 consecutive tokens and
    doubles the width.  MNE's icospheres number the children of triangle ``t``
    from ``4t`` to ``4t + 3``, so 4 consecutive patches tile one triangle of the
    coarser icosphere.  With ``window_order="net"``, the tokens keep that
    nesting with the 20 icosahedron faces taken strip by strip as in the
    icosahedron's net (:func:`_net_order`), and a window is a block of
    consecutive tokens: each window is one connected region, an icosphere-1
    triangle, an icosahedron face, a strip of 4 faces, then the hemisphere.
    The authors' model reads one hemisphere: the hemispheres go through it as
    separate items of the batch, with shared weights.  It is headless: pooling
    and the output head belong to a downstream wrapper.

    Input ``(batch, 2 * n_vertices, n_frames)``: both hemispheres of
    fsaverage5 or fsaverage6 (``n_vertices`` = 10,242 or 40,962), left first.
    Output: each hemisphere's final tokens after the final norm, from 5,120
    patches of 6 (fsaverage5) or 15 (fsaverage6) vertices to the 80 triangles
    of icosphere 1.  By default the hemispheres follow each other,
    ``(batch, 160, 768)``, left first; with ``concat_hemispheres=True`` each
    left token is concatenated with the right token of the same triangle,
    ``(batch, 80, 1536)``.  A mean over the tokens of the default output does
    not change when the hemispheres are swapped: a readout that pools them
    needs ``concat_hemispheres=True``.

    The defaults are the authors' MS-SiT (``config/MS-SiT/training/hparams.yml``
    and ``tools/train.py``).  As in their code, the attention has no output
    projection, and ``qk_scale=1`` (their ``qk_scale=True``) leaves the
    attention logits unscaled.  Their ``window_partition`` transposes the
    sequence before cutting it (``window_order="released"``, the default), so
    that a window takes tokens 64 apart, spread over the hemisphere.

    Parameters
    ----------
    tokenizer_config :
        SiT's patches.  The mesh is read from the data at build time; the grid
        of each stage must hold a multiple of its window, and the first one
        a multiple of ``4 ** (len(depths) - 1)`` patches.
    embed_dim :
        Width of the first stage, doubled by each patch merging.
    depths :
        Transformer blocks per stage.
    num_heads :
        Attention heads per stage.
    window_size :
        Tokens per attention window, per stage (by default the last stage
        attends over all its 80 tokens).
    mlp_ratio :
        Hidden width of the MLPs, relative to the stage's width.
    qkv_bias :
        Whether the query, key and value projection has a bias.
    qk_scale :
        Scale of the attention logits; ``None`` for ``head_dim ** -0.5``.
    dropout :
        Dropout of the patch embedding and the MLPs.
    attention_dropout :
        Dropout of the attention weights.
    drop_path_rate :
        Stochastic depth of the last block, increasing linearly from 0 over
        the blocks.
    window_order :
        ``"released"``: the authors' released windows, tokens a fixed stride
        apart in MNE's triangle order (:func:`_window_partition`); ``"net"``:
        blocks of consecutive tokens in :func:`_net_order`, each window one
        connected region of the hemisphere.
    shifted_attention :
        Shift the windows of every second block by ``window_size //
        window_size_factor`` tokens, as the authors' ``MSSiT_shifted`` (off in
        their configuration).
    window_size_factor :
        Divides the window size into the shift.
    position_embedding :
        ``"none"`` (the authors' configuration) or ``"sin-cos"``: fixed 1-D
        sinusoidal codes of the patch index in MNE's order, as SiT's, added to
        the patch embeddings after their norm.
    concat_hemispheres :
        Concatenate each left-hemisphere token with the right-hemisphere token
        of the same triangle along features, instead of following the left
        tokens with the right ones.

    References
    ----------
    [1] Dahan, Simon, et al. "The Multiscale Surface Vision Transformer."
        MIDL 2024.  See https://arxiv.org/abs/2303.11909
    """

    tokenizer_config: TokenizerConfig = TokenizerConfig(grid_resolution=Density.FS4)
    embed_dim: int = 96
    depths: tuple[int, ...] = (2, 2, 6, 2)
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    window_size: tuple[int, ...] = (64, 64, 64, 80)
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    qk_scale: float | None = 1.0
    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path_rate: float = 0.1
    window_order: tp.Literal["released", "net"] = "released"
    shifted_attention: bool = False
    window_size_factor: int = 4
    position_embedding: tp.Literal["none", "sin-cos"] = "none"
    concat_hemispheres: bool = False

    def build(
        self,
        n_temporal_samples: int,
        mesh: str | None = None,
        n_spatial_locations: int | None = None,
    ) -> nn.Module:
        """Build an MS-SiT from context-named parameters.

        As for :class:`~neuraltrain.models.sit.SiTConfig`, the mesh is read from
        ``mesh`` (e.g. ``"FS6"``) or else from ``n_spatial_locations``, the
        vertex count of both hemispheres (20,484 for fsaverage5), and
        ``n_temporal_samples`` (fMRI TRs) are the channels of each patch.
        """
        if mesh is None and n_spatial_locations is not None:
            density = _N_VERTICES_TO_DENSITY.get(n_spatial_locations)
            if density is None:
                raise ValueError(
                    f"{n_spatial_locations} input vertices match no fsaverage mesh"
                )
            mesh = density.name
        config = self
        if mesh is not None:
            update = {"mesh_resolution": Density[mesh]}
            tokenizer_config = self.tokenizer_config.model_copy(update=update)
            config = self.model_copy(update={"tokenizer_config": tokenizer_config})
        return MSSiT(config, n_frames=n_temporal_samples)


class MSSiT(nn.Module):
    """MS-SiT encoder [1]; see :class:`MSSiTConfig`.

    References
    ----------
    [1] Dahan, Simon, et al. "The Multiscale Surface Vision Transformer."
        MIDL 2024.  See https://arxiv.org/abs/2303.11909
    """

    token_order: torch.Tensor
    output_order: torch.Tensor
    pos_embed: torch.Tensor | None

    def __init__(self, config: MSSiTConfig, n_frames: int) -> None:
        super().__init__()
        self.tokenizer = config.tokenizer_config.build(n_frames=n_frames)
        n_patches = self.tokenizer.n_patches_per_hemi
        self.n_hemis = self.tokenizer.n_patches_sampling_grid // n_patches
        n_stages = len(config.depths)
        if not len(config.num_heads) == len(config.window_size) == n_stages:
            raise ValueError("depths, num_heads and window_size need one value per stage")
        if n_patches % 4 ** (n_stages - 1):
            raise ValueError(
                f"{n_patches} patches do not merge by 4 over {n_stages} stages"
            )
        for stage, window in enumerate(config.window_size):
            if (n_patches // 4**stage) % window:
                raise ValueError(
                    f"Stage {stage} has {n_patches // 4**stage} tokens, not a "
                    f"multiple of its window of {window}"
                )
        # token order inside each hemisphere, and back to MNE's order at the output
        n_out = n_patches // 4 ** (n_stages - 1)
        net = config.window_order == "net"
        order = _net_order(n_patches) if net else torch.arange(n_patches)
        back = torch.argsort(_net_order(n_out)) if net else torch.arange(n_out)
        self.register_buffer("token_order", order, persistent=False)
        self.register_buffer("output_order", back, persistent=False)
        self.to_patch_embedding = nn.Sequential(
            Rearrange("b c n v -> b n (v c)"),
            nn.Linear(self.tokenizer.n_vertices * n_frames, config.embed_dim),
        )
        self.pre_norm = nn.LayerNorm(config.embed_dim)
        pos_embed: torch.Tensor | None = None
        if config.position_embedding == "sin-cos":
            index = np.arange(n_patches, dtype=np.float32)
            codes = get_1d_sincos_pos_embed(config.embed_dim, index)
            pos_embed = torch.from_numpy(codes).float().unsqueeze(0)
        self.register_buffer("pos_embed", pos_embed, persistent=False)
        self.pos_dropout = nn.Dropout(config.dropout)
        drop_paths = torch.linspace(0, config.drop_path_rate, sum(config.depths)).tolist()
        self.layers = nn.ModuleList()
        for stage, depth in enumerate(config.depths):
            first = sum(config.depths[:stage])
            self.layers.append(
                _Stage(
                    config.embed_dim * 2**stage,
                    config.num_heads[stage],
                    config.window_size[stage],
                    drop_paths[first : first + depth],
                    merge=stage < n_stages - 1,
                    config=config,
                )
            )
        self.num_features = config.embed_dim * 2 ** (n_stages - 1)
        self.norm = nn.LayerNorm(self.num_features)
        self.concat_hemispheres = config.concat_hemispheres
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.tokenizer(x)  # (B, T, n_hemis * n_patches, n_vertices)
        batch, n_frames, _, n_vertices = patches.shape
        # one hemisphere per item: (B * n_hemis, T, n_patches, n_vertices)
        patches = patches.view(batch, n_frames, self.n_hemis, -1, n_vertices)
        x = self.to_patch_embedding(patches.transpose(1, 2).flatten(0, 1))
        x = self.pre_norm(x)  # patches in MNE's order
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_dropout(x[:, self.token_order])
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x[:, self.output_order]).reshape(
            batch, self.n_hemis, -1, self.num_features
        )
        if self.concat_hemispheres:  # (B, n_tokens, n_hemis * width)
            return x.transpose(1, 2).flatten(2)
        return x.flatten(1, 2)
