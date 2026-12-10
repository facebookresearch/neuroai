# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Transformer of TorchTitan Llama blocks over the valid tokens."""

import typing as tp

from torch import nn

from .base import BaseModelConfig


class TitanTransformer(BaseModelConfig):
    """Stack of TorchTitan Llama blocks (RMSNorm, SwiGLU, varlen attention) then an
    RMSNorm; ``causal``: tokens attend only to themselves and earlier tokens;
    ``pos_embed``: rotary embedding of the token indices, sinusoidal embedding of the
    indices added to the tokens, or none."""

    heads: int = 8
    depth: int = 12
    causal: bool = False
    pos_embed: tp.Literal["rotary", "sinusoidal", "none"] = "rotary"

    def build(self, dim: int) -> nn.Module:
        if dim % self.heads or (self.pos_embed == "rotary" and dim // self.heads % 2):
            raise ValueError(
                f"dim ({dim}) must be divisible by heads ({self.heads}), into heads of "
                "even size with rotary pos_embed"
            )
        # deferred: torchtitan imports triton (no macOS wheels)
        from ._titan import Transformer

        return Transformer(self, dim)
