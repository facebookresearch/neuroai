# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Residual vector quantization of reconstruction targets (BrainOmni-style).

BrainOmni (Xiao et al., 2025) tokenizes brain signals with a residual VQ and
pretrains its encoder to predict the masked tokens' codes. Here the codebooks are
fitted online on the (detached, optionally per-patch normalized) target patches
with EMA k-means updates, so no separate tokenizer stage is needed, and the
tokenizer predicts ``num_quantizers`` categorical distributions per patch.
"""

import typing as tp

import pydantic
import torch
import torch.distributed as dist
from torch import nn
from vector_quantize_pytorch import ResidualVQ
from vector_quantize_pytorch.vector_quantize_pytorch import sample_vectors_distributed

from .losses import weighted_mean


class ResidualQuantizer(pydantic.BaseModel):
    """Config for an EMA residual vector quantizer of patch targets.

    With ``mse_weight > 0`` the tokenizer also regresses the continuous target,
    adding ``mse_weight`` times its MSE to the code loss; the continuous head
    then provides the reconstruction used by metrics and monitors.

    The targets do not depend on the model, so the codebooks settle within about
    an epoch. ``freeze_after_steps`` training steps then stop their updates.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    num_quantizers: int = pydantic.Field(default=4, ge=1)
    codebook_size: int = pydantic.Field(default=512, ge=2)
    decay: float = 0.99
    kmeans_init: bool = True
    threshold_ema_dead_code: float = 2.0
    mse_weight: float = pydantic.Field(default=0.0, ge=0.0)
    freeze_after_steps: int | None = pydantic.Field(default=1000, ge=1)

    def build(self, dim: int) -> "ResidualQuantizerModule":
        return ResidualQuantizerModule(self, dim)


class ResidualQuantizerModule(nn.Module):
    """Assign codes to target patches and decode predicted code logits.

    Codebooks are buffers updated only in training mode until frozen; under DDP
    their k-means init and EMA statistics are all-reduced, so every rank keeps
    identical codebooks. While they update, the quantizer must be called on
    every rank at every step.
    """

    num_updates: torch.Tensor

    def __init__(
        self,
        config: ResidualQuantizer,
        dim: int,
    ) -> None:
        super().__init__()
        self.num_quantizers = config.num_quantizers
        self.codebook_size = config.codebook_size
        self.mse_weight = config.mse_weight
        self.freeze_after_steps = config.freeze_after_steps
        self.dim = dim
        self.rvq = ResidualVQ(
            dim=dim,
            num_quantizers=config.num_quantizers,
            codebook_size=config.codebook_size,
            decay=config.decay,
            kmeans_init=config.kmeans_init,
            threshold_ema_dead_code=config.threshold_ema_dead_code,
            commitment_weight=0.0,
        )
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self._synced = False
        self._frozen = False

    def _sync_across_ranks(self) -> None:
        # ``ResidualVQ`` only syncs codebooks if the process group exists when it
        # is built, which precedes DDP setup under Lightning.
        if self._synced or not (dist.is_initialized() and dist.get_world_size() > 1):
            return
        for layer in self.rvq.layers:
            codebook = layer._codebook
            codebook.all_reduce_fn = codebook.kmeans_all_reduce_fn = dist.all_reduce
            codebook.sample_fn = codebook.replace_sample_fn = sample_vectors_distributed
        self._synced = True

    @property
    def frozen(self) -> bool:
        limit = self.freeze_after_steps
        if not self._frozen and limit is not None:  # int() syncs: not once frozen
            self._frozen = int(self.num_updates) >= limit
        return self._frozen

    def _load_from_state_dict(self, *args: tp.Any, **kwargs: tp.Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._frozen = False

    @property
    def n_logits(self) -> int:
        return self.num_quantizers * self.codebook_size

    @property
    def output_dim(self) -> int:
        """Prediction size: code logits, then the regressed patch if any."""
        return self.n_logits + (self.dim if self.mse_weight else 0)

    @torch.no_grad()
    def encode(self, patches: torch.Tensor) -> torch.Tensor:
        """Return the ``(N, num_quantizers)`` codes of ``(N, dim)`` patches."""
        self._sync_across_ranks()
        update = self.training and not self.frozen
        if update:
            self.num_updates += 1
        self.rvq.train(update)
        x = patches[..., : self.dim].detach().float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            _, codes, _ = self.rvq(x.unsqueeze(0))
        return codes.squeeze(0)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Return the ``(..., dim)`` patches of ``(..., num_quantizers)`` codes."""
        levels = torch.arange(self.num_quantizers, device=codes.device)
        return self.rvq.project_out(self.rvq.codebooks[levels, codes].sum(dim=-2))

    def code_logits(self, pred: torch.Tensor) -> torch.Tensor:
        """Return a prediction's ``(..., num_quantizers, codebook_size)`` logits."""
        logits = pred[..., : self.n_logits]
        return logits.unflatten(-1, (self.num_quantizers, self.codebook_size))

    def regressed_patch(self, pred: torch.Tensor) -> torch.Tensor | None:
        """Return a prediction's regressed patch, if ``mse_weight`` adds one."""
        if not self.mse_weight:
            return None
        return pred[..., self.n_logits : self.n_logits + self.dim]

    def reconstruct(self, pred: torch.Tensor) -> torch.Tensor:
        """Estimate the target: the regressed patch, else the most likely codes."""
        patch = self.regressed_patch(pred)
        if patch is None:
            patch = self.decode(self.code_logits(pred).argmax(-1))
        return patch

    def loss(
        self,
        pred: torch.Tensor,
        patches: torch.Tensor,
        code_loss: nn.Module,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score ``(N, output_dim)`` predictions against ``(N, dim)`` targets.

        ``weights`` (``(N,)``, optional) turns every term into a weighted mean.
        """
        quantized = patches[..., : self.dim]
        loss = code_loss(pred[..., : self.n_logits], self.encode(quantized), weights)
        patch = self.regressed_patch(pred)
        if patch is not None:
            mse = (patch.float() - quantized.float()).pow(2).mean(dim=-1)
            loss = loss + self.mse_weight * weighted_mean(mse, weights)
        return loss
