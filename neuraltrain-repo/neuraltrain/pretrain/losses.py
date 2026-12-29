# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruction losses for continuous patch targets."""

import math
import typing as tp

import pydantic
import torch
from torch import nn

from neuraltrain.losses import BaseLoss


def weighted_mean(values: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
    """Mean of ``(N,)`` values, weighted by ``(N,)`` non-negative weights if given."""
    if weights is None:
        return values.mean()
    weights = weights.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp(min=1e-6)


class _SpectralLoss(nn.Module):
    def __init__(self, exponent: float, log_mag_weight: float, eps: float) -> None:
        super().__init__()
        self.exponent = exponent
        self.log_mag_weight = log_mag_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n = pred.shape[-1]
        # cuFFT in half precision only supports power-of-two lengths.
        p = torch.fft.rfft(pred.float(), dim=-1, norm="ortho")
        t = torch.fft.rfft(target.float(), dim=-1, norm="ortho")
        n_bins = p.shape[-1]
        # Each non-DC, non-Nyquist rFFT bin stands for two conjugate coefficients.
        mult = torch.full((n_bins,), 2.0, device=p.device)
        mult[0] = 1.0
        if n % 2 == 0:
            mult[-1] = 1.0
        bins = torch.arange(n_bins, device=p.device).clamp(min=1).float()
        weight = bins**self.exponent
        weight = weight * n / (mult * weight).sum()
        loss = (mult * weight * (p - t).abs().pow(2)).sum(-1).mean() / n
        if self.log_mag_weight:
            log_p = torch.log(p.abs() + self.eps)
            log_t = torch.log(t.abs() + self.eps)
            loss = loss + self.log_mag_weight * (log_p - log_t).abs().mean()
        return loss


class SpectralLoss(BaseLoss):
    """Frequency-weighted MSE on the last-axis rFFT, plus a log-magnitude term.

    The squared error of each frequency bin is weighted by ``bin ** exponent``
    (DC shares the first bin's weight), normalized so that white-noise errors
    keep the MSE scale: ``exponent=1`` roughly whitens a 1/f spectrum. The
    optional phase-invariant ``log_mag_weight`` term penalizes the per-bin
    log-amplitude mismatch, which counters MSE's over-smoothed predictions.
    ``exponent=0`` and ``log_mag_weight=0`` reduce exactly to ``MSELoss``.
    """

    exponent: float = 1.0
    log_mag_weight: float = 0.0
    eps: float = 1e-3

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _SpectralLoss(self.exponent, self.log_mag_weight, self.eps)


class _BrainOmniLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # cuFFT in half precision only supports power-of-two lengths.
        pred, target = pred.float(), target.float()
        time_loss = (pred - target).abs().mean()

        n = pred.shape[-1]
        p = pred - pred.mean(dim=-1, keepdim=True)
        t = target - target.mean(dim=-1, keepdim=True)
        cov = (p * t).sum(-1) / (n - 1)
        sigma = pred.std(dim=-1) * target.std(dim=-1) + 1e-6
        pcc = (cov / sigma).mean()

        window = torch.hamming_window(n, device=pred.device)
        p_fft = torch.fft.rfft(window * pred, dim=-1, norm="ortho")
        t_fft = torch.fft.rfft(window * target, dim=-1, norm="ortho")
        amp_loss = (p_fft.abs() - t_fft.abs()).abs().mean()
        phase_loss = (p_fft.angle() - t_fft.angle()).abs().mean()
        return time_loss + torch.exp(-pcc) + amp_loss + 0.5 * phase_loss


class BrainOmniLoss(BaseLoss):
    """BrainTokenizer reconstruction loss from BrainOmni (Xiao et al., 2025).

    ``L1 + exp(-pearson) + L1(|FFT|) + 0.5 * L1(angle(FFT))`` over the last axis,
    with the FFT taken after a Hamming window. The pearson correlation is averaged
    over rows. BrainOmni's VQ commitment term does not apply here.
    """

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _BrainOmniLoss()


class _CodeCrossEntropyLoss(nn.Module):
    def __init__(self, normalize: bool, weight: float, label_smoothing: float) -> None:
        super().__init__()
        self.normalize = normalize
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        codes: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_levels = codes.shape[-1]
        logits = logits.float().unflatten(-1, (n_levels, -1))
        loss = nn.functional.cross_entropy(
            logits.flatten(0, -2),
            codes.flatten(),
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        loss = weighted_mean(loss.reshape(codes.shape).mean(dim=-1), weights)
        if self.normalize:
            loss = loss / math.log(logits.shape[-1])
        return self.weight * loss


class CodeCrossEntropyLoss(BaseLoss):
    """Cross-entropy on residual-VQ codes, averaged over quantizer levels.

    Takes ``(N, levels * codebook_size)`` logits and ``(N, levels)`` codes, as produced by
    a tokenizer with a :class:`~neuraltrain.pretrain.quantization.ResidualQuantizer`.
    ``normalize`` divides by the chance-level loss ``log(codebook_size)``, so that the
    loss starts near 1 whatever the codebook size, like MSE on normalized targets.
    ``weight`` then scales it against the other modalities' losses. Optional ``(N,)``
    per-row weights make the loss a weighted mean over rows.
    """

    normalize: bool = False
    weight: float = pydantic.Field(default=1.0, gt=0.0)
    label_smoothing: float = pydantic.Field(default=0.0, ge=0.0, lt=1.0)

    def build(self, **kwargs: tp.Any) -> nn.Module:
        return _CodeCrossEntropyLoss(self.normalize, self.weight, self.label_smoothing)
