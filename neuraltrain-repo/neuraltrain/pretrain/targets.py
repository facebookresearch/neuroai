# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math
import typing as tp

import pydantic
import torch
import torch.distributed as dist
from exca import helpers
from torch import nn

from neuraltrain.losses import BaseLoss
from neuraltrain.metrics import BaseMetric
from neuraltrain.metrics.base import BaseTorchMetric
from neuraltrain.models import base as model_base
from neuraltrain.models.common import Mlp

from .quantization import ResidualQuantizer
from .utils import FeatureSpec


def patch_moments(
    tensor: torch.Tensor, present: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance over the last axis of ``tensor`` (its ``present`` members, if
    given), kept."""
    if present is None:
        return tensor.mean(dim=-1, keepdim=True), tensor.var(
            dim=-1, keepdim=True, unbiased=False
        )
    count = present.sum(dim=-1, keepdim=True).clamp(min=1)
    mean = tensor.sum(dim=-1, keepdim=True) / count
    var = ((tensor - mean) * present).pow(2).sum(dim=-1, keepdim=True) / count
    return mean, var


class TargetOutput(tp.TypedDict):
    """One target's output for one modality and masking strategy.

    ``pred`` holds the masked tokens only, ``(n_masked, n_outputs)``; ``target`` (the
    target's, :meth:`TargetModule.target`) and ``mask`` are dense over ``(batch,
    *positions)``; ``weight`` the tokens' loss weights (:meth:`TargetModule.token_weights`);
    ``target_mask`` the patch members its loss reads (:meth:`TargetModule.target_mask`);
    ``dim_indices`` the patches' (:attr:`NamedTensor.dim_indices`).
    """

    pred: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    weight: torch.Tensor | None
    target_mask: torch.Tensor | None
    dim_indices: dict[str, torch.Tensor]


class TargetLoss(tp.NamedTuple):
    """A target's ``loss`` on a batch, the ``coverage`` of its examples (the fraction
    with a scored token), and the ``pred`` and ``target`` its metrics compare."""

    loss: torch.Tensor
    coverage: torch.Tensor
    pred: torch.Tensor
    target: torch.Tensor


class Target(helpers.DiscriminatedModel, discriminator_key="name"):
    """What a tokenizer predicts of its modality's patches: ``head`` projects the decoder
    tokens to the target's outputs (as the tokenizer's ``input_proj``, reversed), scored
    by a loss of its own, ``weight`` times it in the modality's term, and by logged
    ``metrics``."""

    weight: float = pydantic.Field(default=1.0, gt=0.0)
    head: model_base.BaseModelConfig = pydantic.Field(default_factory=Mlp)
    metrics: list[BaseMetric] = pydantic.Field(default_factory=list)

    def build(self, spec: FeatureSpec, patch_dim: int) -> "TargetModule":
        """Module for the patches of ``patch_dim`` members of a modality of ``spec``."""
        raise NotImplementedError

    def metric_configs(self, spec: FeatureSpec) -> list[BaseMetric]:
        """The metrics logged for a modality of ``spec``."""
        return self.metrics


class TargetModule(nn.Module):
    """Module of a :class:`Target`, predicted by ``n_outputs`` per token."""

    def __init__(self, weight: float, n_outputs: int) -> None:
        super().__init__()
        self.weight = weight
        self.n_outputs = n_outputs

    def target(self, patches: torch.Tensor) -> torch.Tensor:
        """The target ``(batch, *positions, ...)`` of the detached ``(batch, *positions,
        hidden)`` patches."""
        raise NotImplementedError

    def target_mask(self, patches: torch.Tensor) -> torch.Tensor | None:
        """The members of the patches the loss reads, None for all."""
        return None

    def token_weights(
        self, patches: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor | None:
        """``(batch, *positions)`` loss weights of the ``valid`` tokens of the patches,
        None for 1."""
        return None

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        """The term of this target's output ``out`` (``outputs``: those of the
        modality's targets, by name), None without a token to score."""
        raise NotImplementedError

    def decode(self, pred: torch.Tensor) -> torch.Tensor:
        """Predictions ``(n_masked, n_outputs)`` in the space of the target."""
        return pred


class Reconstruction(Target):
    """The continuous patch, per patch normalized (MAE-style) with ``normalization``,
    trained with ``loss``. With ``ignore_zeros``, exactly-zero members (padding, the
    fMRI medial wall) stay out of the normalization, the loss and the metrics."""

    normalization: bool = False
    ignore_zeros: bool = False
    loss: BaseLoss

    def build(self, spec: FeatureSpec, patch_dim: int) -> "ReconstructionModule":
        _check_kind(self, spec, "continuous")
        return ReconstructionModule(self, patch_dim)


def _check_kind(target: Target, spec: FeatureSpec, kind: str) -> None:
    if spec.kind != kind:
        raise ValueError(
            f"{type(target).__name__} predicts {kind} modalities, not {spec.kind} ones "
            "(Reconstruction or Codes for continuous ones, Classes for categorical ones)"
        )


class ReconstructionModule(TargetModule):
    def __init__(self, config: Reconstruction, n_outputs: int) -> None:
        super().__init__(config.weight, n_outputs)
        self.normalization = config.normalization
        self.ignore_zeros = config.ignore_zeros
        self.loss_fn = config.loss.build()

    def target_mask(self, patches: torch.Tensor) -> torch.Tensor | None:
        return patches.ne(0) if self.ignore_zeros else None

    def target(self, patches: torch.Tensor) -> torch.Tensor:
        if not self.normalization:
            return patches
        present = self.target_mask(patches)
        mean, var = patch_moments(patches, present)
        normalized = (patches - mean) / (var + 1e-6).sqrt()
        return normalized if present is None else normalized * present

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        selected = self.select(out)
        if selected is None:
            return None
        pred, target, coverage = selected
        return TargetLoss(self.loss_fn(pred, target), coverage, pred, target)

    def select(
        self, out: TargetOutput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """``(pred, target, coverage)`` of the masked tokens, ``(N, D)``, or ``(K, 1)``
        over the K members of a ``target_mask``; None without any (e.g. a modality that
        a ``ModalityMask`` leaves fully visible)."""
        pred, mask = out["pred"], out["mask"]
        if not mask.any():
            return None
        target = out["target"][mask]
        coverage = mask.reshape(len(mask), -1).any(dim=1).float().mean()
        if out["target_mask"] is None:
            return pred, target, coverage
        kept = out["target_mask"][mask]
        if not kept.any():
            return None
        return pred[kept][:, None], target[kept][:, None], coverage


def band_scale(
    x: torch.Tensor, edges: torch.Tensor, gains: torch.Tensor, frequency: float
) -> torch.Tensor:
    """``x`` with the spectrum of its last axis (sampled at ``frequency`` Hz) scaled by
    one gain per band, ``edges`` (Hz) splitting it from 0 Hz to Nyquist."""
    n_times = x.shape[-1]
    freqs = torch.fft.rfftfreq(n_times, d=1 / frequency, device=x.device)
    spectrum = torch.fft.rfft(x.float(), dim=-1)
    spectrum = spectrum * gains[torch.bucketize(freqs, edges, right=True)]
    return torch.fft.irfft(spectrum, n=n_times, dim=-1).to(x.dtype)


def equal_band_gains(
    x: torch.Tensor, edges: torch.Tensor, frequency: float
) -> torch.Tensor:
    """Gains for :func:`band_scale` giving each band of ``edges`` the same share of the
    power of ``x`` ``(..., time)``, its total power kept."""
    n_times = x.shape[-1]
    freqs = torch.fft.rfftfreq(n_times, d=1 / frequency, device=x.device)
    spectrum = torch.fft.rfft(x.float(), dim=-1).reshape(-1, len(freqs))
    power = spectrum.abs().pow(2).sum(0)
    power[1 : (n_times + 1) // 2] *= 2  # the negative frequencies
    bands = power.new_zeros(len(edges) + 1)
    bands.index_add_(0, torch.bucketize(freqs, edges, right=True), power)
    return (bands.sum() / len(bands) / bands.clamp(min=1e-12)).sqrt()


class BandEqualizedReconstruction(Reconstruction):
    """The patch of a ``(channels, time)`` modality patched along time only (each token
    holding a few samples of every channel), whose ``loss`` weighs the frequency bands
    of the windows' residual equally: the target and the prediction of each window with
    all its tokens masked (e.g. by a ``ModalityMask``) get one gain per band (``edges``,
    Hz, from 0 Hz to Nyquist) on their spectrum, set on each batch so that every band
    holds the same share of the targets' power (:func:`equal_band_gains`); other windows
    are left out. The metrics compare the filtered signals."""

    edges: list[float]

    @pydantic.model_validator(mode="after")
    def _bands(self) -> "BandEqualizedReconstruction":
        if sorted(self.edges) != self.edges:
            raise ValueError(f"edges must increase, got {self.edges}")
        if self.normalization:
            raise ValueError(
                "BandEqualizedReconstruction filters windows, not normalized patches"
            )
        return self

    def build(
        self, spec: FeatureSpec, patch_dim: int
    ) -> "BandEqualizedReconstructionModule":
        _check_kind(self, spec, "continuous")
        shape = spec.shape or ()
        if len(shape) != 2 or spec.frequency is None or patch_dim % shape[0]:
            raise ValueError(
                "BandEqualizedReconstruction needs a (channels, time) modality with a sampling "
                f"frequency, its tokens holding samples of every channel, got {spec} and "
                f"{patch_dim} patch members"
            )
        return BandEqualizedReconstructionModule(
            self, patch_dim, shape[0], spec.frequency
        )


class BandEqualizedReconstructionModule(ReconstructionModule):
    edges: torch.Tensor

    def __init__(
        self,
        config: BandEqualizedReconstruction,
        patch_dim: int,
        n_channels: int,
        frequency: float,
    ) -> None:
        super().__init__(config, patch_dim)
        self.n_channels = n_channels
        self.frequency = frequency
        self.register_buffer("edges", torch.tensor(config.edges), persistent=False)

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        mask = out["mask"]
        full = mask.all(dim=1)
        if not full.any():
            return None
        pred = out["target"].new_zeros(out["target"].shape)
        pred[mask] = out["pred"].to(pred.dtype)
        target_mask = out["target_mask"]
        target = out["target"][full]
        gains = equal_band_gains(self._windows(target), self.edges, self.frequency)
        selected = self.select(
            {
                **out,
                "pred": self._filter(pred[full], gains)[mask[full]],
                "target": self._filter(target, gains),
                "mask": mask[full],
                "target_mask": None if target_mask is None else target_mask[full],
            }
        )
        if selected is None:
            return None
        pred, target, _ = selected
        return TargetLoss(self.loss_fn(pred, target), full.float().mean(), pred, target)

    def _windows(self, tokens: torch.Tensor) -> torch.Tensor:
        """Windows ``(windows, channels, time)`` of tokens ``(windows, n_tokens, channels * samples)``."""
        if tokens.ndim != 3:
            raise ValueError(
                f"BandEqualizedReconstruction needs tokens along time, got {tuple(tokens.shape)}"
            )
        return tokens.unflatten(-1, (self.n_channels, -1)).transpose(1, 2).flatten(2)

    def _filter(self, tokens: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
        """Tokens ``(windows, n_tokens, channels * samples)``, their windows filtered."""
        filtered = band_scale(self._windows(tokens), self.edges, gains, self.frequency)
        return filtered.unflatten(-1, (tokens.shape[1], -1)).transpose(1, 2).flatten(2)


class Codes(Reconstruction):
    """The residual-VQ codes of the patch, ``quantizer``'s (train with
    ``CodeCrossEntropyLoss``); ``metrics`` compare the decoded codewords to the target.
    ``noise_tolerance`` weights each token's loss by how clean its patch looks
    (:meth:`CodesModule.token_weights`)."""

    quantizer: ResidualQuantizer
    noise_tolerance: float | None = pydantic.Field(default=None, gt=1.0)

    @pydantic.model_validator(mode="after")
    def _whole_patches(self) -> "Codes":
        if self.ignore_zeros:
            raise ValueError(
                "Codes encode whole patches: ignore_zeros needs a Reconstruction"
            )
        return self

    def build(self, spec: FeatureSpec, patch_dim: int) -> "CodesModule":
        _check_kind(self, spec, "continuous")
        return CodesModule(self, patch_dim)


class CodesModule(ReconstructionModule):
    def __init__(self, config: Codes, patch_dim: int) -> None:
        quantizer = config.quantizer.build(patch_dim)
        super().__init__(config, quantizer.output_dim)
        self.quantizer = quantizer
        self.noise_tolerance = config.noise_tolerance

    def token_weights(
        self, patches: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor | None:
        """``r`` is a patch's standard deviation over the median one among the valid
        tokens of its example. Tokens with ``1 / k <= r <= k``, where ``k`` is
        ``noise_tolerance``, get weight 1; others (artifacts, flat or clamped signal) get
        ``min(k / r, k * r) ** 2``."""
        if self.noise_tolerance is None:
            return None
        patch_var = patches.float().var(dim=-1, unbiased=False)
        log_var = (patch_var + 1e-12).log()
        median = log_var.masked_fill(~valid, float("nan"))
        median = median.flatten(1).nanmedian(dim=1).values
        log_ratio = 0.5 * (log_var - median.reshape(-1, *[1] * (log_var.ndim - 1)))
        excess = (log_ratio.abs() - math.log(self.noise_tolerance)).clamp(min=0)
        return torch.exp(-2 * excess).masked_fill(~valid, 0.0)

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        selected = self.select(out)
        if self.training:
            self._join_codebook_update(selected is not None)
        if selected is None:
            return None
        pred, target, coverage = selected
        weights = out["weight"]
        weights = None if weights is None else weights[out["mask"]]
        loss = self.quantizer.loss(pred, target, self.loss_fn, weights)
        return TargetLoss(loss, coverage, self.decode(pred), target)

    def _join_codebook_update(self, selected: bool) -> None:
        """Codebook updates are collectives that every rank must join: while they run, a
        rank with no selected patch (e.g. no MEG window in its batch) encodes one zero
        patch if another rank has some."""
        quantizer = self.quantizer
        if quantizer.frozen or not (dist.is_initialized() and dist.get_world_size() > 1):
            return
        device = quantizer.num_updates.device
        n_selected = torch.tensor(float(selected), device=device)
        dist.all_reduce(n_selected)
        if not selected and n_selected > 0:
            quantizer.encode(torch.zeros(1, quantizer.dim, device=device))

    def decode(self, pred: torch.Tensor) -> torch.Tensor:
        return self.quantizer.reconstruct(pred)


class Classes(Target):
    """The class of each categorical patch (a one-hot vector, e.g. from a
    ``LabelEncoder``), predicted as logits and trained with ``loss`` (e.g.
    ``CrossEntropyLoss``); classification ``metrics`` get ``task`` and ``num_classes``
    from the data."""

    loss: BaseLoss

    def build(self, spec: FeatureSpec, patch_dim: int) -> "ClassesModule":
        _check_kind(self, spec, "categorical")
        if patch_dim != spec.in_dim:
            raise ValueError(
                f"Classes need one class per patch member: {patch_dim} members for "
                f"{spec.in_dim} classes"
            )
        return ClassesModule(self, spec.in_dim)

    def metric_configs(self, spec: FeatureSpec) -> list[BaseMetric]:
        configs = []
        for cfg in self.metrics:
            if isinstance(cfg, BaseTorchMetric):
                kwargs = {"task": "multiclass", "num_classes": spec.in_dim, **cfg.kwargs}
                cfg = cfg.model_copy(update={"kwargs": kwargs})
            configs.append(cfg)
        return configs


class ClassesModule(TargetModule):
    def __init__(self, config: Classes, n_classes: int) -> None:
        super().__init__(config.weight, n_classes)
        self.loss_fn = config.loss.build()

    def target(self, patches: torch.Tensor) -> torch.Tensor:
        return patches.argmax(dim=-1).long()

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        """Over the masked tokens with a valid class: ``(N, C)`` logits, ``(N,)``
        classes."""
        pred, mask = out["pred"], out["mask"]
        if not mask.any():
            return None
        target = out["target"][mask]
        valid = (target >= 0) & (target < self.n_outputs)
        if not valid.any():
            return None
        examples = torch.zeros_like(mask)
        examples[mask] = valid
        coverage = examples.reshape(len(mask), -1).any(dim=1).float().mean()
        pred, target = pred[valid], target[valid]
        return TargetLoss(self.loss_fn(pred, target), coverage, pred, target)


class PatchStats(Target):
    """Each patch's ``stats`` (``mean``, ``log_std``), which a reconstruction's
    ``normalization`` removes, trained by their MSE on the masked tokens, each stat
    standardized by its batch variance (1 when predicting the batch mean). With
    ``ignore_zeros``, exactly-zero members (padding) stay out of the stats, and tokens
    without other members out of the loss."""

    stats: tuple[tp.Literal["mean", "log_std"], ...] = ("mean", "log_std")
    ignore_zeros: bool = False

    @pydantic.model_validator(mode="after")
    def _distinct_stats(self) -> "PatchStats":
        if not self.stats or len(set(self.stats)) != len(self.stats):
            raise ValueError(f"stats={self.stats} must be distinct and non-empty")
        return self

    def build(self, spec: FeatureSpec, patch_dim: int) -> "PatchStatsModule":
        _check_kind(self, spec, "continuous")
        return PatchStatsModule(self)


class PatchStatsModule(TargetModule):
    def __init__(self, config: PatchStats) -> None:
        super().__init__(config.weight, len(config.stats))
        self.stats = config.stats
        self.ignore_zeros = config.ignore_zeros

    def target_mask(self, patches: torch.Tensor) -> torch.Tensor | None:
        return patches.ne(0) if self.ignore_zeros else None

    def target(self, patches: torch.Tensor) -> torch.Tensor:
        mean, var = patch_moments(patches, self.target_mask(patches))
        by_name = {"mean": mean, "log_std": 0.5 * (var + 1e-6).log()}
        return torch.cat([by_name[name] for name in self.stats], dim=-1)

    def loss(
        self, out: TargetOutput, outputs: tp.Mapping[str, TargetOutput]
    ) -> TargetLoss | None:
        pred, mask = out["pred"], out["mask"]
        if not mask.any():
            return None
        scored = mask.clone()
        target = out["target"][mask].float()
        if out["target_mask"] is not None:
            kept = out["target_mask"][mask].any(dim=-1)
            scored[mask] = kept
            pred, target = pred[kept], target[kept]
        if not len(pred):
            return None
        var = target.var(dim=0, unbiased=False).detach()
        var = var.maximum(1e-2 * target.pow(2).mean(dim=0).detach()) + 1e-6  # few tokens
        error = ((pred.float() - target).pow(2) / var).mean()
        coverage = scored.reshape(len(scored), -1).any(dim=1).float().mean()
        return TargetLoss(error, coverage, pred, target)
