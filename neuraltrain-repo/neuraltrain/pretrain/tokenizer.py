# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tokenizers: turn extractor outputs into MAE-style patch tokens.

Each tokenizer is associated with exactly one extractor. It optionally encodes the
raw feature representation, patchifies it into a
:class:`~neuraltrain.pretrain.named.NamedTensor`, and projects each patch into transformer
hidden space. Encoder tokens and detached reconstruction targets consume the same patch
object, so feature adaptation and patchification run exactly once.

Patchifier configs are keyed by the *output* position-dim name, for example
``{"time": NonOverlapping(dim=-1, patch_size=10)}``. The patchifier's
``dim`` selects the input tensor axis to patchify. Any non-batch axis that is
not patchified is folded into the patch hidden dimension.
"""

import inspect
import math
import typing as tp

import pydantic
import torch
from torch import nn

import neuralset as ns
from neuraltrain.losses import BaseLoss
from neuraltrain.metrics import BaseMetric
from neuraltrain.models import base as model_base
from neuraltrain.models.common import ChannelMerger, Mlp, PatchLayers, SubjectLayers

from . import losses  # noqa: F401  (registers SpectralLoss)
from .losses import weighted_mean
from .named import BATCH, HIDDEN, NamedTensor
from .patching import Patchifier
from .pos_embedding import _PositionalEmbeddingModule
from .projections import ConvStackPatchCnn, StridedPatchCnn
from .quantization import ResidualQuantizer, ResidualQuantizerModule
from .utils import FeatureSpec


def position_extractor_key(modality: str, dim: str) -> str:
    """Return the batch key for a patch-dimension position stream."""
    return f"{modality}_{dim}_positions"


def channel_position_dims(
    patchifiers: tp.Mapping[str, Patchifier],
) -> tuple[str, ...]:
    """Return dimensions whose coordinates encode valid physical channels."""
    return tuple(
        dim
        for dim, patchifier in patchifiers.items()
        if isinstance(
            patchifier.position_extractor,
            ns.extractors.ChannelPositions,
        )
    )


def _parameter_dtype(module: nn.Module) -> torch.dtype:
    """The dtype of ``module``'s parameters, float32 without any."""
    return next((p.dtype for p in module.parameters()), torch.float32)


class _Projection(nn.Module):
    def __init__(
        self,
        config: model_base.BaseModelConfig,
        in_dim: int,
        out_dim: int,
        *,
        allow_channel_merger_adapter: bool = False,
        patch_counts: tp.Mapping[str, int] | None = None,
        samples_per_channel: int = 1,
    ) -> None:
        super().__init__()
        self.module: nn.Module
        self.virtual_proj: nn.Module
        if isinstance(config, Mlp | StridedPatchCnn | ConvStackPatchCnn):
            # each patch's hidden dim to a token (the CNN reads it as a 1D signal)
            self.kind = "mlp"
            self.module = config.build(input_size=in_dim, output_size=out_dim)
            self.batch_norm = isinstance(config, Mlp) and config.norm_layer == "batch"
        elif isinstance(config, PatchLayers):
            patch_counts = dict(patch_counts or {})
            if config.dim not in patch_counts:
                raise ValueError(
                    f"PatchLayers dim {config.dim!r} is not a patch dimension of the "
                    f"tokenizer ({sorted(patch_counts)})"
                )
            self.kind = "patch_layers"
            self.dim = config.dim
            # tokens are (batch, hidden, *patch dims), in the order of patch_counts
            self.axis = 2 + list(patch_counts).index(config.dim)
            self.module = config.build(in_dim, out_dim, patch_counts[config.dim])
        elif isinstance(config, SubjectLayers):
            self.kind = "subject_layers"
            self.module = config.build(in_dim, out_dim)
        elif isinstance(config, ChannelMerger):
            self.kind = "channel_merger"
            self.samples_per_channel = samples_per_channel
            virtual_width = config.n_virtual_channels * samples_per_channel
            required_dim = in_dim if config.unmerge else out_dim
            if virtual_width == required_dim:
                self.virtual_proj = nn.Identity()
            elif allow_channel_merger_adapter:
                self.virtual_proj = (
                    nn.Linear(in_dim, virtual_width)
                    if config.unmerge
                    else nn.Linear(virtual_width, out_dim)
                )
            else:
                matching_channels, remainder = divmod(required_dim, samples_per_channel)
                fix = (
                    f"Set n_virtual_channels={matching_channels} or enable "
                    if remainder == 0
                    else "No virtual-channel count matches this width; enable "
                )
                raise ValueError(
                    f"ChannelMerger(unmerge={config.unmerge}) has "
                    f"n_virtual_channels={config.n_virtual_channels} and "
                    f"samples_per_channel={samples_per_channel} (width {virtual_width}), "
                    f"but this tokenizer projection requires {required_dim}. "
                    f"{fix}Tokenizer.allow_channel_merger_adapter."
                )
            self.module = config.build()
            self.unmerge = config.unmerge
        else:
            raise ValueError(
                "Tokenizer projections only support Mlp, StridedPatchCnn, "
                "ConvStackPatchCnn, SubjectLayers, ChannelMerger and PatchLayers; got "
                f"{type(config).__name__}"
            )

    @property
    def tokenwise(self) -> bool:
        """Whether tokens are projected independently (patch CNN, or Mlp without batch norm)."""
        return self.kind == "mlp" and not self.batch_norm

    def forward(
        self,
        x: torch.Tensor,  # B C *pos
        subject_ids: torch.Tensor | None = None,
        channel_positions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,  # B *pos
        dim_indices: tp.Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.kind == "mlp":
            x = x.movedim(1, -1)
            if mask is None or self.batch_norm:  # batch statistics over every patch
                return self.module(x).movedim(-1, 1)
            keep = (~mask).flatten().nonzero().squeeze(1)
            projected = self.module(x.flatten(0, -2).index_select(0, keep))
            y = projected.new_zeros(mask.numel(), projected.shape[-1])
            y = y.index_copy(0, keep, projected).unflatten(0, mask.shape)
            return y.movedim(-1, 1)
        if self.kind == "patch_layers":
            rows = None if dim_indices is None else dim_indices.get(self.dim)
            skip = None if mask is None else mask.movedim(self.axis - 1, 1)
            y = self.module(x.movedim(self.axis, 2), subject_ids, rows, skip)
            return y.movedim(2, self.axis)
        if x.ndim != 3:
            raise ValueError(
                f"{self.kind} projection expects a 3D tensor (B, C, T), "
                f"got shape {tuple(x.shape)}"
            )
        if self.kind == "subject_layers":
            if subject_ids is None:
                raise ValueError("subject_ids is required by SubjectLayers")
            return self.module(x, subject_ids.squeeze(-1).long().to(x.device))
        if channel_positions is None:
            raise ValueError("channel_positions is required by ChannelMerger")
        if subject_ids is not None:
            subject_ids = subject_ids.squeeze(-1).long().to(x.device)
        positions = channel_positions.to(x)
        if self.unmerge:  # (B, D, T) -> (B, V, T * P) -> (B, C, T * P) -> (B, C * P, T)
            x = self.virtual_proj(x.movedim(1, -1))
            x = x.unflatten(-1, (-1, self.samples_per_channel))
            y = self.module(x.permute(0, 2, 1, 3).flatten(2), subject_ids, positions)
            y = y.unflatten(-1, (-1, self.samples_per_channel))
            return y.transpose(2, 3).flatten(1, 2)
        # (B, C * P, T) -> (B, C, T * P) -> (B, V, T * P) -> (B, T, V * P) -> (B, D, T)
        x = x.unflatten(1, (-1, self.samples_per_channel)).transpose(2, 3).flatten(2)
        y = self.module(x, subject_ids, positions)
        y = y.unflatten(-1, (-1, self.samples_per_channel))
        return self.virtual_proj(y.permute(0, 2, 1, 3).flatten(2)).movedim(-1, 1)


class _FeatureEncoder(nn.Module):
    """Build and run a pre-patch brain model from a feature-derived context."""

    def __init__(
        self,
        config: model_base.BaseBrainModelConfig,
        feature_spec: FeatureSpec,
    ) -> None:
        super().__init__()
        source_shape = feature_spec.shape
        if source_shape is None or len(source_shape) != 2:
            raise ValueError(
                "Tokenizer feature_encoder requires a dynamic (channels, time) "
                f"feature shape, got {source_shape}"
            )
        self.source_shape = source_shape
        context = model_base.BrainModelBuildContext(
            n_spatial_locations=source_shape[0],
            n_temporal_samples=source_shape[1],
            n_outputs=None,
            frequency=feature_spec.frequency,
        )
        self.module = config.build_from_context(context)
        self.output_shape = self._infer_output_shape()
        self.output_frequency = feature_spec.frequency
        if self.output_frequency is not None:
            self.output_frequency *= self.output_shape[-1] / source_shape[-1]

    def _forward_kwargs(
        self,
        subject_ids: torch.Tensor | None,
        channel_positions: torch.Tensor | None,
    ) -> dict[str, torch.Tensor | None]:
        parameters = inspect.signature(self.module.forward).parameters
        kwargs: dict[str, torch.Tensor | None] = {}
        if "subject_ids" in parameters:
            kwargs["subject_ids"] = subject_ids
        if "channel_positions" in parameters:
            kwargs["channel_positions"] = channel_positions
        if "positions" in parameters:
            kwargs["positions"] = channel_positions
        return kwargs

    def _infer_output_shape(self) -> tuple[int, int]:
        dummy = torch.zeros(1, *self.source_shape)
        subject_ids = torch.zeros(1, dtype=torch.long)
        merger = getattr(self.module, "merger", None)
        n_dims = int(getattr(self.module, "n_dims", getattr(merger, "n_dims", 3)))
        positions = torch.zeros(1, self.source_shape[0], n_dims)
        was_training = self.module.training
        self.module.eval()
        try:
            with torch.no_grad():
                output = self(
                    {
                        "feature": dummy,
                        "subject_id": subject_ids,
                        "channel_positions": positions,
                    },
                    "feature",
                )
        finally:
            self.module.train(was_training)
        return int(output.shape[1]), int(output.shape[2])

    def forward(
        self,
        batch: tp.Mapping[str, torch.Tensor],
        modality: str,
    ) -> torch.Tensor:
        tensor = batch[modality].to(_parameter_dtype(self.module))
        output = self.module(
            tensor,
            **self._forward_kwargs(
                batch.get("subject_id"), batch.get("channel_positions")
            ),
        )
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError(
                "Tokenizer feature_encoder must return a tensor shaped "
                f"(batch, channels, time), got {type(output).__name__} "
                f"{getattr(output, 'shape', None)}"
            )
        return output


def _build_pos_embeds(
    patchifiers: dict[str, Patchifier],
    hidden: int,
    feature_frequency: float | None,
    feature_shape: tuple[int, ...],
) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            name: patchifier.pos_embed.build(
                hidden,
                token_frequency=patchifier.token_frequency(
                    feature_frequency, feature_shape
                ),
                source_frequency=feature_frequency,
            )
            for name, patchifier in patchifiers.items()
            if patchifier.pos_embed is not None
        }
    )


class BadTokenRule(pydantic.BaseModel):
    """Patches left out of the pretraining objective, as input and as target: flat
    ones (std below ``min_std``, or more than ``max_zero_frac`` of their members
    exactly zero) and clipped ones (a member at or beyond ``clip``, e.g. 0.999 times the
    extractor's clamp)."""

    model_config = pydantic.ConfigDict(extra="forbid")
    min_std: float | None = pydantic.Field(default=None, gt=0.0)
    max_zero_frac: float | None = pydantic.Field(default=None, gt=0.0, le=1.0)
    clip: float | None = pydantic.Field(default=None, gt=0.0)


class Tokenizer(pydantic.BaseModel):
    """Config for a patchifier-plus-projection tokenizer.

    - ``feature_encoder``: optional transform of the extractor tensor before
      patchification, shared by the encoder input and the reconstruction target.
    - ``loss``, ``metrics``: reconstruction loss and logged metrics; ``loss_weight``
      scales this modality's term.
    - ``target_normalization``: per-patch (MAE-style) normalization of continuous
      targets.
    - ``mask_zero_targets``: exactly-zero patch members (padding, the fMRI medial
      wall, missing structures) stay out of the normalization, the loss, the metrics
      and the patch stats.
    - ``regressed_target_stats``: patch stats (``mean``, ``log_std``) predicted in a
      term of their own, out of the codebooks: ``regressed_target_stats_weight``
      times their MSE, each stat standardized by its batch variance (1 when
      predicting the batch mean, as the normalized patch). Requires
      ``target_normalization``.
    - ``quantizer``: residual-VQ codes replace continuous targets (train with
      ``CodeCrossEntropyLoss``); metrics compare the decoded codewords to the target.
    - ``noise_tolerance``: weights each token's loss by how clean its patch looks
      (:meth:`TokenizerModule.target_weights`); requires ``quantizer``.
    - ``bad_tokens``: patches out of the pretraining objective
      (:meth:`TokenizerModule.bad_token_mask`); the encoder outputs of
      :meth:`~neuraltrain.pretrain.model.PretrainedModule.encode` keep every patch.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    extractor: ns.BaseExtractor
    patchifiers: dict[str, Patchifier] = pydantic.Field(default_factory=dict)
    target_normalization: bool = False
    mask_zero_targets: bool = False
    regressed_target_stats: tuple[tp.Literal["mean", "log_std"], ...] = ()
    regressed_target_stats_weight: float = pydantic.Field(default=1.0, gt=0.0)
    noise_tolerance: float | None = pydantic.Field(default=None, gt=1.0)
    bad_tokens: BadTokenRule | None = None
    feature_encoder: model_base.BaseBrainModelConfig | None = None
    input_proj: model_base.BaseModelConfig = pydantic.Field(default_factory=Mlp)
    output_proj: model_base.BaseModelConfig = pydantic.Field(default_factory=Mlp)
    allow_channel_merger_adapter: bool = pydantic.Field(
        default=False,
        description=(
            "Allow an extra learned linear adapter when a ChannelMerger's "
            "virtual-channel count differs from the encoder/decoder width. "
            "Over patches of several samples (channel axis unpatched), a "
            "ChannelMerger has n_virtual_channels per sample, merged or unmerged "
            "with the same spatial weights. "
            "Applies to input and output projections; matching widths need "
            "no adapter. Has no effect on Mlp or SubjectLayers."
        ),
    )
    quantizer: ResidualQuantizer | None = None
    loss: BaseLoss | None = None
    loss_weight: float = 1.0
    metrics: list[BaseMetric] = pydantic.Field(default_factory=list)

    @pydantic.model_validator(mode="after")
    def _stats_need_normalization(self) -> "Tokenizer":
        stats = self.regressed_target_stats
        if stats:
            if len(set(stats)) != len(stats):
                raise ValueError(f"regressed_target_stats={stats} has duplicates")
            if not self.target_normalization:
                raise ValueError(
                    f"regressed_target_stats={stats} requires target_normalization=True"
                )
        if self.noise_tolerance is not None and self.quantizer is None:
            raise ValueError(
                f"noise_tolerance={self.noise_tolerance} requires a quantizer"
            )
        if self.mask_zero_targets and self.quantizer is not None:
            raise ValueError(
                "mask_zero_targets masks patch members: it needs continuous targets, "
                "without quantizer"
            )
        return self

    def build(
        self,
        feature_spec: FeatureSpec,
        modality: str,
        encoder_dim: int,
        decoder_dim: int | None = None,
        modality_embedding: bool = True,
    ) -> "TokenizerModule":
        return TokenizerModule(
            feature_spec=feature_spec,
            modality=modality,
            patchifiers=self.patchifiers,
            target_normalization=self.target_normalization,
            mask_zero_targets=self.mask_zero_targets,
            regressed_target_stats=self.regressed_target_stats,
            regressed_target_stats_weight=self.regressed_target_stats_weight,
            noise_tolerance=self.noise_tolerance,
            bad_tokens=self.bad_tokens,
            feature_encoder=self.feature_encoder,
            input_proj=self.input_proj,
            output_proj=self.output_proj,
            allow_channel_merger_adapter=self.allow_channel_merger_adapter,
            quantizer=self.quantizer,
            encoder_dim=encoder_dim,
            decoder_dim=encoder_dim if decoder_dim is None else decoder_dim,
            modality_embedding=modality_embedding,
        )


class TokenizerModule(nn.Module):
    """Runtime tokenizer module with patchify/embed/unembed operations.

    ``input_proj`` maps patch vectors to encoder width. ``output_proj`` maps
    encoder/decoder outputs back to the patch hidden size used by the configured
    reconstruction loss.
    """

    def __init__(
        self,
        feature_spec: FeatureSpec,
        modality: str,
        patchifiers: dict[str, Patchifier],
        target_normalization: bool,
        feature_encoder: model_base.BaseBrainModelConfig | None,
        input_proj: model_base.BaseModelConfig,
        output_proj: model_base.BaseModelConfig,
        encoder_dim: int,
        decoder_dim: int,
        modality_embedding: bool,
        quantizer: ResidualQuantizer | None = None,
        regressed_target_stats: tp.Sequence[str] = (),
        regressed_target_stats_weight: float = 1.0,
        noise_tolerance: float | None = None,
        bad_tokens: BadTokenRule | None = None,
        allow_channel_merger_adapter: bool = False,
        mask_zero_targets: bool = False,
    ) -> None:
        super().__init__()
        self.feature_spec = feature_spec
        self.modality = modality
        self.patchifiers = patchifiers
        self.target_normalization = target_normalization
        self.mask_zero_targets = mask_zero_targets
        self.regressed_target_stats = tuple(regressed_target_stats)
        self.regressed_target_stats_weight = regressed_target_stats_weight
        self.noise_tolerance = noise_tolerance
        self.bad_tokens = bad_tokens
        self.modality_embedding = modality_embedding
        source_shape = feature_spec.shape
        if source_shape is None:
            source_shape = (
                (feature_spec.in_dim,)
                if feature_spec.static
                else (feature_spec.in_dim, 1)
            )
        self.feature_encoder: _FeatureEncoder | None = None
        shape = source_shape
        feature_frequency = feature_spec.frequency
        if feature_encoder is not None:
            self.feature_encoder = _FeatureEncoder(feature_encoder, feature_spec)
            shape = self.feature_encoder.output_shape
            feature_frequency = self.feature_encoder.output_frequency
        self.encoder_pos_embeds = _build_pos_embeds(
            patchifiers, encoder_dim, feature_frequency, shape
        )
        self.decoder_pos_embeds = _build_pos_embeds(
            patchifiers, decoder_dim, feature_frequency, shape
        )
        patch_dim = self._compute_patch_dim(shape)
        self.patch_dim = patch_dim
        patch_counts = self._patch_counts(shape)
        samples_per_channel = 1
        if len(shape) == 2 and (
            isinstance(input_proj, ChannelMerger)
            or isinstance(output_proj, ChannelMerger)
        ):
            by_axis = self._patchifiers_by_axis(3)
            if 1 not in by_axis and 2 in by_axis:
                _, samples_per_channel = by_axis[2][1].patch_shape(shape[1])
        self.input_proj = _Projection(
            input_proj,
            patch_dim,
            encoder_dim,
            allow_channel_merger_adapter=allow_channel_merger_adapter,
            patch_counts=patch_counts,
            samples_per_channel=samples_per_channel,
        )
        target_dim = patch_dim
        self.quantizer: ResidualQuantizerModule | None = None
        if quantizer is not None:
            self.quantizer = quantizer.build(patch_dim)
            target_dim = self.quantizer.output_dim
        target_dim += len(self.regressed_target_stats)
        self.target_dim = target_dim
        self.output_proj = _Projection(
            output_proj,
            decoder_dim,
            target_dim,
            allow_channel_merger_adapter=allow_channel_merger_adapter,
            patch_counts=patch_counts,
            samples_per_channel=samples_per_channel,
        )
        if modality_embedding:
            self.encoder_modality_embed = nn.Parameter(torch.randn(encoder_dim) * 0.02)
            self.decoder_modality_embed = nn.Parameter(torch.randn(decoder_dim) * 0.02)

    def encode_features(
        self,
        batch: tp.Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Apply the optional feature encoder before patchification."""
        tensor = batch[self.modality].to(_parameter_dtype(self))
        if self.feature_encoder is None:
            return tensor
        return self.feature_encoder(batch, self.modality)

    def _patchifiers_by_axis(self, ndim: int) -> dict[int, tuple[str, Patchifier]]:
        by_axis = {
            patchifier.resolve_axis(ndim): (name, patchifier)
            for name, patchifier in self.patchifiers.items()
        }
        if len(by_axis) != len(self.patchifiers):
            raise ValueError("patchifier dims must resolve to unique input axes")
        return by_axis

    def _patch_counts(self, shape_without_batch: tuple[int, ...]) -> dict[str, int]:
        """Number of patches along each patch dimension of the tokens, in their order
        ``(batch, hidden, *patch dims)``: e.g. ``{"space": 160, "time": 7}`` for
        fsaverage1 patches of fMRI windows of 7 TRs."""
        # patchifier dims index the batched tensor: axis 0 is the batch
        by_axis = self._patchifiers_by_axis(len(shape_without_batch) + 1)
        counts = {}
        for axis in sorted(by_axis):  # patchify orders the patch dims by axis
            name, patchifier = by_axis[axis]
            n_patches, _ = patchifier.patch_shape(shape_without_batch[axis - 1])
            counts[name] = n_patches
        return counts

    def _compute_patch_dim(self, shape_without_batch: tuple[int, ...]) -> int:
        """Compute the flattened hidden size of one patch."""
        full_shape = (1, *shape_without_batch)
        by_axis = self._patchifiers_by_axis(len(full_shape))
        patch_dim = 1
        for axis, length in enumerate(full_shape):
            if axis == 0:
                continue
            entry = by_axis.get(axis)
            if entry is None:
                patch_dim *= length
            else:
                _, patchifier = entry
                _, patch_size = patchifier.patch_shape(length)
                patch_dim *= patch_size
        return int(patch_dim)

    def patchify(
        self,
        batch: tp.Mapping[str, torch.Tensor],
        subsample: bool = False,
        rows: tp.Mapping[str, torch.Tensor] | None = None,
    ) -> NamedTensor:
        """Encode an extractor tensor and return patches with aligned positions;
        ``subsample``, ``rows`` (by patch dim): see :meth:`Patchifier.select_patches`."""
        data = self.encode_features(batch)
        if data.ndim < 1:
            raise ValueError("patchify expects a tensor with a batch dimension")
        by_axis = self._patchifiers_by_axis(data.ndim)

        hidden_axes = [axis for axis in range(1, data.ndim) if axis not in by_axis]
        position_axes = sorted(by_axis)
        permutation = [0, *hidden_axes, *position_axes]
        tensor = data.permute(*permutation).contiguous()
        hidden_size = 1
        for axis in hidden_axes:
            hidden_size *= int(data.shape[axis])
        position_names = tuple(by_axis[axis][0] for axis in position_axes)
        position_shape = tuple(int(data.shape[axis]) for axis in position_axes)
        tensor = tensor.reshape(int(data.shape[0]), hidden_size, *position_shape)
        dim_positions = {
            dim_name: batch[position_extractor_key(self.modality, dim_name)]
            for dim_name, patchifier in self.patchifiers.items()
            if patchifier.position_extractor is not None
        }
        patches = NamedTensor(
            tensor,
            (BATCH, HIDDEN, *position_names),
            dim_positions=dim_positions,
        )
        for axis in position_axes:
            dim_name, patchifier = by_axis[axis]
            patches = patchifier.select_patches(
                patches,
                dim_name,
                training=self.training,
                subsample=subsample,
                rows=None if rows is None else rows.get(dim_name),
            )
        return patches

    def bad_token_mask(self, patches: NamedTensor) -> torch.Tensor | None:
        """``(batch, *positions)`` mask of the patches :attr:`bad_tokens` drops, or
        ``None`` without a rule."""
        rule = self.bad_tokens
        if rule is None:
            return None
        x = patches.align_to(BATCH, *patches.positions, HIDDEN).tensor.detach().float()
        bad = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)
        if rule.min_std is not None:
            bad |= x.std(dim=-1, unbiased=False) < rule.min_std
        if rule.max_zero_frac is not None:
            bad |= x.eq(0).float().mean(dim=-1) > rule.max_zero_frac
        if rule.clip is not None:
            bad |= x.abs().ge(rule.clip).any(dim=-1)
        return bad

    def token_validity(
        self,
        patches: NamedTensor,
    ) -> NamedTensor:
        """Return a per-token mask excluding padded channels, padded samples and
        empty samples.

        A sample whose patches are all zero (e.g. the ``allow_missing`` default
        of an extractor with no matching event) contributes no valid token for
        this modality. Individual zero patches within a non-empty sample stay
        valid, since they can encode the absence of an event at that position,
        unless a :class:`~neuralset.extractors.SampleTimes` position stream
        flags all their samples as padding (e.g. the end of a shorter recording
        window), or their position is ``ChannelPositions.INVALID_VALUE`` (padded
        channels, or patches that a patchifier placing them itself marks missing).
        """
        positions = patches.positions
        shape = [patches.size(BATCH), *(patches.size(dim) for dim in positions)]
        dims = (BATCH, *positions)
        tensor = torch.ones(shape, dtype=torch.bool, device=patches.tensor.device)
        flat = patches.align_to(BATCH, HIDDEN, *positions).tensor
        present = flat.reshape(shape[0], -1).ne(0).any(dim=1)
        tensor = tensor & present.reshape(-1, *([1] * len(positions)))
        for dim, patchifier in self.patchifiers.items():
            extractor = patchifier.position_extractor
            dim_positions = patches.dim_positions.get(dim)
            if not isinstance(
                extractor, (ns.extractors.ChannelPositions, ns.extractors.SampleTimes)
            ):
                if extractor is not None or dim_positions is None:
                    continue
            elif dim_positions is None:
                raise ValueError(
                    f"missing patch positions for {type(extractor).__name__} "
                    f"dimension {dim!r}"
                )
            if isinstance(extractor, ns.extractors.SampleTimes):
                valid = dim_positions[..., 1] > 0  # share of real samples
            else:
                valid = ~(
                    dim_positions == ns.extractors.ChannelPositions.INVALID_VALUE
                ).all(dim=-1)
            if valid.shape != (patches.size(BATCH), patches.size(dim)):
                raise ValueError(
                    f"patch positions for {dim!r} have shape {tuple(valid.shape)}, "
                    f"expected {(patches.size(BATCH), patches.size(dim))}"
                )
            view = [shape[0]] + [1] * len(positions)
            view[1 + positions.index(dim)] = patches.size(dim)
            tensor = tensor & valid.to(tensor.device).reshape(view)
        return NamedTensor(tensor, dims, patches.dim_positions)

    def embed(
        self,
        patches: NamedTensor,
        subject_ids: torch.Tensor | None = None,
        channel_positions: torch.Tensor | None = None,
        mask: NamedTensor | None = None,
    ) -> NamedTensor:
        """Project shared patches to encoder tokens.

        A per-patch ``input_proj`` (patch CNN, Mlp without batch norm, or PatchLayers)
        skips the ``mask`` positions, whose tokens are zeros.
        """
        positions = patches.positions
        x = patches.align_to(BATCH, HIDDEN, *positions).tensor
        h = self.input_proj(
            x,
            subject_ids=subject_ids,
            channel_positions=channel_positions,
            mask=None if mask is None else mask.align_to(BATCH, *positions).tensor,
            dim_indices=patches.dim_indices,
        )
        return NamedTensor(
            h,
            (BATCH, HIDDEN, *positions),
            dim_positions=patches.dim_positions,
        )

    def _add_embeddings(
        self,
        tokens: NamedTensor,
        pos_embeds: nn.ModuleDict,
        modality_embed: torch.Tensor | None,
    ) -> NamedTensor:
        out = tokens
        for dim_name, embedder in pos_embeds.items():
            if out.has(dim_name):
                assert isinstance(embedder, _PositionalEmbeddingModule)
                out = embedder.add(out, dim_name)
        if modality_embed is None:
            return out
        shape = [1] * out.tensor.ndim
        shape[out.axis(HIDDEN)] = out.size(HIDDEN)
        return out.like(out.tensor + modality_embed.to(out.tensor.dtype).view(shape))

    def add_encoder_embeddings(
        self,
        tokens: NamedTensor,
    ) -> NamedTensor:
        """Add encoder-width positional and modality embeddings."""
        modality_embed = self.encoder_modality_embed if self.modality_embedding else None
        return self._add_embeddings(
            tokens,
            self.encoder_pos_embeds,
            modality_embed,
        )

    def add_decoder_embeddings(
        self,
        tokens: NamedTensor,
    ) -> NamedTensor:
        """Add decoder-width positional and modality embeddings."""
        modality_embed = self.decoder_modality_embed if self.modality_embedding else None
        return self._add_embeddings(
            tokens,
            self.decoder_pos_embeds,
            modality_embed,
        )

    def reconstruction_target(
        self,
        patches: NamedTensor,
    ) -> NamedTensor:
        """Return a detached reconstruction target from shared patches.

        Continuous targets are patch vectors, optionally normalized per patch.
        Categorical targets expect one-hot patch vectors with hidden size equal
        to the number of classes and are converted to class indices.
        """
        patches = patches.like(patches.tensor.detach())
        patches = patches.align_to(BATCH, *patches.positions, HIDDEN)
        if self.feature_spec.kind == "categorical":
            if patches.size(HIDDEN) != self.feature_spec.in_dim:
                raise ValueError(
                    "categorical patch targets require the patch hidden dimension "
                    f"({patches.size(HIDDEN)}) to match n_classes "
                    f"({self.feature_spec.in_dim})"
                )
            return NamedTensor(
                patches.tensor.argmax(dim=-1).long(),
                patches.dims[:-1],
                patches.dim_positions,
            )
        if self.target_normalization:
            tensor = patches.tensor
            if self.mask_zero_targets:
                present = tensor.ne(0)
                count = present.sum(dim=-1, keepdim=True).clamp(min=1)
                mean = tensor.sum(dim=-1, keepdim=True) / count
                var = ((tensor - mean) * present).pow(2).sum(dim=-1, keepdim=True) / count
            else:
                mean = tensor.mean(dim=-1, keepdim=True)
                var = tensor.var(dim=-1, keepdim=True, unbiased=False)
            tensor = (tensor - mean) / (var + 1e-6).sqrt()
            if self.mask_zero_targets:
                tensor = tensor * present
            log_std = 0.5 * (var + 1e-6).log()
            if self.regressed_target_stats:
                by_name = {"mean": mean, "log_std": log_std}
                regressed = [by_name[name] for name in self.regressed_target_stats]
                tensor = torch.cat([tensor, *regressed], dim=-1)
            patches = patches.like(tensor)
        return patches

    def target_mask(self, patches: NamedTensor) -> torch.Tensor | None:
        """Return the ``(batch, *positions, hidden)`` members of the shared patches
        that the loss reads: the nonzero ones with ``mask_zero_targets`` (and the
        patch stats of a patch with some), else None."""
        if not self.mask_zero_targets or self.feature_spec.kind == "categorical":
            return None
        present = (
            patches.align_to(BATCH, *patches.positions, HIDDEN).tensor.detach().ne(0)
        )
        n_stats = len(self.regressed_target_stats)
        if not n_stats:
            return present
        stats = present.any(dim=-1, keepdim=True).expand(*present.shape[:-1], n_stats)
        return torch.cat([present, stats], dim=-1)

    def split_regressed(
        self, out: dict[str, tp.Any]
    ) -> tuple[dict[str, tp.Any], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Split a :meth:`PretrainedModule.forward` output with ``regressed_target_stats``
        into the reconstruction output and the ``(n_tokens, n_stats)`` stat
        predictions, targets and token weights of its masked tokens (with
        ``mask_zero_targets``: those with nonzero members)."""
        n = len(self.regressed_target_stats)
        mask, target_mask = out["mask"], out.get("target_mask")
        pred, target = out["pred"][..., -n:], out["target"][mask][..., -n:]
        weights = out.get("weight")
        weights = None if weights is None else weights[mask]
        if target_mask is not None:
            kept = target_mask[mask][..., -1]
            pred, target = pred[kept], target[kept]
            weights = None if weights is None else weights[kept]
            target_mask = target_mask[..., :-n]
        reconstruction = {
            **out,
            "pred": out["pred"][..., :-n],
            "target": out["target"][..., :-n],
            "target_mask": target_mask,
        }
        return reconstruction, (pred, target, weights)

    def regressed_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``regressed_target_stats_weight`` times the MSE of the regressed stats,
        each standardized by its batch variance (1 when predicting the batch mean)."""
        if not target.numel():
            return pred.sum() * 0.0
        pred, target = pred.float(), target.float()
        var = target.var(dim=0, unbiased=False).detach()
        var = var.maximum(1e-2 * target.pow(2).mean(dim=0).detach()) + 1e-6  # few tokens
        error = ((pred - target).pow(2) / var).mean(dim=-1)
        return self.regressed_target_stats_weight * weighted_mean(error, weights)

    def target_weights(
        self,
        patches: NamedTensor,
        valid: NamedTensor,
    ) -> torch.Tensor | None:
        """Return ``(batch, *positions)`` reconstruction weights in ``[0, 1]``.

        ``r`` is a patch's standard deviation over the median one among the valid
        tokens of its example. Tokens with ``1 / k <= r <= k``, where ``k`` is
        ``noise_tolerance``, get weight 1; others (artifacts, flat or clamped
        signal) get ``min(k / r, k * r) ** 2``. Returns ``None`` without
        ``noise_tolerance``.
        """
        if self.noise_tolerance is None:
            return None
        patches = patches.align_to(BATCH, *patches.positions, HIDDEN)
        valid_tensor = valid.align_to(BATCH, *patches.positions).tensor
        patch_var = patches.tensor.detach().float().var(dim=-1, unbiased=False)
        log_var = (patch_var + 1e-12).log()
        median = log_var.masked_fill(~valid_tensor, float("nan"))
        median = median.flatten(1).nanmedian(dim=1).values
        log_ratio = 0.5 * (log_var - median.reshape(-1, *[1] * (log_var.ndim - 1)))
        excess = (log_ratio.abs() - math.log(self.noise_tolerance)).clamp(min=0)
        return torch.exp(-2 * excess).masked_fill(~valid_tensor, 0.0)

    def unembed(
        self,
        hidden: torch.Tensor,
        subject_ids: torch.Tensor | None = None,
        channel_positions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        dim_indices: tp.Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Project model outputs back to patch hidden size; ``dim_indices`` are the
        patches' (:attr:`NamedTensor.dim_indices`).

        With a boolean ``mask``, return only the masked tokens, ``(n_masked, out_dim)``;
        a token-wise or PatchLayers ``output_proj`` then projects only those.
        """
        if mask is not None and self.output_proj.tokenwise:
            masked = mask.flatten().nonzero().squeeze(1)
            return self.output_proj.module(hidden.flatten(0, -2).index_select(0, masked))
        projected = self.output_proj(
            hidden.movedim(-1, 1),
            subject_ids=subject_ids,
            channel_positions=channel_positions,
            mask=None if mask is None else ~mask,
            dim_indices=dim_indices,
        ).movedim(1, -1)
        return projected if mask is None else projected[mask]
