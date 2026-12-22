# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generic joint model for masked reconstruction.

The :class:`PretrainedModel` encodes an arbitrary set of neuro and stimulus modalities
into transformer tokens, hides some of them according to a
:class:`~neuraltrain.pretrain.masking.MaskingStrategy`, and reconstructs the hidden ones.

Every tokenizer emits a :class:`~neuraltrain.pretrain.named.NamedTensor` of shape
``(batch, hidden, *extra, time)``. The ``extra`` dims are optional and named
(e.g. ``space`` or ``frequency``). The pipeline is dimension-name aware:

1. tokenize each modality to ``(batch, hidden, *extra, time)``;
2. sample masks over the position dims ``(batch, *extra, time)`` (the masking
   strategy sees the dim names);
3. replace masked tokens with a learned per-modality mask token;
4. add a learned positional embedding along *every* position dim (all dims
   except ``batch`` and ``hidden``), plus optional modality embeddings;
5. flatten the position dims into one token axis, concatenate every modality's
   tokens into a single long sequence, and run the encoder.

Reconstruction is per modality: mean-squared error for continuous targets and
cross-entropy for categorical targets (e.g. those produced by ``LabelEncoder``).
"""

import dataclasses
import logging
import typing as tp

import pydantic
import torch
from torch import nn

from neuraltrain.models.base import BaseModelConfig
from neuraltrain.models.transformer import TitanTransformer

from .masking import MaskingPlan, MaskingStrategy, RandomMask
from .named import BATCH, HIDDEN, NamedTensor
from .pos_embedding import _TimeInSecondsEmbeddingModule
from .targets import TargetOutput
from .tokenizer import Tokenizer, TokenizerModule
from .utils import FeatureSpec

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _PreparedBatch:
    tokens: dict[str, NamedTensor]
    patches: dict[str, NamedTensor]
    valid: dict[str, NamedTensor]
    subject_ids: torch.Tensor | None
    channel_positions: torch.Tensor | None

    def select(self, modalities: tp.Iterable[str]) -> "_PreparedBatch":
        """Return a view containing only the selected modalities."""
        selected = set(modalities)
        return dataclasses.replace(
            self,
            tokens={
                modality: tokens
                for modality, tokens in self.tokens.items()
                if modality in selected
            },
            patches={
                modality: patches
                for modality, patches in self.patches.items()
                if modality in selected
            },
            valid={
                modality: valid
                for modality, valid in self.valid.items()
                if modality in selected
            },
        )


@dataclasses.dataclass(frozen=True)
class _SequenceLayout:
    lengths: dict[str, int]
    position_sizes: dict[str, dict[str, int]]
    dim_positions: dict[str, dict[str, torch.Tensor]]


@dataclasses.dataclass
class _PackedSequence:
    sequence: torch.Tensor
    layout: _SequenceLayout
    mask: torch.Tensor | None
    valid: torch.Tensor | None


class TimeOffset(pydantic.BaseModel):
    """Train-time offset of every token time of a window (``TimeInSeconds``): one
    draw per window, uniform in ``[0, max_seconds)``, shared by its modalities and by
    the encoder and decoder, so that times within a window are unchanged. Each
    device's tokens then cover the whole clock at every sub-token phase instead of
    the fixed times of its own token grid."""

    model_config = pydantic.ConfigDict(extra="forbid")

    max_seconds: float = pydantic.Field(default=48.0, gt=0, allow_inf_nan=False)


class PretrainedModel(BaseModelConfig):
    """Config for the generic joint model.

    Parameters
    ----------
    tokenizers : dict[str, Tokenizer]
        One tokenizer per *modality*, keyed by the modality name, which is also the
        batch key of the tokenizer's extractor. Modalities absent from the data are
        skipped at build time.
    encoder : TitanTransformer | None
        Transformer backbone config. The token embedding dimension is supplied
        separately via ``encoder_dim`` (``TitanTransformer`` takes
        ``dim`` in ``build(dim)``, not as a config field).
    encoder_dim : int
        Encoder / token embedding dimension passed to ``encoder.build(dim)``.
    decoder : TitanTransformer | None
        Optional MAE-style decoder. When set, masked tokens are removed from the
        encoder input and restored as learned mask tokens before the decoder.
    decoders : dict[str, TitanTransformer]
        Per-modality MAE decoders, keyed by modality, overriding ``decoder`` for
        the listed modalities. Each decoder attends over every modality's tokens
        but only reconstructs its own modality. Modalities not listed fall back to
        ``decoder``, which is then required.
    decoder_dim : int | None
        Reconstruction-head input dimension passed to ``decoder.build(dim)``.
        Falls back to ``encoder_dim`` when unset.
    n_register_tokens : int
        Number of learned register tokens appended to transformer sequences.
    modality_embedding : bool
        Whether tokenizers add learned modality embeddings to encoder and decoder
        tokens.
    modality_dropout : float
        Train-time probability of dropping each modality from the model input.
        The sampled dropout pattern is shared across the batch, and at least one
        present modality is kept.
    train_masking : MaskingStrategy
        The masking strategy used at training time. Use
        :class:`~neuraltrain.pretrain.masking.MultiMask` to sample among several
        objectives across steps, or :class:`~neuraltrain.pretrain.masking.CombinedMask` to
        combine masks within one encoder pass.
    validation_masking : dict[str, MaskingStrategy]
        Masking strategies used at validation / test time, keyed by a label.
    tied_modalities : list[set[str]]
        Groups of modalities with the same positions (e.g. preprocessings of the same
        channels): each keeps the subsampled patches and masks of its group's first
        present modality in ``tokenizers`` order (where its own tokens are valid), so
        that no masked position is visible in any.
    time_offset : TimeOffset | None
        Train-time random offset of each window's token times (see
        :class:`TimeOffset`); never applied in evaluation.
    """

    tokenizers: dict[str, Tokenizer] = pydantic.Field(default_factory=dict)
    encoder: TitanTransformer | None = pydantic.Field(default_factory=TitanTransformer)
    encoder_dim: int = 256
    decoder: TitanTransformer | None = None
    decoders: dict[str, TitanTransformer] = pydantic.Field(default_factory=dict)
    decoder_dim: int | None = None
    n_register_tokens: int = pydantic.Field(default=0, ge=0)
    modality_embedding: bool = True
    modality_dropout: float = pydantic.Field(default=0.0, ge=0.0, le=1.0)
    train_masking: MaskingStrategy = pydantic.Field(default_factory=RandomMask)
    validation_masking: dict[str, MaskingStrategy] = pydantic.Field(
        default_factory=lambda: dict[str, MaskingStrategy](joint=RandomMask())
    )
    tied_modalities: list[set[str]] = pydantic.Field(default_factory=list)
    time_offset: TimeOffset | None = None

    @pydantic.model_validator(mode="after")
    def _ties_are_disjoint_groups_of_tokenizers(self) -> tp.Self:
        tied = [modality for group in self.tied_modalities for modality in group]
        if unknown := sorted(set(tied) - set(self.tokenizers)):
            raise ValueError(f"tied modalities {unknown} need tokenizers")
        singles = any(len(group) < 2 for group in self.tied_modalities)
        if singles or len(tied) != len(set(tied)):
            raise ValueError(
                "tied_modalities must be disjoint groups of 2+ modalities, got "
                f"{self.tied_modalities}"
            )
        return self

    def build(
        self,
        feature_specs: dict[str, FeatureSpec],
        tokenizers: dict[str, Tokenizer] | None = None,
    ) -> "PretrainedModule":
        config = (
            self
            if tokenizers is None
            else self.model_copy(update={"tokenizers": tokenizers})
        )
        return PretrainedModule(feature_specs, config=config)


class PretrainedModule(nn.Module):
    """The ``nn.Module`` built from a :class:`PretrainedModel` config.

    Parameters
    ----------
    feature_specs : dict[str, FeatureSpec]
        Static description of every *extractor* stream (keyed by extractor name).
    config : PretrainedModel
        The parent config, which carries the per-modality ``tokenizers``.
    """

    def __init__(
        self,
        feature_specs: dict[str, FeatureSpec],
        config: PretrainedModel,
    ) -> None:
        super().__init__()
        self.config = config
        self.feature_specs = feature_specs
        if config.encoder is None:
            raise ValueError("PretrainedModel requires an encoder")
        self.encoder_dim = config.encoder_dim
        has_decoder = config.decoder is not None or bool(config.decoders)
        self.decoder_dim = (
            config.decoder_dim
            if has_decoder and config.decoder_dim is not None
            else self.encoder_dim
        )

        self.tokenizers: dict[str, TokenizerModule] = nn.ModuleDict()  # type: ignore[assignment]
        self.mask_tokens = nn.ParameterDict()
        for modality, tokenizer in config.tokenizers.items():
            # One tokenizer per extractor. Skip modalities missing from the data
            # (e.g. a config lists more modalities than the study provides).
            if modality not in feature_specs:
                logger.info("Skipping modality %r: missing extractor spec", modality)
                continue
            self.tokenizers[modality] = tokenizer.build(
                feature_specs[modality],
                modality=modality,
                encoder_dim=self.encoder_dim,
                decoder_dim=self.decoder_dim,
                modality_embedding=config.modality_embedding,
            )
            self.mask_tokens[modality] = nn.Parameter(torch.zeros(self.decoder_dim))

        self.register_tokens: nn.Parameter | None = None
        if config.n_register_tokens:
            self.register_tokens = nn.Parameter(
                torch.randn(config.n_register_tokens, self.encoder_dim) * 0.02
            )
        self.encoder = config.encoder.build(self.encoder_dim)
        self.encoder_to_decoder: nn.Module | None = None
        self.decoder: nn.Module | None = None
        self.decoders = nn.ModuleDict()
        if has_decoder:
            self.encoder_to_decoder = (
                nn.Identity()
                if self.encoder_dim == self.decoder_dim
                else nn.Linear(self.encoder_dim, self.decoder_dim)
            )
            for modality in self.tokenizers:
                if modality in config.decoders:
                    self.decoders[modality] = config.decoders[modality].build(
                        self.decoder_dim
                    )
            if set(self.tokenizers) - set(self.decoders):
                if config.decoder is None:
                    missing = sorted(set(self.tokenizers) - set(self.decoders))
                    raise ValueError(
                        f"Modalities {missing} have no entry in decoders and no "
                        "shared decoder is configured"
                    )
                self.decoder = config.decoder.build(self.decoder_dim)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def has_decoder(self) -> bool:
        return self.decoder is not None or len(self.decoders) > 0

    # -- embeddings --------------------------------------------------------
    def _apply_mask_token(
        self, modality: str, tokens: NamedTensor, mask: NamedTensor
    ) -> NamedTensor:
        """Replace masked positions with the learned per-modality mask token.

        Returns tokens in positions-last layout ``(batch, *extra, time, hidden)``.
        """
        positions = tokens.positions
        x = tokens.align_to(BATCH, *positions, HIDDEN)
        m = mask.align_to(BATCH, *positions).tensor.unsqueeze(-1)
        mask_tok = self.mask_tokens[modality].to(x.tensor.dtype)
        out = torch.where(m, mask_tok, x.tensor)
        return x.like(out)

    def _append_register_tokens(self, seq: torch.Tensor) -> torch.Tensor:
        if self.register_tokens is None:
            return seq
        regs = self.register_tokens.to(dtype=seq.dtype, device=seq.device)
        regs = regs.unsqueeze(0).expand(seq.shape[0], -1, -1)
        return torch.cat([seq, regs], dim=1)

    def _drop_modalities(
        self,
        prepared: _PreparedBatch,
    ) -> _PreparedBatch:
        """Drop whole modalities for this training step, shared across the batch."""
        p = self.config.modality_dropout
        if not self.training or p <= 0 or not prepared.patches:
            return prepared
        modalities = list(prepared.patches)
        device = next(iter(prepared.patches.values())).tensor.device
        keep = torch.rand(len(modalities), device=device) >= p
        if not keep.any():
            keep[torch.randint(len(modalities), (), device=device)] = True
        return prepared.select(
            modality for modality, kept in zip(modalities, keep.tolist()) if kept
        )

    def _offset_times(self, prepared: _PreparedBatch) -> _PreparedBatch:
        """Shift every token time of each window by one random draw (training only,
        see :class:`TimeOffset`), as per-sample times that both the encoder and the
        decoder ``TimeInSeconds`` embeddings read."""
        config = self.config.time_offset
        if config is None or not self.training or not prepared.patches:
            return prepared
        first = next(iter(prepared.patches.values()))
        batch, device = first.size(BATCH), first.tensor.device
        offsets = torch.rand(batch, device=device) * config.max_seconds
        patches = {}
        for modality, tokens in prepared.patches.items():
            positions = dict(tokens.dim_positions)
            for dim, embedder in self.tokenizers[modality].encoder_pos_embeds.items():
                if not isinstance(embedder, _TimeInSecondsEmbeddingModule):
                    continue
                if not tokens.has(dim):
                    continue
                times = positions.get(dim)
                if times is None:  # (batch, length, [seconds, share])
                    seconds = embedder.grid_seconds(tokens, dim)
                    times = torch.stack([seconds, torch.ones_like(seconds)], dim=-1)
                times = times.clone()
                times[..., 0] = times[..., 0] + offsets[:, None].to(times.dtype)
                positions[dim] = times
            patches[modality] = tokens.like(tokens.tensor, dim_positions=positions)
        return dataclasses.replace(prepared, patches=patches)

    def _patchify_batch(self, batch: tp.Any, subsample: bool = False) -> _PreparedBatch:
        """Patchify and compute validity for each present modality, without tokens;
        ``subsample``: the pretraining objective's patches (see
        :meth:`~neuraltrain.pretrain.patching.Patchifier.select_patches`)."""
        data = batch.data if hasattr(batch, "data") else batch
        subject_ids = data.get("subject_id")
        channel_positions = data.get("channel_positions")
        patches_by_modality: dict[str, NamedTensor] = {}
        valid_by_modality: dict[str, NamedTensor] = {}
        groups = {m: group for group in self.config.tied_modalities for m in group}
        for modality, tokenizer in self.tokenizers.items():
            if modality not in data:
                continue
            drawn = [
                patches_by_modality[m]
                for m in groups.get(modality, ())
                if m in patches_by_modality
            ]
            rows = drawn[0].dim_indices if drawn else None  # the group's draw
            patches = tokenizer.patchify(data, subsample=subsample, rows=rows)
            patches_by_modality[modality] = patches
            valid = tokenizer.token_validity(patches)
            bad = tokenizer.bad_token_mask(patches) if subsample else None
            if bad is not None:
                valid = valid.like(valid.tensor & ~bad.to(valid.tensor.device))
            valid_by_modality[modality] = valid
        return _PreparedBatch(
            tokens={},
            patches=patches_by_modality,
            valid=valid_by_modality,
            subject_ids=subject_ids,
            channel_positions=channel_positions,
        )

    def _embed(
        self, prepared: _PreparedBatch, masks: dict[str, NamedTensor] | None = None
    ) -> _PreparedBatch:
        """Embed the patches, skipping ``masks`` (see :meth:`TokenizerModule.embed`)."""
        tokens = {
            modality: self.tokenizers[modality].embed(
                patches,
                subject_ids=prepared.subject_ids,
                channel_positions=prepared.channel_positions,
                mask=None if masks is None else masks[modality],
            )
            for modality, patches in prepared.patches.items()
        }
        return dataclasses.replace(prepared, tokens=tokens)

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        batch: tp.Any,
        masking: dict[str, MaskingStrategy],
    ) -> dict[str, dict[str, dict[str, TargetOutput]]]:
        """Run the model and return per-modality, per-masking reconstructions.

        Parameters
        ----------
        masking : dict[str, MaskingStrategy]
            Masking strategies to apply, keyed by label. Each strategy gets its
            own encoder pass. Training mode requires exactly one strategy;
            evaluation mode permits several.

        Returns
        -------
        dict[modality, dict[masking_label, dict[target, TargetOutput]]]: each target's
        predictions of the masked tokens and its target
        (:class:`~neuraltrain.pretrain.targets.TargetOutput`).
        """
        if self.training and len(masking) != 1:
            raise ValueError(
                "PretrainedModule.forward accepts exactly one masking strategy while "
                "training; use MultiMask or CombinedMask for a single encoder pass"
            )

        prepared = self._drop_modalities(self._patchify_batch(batch, subsample=True))
        targets_by_modality = {
            modality: self.tokenizers[modality].target_outputs(
                prepared.patches[modality], prepared.valid[modality]
            )
            for modality in prepared.patches
        }

        # One encoder pass per masking strategy (masks change the encoder input).
        outputs: dict[str, dict[str, dict[str, TargetOutput]]] = {
            modality: {} for modality in prepared.patches
        }
        invalid = {m: valid.like(~valid.tensor) for m, valid in prepared.valid.items()}
        # valid tokens once for several strategies, visible ones per strategy for one
        shared = self._embed(prepared, invalid) if len(masking) > 1 else None
        for mask_label, strategy in masking.items():
            # ``apply`` restricts the sampled mask to real channels, so padded
            # positions are never reconstruction targets (see MaskingStrategy).
            plan = self._tie(
                strategy.apply_plan(prepared.patches, valid=prepared.valid),
                prepared.valid,
            )
            valid = prepared.valid
            if plan.keep is not None:
                valid = {}
                for modality, keep in plan.keep.items():
                    original = prepared.valid[modality].align_to(*keep.dims)
                    valid[modality] = keep.like(keep.tensor & original.tensor)
            if shared is None:
                skip = {
                    m: mask.like(mask.tensor | ~valid[m].align_to(*mask.dims).tensor)
                    for m, mask in plan.masks.items()
                }
                current = self._embed(self._offset_times(prepared), skip)
            else:
                current = shared
            current = dataclasses.replace(current, valid=valid)
            hidden_by_modality = self._forward_sequence(current, plan.masks)

            for modality, hidden in hidden_by_modality.items():
                # ``masks`` are already restricted to real channels by
                # ``MaskingStrategy.apply``, so padded positions are not targets.
                mask = plan.masks[modality].align_to(BATCH, *hidden.positions).tensor
                dim_indices = prepared.patches[modality].dim_indices
                preds = self.tokenizers[modality].unembed(
                    hidden.tensor,
                    subject_ids=prepared.subject_ids,
                    channel_positions=prepared.channel_positions,
                    mask=mask,
                    dim_indices=dim_indices,
                )
                outputs[modality][mask_label] = {
                    name: tp.cast(
                        TargetOutput,
                        {
                            **parts,
                            "pred": preds[name],
                            "mask": mask,
                            "dim_indices": dim_indices,
                        },
                    )
                    for name, parts in targets_by_modality[modality].items()
                }
        return outputs

    def _tie(self, plan: MaskingPlan, valid: dict[str, NamedTensor]) -> MaskingPlan:
        """``plan`` where each tied modality takes the kept tokens and masks (where its
        own tokens are valid) of its group's first modality in ``plan``, in ``tokenizers``
        order."""
        ties: dict[str, str] = {}
        for group in self.config.tied_modalities:
            present = [m for m in self.tokenizers if m in group and m in plan.masks]
            ties.update((modality, present[0]) for modality in present[1:])
        if not ties:
            return plan

        def tie(
            by_modality: dict[str, NamedTensor], masks: bool
        ) -> dict[str, NamedTensor]:
            tied = dict(by_modality)
            for modality, other in ties.items():
                own = by_modality[modality]
                tensor = by_modality[other].align_to(*own.dims).tensor
                if tensor.shape != own.tensor.shape:
                    raise ValueError(
                        f"{modality!r} {tuple(own.tensor.shape)} cannot be tied to "
                        f"{other!r} {tuple(tensor.shape)}: different positions"
                    )
                if masks:
                    tensor = tensor & valid[modality].align_to(*own.dims).tensor
                tied[modality] = NamedTensor(tensor, own.dims)
            return tied

        keep = None if plan.keep is None else tie(plan.keep, masks=False)
        return MaskingPlan(tie(plan.masks, masks=True), keep)

    @torch.no_grad()
    def encode(self, batch: tp.Any) -> dict[str, NamedTensor]:
        """Full-context encoder representations per modality (nothing masked).

        Returns one :class:`NamedTensor` ``(batch, *positions, hidden)`` per present
        modality: every token attends to every other (no masking, no mask-token
        substitution), so these are the frozen representations a linear probe reads (see
        :class:`~neuraltrain.pretrain.callbacks.LinearProbeMonitor`). Always uses the
        encoder path even when an MAE decoder is configured.

        Unlike :meth:`forward`, modality dropout does not apply. Padded channels
        remain in the dense output layout but are excluded as attention keys.
        """
        prepared = self._embed(self._patchify_batch(batch))
        return self._forward_sequence(prepared)

    @torch.no_grad()
    def encode_registers(self, batch: tp.Any) -> torch.Tensor:
        """Return full-context register representations after the encoder.

        The returned tensor has shape ``(batch, n_register_tokens, encoder_dim)``.
        As in :meth:`encode`, modality dropout and the optional decoder do not apply.
        """
        if self.register_tokens is None:
            raise RuntimeError(
                "Cannot encode register tokens because n_register_tokens is 0"
            )
        prepared = self._embed(self._patchify_batch(batch))
        packed = self._prepare_encoder_sequence(prepared)
        return self._run_encoder(packed.sequence, packed.valid, return_registers=True)

    def _forward_sequence(
        self,
        prepared: _PreparedBatch,
        masks: dict[str, NamedTensor] | None = None,
    ) -> dict[str, NamedTensor]:
        """Encode a prepared batch, optionally reconstructing through the decoder."""
        use_decoder = masks is not None and self.has_decoder
        packed = self._prepare_encoder_sequence(prepared, masks)
        if not use_decoder:
            encoded = self._run_encoder(packed.sequence, packed.valid)
            return self._unpack_modalities(encoded, packed.layout)

        assert packed.mask is not None
        # A token is encoded only if it is both unmasked and a real channel; padded
        # (invalid) tokens are excluded from the encoder's visible set entirely.
        visible = ~packed.mask
        if packed.valid is not None:
            visible = visible & packed.valid
        encoded_visible = self._encode_visible(packed.sequence, visible)

        restored = self._restore_visible(visible, encoded_visible, packed.layout.lengths)

        tokens_by_modality = self._unpack_modalities(restored, packed.layout)
        decoder_modalities: dict[str, NamedTensor] = {}
        for modality, tokens in tokens_by_modality.items():
            decoder_modalities[modality] = self.tokenizers[
                modality
            ].add_decoder_embeddings(tokens)
        decoder_packed = self._pack_modalities(decoder_modalities)
        dec_seq = decoder_packed.sequence
        lengths = decoder_packed.layout.lengths
        offsets: dict[str, tuple[int, int]] = {}
        start = 0
        for modality, length in lengths.items():
            offsets[modality] = (start, start + length)
            start += length

        decoded_by_modality: dict[str, NamedTensor] = {}
        for decoder, modalities in self._decoder_groups(lengths):
            # A decoder sees every visible token as context but only the mask
            # tokens of the modalities it reconstructs. Invalid tokens (padding
            # and subsampled-out tokens) are never targets nor context; their
            # positions are left as zeros in the dense output.
            if len(modalities) == len(lengths):
                select = packed.valid
            else:
                own = torch.zeros(
                    dec_seq.shape[1], dtype=torch.bool, device=dec_seq.device
                )
                for modality in modalities:
                    own[slice(*offsets[modality])] = True
                select = visible | own[None, :]
                if packed.valid is not None:
                    select = select & packed.valid
            if select is None:
                decoded = decoder(dec_seq)
            else:
                dec_input, dec_mask = self._left_pack(dec_seq, select)
                packed_decoded = decoder(dec_input, mask=dec_mask)
                decoded = self._left_unpack(
                    packed_decoded, select, packed_decoded.new_zeros(())
                )
            unpacked = self._unpack_modalities(decoded, decoder_packed.layout)
            decoded_by_modality.update({m: unpacked[m] for m in modalities})
        return {m: decoded_by_modality[m] for m in lengths}

    def _decoder_groups(
        self, modalities: tp.Iterable[str]
    ) -> list[tuple[nn.Module, list[str]]]:
        """Pair each decoder with the modalities it reconstructs."""
        groups: list[tuple[nn.Module, list[str]]] = []
        shared: list[str] = []
        for modality in modalities:
            if modality in self.decoders:
                groups.append((self.decoders[modality], [modality]))
            else:
                shared.append(modality)
        if shared:
            assert self.decoder is not None
            groups.append((self.decoder, shared))
        return groups

    def _run_encoder(
        self,
        sequence: torch.Tensor,
        valid: torch.Tensor | None = None,
        *,
        return_registers: bool = False,
    ) -> torch.Tensor:
        """Run the encoder and return either data or register tokens."""
        sequence = self._append_register_tokens(sequence)
        if valid is not None and self.register_tokens is not None:
            register_valid = torch.ones(
                valid.shape[0],
                self.config.n_register_tokens,
                dtype=torch.bool,
                device=valid.device,
            )
            valid = torch.cat([valid, register_valid], dim=1)
        sequence = self.encoder(sequence, mask=valid)
        if self.register_tokens is None:
            return sequence
        n_registers = self.config.n_register_tokens
        if return_registers:
            return sequence[:, -n_registers:]
        return sequence[:, :-n_registers]

    def _prepare_encoder_sequence(
        self,
        prepared: _PreparedBatch,
        masks: dict[str, NamedTensor] | None = None,
    ) -> _PackedSequence:
        """Apply encoder embeddings and pack modalities into one sequence."""
        replace_masked = masks is not None and not self.has_decoder
        modalities: dict[str, NamedTensor] = {}
        for modality, tokens in prepared.tokens.items():
            if replace_masked:
                assert masks is not None
                tokens = self._apply_mask_token(modality, tokens, masks[modality])
            modalities[modality] = self.tokenizers[modality].add_encoder_embeddings(
                tokens.align_to(BATCH, *tokens.positions, HIDDEN),
            )
        return self._pack_modalities(
            modalities,
            masks=masks,
            valid=prepared.valid,
        )

    @staticmethod
    def _pack_modalities(
        modalities: dict[str, NamedTensor],
        masks: dict[str, NamedTensor] | None = None,
        valid: dict[str, NamedTensor] | None = None,
    ) -> _PackedSequence:
        """Flatten and concatenate named modalities and their position masks."""
        if not modalities:
            raise ValueError("Cannot pack an empty set of modalities")
        flats: list[torch.Tensor] = []
        flat_masks: list[torch.Tensor] = []
        flat_valids: list[torch.Tensor] = []
        lengths: dict[str, int] = {}
        pos_sizes: dict[str, dict[str, int]] = {}
        dim_positions: dict[str, dict[str, torch.Tensor]] = {}
        for modality, tokens in modalities.items():
            flat, sizes = tokens.flatten_positions(feature_dim=HIDDEN, into="token")
            flats.append(flat.tensor)
            lengths[modality] = flat.size("token")
            pos_sizes[modality] = sizes
            dim_positions[modality] = tokens.dim_positions

            if masks is not None:
                mask_nt = masks[modality].align_to(BATCH, *masks[modality].positions)
                flat_masks.append(mask_nt.tensor.reshape(mask_nt.size(BATCH), -1).bool())
            if valid is not None:
                modality_valid = valid[modality]
                valid_nt = modality_valid.align_to(BATCH, *modality_valid.positions)
                flat_valids.append(
                    valid_nt.tensor.reshape(valid_nt.size(BATCH), -1).bool()
                )

        seq = torch.cat(flats, dim=1)
        mask = torch.cat(flat_masks, dim=1) if flat_masks else None
        valid_flat = torch.cat(flat_valids, dim=1) if flat_valids else None
        return _PackedSequence(
            sequence=seq,
            layout=_SequenceLayout(
                lengths=lengths,
                position_sizes=pos_sizes,
                dim_positions=dim_positions,
            ),
            mask=mask,
            valid=valid_flat,
        )

    @staticmethod
    def _unpack_modalities(
        seq: torch.Tensor,
        layout: _SequenceLayout,
    ) -> dict[str, NamedTensor]:
        out: dict[str, NamedTensor] = {}
        offset = 0
        for modality, length in layout.lengths.items():
            chunk = seq[:, offset : offset + length]
            offset += length
            flat = NamedTensor(chunk, (BATCH, "token", HIDDEN))
            out[modality] = NamedTensor.unflatten_positions(
                flat,
                layout.position_sizes[modality],
                feature_dim=HIDDEN,
                into="token",
                dim_positions=layout.dim_positions[modality],
            )
        return out

    @staticmethod
    def _left_pack(
        seq: torch.Tensor, select: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-pack each row's selected tokens, in their order, into
        ``(batch, max_count, hidden)``; ``packed_mask`` marks them and serves as the
        key-padding mask of the packed sequence, whose other tokens are arbitrary.
        """
        counts = select.sum(dim=1)
        max_count = int(counts.max()) if counts.numel() else 0
        order = select.to(torch.uint8).sort(dim=1, descending=True, stable=True)
        index = order.indices[:, :max_count, None].expand(-1, -1, seq.shape[-1])
        packed_mask = (
            torch.arange(max_count, device=seq.device)[None, :] < counts[:, None]
        )
        return seq.gather(1, index), packed_mask

    @staticmethod
    def _left_unpack(
        packed: torch.Tensor, select: torch.Tensor, fill: torch.Tensor
    ) -> torch.Tensor:
        """Inverse of :meth:`_left_pack`: ``(batch, n, hidden)`` tokens, ``packed``'s
        at ``select`` and ``fill`` (broadcast) elsewhere."""
        fill = fill.to(packed.dtype)
        if packed.shape[1] == 0:
            return fill.expand(*select.shape, packed.shape[-1])
        rank = (select.cumsum(dim=1) - 1).clamp(min=0)
        tokens = packed.gather(1, rank[..., None].expand(-1, -1, packed.shape[-1]))
        return torch.where(select[..., None], tokens, fill)

    def _encode_visible(self, seq: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        packed, packed_mask = self._left_pack(seq, visible)
        if packed.shape[1] == 0:
            assert self.encoder_to_decoder is not None
            return self.encoder_to_decoder(packed)
        encoded = self._run_encoder(packed, packed_mask)
        assert self.encoder_to_decoder is not None
        return self.encoder_to_decoder(encoded)

    def _restore_visible(
        self,
        visible: torch.Tensor,
        encoded_visible: torch.Tensor,
        lengths: dict[str, int],
    ) -> torch.Tensor:
        mask_tokens = torch.cat(
            [self.mask_tokens[modality].expand(n, -1) for modality, n in lengths.items()]
        )
        return self._left_unpack(encoded_visible, visible, mask_tokens)
