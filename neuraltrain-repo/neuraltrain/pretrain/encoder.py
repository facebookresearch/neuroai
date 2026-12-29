# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A pretraining checkpoint as a standalone encoder, through NeuralBench's
external-model API (:class:`PretrainedEncoder`, :func:`load_encoder`)."""

import copy
import itertools
import json
import math
import typing as tp
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.utils.checkpoint import checkpoint

import neuralset as ns

from .model import PretrainedModel, PretrainedModule
from .named import HIDDEN
from .patching import NonOverlapping
from .tokenizer import channel_position_dims, position_extractor_key
from .utils import FeatureSpec

Representation = tp.Literal["tokens", "registers"]
#: patches a frozen ViT-B encodes at once on an 80 GB H100: 64 windows of 306
#: channels x 6 time patches
NO_GRAD_BATCH_PATCHES = 64 * 306 * 6
#: patches a ViT-B fine-tunes at once on an 80 GB H100: 32 windows of 306 channels x
#: 6 time patches
GRAD_BATCH_PATCHES = 32 * 306 * 6
#: a release on the Hugging Face Hub: ``hf://<repo>[@<revision>]`` (:func:`is_release`)
HUB_PREFIX = "hf://"
#: the tokenizer modules only pretraining's reconstruction reads (:func:`wrap_encoder`
#: drops them), which a release may leave out with the decoder and the mask tokens
RECONSTRUCTION_MODULES = (
    "heads",
    "targets",
    "decoder_pos_embeds",
    "decoder_modality_embed",
)


def reconstruction_only(key: str) -> bool:
    """Whether the state-dict ``key`` belongs to a module only reconstruction reads."""
    parts = key.split(".")
    if parts[0] in ("decoder", "decoders", "encoder_to_decoder", "mask_tokens"):
        return True
    return (
        parts[0] == "tokenizers" and len(parts) > 2 and parts[2] in RECONSTRUCTION_MODULES
    )


#: encoder depth x width of the ViT-B that GRAD_BATCH_PATCHES fits on an 80 GB H100
REFERENCE_ENCODER_SIZE = 12 * 768


def neuro_modality(tokenizers: tp.Mapping[str, tp.Any], device: str | None = None) -> str:
    """Tokenizer of ``device`` (``"meg"`` / ``"eeg"``) if the model has one, else ``"neuro"``."""
    return device if device is not None and device in tokenizers else "neuro"


class PretrainedEncoder(nn.Module):
    """Expose a pretrained encoder through NeuralBench's external-model API: it reads
    every channel (:meth:`~neuraltrain.pretrain.model.PretrainedModule.encode` never
    subsamples).

    A position extractor whose ``FEATURE_LAYOUT`` has ``region`` and ``type``
    columns (e.g. ``IeegChannelFeatures``) gets ``channel_positions`` followed by
    NeuralBench's ``channel_regions`` and ``channel_types`` (``data.channel_regions``
    / ``data.channel_types``), unknown where the task extracts none. Other position
    extractors (e.g. ``MegChannelFeatures``) get ``channel_positions`` as is.

    Without gradients (validation, test, a frozen encoder), a batch runs in sub-batches
    of at most :data:`NO_GRAD_BATCH_PATCHES` channel (fMRI: surface patch) x time
    patches; with them, in recomputed sub-batches of at most ``max_batch_patches``
    (:func:`sub_batch`).

    ``variants``: tokenizers of other preprocessings of the same channels (e.g. a band
    envelope), whose inputs ``forward`` reads from ``neuro_variants``; their tokens
    follow ``modality``'s. One missing there adds no token (e.g. NeuralBench's dummy
    forward, which passes ``x`` and its positions only).
    """

    #: training: sub-batches of at most this many patches (:func:`sub_batch`)
    max_batch_patches: int | None = None
    #: sub-batches of at most this many windows
    max_batch_size: int | None = None
    variants: tuple[str, ...] = ()

    def __init__(
        self,
        model: PretrainedModule,
        *,
        preprocessor: nn.Module | None = None,
        frequency_bins: int | None = None,
        representation: Representation = "tokens",
        modality: str = "neuro",
        variants: tp.Sequence[str] = (),
    ) -> None:
        super().__init__()
        if representation == "registers" and model.register_tokens is None:
            raise ValueError(
                "register representation requires at least one register token"
            )
        if preprocessor is not None and frequency_bins is not None:
            raise ValueError("preprocessor and frequency_bins are mutually exclusive")
        if frequency_bins is not None and frequency_bins < 1:
            raise ValueError("frequency_bins must be positive")
        self.model = model
        self.preprocessor = preprocessor
        self.frequency_bins = frequency_bins
        self.representation = representation
        self.modality = modality

        patchifiers = model.config.tokenizers[modality].patchifiers
        self.spatial_patch_size = getattr(patchifiers["space"], "patch_size", None) or 1
        time_patchifier = patchifiers["time"]
        assert isinstance(time_patchifier, NonOverlapping)
        # one time patch per sample (``num_patches="all"``) leaves patch_size unset
        self.time_patch_size = time_patchifier.patch_size or 1
        self.space_layout = patchifiers["space"].layout()
        position_dims = channel_position_dims(patchifiers)
        if len(position_dims) > 1:
            raise ValueError(
                "NeuralBench wrapping supports at most one ChannelPositions dimension"
            )
        self.position_key = (
            position_extractor_key(modality, position_dims[0]) if position_dims else None
        )
        self.time_position_key = (
            position_extractor_key(modality, "time")
            if patchifiers["time"].position_extractor is not None
            else None
        )
        extractor = (
            patchifiers[position_dims[0]].position_extractor if position_dims else None
        )
        layout = getattr(extractor, "FEATURE_LAYOUT", None)
        self.feature_layout: dict[str, int] | None = (
            layout if layout is not None and {"region", "type"} <= set(layout) else None
        )
        self.variants = tuple(variants)
        if self.variants and (preprocessor is not None or frequency_bins is not None):
            raise ValueError("variants take neither a preprocessor nor frequency_bins")
        #: variant -> (time patch size, channel positions' batch key)
        self.variant_keys: dict[str, tuple[int, str | None]] = {}
        for variant in self.variants:
            own = model.config.tokenizers[variant].patchifiers
            if channel_position_dims(own) != position_dims:
                raise ValueError(
                    f"variant {variant!r} reads other positions than {modality!r}"
                )
            assert isinstance(own["time"], NonOverlapping)
            self.variant_keys[variant] = (
                own["time"].patch_size or 1,
                position_extractor_key(variant, position_dims[0])
                if position_dims
                else None,
            )

    def extra_repr(self) -> str:
        # NeuralBench keys its cache on str(model) plus the weights, so settings
        # that change the output without touching a weight have to appear here.
        out = (
            f"representation={self.representation}, frequency_bins={self.frequency_bins}"
        )
        if self.space_layout is not None:
            out += f", space_patches={self.space_layout}"
            out += f", time_patch_size={self.time_patch_size}"
        # same outputs, but a pickled encoder is stored under its digest
        if self.max_batch_patches is not None:
            out += f", max_batch_patches={self.max_batch_patches}"
        if self.max_batch_size is not None:
            out += f", max_batch_size={self.max_batch_size}"
        if self.variants:
            out += f", variants={list(self.variants)}"
        return out

    def forward(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        channel_regions: torch.Tensor | None = None,
        channel_types: torch.Tensor | None = None,
        neuro_variants: tp.Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        neuro_variants = neuro_variants or {}
        if unknown := sorted(set(neuro_variants) - set(self.variants)):
            raise ValueError(
                f"neuro_variants {unknown} not in the encoder's {self.variants}"
            )
        inputs = (x, channel_positions, channel_regions, channel_types)
        patches = x.shape[1] * math.ceil(x.shape[-1] / self.time_patch_size)
        names = [name for name in self.variants if name in neuro_variants]
        if not names:
            return self._in_sub_batches(self._encode, inputs, patches)

        def encode(*inputs: torch.Tensor | None) -> torch.Tensor:
            x, positions, regions, types, *values = inputs
            assert x is not None and positions is not None
            variants = {n: v for n, v in zip(names, values) if v is not None}
            return self._encode(x, positions, regions, types, variants=variants)

        variants = tuple(neuro_variants[name] for name in names)
        return self._in_sub_batches(
            encode, (*inputs, *variants), patches * (1 + len(names))
        )

    def _in_sub_batches(
        self,
        encode: tp.Callable[..., torch.Tensor],
        inputs: tuple[torch.Tensor | None, ...],
        patches: int | None = None,
    ) -> torch.Tensor:
        """``encode(*inputs)``, split along the batch axis into sub-batches of at most
        :data:`NO_GRAD_BATCH_PATCHES` (no gradients) or ``max_batch_patches``
        (gradients) patches, ``patches`` per window, and of ``max_batch_size``
        windows. The tokens are the same; with gradients, each sub-batch's
        activations are recomputed in the backward pass instead of being kept (one
        more forward pass), so the whole batch's gradients take a sub-batch's memory."""
        batch = len(inputs[0])  # type: ignore[arg-type]
        grads = torch.is_grad_enabled() and (
            any(p.requires_grad for p in self.parameters())
            or any(t is not None and t.requires_grad for t in inputs)
        )
        budget = self.max_batch_patches if grads else NO_GRAD_BATCH_PATCHES
        windows = self.max_batch_size or batch
        if patches is not None and budget is not None:
            windows = min(windows, max(1, budget // patches))
        if batch <= windows:
            return encode(*inputs)
        parts = zip(
            *(itertools.repeat(None) if t is None else t.split(windows) for t in inputs)
        )
        if not grads:
            return torch.cat([encode(*part) for part in parts])
        return torch.cat(
            [checkpoint(encode, *part, use_reentrant=False) for part in parts]
        )

    def _encode(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        channel_regions: torch.Tensor | None = None,
        channel_types: torch.Tensor | None = None,
        sample_times: torch.Tensor | None = None,
        variants: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``variants``: inputs of :attr:`variants`, by name."""
        variants = dict(variants or {})
        if x.ndim != 3:
            raise ValueError(
                f"expected input shaped (batch, channels, samples), got {x.shape}"
            )
        physical_channels = channel_positions.shape[1]
        if channel_positions.shape[0] != x.shape[0]:
            raise ValueError(
                "channel_positions must match x's batch axis; "
                f"got {channel_positions.shape} for {x.shape}"
            )
        if self.frequency_bins is None:
            if x.shape[1] != physical_channels:
                raise ValueError(
                    "channel_positions must match x's channel axis; "
                    f"got {channel_positions.shape} for {x.shape}"
                )
        elif x.shape[1] == physical_channels * self.frequency_bins:
            x = x.unflatten(1, (physical_channels, self.frequency_bins))
        elif x.shape[1] == physical_channels:
            # NeuralBench's extractor-agnostic check_model probe supplies one value
            # per physical channel. Repeat it across frequency bins so the probe can
            # still exercise the checkpoint's spatial and temporal shape handling.
            x = x.unsqueeze(2).expand(-1, -1, self.frequency_bins, -1)
        else:
            raise ValueError(
                f"expected {physical_channels} physical or "
                f"{physical_channels * self.frequency_bins} flattened channels, "
                f"got {x.shape[1]}"
            )

        for name, variant in variants.items():
            if variant.shape[:2] != x.shape[:2]:
                raise ValueError(
                    f"neuro_variants[{name!r}] {tuple(variant.shape)} must have x's "
                    f"windows and channels, {tuple(x.shape[:2])}"
                )
        missing_channels = (-physical_channels) % self.spatial_patch_size
        if missing_channels:
            x, *padded = (
                torch.cat([t, t.new_zeros(t.shape[0], missing_channels, *t.shape[2:])], 1)
                for t in (x, *variants.values())
            )
            variants = dict(zip(variants, padded))
            virtual_positions = channel_positions.mean(dim=1, keepdim=True).expand(
                -1, missing_channels, -1
            )
            channel_positions = torch.cat([channel_positions, virtual_positions], dim=1)

        if self.preprocessor is not None:
            x = self.preprocessor(x)

        missing_samples = (-x.shape[-1]) % self.time_patch_size
        if missing_samples:
            x = F.pad(x, (0, missing_samples))
            if sample_times is not None:
                sample_times = F.pad(sample_times, (0, 0, 0, missing_samples))

        data = {self.modality: x, "channel_positions": channel_positions}
        if sample_times is not None:
            if self.time_position_key is None:
                raise ValueError("the encoder's time patchifier reads no time positions")
            data[self.time_position_key] = sample_times
        features = (
            channel_positions
            if self.feature_layout is None
            else _channel_features(
                self.feature_layout, channel_positions, channel_regions, channel_types
            )
        )
        if self.position_key is not None:
            data[self.position_key] = features
        for name, variant in variants.items():
            patch_size, position_key = self.variant_keys[name]
            data[name] = F.pad(variant, (0, (-variant.shape[-1]) % patch_size))
            if position_key is not None:
                data[position_key] = features
        prepared = self.model._embed(self.model._patchify_batch(data))
        if self.representation == "tokens":
            encoded = self.model._forward_sequence(prepared)
            parts = []
            for modality in (self.modality, *variants):
                tokens = encoded[modality]
                valid = prepared.valid[modality].align_to(*tokens.dims_except(HIDDEN))
                # zeroed padding (e.g. per_recording's channels), which NeuralBench's
                # mean and attentive pooling skip
                tensor = tokens.tensor.masked_fill(~valid.tensor.unsqueeze(-1), 0.0)
                # The tokenizer keeps one axis per patched dimension (space,
                # frequency, time), but NeuralBench's probes read a single token
                # axis: its mean/first aggregations reject anything deeper, and its
                # attentive pooler flattens to (batch, tokens, dim) anyway.
                parts.append(tensor.flatten(1, -2))
            return torch.cat(parts, dim=1)
        packed = self.model._prepare_encoder_sequence(prepared)
        return self.model._run_encoder(
            packed.sequence, packed.valid, return_registers=True
        )


def _channel_features(
    layout: dict[str, int],
    positions: torch.Tensor,
    regions: torch.Tensor | None,
    types: torch.Tensor | None,
) -> torch.Tensor:
    """*layout* rows: *positions*, then the region codes and type of the leading
    channels, ``ChannelPositions.INVALID_VALUE`` where NeuralBench gives none;
    *positions* already in rows of *layout* (an encoder's own extractor as
    NeuralBench's ``channel_positions``, e.g. fNIRS's) as they are."""
    if positions.shape[-1] == sum(layout.values()) and regions is None and types is None:
        return positions
    invalid = ns.extractors.ChannelPositions.INVALID_VALUE
    features = positions.new_full((*positions.shape[:2], sum(layout.values())), invalid)
    features[..., : layout["position"]] = positions
    start = layout["position"]
    for name, values, missing in (
        ("region", regions, ns.extractors.ChannelRegions.INVALID_VALUE),
        ("type", types, ns.extractors.ChannelType.INVALID_VALUE),
    ):
        width = layout[name]
        if values is not None:
            values = values.reshape(*values.shape[:2], width).to(features)
            features[:, : values.shape[1], start : start + width] = values.masked_fill(
                values == missing, invalid
            )
        start += width
    return features


class PretrainedFmriEncoder(PretrainedEncoder):
    """:class:`PretrainedEncoder` for fMRI, whose NeuralBench tasks have no
    channel positions. ``**kwargs`` satisfies NeuralBench's ``check_forward`` without
    naming ``channel_positions``, which NeuralBench would then read from the batch; the
    encoder always gets zero positions, which a surface tokenizer does not read.
    ``sample_times`` time its tokens."""

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        sample_times: torch.Tensor | None = None,
        **kwargs: tp.Any,
    ) -> torch.Tensor:
        if sample_times is None:
            rate = self.model.feature_specs[self.modality].frequency
            if rate is None:
                raise ValueError("sample_times required: the features have no rate")
            times = (torch.arange(x.shape[-1], device=x.device) + 0.5) / rate
            sample_times = torch.stack([times, torch.ones_like(times)], dim=-1)
            sample_times = sample_times.expand(x.shape[0], -1, -1)
        elif sample_times.shape != (x.shape[0], x.shape[-1], 2):
            raise ValueError(
                f"sample_times {tuple(sample_times.shape)} must be (batch, samples, "
                f"2) of x {tuple(x.shape)}"
            )
        zeros = x.new_zeros(x.shape[0], x.shape[1], 3)

        def encode(x: torch.Tensor, zeros: torch.Tensor, times: torch.Tensor):
            return self._encode(x, zeros, sample_times=times)

        space = self.model.config.tokenizers[self.modality].patchifiers["space"]
        width = x.shape[1] + (-x.shape[1]) % self.spatial_patch_size
        patches = len(space.patch_indices(width))
        patches *= math.ceil(x.shape[-1] / self.time_patch_size)
        inputs = (x, zeros, sample_times.to(x.device))
        return self._in_sub_batches(encode, inputs, patches)


def checkpoint_activations(module: nn.Module) -> nn.Module:
    """Recompute the activations of *module*'s transformer blocks in the backward
    pass instead of storing them: the same outputs and gradients, in much less
    memory (e.g. fine-tuning a ViT-B on 5 s of 306-channel MEG at batch 64)."""
    # deferred: torchtitan imports triton (no macOS wheels)
    from torchtitan.models.llama3.model.model import TransformerBlock

    apply_activation_checkpointing(
        module,
        checkpoint_wrapper_fn=checkpoint_wrapper,
        check_fn=lambda m: isinstance(m, TransformerBlock),
    )
    return module


def grad_batch_patches(model: PretrainedModule) -> int:
    """:data:`GRAD_BATCH_PATCHES` divided by how many times *model*'s encoder (depth x
    width) exceeds :data:`REFERENCE_ENCODER_SIZE`."""
    encoder = model.config.encoder
    assert encoder is not None
    size = encoder.depth * model.config.encoder_dim
    return GRAD_BATCH_PATCHES // math.ceil(size / REFERENCE_ENCODER_SIZE)


def sub_batch(
    encoder: PretrainedEncoder,
    *,
    max_batch_patches: int | None = None,
    max_batch_size: int | None = None,
) -> PretrainedEncoder:
    """A copy of ``encoder`` whose forward passes with gradients run in sub-batches
    of at most ``max_batch_patches`` channel (fMRI: surface patch) x time patches, and
    whose passes with or without them in sub-batches of at most ``max_batch_size``
    windows, recomputed in the backward pass
    (:meth:`PretrainedEncoder._in_sub_batches`): a whole batch's outputs and
    gradients in a sub-batch's memory, with no gradient accumulation over smaller
    batches."""
    for name, value in (
        ("max_batch_patches", max_batch_patches),
        ("max_batch_size", max_batch_size),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive, got {value}")
    batched = copy.deepcopy(encoder)
    batched.max_batch_patches = max_batch_patches
    batched.max_batch_size = max_batch_size
    return batched


def wrap_encoder(
    model: PretrainedModule,
    *,
    preprocessor: nn.Module | None = None,
    frequency_bins: int | None = None,
    representation: Representation = "tokens",
    device: str | None = None,
    activation_checkpointing: bool = False,
    variants: tp.Sequence[str] = (),
) -> PretrainedEncoder:
    """Copy the neuro encoder of ``device`` (and the tokenizers of ``variants``: see
    :class:`PretrainedEncoder`) to CPU and discard reconstruction-only modules;
    ``activation_checkpointing``: see :func:`checkpoint_activations`."""
    modality = neuro_modality(model.config.tokenizers, device)
    neuro_config = model.config.tokenizers[modality]
    update: dict[str, tp.Any] = {"targets": {}}
    time = neuro_config.patchifiers["time"]
    if device == "fmri" and time.position_extractor is None:
        time = time.model_copy(update={"position_extractor": ns.extractors.SampleTimes()})
        update["patchifiers"] = {**neuro_config.patchifiers, "time": time}
    tokenizers = {modality: neuro_config.model_copy(update=update)}
    for variant in variants:
        own = model.config.tokenizers[variant]
        tokenizers[variant] = own.model_copy(update={"targets": {}})
    model_config = model.config.model_copy(update={"tokenizers": tokenizers})
    with torch.random.fork_rng(devices=[]):  # its weights are overwritten below
        clone = model_config.build(
            feature_specs={name: model.feature_specs[name] for name in tokenizers},
            tokenizers=tokenizers,
        )
    expected_state = clone.state_dict()
    source_state = model.state_dict()
    clone.load_state_dict(
        {
            key: source_state[key].detach().cpu()
            for key in expected_state
            if key in source_state
        },
        strict=True,
        assign=True,
    )

    clone.decoder = None
    clone.decoders = nn.ModuleDict()
    clone.encoder_to_decoder = None
    clone.mask_tokens = nn.ParameterDict()
    for tokenizer in clone.tokenizers.values():
        tokenizer.decoder_pos_embeds = nn.ModuleDict()
        tokenizer.register_parameter("decoder_modality_embed", None)
    if activation_checkpointing:
        checkpoint_activations(clone)

    if preprocessor is not None:
        preprocessor = copy.deepcopy(preprocessor).cpu()
    encoder = PretrainedFmriEncoder if device == "fmri" else PretrainedEncoder
    return encoder(
        clone.eval(),
        preprocessor=preprocessor,
        frequency_bins=frequency_bins,
        representation=representation,
        modality=modality,
        variants=variants,
    ).eval()


def _upgrade_patchifier(spec: tp.Any) -> tp.Any:
    """A ``SourceDetectorPairs`` ``num_pairs`` as ``num_sampled_patches``: NeuralBench
    encodes every pair either way."""
    if not isinstance(spec, dict) or spec.get("name") != "SourceDetectorPairs":
        return spec
    if "num_pairs" not in spec:
        return spec
    num_pairs = spec["num_pairs"]
    return {
        **{k: v for k, v in spec.items() if k not in ("num_pairs", "eval_num_pairs")},
        "num_sampled_patches": (
            None if num_pairs is None else num_pairs // spec.get("pairs_per_patch", 1)
        ),
    }


def upgrade_config(config: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """An experiment config (a run's ``config.yaml``, a release's ``config.json``) with
    its brain model config in the current form."""
    upgraded = copy.deepcopy(dict(config))
    brain = upgraded["brain_model_config"]
    if brain.get("name") == "JointModel":
        brain["name"] = "PretrainedModel"
    ties = brain.get("tied_modalities")
    if isinstance(ties, dict):  # older: {modality: the one it is tied to}
        brain["tied_modalities"] = [[other, m] for m, other in ties.items()]
    for tokenizer in brain["tokenizers"].values():
        if isinstance(tokenizer, dict) and tokenizer.get("patchifiers"):
            tokenizer["patchifiers"] = {
                key: _upgrade_patchifier(spec)
                for key, spec in tokenizer["patchifiers"].items()
            }
    return upgraded


def is_release(checkpoint: str | Path) -> bool:
    """Whether ``checkpoint`` is a release: on the Hub (:data:`HUB_PREFIX`), or a local
    copy of one (a folder with its ``config.json`` and ``model.safetensors``)."""
    path = str(checkpoint)
    return path.startswith(HUB_PREFIX) or (Path(path) / "config.json").is_file()


def release_file(checkpoint: str | Path, filename: str) -> Path:
    """A file of a release, downloaded from the Hub if needed."""
    path = str(checkpoint)
    if not path.startswith(HUB_PREFIX):
        return Path(path) / filename
    repo, _, revision = path.removeprefix(HUB_PREFIX).partition("@")
    return Path(hf_hub_download(repo, filename, revision=revision or None))


#: tokenizer fields of the first releases, for training only (since: ``targets``)
_FORMER_TRAINING_FIELDS = (
    "allow_channel_merger_adapter",
    "loss",
    "loss_weight",
    "mask_zero_targets",
    "metrics",
    "noise_tolerance",
    "output_proj",
    "quantizer",
    "regressed_target_stats",
    "regressed_target_stats_weight",
    "target_normalization",
)


def read_release_config(checkpoint: str | Path) -> dict[str, tp.Any]:
    """A release's ``config.json`` (``brain_model_config``, ``feature_specs``), in the
    current form (:func:`upgrade_config`), without the former fields its encoder does
    not read."""
    text = release_file(checkpoint, "config.json").read_text("utf8")
    config = upgrade_config(json.loads(text))
    for tokenizer in config["brain_model_config"]["tokenizers"].values():
        for field in _FORMER_TRAINING_FIELDS:
            tokenizer.pop(field, None)
        for patchifier in tokenizer["patchifiers"].values():
            (patchifier.get("pos_embed") or {}).pop("n_name_buckets", None)
    return config


def load_pretrained_model(
    checkpoint_path: str | Path,
    config: Path | tp.Mapping[str, tp.Any] | None = None,
    *,
    load_weights: bool = True,
    random_init_seed: int = 33,
    device: str | None = None,
    variants: tp.Sequence[str] = (),
    modalities: tp.Sequence[str] | None = None,
) -> PretrainedModule:
    """Rebuild a PretrainedModule from a pretraining checkpoint and its experiment
    config (a ``config.yaml`` path or its contents), or from a release
    (:func:`is_release`) without ``config``, in the current form
    (:func:`upgrade_config`). A release may hold the encoder only: its reconstruction
    modules (:func:`reconstruction_only`) then keep their random initialization.

    Only the tokenizers of ``modalities`` are rebuilt; by default those of ``device``
    (see :func:`neuro_modality`) and of ``variants``.
    """
    if config is None:
        experiment_config = read_release_config(checkpoint_path)
        specs = experiment_config["feature_specs"]
    else:
        if isinstance(config, Path):
            config = read_config(config)
        experiment_config = upgrade_config(config)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", mmap=True, weights_only=False
        )
        specs = checkpoint["model_build_args"]["feature_specs"]

    with torch.random.fork_rng(devices=[]):
        if not load_weights:
            torch.manual_seed(random_init_seed)
        brain_model_config = copy.deepcopy(experiment_config["brain_model_config"])
        tokenizers = brain_model_config["tokenizers"]
        # only these tokenizers are built: the others may name extractors renamed
        # since pretraining (e.g. HuggingFaceAlignedText, now HuggingFaceText)
        built = (
            (neuro_modality(tokenizers, device), *variants)
            if modalities is None
            else tuple(modalities)
        )
        brain_model_config["tokenizers"] = {name: tokenizers[name] for name in built}
        brain_model_config["tied_modalities"] = [
            kept
            for group in brain_model_config.get("tied_modalities", [])
            if len(kept := set(group) & set(built)) > 1
        ]
        model_config = PretrainedModel(**brain_model_config)
        model = model_config.build(
            feature_specs={name: FeatureSpec(**specs[name]) for name in built},
            tokenizers=dict(model_config.tokenizers),
        )

        if load_weights:
            if config is None:
                checkpoint_state = load_file(
                    release_file(checkpoint_path, "model.safetensors")
                )
            else:
                checkpoint_state = {
                    key.removeprefix("model."): value
                    for key, value in checkpoint["state_dict"].items()
                    if key.startswith("model.")
                }
            expected_state = model.state_dict()
            missing = sorted(
                key
                for key in set(expected_state) - set(checkpoint_state)
                if config is not None or not reconstruction_only(key)
            )
            mismatched = sorted(
                key
                for key in expected_state.keys() & checkpoint_state.keys()
                if expected_state[key].shape != checkpoint_state[key].shape
            )
            if missing or mismatched:
                raise RuntimeError(
                    f"{checkpoint_path} does not match its model: "
                    f"missing={missing}, mismatched={mismatched}"
                )
            loaded = {
                k: checkpoint_state[k] for k in expected_state if k in checkpoint_state
            }
            model.load_state_dict(loaded, strict=config is not None, assign=True)
    return model


def load_encoder(
    checkpoint_path: str | Path,
    config: Path | tp.Mapping[str, tp.Any] | None = None,
    *,
    preprocessor: nn.Module | None = None,
    frequency_bins: int | None = None,
    representation: Representation = "tokens",
    load_weights: bool = True,
    random_init_seed: int = 33,
    device: str | None = None,
    activation_checkpointing: bool = False,
    variants: tp.Sequence[str] = (),
) -> PretrainedEncoder:
    """Load (:func:`load_pretrained_model`) and wrap a pretraining checkpoint or a
    release for NeuralBench (``variants``: see :class:`PretrainedEncoder`)."""
    model = load_pretrained_model(
        checkpoint_path,
        config,
        load_weights=load_weights,
        random_init_seed=random_init_seed,
        device=device,
        variants=variants,
    )
    return wrap_encoder(
        model,
        preprocessor=preprocessor,
        frequency_bins=frequency_bins,
        representation=representation,
        device=device,
        activation_checkpointing=activation_checkpointing,
        variants=variants,
    )


def read_config(path: Path) -> dict[str, tp.Any]:
    """A run's ``config.yaml``, read with libyaml when installed (0.3 s instead of 3 s
    for a multi-device run's)."""
    loader = getattr(yaml, "CUnsafeLoader", yaml.UnsafeLoader)
    return yaml.load(path.read_text("utf8"), Loader=loader)
