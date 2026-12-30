# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pooling modules, and the configs adapting a (pretrained) model to a task
(``ChannelProjection``, ``DownstreamWrapper``) with the module they build
(``DownstreamWrapperModel``)."""

import inspect
import logging
import math
import typing as tp
import weakref

import pydantic
import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.common import ChannelMerger, Mlp, SubjectSessionLayers
from neuraltrain.models.preprocessor import OnTheFlyPreprocessor

from . import utils

if tp.TYPE_CHECKING:
    import peft

LOGGER = logging.getLogger(__name__)


class LoraConfig(pydantic.BaseModel):
    """Pydantic mirror of :class:`peft.LoraConfig`, exposing only the fields we sweep.

    ``target_modules`` defaults to :attr:`DownstreamWrapper.lora_target_modules`.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    bias: tp.Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] | None = None

    def build(self, target_modules: list[str]) -> "peft.LoraConfig":
        from peft import LoraConfig as _PeftLoraConfig

        return _PeftLoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias=self.bias,
            target_modules=target_modules,
            inference_mode=False,
        )


_MHA_FASTPATH_STATES: list[bool] = []


def _disable_mha_fastpath(module: nn.Module, args: tp.Any) -> None:
    _MHA_FASTPATH_STATES.append(torch.backends.mha.get_fastpath_enabled())
    torch.backends.mha.set_fastpath_enabled(False)


def _restore_mha_fastpath(module: nn.Module, args: tp.Any, output: tp.Any) -> None:
    torch.backends.mha.set_fastpath_enabled(_MHA_FASTPATH_STATES.pop())


def _keep_merged_weights() -> None:
    """Stands in for peft's ``_restore_weights`` while :class:`_MhaLoraMerge` merges."""


class _MhaLoraMerge:
    """Merge peft's ``MultiheadAttention`` LoRA into the base weights around a forward.

    peft merges on each call of the wrapped ``nn.MultiheadAttention``, which
    misses code reading ``in_proj_weight`` / ``out_proj`` without calling the
    module (braindecode master's SignalJEPA in training, CodeBrain on CPU), and
    adds the ``out_proj`` delta twice (peft 0.21 merges ``out_proj`` once by
    hand, then again through ``out_proj.merge``).  Merged once around the whole
    backbone forward, with the layers flagged as merged so that peft's own
    forward runs the base layer, every path sees ``W + delta`` exactly once.
    peft's ``named_modules`` re-registers the merged weights detached
    (``_restore_weights``), so it is silenced while merged: a ``parameters()``
    call inside the forward (braindecode's ``__call__`` on the pretrained
    CBraMod) would otherwise leave the adapters without gradients.
    """

    def __init__(self, layers: list[tp.Any]) -> None:
        self.layers = layers  # peft lora.MultiheadAttention
        self._originals: list[tuple[nn.Module, str, nn.Parameter]] = []
        self._flagged: list[tp.Any] = []
        self._silenced: list[tp.Any] = []

    def merge(self, module: nn.Module, args: tp.Any) -> None:
        for layer in self.layers:
            names = [a for a in layer.active_adapters if a in layer.lora_A]
            if layer.disable_adapters or layer.merged or not names:
                continue
            out_proj = layer.base_layer.out_proj  # a peft lora.Linear
            for lora, owner, attr in (
                (layer, layer.base_layer, "in_proj_weight"),
                (out_proj, out_proj.base_layer, "weight"),
            ):
                original = owner._parameters.pop(attr)
                self._originals.append((owner, attr, original))
                setattr(
                    owner, attr, original + sum(lora.get_delta_weight(a) for a in names)
                )
                lora.merged_adapters = list(names)
                self._flagged.append(lora)
            layer._restore_weights = _keep_merged_weights  # shadows peft's method
            self._silenced.append(layer)

    def unmerge(self, module: nn.Module, args: tp.Any, output: tp.Any) -> None:
        while self._silenced:
            del self._silenced.pop()._restore_weights
        while self._originals:
            owner, attr, original = self._originals.pop()
            # peft's _restore_weights may have re-registered the merged tensor
            owner._parameters.pop(attr, None)
            owner.__dict__.pop(attr, None)
            owner.register_parameter(attr, original)
        while self._flagged:
            self._flagged.pop().merged_adapters = []


def merge_mha_lora_per_forward(model: nn.Module) -> int:
    """Merge every peft ``MultiheadAttention`` LoRA layer around each forward of *model*.

    Returns the number of layers (see :class:`_MhaLoraMerge`).
    """
    from peft.tuners.lora.layer import MultiheadAttention as LoraMultiheadAttention

    layers = [m for m in model.modules() if isinstance(m, LoraMultiheadAttention)]
    if layers:
        merger = _MhaLoraMerge(layers)
        model.register_forward_pre_hook(merger.merge)
        model.register_forward_hook(merger.unmerge, always_call=True)
    return len(layers)


class IndexSelect(nn.Module):
    """Select specific indices along a dimension, squeezing if only one index is selected."""

    def __init__(self, dim: int, index: torch.Tensor) -> None:
        super().__init__()
        self.dim = dim
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.index_select(x, dim=self.dim, index=self.index.to(x.device))
        if len(self.index) == 1:
            out = out.squeeze(self.dim)
        return out


def _real_tokens(x: torch.Tensor) -> torch.Tensor:
    """``(B, *token_dims)`` mask of the tokens of *x* that are not all zero.

    A brain model zeroes the tokens of its padding (e.g. the channels
    ``channel_order: per_recording`` pads a batch with), which the pooling skips.
    """
    return x.abs().amax(dim=-1) > 0


def _token_mean(x: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
    real = _real_tokens(x).unsqueeze(-1).to(x.dtype)
    # a sample without a real token pools to zero, as a plain mean of its zeros
    return (x * real).sum(dim=dim) / real.sum(dim=dim).clamp(min=1)


class Mean(nn.Module):
    """Reduce a tensor by averaging over one or more token dimensions, skipping
    all-zero (padding) tokens."""

    def __init__(self, dim: int | tuple[int, ...]) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _token_mean(x, self.dim)


class ConcatGroupedMean(nn.Module):
    """Split a tensor into ``n_splits`` groups along ``dim``, average each group's
    non-zero tokens, then concatenate."""

    def __init__(self, dim: int, n_splits: int) -> None:
        super().__init__()
        self.dim = dim
        self.n_splits = n_splits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.concat(
            [
                _token_mean(xi, self.dim)
                for xi in torch.tensor_split(x, self.n_splits, dim=self.dim)
            ],
            dim=self.dim,
        )


def _require_rank(
    aggregation: str | int,
    output_size: torch.Size,
    allowed: tuple[int, ...],
) -> None:
    """Raise if *aggregation* cannot act on a per-sample output of this rank."""
    if len(output_size) not in allowed:
        expected = " or ".join(f"{rank}-D" for rank in allowed)
        raise ValueError(
            f"aggregation={aggregation!r} needs a {expected} per-sample brain "
            f"model output, got {tuple(output_size)}."
        )


def _flatten_tokens(x: torch.Tensor) -> torch.Tensor:
    """Collapse the axes between batch and embedding into a single token axis.

    ``(B, emb)`` -> ``(B, 1, emb)``; ``(B, d1, ..., dk, emb)`` -> ``(B, d1 * ... * dk, emb)``.
    """
    if x.ndim <= 2:
        return x.unsqueeze(1)
    return x.reshape(x.shape[0], -1, x.shape[-1])


class TimeSteps(nn.Module):
    """Cut a brain model's output into *n_steps* time steps or more:
    ``(B, ..., emb)`` to ``(B, n_steps, n_tokens, step_emb)``.

    A model with several tokens per step along its time axis *dim* gives each step its
    own, zero-padding the last one's; one with fewer tokens splits each token's embedding
    into consecutive steps, as many as divide it evenly.
    """

    def __init__(self, output_size: torch.Size, dim: int, n_steps: float) -> None:
        super().__init__()
        if not 1 <= dim < len(output_size):
            raise ValueError(
                f"time_dim={dim} is no token axis of the brain model's (batch, "
                f"{', '.join(map(str, output_size))}) output"
            )
        self.dim = dim
        n_tokens, emb = output_size[dim - 1], output_size[-1]
        self.n_group = max(1, int(n_tokens / n_steps))
        splits = [
            n for n in range(1, emb + 1) if emb % n == 0 and n * n_tokens >= n_steps
        ]
        if not splits:
            raise ValueError(
                f"{n_tokens} tokens of {emb} features cannot be split into "
                f"{n_steps:g} time steps"
            )
        self.n_split = splits[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.movedim(self.dim, 1)
        x = x.reshape(*x.shape[:2], -1, x.shape[-1])  # (B, time, other tokens, emb)
        if self.n_split > 1:
            return x.unflatten(-1, (self.n_split, -1)).transpose(2, 3).flatten(1, 2)
        x = F.pad(x, (0, 0, 0, 0, 0, -x.shape[1] % self.n_group))
        return x.unflatten(1, (-1, self.n_group)).flatten(2, 3)


def _n_shared_steps(
    n_times: int, target_bins: int | None, step_span: float | None = None
) -> tuple[int, int]:
    """The time steps of both a model's *n_times* and the target's bins, and the bins
    each step reads out. Steps that tile the window: the coarser of the two counts,
    which the other must divide evenly. Steps of *step_span* of the window each, the
    window zero-padded to whole steps: the whole bins of each step's time, the last
    step's cropped at the target's end (a single step reads them all)."""
    if target_bins is not None:
        if step_span is not None and n_times > 1:
            per_step = round(step_span * target_bins)
            # whole bins, and no step wholly past the target's end
            if (
                per_step >= 1
                and math.isclose(step_span * target_bins, per_step)
                and (n_times - 1) * per_step < target_bins <= n_times * per_step
            ):
                return n_times, per_step
        elif n_times % target_bins == 0:
            return target_bins, 1
        elif target_bins % n_times == 0:
            return n_times, target_bins // n_times
    span = "" if step_span is None else f" of {step_span:.3g} of the window each"
    raise ValueError(
        f"The model's {n_times} time steps{span} and the target's {target_bins} time "
        "bins do not fit: the task cannot read an output per time step"
    )


class AttentivePool(nn.Module):
    """Pool tokens with a single learnable query via multi-head cross-attention,
    all-zero (padding) tokens masked out.

    The attentive-probe read-out for frozen SSL features (cf. the MAE / V-JEPA
    attentive pooler), without the surrounding transformer MLP/LayerNorm/residual.
    """

    def __init__(self, emb_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        # nn.MultiheadAttention requires emb_dim % num_heads == 0
        requested_heads = num_heads
        while emb_dim % num_heads != 0:
            num_heads //= 2
        if num_heads != requested_heads:
            LOGGER.warning(
                "AttentivePool: emb_dim=%d is not divisible by num_heads=%d, "
                "falling back to num_heads=%d.",
                emb_dim,
                requested_heads,
                num_heads,
            )
        self.query = nn.Parameter(torch.randn(1, 1, emb_dim) * emb_dim**-0.5)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _flatten_tokens(x)  # (B, n_tokens, emb)
        query = self.query.expand(x.shape[0], -1, -1)
        padding = ~_real_tokens(x)
        # a sample without a real token attends to all of them, as unmasked
        padding = padding & ~padding.all(dim=1, keepdim=True)
        pooled, _ = self.attn(
            query, x, x, key_padding_mask=padding, need_weights=False
        )  # (B, 1, emb)
        return pooled.squeeze(1)


class ChannelProjection(pydantic.BaseModel):
    """Configuration for a Conv1d(kernel_size=1) channel projection adapter.

    Projects from an arbitrary number of input channels to a fixed target count
    via a learned pointwise (1x1) convolution.  Unlike ``ChannelMerger``, this
    does not use channel positions -- it is a simple linear mixing matrix applied
    identically at every time step.

    Parameters
    ----------
    n_target_channels : int
        Number of output channels (must match what the pretrained model expects).
    max_norm : float or None
        If set, applies a max-norm weight constraint on the Conv1d kernel
        (following braindecode's ``Conv1dWithConstraint``). Default is 1.0.
        Set to None to disable the constraint.
    init : {"random", "identity", "bipolar"}
        Initialization scheme for the Conv1d kernel.

        * ``"random"`` (default): PyTorch's default Kaiming-uniform
          initialization.
        * ``"identity"``: rows of the kernel that correspond to target channel
          names present (possibly under a rename) in the input channel list
          are set to a one-hot vector selecting that input; all other rows are
          zero: at step 0 the adapter passes the matching channels through and
          zero-pads the missing ones.  Requires :attr:`target_channel_names`
          and, at build time, ``input_channel_names``.
        * ``"bipolar"``: rows correspond to bipolar derivations specified as
          ``"A-B"`` strings in ``target_channel_names`` (unipolar entries
          ``"A"`` are also accepted and treated as ``"A-None"``, i.e. +1 only
          on A).  For each covered pair, +1 is added to ``weight[target,
          idx(A), 0]`` and -1 to ``weight[target, idx(B), 0]`` **on top of**
          the default Kaiming-uniform init (additive, not overwriting).
          Rows whose pair is partially or fully missing retain the Kaiming
          baseline so they can still learn -- important for models whose
          first op is ``|STFT|`` (e.g. BIOT), where a fully zero row would
          yield a zero gradient through the ``abs`` singularity.  Requires
          :attr:`target_channel_names` and, at build time,
          ``input_channel_names``.
    target_channel_names : list[str] or None
        Required for ``init="identity"`` and ``init="bipolar"``.  Names of the
        target channels in the order the pretrained model expects them.  Must
        have length ``n_target_channels``.  Matching against input channel
        names is case-insensitive.  For ``init="bipolar"`` entries may be
        bipolar pairs ``"A-B"``; entries without ``-`` are treated as
        unipolar.
    rename_mapping : dict[str, str] or None
        Optional canonicalisation map applied to input channel names before
        identity/bipolar-init matching.  E.g. ``{"T3": "T7", "E9": "Fp2"}``.
        Ignored when ``init="random"``.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    n_target_channels: int
    max_norm: float | None = 1.0
    init: tp.Literal["random", "identity", "bipolar"] = "random"
    target_channel_names: list[str] | None = None
    rename_mapping: dict[str, str] | None = None

    def model_post_init(self, __context):
        super().model_post_init(__context)
        if self.init in ("identity", "bipolar"):
            if self.target_channel_names is None:
                raise ValueError(
                    f"init={self.init!r} requires target_channel_names to be set."
                )
            if len(self.target_channel_names) != self.n_target_channels:
                raise ValueError(
                    f"target_channel_names has length {len(self.target_channel_names)} "
                    f"but n_target_channels is {self.n_target_channels}."
                )

    def build(
        self,
        n_in_channels: int,
        input_channel_names: list[str] | None = None,
    ) -> nn.Module:
        if self.max_norm is not None:
            from braindecode.modules import Conv1dWithConstraint

            conv: nn.Conv1d = Conv1dWithConstraint(
                n_in_channels,
                self.n_target_channels,
                kernel_size=1,
                max_norm=self.max_norm,
            )
        else:
            conv = nn.Conv1d(n_in_channels, self.n_target_channels, kernel_size=1)

        if self.init == "random":
            return conv
        if input_channel_names is None:
            raise ValueError(
                f"init={self.init!r} requires input_channel_names at build time; "
                "the calling DownstreamWrapper must forward them."
            )
        if len(input_channel_names) != n_in_channels:
            raise ValueError(
                f"input_channel_names has length {len(input_channel_names)} "
                f"but conv expects {n_in_channels} input channels."
            )
        rename = self.rename_mapping or {}
        inputs = [rename.get(name, name).upper() for name in input_channel_names]
        with torch.no_grad():
            weight = _raw_conv_weight(conv)
            if self.init == "identity":
                weight.copy_(self._identity_pattern(weight, inputs, input_channel_names))
            else:  # added to the Kaiming-uniform init: see the class docstring
                weight.add_(self._bipolar_pattern(weight, inputs))
            if conv.bias is not None:
                conv.bias.zero_()
        return conv

    def _identity_pattern(
        self, weight: torch.Tensor, inputs: list[str], input_channel_names: list[str]
    ) -> torch.Tensor:
        """One-hot rows selecting, for each target channel, the input of its name."""
        assert self.target_channel_names is not None  # enforced in post-init
        target_upper_to_idx: dict[str, int] = {}
        for i, tname in enumerate(self.target_channel_names):
            target_upper_to_idx.setdefault(tname.upper(), i)

        pattern = torch.zeros_like(weight)
        covered: set[int] = set()
        for j, canon in enumerate(inputs):
            target_idx = target_upper_to_idx.get(canon)
            if target_idx is None:
                continue
            if target_idx in covered:
                LOGGER.warning(
                    "ChannelProjection identity init: target channel %r is "
                    "already covered by another input; input %r (%r) "
                    "contributes additively.",
                    self.target_channel_names[target_idx],
                    input_channel_names[j],
                    canon,
                )
            pattern[target_idx, j, 0] = 1.0
            covered.add(target_idx)

        missing = [
            self.target_channel_names[i]
            for i in range(self.n_target_channels)
            if i not in covered
        ]
        LOGGER.info(
            "ChannelProjection identity init: %d/%d target channels covered "
            "(missing: %s); %d/%d input channels contribute.",
            len(covered),
            self.n_target_channels,
            missing or "none",
            sum(1 for canon in inputs if canon in target_upper_to_idx),
            len(inputs),
        )
        return pattern

    def _bipolar_pattern(self, weight: torch.Tensor, inputs: list[str]) -> torch.Tensor:
        """+1 / -1 on the inputs of each ``"A-B"`` target, +1 for a unipolar ``"A"``,
        nothing for a partially or fully missing pair."""
        assert self.target_channel_names is not None  # enforced in post-init
        canon_to_idx: dict[str, int] = {}
        for j, canon in enumerate(inputs):
            canon_to_idx.setdefault(canon, j)

        pattern = torch.zeros_like(weight)
        fully_covered: list[str] = []
        partial: list[str] = []
        missing: list[str] = []
        for i, tname in enumerate(self.target_channel_names):
            if "-" in tname:
                pos_name, neg_name = tname.split("-", 1)
            else:
                pos_name, neg_name = tname, None
            pos_idx = canon_to_idx.get(pos_name.upper())
            neg_idx = canon_to_idx.get(neg_name.upper()) if neg_name else None

            if neg_name is None:
                if pos_idx is not None:
                    pattern[i, pos_idx, 0] = 1.0
                    fully_covered.append(tname)
                else:
                    missing.append(tname)
            else:
                if pos_idx is not None and neg_idx is not None:
                    pattern[i, pos_idx, 0] = 1.0
                    pattern[i, neg_idx, 0] = -1.0
                    fully_covered.append(tname)
                elif pos_idx is not None or neg_idx is not None:
                    partial.append(tname)
                else:
                    missing.append(tname)

        LOGGER.info(
            "ChannelProjection bipolar init: %d/%d fully covered (+1/-1 added "
            "over Kaiming baseline), %d partial (kept at Kaiming baseline so "
            "they can still learn), %d missing (kept at Kaiming baseline). "
            "Covered: %s. Partial: %s. Missing: %s.",
            len(fully_covered),
            self.n_target_channels,
            len(partial),
            len(missing),
            fully_covered or "none",
            partial or "none",
            missing or "none",
        )
        return pattern


def _raw_conv_weight(conv: nn.Conv1d) -> torch.Tensor:
    """The trainable weight of *conv*, under the parametrization of a
    ``Conv1dWithConstraint``, whose ``weight`` is a read-only view."""
    parametrizations = getattr(conv, "parametrizations", None)
    if parametrizations is not None and "weight" in parametrizations:
        return parametrizations["weight"].original  # type: ignore[no-any-return]
    return conv.weight


class DownstreamWrapper(pydantic.BaseModel):
    """Configuration for wrapping a (pretrained) model for downstream fine-tuning or linear probing.

    This class provides a declarative way to configure how a pretrained model should be
    adapted for downstream tasks, including optional on-the-fly preprocessing, layer freezing,
    output aggregation, and adding a trainable probe on top of the model.

    Parameters
    ----------
    on_the_fly_preprocessor : OnTheFlyPreprocessor | None, optional
        On-the-fly preprocessing applied to the input before the model forward pass.
        Typically model-specific (e.g. QuantileAbsScaler for BIOT). Default is None.
    channel_adapter_config : ChannelMerger | ChannelProjection | SubjectSessionLayers | None
        Configuration for a channel adapter that projects from arbitrary input
        channels to a fixed number of target channels.  Supply a ``ChannelMerger``
        for position-based spatial attention, a ``ChannelProjection`` for a
        simple Conv1d(kernel_size=1) linear mixing, or ``SubjectSessionLayers`` for
        one linear mixing per subject corrected per session (it reads
        ``subject_ids`` and ``session_ids``).  Default is None.
    preprocess_after_adapter : bool, optional
        If True, ``on_the_fly_preprocessor`` runs on the channel adapter's output
        instead of its input, e.g. when the model expects scaling of the derived
        channels (BIOT's bipolar montage).  Requires both to be set.
        Default is False.
    model_output_key : str | int | None, optional
        Key or index to extract from model output dictionary. If None, assumes the model returns a
        tensor directly. Default is None.
    layers_to_freeze : list[str] | None, optional
        Top-level submodules (the part of a parameter name before the first dot)
        to freeze. Cannot be used together with layers_to_unfreeze. Default is None.
    layers_to_unfreeze : list[str] | None, optional
        Top-level submodules to keep trainable, freezing all others (``[""]``
        freezes the whole model). Cannot be used together with layers_to_freeze.
        Default is None.
    aggregation : {"flatten", "mean", "first"} or int, optional
        Parameter-free reduction of the model output before the probe.
        ``"flatten"`` flattens all dimensions except batch;
        ``"mean"`` averages over the token axes, supporting 2-D
        ``(n_patches, emb)`` and 3-D ``(n_chans, n_patches, emb)`` outputs;
        ``"first"`` selects only the first timestep/token;
        an ``int`` splits into n groups, averages each group, then concatenates;
        ``None`` performs no aggregation (required by ``probe_config="attention"``).
        ``"mean"``, the int splits and ``probe_config="attention"`` leave out
        all-zero tokens, the padding a brain model zeroes.
        When ``probe_layer`` is set, the captured activation is moved to
        batch-first before aggregation, its batch axis found by running the dummy
        forward at two batch sizes, so these semantics are identical for
        intermediate and final outputs.
    probe_config : Mlp | "linear" | "attention" | None, optional
        Configuration for the probe head added on top.
        ``None`` uses identity (no additional layer), e.g. if the model already
        has a linear layer of the right output size.
        ``"linear"`` adds a single linear layer.
        ``"attention"`` adds an ``AttentivePool`` read-out plus a linear layer;
        it pools the raw tokens itself, so requires ``aggregation=None``.
        An ``Mlp`` instance adds a multi-layer perceptron with specified configuration.
    probe_layer : str | None, optional
        Dotted submodule name (from ``model.named_modules()``) whose output (input
        with ``probe_layer_input``) a hook taps for probing.  ``None`` (default)
        probes the final model output.  Requires ``model_output_key=None``
        (intermediate captures are tensors, not dicts).
    probe_layer_input : bool, optional
        Tap the input of ``probe_layer`` instead of its output, e.g. a residual
        stream no submodule outputs (REVE: ``model.transformer.layers.<k>.0`` is
        the stream after ``k`` blocks).  Requires ``probe_layer``.  Default is
        False.
    lora_config : LoraConfig | None, optional
        If set, PEFT LoRA adapters are injected into the wrapped model, leaving
        only the adapters and the probe head trainable.  Requires the ``peft``
        package.  Default is None.
    lora_target_modules : list[str] | None, optional
        ``nn.Linear`` leaf-module names the adapters target (e.g.
        ``["to_q", "to_k", "to_v", "to_out"]``), usually set per foundation
        model in its YAML.  Overridden by ``lora_config.target_modules``,
        ignored when :attr:`lora_config` is None.  Default is None.
    time_dim : int | None, optional
        Time axis of the model output the probe reads (batch is axis 0), set per
        foundation model in its YAML.  Required on the tasks that need an output per
        time step (``output_per_time_step``), where the aggregation and the probe apply
        to each step (:class:`TimeSteps`) instead of the whole window.  Default is None.
    ctc_frequency : float, optional
        Lowest number of time steps per second under a CTC loss.  Default is 12.5.
    unfreeze_at_epoch : int | None, optional
        If set, the parameters frozen by ``layers_to_freeze`` /
        ``layers_to_unfreeze`` become trainable at the start of this epoch, i.e.
        the head is first fitted on frozen features, then the whole model is
        fine-tuned from it (LP-FT, Kumar et al. 2022).  With
        :attr:`lora_config`, only the adapters are released and the base
        weights stay frozen (probe-then-LoRA).  Multi-GPU runs need
        ``trainer_config.strategy="ddp_find_unused_parameters_true"``.
        Default is None.
    """

    model_config = pydantic.ConfigDict(extra="forbid")
    on_the_fly_preprocessor: OnTheFlyPreprocessor | None = None
    channel_adapter_config: (
        ChannelMerger | ChannelProjection | SubjectSessionLayers | None
    ) = None
    preprocess_after_adapter: bool = False
    model_output_key: str | int | None = None
    layers_to_freeze: list[str] | None = None
    layers_to_unfreeze: list[str] | None = None
    aggregation: tp.Literal["flatten", "mean", "first"] | int | None = "flatten"
    probe_config: Mlp | tp.Literal["linear", "attention"] | None = "linear"
    probe_layer: str | None = None
    probe_layer_input: bool = False
    lora_config: LoraConfig | None = None
    lora_target_modules: list[str] | None = None
    time_dim: pydantic.PositiveInt | None = None
    ctc_frequency: pydantic.PositiveFloat = 12.5
    unfreeze_at_epoch: pydantic.PositiveInt | None = None

    @property
    def n_adapter_target_channels(self) -> int | None:
        """Target channel count of the adapter, or ``None`` if no adapter is configured."""
        if self.channel_adapter_config is None:
            return None
        if isinstance(self.channel_adapter_config, SubjectSessionLayers):
            return self.channel_adapter_config.n_output_channels
        if isinstance(self.channel_adapter_config, ChannelMerger):
            return self.channel_adapter_config.n_virtual_channels
        return self.channel_adapter_config.n_target_channels

    def model_post_init(self, __context):
        super().model_post_init(__context)

        if self.layers_to_freeze is not None and self.layers_to_unfreeze is not None:
            raise ValueError(
                "Only one of layers_to_freeze and layers_to_unfreeze can be specified at once."
            )

        if (
            isinstance(self.channel_adapter_config, SubjectSessionLayers)
            and self.channel_adapter_config.n_output_channels is None
        ):
            raise ValueError("A SubjectSessionLayers adapter requires n_output_channels.")

        if self.preprocess_after_adapter and (
            self.on_the_fly_preprocessor is None or self.channel_adapter_config is None
        ):
            raise ValueError(
                "preprocess_after_adapter=True requires both on_the_fly_preprocessor "
                f"and channel_adapter_config; got {self.on_the_fly_preprocessor!r} and "
                f"{self.channel_adapter_config!r}."
            )

        if self.probe_layer is not None and self.model_output_key is not None:
            raise ValueError(
                f"probe_layer={self.probe_layer!r} requires model_output_key=None "
                f"(intermediate captures are tensors, not dicts); "
                f"got {self.model_output_key!r}."
            )

        if self.probe_layer_input and self.probe_layer is None:
            raise ValueError("probe_layer_input requires probe_layer.")

        if self.unfreeze_at_epoch is not None and (
            self.layers_to_freeze is None and self.layers_to_unfreeze is None
        ):
            raise ValueError(
                "unfreeze_at_epoch requires layers_to_freeze or layers_to_unfreeze, "
                "otherwise nothing is frozen to begin with."
            )

        if self.probe_config == "attention" and self.aggregation is not None:
            raise ValueError(
                "probe_config='attention' pools the raw model tokens and "
                f"requires aggregation=None; got aggregation={self.aggregation!r}."
            )

    def build(
        self,
        model: nn.Module,
        dummy_batch: dict[str, tp.Any],
        n_outputs: int,
        input_channel_names: list[str] | None = None,
        output_per_time_step: bool = False,
        target_bins: int | None = None,
        ctc_duration: float | None = None,
    ) -> "DownstreamWrapperModel":
        """Wrap *model*. With *output_per_time_step*, the probe reads each time step
        apart: as many as fit *target_bins*, the time bins of a target flat over time
        (``n_outputs`` = bins x outputs per bin), or under a CTC loss *ctc_duration*,
        the input window's duration in seconds. A model that zero-pads its window to
        whole time steps gives the input samples of one as ``step_samples``, so that each
        step reads out the bins of its own time."""
        preprocessor = None
        if self.on_the_fly_preprocessor is not None:
            preprocessor = self.on_the_fly_preprocessor.build()

        input_key = next(iter(dummy_batch))
        x = dummy_batch[input_key]
        channel_adapter: nn.Module | None = None
        adapter_needs_positions = False
        adapter_needs_subject = False
        if self.channel_adapter_config is not None:
            if isinstance(self.channel_adapter_config, ChannelMerger):
                channel_adapter = self.channel_adapter_config.build()
                adapter_needs_positions = True
            elif isinstance(self.channel_adapter_config, SubjectSessionLayers):
                channel_adapter = self.channel_adapter_config.build(x.shape[1])
                adapter_needs_subject = True
            else:
                channel_adapter = self.channel_adapter_config.build(
                    x.shape[1], input_channel_names=input_channel_names
                )

        with torch.no_grad():
            model.eval()
            if channel_adapter is not None:
                if adapter_needs_positions:
                    subject_ids = dummy_batch.get(
                        "subject_ids",
                        torch.zeros(x.shape[0], dtype=torch.long),
                    )
                    ch_pos = dummy_batch.get("channel_positions")
                    x_adapted = channel_adapter(x, subject_ids, ch_pos)
                elif adapter_needs_subject:
                    x_adapted = channel_adapter(
                        x, dummy_batch["subject_ids"], dummy_batch["session_ids"]
                    )
                else:
                    x_adapted = channel_adapter(x)
                model_batch = {input_key: x_adapted}
            else:
                model_batch = dummy_batch
            probe_batch_dim = 0
            if self.probe_layer is None:
                orig_output = model(**model_batch)
            else:
                orig_output, probe_batch_dim = self._capture_probe_output(
                    model, model_batch
                )
            if self.model_output_key is not None:
                orig_output = orig_output[self.model_output_key]
            model.train()

        output_size = orig_output.shape[1:]
        time_steps, n_probe_outputs = None, n_outputs
        if output_per_time_step and self.probe_config is not None:  # else its own head
            if self.time_dim is None:
                raise ValueError(
                    f"The task needs an output per time step: name the time axis of "
                    f"{type(model).__name__}'s output, downstream_model_wrapper.time_dim, "
                    "in the model YAML."
                )
            if ctc_duration is not None:
                n_steps: float = ctc_duration * self.ctc_frequency
            else:  # each step reads out the target bins of its time
                step_samples = getattr(model, "step_samples", None)
                n_steps, bins_per_step = _n_shared_steps(
                    output_size[self.time_dim - 1],
                    target_bins,
                    None if step_samples is None else step_samples / x.shape[-1],
                )
                assert target_bins is not None
                n_probe_outputs = n_outputs // target_bins * bins_per_step
            time_steps = TimeSteps(output_size, self.time_dim, n_steps)
            steps = time_steps(orig_output)
            output_size = steps.shape[2:]

        wrapper_model = DownstreamWrapperModel(
            model,
            output_size,
            preprocessor=preprocessor,
            channel_adapter=channel_adapter,
            adapter_needs_positions=adapter_needs_positions,
            adapter_needs_subject=adapter_needs_subject,
            preprocess_after_adapter=self.preprocess_after_adapter,
            model_output_key=self.model_output_key,
            wrapper_n_outputs=n_probe_outputs,
            layers_to_freeze=self.layers_to_freeze,
            layers_to_unfreeze=self.layers_to_unfreeze,
            aggregation=self.aggregation,
            probe_config=self.probe_config,
            probe_layer=self.probe_layer,
            probe_layer_input=self.probe_layer_input,
            probe_batch_dim=probe_batch_dim,
            time_steps=time_steps,
            n_step_outputs=n_outputs,
            ctc=ctc_duration is not None,
            unfreeze_at_epoch=self.unfreeze_at_epoch,
        )

        # must follow the freeze pattern and load_checkpoint (build_brain_model step 3)
        if self.lora_config is not None:
            from peft import get_peft_model

            targets = self.lora_config.target_modules or self.lora_target_modules
            if not targets:
                raise ValueError(
                    "LoRA requires target_modules: either set "
                    "downstream_model_wrapper.lora_config.target_modules in the "
                    "overlay or downstream_model_wrapper.lora_target_modules in "
                    "the model YAML."
                )
            peft_cfg = self.lora_config.build(target_modules=targets)
            # typed for HF PreTrainedModel, but only needs named_modules
            wrapper_model.wrapped_model = get_peft_model(
                wrapper_model.wrapped_model,  # type: ignore[arg-type]
                peft_cfg,
            )
            # eval fast path skips the adapters
            wrapper_model.wrapped_model.register_forward_pre_hook(_disable_mha_fastpath)
            wrapper_model.wrapped_model.register_forward_hook(
                _restore_mha_fastpath, always_call=True
            )
            merge_mha_lora_per_forward(wrapper_model.wrapped_model)
            if self.unfreeze_at_epoch is not None:
                wrapper_model._pattern_frozen = [
                    p for p in wrapper_model.wrapped_model.parameters() if p.requires_grad
                ]

        # Sanity check (wrapper handles preprocessing internally), without a graph, which
        # long windows would fill the CPU with; in train mode, dropout draws as before
        with torch.no_grad():
            wrapper_output = wrapper_model(**dummy_batch)
        assert wrapper_output.shape[-1] == n_outputs

        return wrapper_model

    def _capture_probe_output(
        self, model: nn.Module, model_batch: dict[str, torch.Tensor | None]
    ) -> tuple[torch.Tensor, int]:
        """``(activation, batch_dim)`` of ``probe_layer`` on the dummy batch, the
        activation moved to batch-first; raises if the submodule is unreachable
        or returns a non-tensor."""
        assert self.probe_layer is not None  # guaranteed by the caller
        # model_output_key=None is enforced in model_post_init.
        try:
            submodule = model.get_submodule(self.probe_layer)
        except AttributeError as exc:
            valid = [n for n, _ in model.named_modules() if n]
            raise AttributeError(
                f"probe_layer={self.probe_layer!r} not in "
                f"{type(model).__name__} ({len(valid)} submodules; "
                f"e.g. {valid[:3]})"
            ) from exc

        capture = utils.run_probe_hook(
            model,
            submodule,
            model_batch,
            self.probe_layer,
            capture_input=self.probe_layer_input,
        )
        batch_dim = utils.detect_batch_dim(
            model,
            submodule,
            model_batch,
            self.probe_layer,
            capture_input=self.probe_layer_input,
        )
        return capture.movedim(batch_dim, 0), batch_dim


class DownstreamWrapperModel(nn.Module):
    """Wrapper for downstream evaluation of pretrained models.

    Handles the full pipeline: optional preprocessing -> channel adapter ->
    model -> output key selection -> aggregation -> probe (preprocessing
    follows the adapter when ``preprocess_after_adapter``).  With ``time_steps``, the
    aggregation and the probe act on each time step, whose outputs are returned flat
    over time, cropped to ``n_step_outputs``, or with ``ctc`` as log-probabilities,
    ``(B, n_steps, n_outputs)``.
    """

    def reset_state(self) -> None:
        """Call the backbone's ``reset_state()``, when it has one."""
        if hasattr(self.wrapped_model, "reset_state"):
            tp.cast(tp.Callable[[], None], self.wrapped_model.reset_state)()

    def __init__(
        self,
        model: nn.Module,
        brain_model_output_size: torch.Size,
        model_output_key: str | int | None,
        wrapper_n_outputs: int,
        preprocessor: nn.Module | None = None,
        channel_adapter: nn.Module | None = None,
        adapter_needs_positions: bool = False,
        adapter_needs_subject: bool = False,
        preprocess_after_adapter: bool = False,
        layers_to_freeze: list[str] | None = None,
        layers_to_unfreeze: list[str] | None = None,
        aggregation: tp.Literal["flatten", "mean", "first"] | int | None = "flatten",
        probe_config: Mlp | tp.Literal["linear", "attention"] | None = None,
        probe_layer: str | None = None,
        probe_layer_input: bool = False,
        probe_batch_dim: int = 0,
        time_steps: TimeSteps | None = None,
        n_step_outputs: int | None = None,
        ctc: bool = False,
        unfreeze_at_epoch: int | None = None,
    ):
        super().__init__()

        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.time_steps, self.ctc = time_steps, ctc
        self.n_step_outputs = n_step_outputs
        self.preprocessor = preprocessor
        self.channel_adapter = channel_adapter
        self._adapter_needs_positions = adapter_needs_positions
        self._adapter_needs_subject = adapter_needs_subject
        self._preprocess_after_adapter = preprocess_after_adapter
        self.wrapped_model = model
        self.model_output_key = model_output_key

        inner_sig = inspect.signature(model.forward)
        self._inner_param_names = set(inner_sig.parameters.keys())
        self._inner_accepts_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in inner_sig.parameters.values()
        )

        self._apply_freeze(layers_to_freeze, layers_to_unfreeze)
        n_inputs = self._build_aggregation(aggregation, brain_model_output_size)
        self._build_probe(
            probe_config, n_inputs, wrapper_n_outputs, brain_model_output_size
        )

        # The hook holds a weakref (a closure over self would be a reference cycle
        # keeping the wrapper and its GPU activations alive) and is detached on GC,
        # so a shared backbone keeps no stale hooks; it stores the last fire only.
        self._probed_activation: list[torch.Tensor] = []
        self._probe_handle: torch.utils.hooks.RemovableHandle | None = None
        self._probe_batch_dim = probe_batch_dim  # moved to batch-first, as unprobed
        if probe_layer is not None:
            self_ref = weakref.ref(self)

            def _capture(value, _ref=self_ref):
                s = _ref()
                if s is not None:
                    s._probed_activation[:] = [value]

            self._probe_handle = utils.register_probe_hook(
                self.wrapped_model.get_submodule(probe_layer),
                _capture,
                capture_input=probe_layer_input,
            )
            weakref.finalize(self, self._probe_handle.remove)

    def _apply_freeze(
        self, layers_to_freeze: list[str] | None, layers_to_unfreeze: list[str] | None
    ) -> None:
        """Freeze the parameters of the top-level submodules the patterns name."""
        trainable_before = [p for p in self.wrapped_model.parameters() if p.requires_grad]
        for name, param in self.wrapped_model.named_parameters():
            top = name.split(".")[0]
            if layers_to_freeze is not None:
                param.requires_grad = top not in layers_to_freeze
            elif layers_to_unfreeze is not None:
                param.requires_grad = top in layers_to_unfreeze
        self._pattern_frozen = [p for p in trainable_before if not p.requires_grad]

    def set_pattern_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze the parameters the freeze pattern froze, and only those."""
        for param in self._pattern_frozen:
            param.requires_grad = not frozen

    def _build_aggregation(
        self,
        aggregation: tp.Literal["flatten", "mean", "first"] | int | None,
        brain_model_output_size: torch.Size,
    ) -> int:
        """Build the aggregation module and return the flattened input size for the probe."""
        self.aggregation: nn.Module
        if aggregation is None:
            self.aggregation = nn.Identity()
            return brain_model_output_size.numel()
        if aggregation == "flatten":
            self.aggregation = nn.Flatten(start_dim=1)
            return brain_model_output_size.numel()

        # rank-1 output is an already-pooled embedding (e.g. BIOT): "mean" is a no-op
        if len(brain_model_output_size) == 1:
            if aggregation == "mean":
                self.aggregation = nn.Identity()
                return brain_model_output_size.numel()
            raise ValueError(
                f"aggregation={aggregation!r} needs a token axis to reduce, but "
                f"the brain model output is already pooled (per-sample shape "
                f"{tuple(brain_model_output_size)}). Use 'mean', 'flatten' or "
                f"null for pooled-embedding models."
            )

        if aggregation == "first":
            _require_rank(aggregation, brain_model_output_size, (2,))
            self.aggregation = IndexSelect(dim=1, index=torch.LongTensor([0]))
            return brain_model_output_size[1]
        if aggregation == "mean":
            _require_rank(aggregation, brain_model_output_size, (2, 3))
            # (n_patches, emb_dim) or (n_chans, n_patches, emb_dim)
            dim: int | tuple[int, ...] = (
                1 if len(brain_model_output_size) == 2 else (1, 2)
            )
            self.aggregation = Mean(dim=dim)
            return brain_model_output_size[-1]
        if isinstance(aggregation, int):
            _require_rank(aggregation, brain_model_output_size, (2,))
            self.aggregation = ConcatGroupedMean(dim=1, n_splits=aggregation)
            return aggregation * brain_model_output_size[1]
        raise ValueError(
            f"unsupported aggregation={aggregation!r}; expected 'flatten', "
            f"'mean', 'first', an int number of splits, or null."
        )

    def _build_probe(
        self,
        probe_config: Mlp | tp.Literal["linear", "attention"] | None,
        n_inputs: int,
        n_outputs: int,
        brain_model_output_size: torch.Size,
    ) -> None:
        """Build the probe (classification/regression head) on top of the aggregated representations."""
        self.probe: nn.Module
        if probe_config is None:
            self.probe = nn.Identity()
        elif probe_config == "linear":
            self.probe = nn.Linear(n_inputs, n_outputs)
        elif probe_config == "attention":
            emb_dim = brain_model_output_size[-1]
            self.probe = nn.Sequential(
                AttentivePool(emb_dim=emb_dim),
                nn.Linear(emb_dim, n_outputs),
            )
        else:
            assert not isinstance(probe_config, str)
            self.probe = probe_config.build(
                input_size=n_inputs,
                output_size=n_outputs,
            )

    def _preprocess(self, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        assert self.preprocessor is not None
        if args:
            x, *rest_args = args
            x, ch_pos = self.preprocessor(x, kwargs.get("channel_positions"))
            args = (x, *rest_args)
        else:
            input_key = next(iter(kwargs))
            x = kwargs[input_key]
            x, ch_pos = self.preprocessor(x, kwargs.get("channel_positions"))
            kwargs = {**kwargs, input_key: x}
        if ch_pos is not None and "channel_positions" in kwargs:
            kwargs["channel_positions"] = ch_pos
        return args, kwargs

    def _adapt_channels(self, kwargs: dict) -> dict:
        assert self.channel_adapter is not None
        input_key = next(iter(kwargs))
        x = kwargs[input_key]
        if self._adapter_needs_positions:
            subject_ids = kwargs.get(
                "subject_ids",
                torch.zeros(x.shape[0], dtype=torch.long, device=x.device),
            )
            ch_pos = kwargs.get("channel_positions")
            x = self.channel_adapter(x, subject_ids, ch_pos)
        elif self._adapter_needs_subject:  # SubjectSessionLayers
            x = self.channel_adapter(x, kwargs["subject_ids"], kwargs["session_ids"])
        else:
            x = self.channel_adapter(x)
        return {**kwargs, input_key: x}

    def forward(self, *args, **kwargs) -> torch.Tensor:
        if self.preprocessor is not None and not self._preprocess_after_adapter:
            args, kwargs = self._preprocess(args, kwargs)
        if self.channel_adapter is not None:
            kwargs = self._adapt_channels(kwargs)
        if self.preprocessor is not None and self._preprocess_after_adapter:
            args, kwargs = self._preprocess(args, kwargs)

        if not self._inner_accepts_var_kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k in self._inner_param_names}

        # Clear before the forward so an activation captured by a previous
        # (possibly failed) call cannot leak into this one; clear again after
        # reading so we don't hold the autograd graph between steps.
        self._probed_activation.clear()
        out = self.wrapped_model(*args, **kwargs)
        if self._probe_handle is not None:
            if not self._probed_activation:
                raise RuntimeError(
                    "probe_layer hook did not fire during forward; the configured "
                    "submodule was not executed by this forward pass."
                )
            out = self._probed_activation[-1]
            self._probed_activation.clear()
            if self._probe_batch_dim != 0:
                out = out.movedim(self._probe_batch_dim, 0)
        if self.model_output_key is not None:
            out = out[self.model_output_key]
        if self.time_steps is not None:
            steps = self.time_steps(out)
            out = self.probe(self.aggregation(steps.flatten(0, 1)))
            out = out.unflatten(0, steps.shape[:2])
            if self.ctc:
                return out.log_softmax(-1)
            return out.flatten(1)[:, : self.n_step_outputs].contiguous()
        return self.probe(self.aggregation(out))
