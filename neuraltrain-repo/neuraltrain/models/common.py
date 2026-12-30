# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Common modules to be used with brain models."""

# pylint: disable=unused-variable

import contextlib
import importlib.util
import math
import re
import typing as tp
from collections import deque
from pathlib import Path

import numpy as np
import pydantic
import torch
from torch import nn
from torchvision.ops import MLP

from . import base as model_base

INVALID_POS_VALUE = -0.1  # See ns.extractors.ChannelPositions.INVALID_VALUE
# ns.extractors.MegChannelFeatures: position (3), direction (3), coil class one-hot
MEG_COIL_CLASSES = ("mag", "grad")  # MegChannelFeatures.COIL_CLASSES
MEG_POSITION_FEATURES = 3 + 3 + len(MEG_COIL_CLASSES)  # MegChannelFeatures.N_FEATURES
# ns.extractors.ChannelType: index of each channel's MNE type in CHANNEL_TYPES, else -1
CHANNEL_TYPES = ("eeg", "ecog", "seeg", "dbs", "mag", "grad", "eog", "ecg", "emg", "misc")
INVALID_CHANNEL_TYPE = -1  # ChannelType.INVALID_VALUE
EAR_REFERENCES = {"M1", "M2", "A1", "A2"}  # a channel referred to one sits at its anode


# from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
def get_1d_sincos_pos_embed(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """Fixed sin-cos embedding of shape ``(len(pos), embed_dim)``."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)  # (M, D/2)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)  # (M, D)


_T = tp.TypeVar("_T")


def parse_bipolar_name(name: str) -> tuple[str, str] | None:
    """Split a bipolar channel name into its anode and cathode.

    Returns ``("Fp1", "F3")`` for ``"Fp1-F3"``, or ``None`` when *name*
    does not look like a bipolar pair (i.e. does not contain exactly one
    hyphen separating two non-empty parts).
    """
    parts = name.split("-")
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0], parts[1]
    return None


def resolve_with_anode_fallback(
    name: str,
    lookup: tp.Callable[[str], _T | None],
) -> tuple[_T | None, bool]:
    """Resolve *name* through *lookup*, retrying with the anode if it fails.

    Shared by the EEG foundation-model wrappers (LaBraM, REVE, Signal-JEPA):
    bipolar names (CHB-MIT, SleepEDF) are absent from every model vocabulary,
    so the anode stands in for the pair.  *lookup* owns the vocabulary and the
    case policy and returns ``None`` for an unknown name.

    Returns ``(value, used_anode)``, where *used_anode* is ``True`` only when
    the value was resolved from the anode rather than from *name* itself.
    """
    value = lookup(name)
    if value is not None:
        return value, False
    pair = parse_bipolar_name(name)
    if pair is None:
        return None, False
    anode_value = lookup(pair[0])
    return anode_value, anode_value is not None


def remap_chs_info(
    chs_info: list[dict[str, tp.Any]],
    channel_mapping: dict[str, str] | None,
) -> list[dict[str, tp.Any]]:
    """Rename channels in *chs_info* via *channel_mapping*, returning a new list.

    Shared by the foundation-model wrappers that resolve channels by name
    (REVE, STEEGFormer, Signal-JEPA); channels absent from the mapping are left
    untouched. MEG sensor names are also tried in either spelling of the
    mapping: Neuromag / KIT whatever the separator (``MEG0113``, ``MEG-0113`` ->
    ``MEG 0113`` or ``MEG0113``) and CTF without the serial suffix
    (``MLC11-4504`` -> ``MLC11``). Other names must match exactly.
    """
    if not channel_mapping:
        return chs_info
    mapping = channel_mapping

    def remap(name: str) -> str:
        candidates = [name]
        if neuromag := re.fullmatch(r"MEG[ -]?(\d+)", name):
            candidates += [f"MEG {neuromag.group(1)}", f"MEG{neuromag.group(1)}"]
        elif ctf := re.fullmatch(r"(M[LRZ][FCTPO]\d{2})-\d+", name):
            candidates.append(ctf.group(1))
        for candidate in candidates:
            if candidate in mapping:
                return mapping[candidate]
        return name

    return [{**ch, "ch_name": remap(ch["ch_name"])} for ch in chs_info]


def compute_temporal_adjustment(n_times: int, patch_size: int) -> tuple[int, int]:
    """Compute how to align *n_times* to a multiple of *patch_size*.

    Returns ``(pad_right, truncate_right)`` -- at most one is non-zero.

    * ``n_times < patch_size`` -- pad to one full patch.
    * ``n_times`` not divisible by ``patch_size`` -- truncate the remainder.
    * Already aligned -- ``(0, 0)``.
    """
    if n_times < patch_size:
        return patch_size - n_times, 0
    remainder = n_times % patch_size
    if remainder != 0:
        return 0, remainder
    return 0, 0


def apply_temporal_adjustment(
    x: torch.Tensor,
    pad_right: int = 0,
    truncate_right: int = 0,
) -> torch.Tensor:
    """Zero-pad or truncate the last (time) dimension of *x*."""
    if pad_right > 0:
        return torch.nn.functional.pad(x, (0, pad_right))
    if truncate_right > 0:
        return x[..., :-truncate_right]
    return x


class BahdanauAttention(nn.Module):
    """Bahdanau attention from [1]_.

    Implementation inspired from pytorch's seq2seq tutorial:
    https://pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html#the-decoder

    .. [1] Bahdanau, Dzmitry, Kyunghyun Cho, and Yoshua Bengio. "Neural machine translation by
           jointly learning to align and translate." arXiv preprint arXiv:1409.0473 (2014).
    """

    def __init__(self, input_size, hidden_size, use_queries: bool = False):
        super().__init__()
        self.use_queries = use_queries
        self.Wa: nn.Module
        self.Ua: nn.Module
        if input_size is None:
            self.Wa = nn.LazyLinear(hidden_size)
            if use_queries:
                self.Ua = nn.LazyLinear(hidden_size)
        else:
            self.Wa = nn.Linear(input_size, hidden_size)
            if use_queries:
                self.Ua = nn.Linear(input_size, hidden_size)
        self.Va = nn.Linear(hidden_size, 1)

    def forward(self, keys, queries=None):
        """
        Parameters
        ----------
        keys:
            Key tensor of shape (batch_size, n_features, n_times).
        queries:
            Optional query tensor of shape (batch_size, n_features, n_times).
            If None, only keys are used.
        """
        if queries is not None and not self.use_queries:
            raise ValueError(
                "queries were passed but this BahdanauAttention was built with "
                "use_queries=False, so the query projection (Ua) does not exist."
            )
        keys = keys.transpose(2, 1)  # (B, F, T) -> (B, T, F)
        sum_ = self.Wa(keys)
        if queries is not None:
            queries = queries.transpose(2, 1)
            assert queries.shape == keys.shape
            sum_ += self.Ua(queries)

        scores = self.Va(torch.tanh(sum_))
        scores = scores.squeeze(2).unsqueeze(1)

        weights = nn.functional.softmax(scores, dim=-1)
        context = torch.bmm(weights, keys)

        context = context.transpose(2, 1)  # (B, 1, F) -> (B, F, 1)

        return context


class ChannelDropout(nn.Module):
    def __init__(self):
        super().__init__()
        raise NotImplementedError("See brainmagick.models.common.")

    def forward(self, x):
        raise NotImplementedError


class SubjectLayers(model_base.BaseModelConfig):
    """Configuration for per-subject linear projections.

    Parameters
    ----------
    n_subjects : int
        Number of subjects to allocate weight matrices for.
    bias : bool
        Include a bias term in each subject's projection.
    init_id : bool
        Initialize projection matrices to the identity (requires
        ``in_channels == out_channels``).
    mode : {"gather", "for_loop"}
        ``"gather"`` builds a ``(B, C_in, C_out)`` tensor via index_select
        (fast but memory-heavy for large channel counts).  ``"for_loop"``
        iterates over unique subjects (slower but lighter).
    subject_dropout : float or None
        Probability of replacing a subject index with a shared "dropout
        subject" during training.  Required when *average_subjects* is True.
    average_subjects : bool
        At inference time, use the shared dropout-subject weights for all
        examples.  Requires *subject_dropout* to be set.
    n_output_channels : int or None
        Number of output channels, when not given to :meth:`build`.
    """

    n_subjects: int = 200
    bias: bool = True
    init_id: bool = False
    mode: tp.Literal["gather", "for_loop"] = "gather"
    subject_dropout: float | None = None
    average_subjects: bool = False
    n_output_channels: int | None = None

    def _resolve_out_channels(self, out_channels: int | None) -> int:
        given = [n for n in (out_channels, self.n_output_channels) if n is not None]
        if len(given) != 1:
            raise ValueError(
                "Give the output channels either as n_output_channels or to build(), "
                f"got {self.n_output_channels} and {out_channels}."
            )
        return given[0]

    def build(self, in_channels: int, out_channels: int | None = None) -> nn.Module:
        kwargs = self.model_dump()
        del kwargs["name"], kwargs["n_output_channels"]
        out_channels = self._resolve_out_channels(out_channels)
        return SubjectLayersModel(in_channels, out_channels, **kwargs)


class SubjectLayersModel(nn.Module):
    """Per subject linear projection.

    Parameters
    ----------
    in_channels :
        Maximum number of input channels. A narrower input is projected with
        the weights of its first channels, e.g. per-recording channel slots.
    out_channels :
        Number of output channels.
    n_subjects :
        Number of subjects to initialize weights for.
    bias:
        If True, use a bias term.
    init_id :
        If True, initialize the projection matrices with the identity.
    mode :
        How to apply the linear projection. With "gather" (original implementation), a tensor of
        shape (batch_size, in_channels, out_channels) containing the projection matrices for each
        example in the batch is first created. This tensor can be very large when the number of
        channels is high (e.g. when using on fMRI data with many input voxels). In this case, it
        may be better to use "for_loop": this will loop over each unique subject in the batch to
        apply the projection separately.
    subject_dropout :
        If not None, probability with which a subject's index is replaced by a shared "dropout
        subject" during training. An extra row is added to the weight matrix for this purpose.
        Required when ``average_subjects`` is True.
    average_subjects :
        If True, use the shared dropout-subject weights for all examples (inference shortcut).
        Requires ``subject_dropout`` to be set.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        n_subjects: int = 200,
        bias: bool = True,
        init_id: bool = False,
        mode: tp.Literal["gather", "for_loop"] = "gather",
        subject_dropout: float | None = None,
        average_subjects: bool = False,
    ):
        super().__init__()
        self.n_subjects = n_subjects
        self.subject_dropout = subject_dropout
        num_weight_subjects = n_subjects + 1 if subject_dropout else n_subjects
        self.weights = nn.Parameter(
            torch.empty(num_weight_subjects, in_channels, out_channels)
        )
        self.bias = (
            nn.Parameter(torch.empty(num_weight_subjects, out_channels)) if bias else None
        )
        if init_id:
            if in_channels != out_channels:
                raise ValueError(
                    "in_channels and out_channels must be the same for identity initialization."
                )
            self.weights.data[:] = torch.eye(in_channels)[None]
            if self.bias is not None:
                self.bias.data[:] = 0
        else:
            self.weights.data.normal_()
            if self.bias is not None:
                self.bias.data.normal_()
        self.weights.data *= 1 / in_channels**0.5
        if self.bias is not None:
            self.bias.data *= 1 / in_channels**0.5
        self.average_subjects = average_subjects
        self.mode = mode

    def forward(
        self,
        x: torch.Tensor,  # (batch_size, in_channels) or (batch_size, in_channels, n_times)
        subjects: torch.Tensor,  # (batch_size,)
    ) -> (
        torch.Tensor
    ):  # (batch_size, out_channels) or (batch_size, out_channels, n_times)
        if x.ndim not in [2, 3]:
            raise ValueError(f"Expected shape (B, C, T) or (B, C), got {x.shape}")
        if x.ndim == 2:
            has_time_dimension = False
            x = x.unsqueeze(2)
        else:
            has_time_dimension = True
        B, C, T = x.shape
        N, max_channels, D = self.weights.shape
        if C > max_channels:
            raise ValueError(
                f"Input has {C} channels but the layer was built for at most "
                f"{max_channels}; build it with the widest input's channel count."
            )
        subject_weights = self.weights[:, :C]

        if self.average_subjects:
            if not self.subject_dropout:
                raise ValueError("subject_dropout must be set to average subjects.")
            weights = subject_weights[self.n_subjects]
            out = torch.einsum("bct,cd->bdt", x, weights)
            if self.bias is not None:
                out += self.bias[self.n_subjects].view(1, D, 1)
            return out if has_time_dimension else out.squeeze(2)
        if self.training and self.subject_dropout:
            subject_dropout_mask = (
                torch.rand(subjects.shape, device=subjects.device) < self.subject_dropout
            )
            subjects = subjects.clone()
            subjects[subject_dropout_mask] = self.n_subjects
        if subjects.max() >= N:
            raise ValueError(
                f"Subject index {subjects.max()} out of range for {N} weight slots"
            )
        if self.mode == "gather":
            weights = subject_weights.index_select(0, subjects.flatten())
            out = torch.einsum("bct,bcd->bdt", x, weights)
            if self.bias is not None:
                out += self.bias.index_select(0, subjects.flatten()).view(B, D, 1)
        else:
            out = torch.empty((B, D, T), device=x.device)
            for subject in subjects.unique():
                mask = subjects.reshape(-1) == subject
                out[mask] = torch.einsum("bct,cd->bdt", x[mask], subject_weights[subject])
                if self.bias is not None:
                    out[mask] += self.bias[subject].view(1, D, 1)
        return out if has_time_dimension else out.squeeze(2)

    def __repr__(self):
        S, C, D = self.weights.shape
        return f"SubjectLayersModel({C}, {D}, {S})"


class SubjectSessionLayers(SubjectLayers):
    """:class:`SubjectLayers` plus a correction of each session's weights and bias. For
    an input ``x`` of subject ``s`` and session ``k``::

        y = x @ (W[s] + dW[k]) + b[s] + db[k]

    The corrections start at zero, drawing no random numbers: the layer starts as
    :class:`SubjectLayers`. A session with training windows learns its correction; one
    without reads its subject's weights alone. Within-, cross- and mixed-session tasks
    thus take the same layer.

    Parameters
    ----------
    n_sessions : int
        Number of sessions to allocate corrections for.
    """

    n_sessions: int = 128

    def build(self, in_channels: int, out_channels: int | None = None) -> nn.Module:
        kwargs = self.model_dump()
        del kwargs["name"], kwargs["n_output_channels"]
        out_channels = self._resolve_out_channels(out_channels)
        return SubjectSessionLayersModel(in_channels, out_channels, **kwargs)


class SubjectSessionLayersModel(SubjectLayersModel):
    """:class:`SubjectLayersModel` plus a correction per session, starting at zero (see
    :class:`SubjectSessionLayers`)."""

    def __init__(
        self, in_channels: int, out_channels: int, *, n_sessions: int, **kwargs: tp.Any
    ):
        super().__init__(in_channels, out_channels, **kwargs)
        self.session_weights = nn.Parameter(
            torch.zeros(n_sessions, in_channels, out_channels)
        )
        self.session_bias = (
            None
            if self.bias is None
            else nn.Parameter(torch.zeros(n_sessions, out_channels))
        )

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,  # (batch_size, in_channels) or (batch_size, in_channels, n_times)
        subjects: torch.Tensor,  # (batch_size,)
        sessions: torch.Tensor,  # (batch_size,)
    ) -> torch.Tensor:
        n_sessions = len(self.session_weights)
        if sessions.min() < 0 or sessions.max() >= n_sessions:
            raise ValueError(
                f"{n_sessions} session corrections, got session ids "
                f"{int(sessions.min())} to {int(sessions.max())}: raise n_sessions"
            )
        out = super().forward(x, subjects)
        index = sessions.flatten()
        weights = self.session_weights[index, : x.shape[1]]
        correction = torch.einsum("bc...,bcd->bd...", x, weights)
        if self.session_bias is not None:
            bias = self.session_bias[index]
            correction = correction + bias.view(*bias.shape, *(1,) * (x.ndim - 2))
        return out + correction


class LowRankSubjectLayers(SubjectLayers):
    """:class:`SubjectLayers` factorized as RaBBIT's shared-idiosyncratic decomposition
    (Moussa & Toneva, 2026, arXiv:2607.05171). For an input ``x`` of subject ``s``::

        y = x @ W_shared + (x @ A) @ D[s] + b[s]

    - ``W_shared``: (in_channels, out_channels), shared across subjects; factorized as
      (in_channels, shared_rank) @ (shared_rank, out_channels) if ``shared_rank`` is set
    - ``A``: (in_channels, subject_rank), shared across subjects
    - ``D[s]``: (subject_rank, out_channels) and ``b[s]``: (out_channels,), per subject
      and initialized to zero

    Per-subject parameters thus scale with ``n_subjects * subject_rank * out_channels``
    instead of ``n_subjects * in_channels * out_channels``.

    Parameters
    ----------
    shared_rank : int or None
        Rank of ``W_shared``, or None for a full-rank one.
    subject_rank : int
        Rank of each subject's deviation ``A @ D[s]``.
    """

    shared_rank: int | None = None
    subject_rank: int = 64

    def model_post_init(self, __context: tp.Any) -> None:
        if self.init_id:
            raise ValueError("init_id is not supported by LowRankSubjectLayers.")
        super().model_post_init(__context)

    def build(self, in_channels: int, out_channels: int | None = None) -> nn.Module:
        kwargs = self.model_dump()
        del kwargs["name"], kwargs["init_id"], kwargs["n_output_channels"]
        out_channels = self._resolve_out_channels(out_channels)
        return LowRankSubjectLayersModel(in_channels, out_channels, **kwargs)


class LowRankSubjectLayersModel(nn.Module):
    """Per subject linear projection ``y = x @ W_shared + (x @ A) @ D[s] + b[s]`` (see
    :class:`LowRankSubjectLayers`): ``W_shared`` is ``shared_in`` (``@ shared_out``),
    ``A`` is ``subject_in``, and ``D`` and ``b`` are the weights and bias of
    ``subject_layers``, a :class:`SubjectLayersModel` that takes the other keyword
    arguments.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        shared_rank: int | None = None,
        subject_rank: int = 64,
        **kwargs: tp.Any,
    ):
        super().__init__()
        shared_dim = out_channels if shared_rank is None else shared_rank
        self.shared_in = nn.Parameter(
            torch.randn(in_channels, shared_dim) / in_channels**0.5
        )
        self.shared_out = (
            None
            if shared_rank is None
            else nn.Parameter(torch.randn(shared_rank, out_channels) / shared_rank**0.5)
        )
        self.subject_in = nn.Parameter(
            torch.randn(in_channels, subject_rank) / in_channels**0.5
        )
        self.subject_layers = SubjectLayersModel(subject_rank, out_channels, **kwargs)
        self.subject_layers.weights.data.zero_()
        if self.subject_layers.bias is not None:
            self.subject_layers.bias.data.zero_()

    def forward(
        self,
        x: torch.Tensor,  # (batch_size, in_channels) or (batch_size, in_channels, n_times)
        subjects: torch.Tensor,  # (batch_size,)
    ) -> (
        torch.Tensor
    ):  # (batch_size, out_channels) or (batch_size, out_channels, n_times)
        C, max_channels = x.shape[1], self.shared_in.shape[0]
        if C > max_channels:
            raise ValueError(
                f"Input has {C} channels but the layer was built for at most "
                f"{max_channels}; build it with the widest input's channel count."
            )
        shared = torch.einsum("bc...,ck->bk...", x, self.shared_in[:C])
        if self.shared_out is not None:
            shared = torch.einsum("bk...,kd->bd...", shared, self.shared_out)
        coeffs = torch.einsum("bc...,cr->br...", x, self.subject_in[:C])
        return shared + self.subject_layers(coeffs, subjects)


class FourierEmb(model_base.BaseModelConfig):
    """Configuration for Fourier positional embedding.

    Parameters
    ----------
    n_freqs :
        Number of frequencies (harmonics) used to encode **one** dimension.
    total_dim :
        If provided instead of `n_freqs`, this will be used to compute the number of
        frequencies following this relationship:

            n_freqs = (total_dim / 2) ** (1 / n_dims)

        If the resulting `n_freqs` is not an integer an exception will be raised.
    n_dims :
        Number of dimensions to embed. This should be 2 for 2D positions (e.g. MNE layouts) or 3
        for 3D positions (e.g. MNE montages).
    margin :
        How much to extend the range of the embedding to avoid edge effects.
    """

    n_freqs: int | None = 12
    total_dim: int | None = None
    n_dims: int = 2
    margin: float = 0.2

    def build(self) -> "FourierEmbModel":
        if self.total_dim is not None and self.n_freqs is None:
            n_freqs = (self.total_dim / 2) ** (1 / self.n_dims)
            if abs(n_freqs - round(n_freqs)) > 1e-6:  # Check if n_freqs is integer
                raise ValueError("(total_dim / 2) ** (1 / n_dims) must be an integer.")
            n_freqs = round(n_freqs)
        elif self.n_freqs is not None and self.total_dim is None:
            n_freqs = self.n_freqs
        else:
            raise ValueError("Exactly one of n_freqs and total_dim must be provided.")

        return FourierEmbModel(
            n_freqs=n_freqs,
            n_dims=self.n_dims,
            margin=self.margin,
        )


class FourierEmbModel(nn.Module):
    """Fourier positional embedding.

    Unlike traditional embedding this is not using exponential periods for cosines and sinuses, but
    typical `2 pi k` which can represent any function over [0, 1]. As this function would be
    necessarily periodic, we take a bit of margin and do over e.g. [-0.2, 1.2].
    """

    def __init__(
        self,
        n_freqs: int,
        n_dims: int,
        margin: float,
    ):
        super().__init__()
        self.n_freqs = n_freqs
        self.n_dims = n_dims
        self.margin = margin

        # Precompute sin/cos arguments
        freqs = torch.arange(n_freqs)
        width = 1 + 2 * self.margin
        pos = 2 * math.pi * freqs / width
        self.register_buffer("pos", pos)

    @property
    def total_dim(self) -> int:
        """Total dimension of the embedding."""
        return (self.n_freqs**self.n_dims) * 2

    @staticmethod
    def _outer_sum(x: torch.Tensor) -> torch.Tensor:
        """Outer sum between the last dimensions of `x`.

        x.shape[-1] is expected to match the dimensions of the grid, between which the outer sum
        is computed. For example, if x.shape[-1] == 2, the outer sum will be computed between the
        last two dimensions of `x`, i.e. x[..., 0] and x[..., 1].
        """
        inds = deque([slice(None)] + [None] * (x.shape[-1] - 1))
        out = x[..., 0][(...,) + tuple(inds)]
        for i in range(1, x.shape[-1]):
            inds.rotate()
            out = out + x[..., i][(...,) + tuple(inds)]
        return out

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Compute Fourier embedding for the given positions.

        Parameters
        ----------
        positions : Tensor
            Coordinates of shape ``(..., D)`` where ``D`` equals *n_dims*.
        """
        *O, D = positions.shape
        if D != self.n_dims:
            raise ValueError(f"Expected {self.n_dims} positions, got {D}.")
        positions = positions + self.margin
        locs = torch.einsum("bcd,f->bcfd", positions, self.pos)
        loc_grid = self._outer_sum(locs).view(*O, -1)
        emb = torch.cat(
            [
                torch.cos(loc_grid),
                torch.sin(loc_grid),
            ],
            dim=-1,
        )
        return emb


class ChannelMerger(model_base.BaseBrainModelConfig):
    """Configuration for the ChannelMerger module.

    Parameters
    ----------
    embed_ref :
        Also embed the reference position, e.g. to enable handling bipolar channels. This requires
        passing both `positions` and `ref_positions` to `forward()`.
    dropout_around_channel :
        If True, randomly sample a channel to apply dropout around. If False, randomly sample a
        point in [0, 1] ^ D, where D is the number of dimensions (2 or 3), around which to apply
        dropout.
    unmerge :
        If True, unmerge (rather than merge) channels. This is useful to compute the inverse
        operation of a default `ChannelMerger`. In this case, the input to `forward()` should be of
        shape (B, n_virtual_channels, T).
    invalid_value :
        If all position dimensions for a channel are equal to `invalid_value`, the channel will be
        masked out. This is useful when examples within a batch contain different channels and
        therefore some channels need to be ignored for some of the examples.

        NOTE: `ns.extractors.ChannelPositions` defines this value as well.
    select_first_if_positions_equal :
        If True, examples whose valid channels all have the same position (e.g. all filled with 0
        by `ns.extractors.ChannelPositions(zero_unknown=True)`) skip the attention and select their
        first `n_virtual_channels` valid channels instead.
    n_extra_features :
        Number of per-channel features after the coordinates in ``positions``, appended
        to their Fourier embedding, e.g. the direction and coil class of
        ``ns.extractors.MegChannelFeatures``, which tell apart the co-located channels
        of a Neuromag triplet.
    subject_layer :
        Optional per-subject projection of Fourier embeddings to attention scores. Its
        configuration controls subject count, bias, initialization, execution mode, subject
        dropout and explicit average-subject selection. If None, use one shared attention head.
    adapter :
        As a pretraining tokenizer's projection: a learned linear adapter when the virtual
        channels (``n_virtual_channels`` per sample of a patch) differ from the width they
        map to or from; matching widths need none.
    """

    n_virtual_channels: int = 270
    fourier_emb_config: FourierEmb = FourierEmb(
        n_freqs=None,
        total_dim=288,
        n_dims=2,
    )
    dropout: float = 0
    dropout_around_channel: bool = False
    usage_penalty: float = 0.0
    n_extra_features: int = 0
    subject_layer: SubjectLayers | None = None
    embed_ref: bool = False
    unmerge: bool = False
    invalid_value: float = INVALID_POS_VALUE
    select_first_if_positions_equal: bool = False
    adapter: bool = False

    def build(self) -> "ChannelMergerModel":
        return ChannelMergerModel(self)


class ChannelMergerModel(nn.Module):
    """``nn.Module`` implementation of :class:`ChannelMerger`.

    Merges (or unmerges) channels via Fourier-embedding-based spatial attention.
    """

    def __init__(self, config: ChannelMerger = ChannelMerger()):
        super().__init__()
        self.embedding = config.fourier_emb_config.build()
        self.n_dims = self.embedding.n_dims
        pos_dim = self.embedding.total_dim
        assert isinstance(pos_dim, int)  # for mypy

        self.n_virtual_channels = config.n_virtual_channels
        self.embed_ref = config.embed_ref
        self.n_extra_features = config.n_extra_features
        n_params_pos_dim = (
            pos_dim * 2 if self.embed_ref else pos_dim
        ) + self.n_extra_features
        self.subject_layer = (
            config.subject_layer.build(n_params_pos_dim, config.n_virtual_channels)
            if config.subject_layer is not None
            else None
        )
        self.heads = (
            nn.Parameter(
                torch.randn(config.n_virtual_channels, n_params_pos_dim) / pos_dim**0.5
            )
            if self.subject_layer is None
            else None
        )
        self.invalid_value = config.invalid_value
        self.dropout = config.dropout
        self.dropout_around_channel = config.dropout_around_channel
        self.usage_penalty = config.usage_penalty
        self._penalty = torch.tensor(0.0)
        self.unmerge = config.unmerge
        self.select_first_if_positions_equal = config.select_first_if_positions_equal

    @property
    def training_penalty(self):
        return self._penalty.to(next(self.parameters()).device)

    def _get_weights(
        self,
        subject_ids: torch.Tensor,
        positions: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        B, C, _ = positions.shape
        n_coords = positions.shape[2] - self.n_extra_features
        coords, extra = positions.split([n_coords, self.n_extra_features], dim=2)
        if self.embed_ref:
            if n_coords == self.n_dims:
                ref_pad = torch.full(
                    (B, C, self.n_dims),
                    self.invalid_value,
                    dtype=positions.dtype,
                    device=positions.device,
                )
                coords = torch.cat([coords, ref_pad], dim=2)
            if coords.shape[2] != self.n_dims * 2:  # type: ignore
                got = coords.shape[2]
                raise ValueError(
                    f"embed_ref needs {self.n_dims * 2} dims (+ {self.n_extra_features} "
                    f"extra features), got {got}"
                )
            embedding = torch.cat(
                [
                    self.embedding(coords[..., : self.n_dims]),  # type: ignore
                    self.embedding(coords[..., self.n_dims :]),  # type: ignore
                ],
                dim=2,
            )
        else:
            if n_coords != self.n_dims:
                raise ValueError(
                    f"Expected {self.n_dims} spatial dimensions (+ {self.n_extra_features} "
                    f"extra features), got {positions.shape[2]}"
                )
            embedding = self.embedding(coords)
        embedding = torch.cat([embedding, extra.to(embedding)], dim=2)

        score_offset = torch.zeros(B, C, device=device)
        invalid_mask = (positions == self.invalid_value).all(dim=-1)
        score_offset = score_offset.masked_fill(invalid_mask, float("-inf"))

        if self.training and self.dropout:
            if self.unmerge:
                raise NotImplementedError(
                    "Figure out how to apply dropout if unmerge=True"
                )
            if self.dropout_around_channel:
                all_valid_positions = positions[~invalid_mask]
                ind = int(torch.randint(0, all_valid_positions.shape[0], (1,))[0])
                center_to_ban = all_valid_positions[ind, : self.n_dims].to(device)
            else:
                center_to_ban = torch.rand(self.n_dims, device=device)
            radius_to_ban = self.dropout
            banned = (positions[:, :, : self.n_dims] - center_to_ban).norm(
                dim=-1
            ) <= radius_to_ban
            score_offset = score_offset.masked_fill(banned, float("-inf"))

        if self.subject_layer is not None:
            scores = self.subject_layer(embedding.transpose(1, 2), subject_ids)
        else:
            assert self.heads is not None
            scores = torch.einsum(
                "bcd,od->boc", embedding, self.heads
            )  # (batch, virtual_channels, physical_channels)
        if self.unmerge:
            weights = torch.softmax(
                scores.transpose(1, 2), dim=2
            )  # (batch, physical_channels, virtual_channels)
            # mask physical channels that are padded, after softmax to prevent NaN gradients
            weights = weights.masked_fill(invalid_mask[..., None], 0.0)
        else:
            # set padded physical channel scores to -inf so softmax gives them zero weight
            scores += score_offset[:, None]
            # an example with no channel left (all padded or dropped out) gets zero weights
            # without a NaN softmax: its gradient would turn every head NaN
            empty = score_offset.isinf().all(dim=1)[:, None, None]
            weights = torch.softmax(scores.masked_fill(empty, 0.0), dim=2)
            weights = weights.masked_fill(empty, 0.0)
        if self.select_first_if_positions_equal:
            invalid = invalid_mask[..., None]
            pos_max = positions.masked_fill(invalid, float("-inf")).amax(dim=1)
            pos_min = positions.masked_fill(invalid, float("inf")).amin(dim=1)
            all_equal = (pos_max == pos_min).all(dim=-1)  # False if no valid channel
            valid = score_offset.isfinite()  # not invalid nor dropped out
            valid_rank = valid.cumsum(dim=1) - 1  # shape: (B, C)
            virtual = torch.arange(self.n_virtual_channels, device=device)
            select_first = valid[:, None] & (valid_rank[:, None] == virtual[:, None])
            if self.unmerge:
                select_first = select_first.transpose(1, 2)
            weights = torch.where(
                all_equal[:, None, None].to(device), select_first.to(weights), weights
            )
        return weights

    def forward(
        self,
        meg: torch.Tensor,
        subject_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Apply spatial attention on input.

        Parameters
        ----------
        positions :
            Normalized (x, y) coordinates for each channel in `meg`, of shape (B, C, 2).
            If shape is (B, C, 4), the additional two coordinates per channel indicate the
            position of the reference electrode. See `ns.extractors.ChannelPositions`.
            ``n_extra_features`` more columns follow, e.g. the sensor direction and coil
            class of `ns.extractors.MegChannelFeatures`.
        """
        weights = self._get_weights(subject_ids, positions, meg.device)
        out = weights @ meg
        if self.training and self.usage_penalty > 0.0:
            usage = weights.mean(dim=(0, 1)).sum()
            self._penalty = torch.tensor(self.usage_penalty * usage, device=meg.device)
        return out


class LayerScale(nn.Module):
    """Layer scale from [Touvron et al 2021] (https://arxiv.org/pdf/2103.17239.pdf).
    This rescales diagonally residual outputs close to 0 initially, then learned.
    """

    def __init__(self, channels: int, init: float = 0.1, boost: float = 5.0):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(channels))
        self.scale.data[:] = init / boost
        self.boost = boost

    def forward(self, x):
        return (self.boost * self.scale[:, None]) * x


class UnitNorm(nn.Module):
    """Normalize last dimension of tensor to have unit Frobenius norm.

    Useful for parametrizing different normalization alternatives in `Mlp` below.

    NOTE: `hidden_dim` argument included for consistency with other normalization layers (e.g.
          BatchNorm).
    """

    def __init__(self, hidden_dim: int = 0) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / x.norm(p="fro", dim=-1, keepdim=True)


class Mean(nn.Module):
    def __init__(self, dim: int, keepdim: bool = False):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=self.dim, keepdim=self.keepdim)


class NormDenormScaler(nn.Module):
    """Norm-denorm scaler inspired by [1]_.

    At inference time, this module applies z-score normalization of its input, followed by
    de-normalization based on the statistics of the data seen at instantiation.

    Parameters
    ----------
    x :
        Data on which to fit the denormalizer, of shape (n_examples, n_features).
    affine :
        If True, de-normalize with the statistics of `x`.

    References
    ----------
    .. [1] Ozcelik, Furkan, and Rufin VanRullen. "Natural scene reconstruction from fMRI signals
       using generative latent diffusion." Scientific Reports 13.1 (2023): 15666.
    """

    def __init__(self, x: torch.Tensor, affine: bool = True):
        super().__init__()

        if x.ndim != 2:
            raise ValueError(f"Tensor must be 2D (flattened), got ndim={x.ndim}")

        self.scaler = nn.BatchNorm1d(
            x.shape[1], affine=affine, track_running_stats=False, eps=1e-15
        ).eval()

        if affine:
            # Disable gradient as this is not currently intended to be finetuned
            self.scaler.weight.requires_grad = False
            self.scaler.bias.requires_grad = False

            self.scaler.weight.data = x.std(dim=0, correction=0)
            self.scaler.bias.data = x.mean(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaler(x)


class Mlp(model_base.BaseModelConfig):
    """Multilayer perceptron, e.g. for use as projection head.

    Notes
    -----
    Input size can be specified in the config or at build time.
    Output size can be specified at build time through the `output_size` parameter: it will be
    appended to `hidden_sizes` as the final layer.
    When `hidden_sizes` is empty or None and `output_size` is given, `build()` returns a
    single ``nn.Linear`` layer. When both are absent it returns ``nn.Identity``.
    """

    input_size: int | None = None
    hidden_sizes: list[int] | None = None

    norm_layer: tp.Literal["layer", "batch", "instance", "unit", None] = None
    activation_layer: tp.Literal["relu", "gelu", "elu", "prelu", None] = "relu"

    bias: bool = True
    dropout: float = 0.0

    @staticmethod
    def _get_norm_layer(kind: str | None) -> type[nn.Module] | None:
        return {
            "batch": nn.BatchNorm1d,
            "layer": nn.LayerNorm,
            "instance": nn.InstanceNorm1d,
            "unit": UnitNorm,
            None: None,
        }[kind]

    @staticmethod
    def _get_activation_layer(kind: str | None) -> type[nn.Module]:
        return {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "elu": nn.ELU,
            "prelu": nn.PReLU,
            None: nn.Identity,
        }[kind]

    def build(
        self, input_size: int | None = None, output_size: int | None = None
    ) -> nn.Sequential | nn.Linear | nn.Identity:
        input_size = self.input_size if input_size is None else input_size
        if input_size is None:
            raise ValueError("input_size cannot be None.")
        if not self.hidden_sizes:
            if output_size is None:
                return nn.Identity()
            return nn.Linear(input_size, output_size)

        hidden_sizes = self.hidden_sizes.copy()
        if output_size is not None:
            hidden_sizes.append(output_size)

        return MLP(
            in_channels=input_size,
            hidden_channels=hidden_sizes,
            norm_layer=self._get_norm_layer(self.norm_layer),
            activation_layer=self._get_activation_layer(self.activation_layer),
            bias=self.bias,
            dropout=self.dropout,
        )


class TemporalDownsampling(model_base.BaseModelConfig):
    """Temporal downsampling via a 2-D convolution over the time axis.

    Parameters
    ----------
    kernel_size : int
        Kernel height (time-axis) of the downsampling convolution.
    stride : int
        Stride along the time axis.
    layer_norm : bool
        Apply ``LayerNorm`` after the convolution.
    layer_norm_affine : bool
        Use learnable affine parameters in the ``LayerNorm``.
    gelu : bool
        Apply GELU activation after normalization.
    """

    kernel_size: int = 45
    stride: int = 45
    layer_norm: bool = True
    layer_norm_affine: bool = True
    gelu: bool = True

    def build(self, dim: int) -> nn.Module:
        return TemporalDownsamplingModel(dim=dim, config=self)


class TemporalDownsamplingModel(nn.Module):
    """``nn.Module`` implementation of :class:`TemporalDownsampling`."""

    def __init__(
        self,
        dim: int,
        config: TemporalDownsampling | None = None,
    ) -> None:
        config = config if config is not None else TemporalDownsampling()
        super().__init__()

        self.agg = nn.Conv2d(
            1, 1, kernel_size=(config.kernel_size, 1), stride=(config.stride, 1)
        )
        self.layer_norm = (
            nn.LayerNorm(dim, eps=1e-8, elementwise_affine=config.layer_norm_affine)
            if config.layer_norm
            else None
        )
        self.gelu = nn.GELU() if config.gelu else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x.shape expected to be (B, 1, T, F)
        if x.ndim != 4:
            raise ValueError(f"Input must be of shape (B, 1, T, F), got {x.shape}")
        x = self.agg(x)
        if self.layer_norm:
            x = self.layer_norm(x)
        if self.gelu:
            x = self.gelu(x)
        return x


class PatchLayers(model_base.BaseModelConfig):
    """One linear projection per patch of the ``dim`` patch dimension, e.g. one
    readout per cortical patch, and per subject if ``n_subjects`` is set.

    A projection shared by every patch (``Mlp``) must produce each patch's own
    output pattern from its token, i.e. learn patch × content interactions in the
    transformer; one projection per patch makes the readout linear per patch, as a
    per-vertex whole-brain readout is per vertex. Only for patch dimensions whose
    positions mean the same everywhere, e.g. fixed fsaverage patches.

    ``subject_dropout`` replaces a subject's index by a shared extra subject with
    this probability during training, as in ``SubjectLayers``.

    ``rank`` makes the projections low rank: two linear maps through ``rank``
    dimensions, one shared by every patch and subject, the other one per patch (and
    subject). ``shared_stage="first"`` shares the first, for outputs that differ per
    patch, e.g. a readout of a patch's vertices from its token; ``"second"`` shares
    the second, for inputs that differ per patch, e.g. a token read from the
    grayordinates of a cortical area, whose order means something else in every area.
    E.g. 160 fsaverage1 patches of 153 fsaverage5 vertices read from 192 dimensions:
    4.7M parameters at full rank, 0.8M at rank 32.
    """

    dim: str = "space"
    n_subjects: int | None = None
    subject_dropout: float | None = None
    bias: bool = True
    rank: int | None = pydantic.Field(default=None, gt=0)
    shared_stage: tp.Literal["first", "second"] = "first"

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.shared_stage != "first" and self.rank is None:
            raise ValueError(f"shared_stage={self.shared_stage!r} needs a rank")

    def build(
        self, in_channels: int, out_channels: int, n_patches: int
    ) -> "PatchLayersModel":
        return PatchLayersModel(self, in_channels, out_channels, n_patches)


class PatchLayersModel(nn.Module):
    """Module of :class:`PatchLayers`, on ``(batch, channels, patches, *rest)``
    tensors."""

    def __init__(
        self,
        config: PatchLayers,
        in_channels: int,
        out_channels: int,
        n_patches: int,
    ) -> None:
        super().__init__()
        self.config = config
        n_subjects = config.n_subjects
        if n_subjects is not None and config.subject_dropout:
            n_subjects += 1  # the shared dropout subject
        lead = () if n_subjects is None else (n_subjects,)
        self.down: nn.Linear | None = None
        self.up: nn.Linear | None = None
        if config.rank is not None and config.shared_stage == "first":
            self.down = nn.Linear(in_channels, config.rank, bias=False)
            in_channels = config.rank
        elif config.rank is not None:
            self.up = nn.Linear(config.rank, out_channels, bias=False)
            out_channels = config.rank
        self.weight = nn.Parameter(
            torch.randn(*lead, n_patches, in_channels, out_channels) / in_channels**0.5
        )
        self.bias = (
            nn.Parameter(torch.zeros(*lead, n_patches, out_channels))
            if config.bias
            else None
        )

    def forward(
        self,
        x: torch.Tensor,  # (batch, channels, patches, *rest)
        subject_ids: torch.Tensor | None = None,
        rows: torch.Tensor | None = None,
        skip: torch.Tensor | None = None,  # (batch, patches, *rest)
    ) -> torch.Tensor:
        """``rows``: ``(batch, patches)`` rows of sampled patches in the patch table
        (:attr:`~neuraltrain.pretrain.named.NamedTensor.dim_indices`); None for the
        whole table. ``skip``: the tokens left out, zeros in the output."""
        if self.down is not None:
            x = self.down(x.movedim(1, -1)).movedim(-1, 1)
        if rows is None and skip is None:
            out = self._project(x, subject_ids)
        else:
            out = self._project_tokens(x, subject_ids, rows, skip)
        if self.up is not None:
            out = self.up(out.movedim(1, -1)).movedim(-1, 1)
        return out

    def _subjects(
        self, subject_ids: torch.Tensor | None, device: torch.device
    ) -> torch.Tensor:
        n_subjects = self.config.n_subjects
        if subject_ids is None or n_subjects is None:
            raise ValueError("subject_ids is required by PatchLayers per subject")
        subjects = subject_ids.reshape(-1).long().to(device)
        if self.training and self.config.subject_dropout:
            drop = torch.rand(subjects.shape, device=device) < self.config.subject_dropout
            subjects = subjects.masked_fill(drop, n_subjects)
        return subjects

    def _project(self, x: torch.Tensor, subject_ids: torch.Tensor | None) -> torch.Tensor:
        rest = "".join("xyzw"[: x.ndim - 3])
        weight, bias = self.weight, self.bias
        if self.config.n_subjects is None:
            out = torch.einsum(f"bcp{rest},pcd->bdp{rest}", x, weight)
            if bias is not None:
                out = out + bias.T.reshape(1, *bias.T.shape, *[1] * len(rest))
            return out
        subjects = self._subjects(subject_ids, x.device)
        out = torch.einsum(f"bcp{rest},bpcd->bdp{rest}", x, weight[subjects])
        if bias is not None:
            out = out + bias[subjects].transpose(1, 2).reshape(
                *out.shape[:3], *[1] * len(rest)
            )
        return out

    def _project_tokens(
        self,
        x: torch.Tensor,
        subject_ids: torch.Tensor | None,
        rows: torch.Tensor | None,
        skip: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project the tokens not in ``skip``, as one matmul per patch (and subject)."""
        tokens = x.movedim(1, -1)  # (batch, patches, *rest, channels)
        batch, n_patches = tokens.shape[:2]
        if rows is None:
            rows = torch.arange(n_patches, device=x.device).expand(batch, -1)
        lead = [1] * (tokens.ndim - 3)
        group = rows.to(x.device).reshape(batch, n_patches, *lead)
        weight: torch.Tensor = self.weight
        bias: torch.Tensor | None = self.bias
        if self.config.n_subjects is not None:
            subjects = self._subjects(subject_ids, x.device).reshape(batch, 1, *lead)
            group = group + subjects * weight.shape[-3]
            used, group = torch.unique(group, return_inverse=True)
            weight = weight.flatten(0, 1)[used]
            bias = None if bias is None else bias.flatten(0, 1)[used]
        group = group.expand(tokens.shape[:-1])
        keep = torch.ones_like(group, dtype=torch.bool) if skip is None else ~skip
        kept = keep.to(x.device).nonzero(as_tuple=True)  # syncs, once for all three uses
        group = group[kept]
        # slot: rank of each token among its group's tokens
        order = group.argsort(stable=True)
        counts = torch.bincount(group, minlength=weight.shape[0])
        slot = torch.empty_like(group)
        slot[order] = (
            torch.arange(len(group), device=x.device)
            - (counts.cumsum(0) - counts)[group[order]]
        )
        buckets = tokens.new_zeros(weight.shape[0], int(counts.max()), tokens.shape[-1])
        buckets = buckets.index_put((group, slot), tokens[kept])
        projected = torch.bmm(buckets, weight)  # (groups, tokens, out)
        if bias is not None:
            projected = projected + bias[:, None]
        out = projected.new_zeros(*keep.shape, weight.shape[-1])
        out = out.index_put(kept, projected[group, slot])
        return out.movedim(-1, 1)


class FourierResample(nn.Module):
    """Band-limited resampling of the time axis by *ratio*, by zero-padding or truncating
    its spectrum."""

    def __init__(self, ratio: float):
        super().__init__()
        self.ratio = ratio

    @classmethod
    def between(cls, frequency: float | None, target: float | None) -> tp.Self | None:
        """Resampler from *frequency* to *target*, ``None`` if unset or equal."""
        if target is None or frequency is None or frequency == target:
            return None
        return cls(target / frequency)

    def n_out(self, n_in: int) -> int:
        return round(n_in * self.ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_in = x.shape[-1]
        n_out = self.n_out(n_in)
        # fp32: cuFFT takes fp16 only at power-of-two lengths
        spec = torch.fft.rfft(x.float().contiguous(), dim=-1)
        n_kept = min(n_in, n_out)
        spec = spec[..., : n_kept // 2 + 1]
        if n_kept % 2 == 0 and n_in != n_out:
            # Nyquist bin of the shorter length: +/- pair joined (down) or split (up)
            nyquist_gain = 2.0 if n_out < n_in else 0.5
            spec = torch.cat([spec[..., :-1], spec[..., -1:] * nyquist_gain], dim=-1)
        spec = nn.functional.pad(spec, (0, n_out // 2 + 1 - spec.shape[-1]))
        return torch.fft.irfft(spec, n=n_out, dim=-1) * (n_out / n_in)


def real_channels(x: torch.Tensor) -> torch.Tensor:
    """``(B, C)`` mask of the channels of ``x`` ``(B, C, T)`` that are not padding.

    A channel that is zero over the window is padding (``channel_order:
    per_recording`` zero-pads a batch to its widest recording), unless every
    channel of its sample is: a sample holds at least one real channel, here a
    flat one (e.g. a dead contact a ``TriggerChannelIeeg`` task reads alone).
    """
    real = x.abs().amax(dim=-1) > 0
    return real | ~real.any(dim=1, keepdim=True)


@contextlib.contextmanager
def full_fp32(device_type: str) -> tp.Iterator[None]:
    """IEEE fp32 within the block: no autocast, and no TF32 in cuDNN (its default on
    Ampere and newer) nor in matmuls."""
    backends: tp.Any = torch.backends  # fp32_precision is untyped in torch's stubs
    flags: tuple[tp.Any, ...] = (backends.cudnn, backends.cuda.matmul)
    attr, ieee = "allow_tf32", tp.cast(str | bool, False)
    if hasattr(getattr(backends.cudnn, "conv", None), "fp32_precision"):  # newer torch
        flags = (backends.cudnn.conv, backends.cudnn.rnn, backends.cuda.matmul)
        attr, ieee = "fp32_precision", "ieee"
    saved = [getattr(flag, attr) for flag in flags]
    try:
        for flag in flags:
            setattr(flag, attr, ieee)
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        for flag, value in zip(flags, saved):
            setattr(flag, attr, value)


def require(package: str, extra: str = "models") -> None:
    """Raise an ImportError naming the extra that installs *package*, if it is missing."""
    if importlib.util.find_spec(package) is None:
        raise ImportError(
            f"{package} is not installed: pip install 'neuraltrain[{extra}]'"
        )


def weights_cache(model: str) -> Path:
    """Default folder of *model*'s downloaded weights: ``~/.cache/neuraltrain/<model>``."""
    legacy = Path.home() / ".cache" / "brainai" / model
    # weights an earlier internal install downloaded there are not fetched again
    return legacy if legacy.is_dir() else Path.home() / ".cache" / "neuraltrain" / model
