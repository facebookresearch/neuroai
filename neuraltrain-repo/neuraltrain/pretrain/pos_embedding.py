# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Configurable positional embeddings for patch-position dimensions."""

import math
import typing as tp

import torch
from exca import helpers
from torch import nn

from . import named


class _PositionalEmbeddingModule(nn.Module):
    """Runtime module that adds embeddings along one named patch-position dim."""

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        raise NotImplementedError


class _AbsoluteEmbeddingModule(_PositionalEmbeddingModule):
    """Learned positional embedding table for one token width."""

    def __init__(self, max_seq_len: int, hidden: int) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.hidden = hidden
        self.embedding = nn.Parameter(torch.randn(max_seq_len, hidden) * 0.02)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        axis = tokens.axis(dim_name)
        hidden_axis = tokens.axis(named.HIDDEN)
        length = tokens.size(dim_name)
        hidden = tokens.size(named.HIDDEN)
        if hidden != self.hidden:
            raise ValueError(
                f"AbsoluteEmbeddings was built for hidden={self.hidden}, got {hidden}"
            )
        if length > self.max_seq_len:
            raise ValueError(
                f"position dim {dim_name!r} has length {length}, larger than "
                f"max_seq_len={self.max_seq_len}"
            )
        pe = self.embedding[:length].to(tokens.tensor.dtype)
        shape = [1] * tokens.tensor.ndim
        shape[axis] = length
        shape[hidden_axis] = hidden
        return tokens.like(tokens.tensor + pe.view(shape))


class _FixedSinusoidalEmbeddingModule(_PositionalEmbeddingModule):
    """Fixed sinusoidal embeddings along one scalar coordinate axis."""

    omega: torch.Tensor

    def __init__(
        self,
        hidden: int,
        max_seq_len: int | None,
        base: float,
        error_name: str,
    ) -> None:
        super().__init__()
        if hidden % 2 != 0:
            raise ValueError(f"{error_name} requires an even hidden size, got {hidden}")
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        self.hidden = hidden
        self.max_seq_len = max_seq_len
        self.base = base
        self.error_name = error_name
        omega = torch.arange(hidden // 2, dtype=torch.float32)
        omega = 1.0 / (base ** (omega / (hidden / 2.0)))
        self.register_buffer("omega", omega)

    def coordinates(self, length: int, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def embedding(self, coordinates: torch.Tensor) -> torch.Tensor:
        angles = coordinates[:, None] * self.omega[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    def _check_length(self, length: int, dim_name: str) -> None:
        if self.max_seq_len is not None and length > self.max_seq_len:
            raise ValueError(
                f"position dim {dim_name!r} has length {length}, larger than "
                f"max_seq_len={self.max_seq_len}"
            )

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        axis = tokens.axis(dim_name)
        hidden_axis = tokens.axis(named.HIDDEN)
        length = tokens.size(dim_name)
        hidden = tokens.size(named.HIDDEN)
        if hidden != self.hidden:
            raise ValueError(
                f"{self.error_name} was built for hidden={self.hidden}, got {hidden}"
            )
        self._check_length(length, dim_name)
        pe = self.embedding(self.coordinates(length, tokens.tensor.device)).to(
            tokens.tensor.dtype
        )
        shape = [1] * tokens.tensor.ndim
        shape[axis] = length
        shape[hidden_axis] = hidden
        return tokens.like(tokens.tensor + pe.view(shape))


class _SinusoidalEmbeddingModule(_FixedSinusoidalEmbeddingModule):
    """Fixed 1D sinusoidal positional embeddings."""

    def __init__(self, max_seq_len: int, hidden: int, base: float) -> None:
        super().__init__(
            hidden=hidden,
            max_seq_len=max_seq_len,
            base=base,
            error_name="SinusoidalEmbeddings",
        )

    def coordinates(self, length: int, device: torch.device) -> torch.Tensor:
        return torch.arange(length, device=device, dtype=torch.float32)


class _TimeInSecondsEmbeddingModule(_FixedSinusoidalEmbeddingModule):
    """Fixed sinusoidal embeddings evaluated at real-valued seconds."""

    def __init__(
        self,
        hidden: int,
        frequency: float,
        start_seconds: float,
        max_seq_len: int | None,
        base: float,
        max_frequency: float,
        token_offset: float = 0.0,
    ) -> None:
        super().__init__(
            hidden=hidden,
            max_seq_len=max_seq_len,
            base=base,
            error_name="TimeInSeconds",
        )
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
        self.frequency = frequency
        self.start_seconds = start_seconds
        # from k / rate to the token's time (the per-sample path holds it already)
        self.token_offset = token_offset
        self.get_buffer("omega").mul_(2 * math.pi * max_frequency)

    def coordinates(self, length: int, device: torch.device) -> torch.Tensor:
        return (
            torch.arange(length, device=device, dtype=torch.float32) / self.frequency
            + self.start_seconds
            + self.token_offset
        )

    def grid_seconds(self, tokens: named.NamedTensor, dim_name: str) -> torch.Tensor:
        """Window-relative seconds of the original grid, retaining sampled patch indices."""
        length = tokens.size(dim_name)
        self._check_length(length, dim_name)
        device = tokens.tensor.device
        steps = tokens.dim_indices.get(dim_name)
        if steps is None:
            steps = torch.arange(length, device=device, dtype=torch.float32)
        seconds = steps.to(device=device, dtype=torch.float32) / self.frequency
        return (seconds + self.token_offset).expand(tokens.size(named.BATCH), -1)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        positions = tokens.dim_positions.get(dim_name)
        if positions is None:
            return super().add(tokens, dim_name)
        # per-sample times, seconds first, e.g. SampleTimes' (batch, length, 2)
        batch, length = tokens.size(named.BATCH), tokens.size(dim_name)
        hidden = tokens.size(named.HIDDEN)
        if positions.ndim != 3 or positions.shape[:2] != (batch, length):
            raise ValueError(
                f"TimeInSeconds positions for {dim_name!r} have shape "
                f"{tuple(positions.shape)}, expected ({batch}, {length}, columns)"
            )
        if hidden != self.hidden:
            raise ValueError(
                f"TimeInSeconds was built for hidden={self.hidden}, got {hidden}"
            )
        seconds = positions[..., 0].to(device=tokens.tensor.device, dtype=torch.float32)
        pe = self.embedding((seconds + self.start_seconds).reshape(-1))
        others = tokens.dims_except(named.BATCH, dim_name, named.HIDDEN)
        aligned = tokens.align_to(named.BATCH, dim_name, *others, named.HIDDEN)
        shape = (batch, length, *([1] * len(others)), hidden)
        out = aligned.like(aligned.tensor + pe.to(aligned.tensor.dtype).reshape(shape))
        return out.align_to(*tokens.dims)


class _ChannelPositionEmbeddingModule(_PositionalEmbeddingModule):
    """Parameter-free Fourier embeddings of per-example channel coordinates; with
    ``unknown_position``, a learned one where a channel's coordinates are all 0."""

    frequencies: torch.Tensor

    def __init__(
        self,
        hidden: int,
        n_spatial_dims: int,
        coordinate_scale: float,
        min_frequency: float,
        max_frequency: float,
        unknown_position: bool = False,
    ) -> None:
        super().__init__()
        self.unknown: torch.nn.Parameter | None = None
        if unknown_position:
            self.unknown = torch.nn.Parameter(torch.randn(hidden) * 0.02)
        self.hidden = hidden
        self.n_spatial_dims = n_spatial_dims
        self.coordinate_scale = coordinate_scale
        n_frequencies = math.ceil(hidden / (2 * n_spatial_dims))
        frequencies = torch.logspace(
            math.log10(min_frequency),
            math.log10(max_frequency),
            n_frequencies,
        )
        self.register_buffer("frequencies", frequencies)

    def add(
        self,
        tokens: named.NamedTensor,
        dim_name: str,
    ) -> named.NamedTensor:
        channel_positions = tokens.dim_positions.get(dim_name)
        if channel_positions is None:
            raise ValueError(
                f"ChannelPositionEmbeddings requires positions for {dim_name!r}"
            )
        if channel_positions.ndim != 3:
            raise ValueError(
                "channel_positions must have shape (batch, channels, coordinates), "
                f"got {tuple(channel_positions.shape)}"
            )
        batch, channels, n_dims = channel_positions.shape
        if n_dims != self.n_spatial_dims:
            raise ValueError(
                f"ChannelPositionEmbeddings expected {self.n_spatial_dims} coordinates, "
                f"got {n_dims}"
            )
        if tokens.size(named.BATCH) != batch or tokens.size(dim_name) != channels:
            raise ValueError(
                "channel_positions shape does not match token batch/space axes: "
                f"{tuple(channel_positions.shape)} vs {tokens.sizes}"
            )

        from neuralset.extractors import ChannelPositions

        coordinates = channel_positions.to(
            device=tokens.tensor.device, dtype=torch.float32
        )
        invalid = (coordinates == ChannelPositions.INVALID_VALUE).all(dim=-1)
        angles = (
            2
            * math.pi
            * self.coordinate_scale
            * coordinates.unsqueeze(-1)
            * self.frequencies
        )
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(2)
        if embedding.shape[-1] < self.hidden:
            embedding = torch.nn.functional.pad(
                embedding, (0, self.hidden - embedding.shape[-1])
            )
        embedding = embedding[..., : self.hidden]
        embedding = embedding.masked_fill(invalid.unsqueeze(-1), 0.0)
        if self.unknown is not None:  # zeros: a position known to be unknown
            unknown = (coordinates == 0).all(dim=-1).unsqueeze(-1)
            embedding = torch.where(unknown, self.unknown.to(embedding.dtype), embedding)
        embedding = embedding.to(tokens.tensor.dtype)

        original_dims = tokens.dims
        other_dims = tokens.dims_except(named.BATCH, dim_name, named.HIDDEN)
        aligned = tokens.align_to(named.BATCH, dim_name, *other_dims, named.HIDDEN)
        shape = (batch, channels, *([1] * len(other_dims)), self.hidden)
        out = aligned.like(aligned.tensor + embedding.reshape(shape))
        return out.align_to(*original_dims)


class PositionalEmbedder(helpers.DiscriminatedModel, discriminator_key="name"):
    """Config for adding positional embeddings along one patch dimension."""

    max_seq_len: int = 4096

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        raise NotImplementedError


class AbsoluteEmbeddings(PositionalEmbedder):
    """Learned absolute positional embeddings."""

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        return _AbsoluteEmbeddingModule(max_seq_len=self.max_seq_len, hidden=hidden)


class SinusoidalEmbeddings(PositionalEmbedder):
    """Fixed sinusoidal positional embeddings."""

    base: float = 10000.0

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        return _SinusoidalEmbeddingModule(
            max_seq_len=self.max_seq_len, hidden=hidden, base=self.base
        )


class ChannelPositionEmbeddings(PositionalEmbedder):
    """Fixed Fourier embeddings of 3D channel positions in head coordinates.

    Padding channels (all ``ChannelPositions.INVALID_VALUE``) get none.
    ``unknown_position=True`` gives a channel whose coordinates are all 0 (a position
    known to be unknown, e.g. ``ChannelPositions(unknown_recordings=True)``) one learned
    embedding instead of the Fourier one of the origin.
    """

    n_spatial_dims: int = 3
    coordinate_scale: float = 10.0
    min_frequency: float = 1.0
    max_frequency: float = 32.0
    unknown_position: bool = False

    def model_post_init(self, __context: object) -> None:
        super().model_post_init(__context)
        if self.n_spatial_dims <= 0:
            raise ValueError("n_spatial_dims must be positive")
        if self.coordinate_scale <= 0:
            raise ValueError("coordinate_scale must be positive")
        if not 0 < self.min_frequency <= self.max_frequency:
            raise ValueError(
                "frequencies must satisfy 0 < min_frequency <= max_frequency"
            )

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _PositionalEmbeddingModule:
        del token_frequency, source_frequency
        return _ChannelPositionEmbeddingModule(
            hidden=hidden,
            n_spatial_dims=self.n_spatial_dims,
            coordinate_scale=self.coordinate_scale,
            min_frequency=self.min_frequency,
            max_frequency=self.max_frequency,
            unknown_position=self.unknown_position,
        )


class TimeInSeconds(PositionalEmbedder):
    """Fixed sinusoidal positional embeddings keyed by real time in seconds.

    The tokenizer infers the token rate in Hz from the feature stream's
    :class:`FeatureSpec` and the patchifier, and samples sit at their bin centers.
    When the patchifier has a ``position_extractor`` giving each sample's time
    (e.g. :class:`~neuralset.extractors.SampleTimes`), every token sits at its
    own time instead, so one tokenizer can mix recordings sampled at different
    rates. Two modalities configured with the same ``start_seconds``, ``base`` and
    ``max_frequency`` receive identical embeddings for tokens that occur at the same
    real-valued second, even if their token frequencies differ.

    ``token_time`` sets which second token ``k`` occurs at: ``"start"``, its first
    sample's (``k / rate + 1 / (2 * source_frequency)``); ``"center"``, the mean time
    of its samples (``(k + 0.5) / rate``), which is where the per-sample path puts it
    too, so that tokens of different patch lengths covering the same span share a
    time.

    Frequencies are geometrically spaced from ``max_frequency`` (Hz) down to about
    ``max_frequency / base``. The default fastest frequency is 1 rad/s
    (``1 / (2π)`` ≈ 0.159 Hz).
    """

    start_seconds: float = 0.0
    base: float = 10000.0
    max_frequency: float = 1 / (2 * math.pi)
    token_time: tp.Literal["start", "center"] = "start"

    def model_post_init(self, __context: object) -> None:
        super().model_post_init(__context)
        if self.base < 1:
            raise ValueError(
                f"base must be at least 1 so max_frequency is the fastest, got {self.base}"
            )
        if self.max_frequency <= 0:
            raise ValueError(f"max_frequency must be positive, got {self.max_frequency}")

    def build(
        self,
        hidden: int,
        token_frequency: float | None = None,
        source_frequency: float | None = None,
    ) -> _TimeInSecondsEmbeddingModule:
        if token_frequency is None or source_frequency is None:
            raise ValueError(
                "TimeInSeconds requires the token and source frequencies inferred by "
                "the tokenizer"
            )
        token_offset = 0.5 / source_frequency
        if self.token_time == "center":
            token_offset = 0.5 / token_frequency
        return _TimeInSecondsEmbeddingModule(
            hidden=hidden,
            frequency=token_frequency,
            start_seconds=self.start_seconds,
            max_seq_len=self.max_seq_len,
            base=self.base,
            max_frequency=self.max_frequency,
            token_offset=token_offset,
        )
