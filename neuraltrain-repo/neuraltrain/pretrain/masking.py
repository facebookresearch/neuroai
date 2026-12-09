# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Masking strategies for joint modeling.

The :class:`MaskingStrategy` is the central object of ``neuraltrain.pretrain``: it
decides, for every modality, which token *positions* are hidden from the model and must
therefore be reconstructed. What the model *learns* is entirely determined by which
strategy is used:

* :class:`ModalityMask` masks every token of the selected modality. This covers
  brain encoding (mask the neuro modality, e.g. TRIBE) and brain decoding (mask
  a stimulus modality) with one strategy.
* :class:`RandomMask` masks a random fraction of every modality (self-supervised
  joint pretraining), exactly per example with ``exact_ratio``.
* :class:`SpatialBlockMask` masks random tokens together with their nearest
  channels (e.g. co-located MEG sensors) and optionally neighboring time patches.
* :class:`DimensionMask` masks entire slices along one named position dim (e.g.
  whole time-steps or spatial channels).
* :class:`ForecastingMask` masks the suffix of a position dim past a random
  cutoff (predict the continuation from the prefix).
* :class:`CombinedMask` composes several strategies by unioning their masks.
* :class:`MultiMask` samples one of several strategies per call (weighted,
  uniform by default).

Because masks are sampled from the token :class:`~neuraltrain.pretrain.named.NamedTensor`,
strategies have access to the dimension *names* (e.g. ``time``, ``space``, ``frequency``)
and can mask along specific dims.
"""

import dataclasses
import typing as tp

import pydantic
import torch
from exca import helpers

from .named import BATCH, NamedTensor


@dataclasses.dataclass(frozen=True)
class MaskingPlan:
    """Reconstruction masks and optional tokens retained as model inputs."""

    masks: dict[str, NamedTensor]
    keep: dict[str, NamedTensor] | None = None


class MaskingStrategy(helpers.DiscriminatedModel, discriminator_key="name"):
    """Base class for masking strategies.

    Subclasses implement :meth:`sample_masks`, returning one boolean mask per
    modality as a :class:`NamedTensor` over the modality's position dims
    ``(batch, *extra, time)``, where ``True`` marks a position that is hidden
    from the model and used as a reconstruction target.
    """

    modality: str | None = None

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        """Return per-modality boolean masks over ``(batch, *extra, time)``.

        Parameters
        ----------
        tokens : dict[str, NamedTensor]
            Token or patch tensors ``(batch, hidden, *extra, time)`` per modality;
            used to read the batch size and (named) position dims.
        generator : torch.Generator, optional
            Optional RNG for reproducible stochastic masking.
        """
        raise NotImplementedError

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _position_spec(nt: NamedTensor) -> tuple[tuple[str, ...], tuple[int, ...]]:
        dims = (BATCH, *nt.positions)
        shape = tuple(nt.size(d) for d in dims)
        return dims, shape

    @staticmethod
    def _position_template(nt: NamedTensor) -> torch.Tensor:
        """Return a tensor carrying only batch and token-position dimensions."""
        hidden_axis = nt.tensor.ndim - 1
        aligned = nt.align_to(BATCH, *nt.positions, "hidden").tensor
        return aligned.select(hidden_axis, 0)

    def _full(self, value: bool, nt: NamedTensor) -> NamedTensor:
        dims, _ = self._position_spec(nt)
        tensor = torch.full_like(self._position_template(nt), value, dtype=torch.bool)
        return NamedTensor(tensor, dims)

    def _bernoulli(
        self,
        ratio: float | torch.Tensor,
        nt: NamedTensor,
        generator: torch.Generator | None,
    ) -> NamedTensor:
        """``ratio`` is a scalar or one value per batch element."""
        dims, _ = self._position_spec(nt)
        template = self._position_template(nt)
        if generator is None:
            probs = torch.rand_like(template, dtype=torch.float32)
        else:
            probs = torch.empty_like(template, dtype=torch.float32).uniform_(
                generator=generator
            )
        if isinstance(ratio, torch.Tensor):
            ratio = ratio.reshape(-1, *[1] * (probs.ndim - 1))
        return NamedTensor(probs < ratio, dims)

    def _check_modality(self, tokens: dict[str, NamedTensor]) -> None:
        if self.modality is not None and self.modality not in tokens:
            raise KeyError(
                f"modality={self.modality!r} is not one of the present modalities "
                f"{sorted(tokens)}"
            )

    def _affects(self, modality: str) -> bool:
        return self.modality is None or modality == self.modality

    def apply(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        """Sample masks, then drop invalid (padded) positions from the targets.

        ``valid`` holds one boolean :class:`NamedTensor` per modality over the same
        position dims (``True`` = real token). Padded positions are never selected
        as reconstruction targets, so the effective mask ratio applies to real
        signal only and structured strategies (e.g. :class:`DimensionMask`) never
        spend their budget on padding.
        """
        masks = self.sample_masks(tokens, generator)
        return {
            modality: NamedTensor(
                mask.tensor & valid[modality].align_to(*mask.dims).tensor,
                mask.dims,
            )
            for modality, mask in masks.items()
        }

    def apply_plan(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> MaskingPlan:
        return MaskingPlan(self.apply(tokens, valid, generator))


class ModalityMask(MaskingStrategy):
    """Mask every token of the selected modality."""

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        return {
            modality: self._full(self._affects(modality), nt)
            for modality, nt in tokens.items()
        }


class RandomMask(MaskingStrategy):
    """Randomly mask a fraction of every modality's tokens.

    Parameters
    ----------
    mask_ratio : float
        Fraction of positions to mask in every modality.
    exact_ratio : bool
        Mask exactly ``round(mask_ratio * n_real)`` random real tokens of every
        example, instead of each position with probability ``mask_ratio``.
    """

    mask_ratio: float = 0.5
    exact_ratio: bool = False

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        if self.exact_ratio:
            # without validity information, every position counts as real
            valid = {modality: self._full(True, nt) for modality, nt in tokens.items()}
            return self.apply(tokens, valid, generator)
        self._check_modality(tokens)
        return {
            modality: (
                self._bernoulli(self.mask_ratio, nt, generator)
                if self._affects(modality)
                else self._full(False, nt)
            )
            for modality, nt in tokens.items()
        }

    def apply(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        if not self.exact_ratio:
            return super().apply(tokens, valid, generator)
        self._check_modality(tokens)
        masks = {}
        for modality, nt in tokens.items():
            dims, _ = self._position_spec(nt)
            real = valid[modality].align_to(*dims).tensor
            if not self._affects(modality):
                masks[modality] = NamedTensor(torch.zeros_like(real), dims)
                continue
            scores = torch.rand(real.shape, device=real.device, generator=generator)
            # padded positions rank last, so the first ``n_masked`` are real tokens
            flat = scores.flatten(1).masked_fill(~real.flatten(1), 2.0)
            ranks = flat.argsort(dim=1).argsort(dim=1)
            n_masked = (real.flatten(1).sum(dim=1) * self.mask_ratio).round()
            mask = (ranks < n_masked[:, None]).reshape(real.shape)
            masks[modality] = NamedTensor(mask, dims)
        return masks


class SpatialBlockMask(MaskingStrategy):
    """Random masking that hides spatio-temporal blocks around seed tokens.

    Seed tokens are drawn at random, as in :class:`RandomMask`; a seed at channel
    ``c`` and time patch ``t`` masks a block of channels around ``c`` (the
    ``n_neighbors`` valid channels nearest to ``c``, or all valid channels within
    ``radius`` of it) over the ``time_extent`` patches centered on ``t``. Distances
    come from the leading ``n_spatial_dims`` columns of ``dim_name``'s positions,
    so co-located sensors (e.g. a Neuromag triplet) are masked together and cannot
    be reconstructed from one another.

    The seed probability is set per example so that, in expectation, exactly
    ``mask_ratio`` of its valid tokens are masked, accounting for overlapping
    blocks and for blocks truncated at the window edges. Modalities without
    ``dim_name`` positions fall back to :class:`RandomMask` with ``mask_ratio``.

    Parameters
    ----------
    mask_ratio : float
        Expected fraction of valid positions to mask.
    n_neighbors : int
        Number of nearest other channels masked along with each seed.
    radius : float or None
        If set, blocks hold every valid channel within this distance of the seed
        (in position units) and ``n_neighbors`` is ignored.
    time_extent : int
        Number of ``time_dim`` positions covered by each block.
    dim_name : str
        Name of the channel position dim.
    time_dim : str
        Name of the time position dim, ignored if absent.
    n_spatial_dims : int
        Number of leading position columns used as coordinates.
    """

    mask_ratio: float = 0.5
    n_neighbors: int = 2
    radius: float | None = None
    time_extent: int = pydantic.Field(default=1, ge=1)
    dim_name: str = "space"
    time_dim: str = "time"
    n_spatial_dims: int = 3

    def _block_mask(
        self, nt: NamedTensor, generator: torch.Generator | None
    ) -> NamedTensor:
        from neuralset.extractors import ChannelPositions

        dims, _ = self._position_spec(nt)
        positions = nt.dim_positions[self.dim_name].to(nt.tensor.device, torch.float32)
        invalid = (positions == ChannelPositions.INVALID_VALUE).all(dim=-1)
        coordinates = positions[..., : self.n_spatial_dims]
        distances = torch.cdist(coordinates, coordinates)
        distances = distances.masked_fill(invalid[:, None, :], float("inf"))
        if self.radius is None:
            n_neighbors = min(self.n_neighbors, coordinates.shape[1] - 1)
            distances.diagonal(dim1=1, dim2=2).fill_(-1.0)  # each channel seeds itself
            neighbors = distances.topk(n_neighbors + 1, dim=-1, largest=False).indices
            blocks = torch.zeros_like(distances, dtype=torch.bool)
            blocks.scatter_(-1, neighbors, True)  # blocks[b, seed, channel]
        else:
            blocks = distances <= self.radius
        valid = ~invalid
        blocks &= valid[:, :, None]

        others = tuple(d for d in dims if d not in (BATCH, self.dim_name))
        time_axis = 2 + others.index(self.time_dim) if self.time_dim in others else None
        before, after = (self.time_extent - 1) // 2, self.time_extent // 2
        # number of seeds whose block covers each token: channel term x time term
        reach = blocks.sum(dim=1).float()  # (batch, channel)
        sizes = nt.sizes
        spans = torch.ones([sizes[d] for d in others], device=reach.device)
        if time_axis is not None:
            n_times = sizes[self.time_dim]
            times = torch.arange(n_times, device=reach.device)
            first = (times - after).clamp(min=0)
            last = (times + before).clamp(max=n_times - 1)
            shape = [1] * len(others)
            shape[time_axis - 2] = n_times
            spans = spans * (last - first + 1).float().reshape(shape)
        exponents = reach.reshape(*reach.shape, *[1] * len(others)) * spans
        seed_ratio = self._seed_ratio(exponents, valid)

        seeds = self._bernoulli(seed_ratio, nt, generator)
        seeds_tensor = seeds.align_to(BATCH, self.dim_name, *others).tensor
        if time_axis is not None:
            seeds_tensor = self._extend(seeds_tensor, time_axis, before, after)
        covered = torch.einsum("bc...,bcd->bd...", seeds_tensor.float(), blocks.float())
        mask = NamedTensor(covered > 0, (BATCH, self.dim_name, *others))
        return NamedTensor(mask.align_to(*dims).tensor.contiguous(), dims)

    def _seed_ratio(self, exponents: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Per-example seed probability ``p`` solving ``mean((1 - p) ** exponents)
        == 1 - mask_ratio`` over valid tokens, by bisection."""
        weights = valid.reshape(*valid.shape, *[1] * (exponents.ndim - 2))
        weights = weights.expand_as(exponents).float()
        total = weights.flatten(1).sum(dim=1).clamp(min=1)
        low = torch.zeros(exponents.shape[0], device=exponents.device)
        high = torch.ones_like(low)
        for _ in range(40):
            ratio = (low + high) / 2
            keep = (1 - ratio).reshape(-1, *[1] * (exponents.ndim - 1)) ** exponents
            too_few = (keep * weights).flatten(1).sum(dim=1) / total > 1 - self.mask_ratio
            low = torch.where(too_few, ratio, low)
            high = torch.where(too_few, high, ratio)
        return high

    @staticmethod
    def _extend(seeds: torch.Tensor, axis: int, before: int, after: int) -> torch.Tensor:
        """Spread each seed at ``t`` over ``[t - before, t + after]`` along ``axis``."""
        seeds = seeds.movedim(axis, -1)
        length = seeds.shape[-1]
        extended = seeds.clone()
        for shift in range(-min(before, length - 1), min(after, length - 1) + 1):
            if shift > 0:
                extended[..., shift:] |= seeds[..., : length - shift]
            elif shift < 0:
                extended[..., : length + shift] |= seeds[..., -shift:]
        return extended.movedim(-1, axis)

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        masks: dict[str, NamedTensor] = {}
        for modality, nt in tokens.items():
            if not self._affects(modality):
                masks[modality] = self._full(False, nt)
            elif self.dim_name in nt.dim_positions:
                masks[modality] = self._block_mask(nt, generator)
            else:
                masks[modality] = self._bernoulli(self.mask_ratio, nt, generator)
        return masks


class DimensionMask(MaskingStrategy):
    """Mask entire slices along one named position dim (e.g. ``time``, ``space``).

    A random fraction of indices along ``dim`` is sampled (independently per
    batch element) and every position sharing one of those indices is masked.
    This yields structured masking along a single axis -- e.g. hiding whole
    time-steps (``dim="time"``) or whole spatial channels (``dim="space"``) --
    as opposed to :class:`RandomMask` which masks individual positions at random.

    Modalities that do not have ``dim_name`` among their position dims are left
    unmasked.

    Parameters
    ----------
    dim_name : str
        Name of the position dim to mask along (e.g. ``time``, ``space``,
        ``frequency``).
    mask_ratio : float
        Fraction of indices along ``dim`` to mask.
    """

    dim_name: str
    mask_ratio: float = 0.5

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        masks: dict[str, NamedTensor] = {}
        for modality, nt in tokens.items():
            if not self._affects(modality):
                masks[modality] = self._full(False, nt)
                continue
            if not nt.has(self.dim_name):
                masks[modality] = self._full(False, nt)
                continue
            dims, shape = self._position_spec(nt)
            # Sample per (batch, dim) then broadcast over the other position dims.
            reduced = [1] * len(shape)
            reduced[0] = shape[0]
            reduced[dims.index(self.dim_name)] = shape[dims.index(self.dim_name)]
            probs = torch.rand(reduced, device=nt.tensor.device, generator=generator)
            mask = (probs < self.mask_ratio).expand(shape).contiguous()
            masks[modality] = NamedTensor(mask, dims)
        return masks


class ForecastingMask(MaskingStrategy):
    """Mask the suffix of a position dim past a random cutoff.

    For every batch element a cutoff is drawn uniformly along ``dim`` and all
    positions at or after it are masked, so the model reconstructs the
    continuation of a sequence from its prefix (next-token / suffix prediction).

    Modalities that do not have ``dim_name`` among their position dims are left
    unmasked.

    Parameters
    ----------
    dim_name : str
        Name of the position dim to forecast over (default ``time``).
    """

    dim_name: str = "time"

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        masks: dict[str, NamedTensor] = {}
        for modality, nt in tokens.items():
            if not self._affects(modality):
                masks[modality] = self._full(False, nt)
                continue
            if not nt.has(self.dim_name):
                masks[modality] = self._full(False, nt)
                continue
            dims, shape = self._position_spec(nt)
            device = nt.tensor.device
            axis = dims.index(self.dim_name)
            length = shape[axis]
            # Random cutoff per batch element in [1, length - 1]; mask idx >= cutoff.
            cutoff = torch.randint(
                1, max(length, 2), (shape[0],), device=device, generator=generator
            )
            idx = torch.arange(length, device=device)
            base = idx[None, :] >= cutoff[:, None]
            view = [1] * len(shape)
            view[0] = shape[0]
            view[axis] = length
            mask = base.reshape(view).expand(shape).contiguous()
            masks[modality] = NamedTensor(mask, dims)
        return masks


class CombinedMask(MaskingStrategy):
    """Compose several strategies by unioning their per-modality masks.

    Every sub-strategy is sampled and the resulting boolean masks are combined
    with a logical OR, so a position is masked if *any* strategy masks it.

    Parameters
    ----------
    masks : list[MaskingStrategy]
        Strategies whose masks are unioned together.
    """

    masks: list[MaskingStrategy]

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        return self._union(
            tokens, (s.sample_masks(tokens, generator) for s in self.masks)
        )

    def apply(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        return self._union(
            tokens, (s.apply(tokens, valid, generator) for s in self.masks)
        )

    def _union(
        self,
        tokens: dict[str, NamedTensor],
        sampled: tp.Iterable[dict[str, NamedTensor]],
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        if not self.masks:
            raise ValueError("CombinedMask requires at least one sub-strategy")
        combined: dict[str, NamedTensor] = {}
        for masks in sampled:
            for modality, nt in masks.items():
                if modality not in combined:
                    combined[modality] = nt
                else:
                    prev = combined[modality]
                    aligned = nt.align_to(*prev.dims).tensor
                    combined[modality] = NamedTensor(prev.tensor | aligned, prev.dims)
        return {
            modality: (
                mask if self._affects(modality) else self._full(False, tokens[modality])
            )
            for modality, mask in combined.items()
        }


class SubsampledMask(MaskingStrategy):
    """Use one mask for reconstruction and another for token removal."""

    mask: MaskingStrategy
    subsampling: MaskingStrategy

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        return self.mask.sample_masks(tokens, generator)

    def apply_plan(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> MaskingPlan:
        masks = self.mask.apply(tokens, valid, generator)
        dropped = self.subsampling.apply(tokens, valid, generator)
        keep = {
            modality: NamedTensor(~dropped[modality].tensor | target.tensor, target.dims)
            for modality, target in masks.items()
        }
        return MaskingPlan(masks, keep)


class MultiMask(MaskingStrategy):
    """Sample one of several strategies per call, with optional weights.

    On every :meth:`sample_masks` call a single sub-strategy is drawn (weighted,
    uniform by default) and used to produce the masks. Over many steps this
    trains the model under a mixture of objectives while retaining only one
    encoder graph per training step.

    Parameters
    ----------
    masks : list[MaskingStrategy]
        Candidate strategies to sample from.
    weights : list[float] | None
        Sampling weights (need not be normalized). Defaults to uniform.
    """

    masks: list[MaskingStrategy]
    weights: list[float] | None = None

    def _sample(self, generator: torch.Generator | None) -> MaskingStrategy:
        if not self.masks:
            raise ValueError("MultiMask requires at least one sub-strategy")
        weights = self.weights if self.weights is not None else [1.0] * len(self.masks)
        if len(weights) != len(self.masks):
            raise ValueError(
                f"weights ({len(weights)}) must match number of masks ({len(self.masks)})"
            )
        probs = torch.tensor(weights, dtype=torch.float)
        index = int(torch.multinomial(probs, 1, generator=generator).item())
        return self.masks[index]

    def sample_masks(
        self,
        tokens: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> dict[str, NamedTensor]:
        self._check_modality(tokens)
        sampled = self._sample(generator).sample_masks(tokens, generator)
        return {
            modality: (
                mask if self._affects(modality) else self._full(False, tokens[modality])
            )
            for modality, mask in sampled.items()
        }

    def apply_plan(
        self,
        tokens: dict[str, NamedTensor],
        valid: dict[str, NamedTensor],
        generator: torch.Generator | None = None,
    ) -> MaskingPlan:
        self._check_modality(tokens)
        return self._sample(generator).apply_plan(tokens, valid, generator)
