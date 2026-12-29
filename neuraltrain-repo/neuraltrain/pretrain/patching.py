# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Patchifier configs and tensor patchification helpers."""

import typing as tp

import pydantic
import torch
from exca import helpers

import neuralset as ns

from . import pos_embedding
from .named import BATCH, HIDDEN, NamedTensor


class Patchifier(helpers.DiscriminatedModel, discriminator_key="name"):
    """Base config for patchifying one non-batch tensor dimension.

    Every implementation provides its patch table shape and runtime selection.
    Patch width must be fixed because the tokenizer flattens each patch before a
    shared :class:`torch.nn.Linear` projection.

    ``num_sampled_patches`` random valid patches are kept per example when
    :meth:`select_patches` subsamples (``subsample``: the pretraining objective,
    in training and validation), drawn with a fixed seed outside training so that
    validation is reproducible; None keeps every patch. A patch is invalid when all
    its members' positions are ``ChannelPositions.INVALID_VALUE`` or when
    :meth:`valid_patches` rejects it; an example short of valid patches keeps them
    all, padded with invalid ones.
    """

    dim: int
    position_extractor: ns.BaseExtractor | None = None
    pos_embed: pos_embedding.PositionalEmbedder | None = pydantic.Field(
        default_factory=pos_embedding.AbsoluteEmbeddings
    )
    num_sampled_patches: int | None = pydantic.Field(default=None, gt=0)

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        index_embeddings = (
            pos_embedding.AbsoluteEmbeddings,
            pos_embedding.SinusoidalEmbeddings,
        )
        if self.num_sampled_patches is not None and isinstance(
            self.pos_embed, index_embeddings
        ):
            raise ValueError(
                f"{type(self.pos_embed).__name__} embeds token slots, not the sampled "
                "patches: use a position embedding (e.g. ChannelPositionEmbeddings) "
                "or pos_embed=None with num_sampled_patches"
            )

    def sampled_patch_count(self) -> int | None:
        """Return the patches kept per subsampled example (None: every patch)."""
        return self.num_sampled_patches

    def layout(self) -> str | None:
        """Settings that change the tokens but no weight, which the repr of an encoder
        must name (None: none)."""
        return None

    def default_positions(self, dim_size: int) -> torch.Tensor | None:
        """Return ``(dim_size, coordinates)`` positions for inputs without any."""
        del dim_size
        return None

    def patch_shape(self, dim_size: int) -> tuple[int, int]:
        """Return the build-time patch table shape, before sampling."""
        indices = self.patch_indices(dim_size)
        if indices.ndim != 2:
            raise ValueError(
                f"{type(self).__name__} must override patch_shape because its "
                "position-independent indices are not 2D"
            )
        return int(indices.shape[0]), int(indices.shape[1])

    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """Return shared ``(patches, members)`` or batched patch indices."""
        raise NotImplementedError

    def valid_patches(
        self, data: NamedTensor, indices: torch.Tensor
    ) -> torch.Tensor | None:
        """Return the ``(batch, patches)`` validity of the ``indices`` patches of
        ``data`` (patchified dimension last) beyond positions; None: all valid."""
        del data, indices
        return None

    def resolve_axis(self, ndim: int) -> int:
        """Resolve ``dim`` against an input rank and reject the batch axis."""
        axis = self.dim if self.dim >= 0 else ndim + self.dim
        if axis <= 0 or axis >= ndim:
            raise ValueError(
                f"patchifier axis {self.dim} resolves to {axis}; expected a non-batch "
                f"axis in [1, {ndim - 1}]"
            )
        return axis

    def select_patches(
        self,
        data: NamedTensor,
        dim_name: str,
        training: bool = False,
        subsample: bool = False,
        rows: torch.Tensor | None = None,
    ) -> NamedTensor:
        """Gather indexed patches, average positions, and fold members;
        ``subsample`` keeps :meth:`sampled_patch_count` of them per example, those of
        ``rows`` if given (``(batch, patches)``, e.g. another input's draw)."""
        data, original_positions = self._align_dim_last(data, dim_name)
        positions = data.dim_positions.get(dim_name)
        dim_size = int(data.tensor.shape[-1])
        if positions is None:
            positions = self._batch_default_positions(data, dim_size)
        elif positions.shape[:2] != (data.size(BATCH), dim_size):
            raise ValueError(
                f"positions for {dim_name!r} have shape {tuple(positions.shape[:2])}, "
                f"expected {(data.size(BATCH), dim_size)}"
            )
        indices = self._validated_patch_indices(data, positions, training)
        if not subsample:
            rows = None
        elif rows is None:
            rows = self._sampled_rows(
                indices,
                positions,
                data.size(BATCH),
                training,
                self.valid_patches(data, indices),
            )
        if rows is not None:
            indices = (
                indices[rows]
                if indices.ndim == 2
                else indices.gather(1, rows[..., None].expand(-1, -1, indices.shape[-1]))
            )
        if indices.ndim == 2:
            n_patches, patch_size = map(int, indices.shape)
            patched = data.tensor.index_select(-1, indices.reshape(-1))
            patched = patched.unflatten(-1, (n_patches, patch_size))
        else:
            patched = self._gather_last(data, indices)
        patch_positions = (
            None if positions is None else self._average_positions(positions, indices)
        )
        return self._fold_last_members(
            data,
            patched,
            patch_positions,
            rows,
            original_positions,
            dim_name,
        )

    @torch.compiler.disable  # type: ignore[misc]
    def _validated_patch_indices(
        self,
        data: NamedTensor,
        positions: torch.Tensor | None,
        training: bool,
    ) -> torch.Tensor:
        dim_size = int(data.tensor.shape[-1])
        indices = self.patch_indices(dim_size, positions, training).to(
            device=data.tensor.device, dtype=torch.long, non_blocking=True
        )
        if indices.ndim not in (2, 3):
            raise ValueError(
                f"{type(self).__name__}.patch_indices must return a 2D or 3D "
                f"tensor, got shape {tuple(indices.shape)}"
            )
        if indices.ndim == 3 and indices.shape[0] != data.size(BATCH):
            raise ValueError("batched patch indices must match the data batch size")
        if indices.numel() and indices.is_cuda:
            # on the GPU: .item() would sync every step
            torch._assert_async(
                ((indices >= 0) & (indices < dim_size)).all(),
                f"{type(self).__name__}.patch_indices returned out-of-bounds indices "
                f"for dimension length {dim_size}",
            )
        elif indices.numel():
            min_index = int(indices.min().item())
            max_index = int(indices.max().item())
            if min_index < 0 or max_index >= dim_size:
                raise ValueError(
                    f"{type(self).__name__}.patch_indices returned out-of-bounds "
                    f"indices for dimension length {dim_size}: "
                    f"[{min_index}, {max_index}]"
                )
        return indices

    @torch.compiler.disable  # type: ignore[misc]
    def _batch_default_positions(
        self, data: NamedTensor, dim_size: int
    ) -> torch.Tensor | None:
        positions = self.default_positions(dim_size)
        if positions is None:
            return None
        if positions.ndim != 2 or positions.shape[0] != dim_size:
            raise ValueError(
                f"{type(self).__name__}.default_positions returned shape "
                f"{tuple(positions.shape)}, expected ({dim_size}, coordinates)"
            )
        return positions.to(data.tensor.device).expand(data.size(BATCH), -1, -1)

    @torch.compiler.disable  # type: ignore[misc]
    def _sampled_rows(
        self,
        indices: torch.Tensor,
        positions: torch.Tensor | None,
        batch: int,
        training: bool,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """``(batch, patches)`` rows of the :meth:`sampled_patch_count` random valid
        patches of each example, with a fixed seed outside ``training``; None for
        every patch."""
        n_sampled = self.sampled_patch_count()
        if n_sampled is None:
            return None
        n_patches = int(indices.shape[-2])
        device = indices.device if training else None  # eval: the fixed CPU draw
        invalid = torch.zeros(batch, n_patches, dtype=torch.bool, device=device)
        if positions is not None:
            member_invalid = (
                positions == ns.extractors.ChannelPositions.INVALID_VALUE
            ).all(dim=-1)
            invalid = self._group_members(member_invalid, indices).all(dim=-1)
        if valid is not None:
            invalid = invalid | ~valid.to(invalid.device)
        generator = None
        if not training:
            generator = torch.Generator(device=invalid.device).manual_seed(0)
        scores = torch.rand(invalid.shape, device=invalid.device, generator=generator)
        scores = scores.masked_fill(invalid, float("inf"))
        n_sampled = min(n_sampled, n_patches)
        return scores.topk(n_sampled, dim=1, largest=False).indices.to(indices.device)

    @staticmethod
    def _group_members(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Group ``(batch, dim_size, ...)`` values by patch members."""
        indices = indices.to(values.device)
        if indices.ndim == 2:
            return values[:, indices]
        batch = torch.arange(values.shape[0], device=values.device)[:, None, None]
        return values[batch, indices]

    def _average_positions(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Mean position of each patch's members; of the ``(time, real)`` rows of a
        :class:`~neuralset.extractors.SampleTimes` stream, the mean time of the real
        members and their share."""
        members = self._group_members(positions, indices).to(torch.float32)
        if not isinstance(self.position_extractor, ns.extractors.SampleTimes):
            return members.mean(dim=2)
        times, real = members.unbind(-1)
        count = real.sum(dim=2)
        time = (times * real).sum(dim=2) / count.clamp(min=1)
        return torch.stack([time, count / real.shape[2]], dim=-1)

    def _align_dim_last(
        self,
        data: NamedTensor,
        dim_name: str,
    ) -> tuple[NamedTensor, tuple[str, ...]]:
        """Move the bound position dimension last while remembering input order."""
        original_positions = data.positions
        others = tuple(dim for dim in original_positions if dim != dim_name)
        return (
            data.align_to(BATCH, HIDDEN, *others, dim_name),
            original_positions,
        )

    def _fold_last_members(
        self,
        data: NamedTensor,
        patched: torch.Tensor,
        patch_positions: torch.Tensor | None,
        rows: torch.Tensor | None,
        original_positions: tuple[str, ...],
        dim_name: str,
    ) -> NamedTensor:
        """Fold the final patch-member axis into hidden and restore dim order."""
        patch_size = int(patched.shape[-1])
        n_patches = int(patched.shape[-2])
        tensor = patched.movedim(-1, 2).contiguous()
        tensor = tensor.reshape(
            data.size(BATCH),
            data.size(HIDDEN) * patch_size,
            *data.tensor.shape[2:-1],
            n_patches,
        )
        dim_positions = dict(data.dim_positions)
        if patch_positions is not None:
            dim_positions[dim_name] = patch_positions
        dim_indices = dict(data.dim_indices)
        if rows is not None:
            dim_indices[dim_name] = rows
        out = NamedTensor(tensor, data.dims, dim_positions, dim_indices)
        return out.align_to(BATCH, HIDDEN, *original_positions)

    def _gather_last(
        self,
        data: NamedTensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        """Gather per-example ``(patch, member)`` indices from the final axis."""
        batch = data.size(BATCH)
        source_length = int(data.tensor.shape[-1])
        flat = data.tensor.reshape(batch, -1, source_length)
        gather = indices.reshape(batch, 1, -1).expand(batch, flat.shape[1], -1)
        selected = flat.gather(-1, gather.to(flat.device))
        return selected.reshape(*data.tensor.shape[:-1], *indices.shape[1:])

    def token_frequency(
        self,
        source_frequency: float | None,
        shape_without_batch: tuple[int, ...],
    ) -> float | None:
        """Return this patch axis's token rate for a sampled input feature."""
        if source_frequency is None:
            return None
        ndim = len(shape_without_batch) + 1
        axis = self.resolve_axis(ndim)
        source_length = int(shape_without_batch[axis - 1])
        if source_length <= 0:
            raise ValueError("cannot infer token frequency from an empty source axis")
        n_patches, _ = self.patch_shape(source_length)
        return source_frequency * n_patches / source_length


class NonOverlapping(Patchifier):
    """Split a dimension into non-overlapping regular chunks.

    Exactly one of ``num_patches`` or ``patch_size`` must be specified.
    ``num_patches="all"`` is the one-token-per-sample case.
    """

    num_patches: int | tp.Literal["all"] | None = None
    patch_size: int | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if (self.num_patches is None) == (self.patch_size is None):
            raise ValueError("specify exactly one of num_patches or patch_size")

    def window_size(self, dim_size: int) -> int:
        """Return the number of source samples in each patch."""
        if self.patch_size is not None:
            if dim_size % self.patch_size != 0:
                raise ValueError(
                    f"dimension of length {dim_size} is not divisible by "
                    f"patch_size={self.patch_size}"
                )
            return self.patch_size
        assert self.num_patches is not None
        if self.num_patches == "all":
            return 1
        if dim_size % self.num_patches != 0:
            raise ValueError(
                f"dimension of length {dim_size} is not divisible by "
                f"num_patches={self.num_patches}"
            )
        return dim_size // self.num_patches

    def n_patches(self, dim_size: int) -> int:
        """Return the number of patches produced along this input dimension."""
        if self.patch_size is not None:
            if dim_size % self.patch_size != 0:
                raise ValueError(
                    f"dimension of length {dim_size} is not divisible by "
                    f"patch_size={self.patch_size}"
                )
            return dim_size // self.patch_size
        assert self.num_patches is not None
        return dim_size if self.num_patches == "all" else int(self.num_patches)

    def patch_shape(self, dim_size: int) -> tuple[int, int]:
        """Return the regular patch count and width."""
        return self.n_patches(dim_size), self.window_size(dim_size)

    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """Return regular contiguous patch indices."""
        del positions, training
        return torch.arange(dim_size).reshape(
            self.n_patches(dim_size), self.window_size(dim_size)
        )


def _geometry_spread_anchors(
    coordinates: torch.Tensor, n_anchors: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select deterministic farthest-point anchors and return pairwise distances."""
    centroid = coordinates.mean(dim=0, keepdim=True)
    first = (coordinates - centroid).square().sum(dim=1).argmax()
    pairwise_dist = torch.cdist(coordinates, coordinates)
    anchors = [first]
    min_dist = pairwise_dist[:, first].clone()
    min_dist[first] = -1
    for _ in range(1, n_anchors):
        anchor = min_dist.argmax()
        anchors.append(anchor)
        min_dist = torch.minimum(min_dist, pairwise_dist[:, anchor])
        min_dist[torch.stack(anchors)] = -1
    return torch.stack(anchors), pairwise_dist


class NonOverlappingSpatial(Patchifier):
    """Group nearby physical channels into non-overlapping spatial patches.

    Groups are derived independently for each example from its valid channel
    coordinates. The common group count is determined by the example with the
    fewest valid channels, and incomplete groups are dropped. Farthest-point
    anchors spread groups over the sensor array; each anchor then takes its
    nearest still-unassigned channels.
    """

    patch_size: int

    # Per-example grouping is a pure function of the example's channel
    # coordinates and the batch-wide group count, and those coordinates are
    # constant for a fixed montage. The farthest-point grouping is kernel-launch
    # bound (thousands of tiny ops) and otherwise recomputed for every example
    # on every forward, dominating the encoder. Memoize the derived indices so a
    # montage is grouped once. Keyed on (n_patches, channels, coordinate bytes);
    # values are CPU index tensors, moved to the batch device on use.
    _group_cache: dict[tuple[int, int, bytes], torch.Tensor] = pydantic.PrivateAttr(
        default_factory=dict
    )

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")

    def patch_shape(self, dim_size: int) -> tuple[int, int]:
        """Return the maximum runtime group count and fixed group width."""
        return dim_size // self.patch_size, self.patch_size

    def _group_valid_channels(
        self, coordinates: torch.Tensor, n_patches: int
    ) -> torch.Tensor:
        """Group one example's valid coordinates using local channel indices."""
        anchor_indices, pairwise_dist = _geometry_spread_anchors(coordinates, n_patches)
        assigned = torch.zeros(
            len(coordinates), dtype=torch.bool, device=coordinates.device
        )
        assigned[anchor_indices] = True
        groups = []
        for anchor in anchor_indices:
            members = anchor[None]
            if self.patch_size > 1:
                distances = pairwise_dist[anchor].masked_fill(assigned, float("inf"))
                nearest = distances.topk(self.patch_size - 1, largest=False).indices
                assigned[nearest] = True
                members = torch.cat([members, nearest])
            groups.append(members)
        return torch.stack(groups)

    @torch.compiler.disable  # type: ignore[misc]
    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """Return geometry-derived indices shaped ``(batch, patches, patch_size)``."""
        del training
        if positions is None:
            raise ValueError("NonOverlappingSpatial requires positions")
        if positions.ndim != 3:
            raise ValueError(
                "positions must have shape (batch, channels, coordinates), "
                f"got {tuple(positions.shape)}"
            )
        if positions.shape[1] != dim_size:
            raise ValueError(
                f"positions have {positions.shape[1]} channels, expected {dim_size}"
            )
        invalid = (positions == ns.extractors.ChannelPositions.INVALID_VALUE).all(dim=-1)
        valid_counts = (~invalid).sum(dim=1)
        n_patches = int(valid_counts.min().item()) // self.patch_size
        if n_patches == 0:
            raise ValueError(
                "NonOverlappingSpatial needs at least patch_size valid channels in every "
                f"example; got valid counts {valid_counts.tolist()} and "
                f"patch_size={self.patch_size}"
            )

        # One host copy of the batch's coordinates for cache keys (avoids a
        # per-example device->host sync); grouping itself still runs on-device.
        cpu_positions = positions.detach().to("cpu", copy=False).contiguous()

        all_groups = []
        for index, (row, invalid_row) in enumerate(zip(positions, invalid)):
            # Windows of one montage share coordinates, so the derived grouping
            # is identical; key on the raw coordinate bytes plus the batch's
            # group count (which sets how many groups are produced).
            key = (
                n_patches,
                int(row.shape[0]),
                cpu_positions[index].numpy().tobytes(),
            )
            grouped = self._group_cache.get(key)
            if grouped is None:
                valid_indices = torch.where(~invalid_row)[0]
                coordinates = row.index_select(0, valid_indices).to(torch.float32)

                # Deterministic farthest-point anchors, initialized away from the
                # centroid so the first group is not tied to input channel order.
                local_groups = self._group_valid_channels(coordinates, n_patches)
                # Cache on the host so the entry outlives the batch's device tensors.
                grouped = valid_indices[local_groups].detach().cpu()
                self._group_cache[key] = grouped
            all_groups.append(grouped.to(positions.device))
        return torch.stack(all_groups).to(torch.long)
