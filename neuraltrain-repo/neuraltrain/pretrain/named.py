# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""A minimal, autograd-friendly named-tensor wrapper.

``xarray`` is the natural tool for tracking dimension names, but its
:class:`~xarray.DataArray` coerces its data to a NumPy array at construction
time, which breaks ``torch`` autograd. :class:`NamedTensor` is a tiny wrapper
that pairs a :class:`torch.Tensor` with a tuple of dimension names and offers
xarray-like ergonomics (index / permute / flatten by name) while keeping the
underlying tensor -- and therefore gradients -- intact.

The canonical dimension names used throughout ``neuraltrain.pretrain`` are:

* ``batch`` -- the batch dimension (never a token position);
* ``hidden`` -- the model / feature dimension (never a token position);
* extra dims (e.g. ``time``, ``space``, ``frequency``) -- token positions that
  the encoder attends over.
"""

from __future__ import annotations

import dataclasses
import typing as tp

import torch

BATCH = "batch"
HIDDEN = "hidden"

#: Dimensions that are never treated as token positions.
FEATURE_DIMS = (BATCH, HIDDEN)


@dataclasses.dataclass
class NamedTensor:
    """A ``torch.Tensor`` annotated with a name per dimension.

    Parameters
    ----------
    tensor : torch.Tensor
        The underlying data. Autograd is fully preserved.
    dims : tuple[str, ...]
        One unique name per dimension, in tensor-axis order.
    dim_positions : dict[str, torch.Tensor]
        Optional coordinate tensors keyed by positional dimension name.
    dim_indices : dict[str, torch.Tensor]
        Optional ``(batch, length)`` rows of each position in its patchifier's patch
        table, for dims whose patches are sampled (``Patchifier.num_sampled_patches``).
    """

    tensor: torch.Tensor
    dims: tuple[str, ...]
    dim_positions: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    dim_indices: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dims = tuple(self.dims)
        if len(self.dims) != self.tensor.ndim:
            raise ValueError(
                f"dims {self.dims} do not match tensor ndim {self.tensor.ndim}"
            )
        if len(set(self.dims)) != len(self.dims):
            raise ValueError(f"duplicate dim names in {self.dims}")
        unknown = (set(self.dim_positions) | set(self.dim_indices)) - set(self.positions)
        if unknown:
            raise ValueError(
                f"position values {sorted(unknown)} are not positional dims in {self.dims}"
            )

    # -- inspection --------------------------------------------------------
    @property
    def sizes(self) -> dict[str, int]:
        return dict(zip(self.dims, self.tensor.shape))

    def axis(self, name: str) -> int:
        try:
            return self.dims.index(name)
        except ValueError as exc:
            raise KeyError(f"{name!r} not in dims {self.dims}") from exc

    def size(self, name: str) -> int:
        return int(self.tensor.shape[self.axis(name)])

    def has(self, name: str) -> bool:
        return name in self.dims

    def dims_except(self, *names: str) -> tuple[str, ...]:
        drop = set(names)
        return tuple(d for d in self.dims if d not in drop)

    @property
    def positions(self) -> tuple[str, ...]:
        """Token-position dims (everything but ``batch`` / ``hidden``)."""
        return self.dims_except(*FEATURE_DIMS)

    # -- construction helpers ---------------------------------------------
    def like(
        self,
        tensor: torch.Tensor,
        dims: tuple[str, ...] | None = None,
        dim_positions: dict[str, torch.Tensor] | None = None,
    ) -> NamedTensor:
        new_dims = self.dims if dims is None else dims
        if dim_positions is None:
            dim_positions = {
                dim: positions
                for dim, positions in self.dim_positions.items()
                if dim in new_dims
            }
        dim_indices = {
            dim: indices for dim, indices in self.dim_indices.items() if dim in new_dims
        }
        return NamedTensor(tensor, new_dims, dim_positions, dim_indices)

    def to(self, *args: tp.Any, **kwargs: tp.Any) -> NamedTensor:
        tensor = self.tensor.to(*args, **kwargs)
        return NamedTensor(
            tensor,
            self.dims,
            {
                dim: positions.to(*args, **kwargs)
                for dim, positions in self.dim_positions.items()
            },
            {dim: indices.to(tensor.device) for dim, indices in self.dim_indices.items()},
        )

    # -- reshaping ---------------------------------------------------------
    def align_to(self, *order: str) -> NamedTensor:
        """Return a view permuted so its dims follow ``order`` exactly."""
        if set(order) != set(self.dims):
            raise ValueError(f"align_to{order} is not a permutation of {self.dims}")
        perm = [self.axis(d) for d in order]
        return NamedTensor(
            self.tensor.permute(*perm), tuple(order), self.dim_positions, self.dim_indices
        )

    def flatten_positions(
        self, feature_dim: str = HIDDEN, into: str = "token"
    ) -> tuple[NamedTensor, dict[str, int]]:
        """Flatten all position dims into a single ``into`` dim.

        Returns the flattened ``(batch, into, feature_dim)`` tensor plus the
        original position sizes needed to invert the operation.
        """
        positions = self.dims_except(BATCH, feature_dim)
        aligned = self.align_to(BATCH, *positions, feature_dim)
        pos_sizes = {d: aligned.size(d) for d in positions}
        b = aligned.size(BATCH)
        f = aligned.size(feature_dim)
        flat = aligned.tensor.reshape(b, -1, f)
        return NamedTensor(flat, (BATCH, into, feature_dim)), pos_sizes

    @staticmethod
    def unflatten_positions(
        flat: NamedTensor,
        pos_sizes: dict[str, int],
        feature_dim: str = HIDDEN,
        into: str = "token",
        dim_positions: dict[str, torch.Tensor] | None = None,
    ) -> NamedTensor:
        """Inverse of :meth:`flatten_positions`."""
        b = flat.size(BATCH)
        f = flat.size(feature_dim)
        tensor = flat.align_to(BATCH, into, feature_dim).tensor
        tensor = tensor.reshape(b, *pos_sizes.values(), f)
        return NamedTensor(
            tensor,
            (BATCH, *pos_sizes.keys(), feature_dim),
            dim_positions or {},
        )
