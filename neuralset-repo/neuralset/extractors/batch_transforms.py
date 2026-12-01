# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Transforms applied per extractor at collation time.

A batch transform is a :class:`~neuralset.Step` receiving the tensors of one
extractor for the collated items, either as a list (one tensor per item, each
with a leading batch dimension) or as an already concatenated tensor, and
returning the concatenated batch tensor.  :class:`Padding` is the only
transform which needs the list, as items can have different shapes: it must
come first.  Other transforms concatenate their input with :func:`concatenate`.

A list of transforms is automatically converted to a :class:`~neuralset.Chain`.
``dim`` parameters index the extractor output, i.e. the batch dimension is not
counted.  Stochastic transforms (e.g. augmentations) always act: configure
them only on the extractors of the training dataset.

Note
----
Experimental: batch transforms will probably evolve in form.
"""

import typing as tp
import warnings

import pydantic
import torch
from exca import helpers

from neuralset.base import Step


def concatenate(tensors: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Concatenate batched tensors along the batch dimension (no-op on a tensor)."""
    if isinstance(tensors, torch.Tensor):
        return tensors
    if len(tensors) == 1:
        return tensors[0]
    try:
        return torch.cat(tensors, dim=0)
    except RuntimeError as e:
        shapes = [tuple(t.shape) for t in tensors]
        raise ValueError(
            f"Cannot concatenate tensors with shapes {shapes}. If segment durations "
            "or feature sizes vary, add a Padding() batch transform first."
        ) from e


def _batched_dim(dim: int) -> int:
    """Map an extractor-output dim to the dim of the batched tensor."""
    return dim + 1 if dim >= 0 else dim


def _pad_dim(
    tensor: torch.Tensor, dim: int, target: int, value: float = 0.0
) -> torch.Tensor:
    """Pad (with *value*) or crop *tensor* along *dim* to *target* length."""
    current = tensor.shape[dim]
    if current == target:
        return tensor
    if current > target:
        warnings.warn(
            f"Pad target {target} is shorter than tensor {current}, cropping.",
            UserWarning,
            stacklevel=3,
        )
        return tensor.narrow(dim, 0, target)
    ndim = tensor.ndim
    d = dim % ndim
    pad = [0] * (2 * ndim)
    pad[2 * (ndim - 1 - d) + 1] = target - current
    return torch.nn.functional.pad(tensor, pad, value=value)


class Padding(Step):
    """Pad all tensors to a target length along ``dim``, then concatenate them.

    Parameters
    ----------
    dim
        Dimension of the extractor output to pad (batch dimension excluded),
        e.g. ``-1`` for time, ``0`` for voxels of a 1D+T fMRI extractor.
    length
        Target size (in samples) along the padded dimension, or ``"max"``
        to use the longest tensor in the batch.  Note that ``"max"`` is
        computed per batch, so the padded size can vary across batches.
    """

    dim: int = -1
    length: int | tp.Literal["max"] = "max"

    def _run(self, tensors: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        dim = _batched_dim(self.dim)
        target = (
            max(t.shape[dim] for t in tensors) if self.length == "max" else self.length
        )
        return concatenate([_pad_dim(t, dim, target) for t in tensors])


class BatchNormalization(Step):
    """Z-score the batch using its own statistics.

    Values added by a preceding :class:`Padding` are included in the
    statistics.

    Parameters
    ----------
    mode
        ``"batch"``: statistics over all samples of the batch and ``dims``;
        ``"sample"``: statistics per sample over ``dims``.
    dims
        Dimensions of the extractor output to reduce over (e.g. ``(-1,)``
        normalizes each channel over time).
    eps
        Added to the standard deviation to avoid division by zero.
    """

    mode: tp.Literal["batch", "sample"] = "sample"
    dims: tuple[int, ...] = (-1,)
    eps: float = 1e-8

    def _run(self, tensors: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = concatenate(tensors)
        dims = tuple(_batched_dim(d) for d in self.dims)
        if self.mode == "batch":
            dims = (0,) + dims
        mean = x.mean(dim=dims, keepdim=True)
        std = x.std(dim=dims, keepdim=True, unbiased=False)
        return (x - mean) / (std + self.eps)


class BraindecodeAugmentation(Step):
    """Apply a braindecode augmentation to the batch.

    The augmentation runs on every batch it receives, so it should only be
    set on the extractors of the training dataset.  Requires ``braindecode``,
    which is only imported when this transform is used.

    Parameters
    ----------
    augmentation
        Name of the augmentation class in :mod:`braindecode.augmentation`,
        e.g. ``"GaussianNoise"``, ``"ChannelsDropout"`` or ``"FrequencyShift"``.
    kwargs
        Keyword arguments of the augmentation constructor, e.g.
        ``{"probability": 0.5, "std": 0.1}``.
    """

    augmentation: str
    kwargs: dict[str, tp.Any] = {}
    _module: torch.nn.Module | None = pydantic.PrivateAttr(None)

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        helpers.validate_kwargs(self._augmentation_class(), self.kwargs)

    def _augmentation_class(self) -> type[torch.nn.Module]:
        import braindecode.augmentation as bda  # heavy optional dep
        from braindecode.augmentation.base import Compose, Transform

        cls = getattr(bda, self.augmentation, None)
        if (
            not isinstance(cls, type)
            or not issubclass(cls, Transform)
            or cls in (Transform, Compose)
        ):
            raise ValueError(f"Unknown braindecode augmentation {self.augmentation!r}")
        return cls

    def _run(self, tensors: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = concatenate(tensors)
        if self._module is None:
            self._module = self._augmentation_class()(**self.kwargs)
        return self._module(x).to(x.dtype)  # braindecode casts to float32


__all__: tp.Sequence[str] = [
    "Padding",
    "BatchNormalization",
    "BraindecodeAugmentation",
    "concatenate",
]
