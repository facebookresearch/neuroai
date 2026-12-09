# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import collections
import contextlib
import dataclasses
import faulthandler
import gc
import io
import os
import typing as tp

import torch

from neuralset.dataloader import Batch
from neuralset.segments import SegmentList


@dataclasses.dataclass
class PackedBatch:
    """A :class:`~neuralset.dataloader.Batch` without the all-zero rows of its tensors."""

    data: dict[str, torch.Tensor]
    rows: dict[str, torch.Tensor]
    size: int
    segments: SegmentList

    def pin_memory(self) -> "PackedBatch":
        """Page-locked copy."""
        return PackedBatch(
            data={k: x.pin_memory() for k, x in self.data.items()},
            rows={k: r.pin_memory() for k, r in self.rows.items()},
            size=self.size,
            segments=self.segments,
        )

    def to(self, device: str | torch.device, non_blocking: bool = False) -> Batch:
        """The full batch on ``device``, the dropped rows as zeros."""
        out = {}
        for key, x in self.data.items():
            x = x.to(device, non_blocking=non_blocking)
            if key in self.rows:
                rows = self.rows[key].to(device, non_blocking=non_blocking)
                full = x.new_zeros((self.size, *x.shape[1:]))
                x = full.index_copy_(0, rows, x)
            out[key] = x
        return Batch(data=out, segments=self.segments)


def pack(batch: Batch) -> PackedBatch:
    """Keep the rows of each tensor (of 2 dimensions or more) that are not all zeros."""
    size = len(batch.segments)
    data, rows = {}, {}
    for key, x in batch.data.items():
        if x.ndim >= 2 and x.shape[0] == size and size > 1:
            keep = x.reshape(size, -1).ne(0).any(dim=1)
            if not bool(keep.all()):
                index = keep.nonzero().squeeze(1)
                data[key], rows[key] = x.index_select(0, index), index
                continue
        data[key] = x
    return PackedBatch(data=data, rows=rows, size=size, segments=batch.segments)


class PackingCollate:
    """A dataset's ``collate_fn``, then :func:`pack` unless it returns a
    :class:`PackedBatch`; enables :mod:`faulthandler` in each worker. A worker keeps
    its last 3 batches: their shared memory is then freed by the worker, the main
    process only unmapping it (which it does holding the GIL)."""

    def __init__(self, collate: tp.Callable[[list[tp.Any]], Batch | PackedBatch]) -> None:
        self.collate = collate
        self._pid: int | None = None
        self._sent: collections.deque[PackedBatch] = collections.deque(maxlen=3)

    def __call__(self, items: list[tp.Any]) -> PackedBatch:
        if self._pid != os.getpid():
            self._pid = os.getpid()
            with contextlib.suppress(io.UnsupportedOperation):  # stderr without a file
                faulthandler.enable(all_threads=True)
        batch = self.collate(items)
        batch = batch if isinstance(batch, PackedBatch) else pack(batch)
        if torch.utils.data.get_worker_info() is not None:
            self._sent.append(batch)
        return batch


def unpacked(batch: tp.Any, device: str | torch.device = "cpu") -> tp.Any:
    """``batch`` as a :class:`~neuralset.dataloader.Batch` (unchanged if not packed)."""
    return batch.to(device) if isinstance(batch, PackedBatch) else batch


class ForkSafeDataLoader(torch.utils.data.DataLoader):
    """A DataLoader that collects garbage before forking its workers."""

    def _get_iterator(self) -> tp.Any:
        if self.num_workers > 0:
            gc.collect()  # pinned garbage would abort forked workers
        return super()._get_iterator()
