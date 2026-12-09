# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import faulthandler
import gc
import pickle
import typing as tp

import torch

from neuralset.dataloader import Batch
from neuralset.test_segments import _make_segments

from . import dataloader


def test_pack_drops_zero_rows_and_restores_them() -> None:
    segments = _make_segments()[[0, 1, 0, 1]]
    eeg = torch.randn(4, 3, 5)
    eeg[[1, 3]] = 0  # windows of another device
    meg = torch.zeros(4, 2, 5)
    meg[1] = 1.0
    ids = torch.tensor([3, 0, 2, 0])  # 1D: kept as is
    batch = Batch(data={"eeg": eeg, "meg": meg, "ids": ids}, segments=segments)
    packed = dataloader.pack(batch)
    assert packed.data["eeg"].shape == (2, 3, 5) and packed.data["meg"].shape == (1, 2, 5)
    assert packed.rows["eeg"].tolist() == [0, 2] and "ids" not in packed.rows
    restored = pickle.loads(pickle.dumps(packed)).to("cpu", non_blocking=True)
    assert isinstance(restored, Batch) and list(restored.segments) == list(segments)
    for key, x in batch.data.items():
        assert torch.equal(restored.data[key], x) and restored.data[key].dtype == x.dtype
    assert dataloader.unpacked(batch) is batch
    assert torch.equal(dataloader.unpacked(packed).data["meg"], meg)


def test_packing_collate_keeps_full_batches_unchanged() -> None:
    segments = _make_segments()[:2]
    full = Batch(data={"x": torch.ones(2, 3)}, segments=segments)
    packed = dataloader.PackingCollate(lambda items: full)([None, None])
    assert isinstance(packed, dataloader.PackedBatch) and not packed.rows
    assert packed.data["x"] is full.data["x"]


def test_fork_safe_dataloader_collects_before_forking(monkeypatch) -> None:
    calls: list[int] = []

    def collect() -> int:
        calls.append(1)
        return 0

    monkeypatch.setattr(dataloader.gc, "collect", collect)
    data: tp.Any = list(range(4))
    loader = dataloader.ForkSafeDataLoader(data, batch_size=2, num_workers=1)
    assert [b.tolist() for b in loader] == [[0, 1], [2, 3]]
    assert len(calls) == 1
    list(dataloader.ForkSafeDataLoader(data, batch_size=2))
    assert len(calls) == 1, "no workers: no collect"
    assert gc.collect is not None


def test_packing_collate_enables_faulthandler() -> None:
    segments = _make_segments()[:2]
    full = Batch(data={"x": torch.ones(2, 3)}, segments=segments)
    collate = dataloader.PackingCollate(lambda items: full)
    collate([None, None])
    assert faulthandler.is_enabled()
