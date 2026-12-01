# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import gc
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

import neuralset as ns

from . import dataloader as dl
from . import events
from .extractors import batch_transforms as bt
from .segments import list_segments
from .test_segments import _make_segments


def test_batch_and_collate() -> None:
    segments = _make_segments()
    batches = []
    for k in range(3):
        b = dl.Batch(
            data={"feat": 10 * torch.Tensor([[k, k, k, k]])}, segments=segments[:1]
        )
        batches.append(b)
    assert batches[0].data["feat"].shape == (1, 4)
    assert len(batches[0].segments) == 1
    pulse = ns.extractors.Pulse(frequency=100.0, event_types="Word")
    empty = dl.SegmentDataset({"feat": pulse}, segments[:0])
    with pytest.raises(ValueError, match="empty dataset"):
        empty.load_all()
    collate_fn = empty.collate_fn
    batch = collate_fn(batches)
    assert len(batch.segments) == 3
    np.testing.assert_array_equal(batch.data["feat"][:, 0], [0, 10, 20])
    assert batch.data["feat"].shape == (3, 4)
    # sequential
    batch = collate_fn(batches[:2])
    batch = collate_fn([batch, batches[2].to("cpu")])
    np.testing.assert_array_equal(batch.data["feat"][:, 0], [0, 10, 20])
    assert len(batch.segments) == 3


class _CenteredPulse(ns.extractors.Pulse):
    def collate(self, values: list[torch.Tensor]) -> torch.Tensor:
        batch = torch.stack(values)
        return batch - batch.mean(dim=0)


def test_dataset() -> None:
    # A study is just a dataframe of events
    segments = _make_segments()
    pulse = ns.extractors.Pulse(frequency=100.0, event_types="Word")
    centered = _CenteredPulse(frequency=100.0, event_types="Word")
    extractors: tp.Any = {"single": pulse, "centered": centered}
    ds = dl.SegmentDataset(extractors, segments)
    dataloader = DataLoader(ds, collate_fn=ds.collate_fn, batch_size=2)
    batch = next(iter(dataloader))
    assert batch.data["single"].shape == (2, 1, 100)
    single = batch.data["single"]
    torch.testing.assert_close(batch.data["centered"], single - single.mean(dim=0))
    assert not ds.load_all(batch_size=1).data["centered"].any(), "centered per batch"
    # as one batch
    full_batch = ds.load_all()
    assert full_batch.data["single"].shape == (2, 1, 100)
    # slicing
    batch = ds[:2]
    assert len(batch) == 2
    with pytest.raises(ValueError):
        batch = ds[600_000:]


def test_load_all_order() -> None:
    data = [
        dict(timeline=str(k), start=k, duration=0.1, type="Stimulus", code=k)
        for k in range(130)
    ]
    df = ns.events.standardize_events(pd.DataFrame(data))
    stim = ns.extractors.EventField(event_types="Stimulus", event_field="code")
    stim.prepare(df)
    segments = list_segments(df, triggers=df.type == "Stimulus", start=0.0, duration=0.1)
    extractors = {"stim1": stim, "stim2": stim}
    ds = dl.SegmentDataset(extractors, segments).load_all(num_workers=8)
    np.testing.assert_array_equal(ds.data["stim1"], ds.data["stim2"])
    np.testing.assert_array_equal(ds.data["stim1"][:, 0], np.arange(len(df)))


def test_padding() -> None:
    # -- defaults to the longest tensor on last dim --
    t1 = torch.ones(2, 30)
    t2 = torch.ones(2, 50)
    result = bt.Padding().run([t1, t2])
    assert result.shape == (2, 2, 50)
    assert result[0, 0, 29] == 1.0 and result[0, 0, 30] == 0.0

    # -- dim=0 is the first extractor-output dim (batch dim skipped) --
    t3 = torch.ones(3, 5)
    t4 = torch.ones(7, 5)
    result = bt.Padding(dim=0, length="max").run([t3, t4])
    assert result.shape == (2, 7, 5)

    # fixed length on samples and assembled batches
    assert bt.Padding(length=100).run([t1, t2]).shape == (2, 2, 100)
    assert bt.Padding(length=100).run(torch.stack([t1, t1])).shape == (2, 2, 100)
    assert bt.Padding(dim=0, length=7).run(torch.stack([t3, t3])).shape == (2, 7, 5)

    # -- crops with warning when shorter --
    with pytest.warns(UserWarning, match="cropping"):
        result = bt.Padding(length=10).run([t1])
    assert result.shape == (1, 2, 10)


def test_padded_collate_dataset() -> None:
    segments = _make_segments()
    segments = ns.segments.SegmentList.concatenate(
        [segments[:1], segments[1:2].copy(duration=2.0), segments[2:]]
    )

    # Padding(length="max"): pads to the longest segment in the batch
    ext_max = ns.extractors.Pulse(
        frequency=100.0, event_types="Word", batch_transform=bt.Padding()
    )
    ds = dl.SegmentDataset({"Pulse": ext_max}, segments)
    dataloader = DataLoader(ds, collate_fn=ds.collate_fn, batch_size=2)
    batch = next(iter(dataloader))
    assert batch.data["Pulse"].shape == (2, 1, 200)
    torch.testing.assert_close(ds.load_all().data["Pulse"], batch.data["Pulse"])

    # fixed length, also applied to a single-segment batch
    ext_len = ns.extractors.Pulse(
        frequency=100.0, event_types="Word", batch_transform=bt.Padding(length=400)
    )
    ds = dl.SegmentDataset({"Pulse": ext_len}, segments)
    dataloader = DataLoader(ds, collate_fn=ds.collate_fn, batch_size=2)
    batch = next(iter(dataloader))
    assert batch.data["Pulse"].shape == (2, 1, 400)
    assert ds.collate_fn([ds[0]]).data["Pulse"].shape == (1, 1, 400)

    # no padding with varying durations: explicit error
    ext_none = ns.extractors.Pulse(frequency=100.0, event_types="Word")
    ds = dl.SegmentDataset({"Pulse": ext_none}, segments)
    with pytest.raises(ValueError, match="add a Padding"):
        ds.collate_fn([ds[0], ds[1]])


def test_batch_transforms() -> None:
    torch.manual_seed(0)
    tensors = [torch.randn(3, n) * 5 + 3 for n in (40, 40, 60)]

    # a list becomes a chain: pad, then normalize
    for mode in ("sample", "batch"):
        ext = ns.extractors.Pulse(
            frequency=100.0,
            event_types="Word",
            batch_transform=[bt.Padding(), bt.BatchNormalization(mode=mode)],  # type: ignore[arg-type]
        )
        assert isinstance(ext.batch_transform, ns.Chain)
        out = ext.collate(tensors)
        assert isinstance(out, torch.Tensor) and out.shape == (3, 3, 60)
        reduce = (-1,) if mode == "sample" else (0, -1)
        torch.testing.assert_close(out.mean(reduce), torch.zeros_like(out.mean(reduce)))
        std = out.std(reduce, unbiased=False)
        torch.testing.assert_close(std, torch.ones_like(std))
    with pytest.raises(ValueError, match="batch_transform runs uncached"):
        ns.extractors.Pulse.model_validate(
            {"batch_transform": [{"name": "Padding", "infra": {"backend": "Cached"}}]}
        )


def test_braindecode_augmentation() -> None:
    pytest.importorskip("braindecode")
    aug = bt.BraindecodeAugmentation(
        augmentation="GaussianNoise", kwargs={"probability": 1.0, "std": 1.0}
    )
    tensors = [torch.zeros(3, 40, dtype=torch.float64)] * 4
    out = aug.run(tensors)
    assert out.shape == (4, 3, 40) and out.dtype == torch.float64
    assert out.abs().sum() > 0
    with pytest.raises(ValueError, match="Unknown braindecode"):
        bt.BraindecodeAugmentation(augmentation="Compose")
    with pytest.raises(Exception, match="probability"):
        bt.BraindecodeAugmentation(augmentation="GaussianNoise")


def test_select() -> None:
    segments = _make_segments()
    extractors = {"Pulse": ns.extractors.Pulse(frequency=100.0, event_types="Word")}
    ds = dl.SegmentDataset(extractors, segments)

    batch = ds.load_all()

    for segment_like in (ds, batch):
        # check triggers and events
        assert isinstance(segment_like.triggers, pd.DataFrame)
        assert isinstance(segment_like.events, pd.DataFrame)
        assert len(segment_like.triggers) == len(segment_like)
        assert len(segment_like.events) != len(segment_like)

        # check size
        assert len(segment_like) == 2
        np.testing.assert_array_equal(segment_like.triggers.index, [1, 2])

        # select by int
        segment_like_ = segment_like.select(0)
        assert isinstance(segment_like_, segment_like.__class__)
        assert len(segment_like_) == 1

        # select by int list
        segment_like_ = segment_like.select([0])
        assert isinstance(segment_like_, segment_like.__class__)

        # select by bool mask (pd.Series)
        segment_like_ = segment_like.select(segment_like.triggers.start > 11.0)
        assert all(segment_like_.triggers.start > 11.0)
        np.testing.assert_array_equal(segment_like_.triggers.index, [2])

        # select by np.ndarray[uint8]: positions, not a torch mask
        segment_like_ = segment_like.select(np.array([1], dtype=np.uint8))
        np.testing.assert_array_equal(segment_like_.triggers.index, [2])

        # select by np.ndarray[bool]
        mask = np.array([False, True])
        segment_like_ = segment_like.select(mask)
        assert len(segment_like_) == 1

    # check when the trigger is outside of the segment
    segments = _make_segments(start=2.0)
    extractors = {
        "Pulse": ns.extractors.Pulse(
            frequency=100.0, event_types="Word", aggregation="sum"
        )
    }
    ds = dl.SegmentDataset(extractors, segments, remove_incomplete_segments=True)

    batch = ds.load_all()

    for segment_like in (ds, batch):
        assert len(segment_like.triggers) == len(segment_like)
        assert len(segment_like.events) != len(segment_like)
        assert len(segment_like) == 1

        assert not any(segment_like.triggers.index.isin(segment_like.events.index))


def test_remove_incomplete_segments_per_extractor() -> None:
    segments = _make_segments(start=2.0)  # Word triggers outside, 1 Word inside
    trig = ns.extractors.Pulse(event_types=("Word", "Image"), aggregation="trigger")
    ds = dl.SegmentDataset({"trig": trig}, segments)
    assert len(ds) == 2
    assert ds.load_all().data["trig"].shape == (2, 1)
    # an optional extractor does not make the trigger extractor require Words
    opt = ns.extractors.Pulse(event_types="Word", aggregation="sum", allow_missing=True)
    assert len(dl.SegmentDataset({"trig": trig, "opt": opt}, segments)) == 2
    ds = dl.SegmentDataset(
        {"trig": trig, "opt": opt}, segments, remove_incomplete_segments=True
    )
    assert len(ds) == 1
    # a required extractor not aggregating on the trigger still needs the events
    req = ns.extractors.Pulse(event_types="Word", aggregation="sum")
    with pytest.raises(ValueError, match="1 segments are missing events of type Word"):
        dl.SegmentDataset({"trig": trig, "req": req}, segments)


# # # # # EXAMPLE # # # # #


class ExampleDataLoader(ns.BaseModel):
    studies: list[ns.Step]
    segmenter: dl.Segmenter
    batch_size: int = 1
    num_workers: int = 0

    def build(self) -> DataLoader[dl.Batch]:
        all_studies = pd.concat([s.run() for s in self.studies])
        ds = self.segmenter.apply(all_studies)

        ds.prepare()
        return torch.utils.data.DataLoader(
            ds,
            collate_fn=ds.collate_fn,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )


def test_example_dataloader(test_data_path: Path) -> None:
    dloader = ExampleDataLoader(
        studies=[{"name": "Test2023Meg", "path": test_data_path}],  # type: ignore
        segmenter={  # type: ignore
            "trigger_query": "type=='Image'",
            "duration": 1.0,
            "extractors": {
                "whatever": {"name": "Pulse", "frequency": 100, "aggregation": "sum"}
            },
        },
        batch_size=2,
    )
    b = next(iter(dloader.build()))
    assert len(b.segments) == 2
    assert b.data["whatever"].shape == (2, 1, 100)


def test_empty_set(test_data_path: Path) -> None:
    # test empty dataset
    studies = [{"name": "Test2023Meg", "path": test_data_path}]
    config = dict(
        studies=studies,
        segmenter={
            "trigger_query": "type=='Foo'",
            "duration": 1.0,
            "extractors": {
                "whatever": {"name": "Pulse", "frequency": 100, "aggregation": "sum"}
            },
        },
        batch_size=1,
    )

    # empty trigger query
    dloader = ExampleDataLoader(**config)  # type: ignore
    with pytest.raises(RuntimeError):
        dloader.build()

    # empty trigger query: pulse on Image but time lock to Meg
    extractor = {
        "whatever": {
            "name": "Pulse",
            "frequency": 100,
            "aggregation": "sum",
            "event_types": "Image",
            "allow_missing": True,
        }
    }
    segmenter = {
        "trigger_query": "type=='Meg'",
        "duration": 0.5,  # no Image then
        "extractors": extractor,
        "drop_incomplete": False,
    }
    # -- without drop, should pass
    dloader = ExampleDataLoader(studies=studies, segmenter=segmenter, batch_size=1)  # type: ignore
    dloader.build()

    # -- with drop, empty set should raise
    segmenter["drop_incomplete"] = True
    dloader = ExampleDataLoader(studies=studies, segmenter=segmenter, batch_size=1)  # type: ignore
    with pytest.raises(RuntimeError):
        dloader.build()


def test_drop_useless_events(test_data_path: Path) -> None:
    config = dict(
        studies=[{"name": "Test2023Meg", "path": test_data_path}],
        segmenter={
            "drop_unused_events": False,
            "trigger_query": "type=='Image'",
            "drop_incomplete": False,
            "duration": 1.0,
            "extractors": {
                "whatever": {
                    "name": "Pulse",
                    "frequency": 100,
                    "aggregation": "sum",
                    "event_types": "Image",
                    "allow_missing": True,
                }
            },
        },
        batch_size=1,
    )
    # don't drop unused events
    dloader = ExampleDataLoader(**config)  # type: ignore
    batch = next(iter(dloader.build()))
    assert "Meg" in batch.events.type.unique()  # even though Meg not used

    # drop
    config["segmenter"]["drop_unused_events"] = True  # type: ignore
    dloader = ExampleDataLoader(**config)  # type: ignore
    batch = next(iter(dloader.build()))
    assert "Meg" not in batch.events.type.unique()

    # event not in extractor, but in trigger: pulse never populated
    config["segmenter"]["drop_unused_events"] = False  # type: ignore[index]
    config["segmenter"]["trigger_query"] = "type=='Meg'"  # type: ignore[index]
    dloader = ExampleDataLoader(**config)  # type: ignore
    dset = dloader.build()
    with pytest.raises(ValueError):
        batch = next(iter(dset))

    #
    config["segmenter"]["extractors"]["whatever"]["event_types"] = "Meg"  # type: ignore[index]
    dloader = ExampleDataLoader(**config)  # type: ignore
    dset = dloader.build()
    batch = next(iter(dset))
    assert np.array_equal(["Meg"], batch.events.type.unique())


def test_repr(tmp_path: Path):
    segmenter = dl.Segmenter(
        trigger_query="type=='Image'",
        duration=1.0,
        extractors={"meg": {"name": "MegExtractor", "frequency": 100.0}},  # type: ignore
    )
    string = repr(segmenter)
    assert "  'name': '" in string


def test_repr_segments() -> None:
    segments = _make_segments()
    sd = dl.Batch(data={"meg": torch.randn(1, 3, 100)}, segments=segments[:1])
    assert repr(sd) == "Batch(1 segments, 1.00s, shapes: meg: 1, 3, 100)"
    ds = dl.SegmentDataset(extractors={}, segments=segments)
    assert repr(ds) == "SegmentDataset(2 segments, 1.00s, extractors: none)"
    empty = dl.SegmentDataset(extractors={}, segments=segments[:0])
    assert repr(empty) == "SegmentDataset(0 segments, no duration, extractors: none)"


def test_segment_data_no_leak(tmp_path: Path) -> None:
    # blind to memmap page-in (RSS growth, +10 GB/epoch with ~500 cached recordings)
    sfreq, duration_s, n_ch = 100.0, 10.0, 5
    mne_info = mne.create_info([f"MEG {j:03d}" for j in range(n_ch)], sfreq, "mag")
    meg_rows = []
    for i in range(2):
        fif = tmp_path / f"sub-{i}-raw.fif"
        data = np.zeros((n_ch, int(sfreq * duration_s)), dtype=np.float32)
        mne.io.RawArray(data, mne_info, verbose=False).save(
            fif, overwrite=True, verbose=False
        )
        meg_rows.append(
            events.etypes.Meg(
                start=0,
                duration=duration_s,
                frequency=sfreq,
                timeline=f"sub-{i}",
                filepath=str(fif),
                subject=str(i),
            ).to_dict()
        )
    events_df = events.standardize_events(pd.DataFrame(meg_rows))
    segmenter = dl.Segmenter(
        extractors={
            "meg": {  # type: ignore
                "name": "MegExtractor",
                "frequency": "native",
                "infra": {"folder": str(tmp_path), "cluster": None},
            }
        },
        trigger_query="type == 'Meg'",
        start=0,
        duration=5.0,
        stride=5.0,
    )
    ds = segmenter.apply(events_df)
    ds.prepare()
    loader = ds.build_dataloader(batch_size=2, num_workers=0)
    gc.collect()
    count = lambda tp_: sum(1 for o in gc.get_objects() if type(o) is tp_)
    sd_before, np_before = count(dl.Batch), count(np.ndarray)
    for _ in range(3):
        for batch in loader:  # noqa: B007 (deleted below to release the last batch)
            pass
    del batch
    gc.collect()
    sd_leak = count(dl.Batch) - sd_before
    np_leak = count(np.ndarray) - np_before
    assert sd_leak < 5, f"Batch leak: {sd_leak} instances after 3 epochs"
    assert np_leak < 10, f"numpy array leak: {np_leak} new arrays after 3 epochs"
