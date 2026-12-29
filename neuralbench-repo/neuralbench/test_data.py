# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import random
import typing as tp
from collections.abc import Callable

import numpy as np
import pytest
import torch
from exca import ConfDict
from torch.utils.data import DataLoader

import neuralset as ns

from .data import Data, batch_neuro_variants, get_default_dataloaders
from .transforms import ChannelSubsetDataset
from .utils import get_neuro_and_targets_from_dataset, get_targets_from_dataset


def test_split_batch_size_and_shuffle(build_data):
    loaders = build_data(
        seed=33,
        val_batch_size=1,
        test_batch_size=2,
        train_shuffle=False,
        test_shuffle=True,
    ).prepare()
    splits = ("train", "val", "test")
    assert [loaders[split].batch_size for split in splits] == [4, 1, 2]
    shuffled = [
        isinstance(loaders[split].sampler, torch.utils.data.RandomSampler)
        for split in splits
    ]
    assert shuffled == [False, False, True]


def test_batches_carry_group_fields(build_data: Callable[..., Data]) -> None:
    text_ids = ns.extractors.LabelEncoder(
        event_types="Word", event_field="text", aggregation="trigger"
    )
    data = build_data(seed=33, group_ids={"stimulus_id": text_ids})
    pairs: dict[str, set] = {"timeline_id": set(), "stimulus_id": set()}
    for batch in data.prepare()["train"]:
        assert set(data.group_fields) <= set(batch.data)
        values = {
            "timeline_id": [segment.timeline for segment in batch.segments],
            "stimulus_id": [segment.trigger.text for segment in batch.segments],
        }
        for key in pairs:
            pairs[key] |= set(zip(values[key], batch.data[key].flatten().tolist()))
    for key, key_pairs in pairs.items():
        named, ids = zip(*key_pairs)
        assert len(key_pairs) == len(set(named)) == len(set(ids)) > 1, (
            f"one distinct {key} per value, got {sorted(key_pairs)}"
        )


@pytest.mark.parametrize(
    "field",
    [
        "subject_id",
        "channel_positions",
        "channel_types",
        "channel_regions",
        "sample_times",
    ],
)
def test_group_ids_reject_built_in_fields(
    build_data: Callable[..., Data], field: str
) -> None:
    text_ids = ns.extractors.LabelEncoder(event_types="Word", event_field="text")
    with pytest.raises(ValueError, match=rf"\['{field}'\] are built-in batch fields"):
        build_data(seed=33, group_ids={field: text_ids})


def test_dont_include_withholds_model_inputs(build_data: Callable[..., Data]) -> None:
    def uid(data: Data) -> str:
        return ConfDict.from_model(data, uid=True, exclude_defaults=True).to_uid()

    # channel_regions as a model config reading them sets it
    regions = {"name": "ChannelRegions"}
    data = build_data(seed=33, channel_regions=regions, dont_include=["channel_regions"])
    assert data.channel_regions is None
    # unset either way: the uid records the setting itself
    assert uid(data) != uid(build_data(seed=33))
    with pytest.raises(ValueError, match=r"model inputs among .*, got \['neuro'\]"):
        build_data(seed=33, dont_include=["neuro"])


def _train_indices(loaders: dict[str, DataLoader]) -> list[int]:
    """First-epoch train indices, from the random or weighted sampler."""
    return list(iter(loaders["train"].sampler))  # type: ignore[arg-type]


def test_train_shuffle_follows_the_seed(build_data: Callable[..., Data]) -> None:
    loaders = build_data(seed=7).prepare()
    generators: dict[str, tp.Any] = {s: loader.generator for s, loader in loaders.items()}
    seeds = [generator.initial_seed() for generator in generators.values()]
    assert len(set(seeds)) == 3, f"split generators share a seed: {seeds}"
    # worker seeding draws one int64 from a loader's generator on each iter()
    for split, draws in (("val", 20), ("test", 5)):
        for _ in range(draws):
            torch.empty((), dtype=torch.int64).random_(generator=generators[split])
    torch.manual_seed(999)
    np.random.seed(999)
    random.seed(999)
    expected = _train_indices(build_data(seed=7).prepare())
    assert _train_indices(loaders) == expected, (
        "val/test draws or the global RNG shift the train shuffle"
    )
    assert _train_indices(build_data(seed=8).prepare()) != expected


def test_seed_none_falls_back_to_global_rng(
    build_data: Callable[..., Data],
) -> None:
    torch.manual_seed(123)
    indices_a = _train_indices(build_data(seed=None).prepare())

    torch.manual_seed(123)
    indices_b = _train_indices(build_data(seed=None).prepare())

    assert indices_a == indices_b

    torch.manual_seed(999)
    indices_c = _train_indices(build_data(seed=None).prepare())
    assert indices_c != indices_a


def test_weighted_sampler_is_seeded_independently_of_global_rng(
    build_data: Callable[..., Data],
) -> None:
    loaders_a = build_data(seed=7, sampler={"name": "ClassificationSampler"}).prepare()

    torch.manual_seed(999)

    loaders_b = build_data(seed=7, sampler={"name": "ClassificationSampler"}).prepare()
    assert _train_indices(loaders_a) == _train_indices(loaders_b)

    loaders_c = build_data(seed=8, sampler={"name": "ClassificationSampler"}).prepare()
    assert _train_indices(loaders_a) != _train_indices(loaders_c)


def _segments(loaders: dict[str, DataLoader]) -> list[tp.Any]:
    """Every segment across the three split loaders."""
    return [s for loader in loaders.values() for s in loader.dataset.segments]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "nan_fraction,min_finite,keeps_poisoned",
    [(1.0, 1.0, False), (0.5, 1.0, False), (0.5, 0.75, False), (0.5, 0.5, True)],
)
def test_segments_dropped_below_min_finite_target_fraction(
    build_data: Callable[..., Data],
    monkeypatch: pytest.MonkeyPatch,
    nan_fraction: float,
    min_finite: float,
    keeps_poisoned: bool,
) -> None:
    target: tp.Any = {"name": "MneRaw", "event_types": "Eeg"}
    segments = _segments(build_data(seed=7, target=target).prepare())
    poisoned = set(sorted({s.start for s in segments})[::2])

    extract = ns.extractors.MneRaw._get_timed_array

    def nan_poisoned(
        self: ns.extractors.MneRaw, event: tp.Any, start: float, duration: float
    ) -> tp.Any:
        out = extract(self, event, start, duration)
        if start in poisoned:
            data = np.array(out.data, copy=True)
            data[..., : round(nan_fraction * data.shape[-1])] = np.nan
            out.data = data
        return out

    monkeypatch.setattr(ns.extractors.MneRaw, "_get_timed_array", nan_poisoned)
    filtered = build_data(
        seed=7, target=target, min_finite_target_fraction=min_finite
    ).prepare()

    kept = {s.start for s in _segments(filtered)}
    assert bool(kept & poisoned) == keeps_poisoned, (
        f"a target labeled over {1 - nan_fraction:.0%} of its frames should "
        f"{'survive' if keeps_poisoned else 'not survive'} min_finite={min_finite}"
    )
    assert {s.start for s in segments} - poisoned <= kept, (
        "dropped segments whose target is finite"
    )


def test_augmentations_run_on_train_split_only(build_data: Callable[..., Data]) -> None:
    neuro: tp.Any = {
        "name": "MneRaw",
        "event_types": "Eeg",
        "batch_transform": [
            {"name": "NoiseInjection", "target_snr_db": 6.0},
            {
                "name": "BraindecodeAugmentation",
                "augmentation": "GaussianNoise",
                "kwargs": {"probability": 1.0, "std": 1.0},
            },
        ],
    }
    loaders = build_data(seed=0, neuro=neuro).prepare()
    transforms = {
        split: loader.dataset.extractors["neuro"].batch_transform  # type: ignore[attr-defined]
        for split, loader in loaders.items()
    }
    assert isinstance(transforms["train"], ns.Chain)
    for split in ("val", "test"):
        assert transforms[split].target_snr_db == 6.0, transforms[split]


def _study_with(build_data: Callable[..., Data], **steps: tp.Any) -> dict[str, tp.Any]:
    """The fixture's study as a chain, with ``steps`` appended after the source."""
    study = build_data(seed=7).study
    infra = {"backend": "Cached", "folder": study.path / "cache"}  # type: ignore[attr-defined]
    source = {"name": "Test2024Eeg", "path": study.path, "infra": infra}  # type: ignore[attr-defined]
    return {"source": source, **steps}


def test_train_fraction_of_labelled_data(build_data: Callable[..., Data]) -> None:
    subsample = {"name": "SubsampleTrainVal", "fraction": 0.5, "min_val_units": 1}
    full = build_data(seed=7).prepare()
    study = _study_with(build_data, subsample=subsample)
    frac = build_data(seed=7, study=study).prepare()
    sizes = {s: (len(full[s].dataset), len(frac[s].dataset)) for s in full}  # type: ignore[arg-type]
    assert sizes["train"][1] < sizes["train"][0] and sizes["val"][1] < sizes["val"][0]
    assert sizes["test"][0] == sizes["test"][1]


def test_min_samples_sampler(build_data: Callable[..., Data]) -> None:
    n_train = len(build_data(seed=7).prepare()["train"].dataset)  # type: ignore[arg-type]
    floor = {"name": "MinSamplesSampler", "min_samples": 3 * n_train + 1}
    counts = np.bincount(_train_indices(build_data(seed=7, sampler=floor).prepare()))
    assert counts.sum() == 3 * n_train + 1
    assert counts.max() - counts.min() <= 1, f"not drawn in whole passes: {counts}"
    weighted = {**floor, "sampler": {"name": "ClassificationSampler"}}
    sampler = build_data(seed=7, sampler=weighted).prepare()["train"].sampler
    assert isinstance(sampler, torch.utils.data.WeightedRandomSampler)
    assert sampler.num_samples == 3 * n_train + 1
    large = {"name": "MinSamplesSampler", "min_samples": n_train}
    assert _train_indices(build_data(seed=7, sampler=large).prepare()) == (
        _train_indices(build_data(seed=7).prepare())
    ), "a large enough train split is not drawn as without the sampler"


def test_noise_degrades_every_split(build_data: Callable[..., Data]) -> None:
    noise = {"name": "NoiseInjection", "target_snr_db": 6.0}
    clean = build_data(seed=7, train_shuffle=False).prepare()
    neuro = {"name": "MneRaw", "event_types": "Eeg", "batch_transform": noise}
    noisy = build_data(seed=7, train_shuffle=False, neuro=neuro).prepare()
    for split in ("train", "val", "test"):
        x = next(iter(clean[split])).data["neuro"]
        diff = next(iter(noisy[split])).data["neuro"] - x
        snr = 10 * torch.log10(x.pow(2).mean() / diff.pow(2).mean())
        assert abs(snr.item() - 6.0) < 0.5, (split, snr)
        again = next(iter(noisy[split])).data["neuro"]
        torch.testing.assert_close(again, x + diff, msg="noise not frozen per segment")


def test_channel_subset_keeps_uniform_channels_of_every_field(
    build_data: Callable[..., Data],
) -> None:
    full = build_data(seed=7, train_shuffle=False).prepare()
    subset = {"name": "ChannelSubset", "n": 4}
    positions = {"name": "ChannelPositions", "batch_transform": subset}
    loaders = build_data(
        seed=7, train_shuffle=False, channel_positions=positions
    ).prepare()
    dataset = loaders["train"].dataset
    assert isinstance(dataset, ChannelSubsetDataset)
    names = dataset.ch_names
    assert names is not None and dataset.width == len(names) == 4
    channels = full["train"].dataset.extractors["neuro"]._channels  # type: ignore[attr-defined]
    rows = [channels[name] for name in names]
    assert rows == sorted(rows), "slot order"
    for split in ("train", "val", "test"):
        full_batch = next(iter(full[split])).data
        batch = next(iter(loaders[split])).data
        for key in ("neuro", "channel_positions"):
            torch.testing.assert_close(batch[key], full_batch[key][:, rows])
    # the 4 sites spread over the montage: one per quadrant around its center
    xy = full_batch["channel_positions"][0]
    quadrants = {tuple((p > xy.mean(dim=0)).tolist()) for p in xy[rows]}
    assert len(quadrants) == 4, names
    neuro, target = get_neuro_and_targets_from_dataset(dataset)
    assert neuro.shape[1] == 4, "the fit-once baselines get the kept channels"
    torch.testing.assert_close(get_targets_from_dataset(dataset), target)


@pytest.mark.parametrize(
    "config",
    [
        {"normalize": None},
        {"normalize": "center_and_scale", "factor": 10.0},
        {"n_spatial_dims": 3},
        {"n_spatial_dims": 3, "normalize": None},
    ],
)
def test_channel_subset_ignores_the_positions_config(
    build_data: Callable[..., Data], config: dict[str, tp.Any]
) -> None:
    subset = {"name": "ChannelSubset", "n": 4}
    names = []
    for positions in ({}, config):
        positions = {"name": "ChannelPositions", "batch_transform": subset, **positions}
        loader = build_data(seed=7, channel_positions=positions).prepare()["train"]
        names.append(tp.cast(ChannelSubsetDataset, loader.dataset).ch_names)
    assert names[0] == names[1], "every model gets the same channels"


def test_channel_subset_is_explicit_picks(build_data: Callable[..., Data]) -> None:
    full = build_data(seed=7).prepare()["test"]
    picks = tuple(full.dataset.extractors["neuro"]._channels)[:2]  # type: ignore[attr-defined]
    neuro = {"name": "MneRaw", "event_types": "Eeg", "picks": picks}
    sub = build_data(seed=7, neuro=neuro).prepare()["test"]
    rows = [full.dataset.extractors["neuro"]._channels[c] for c in picks]  # type: ignore[attr-defined]
    full_batch, sub_batch = next(iter(full)).data, next(iter(sub)).data
    assert sub_batch["channel_positions"].shape[1] == 2
    torch.testing.assert_close(sub_batch["neuro"], full_batch["neuro"][:, rows])


def test_get_default_dataloaders(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Data] = []
    expected_loaders: dict[str, DataLoader] = {}

    def fake_prepare(self: Data) -> dict[str, DataLoader]:
        captured.append(self)
        return expected_loaders

    monkeypatch.setattr(Data, "prepare", fake_prepare)
    overrides: dict[str, tp.Any] = {"neuro.frequency": 60.0}
    loaders = get_default_dataloaders(
        "eeg",
        "audiovisual_stimulus",
        batch_size=8,
        **overrides,
    )
    assert loaders is expected_loaders
    cfg = captured[-1]
    target: tp.Any = cfg.target
    assert cfg.trigger_event_type == "Stimulus", "the task config must win over base"
    assert target.event_field == "description", "the task's =replace= target"
    assert cfg.batch_size == 8, "the kwarg must override the base default"
    assert cfg.neuro.frequency == 60.0, "the dotted override (base default 120)"
    get_default_dataloaders("eeg", "motor_imagery", dataset="_schalk2004bci2000")
    study: tp.Any = captured[-1].study
    assert type(study.steps["source"]).__name__ == "Schalk2004Bci2000"


@pytest.mark.parametrize(
    "task,dataset",
    [
        ("motor_imgery", None),
        ("all", None),  # aggregate: only the CLI expands it
        ("motor_imagery", "schalk2004"),
    ],
)
def test_get_default_dataloaders_rejects_unknown_inputs(
    task: str, dataset: str | None
) -> None:
    with pytest.raises(ValueError, match="Unknown"):
        get_default_dataloaders("eeg", task, dataset=dataset)


def test_cross_validation_folds_hold_out_each_subject(
    build_data: Callable[..., tp.Any], test2024eeg_path: tp.Any
) -> None:
    source = {"name": "Test2024Eeg", "path": test2024eeg_path}
    tested: list[str] = []
    for fold in range(3):
        split = {"name": "CrossValidationSplit", "fold": fold, "event_types": "Word"}
        loaders = build_data(seed=0, study={"source": source, "split": split}).prepare()
        subjects = {name: set(loaders[name].dataset.triggers.subject) for name in loaders}
        assert len(subjects["test"]) == 1 and not subjects["test"] & subjects["train"]
        tested += subjects["test"]
    assert len(set(tested)) == 3


def test_neuro_variants_preprocess_the_same_windows(
    build_data: Callable[..., Data],
) -> None:
    neuro = {"name": "EegExtractor", "frequency": 100.0}
    data = build_data(seed=33, neuro=neuro, neuro_variants={"slow": {"frequency": 50.0}})
    batch = next(iter(data.prepare()["train"]))
    variants = batch_neuro_variants(batch.data)
    assert list(variants) == ["slow"]
    fast, slow = batch.data["neuro"], variants["slow"]
    assert slow.shape[:2] == fast.shape[:2] and 2 * slow.shape[-1] == fast.shape[-1]
    (variant,) = data._variant_extractors.values()
    assert variant.model_dump() == {**data.neuro.model_dump(), "frequency": 50.0}
    augmented = {
        **neuro,
        "batch_transform": {"name": "NoiseInjection", "target_snr_db": 6.0},
    }
    with pytest.raises(ValueError, match="batch_transform"):
        build_data(seed=33, neuro=augmented, neuro_variants={"slow": {"frequency": 50.0}})
