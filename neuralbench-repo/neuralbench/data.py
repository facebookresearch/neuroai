# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import typing as tp

import numpy as np
import torch
from exca import ConfDict
from pydantic import Field, model_validator
from torch.utils.data import DataLoader
from tqdm import tqdm

import neuralset as ns
from neuralset.extractors.batch_transforms import BraindecodeAugmentation

from .config_manager import _ensure_initialized
from .experiment_config import merge_task_config
from .extractors import TriggerChannelIeeg, follow_trigger_channel
from .registry import _validate_inputs
from .samplers import BaseSampler
from .transforms import _chained, _steps, with_channel_subset
from .utils import finite_target_fraction, seed_worker

LOGGER = logging.getLogger(__name__)


def _without_augmentations(
    extractor: ns.extractors.BaseExtractor,
) -> ns.extractors.BaseExtractor:
    """Copy of ``extractor`` whose batch transform skips augmentations, which
    should only run on the train split."""
    steps = _steps(extractor.batch_transform)
    kept = [s for s in steps if not isinstance(s, BraindecodeAugmentation)]
    if len(kept) == len(steps):
        return extractor
    return extractor.model_copy(update={"batch_transform": _chained(kept)})


#: Per-channel fields of :class:`Data`, passed to models whose ``forward`` names them
CHANNEL_FEATURES = ("channel_types", "channel_regions", "channel_spectra")
#: Fields of :class:`Data` extracting a model input besides ``neuro``, which
#: ``Data.dont_include`` can withhold
MODEL_INPUTS = ("channel_positions", *CHANNEL_FEATURES, "sample_times")
NEURO_VARIANT_PREFIX = "neuro_variant_"


def batch_neuro_variants(data: tp.Mapping[str, tp.Any]) -> dict[str, tp.Any]:
    """The :attr:`Data.neuro_variants` fields of a batch's ``data``, by name."""
    return {
        key.removeprefix(NEURO_VARIANT_PREFIX): value
        for key, value in data.items()
        if key.startswith(NEURO_VARIANT_PREFIX)
    }


class Data(ns.BaseModel):
    """Create dataloaders for brain-modeling experiments."""

    study: ns.Step
    neuro: ns.extractors.BaseExtractor
    # name -> updates of neuro's fields, for models whose forward takes neuro_variants
    neuro_variants: dict[str, dict[str, tp.Any]] = {}
    target: ns.extractors.BaseExtractor
    channel_positions: ns.extractors.ChannelPositions | None = None
    channel_types: ns.extractors.ChannelType | None = None
    channel_regions: ns.extractors.ChannelRegions | None = None
    channel_spectra: ns.extractors.ChannelSpectra | None = None
    sample_times: ns.extractors.SampleTimes | None = None  # fMRI only
    # Model inputs (``MODEL_INPUTS``) the task withholds, whatever the model or device
    # configs set: e.g. the atlas region of a contact whose lobe is the target
    dont_include: list[str] = []
    # Segments
    trigger_event_type: str | list[str]
    start: float = -0.5
    duration: float | None = 3
    stride: float | None = None
    stride_drop_incomplete: bool = True
    # Drop segments missing an event for one of the extractors, rather than
    # extracting an invalid target for them.
    drop_incomplete: bool = False
    # Targets are NaN wherever the label is invalid (emg/pose IK failures). 1.0 drops
    # any segment holding one, which ``BrainModule`` would otherwise mask frame by frame.
    min_finite_target_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    # Dataloaders
    sampler: BaseSampler | None = None
    batch_size: int = 64
    # Validation and test batch sizes; None uses batch_size.
    val_batch_size: int | None = None
    test_batch_size: int | None = None
    # Unshuffled order is by timeline then time; train_shuffle is ignored with a sampler.
    train_shuffle: bool = True
    val_shuffle: bool = False
    test_shuffle: bool = False
    num_workers: int = 0
    drop_last: bool = False
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int | None = None
    seed: int | None = None
    # Extra batch fields of group ids, e.g. stimulus_id for RetrievalSetMetric
    group_ids: dict[str, ns.extractors.BaseExtractor] = {}
    # Others
    summary_columns: list[str] = []

    _group_extractors: dict[str, ns.extractors.BaseExtractor] = {}
    _variant_extractors: dict[str, ns.extractors.BaseExtractor] = {}

    @model_validator(mode="before")
    @classmethod
    def _withhold_inputs(cls, config: tp.Any) -> tp.Any:
        """Unset the extractors ``dont_include`` names, so they are never built."""
        withheld = config.get("dont_include") if isinstance(config, dict) else None
        if not withheld:
            return config
        if unknown := sorted(set(withheld) - set(MODEL_INPUTS)):
            raise ValueError(
                f"data.dont_include takes model inputs among {MODEL_INPUTS}, "
                f"got {unknown}"
            )
        return {**config, **dict.fromkeys(withheld)}

    def model_post_init(self, __context):
        super().model_post_init(__context)
        if self.sample_times is not None and not isinstance(
            self.neuro, ns.extractors.FmriExtractor
        ):
            raise ValueError(
                "data.sample_times reads the samples of an FmriExtractor, got "
                f"data.neuro={type(self.neuro).__name__}"
            )
        self._group_extractors = {
            f"{field}_id": ns.extractors.LabelEncoder(
                event_types=self.neuro.event_types,
                event_field=field,
                return_one_hot=False,
            )
            for field in ["subject", "timeline"]
        }
        taken = {
            "neuro",
            "target",
            "channel_positions",
            *CHANNEL_FEATURES,
            "sample_times",
            *self._group_extractors,
        }
        if clash := taken & set(self.group_ids):
            raise ValueError(f"data.group_ids {sorted(clash)} are built-in batch fields")
        self._group_extractors.update(self.group_ids)
        if self.neuro_variants and self.neuro.batch_transform is not None:
            raise ValueError(
                "data.neuro_variants would not get data.neuro's batch_transform "
                f"{self.neuro.batch_transform!r}: unset one of them"
            )
        self._variant_extractors = {}
        for name, updates in self.neuro_variants.items():
            config = ConfDict(self.neuro.model_dump())
            config.update(updates)
            variant = type(self.neuro).model_validate(dict(config))
            self._variant_extractors[f"{NEURO_VARIANT_PREFIX}{name}"] = variant

    @property
    def group_fields(self) -> list[str]:
        """Batch fields holding each window's group id, e.g. ``subject_id``."""
        return list(self._group_extractors)

    def prepare(self) -> dict[str, DataLoader]:
        """Load events, build extractors, segment data and return train/val/test DataLoaders.

        Returns
        -------
        dict with keys ``"train"``, ``"val"``, ``"test"`` mapping to
        :class:`~torch.utils.data.DataLoader` instances.
        """
        events = self.study.run()
        if "split" not in events.columns:
            LOGGER.error(
                "No `split` column found in events. Make sure splits are defined in the study, "
                "or use an events transform (`neuralset.events.transforms`) to add them."
            )

        summary_columns = ["index", "subject"] + self.summary_columns + ["timeline"]
        summary_df = (
            events.reset_index()
            .groupby(["study", "split", "type"], dropna=False)[summary_columns]
            .nunique()
        )
        LOGGER.info("Dataset summary:\n%s", summary_df.to_string())

        extractors = {
            "neuro": self.neuro,
            **self._variant_extractors,
            "target": self.target,
            **self._group_extractors,
        }
        if isinstance(self.neuro, (ns.extractors.MneRaw, ns.extractors.SpikesExtractor)):
            # Prepare the neuro extractor first because the channel positions depend on it
            self.neuro.prepare(events)
            channels = self.neuro._channels
            assert channels is not None
            LOGGER.info(
                f"Found {len(channels)} different channels: {list(channels.keys())}"
            )
            for name in ("channel_positions", *CHANNEL_FEATURES):
                per_channel = getattr(self, name)
                if per_channel is not None:
                    if isinstance(self.neuro, TriggerChannelIeeg):
                        per_channel = follow_trigger_channel(per_channel)
                    extractors[name] = per_channel.build(self.neuro)
        if self.sample_times is not None:
            fmri = tp.cast(ns.extractors.FmriExtractor, self.neuro)
            extractors["sample_times"] = self.sample_times.build(fmri)

        trigger_event_type = (
            [self.trigger_event_type]
            if isinstance(self.trigger_event_type, str)
            else self.trigger_event_type
        )
        segmenter = ns.dataloader.Segmenter(
            start=self.start,
            duration=self.duration,
            trigger_query=f"type in {trigger_event_type}",
            stride=self.stride,
            stride_drop_incomplete=self.stride_drop_incomplete,
            drop_incomplete=self.drop_incomplete,
            extractors=extractors,  # type: ignore[arg-type]
        )
        dataset = segmenter.apply(events)
        dataset.prepare()
        dataset = with_channel_subset(dataset)

        if self.min_finite_target_fraction is not None:
            keep = (
                finite_target_fraction(
                    dataset, self.target, self.batch_size, self.num_workers
                )
                >= self.min_finite_target_fraction
            )
            LOGGER.info(
                "Dropping %d/%d segments with under %.0f%% of their frames labeled",
                len(keep) - int(keep.sum()),
                len(keep),
                100 * self.min_finite_target_fraction,
            )
            dataset = dataset.select(keep)

        # One RNG stream per consumer (each split's loader, the train sampler): a
        # loader draws its workers' seeds from its generator at every iteration, so
        # a shared one would tie the train shuffle to how often val/test are run.
        loader_gens: dict[str, torch.Generator | None]
        sampler_gen: torch.Generator | None
        worker_init_fn: tp.Callable[[int], None] | None
        if self.seed is None:
            LOGGER.info(
                "Data.seed=None; dataloader shuffling and weighted sampling "
                "will follow the caller's global torch RNG state."
            )
            loader_gens = {"train": None, "val": None, "test": None}
            sampler_gen = None
            worker_init_fn = None
        else:
            train_state, sampler_state, val_state, test_state = np.random.SeedSequence(
                self.seed
            ).generate_state(4)
            loader_gens = {
                "train": torch.Generator().manual_seed(int(train_state)),
                "val": torch.Generator().manual_seed(int(val_state)),
                "test": torch.Generator().manual_seed(int(test_state)),
            }
            sampler_gen = torch.Generator().manual_seed(int(sampler_state))
            worker_init_fn = seed_worker

        # Create the dataloaders
        loaders = {}
        batch_sizes = {
            "train": self.batch_size,
            "val": self.val_batch_size or self.batch_size,
            "test": self.test_batch_size or self.batch_size,
        }
        shuffles = {
            "train": self.train_shuffle,
            "val": self.val_shuffle,
            "test": self.test_shuffle,
        }
        for split in tqdm(["train", "val", "test"], desc="Preparing segments"):
            split_dataset = dataset.select(dataset.triggers.split == split)
            if split != "train":
                split_dataset.extractors = {
                    name: _without_augmentations(ext)
                    for name, ext in split_dataset.extractors.items()
                }
            LOGGER.info(f"# {split} segments: {len(split_dataset)} \n")

            sampler: torch.utils.data.Sampler | None = None
            if split == "train" and self.sampler is not None:
                sampler = self.sampler.build(split_dataset, generator=sampler_gen)

            persistent_workers = self.persistent_workers and self.num_workers > 0
            loaders[split] = DataLoader(
                split_dataset,
                collate_fn=split_dataset.collate_fn,
                batch_size=batch_sizes[split],
                shuffle=shuffles[split] and sampler is None,
                sampler=sampler,
                num_workers=self.num_workers,
                drop_last=self.drop_last and split == "train",
                pin_memory=self.pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
                generator=loader_gens[split],
                worker_init_fn=worker_init_fn,
            )

        return loaders


def get_default_dataloaders(
    device: str, task: str, *, dataset: str | None = None, **overrides: tp.Any
) -> dict[str, DataLoader]:
    """Return the train/val/test DataLoaders for a task's default data config.

    The dataloaders match those of a non-debug benchmark run for the same
    task, except for model-specific preprocessing: model configs override
    ``data.neuro`` (sampling frequency, filters, clamping) and, for some
    models, ``data.channel_positions``, and those overrides are not applied
    here.

    Parameters
    ----------
    device
        Brain recording device (``"eeg"``, ``"meg"``, ``"fmri"``, ...).
    task
        Single task name, e.g. ``"motor_imagery"``.
    dataset
        Dataset variant from the task's ``datasets/`` directory. ``None`` uses
        the study of the task config.
    **overrides
        Overrides for the ``data`` config, as dotted paths, e.g.
        ``batch_size=8`` or ``**{"neuro.frequency": 60.0}``.

    Returns
    -------
    dict with keys ``"train"``, ``"val"``, ``"test"`` mapping to
    :class:`~torch.utils.data.DataLoader` instances.

    Examples
    --------
    Extraction inherits the benchmark infra, which submits SLURM jobs where a
    cluster is available. To extract in-process instead:

    >>> loaders = get_default_dataloaders(
    ...     "eeg", "audiovisual_stimulus", **{"neuro.infra.cluster": None}
    ... )
    """
    _validate_inputs(device, task, model=None, downstream_wrapper=None, allow_all=False)
    _ensure_initialized()
    data_config = merge_task_config(device, task, dataset)["data"]
    data_config.update(overrides)
    return Data(**data_config).prepare()
