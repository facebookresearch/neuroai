# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Main experiment classes for ``neuraltrain.pretrain``.

- ``Data`` configures dicts of neuro and stimulus extractors and builds
  DataLoaders (adapted from TRIBE v2's loader to the joint-modeling setup).
- ``PretrainingExperiment`` wires the data, the
  :class:`~neuraltrain.pretrain.model.PretrainedModel` and the masked-reconstruction
  training loop.
"""

import gc
import logging
import os
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import torch
import yaml
from exca import TaskInfra
from torch.utils.data import DataLoader

import neuralset as ns
from neuralset.events.utils import standardize_events
from neuraltrain.optimizers.base import BaseOptimizer
from neuraltrain.utils import BaseExperiment, WandbLoggerConfig

from . import segmenter
from .callbacks import CallbackConfig
from .dataloader import ForkSafeDataLoader, PackingCollate, unpacked
from .model import PretrainedModel, PretrainedModule
from .pl_module import PretrainingModule
from .sampling import Sampling
from .tokenizer import (  # noqa: F401  (register tokenizers)
    Tokenizer,
    position_extractor_key,
)
from .transforms import *  # noqa
from .utils import FeatureSpec

LOGGER = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(
    logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S")
)
if not LOGGER.handlers:
    LOGGER.addHandler(_handler)
LOGGER.setLevel(logging.INFO)


class Data(pydantic.BaseModel):
    """Configure extractors and build DataLoaders for joint modeling."""

    model_config = pydantic.ConfigDict(extra="forbid")

    study: ns.Step
    segmenter: ns.Segmenter
    batch_size: int = 64
    eval_batch_size: int | None = pydantic.Field(default=None, ge=1)
    num_workers: int | None = None
    # Workers of the non-train loaders (defaults to ``num_workers``).
    eval_num_workers: int | None = None
    # When True, ``get_loaders`` also builds a ``test`` DataLoader from the
    # ``test`` split (the study's events must carry a ``test`` split for this to
    # yield anything). ``train`` / ``val`` are always built.
    include_test: bool = False
    # Draw the train and val windows with a share per group (e.g. study) instead
    # of shuffling them in their natural proportions.
    sampling: Sampling | None = None

    def get_events(self) -> pd.DataFrame:
        """Build the (standardized) events dataframe from the configured study."""
        # ``study.run()`` already returns fully coerced events (every study step
        # uses the ``ValidatedParquet`` cache handler, which standardizes on
        # dump/load), so re-running the pydantic per-row round-trip here is pure
        # waste -- ~49 s on TUAB's 70k chunk events vs ~0.1 s with auto_fill off.
        return standardize_events(self.study.run(), auto_fill=False)

    @staticmethod
    def _log_dataset_summary(events: pd.DataFrame) -> None:
        """Log a per-(study, split, type) summary of the events dataframe.

        Adapted from ``neuralbench.data.Data.prepare``: for every
        ``(study, split, type)`` group it reports the number of events plus the
        number of unique subjects / sessions / runs / timelines, which is a
        cheap sanity check that the study loaded and split as expected. A last
        ``total`` row counts each of them once over the whole dataframe.
        """
        group_cols = [c for c in ("study", "split", "type") if c in events.columns]
        if not group_cols:
            LOGGER.info(
                "Dataset: %d events (no study/split/type columns to summarize).",
                len(events),
            )
            return
        count_cols = [
            c for c in ("subject", "session", "run", "timeline") if c in events.columns
        ]
        grouped = events.groupby(group_cols, dropna=False)
        summary = (
            grouped[count_cols].nunique()
            if count_cols
            else pd.DataFrame(index=grouped.size().index)
        )
        summary.insert(0, "n_events", grouped.size())
        # session/run labels (e.g. "1") repeat across subjects
        nested = [c for c in ("subject", "session", "run") if c in count_cols]
        total = {"n_events": len(events)}
        for col in count_cols:
            keys = nested[: nested.index(col) + 1] if col in nested else [col]
            total[col] = len(events[keys].dropna().drop_duplicates())
        key = ("total", *[""] * (len(group_cols) - 1))
        summary.loc[key if len(key) > 1 else key[0], :] = pd.Series(total)
        LOGGER.info(
            "Dataset summary (n_events + unique counts by %s):\n%s",
            group_cols,
            summary.astype(int).to_string(),  # the added row upcasts to float
        )

    def _build_dataset(self, events: pd.DataFrame | None = None) -> ns.SegmentDataset:
        """Build the segmented dataset and warm its extractor caches."""
        if events is None:
            events = self.get_events()
        else:
            events = standardize_events(events)
        self._log_dataset_summary(events)
        full_dataset = self.segmenter.apply(events)
        full_dataset.prepare()
        return full_dataset

    def prepare(self, events: pd.DataFrame | None = None) -> None:
        """Warm the study / extractor caches without building DataLoaders.

        Runs the same events build + segment ``prepare`` as :meth:`get_loaders`,
        but skips loader construction so it can run as a cheap, GPU-free
        preprocessing job ahead of training. When ``study.timelines.infra`` and
        the extractor ``infra`` are SLURM-backed, both the timelines build and the
        extractor preprocessing fan out across SLURM jobs; the subsequent training
        run then reads the warm cache back instead of recomputing.
        """
        self._build_dataset(events)

    @staticmethod
    def _trigger_columns(dataset: ns.SegmentDataset, columns: list[str]) -> pd.DataFrame:
        """``columns`` of every segment's trigger. Cheaper than
        ``dataset.triggers`` on millions of windows, which share a few triggers."""
        triggers, inverse = dataset.segments.unique_triggers()
        records = [t.to_dict() for t in triggers]
        rows = [[r.get(c) for c in columns] for r in records]
        return pd.DataFrame(rows, columns=columns).iloc[inverse].reset_index(drop=True)

    def get_loaders(
        self,
        events: pd.DataFrame | None = None,
        n_epochs: int | None = None,
    ) -> dict[str, DataLoader]:
        """``n_epochs``: the run's, for the passes over the run that ``sampling`` logs."""
        full_dataset = self._build_dataset(events)
        sampling, shares = self.sampling, None
        columns = ["split"]
        if sampling is not None:
            columns += [sampling.group_by]
        triggers = self._trigger_columns(full_dataset, columns)
        split_col = triggers["split"]
        if sampling is not None:
            groups = triggers[sampling.group_by]
            shares = sampling.shares(groups[split_col == "train"], n_epochs)

        splits = ["train", "val"] + (["test"] if self.include_test else [])
        required = {"train", "val"}
        loaders: dict[str, DataLoader] = {}
        for split in splits:
            indices = split_col == split
            n_examples = int(indices.sum())
            LOGGER.info("# %s examples (segments): %d", split, n_examples)
            if n_examples == 0:
                if split in required:
                    raise ValueError(
                        f"Required split {split!r} has no examples; check the "
                        "study's split definition (e.g. SplitEvents ratios) and "
                        "query."
                    )
                LOGGER.warning(
                    "Optional split %r has no examples; skipping its DataLoader.",
                    split,
                )
                continue
            dataset = full_dataset.select(indices)
            order: dict[str, tp.Any] = {"shuffle": split == "train"}
            if sampling is not None and shares is not None and split in required:
                order = {"sampler": sampling.build(groups[indices], shares, split)}
            collate = (
                dataset.packed_collate_fn
                if isinstance(dataset, segmenter.DeviceSegmentDataset)
                else dataset.collate_fn
            )
            num_workers = (
                self.num_workers
                if split == "train" or self.eval_num_workers is None
                else self.eval_num_workers
            )
            if num_workers is None:
                raise ValueError("data.num_workers needs to be specified")
            dataloader = ForkSafeDataLoader(
                dataset,
                collate_fn=PackingCollate(collate),
                **order,
                pin_memory=torch.cuda.is_available(),
                num_workers=num_workers,
                batch_size=(
                    self.batch_size
                    if split == "train"
                    else self.eval_batch_size or self.batch_size
                ),
            )
            loaders[split] = dataloader

        return loaders

    # -- feature specs -----------------------------------------------------
    @staticmethod
    def _extractor_frequency(extractor: ns.BaseExtractor) -> float | None:
        frequency = getattr(extractor, "_effective_frequency", None)
        if frequency is None:
            frequency = getattr(extractor, "frequency", None)
        if frequency is None or frequency == "native":
            return None
        frequency = float(frequency)
        return frequency if frequency > 0 else None

    def infer_feature_specs(self, batch: tp.Any) -> dict[str, FeatureSpec]:
        """Infer :class:`FeatureSpec` for every present feature from a probe batch."""
        specs: dict[str, FeatureSpec] = {}
        for name, extractor in self.segmenter.extractors.items():
            if name not in batch.data:
                continue
            data = batch.data[name]
            frequency = self._extractor_frequency(extractor)
            if isinstance(extractor, ns.extractors.LabelEncoder):
                inferred_classes = (
                    int(data.shape[1]) if data.ndim >= 2 else int(data.max()) + 1
                )
                n_classes = getattr(extractor, "_n_classes", 0) or inferred_classes
                specs[name] = FeatureSpec(
                    kind="categorical",
                    in_dim=int(n_classes),
                    static=data.ndim == 1,
                    shape=tuple(int(s) for s in data.shape[1:]),
                    frequency=frequency,
                )
            else:
                if data.ndim == 4:  # (B, L, D, T)
                    num_layers, feat_dim = data.shape[1], data.shape[2]
                elif data.ndim == 3:  # (B, D, T)
                    num_layers, feat_dim = 1, data.shape[1]
                else:  # (B, T) or (B,)
                    num_layers, feat_dim = 1, 1
                specs[name] = FeatureSpec(
                    kind="continuous",
                    in_dim=int(num_layers * feat_dim),
                    static=data.ndim == 1,
                    shape=tuple(int(s) for s in data.shape[1:]),
                    frequency=frequency,
                    parts=self._parts(extractor, batch),
                )
        return specs

    @staticmethod
    def _parts(extractor: ns.BaseExtractor, batch: tp.Any) -> tuple[int, ...] | None:
        """Channel widths of the sub-extractors of a concatenating
        ``AggregatedExtractor``, read on the batch's first segment."""
        aggregated = ns.extractors.AggregatedExtractor
        if (
            not isinstance(extractor, aggregated)
            or extractor.extractor_aggregation != "cat"
        ):
            return None
        segment = batch.segments[0]
        window = {"start": segment.start, "duration": segment.duration}
        return tuple(
            int(sub(segment.ns_events, trigger=segment.trigger, **window).shape[0])
            for sub in extractor.extractors
        )


class PretrainingExperiment(BaseExperiment):
    """Joint masked-reconstruction experiment."""

    model_config = pydantic.ConfigDict(extra="forbid")

    data: Data
    seed: int | None = 33
    brain_model_config: PretrainedModel
    optim: BaseOptimizer
    monitor: str = "val/loss"
    wandb_config: WandbLoggerConfig | None = None
    accelerator: str = "gpu"
    # Multi-GPU strategy; ``None`` defaults to FSDP when ``gpus_per_node > 1``.
    strategy: str | None = None
    # Lightning precision, e.g. "32-true" (default) or "16-mixed" / "bf16-mixed".
    precision: str = "32-true"
    # Compile each transformer block in place with ``torch.compile`` (fuses kernels;
    # ~1.2-1.5x on transformers). ``compile_mode`` is passed straight through, e.g.
    # "default", "reduce-overhead", or "max-autotune".
    compile_model: bool = False
    compile_mode: str = "default"
    n_epochs: int | None = 10
    max_steps: int = -1
    patience: int | None = None
    limit_train_batches: int | None = None
    limit_val_batches: int | None = None
    limit_test_batches: int | None = None
    accumulate_grad_batches: int = 1
    # Lightning grad-norm clipping; ``None`` disables.
    gradient_clip_val: float | None = None
    enable_progress_bar: bool = True
    log_every_n_steps: int | None = None
    fast_dev_run: bool = False
    # Lightning profiler, e.g. "simple": time per hook, incl. waiting for batches
    profiler: str | None = None
    save_checkpoints: bool = True
    checkpoint_filename: str = "best"
    checkpoint_path: str | None = None
    load_checkpoint: bool = True
    test_only: bool = False
    # Final testing defaults to the best ``monitor`` checkpoint of this fit
    # (needs ``save_checkpoints``); "last" uses the end-of-training weights.
    test_checkpoint: tp.Literal["last", "best"] = "best"

    # Opt-in callbacks (W&B monitors, StimulusDropout; see callbacks.py).
    callbacks: list[CallbackConfig] = pydantic.Field(  # type: ignore[pydantic-alias]
        default=[], validation_alias=pydantic.AliasChoices("callbacks", "monitoring")
    )

    _trainer: tp.Any = None
    _model: tp.Any = None
    _logger: tp.Any = None

    infra: TaskInfra = TaskInfra(version="1")

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        extractors: dict[str, ns.BaseExtractor] = {}

        def add_extractor(name: str, extractor: ns.BaseExtractor) -> None:
            existing = extractors.get(name)
            if existing is not None and (
                existing.model_dump(mode="json") != extractor.model_dump(mode="json")
            ):
                raise ValueError(
                    f"generated extractor key {name!r} has conflicting configs"
                )
            extractors[name] = extractor

        for name, tokenizer in self.brain_model_config.tokenizers.items():
            add_extractor(name, tokenizer.extractor)
            for dim, patchifier in tokenizer.patchifiers.items():
                if patchifier.position_extractor is not None:
                    add_extractor(
                        position_extractor_key(name, dim),
                        patchifier.position_extractor,
                    )

        for name, extractor in extractors.items():
            existing = self.data.segmenter.extractors.get(name)
            if existing is not None and (
                existing.model_dump(mode="json") != extractor.model_dump(mode="json")
            ):
                raise ValueError(
                    f"extractor {name!r} is defined both on data.segmenter and "
                    "brain_model_config tokenizers/patchifiers with different configs"
                )
            self.data.segmenter.extractors[name] = extractor
        if self.infra.folder is None:
            raise ValueError("infra.folder needs to be specified to save results.")
        if self.test_checkpoint == "best" and (
            self.test_only or not self.save_checkpoints
        ):
            raise ValueError(
                'test_checkpoint="best" requires save_checkpoints=True and '
                "test_only=False"
            )
        if self.data.sampling is not None and self.limit_train_batches is not None:
            raise ValueError(
                "data.sampling sets the epoch length: set data.sampling.train_samples "
                "instead of limit_train_batches"
            )
        if self.infra.gpus_per_node is None:
            raise ValueError("infra.gpus_per_node needs to be specified")
        self.infra.tasks_per_node = self.infra.gpus_per_node
        self.infra.slurm_use_srun = self.infra.gpus_per_node > 1
        if self.accumulate_grad_batches > 1:
            self.data.batch_size //= self.accumulate_grad_batches
        if self.data.batch_size < 1:
            raise ValueError(
                "per-device batch_size is 0 after dividing by "
                f"accumulate_grad_batches={self.accumulate_grad_batches}; "
                "increase data.batch_size or reduce accumulation."
            )

    def _get_checkpoint_path(self) -> Path | None:
        if self.checkpoint_path:
            path = Path(self.checkpoint_path)
            assert path.exists(), f"Checkpoint {path} does not exist."
            return path
        assert self.infra.folder is not None
        path = Path(self.infra.folder) / "last.ckpt"
        return path if path.exists() else None

    def _init_module(self, model: PretrainedModule) -> PretrainingModule:
        checkpoint_path = self._get_checkpoint_path()
        if self.load_checkpoint and checkpoint_path is not None:
            LOGGER.info("Loading model from %s", checkpoint_path)
            return PretrainingModule.load_from_checkpoint(
                checkpoint_path,
                map_location="cpu",  # saved from cuda:0: every rank would load it there
                strict=False,
                model=model,
                optim_config=self.optim,
                config=self.model_dump(),
            )
        return PretrainingModule(
            model=model,
            optim_config=self.optim,
            config=self.model_dump(),
        )

    def _log_model_summary(
        self, model: PretrainedModule, batch: tp.Any
    ) -> tuple[int, int]:
        """Log a detailed per-layer model summary; return ``(total, trainable)``.

        Mirrors ``neuralbench.model_factory``: a ``torchinfo.summary`` table
        (per-layer output shapes and parameter counts) is logged and the total /
        trainable parameter counts are pushed to the W&B run config. The summary
        forward doubles as a shape check on rank zero; other distributed ranks
        skip it to avoid replicating its host-memory cost.
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if int(os.getenv("SLURM_PROCID", "0")) != 0:
            return total, trainable
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                _ = model(
                    batch,
                    masking={"train": model.config.train_masking},
                )  # shape-check on the real custom batch object
        finally:
            model.train(was_training)
        try:
            from torchinfo import summary

            # No ``input_data``: the joint model consumes a custom ``Batch``
            # object that torchinfo cannot trace for input/output sizes, so we
            # log the per-layer parameter table (structure + counts) rather than
            # forwarding through it.
            model_summary = summary(
                model,
                row_settings=("hide_recursive_layers",),
                verbose=0,
            )
            LOGGER.info("Model summary:\n%s", model_summary)
            total = int(model_summary.total_params)
            trainable = int(model_summary.trainable_params)
        except Exception as exc:  # torchinfo is best-effort; never fail the run
            LOGGER.warning(
                "torchinfo summary failed (%s); falling back to parameter counts.",
                exc,
            )
        LOGGER.info("Parameters: total=%d, trainable=%d", total, trainable)
        experiment = getattr(self._logger, "experiment", None)
        if experiment is not None and hasattr(experiment, "config"):
            try:
                experiment.config["n_total_params"] = total
                experiment.config["n_trainable_params"] = trainable
            except Exception:  # e.g. read-only config in a DDP child process
                pass
        return total, trainable

    def _log_run_start(self, ckpt_path: Path | None) -> None:
        """Log clearly whether the run resumes from a checkpoint or starts fresh."""
        if ckpt_path is None:
            reason = (
                "load_checkpoint=False"
                if not self.load_checkpoint
                else f"no checkpoint found under {self.infra.folder}"
            )
            LOGGER.info("=== Starting run FROM SCRATCH (%s) ===", reason)
        elif self.checkpoint_path:
            LOGGER.info(
                "=== RESUMING from EXPLICIT checkpoint %s "
                "(trainer state + weights restored) ===",
                ckpt_path,
            )
        else:
            LOGGER.info(
                "=== RESUMING from auto-detected checkpoint %s "
                "(trainer state + weights restored; delete it to start fresh) ===",
                ckpt_path,
            )

    def _setup_trainer(self, train_loader: DataLoader) -> tp.Any:
        import lightning.pytorch as pl
        from lightning.pytorch.callbacks import (
            EarlyStopping,
            LearningRateMonitor,
            ModelCheckpoint,
        )

        batch = unpacked(next(iter(train_loader)))
        feature_specs = self.data.infer_feature_specs(batch)
        LOGGER.info("Feature specs: %s", feature_specs)
        tokenizers = {
            name: self.brain_model_config.tokenizers[name]
            for name in feature_specs
            if name in self.brain_model_config.tokenizers
        }
        model = self.brain_model_config.build(
            feature_specs=feature_specs,
            tokenizers=tokenizers,
        )
        self._log_model_summary(model, batch)
        if self.compile_model:
            LOGGER.info("Compiling transformer blocks (mode=%r)", self.compile_mode)
            # deferred: torchtitan imports triton (no macOS wheels)
            from torchtitan.models.llama3.model.model import TransformerBlock

            for module in model.modules():
                if isinstance(module, TransformerBlock):
                    module.compile(mode=self.compile_mode)
            torch.compiler.set_stance("force_eager")  # compiled in training steps only
        self._model = self._init_module(model)

        callbacks: list[pl.Callback] = [LearningRateMonitor(logging_interval="epoch")]
        if self.patience is not None:
            callbacks.append(
                # Checked after validation: a run resumed from an epoch-end
                # checkpoint re-enters on_train_epoch_end before any val metric.
                EarlyStopping(
                    monitor=self.monitor,
                    mode="min",
                    patience=self.patience,
                    check_on_train_epoch_end=False,
                )
            )
        if self.save_checkpoints:
            callbacks.append(
                ModelCheckpoint(
                    save_last=True,
                    save_top_k=1,
                    dirpath=self.infra.folder,
                    filename=self.checkpoint_filename,
                    monitor=self.monitor,
                    mode="min",
                    save_on_train_epoch_end=False,
                )
            )
        callbacks.extend(config.build(self) for config in self.callbacks)
        assert self.infra.gpus_per_node is not None
        if self.infra.nodes is None:
            raise ValueError("infra.nodes needs to be specified")
        strategy = self.strategy or ("auto" if self.infra.gpus_per_node == 1 else "fsdp")
        self._trainer = pl.Trainer(
            default_root_dir=self.infra.folder,
            strategy=strategy,
            precision=self.precision,  # type: ignore[arg-type]
            devices=self.infra.gpus_per_node,
            # ``exca.TaskInfra.nodes`` defaults to 1, so this is a no-op for every
            # single-node config; setting it lets multinode DDP build the process
            # group with the correct world size (nodes * gpus_per_node).
            num_nodes=self.infra.nodes,
            accelerator=self.accelerator,
            max_epochs=self.n_epochs,
            max_steps=self.max_steps,
            limit_train_batches=self.limit_train_batches,
            limit_val_batches=self.limit_val_batches,
            num_sanity_val_steps=0,  # codebook k-means init in val deadlocks DDP
            limit_test_batches=self.limit_test_batches,
            enable_progress_bar=self.enable_progress_bar,
            log_every_n_steps=self.log_every_n_steps,
            fast_dev_run=self.fast_dev_run,
            profiler=self.profiler,
            callbacks=callbacks,
            logger=self._logger,
            enable_checkpointing=self.save_checkpoints,
            accumulate_grad_batches=self.accumulate_grad_batches,
            gradient_clip_val=self.gradient_clip_val,
        )
        return self._trainer

    def setup_run(self) -> None:
        assert self.infra.folder is not None
        os.makedirs(self.infra.folder, exist_ok=True)
        (Path(self.infra.folder) / "config.yaml").write_text(
            yaml.dump(self.model_dump(), indent=4, sort_keys=False), encoding="utf8"
        )

    @infra.apply
    def run(self) -> None:
        import lightning.pytorch as pl

        self.setup_run()
        assert self.infra.folder is not None
        self._logger = (
            self.wandb_config.build(
                save_dir=self.infra.folder,
                xp_config=self.model_dump(),
            )
            if self.wandb_config
            else None
        )
        if self.seed is not None:
            pl.seed_everything(self.seed, workers=True)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
        torch.set_float32_matmul_precision("high")

        loaders = self.data.get_loaders(n_epochs=self.n_epochs)
        # forked loader workers' gc would otherwise copy every segment (OOM)
        gc.collect()
        gc.freeze()
        # Honor ``load_checkpoint`` for the trainer resume as well (not just for
        # ``_init_module``): with ``load_checkpoint=False`` the run truly starts
        # from scratch instead of silently resuming an on-disk ``last.ckpt``.
        ckpt_path = self._get_checkpoint_path() if self.load_checkpoint else None
        self._log_run_start(ckpt_path)
        self._setup_trainer(loaders["train"])
        if not self.test_only:
            self._trainer.fit(
                self._model,
                train_dataloaders=loaders["train"],
                val_dataloaders=loaders["val"],
                ckpt_path=ckpt_path,
            )
        # Final evaluation on the held-out ``test`` split when present; otherwise
        # fall back to ``val`` (preserves the prior behavior when no test split
        # is configured). Metrics are logged by the module under ``test/...``.
        eval_split = "test" if "test" in loaders else "val"
        LOGGER.info("Running final test-time evaluation on the %r split.", eval_split)
        # fit leaves CUDA storages in cycles; forked workers that collect them abort
        gc.collect()
        self._trainer.test(
            self._model,
            dataloaders=loaders[eval_split],
            ckpt_path="best" if self.test_checkpoint == "best" else None,
        )
        # else the next run in this process (e.g. a local grid) logs into this one
        if self._logger is not None:
            self._logger.experiment.finish()
