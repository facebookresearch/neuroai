# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import logging
import math
import platform
import resource
import time
import typing as tp
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
import yaml
from exca import TaskInfra
from exca.cachedict import CacheDict
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    Timer,
)
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.loggers.logger import DummyLogger, Logger
from pydantic import model_validator
from torch.utils.data import DataLoader
from tqdm import tqdm

import neuralset as ns
from neuraltrain.losses import BaseLoss
from neuraltrain.losses import losses as nt_losses
from neuraltrain.metrics import BaseMetric
from neuraltrain.metrics import metrics as nt_metrics
from neuraltrain.models.base import BaseModelConfig
from neuraltrain.optimizers import LightningOptimizer
from neuraltrain.utils import (
    BaseExperiment,
    CsvLoggerConfig,
    StandardScaler,
    WandbLoggerConfig,
)

from . import baselines, external, metrics, transforms, utils  # noqa: F401
from .aggregator import (  # noqa: F401
    BenchmarkAggregator as BenchmarkAggregator,
)
from .callbacks import (
    PlotConfusionMatrix,
    PlotRegressionScatter,
    PlotRegressionVectors,
    ResetPerStream,
    WindowPredictionCollector,
)
from .cli import setup_logging
from .data import Data as Data  # noqa: F401
from .ema import EMAConfig, merge_ema_test_results
from .model_factory import build_brain_model
from .modules import DownstreamWrapper
from .pl_module import BrainModule
from .utils import TrainerConfig, compute_class_weights_from_dataset

LOGGER = logging.getLogger(__name__)

# losses whose class imbalance compute_class_weights corrects, and how
_CLASS_WEIGHT_TASKS: dict[str, tp.Literal["multiclass", "multilabel"]] = {
    "CrossEntropyLoss": "multiclass",
    "BCEWithLogitsLoss": "multilabel",
}


def _trainer_devices(gpus_per_node: int | None, is_test: bool) -> dict[str, tp.Any]:
    """Lightning ``accelerator`` and ``devices``: one device to test on, and one CPU
    for jobs without a GPU (e.g. the sklearn baselines), as Lightning rejects
    ``devices=0``.  An unset ``gpus_per_node`` trains on one device."""
    if gpus_per_node == 0:
        return {"accelerator": "cpu", "devices": 1}
    return {"accelerator": "auto", "devices": 1 if is_test else gpus_per_node or 1}


def stopped_by_max_time(trainer: pl.Trainer) -> bool:
    """Whether the last ``fit`` ended because ``max_time`` ran out."""
    return any(
        isinstance(cb, Timer) and (cb.time_remaining() or 0.0) <= 0.0
        for cb in trainer.callbacks  # type: ignore[attr-defined]
    )


def _scores_within_batch(config: BaseLoss | BaseMetric) -> bool:
    """Whether ``config`` scores each window against the rest of its batch: a
    ``ClipLoss`` (also inside a ``MultiLoss``) or a ``Rank`` metric outside a
    retrieval set."""
    losses = getattr(config, "losses", None)  # MultiLoss
    if isinstance(losses, dict):
        return any(map(_scores_within_batch, losses.values()))
    if losses is not None:
        return _scores_within_batch(losses)
    in_batch = (nt_losses.ClipLoss, nt_metrics.Rank)
    return issubclass(getattr(type(config), "_cls", object), in_batch)


class Experiment(BaseExperiment):
    """Brain-modeling experiment with support for loading pretrained weights."""

    task_name: str = ""

    # Data
    data: Data
    target_scaler: StandardScaler | None = None
    compute_class_weights: bool = False

    # Model
    brain_model_config: BaseModelConfig
    brain_model_output_size: int | None = None  # for YAML anchors and the metric check
    pretrained_weights_fname: str | None = None
    downstream_model_wrapper: DownstreamWrapper | None = None

    # Optim
    trainer_config: TrainerConfig
    # Caps each epoch to a fresh random draw of this many hours of training
    # windows, whatever the batch size or window duration.
    max_neuro_hours_per_epoch: float | None = None
    loss: BaseLoss
    lightning_optimizer_config: LightningOptimizer
    ema: EMAConfig | None = None

    # Evaluation
    eval_only: bool = False
    metrics: list[BaseMetric]
    validate_before_training: bool = True
    # Batch field of stream ids, e.g. timeline_id; see ResetPerStream
    stream_by: str | None = None
    # When True, raw per-window test predictions/targets are folded into the
    # cached ``run`` result (see ``WindowPredictionCollector``).
    save_test_predictions: bool = False

    # Weights & Biases
    csv_config: CsvLoggerConfig | None = None
    wandb_config: WandbLoggerConfig | None = None

    # Internal properties
    _brain_module: pl.LightningModule | None = None
    _trainer: pl.Trainer | None = None
    _csv_logger: CSVLogger | None = None
    _wandb_logger: WandbLogger | None = None
    _n_total_params: int | None = None
    _n_trainable_params: int | None = None

    # ``ModelCheckpoint`` filenames of the best live and the best EMA model, and
    # the metric each one's best epoch is logged under.
    _BEST_CKPT: tp.ClassVar[str] = "best"
    _BEST_EMA_CKPT: tp.ClassVar[str] = "best_ema"
    _BEST_EPOCH_METRICS: tp.ClassVar[dict[str, str]] = {
        _BEST_CKPT: "best_epoch",
        _BEST_EMA_CKPT: "best_epoch_ema",
    }

    # Others
    seed: int = 0
    delete_checkpoints_on_exit: bool = True
    infra: TaskInfra = TaskInfra(version="1")
    dummy: dict[str, tp.Any] = {}  # Useful to avoid overwriting experiments between grids
    brain_model_name: str = ""
    space_name: str | None = None  # data representation, e.g. a spaces/ variant
    dataset_name: str | None = None  # results label, if not the study name
    # sensitivity sweep axis and level label of the run (see neuralbench.sweep):
    # labels only, out of the cache uid, so a level reuses the run of its config
    sweep_axis: str | None = None
    sweep_level: str | None = None

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return [*super()._exclude_from_cls_uid(), "sweep_axis", "sweep_level"]

    @model_validator(mode="after")
    def _populate_brain_model_name(self) -> "Experiment":
        if not self.brain_model_name:
            self.brain_model_name = type(self.brain_model_config).__name__
        return self

    @model_validator(mode="after")
    def _validate_metrics_num_classes(self) -> "Experiment":
        """Catch a dataset override that changes ``brain_model_output_size`` but keeps
        the task's metrics, whose ``num_classes`` YAML anchors resolved in the task file."""
        if self.brain_model_output_size is None:
            return self
        for metric in self.metrics:
            sub_configs = getattr(metric, "metrics", {}).values()  # e.g. PooledMetric
            for kwargs in [
                getattr(metric, "kwargs", None),
                *(config.get("kwargs") for config in sub_configs),
            ]:
                if kwargs is None:
                    continue
                for key in ("num_classes", "num_labels"):
                    value = kwargs.get(key)
                    if value is not None and value != self.brain_model_output_size:
                        raise ValueError(
                            f"Metric '{metric.log_name}' has {key}={value} but "
                            f"brain_model_output_size={self.brain_model_output_size}. "
                            f"Dataset override likely changed brain_model_output_size "
                            f"without redefining metrics."
                        )
        return self

    @model_validator(mode="after")
    def _validate_group_by(self) -> "Experiment":
        available = self.data.group_fields
        readers = [
            (f"Metric '{m.log_name}'", getattr(m, "group_by", None)) for m in self.metrics
        ]
        readers.append(("stream_by", self.stream_by))
        for reader, field in readers:
            if field is not None and field not in available:
                raise ValueError(
                    f"{reader} reads {field!r}, which batches lack (define it in "
                    f"data.group_ids); available: {available}"
                )
        return self

    def prepare_pl_module(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ) -> None:
        # Seed before any model construction so wrapper/adapters/lazy init do
        # not depend on RNG already consumed by data preparation or setup.
        pl.seed_everything(self.seed, workers=True)
        if self.target_scaler is not None:
            # Fit on train only, before fit-once models materialize their
            # train + validation targets. Both paths must use the same scale.
            assert isinstance(train_loader.dataset, ns.SegmentDataset)
            # own loader: train_loader's persistent workers keep their dataset copy
            target_dataset = ns.SegmentDataset(
                extractors={"target": train_loader.dataset.extractors["target"]},
                segments=train_loader.dataset.segments,
            )
            target_loader = DataLoader(
                target_dataset,
                batch_size=train_loader.batch_size,
                collate_fn=target_dataset.collate_fn,
                num_workers=train_loader.num_workers,
                shuffle=True,
            )
            for batch in tqdm(target_loader, "Fitting target scaler"):
                self.target_scaler.partial_fit(batch.data["target"])
                if self.target_scaler._n_samples_seen > 5e5:
                    break
            # Iterating the loader must not change model initialization.
            pl.seed_everything(self.seed, workers=True)
        (
            brain_model,
            self._n_total_params,
            self._n_trainable_params,
            ch_names,
        ) = build_brain_model(
            brain_model_config=self.brain_model_config,
            downstream_model_wrapper=self.downstream_model_wrapper,
            pretrained_weights_fname=self.pretrained_weights_fname,
            train_loader=train_loader,
            val_loader=val_loader,
            wandb_logger=self._wandb_logger,
            loss=self.loss,
            target_scaler=self.target_scaler,
        )

        loss_kwargs: dict[str, tp.Any] = {}
        # on by default (defaults/config.yaml): ignored for the other losses
        class_weight_task = _CLASS_WEIGHT_TASKS.get(type(self.loss).__name__)
        if self.compute_class_weights and class_weight_task is not None:
            loss_kwargs, _ = compute_class_weights_from_dataset(
                train_loader.dataset,  # type: ignore[arg-type]
                task=class_weight_task,
                logger=LOGGER,
            )

        self._brain_module = BrainModule(
            model=brain_model,
            ch_names=ch_names,
            ema=self.ema,
            target_scaler=self.target_scaler,
            loss=self.loss.build(**loss_kwargs),
            lightning_optimizer_config=self.lightning_optimizer_config,
            metrics={
                f"{split}/{metric.log_name}": metric.build()
                for metric in self.metrics
                for split in metric.splits
            },
        )
        pl.seed_everything(self.seed, workers=True)

    def fit(
        self,
        trainer: pl.Trainer,
        train_loader: DataLoader,
        valid_loader: DataLoader,
    ) -> None:
        msg = "Prepare the BrainModule first with self.prepare_pl_module()"
        assert self._brain_module is not None, msg

        if self.validate_before_training:
            LOGGER.info("Validating once before starting training...")
            trainer.validate(model=self._brain_module, dataloaders=[valid_loader])

        # Train model
        trainer.fit(
            model=self._brain_module,
            train_dataloaders=train_loader,
            val_dataloaders=valid_loader,
        )

    def setup_run(self):
        """Create the uid folder, with the config, and the loggers."""
        savedir = self.infra.uid_folder()
        LOGGER.info(f"UID folder: {savedir}")
        if not savedir.exists():
            savedir.mkdir(parents=True, exist_ok=False)
            (savedir / "config.yaml").write_text(
                yaml.dump(self.model_dump(), indent=4, default_flow_style=False),
                encoding="utf8",
            )
        if self.wandb_config is not None:
            import wandb

            wandb.login(host=self.wandb_config.host)
            logger = self.wandb_config.build(
                save_dir=str(savedir), xp_config=self.model_dump()
            )
            try:
                logger.experiment.config["_dummy"] = None  # starts the run
            except TypeError:
                pass  # raised in a second process, e.g. with DDP
            self._wandb_logger = logger
        if self.csv_config is not None:
            self._csv_logger = self.csv_config.build(save_dir=savedir)

    def setup_trainer(
        self,
        is_test: bool = False,
        limit_train_batches: int | None = None,
        ema_test: bool = False,
    ) -> pl.Trainer:
        """Create callbacks and setup Trainer, overriding ``limit_train_batches`` if given."""
        callbacks: list[Callback] = []
        if self.stream_by is not None:
            callbacks.append(ResetPerStream(self.stream_by))
            neuro = self.data.neuro
            if (
                is_test
                and isinstance(neuro, ns.extractors.MneRaw)
                and neuro.scaler is not None
            ):
                LOGGER.warning(
                    "Streamed test with data.neuro.scaler=%s, fit on each whole "
                    "recording: windows see future signal, so scores are optimistic "
                    "for a streamed submission.",
                    neuro.scaler,
                )
        if "confusion_matrix" in [metric.log_name for metric in self.metrics]:
            labels: list[str] | None = None
            if isinstance(self.data.target, ns.extractors.LabelEncoder):
                ind_to_label: dict[int, str] = {}
                for lbl, idx in self.data.target._label_to_ind.items():
                    ind_to_label.setdefault(idx, lbl)
                labels = [ind_to_label[i] for i in sorted(ind_to_label)]
            callbacks.append(PlotConfusionMatrix(labels=labels))
        if is_test:
            if self.save_test_predictions and not ema_test:
                uid_folder = self.infra.uid_folder()
                if uid_folder is None:
                    raise RuntimeError(
                        "save_test_predictions=True requires an infra cache "
                        "folder; configure ``infra.folder``."
                    )
                callbacks.append(
                    WindowPredictionCollector(
                        folder=uid_folder / self._TEST_PREDICTIONS_DIR
                    )
                )
            n_outputs = self.brain_model_output_size or 0
            loss_name = getattr(self.loss, "name", type(self.loss).__name__)
            if n_outputs > 1 and loss_name in (
                "MSELoss",
                "ClipLoss",
                "DistributedClipLoss",
            ):
                callbacks.append(PlotRegressionVectors(num_samples=10))
            elif n_outputs == 1 and loss_name == "MSELoss":
                callbacks.append(PlotRegressionScatter())
        else:
            callbacks.append(LearningRateMonitor(logging_interval="step"))
            callbacks.append(
                EarlyStopping(
                    monitor=self.trainer_config.monitor,
                    patience=self.trainer_config.patience,
                    mode=self.trainer_config.mode,
                    verbose=True,
                )
            )
            monitors = {self._BEST_CKPT: self.trainer_config.monitor}
            if self.ema is not None:
                monitors[self._BEST_EMA_CKPT] = self._ema_monitor()
            for filename, monitor in monitors.items():
                callbacks.append(
                    ModelCheckpoint(
                        dirpath=self.infra.uid_folder(),
                        filename=filename,
                        monitor=monitor,
                        save_last=False,
                        mode=self.trainer_config.mode,
                        save_weights_only=True,
                        save_on_train_epoch_end=None,
                        save_top_k=1,
                        enable_version_counter=False,
                    )
                )

        loggers: list[Logger] = []
        if self._wandb_logger is not None and not ema_test:
            loggers.append(self._wandb_logger)
        if self._csv_logger is not None and not ema_test:
            loggers.append(self._csv_logger)
        if not loggers:
            loggers.append(DummyLogger())

        trainer_config = self.trainer_config
        if limit_train_batches is not None:
            trainer_config = trainer_config.model_copy(
                update={"limit_train_batches": limit_train_batches}
            )
        return trainer_config.build(
            logger=loggers,
            callbacks=callbacks,
            **_trainer_devices(self.infra.gpus_per_node, is_test),
            num_nodes=1,
            single_process=is_test,
        )

    def _train_batch_limit(self, train_loader: DataLoader) -> int | None:
        """Per-rank ``limit_train_batches`` holding ``max_neuro_hours_per_epoch``, or the
        configured one when the training set is within budget or it is stricter."""
        assert self.max_neuro_hours_per_epoch is not None
        configured = self.trainer_config.limit_train_batches
        dataset = train_loader.dataset
        segments = getattr(dataset, "segments", None)
        if segments is not None:
            total_seconds = sum(segment.duration for segment in segments)
        elif self.data.duration is not None:
            total_seconds = len(dataset) * self.data.duration  # type: ignore[arg-type]
        else:
            raise ValueError(
                "max_neuro_hours_per_epoch needs a fixed data.duration or segments"
            )
        total_hours = total_seconds / 3600
        if total_hours <= self.max_neuro_hours_per_epoch:
            return configured
        # the loader is not sharded yet: under DDP each rank gets 1 / n_ranks
        n_ranks = max(self.infra.gpus_per_node or 1, 1)
        limit = math.ceil(
            len(train_loader) * self.max_neuro_hours_per_epoch / total_hours / n_ranks
        )
        LOGGER.info(
            "Capping training epochs to %d batches per rank (%.1f of %.1f window-hours)",
            limit,
            self.max_neuro_hours_per_epoch,
            total_hours,
        )
        return limit if configured is None else min(limit, configured)

    def _test(
        self,
        loaders: dict[str, DataLoader],
        best_model_path: str | None,
        best_ema: ModelCheckpoint | None = None,
        best_regular: ModelCheckpoint | None = None,
    ) -> dict[str, tp.Any]:
        """Run the test phase on rank 0 with a dedicated trainer.

        With ``best_ema`` (the checkpoint of the best ``val_ema/`` score), its EMA
        weights are also tested as the model and reported under ``test_ema/``, and
        whichever of ``best_regular`` and ``best_ema`` validated better is copied
        to ``test_total/``.
        """
        tester = self.setup_trainer(is_test=True)
        results = dict(
            tester.test(
                self._brain_module,
                dataloaders=loaders["test"],
                ckpt_path=best_model_path,
            )[0]
        )
        if best_ema is None or not best_ema.best_model_path:
            return results

        assert isinstance(self._brain_module, BrainModule)
        self._brain_module.load_ema_as_model(best_ema.best_model_path)
        ema_tester = self.setup_trainer(is_test=True, ema_test=True)
        ema_results = dict(
            ema_tester.test(self._brain_module, dataloaders=loaders["test"])[0]
        )
        extra = merge_ema_test_results(
            results,
            ema_results,
            regular_score=best_regular.best_model_score if best_regular else None,
            ema_score=best_ema.best_model_score,
            mode=self.trainer_config.mode,
        )
        LOGGER.info(
            "Best total checkpoint: %s",
            "ema" if extra["best_total_is_ema"] else "regular",
        )
        for logger in [self._wandb_logger, self._csv_logger]:
            if logger is not None:
                logger.log_metrics(extra)
                logger.save()
        return results | extra

    def _cleanup(self, trainer: pl.Trainer) -> None:
        """Delete the best checkpoints and finish the W&B run."""
        # rank zero only: another rank could delete it before rank zero tests with it
        if (
            trainer.global_rank == 0
            and self.delete_checkpoints_on_exit
            and not self.eval_only
        ):
            for callback in self._best_checkpoints(trainer).values():
                if callback.best_model_path:
                    Path(callback.best_model_path).unlink(missing_ok=True)
                    LOGGER.info("Deleted checkpoint: %s", callback.best_model_path)

        if self._wandb_logger is not None:
            import wandb

            wandb.finish()

    def _exclude_from_cache_uid(self) -> list[str]:
        """Config paths that must not affect the cache key: labels (``space_name`` and
        ``dataset_name`` name an overlay that already changes the config), the compute
        budget ``trainer_config.max_time``, the evaluation batch sizes unless a stream
        or a within-batch score depends on them (:func:`_scores_within_batch`), and the
        LoRA fields while ``lora_config`` is unset (the keys of runs before LoRA).
        """
        excluded = [
            "wandb_config",
            "csv_config",
            "brain_model_name",
            "space_name",
            "dataset_name",
            "trainer_config.max_time",
        ]
        scored_within_batch = _scores_within_batch(self.loss) or any(
            map(_scores_within_batch, self.metrics)
        )
        if self.stream_by is None and not scored_within_batch:
            excluded += ["data.val_batch_size", "data.test_batch_size"]
        wrapper = self.downstream_model_wrapper
        if wrapper is not None and wrapper.lora_config is None:
            excluded += [
                "downstream_model_wrapper.lora_config",
                "downstream_model_wrapper.lora_target_modules",
            ]
        return excluded

    @infra.apply(exclude_from_cache_uid="method:_exclude_from_cache_uid")
    def run(self) -> dict[str, tp.Any]:
        """Set up, train, test and clean up the experiment.

        Returns the test metrics (e.g. ``{"test/bal_acc": 0.85, ...}``), parameter
        counts, training time and peak memory.
        """
        setup_logging()
        # with Data.seed unset, the data shuffles from the global RNG
        pl.seed_everything(self.seed, workers=True)
        self.setup_run()
        loaders = self.data.prepare()
        limit_train_batches = None
        if self.max_neuro_hours_per_epoch is not None:
            limit_train_batches = self._train_batch_limit(loaders["train"])
        trainer = self.setup_trainer(limit_train_batches=limit_train_batches)
        self.prepare_pl_module(loaders["train"], loaders.get("val"))

        test_results: dict[str, tp.Any] = {}

        best_model_path: str | None = None
        budget_limited = False
        training_time_s: float | None = None
        peak_gpu_memory_mb: float | None = None
        peak_cpu_memory_mb: float | None = None

        if not self.eval_only:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            self.fit(trainer, loaders["train"], loaders["val"])
            training_time_s = time.perf_counter() - t0
            budget_limited = stopped_by_max_time(trainer)
            if budget_limited:
                LOGGER.warning(
                    "Training stopped by max_time=%s at epoch %i of %i.",
                    self.trainer_config.max_time,
                    trainer.current_epoch,
                    self.trainer_config.n_epochs,
                )

            if torch.cuda.is_available():
                peak_gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)

            rusage = resource.getrusage(resource.RUSAGE_SELF)
            # macOS reports bytes, Linux reports KB
            divisor = 1024 if platform.system() != "Darwin" else 1024**2
            peak_cpu_memory_mb = rusage.ru_maxrss / divisor

            # Only rank zero writes the checkpoint, and it deletes it in
            # ``_cleanup``, so reading it elsewhere races that deletion.
            best = self._best_checkpoints(trainer)
            if trainer.global_rank == 0 and self._BEST_CKPT in best:
                best_model_path = best[self._BEST_CKPT].best_model_path
                assert best_model_path is not None
                for filename, callback in best.items():
                    if not callback.best_model_path:
                        continue
                    best_ckpt = torch.load(
                        callback.best_model_path,
                        map_location=torch.device("cpu"),
                        weights_only=True,
                    )
                    key = self._BEST_EPOCH_METRICS[filename]
                    LOGGER.info("%s: %i", key, best_ckpt["epoch"])
                    for logger in [self._wandb_logger, self._csv_logger]:
                        if logger is not None:
                            logger.log_metrics({key: best_ckpt["epoch"]})

        if (self.infra.gpus_per_node or 1) > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

        if trainer.global_rank == 0:  # with a single-device trainer
            best = self._best_checkpoints(trainer)
            test_results.update(
                self._test(
                    loaders,
                    best_model_path,
                    best_ema=best.get(self._BEST_EMA_CKPT),
                    best_regular=best.get(self._BEST_CKPT),
                )
            )

        self._cleanup(trainer)

        test_results.update(
            {
                "n_total_params": self._n_total_params,
                "n_trainable_params": self._n_trainable_params,
                "training_time_s": training_time_s,
                "budget_limited": budget_limited,
                "peak_gpu_memory_mb": peak_gpu_memory_mb,
                "peak_cpu_memory_mb": peak_cpu_memory_mb,
            }
        )
        return test_results

    def _ema_monitor(self) -> str:
        """The ``val_ema/`` counterpart of ``trainer_config.monitor``."""
        monitor = self.trainer_config.monitor
        if not monitor.startswith("val/"):
            raise ValueError(
                f"ema needs a val/ monitor to select its checkpoint, got {monitor!r}"
            )
        return "val_ema/" + monitor.removeprefix("val/")

    def _best_checkpoints(self, trainer: pl.Trainer) -> dict[str, ModelCheckpoint]:
        """The trainer's ``ModelCheckpoint`` callbacks, by filename."""
        return {
            callback.filename: callback
            for callback in trainer.checkpoint_callbacks
            if isinstance(callback, ModelCheckpoint) and callback.filename
        }

    # uid-folder subfolder where WindowPredictionCollector streams the test predictions
    _TEST_PREDICTIONS_DIR: tp.ClassVar[str] = "test_predictions"

    def test_predictions(self) -> dict[str, tp.Any]:
        """Raw per-window test predictions of a run with ``save_test_predictions=True``.

        Returns ``"metadata"``, a :class:`pandas.DataFrame` with one row per test
        window (``timeline``, ``batch_idx``, ``dataloader_idx``, plus ``subject_id``
        and a retrieval ``group`` label when available), and ``"y_true"`` /
        ``"y_pred"``, arrays of shape ``(n_windows, ...)`` aligned with it. Reads the
        files the test loop wrote next to the cached result (call :meth:`run` first;
        a cache hit is fine) and raises if they are missing.
        """
        uid_folder = self.infra.uid_folder()
        if uid_folder is None:
            raise RuntimeError(
                "Cannot read test predictions without an infra cache folder; "
                "configure ``infra.folder``."
            )
        cache: CacheDict = CacheDict(folder=uid_folder / self._TEST_PREDICTIONS_DIR)
        keys = set(cache.keys())
        if not keys:
            raise ValueError(
                "Test predictions are unavailable. Set "
                "save_test_predictions=True and (re)run the experiment "
                "(toggling the flag yields a fresh cache entry)."
            )

        def _concat(prefix: str) -> np.ndarray:
            chunks = sorted(key for key in keys if key.startswith(prefix))
            return np.concatenate([np.asarray(cache[key]) for key in chunks], axis=0)

        collector = WindowPredictionCollector
        return {
            "metadata": cache[collector._METADATA_KEY],
            "y_true": _concat(collector._Y_TRUE_PREFIX),
            "y_pred": _concat(collector._Y_PRED_PREFIX),
        }


# aggregator.py forward-references Experiment, which pydantic needs to validate it
BenchmarkAggregator.model_rebuild(_types_namespace={"Experiment": Experiment})
