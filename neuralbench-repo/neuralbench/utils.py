# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Utility functions."""

import logging
import random
import typing as tp
from copy import copy
from functools import partial
from hashlib import sha1
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from sklearn.utils import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import neuralset as ns
from neuralset.dataloader import SegmentDataset
from neuralset.events import etypes
from neuralset.extractors import LabelEncoder
from neuralset.utils import warn_once

LOGGER = logging.getLogger(__name__)


def seed_worker(worker_id: int) -> None:
    """Seed the worker's ``numpy`` and ``random`` RNGs from its torch seed, which
    PyTorch derives from the DataLoader's ``generator``: Lightning's
    ``pl_worker_init_function`` without the ``PL_SEED_WORKERS`` variable, so
    that worker determinism follows ``Data.seed``."""
    del worker_id  # Pulled from worker_info to match PyTorch's per-worker seed
    worker_info = torch.utils.data.get_worker_info()
    assert worker_info is not None, (
        "seed_worker must be called inside a DataLoader worker"
    )
    seed = worker_info.seed % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def model_hash(model: nn.Module) -> str:
    hasher = sha1()
    for p in model.parameters():
        hasher.update(p.data.cpu().numpy().tobytes())
    return hasher.hexdigest()


def _call_on_output(
    capture: tp.Callable[[tp.Any], None], module: nn.Module, args: tp.Any, output: tp.Any
) -> None:
    capture(output)


def _call_on_input(
    capture: tp.Callable[[tp.Any], None],
    module: nn.Module,
    args: tuple[tp.Any, ...],
    kwargs: dict[str, tp.Any],
) -> None:
    capture(args[0] if args else next(iter(kwargs.values()), None))


def register_probe_hook(
    submodule: nn.Module,
    capture: tp.Callable[[tp.Any], None],
    capture_input: bool = False,
) -> torch.utils.hooks.RemovableHandle:
    """Call ``capture`` with ``submodule``'s output on every forward, or with its
    input (first positional argument, else first keyword argument) when
    ``capture_input``.  The hooks are partials, not closures: ``copy.deepcopy`` of
    the model copies what ``capture`` holds."""
    if not capture_input:
        return submodule.register_forward_hook(partial(_call_on_output, capture))
    return submodule.register_forward_pre_hook(
        partial(_call_on_input, capture), with_kwargs=True
    )


def run_probe_hook(
    model: nn.Module,
    submodule: nn.Module,
    model_batch: dict[str, torch.Tensor | None],
    probe_layer: str,
    capture_input: bool = False,
) -> torch.Tensor:
    """Run one dummy forward and return the tensor captured at ``submodule``.

    A temporary hook (:func:`register_probe_hook`) on ``submodule`` records its
    last output, or input with ``capture_input``, during a single
    ``model(**model_batch)`` pass; the hook is always removed afterwards.
    ``probe_layer`` is used only to make error messages actionable.

    Raises
    ------
    RuntimeError
        If the hook never fires (submodule unreachable from this input).
    TypeError
        If the captured output is not a tensor (e.g. an ``nn.MultiheadAttention``
        or ``nn.RNN`` that returns a tuple/dict).
    """
    # Single-slot buffer: keep only the last fire so a submodule that runs
    # many times (e.g. recurrent) costs O(1) memory rather than O(n_fires).
    probed_activation: list[torch.Tensor] = []

    def _store(value):
        probed_activation[:] = [value]

    handle = register_probe_hook(submodule, _store, capture_input)
    try:
        model(**model_batch)
    finally:
        handle.remove()
    if not probed_activation:
        raise RuntimeError(
            f"probe_layer={probe_layer!r} hook did not fire during "
            f"the dummy forward; the submodule is unreachable from this input."
        )
    capture = probed_activation[0]
    if not isinstance(capture, torch.Tensor):
        raise TypeError(
            f"probe_layer={probe_layer!r} returned "
            f"{type(capture).__name__}; only tensor-returning "
            f"submodules are supported (e.g. probe a parent of "
            f"nn.MultiheadAttention, not the MHA itself)."
        )
    return capture


def detect_batch_dim(
    model: nn.Module,
    submodule: nn.Module,
    model_batch: dict[str, torch.Tensor | None],
    probe_layer: str,
    capture_input: bool = False,
) -> int:
    """Find the batch axis of the activation captured at ``submodule`` via a
    doubled-batch forward.

    Captures the activation at the input batch size and again at a doubled batch
    size: the batch axis is the only one whose size scales with the input batch,
    while sequence/feature axes stay constant. ``probe_layer`` is used only for
    the error message.

    Raises
    ------
    ValueError
        When the layout is ambiguous (zero or several candidate axes).
    """
    batch_size = next(
        v.shape[0] for v in model_batch.values() if isinstance(v, torch.Tensor)
    )
    capture = run_probe_hook(model, submodule, model_batch, probe_layer, capture_input)
    doubled = {
        k: torch.cat([v, v], dim=0)
        if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == batch_size
        else v
        for k, v in model_batch.items()
    }
    capture2 = run_probe_hook(model, submodule, doubled, probe_layer, capture_input)
    candidates = [
        i
        for i in range(capture.ndim)
        if i < capture2.ndim
        and capture.shape[i] == batch_size
        and capture2.shape[i] == 2 * batch_size
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"probe_layer={probe_layer!r} batch axis is ambiguous: "
            f"capture shape {tuple(capture.shape)} scaled to "
            f"{tuple(capture2.shape)} when the batch size doubled, giving "
            f"candidate axes {candidates}."
        )
    return candidates[0]


_PACKAGE_DIR = Path(__file__).resolve().parent


def load_checkpoint(
    brain_model: nn.Module,
    checkpoint_path: str | Path,
    logger: logging.Logger,
) -> nn.Module:
    """Load checkpoint through state_dicts.

    Note
    ----
        While pytorch-lightning exposes ways to do this, we implement checkpoint loading
        directly for more fine-grained control.
    """
    checkpoint_path = Path(checkpoint_path).expanduser()
    suffix = checkpoint_path.suffix
    if checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.resolve()
    else:
        checkpoint_path = (_PACKAGE_DIR / checkpoint_path).resolve()
    assert suffix in (
        ".ckpt",
        ".pth",
        ".pt",
        ".safetensors",
    ), f"Expected .ckpt, .pth, .pt or .safetensors extension but got {checkpoint_path}"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path {checkpoint_path} not found.")
    logger.info(f"Reloading checkpoint from {checkpoint_path}")
    logger.info(f"Initial model hash: {model_hash(brain_model)}")

    if suffix == ".safetensors":
        from safetensors.torch import load_file

        checkpoint = load_file(checkpoint_path, device="cpu")
        # For Braindecode models with explicit channel mapping (e.g. LUNA)s
        if (mapping := getattr(brain_model, "mapping", None)) is not None:
            checkpoint = {mapping.get(k, k): v for k, v in checkpoint.items()}
    else:
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")

    # Load checkpoint and update state dict
    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]  # type: ignore[assignment]

    stripped_state_dict = {}
    for name, v in checkpoint.items():
        # PyTorch Lightning uses "model." in front of each layer
        if name.startswith("model."):
            name = name.replace("model.", "")
        stripped_state_dict[name] = v

    model_dict = brain_model.state_dict()

    # a wrapper (e.g. _LunaEncoderWrapper) keeps the checkpointed model as self.model
    if not (set(stripped_state_dict) & set(model_dict)):
        prefixed = {f"model.{k}": v for k, v in stripped_state_dict.items()}
        if set(prefixed) & set(model_dict):
            logger.info("Auto-prefixed checkpoint keys with 'model.' to match the model.")
            stripped_state_dict = prefixed

    missing = set(model_dict) - set(stripped_state_dict)
    additional = set(stripped_state_dict) - set(model_dict)
    logger.info(f"Missing keys in checkpoint: {sorted(missing)}")
    logger.info(f"Additional keys in checkpoint: {sorted(additional)}")

    for k, v in stripped_state_dict.items():
        if k not in model_dict:
            continue
        if model_dict[k].size() != v.size():
            logger.warning(
                f"Size mismatch for {k}: checkpoint has shape {v.size()}, model has "
                f"{model_dict[k].size()}. Keeping the randomly initialized weights; "
                f"check that the model config matches the one the checkpoint was "
                f"trained with."
            )
            continue
        model_dict[k] = v
    brain_model.load_state_dict(model_dict)
    logger.info(f"Loaded model hash: {model_hash(brain_model)}")

    return brain_model


def finite_target_fraction(
    dataset: SegmentDataset,
    target: ns.extractors.BaseExtractor,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    """Fraction of each segment's target frames that carry a usable label."""
    # Target-only dataset: extracting neuro here as well would double the read.
    probe = SegmentDataset(
        extractors={"target": target},
        segments=dataset.segments,
    )
    loader = DataLoader(
        probe,
        batch_size=batch_size,
        collate_fn=probe.collate_fn,
        num_workers=num_workers,
        shuffle=False,
    )
    # Streams instead of reusing ``get_targets_from_dataset``: a dense target
    # (emg/pose: 20 x 11790 floats a segment) will not fit a split in RAM.
    fractions = []
    for batch in tqdm(loader, desc="Screening targets"):
        finite = torch.isfinite(batch.data["target"])
        # A frame counts only where every channel resolved, as ``BrainModule``
        # masks it; a target without a time axis is all-or-nothing.
        if finite.ndim == 3:
            finite = finite.all(dim=1)
        fractions.append(finite.flatten(start_dim=1).float().mean(dim=1))
    return torch.cat(fractions).numpy()


def log_mean_count(mean: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Log of mean counts over *n_samples* windows, as log rates, floored at half a
    count over the windows: a count never seen in training is no zero rate, which a
    single spike would make infinitely unlikely."""
    return mean.clamp(min=0.5 / n_samples).log()


def get_targets_from_dataset(dataset: SegmentDataset) -> torch.Tensor:
    feat_dataset = copy(dataset)
    # Drop neuro as it takes the most time to process
    feat_dataset.extractors = {"target": feat_dataset.extractors["target"]}
    return feat_dataset.load_all().data["target"]


def get_neuro_and_targets_from_dataset(
    dataset: SegmentDataset,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize ``(neuro, target)`` tensors for the whole dataset.

    Used by fit-once baselines (e.g. :class:`SklearnBaseline`) that need
    the full training set as a single NumPy array rather than mini-batches.
    Other extractors (e.g. ``channel_positions``, ``subject_id``) are
    dropped to minimize memory and load time.
    """
    feat_dataset = copy(dataset)
    feat_dataset.extractors = {
        "neuro": feat_dataset.extractors["neuro"],
        "target": feat_dataset.extractors["target"],
    }
    data = feat_dataset.load_all().data
    return data["neuro"], data["target"]


def compute_class_weights_from_dataset(
    train_dataset: SegmentDataset,
    logger: logging.Logger,
    task: tp.Literal["multiclass", "multilabel"],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Class weights of the training targets against class imbalance: ``weight``
    (multiclass) or ``pos_weight`` (multilabel) loss kwargs, and the targets."""
    targets = get_targets_from_dataset(train_dataset)
    if isinstance(train_dataset.extractors["target"], ns.extractors.LabelEncoder):
        class_mapping = list(train_dataset.extractors["target"]._label_to_ind.keys())
    else:
        class_mapping = [str(i) for i in range(int(targets.shape[-1]))]
    logger.info("Computing class weights...")

    loss_kwargs = {}
    if task == "multilabel":
        if targets.ndim != 2:
            raise ValueError("Expected 2D targets for multilabel")
        n_classes_per_example = targets.sum(dim=1)
        has_multi = (n_classes_per_example > 1).any()
        has_zero = (n_classes_per_example == 0).any()
        if not (has_multi or has_zero):
            raise ValueError("Expected some examples with multiple or zero classes")

        y_true = targets.clamp(max=1.0).bool().squeeze(dim=1)
        pos_weight = (~y_true).sum(dim=0) / y_true.sum(dim=0)  # n_negatives / n_positives
        pos_weight = torch.nan_to_num(pos_weight, posinf=1.0)
        pos_weight_dict = dict(zip(class_mapping, pos_weight.tolist()))
        logger.info(f"Positive class weights: {pos_weight_dict}")
        loss_kwargs["pos_weight"] = pos_weight  # For BCEWithLogitsLoss

    else:
        if targets.ndim == 2:
            n_classes = targets.shape[1]
            if n_classes == 1:
                y_true = targets.squeeze(dim=1)
            else:
                y_true = targets.argmax(dim=-1)
        else:
            y_true = targets
            n_classes = int(y_true.max().item()) + 1
        observed_classes = np.unique(y_true)
        observed_weights = torch.tensor(
            compute_class_weight(
                class_weight="balanced",
                classes=observed_classes,
                y=y_true.tolist(),
            )
        ).float()
        if len(observed_classes) < n_classes:
            class_weights = torch.ones(n_classes, dtype=torch.float32)
            for cls, w in zip(observed_classes, observed_weights):
                class_weights[int(cls)] = w
        else:
            class_weights = observed_weights
        class_weights_dict = dict(zip(class_mapping, class_weights.tolist()))
        logger.info(f"Class weights: {class_weights_dict}")
        loss_kwargs["weight"] = class_weights

    return loss_kwargs, y_true


class TrainerConfig(ns.BaseModel):
    """Joint configuration for Trainer and some callbacks."""

    n_epochs: int = 100
    # Wall-clock training budget in Lightning's "DD:HH:MM:SS" format. Training
    # stops when it runs out and the best checkpoint is tested, so a run that
    # would outlast the Slurm time limit still yields a (budget-limited) result.
    max_time: str | None = None
    enable_progress_bar: bool = True
    log_every_n_steps: int = 20
    fast_dev_run: bool = False
    gradient_clip_val: float = 0.0
    limit_train_batches: int | None = None
    limit_val_batches: int | None = None
    num_sanity_val_steps: int = 2
    accumulate_grad_batches: int = 1

    # Hardware
    strategy: str = "auto"
    precision: str = "32-true"
    float32_matmul_precision: tp.Literal["highest", "high", "medium"] | None = None
    accelerator: str = "auto"
    devices: int = 1
    num_nodes: int = 1

    # Callbacks
    patience: int = 5
    monitor: str = "val/loss"
    mode: str = "min"

    def build(
        self,
        logger,
        callbacks,
        accelerator: str | None = None,
        devices: int | None = None,
        num_nodes: int | None = None,
        single_process: bool = False,
    ) -> pl.Trainer:
        """``single_process``: one device in this process alone, e.g. rank 0's test
        after a DDP fit launched by srun, whose ``--ntasks-per-node`` Lightning's
        SLURM environment would otherwise check against ``devices``."""
        if self.float32_matmul_precision is not None:
            torch.set_float32_matmul_precision(self.float32_matmul_precision)
        extra: dict = {}
        if single_process:
            from lightning.fabric.plugins.environments import LightningEnvironment

            extra["plugins"] = [LightningEnvironment()]
        return pl.Trainer(
            strategy="auto" if single_process else self.strategy,
            precision=self.precision,  # type: ignore[arg-type]
            accelerator=self.accelerator if accelerator is None else accelerator,
            devices=self.devices if devices is None else devices,
            num_nodes=self.num_nodes if num_nodes is None else num_nodes,
            gradient_clip_val=self.gradient_clip_val,
            limit_train_batches=self.limit_train_batches,
            limit_val_batches=self.limit_val_batches,
            max_epochs=self.n_epochs,
            max_time=self.max_time,
            enable_progress_bar=self.enable_progress_bar,
            log_every_n_steps=self.log_every_n_steps,
            num_sanity_val_steps=self.num_sanity_val_steps,
            fast_dev_run=self.fast_dev_run,
            accumulate_grad_batches=self.accumulate_grad_batches,
            logger=logger,
            callbacks=callbacks,
            enable_model_summary=False,
            **extra,
        )


class SequenceLabelEncoder(LabelEncoder):
    """Fixed-length integer-label sequence extractor for CTC training.

    Concatenates the integer ``event_field`` of a segment's events, already in
    ``[0, pad_value)`` (the study assigns them), and pads or truncates it to
    ``max_length`` with ``pad_value``, the CTC blank index.
    """

    max_length: int
    pad_value: int
    aggregation: tp.Literal["cat"] = "cat"

    @property
    def n_classes(self) -> int:
        """CTC head width: ``pad_value`` labels + one blank = ``pad_value + 1``."""
        return self.pad_value + 1

    def model_post_init(self, log__: tp.Any) -> None:
        # not LabelEncoder's: its missing-event warning and mapping checks do not
        # apply to integer labels padded with pad_value
        super(LabelEncoder, self).model_post_init(log__)
        if self.max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {self.max_length}.")
        if self.pad_value < 0:
            raise ValueError(f"pad_value must be >= 0, got {self.pad_value}.")

    def prepare(self, obj: tp.Any) -> None:
        # not LabelEncoder's, whose sorted-enumerate mapping would renumber the
        # canonical [0, pad_value) labels; one extraction sets the output shape
        super(LabelEncoder, self).prepare(obj)
        events = self._event_types_helper.extract(obj)
        if events:
            self.extract(events[0], events[0].start, duration=0.001, trigger=events[0])

    def get_static(self, event: etypes.Event) -> torch.Tensor:  # type: ignore[override]
        return torch.tensor([int(self._field_value(event))], dtype=torch.long)

    def extract(
        self,
        events: tp.Any,
        start: float,
        duration: float,
        trigger: tp.Any = None,
    ) -> dict[str, torch.Tensor]:
        # an empty segment is an all-blank (length-0) target, not the one-label
        # _missing_default, which would land in the middle of the vocabulary
        if self.allow_missing and not any(
            start <= e.start < start + duration
            for e in self._event_types_helper.extract(events)
        ):
            return {"": torch.full((self.max_length,), self.pad_value, dtype=torch.long)}
        seq = super().extract(events, start, duration, trigger=trigger)[""]
        n = int(seq.numel())
        if n > self.max_length:
            warn_once(f"{self.name}: truncating labels to max_length={self.max_length}")
            seq, n = seq[: self.max_length], self.max_length
        return {
            "": torch.nn.functional.pad(
                seq, (0, self.max_length - n), value=self.pad_value
            )
        }
