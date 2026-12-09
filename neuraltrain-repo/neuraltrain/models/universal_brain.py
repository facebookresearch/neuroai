# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import logging
import os
import shutil
import typing as tp
from pathlib import Path

import pydantic
from exca import ConfDict
from torch import nn

from .base import BaseBrainModelConfig, BrainModelBuildContext

LOGGER = logging.getLogger(__name__)

#: the largest size released on the Hugging Face Hub (the paper's Large is coming soon)
RELEASE = "hf://facebook/universal-brain-base"
#: the checkpoints a run rewrites while it trains (:func:`frozen_checkpoint`)
REWRITTEN_CHECKPOINTS = ("best.ckpt", "last.ckpt")


class UniversalBrain(BaseBrainModelConfig):
    """The encoder of one device of a Universal Brain Model checkpoint, the pretrained
    model of :mod:`neuraltrain.pretrain`
    (:func:`~neuraltrain.pretrain.encoder.load_encoder`).

    Parameters
    ----------
    checkpoint : str
        A release (``hf://<repo>[@<revision>]``, e.g. :data:`RELEASE`, or a local copy
        of one) or a pretraining checkpoint, whose experiment config is the
        ``config.yaml`` of its run folder. The name, not the weights, enters the cache
        uid: pin a revision, or name a checkpoint that no run rewrites
        (``best_frozen.ckpt``). NeuralBench's ``--checkpoint`` sets it
        (:meth:`adapt_neuralbench_config`).
    device : str or None
        Tokenizer of a multi-device model to evaluate (``"meg"``, ``"eeg"``).
    load_weights : bool
        False for the randomly initialized reference of the same architecture
        (``--checkpoint none``).
    activation_checkpointing : bool
        Recompute the encoder's activations in the backward pass instead of storing them
        (:func:`~neuraltrain.pretrain.encoder.checkpoint_activations`): the same results
        in less memory.
    max_batch_patches : int or None
        Channel (fMRI: surface patch) x time patches the encoder takes at once with
        gradients, in sub-batches recomputed in the backward pass
        (:func:`~neuraltrain.pretrain.encoder.sub_batch`): the outputs and gradients of
        the whole batch, in a sub-batch's memory. None: what an 80 GB H100 fits for this
        encoder (:func:`~neuraltrain.pretrain.encoder.grad_batch_patches`). Out of the
        cache uid.
    neuro_variants : list of str
        Tokenizers of other preprocessings of ``device``'s channels (e.g. the high-gamma
        envelope), each fed by NeuralBench's ``data.neuro_variants`` of its name.
    """

    checkpoint: str
    device: str | None = None
    load_weights: bool = True
    activation_checkpointing: bool = False
    max_batch_patches: int | None = pydantic.Field(default=None, ge=1)
    neuro_variants: list[str] = []

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return ["max_batch_patches"]

    def build_from_context(self, ctx: BrainModelBuildContext) -> nn.Module:
        """*ctx* is unused: the encoder adapts to the data, as an ``ExternalModel``."""
        encoder = _pretrain_encoder()
        config = None
        if not encoder.is_release(self.checkpoint):
            config = run_folder(Path(self.checkpoint)) / "config.yaml"
        model = encoder.load_encoder(
            self.checkpoint,
            config,
            load_weights=self.load_weights,
            device=self.device,
            activation_checkpointing=self.activation_checkpointing,
            variants=self.neuro_variants,
        )
        model.max_batch_patches = self.max_batch_patches or encoder.grad_batch_patches(
            model.model
        )
        return model

    @classmethod
    def adapt_neuralbench_config(cls, config: ConfDict) -> list[ConfDict]:
        """The cell of an assembled NeuralBench config, on the checkpoint that
        ``--checkpoint`` (``pretrained_weights_fname``, which would load the weights
        again) names (:func:`named_checkpoint`; ``none``: the model's architecture with
        random weights), its ``brain_model_name`` ending with the checkpoint's label
        (``scratch``), reading the data where its encoder's pretraining sets what the
        model YAML cannot: the fMRI projection over the space's, the fNIRS pairs'
        distance band (:func:`follow_distance_threshold`)."""
        spec = config.pop("pretrained_weights_fname", None)
        label, checkpoint = "", config["brain_model_config.checkpoint"]
        cell = config.copy()
        if spec is not None and str(spec).lower() == "none":
            label = "scratch"
            cell["brain_model_config.load_weights"] = False
        elif spec is not None:
            label, checkpoint = named_checkpoint(str(spec))
            cell["brain_model_config.checkpoint"] = checkpoint
        if label:
            cell["brain_model_name"] = f"{config['brain_model_name']}-{label}"
        _follow_pretraining(cell, checkpoint)
        return [cell]


def _pretrain_encoder() -> tp.Any:
    """:mod:`neuraltrain.pretrain.encoder`, with the components its checkpoints name
    registered."""
    from neuraltrain.pretrain import (  # noqa: F401  (the pretrain extra; registers them)
        device_patching,
        device_pos_embedding,
        encoder,
        extractors,
    )

    return encoder


def named_checkpoint(spec: str) -> tuple[str, str]:
    """The label and checkpoint that ``--checkpoint`` names: a release (labeled by its
    name and revision), a run folder (its best checkpoint) or a checkpoint (e.g.
    ``epochs/epoch=007.ckpt``), frozen (:func:`frozen_checkpoint`) and labeled
    ``<W&B group>-<W&B name>`` (else its run folder's name), then its stem unless it is
    the best one."""
    encoder = _pretrain_encoder()
    if encoder.is_release(spec):
        name, _, revision = spec.rstrip("/").rpartition("/")[2].partition("@")
        return "-".join(filter(None, (name, revision))), spec
    path = Path(spec)
    checkpoint = path / "best.ckpt" if path.is_dir() else path
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No checkpoint at {checkpoint}")
    run = run_folder(checkpoint)
    wandb = encoder.read_config(run / "config.yaml").get("wandb_config") or {}
    label = f"{wandb['group']}-{wandb['name']}" if wandb.get("name") else run.name
    if checkpoint.name not in ("best.ckpt", "best_frozen.ckpt"):
        label += f"-{checkpoint.stem}"
    return label, str(frozen_checkpoint(checkpoint))


def run_folder(checkpoint: Path) -> Path:
    """The run folder of a checkpoint: its first parent holding ``config.yaml``."""
    for folder in checkpoint.parents:
        if (folder / "config.yaml").is_file():
            return folder
    raise FileNotFoundError(f"No config.yaml beside {checkpoint} or above it")


def frozen_checkpoint(checkpoint: Path) -> Path:
    """*checkpoint*, or a copy of it that no run rewrites (``best_frozen.ckpt``) if
    its run rewrites it (:data:`REWRITTEN_CHECKPOINTS`): the path, not the weights,
    enters the cache uid of a cell."""
    if checkpoint.name not in REWRITTEN_CHECKPOINTS:
        return checkpoint
    frozen = checkpoint.with_name(f"{checkpoint.stem}_frozen.ckpt")
    if not frozen.exists():
        # per process: the evaluations of a joint run's devices may freeze it at once
        tmp = frozen.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(checkpoint, tmp)
        tmp.replace(frozen)
    return frozen


def _named_picks(picks: tp.Any) -> list[str]:
    """The channel names among an extractor's ``picks`` (not channel types such as
    ``fnirs``)."""
    from mne._fiff.pick import _VALID_CHANNEL_TYPES  # type: ignore

    if not isinstance(picks, (list, tuple)):
        return []
    types = {"all", "data", "meg", "ref_meg", "fnirs", *_VALID_CHANNEL_TYPES}
    return [pick for pick in picks if pick not in types]


def follow_distance_threshold(config: dict[str, tp.Any], threshold: float) -> None:
    """Drop downstream the source-detector pairs a Universal Brain Model fNIRS encoder
    never saw in pretraining (``distance_threshold``: short separations): the cell's
    extractor takes ``threshold`` unless its task's own band starts higher (the
    high-density datasets' 25-27 mm). Pairs without a measured separation stay
    (``PairedFnirsExtractor``).

    A task that picks its channels by name (e.g. age_group's 9 pairs) keeps them: the
    picks are its input, the same for every model, and the encoder reads a short pair
    too (out of its pretraining distribution), whereas the band would drop a picked
    pair and fail the pick."""
    neuro = config["data"].get("neuro") or {}
    picks = config.get("data.neuro.picks", neuro.get("picks"))
    if named := _named_picks(picks):
        LOGGER.info(
            "%s: %d picked channels, no distance band",
            config.get("task_name"),
            len(named),
        )
        return
    own = config.get("data.neuro.distance_threshold", neuro.get("distance_threshold"))
    if own is None or own < threshold:
        config["data.neuro.distance_threshold"] = threshold


@functools.cache
def _brain_model_config(checkpoint: str) -> dict[str, tp.Any]:
    encoder = _pretrain_encoder()
    if encoder.is_release(checkpoint):
        return encoder.read_release_config(checkpoint)["brain_model_config"]
    config = encoder.read_config(run_folder(Path(checkpoint)) / "config.yaml")
    return config["brain_model_config"]


def _pretraining_extractor(
    checkpoint: str, device: str | None
) -> dict[str, tp.Any] | None:
    """The neuro extractor config of an encoder's pretraining, None if it has no
    tokenizer of *device*."""
    tokenizers = _brain_model_config(checkpoint)["tokenizers"]
    tokenizer = tokenizers.get(_pretrain_encoder().neuro_modality(tokenizers, device))
    return None if tokenizer is None else tokenizer["extractor"]


def _follow_pretraining(cell: ConfDict, checkpoint: str) -> None:
    device = cell.get("brain_model_config.device")
    extractor = _pretraining_extractor(str(checkpoint), device)
    if extractor is None:
        raise ValueError(f"{checkpoint} has no {device} encoder")
    if device == "fmri":
        if (projection := extractor.get("projection")) is not None:
            cell["data.neuro.projection"] = {ConfDict.ops.REPLACE: True, **projection}
        return
    rate = cell.get("data.neuro.frequency")
    if rate != extractor["frequency"]:
        raise ValueError(
            f"{checkpoint} was pretrained at {extractor['frequency']} Hz, but "
            f"{cell['brain_model_name']} reads {rate} Hz: evaluate it with a model "
            "YAML of its pretraining's preprocessing"
        )
    if device == "fnirs" and (threshold := extractor.get("distance_threshold")):
        follow_distance_threshold(cell, threshold)
