# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Training a decoder
==================

This tutorial trains a classifier of the four stimuli of the MNE sample dataset
(auditory or visual, left or right) from 0.5 s of MEG, end to end:
``neuralset`` cuts the recording into labeled windows, neuraltrain configs build the
model, loss, metric and optimizer, and PyTorch Lightning runs the loop. It then
packages the same steps into an experiment that caches its results and runs on Slurm.

It needs the ``lightning`` extra (``pip install 'neuraltrain[lightning]'``) and
downloads the MNE sample dataset (1.6 GB) on first use.
"""

# %%
# Data
# ----
#
# A ``neuralset`` study chain loads the events of the recording and assigns each
# stimulus to a split; a ``neuralset.Segmenter`` cuts a window around every
# stimulus and pairs the MEG of the window (``"input"``) with the stimulus code
# (``"target"``). See the neuralset documentation for both.

import neuralset as ns

study = ns.Step.model_validate(
    [
        {"name": "Mne2013Sample", "path": ns.CACHE_FOLDER},
        {
            "name": "SklearnSplit",
            "split_by": "_index",  # one recording: split its stimuli
            "valid_split_ratio": 0.2,
            "test_split_ratio": 0.2,
        },
    ]
)
segmenter = ns.Segmenter(
    extractors={
        "input": {
            "name": "MegExtractor",
            "frequency": 120.0,
            "filter": (0.5, 25.0),
            "baseline": (0.0, 0.1),
            "scaler": "RobustScaler",
            "clamp": 16.0,
        },
        "target": {
            "name": "EventField",
            "event_types": "Stimulus",
            "event_field": "code",
        },
    },
    trigger_query="type == 'Stimulus'",
    start=-0.1,
    duration=0.5,
)
dataset = segmenter.apply(study.run())
dataset.prepare()

# %%
# Each split becomes a ``DataLoader`` whose batches hold one tensor per extractor:

from torch.utils.data import DataLoader

loaders = {}
for split in ["train", "val", "test"]:
    subset = dataset.select(dataset.triggers["split"] == split)
    loaders[split] = DataLoader(
        subset, batch_size=16, shuffle=split == "train", collate_fn=subset.collate_fn
    )
batch = next(iter(loaders["train"]))
print({name: tuple(tensor.shape) for name, tensor in batch.data.items()})

# %%
# Model, loss, metric and optimizer
# ---------------------------------
#
# The model is built from the shapes of a batch (see :doc:`plot_01_models`), the
# other pieces from their configs (see :doc:`plot_02_objectives`).

from neuraltrain import BaseLoss, BaseMetric, LightningOptimizer, models

n_channels, n_times = batch.data["input"].shape[1:]
context = models.BrainModelBuildContext(
    n_spatial_locations=n_channels, n_temporal_samples=n_times, n_outputs=4
)
model_config = models.BaseBrainModelConfig.model_validate(
    {"name": "EEGNet", "kwargs": {"drop_prob": 0.5}}
)
loss_config = BaseLoss(name="CrossEntropyLoss")
metric_config = BaseMetric(
    name="Accuracy", log_name="acc", kwargs={"task": "multiclass", "num_classes": 4}
)
optim_config = LightningOptimizer(
    optimizer={"name": "AdamW", "lr": 1e-3, "kwargs": {"weight_decay": 0.01}},
    scheduler={"name": "OneCycleLR", "kwargs": {"max_lr": 3e-3, "pct_start": 0.2}},
)

# %%
# The training loop
# -----------------
#
# neuraltrain leaves the loop to you: a ``LightningModule`` holding the built model,
# loss and metrics, whose ``configure_optimizers`` builds the optimizer config with
# the number of steps the scheduler needs.

import lightning.pytorch as pl
from torch import nn


class Classifier(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = model_config.build_from_context(context)
        self.loss = loss_config.build()
        self.metrics = nn.ModuleDict(
            {
                f"{split}_{metric_config.log_name}": metric_config.build()
                for split in ["train", "val", "test"]
            }
        )

    def _step(self, batch, split: str):
        y_true = batch.data["target"].squeeze(-1)
        y_pred = self.model(batch.data["input"])
        loss = self.loss(y_pred, y_true)
        self.log(f"{split}_loss", loss, on_step=False, on_epoch=True)
        metric_name = f"{split}_{metric_config.log_name}"
        self.metrics[metric_name].update(y_pred, y_true)
        self.log(metric_name, self.metrics[metric_name], on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        return optim_config.build(
            self.parameters(), total_steps=self.trainer.estimated_stepping_batches
        )


# %%
# Training for a few epochs on CPU:

import tempfile

from lightning.pytorch.loggers import CSVLogger

pl.seed_everything(33)
logger = CSVLogger(tempfile.mkdtemp(), name="mne_sample")
trainer = pl.Trainer(
    max_epochs=30,
    accelerator="cpu",
    logger=logger,
    enable_checkpointing=False,
    enable_progress_bar=False,
    enable_model_summary=False,
)
classifier = Classifier()
trainer.fit(classifier, loaders["train"], loaders["val"])
print(trainer.test(classifier, loaders["test"], verbose=False))

# %%
# The CSV logger holds the curves of the run:

import matplotlib.pyplot as plt
import pandas as pd

history = pd.read_csv(f"{logger.log_dir}/metrics.csv").groupby("epoch").mean()
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(8, 3))
for split in ["train", "val"]:
    ax_loss.plot(history[f"{split}_loss"], label=split)
    ax_acc.plot(history[f"{split}_acc"], label=split)
ax_acc.axhline(0.25, color="gray", linestyle="--", label="chance")
ax_loss.set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
ax_acc.set(xlabel="Epoch", ylabel="Accuracy", title="4-class accuracy", ylim=(0, 1))
ax_acc.legend()
fig.tight_layout()

# %%
# Packaging it as an experiment
# -----------------------------
#
# In a project, these steps go into one pydantic class whose fields are the configs
# above, so that the whole run is described by a single, serializable config. An
# ``exca.TaskInfra`` field turns its ``run`` method into a cached, Slurm-submittable
# task: the config's hash names the output folder, and a run whose result exists
# returns it instead of training again.
#
# .. code-block:: python
#
#    import exca
#    import pydantic
#
#
#    class Experiment(pydantic.BaseModel):
#        study: ns.Step
#        segmenter: ns.Segmenter
#        brain_model_config: models.BaseBrainModelConfig
#        loss: BaseLoss
#        metrics: list[BaseMetric]
#        optim: LightningOptimizer
#        n_epochs: int = 30
#        infra: exca.TaskInfra = exca.TaskInfra(version="1")
#
#        @infra.apply
#        def run(self) -> dict[str, float]:
#            ...  # the steps of this tutorial
#
#
#    experiment = Experiment(
#        **config, infra={"folder": "/path/to/results", "cluster": "auto"}
#    )
#    results = experiment.run()
#
# :func:`neuraltrain.utils.run_grid` then launches one job per point of a grid over any
# config key, e.g. ``{"brain_model_config.kwargs.D": [2, 4, 16], "seed": [33, 87]}``.
# ``neuraltrain-repo/project_example`` is this tutorial written as such a project; see
# :doc:`../examples`.
