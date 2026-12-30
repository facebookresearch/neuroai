# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Models as configs
=================

A neuraltrain model is a pydantic config: its fields are the architecture's
hyperparameters, and its ``build`` method returns the ``torch.nn.Module`` once the
shapes of the data are known. The config, not the module, is what an experiment
stores, hashes into its cache folder and sweeps over.

This tutorial builds models from configs, compares a few architectures on the same
input, and writes a new model from neuraltrain's building blocks.
"""

# %%
# A model config
# --------------
#
# Every model config subclasses :class:`~neuraltrain.models.base.BaseModelConfig`.
# Its fields are validated: a hyperparameter it does not have (here ``depth`` is the
# right name) is an error, not a silently ignored keyword.

import pydantic

from neuraltrain import models

config = models.SimpleConvTimeAgg(hidden=32, depth=4, merger_config=None)
print(config.model_dump(exclude_defaults=True))

try:
    models.SimpleConvTimeAgg(n_layers=4)
except pydantic.ValidationError as error:
    print(error.errors()[0]["msg"])

# %%
# Configs are discriminated by their ``name`` field: a field typed with the base class
# accepts a plain dict and validates it into the class that ``name`` designates. This
# is how a model is chosen from a YAML or JSON experiment config.


class Experiment(pydantic.BaseModel):
    brain_model_config: models.BaseBrainModelConfig


experiment = Experiment(brain_model_config={"name": "SimpleConvTimeAgg", "hidden": 32})
print(type(experiment.brain_model_config).__name__)

# %%
# Building the module
# -------------------
#
# Top-level models subclass :class:`~neuraltrain.models.base.BaseBrainModelConfig`.
# Their ``build`` takes the shapes of the data under standard names
# (``n_spatial_locations``, ``n_temporal_samples``, ``n_outputs``, ``frequency``, ...),
# each model declaring only those it needs:

import torch

model = config.build(n_spatial_locations=64, n_outputs=4)
x = torch.randn(8, 64, 256)  # (batch, channels, time)
print(model(x).shape)

# %%
# A training loop that supports any model does not call ``build`` itself. It fills a
# :class:`~neuraltrain.models.base.BrainModelBuildContext` with everything it knows
# about the data, and ``build_from_context`` passes each model the fields its
# ``build`` asks for:

context = models.BrainModelBuildContext(
    n_spatial_locations=64, n_temporal_samples=256, n_outputs=4, frequency=128.0
)
model = config.build_from_context(context)

# %%
# Comparing architectures
# -----------------------
#
# Every braindecode model is registered under its own name (``EEGNet``,
# ``ShallowFBCSPNet``, ...), with its constructor arguments in ``kwargs``. Since all
# models build from the same context, comparing architectures is a loop over configs:

import matplotlib.pyplot as plt

candidates = {
    "Linear": {"name": "Linear"},
    "EEGNet": {"name": "EEGNet"},
    "SimpleConvTimeAgg": {
        "name": "SimpleConvTimeAgg",
        "hidden": 32,
        "merger_config": None,
    },
    "ShallowFBCSPNet": {"name": "ShallowFBCSPNet"},
    "EEGConformer": {"name": "EEGConformer"},
    "Deep4Net": {"name": "Deep4Net", "kwargs": {"drop_prob": 0.25}},
}
n_params = {}
for label, candidate in candidates.items():
    module = Experiment(brain_model_config=candidate).brain_model_config
    built = module.build_from_context(context).eval()
    with torch.no_grad():
        assert built(x).shape == (8, 4)
    n_params[label] = sum(p.numel() for p in built.parameters())

fig, ax = plt.subplots(figsize=(7, 3.5))
bars = ax.barh(list(n_params), list(n_params.values()), color="#448aff")
ax.bar_label(bars, labels=[f"{n:,}" for n in n_params.values()], padding=3)
ax.set_xscale("log")
ax.set_xlabel("Parameters (log scale)")
ax.set_title("Models built from one context (64 channels, 256 samples)")
ax.margins(x=0.25)
fig.tight_layout()

# %%
# Writing a model
# ---------------
#
# A new model is a config subclass whose ``build`` returns a module. Sub-component
# configs from ``neuraltrain.models.common`` and
# ``neuraltrain.models.transformer`` compose it: here a
# :class:`~neuraltrain.models.common.ChannelMerger` maps any montage to a fixed number
# of virtual channels from the channels' positions, a
# :class:`~neuraltrain.models.transformer.TitanTransformer` encodes the patched signal,
# and an :class:`~neuraltrain.models.common.Mlp` reads out the classes.

from torch import nn

from neuraltrain.models import common, transformer


class PatchTransformerModel(nn.Module):
    def __init__(self, config: "PatchTransformer", n_outputs: int) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        dim = config.merger.n_virtual_channels * config.patch_size
        self.merger = config.merger.build()
        self.proj = nn.Linear(dim, config.dim)
        self.encoder = config.encoder.build(dim=config.dim)
        self.head = config.head.build(input_size=config.dim, output_size=n_outputs)

    def forward(
        self, x: torch.Tensor, subject_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        x = self.merger(x, subject_ids, positions)  # (B, V, T)
        x = x.unfold(-1, self.patch_size, self.patch_size)  # (B, V, P, patch)
        x = self.proj(x.transpose(1, 2).flatten(2))  # (B, P, dim)
        return self.head(self.encoder(x).mean(dim=1))


class PatchTransformer(models.BaseBrainModelConfig):
    merger: common.ChannelMerger = common.ChannelMerger(n_virtual_channels=16)
    patch_size: int = 32
    dim: int = 128
    encoder: transformer.TitanTransformer = transformer.TitanTransformer(depth=2, heads=4)
    head: common.Mlp = common.Mlp(hidden_sizes=[64])

    def build(self, n_outputs: int) -> nn.Module:
        return PatchTransformerModel(self, n_outputs)


# %%
# Defining the subclass registers it: it builds by name like any built-in model.
# ``ChannelMerger`` reads 2D channel positions in ``[0, 1]`` and a subject index per
# example.

model = Experiment(brain_model_config={"name": "PatchTransformer"}).brain_model_config
model = model.build_from_context(context).eval()
subject_ids = torch.zeros(8, dtype=torch.long)
positions = torch.rand(8, 64, 2)
with torch.no_grad():
    print(model(x, subject_ids, positions).shape)

# %%
# Because the architecture is a config, its hyperparameters are config keys like any
# other. A sweep over ``brain_model_config.encoder.depth`` or
# ``brain_model_config.patch_size`` needs no code change (see
# :func:`neuraltrain.utils.run_grid` in :doc:`plot_03_training`).
