# Concepts

## Configs build objects

Everything NeuralTrain provides is a pydantic config with a `build` method that
returns the PyTorch object:

| Config base | `build(...)` returns |
| --- | --- |
| {py:class}`~neuraltrain.models.base.BaseModelConfig` | a model or a model component (`torch.nn.Module`) |
| {py:class}`~neuraltrain.losses.base.BaseLoss` | a loss (`torch.nn.Module`) |
| {py:class}`~neuraltrain.metrics.base.BaseMetric` | a `torchmetrics.Metric` |
| {py:class}`~neuraltrain.optimizers.base.BaseOptimizer` | a `torch.optim.Optimizer`, or Lightning's optimizer dict for {py:class}`~neuraltrain.optimizers.base.LightningOptimizer` |
| {py:class}`~neuraltrain.optimizers.base.BaseLRScheduler` | a `torch.optim.lr_scheduler.LRScheduler` |

The config holds what defines the object (an architecture's widths and depths, a
loss's reduction, a learning rate); `build` takes what only the data or the trainer
knows (the number of channels, the parameters to optimize, the number of steps).
Configs forbid unknown fields, serialize to plain data with `model_dump()`, and
validate back from it, so a typo fails at config time rather than mid-run.

## Chosen by name

Each base is an `exca.helpers.DiscriminatedModel` keyed on `name`: a field typed with
the base accepts a dict and validates it into the subclass that `name` designates.

```python
import pydantic

from neuraltrain import BaseLoss, models


class Experiment(pydantic.BaseModel):
    brain_model_config: models.BaseBrainModelConfig
    loss: BaseLoss


experiment = Experiment(
    brain_model_config={"name": "EEGNet", "kwargs": {"drop_prob": 0.5}},
    loss={"name": "CrossEntropyLoss"},
)
```

Defining a subclass registers its name; using that name requires the subclass's
module to be imported. `import neuraltrain` registers everything in
`neuraltrain.models`, `.losses`, `.metrics` and `.optimizers`; `neuraltrain.pretrain`
registers its components when imported. A class defined in another package is
usable by name once its module is imported.

## Wrapped libraries

Each family registers every class of the library it wraps, under the class's own
name: all `torch.nn` losses, all `torchmetrics` metrics, all `torch.optim` optimizers
and learning-rate schedulers, and, with the `models` extra, all braindecode models.
Their constructor arguments go in `kwargs`, which is checked against the
constructor's signature:

```python
from neuraltrain import BaseMetric, LightningOptimizer

metric = BaseMetric(name="F1Score", log_name="f1", kwargs={"task": "binary"})
optim = LightningOptimizer(
    optimizer={"name": "AdamW", "lr": 1e-3, "kwargs": {"weight_decay": 0.05}},
    scheduler={"name": "CosineAnnealingLR", "kwargs": {"T_max": 1000}},
)
```

Optimizers take the learning rate as the `lr` field, not in `kwargs`. NeuralTrain's
own classes (e.g. {py:class}`~neuraltrain.losses.losses.ClipLoss`,
{py:class}`~neuraltrain.metrics.metrics.OnlinePearsonCorr`,
{py:class}`~neuraltrain.optimizers.base.WarmupStableDecay`) expose their arguments
as fields instead.

## Building a model from its data

Top-level models subclass {py:class}`~neuraltrain.models.base.BaseBrainModelConfig`.
Their `build` names what it needs from the data with the fields of
{py:class}`~neuraltrain.models.base.BrainModelBuildContext`:

| Field | Meaning |
| --- | --- |
| `n_spatial_locations` | size of the spatial axis: channels, or fMRI voxels, vertices or parcels |
| `n_temporal_samples` | size of the time axis: samples, or fMRI volumes |
| `n_outputs` | width of the output head; `None` for an encoder whose head is added downstream |
| `frequency` | sampling rate in Hz (`1 / TR` for fMRI) |
| `ch_names` | channel names, for models that place channels by name; `chs_info` gives them in braindecode's form |
| `mesh` | surface mesh of surface-sampled fMRI, e.g. `"FS6"` |

`build(...)` can be called directly with these names. A training loop that must
support every model calls `build_from_context(context)` instead, which passes each
`build` the fields it declares, so one code path builds every model:

```python
from neuraltrain import models

context = models.BrainModelBuildContext(
    n_spatial_locations=64, n_temporal_samples=256, n_outputs=4, frequency=128.0
)
model = models.SimpleConvTimeAgg().build_from_context(context)
```

The former names `n_in_channels`, `n_times` and `sfreq` are still accepted by
`build`, with a `DeprecationWarning`.

Components composed inside a model (`neuraltrain.models.common`,
{py:class}`~neuraltrain.models.transformer.TitanTransformer`) subclass
`BaseModelConfig` directly, and their `build` takes the arguments of the component,
e.g. `TitanTransformer.build(dim)`.

## Where NeuralTrain stops

NeuralTrain builds the pieces of a training run; the loop is the project's.
A project defines a `LightningModule` around the built model, loss and metrics, and an
experiment class whose fields are the configs (see {doc}`examples`). Two loops are
provided ready-made: NeuralBench's, which trains and evaluates any model config on
its tasks, and {py:class}`~neuraltrain.pretrain.main.PretrainingExperiment` (see
{doc}`pretrain`).

An experiment that has an `exca.TaskInfra` field caches its result in a folder named
after its config, and runs locally or on Slurm. {py:func}`neuraltrain.utils.run_grid`
expands a grid over config keys into one such run per point.
