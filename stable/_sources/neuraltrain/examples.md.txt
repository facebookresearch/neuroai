# Example projects

Two projects in `neuraltrain-repo` show how a training project is laid out: a
supervised one, `project_example`, and a self-supervised one, `ssl_example`. Both
are small enough to read in full and to copy as a starting point. Run them from
`neuraltrain-repo` with the `lightning` extra installed.

## Layout

| File | Holds |
| --- | --- |
| `main.py` | `Data`, which builds the loaders from a study chain and a segmenter, and `Experiment`, whose fields are the configs of the run and whose `run` method trains and tests |
| `pl_module.py` / `mae_module.py` | the `LightningModule`: forward, loss, metrics, `configure_optimizers` |
| `grids/defaults.py` | the default config, as a dict; run as a module, it trains once locally |
| `grids/run_grid.py` | a sweep over the default config with {py:func}`~neuraltrain.utils.run_grid` |
| `grids/test_run.py` | a one-batch run on a small recording, which CI runs |

The `Experiment` is a pydantic model with an `exca.TaskInfra` field, `infra`, whose
`@infra.apply` decorator makes `run` a cached task: the config's hash names its
folder under `infra.folder`, a finished run returns its cached result, and
`infra.cluster` sends it to Slurm. `project_example` builds its model with
{py:meth}`~neuraltrain.models.base.BaseBrainModelConfig.build_from_context` from the
shapes of a first batch, so any model config runs unchanged.

## `project_example`: a supervised decoder

Classifies the four stimuli of the
[MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample)
(auditory or visual, left or right) from 0.5 s windows of MEG, with EEGNet. The
{doc}`auto_examples/plot_03_training` tutorial walks through the same steps.

```bash
python -m project_example.grids.defaults  # one local run
python -m project_example.grids.run_grid  # EEGNet depth multiplier x epochs x seed, on Slurm
```

A grid point with `n_epochs: 0` tests the untrained model, as a chance level.
`plot_figure.py` sketches how to read a grid's results back from Weights & Biases
and plot them.

## `ssl_example`: a self-supervised encoder

Pretrains {py:class}`~neuraltrain.models.mae.MaeEncoder` by masked prediction on four
pooled EEG datasets with different montages, then evaluates it with NeuralBench. It
differs from `project_example` only where self-supervision requires: studies are
pooled, windows tile the recordings on a stride, there is no target extractor,
channels are identified by their positions, whole subjects are held out for
validation, and the run saves the encoder alone. Its `README.md` gives the steps,
from a one-batch check to `neuralbench eeg motor_imagery -m mae --checkpoint ...`.

For pretraining beyond one model on one device, {doc}`pretrain` provides the
experiment, model and masking strategies ready-made.

## Grids

{py:func}`~neuraltrain.utils.run_grid` instantiates an experiment class for each point
of a grid over flattened config keys and submits them as one job array:

```python
from neuraltrain.utils import run_grid

run_grid(
    Experiment,
    "depth_sweep",
    base_config,
    grid={"brain_model_config.kwargs.D": [2, 4, 16], "seed": [33, 87]},
    combinatorial=True,
    job_name_keys=["infra.job_name", "wandb_config.name"],
)
```

- `combinatorial=True` runs the product of the grid; by default, each value is
  changed alone, from `base_config`. `n_randomly_sampled` draws that many points.
- Each run goes to `infra.folder / exp_name / <job name>`, the job name being made of
  the changed keys and a hash of the config. `job_name_keys` writes it into config
  keys, e.g. the W&B run name.
- `infra_mode` decides what happens to runs that exist: `"retry"` (default) reruns
  only failed ones, `"force"` reruns all, `"cached"` reruns none.
- `dry_run=True` builds the configs without submitting; `debug=True` runs the first
  one locally.

## Logging

{py:class}`~neuraltrain.utils.CsvLoggerConfig` and
{py:class}`~neuraltrain.utils.WandbLoggerConfig` are configs of Lightning's CSV and
Weights & Biases loggers, built with the run's folder: `config.build(save_dir=...)`.
The W&B logger also takes the experiment's config, which the run then records.
{py:class}`~neuraltrain.utils.WandbInfra` is a `TaskInfra` that uploads a run's
result and config to W&B as an artifact, and downloads them back.

## Larger projects

- NeuralBench's `Experiment` trains and evaluates any model config on its tasks, with
  downstream heads for pretrained encoders.
- The Universal Brain Model is configured as {doc}`pretrain` experiments in YAML, one per device
  and one joint, with a launcher that queues their NeuralBench evaluation.
