# `neuraltrain` project example

A supervised training project, small enough to read in full and to copy as a starting
point: it classifies the four stimuli of the
[MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample)
(auditory or visual, left or right) from 0.5 s windows of MEG, with EEGNet.

| File | Holds |
| --- | --- |
| `main.py` | `Data`, which builds the loaders from a NeuralSet study chain and segmenter, and `Experiment`, whose fields are the configs of the run and whose cached `run` trains and tests |
| `pl_module.py` | `BrainModule`, the Lightning module: forward, loss, metrics, optimizer |
| `grids/defaults.py` | the default config; run as a module, it trains once locally |
| `grids/run_grid.py` | a sweep over EEGNet's depth multiplier, the number of epochs and the seed |
| `grids/test_run.py` | a one-batch run, which CI runs |
| `plot_figure.py` | a sketch of how to read a grid's results back from Weights & Biases and plot them |

## Running it

From `neuraltrain-repo`, with the `lightning` extra installed
(`pip install 'neuraltrain[lightning]'`):

```bash
python -m project_example.grids.defaults  # downloads the dataset (1.6 GB) on first use
python -m project_example.grids.run_grid
```

The default config logs to a CSV file and to Weights & Biases; set `wandb_config` to
`None` in `grids/defaults.py` to train without W&B. The grid submits to Slurm: set
`slurm_partition` in `grids/run_grid.py` to a partition you can use. Its points with
`n_epochs: 0` test the untrained model, as a chance level.

The [training tutorial](../../docs/neuraltrain/tutorials/plot_03_training.py) walks
through the same steps, and the
[example projects page](../../docs/neuraltrain/examples.md) explains the layout.
