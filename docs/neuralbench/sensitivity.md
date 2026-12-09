(sensitivity_sweeps)=
# Protocol sensitivity

The benchmark fixes one protocol for every model: preprocessing, optimization, split
and read-out. A sensitivity sweep changes one setting of that protocol around its default and
checks whether the conclusions hold: how much each model's NeuralBench score moves, and whether the
ranking changes, compared with the variability of the default run over seeds.

## Axes

Each axis is a fragment `neuralbench/defaults/sweep/<axis>.yaml` with
`kind: sensitivity`, which sets its levels and the models they apply to. `--sweep`
also takes the groups `optimization` and `preprocessing` (`neuralbench --help` lists
their axes). `shared_preprocessing`, `split_state` and `depth` run on their own. `depth`
moves a frozen probe along the backbone's blocks: run it with
`-w frozen_no-agg_attentive`. To add an axis, see the docstring of
`neuralbench/sweep.py`.

## Running a sweep

```bash
neuralbench eeg lite --sweep optimization split_state -m dummy reve labram eegnet
neuralbench eeg lite --sweep optimization split_state -m dummy reve labram eegnet --plot-cached
```

A sweep also runs the unchanged configs, its default point, with every seed of the
grid. These are the runs of a normal benchmark run, so they come from the cache when
it holds them. The levels run on the first seed. Keep `dummy` in the selection: it is
the 0 of the score. Axes are not crossed, and can be combined with the degradation axes
of the {ref}`capability subscores <capability_subscores>`.

## Outputs

`--plot-cached` writes to `SAVE_DIR/outputs/<device>/sensitivity/`:

| File | Content |
|:--|:--|
| `sensitivity_<axis>.csv` | NeuralBench score of each model at each level and at the default point on the same seed (columns `score` and `default_score`), `delta` and the default point's standard deviation over seeds |
| `sensitivity_summary.json` | Per axis: Kendall tau between the ranking at each level and the default ranking, each model's best level, the ranking with every model at its best level, and the seed reference (tau between two seeds of the default point, standard deviation over seeds) |

The score is the {ref}`NeuralBench score <scores>` of the device benchmark, on the 0--1
scale. The docstring of `neuralbench/plots/sensitivity.py` says how levels with missing
runs are handled.
