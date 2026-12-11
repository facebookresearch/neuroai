(capability_subscores)=
# Capability subscores

The clean benchmark measures each model in the conditions every task ships with. The
capability subscores measure how a model holds up when those conditions degrade: with
less labeled data (few-shot), noisier recordings (noise) or fewer channels (sparsity).
Each condition is a sweep, an axis of levels run on top of the usual protocol and
reduced to one subscore per model. The noise and sparsity sweeps degrade the training,
validation and test data alike: their subscores measure how well a model learns from
degraded recordings, not how it withstands degradation at test time.

The latest subscores are on the {doc}`NeuralBench landing page <index>`; this page
describes how they are made.

## Sweeps

| Subscore | Axis | Levels | What changes |
|:--|:--|:--|:--|
| Few-shot | `train_qty` | 1, 3, 10 and 100% of the labeled data | Train and validation keep the same fraction of their examples; test is untouched. |
| Noise | `snr` | −18, −12, −6 and 24 dB | White Gaussian noise at the target SNR, on every split, then rescaled to the clean amplitude. |
| Sparsity | `channels` | 2, 4, 8 and 1,024 sensor sites | Only `n` spatially uniform sensor sites of each recording are kept, on every split. |

Each axis is a grid fragment in `neuralbench/defaults/sweep/<axis>.yaml`. Axes are not
crossed: each one runs on its own, over every model, item and seed of the selection, and
its least-degraded level is the anchor that the other levels are compared to.

- **Few-shot.** The subset is stratified on the target and drawn from the run's seed,
  so the spread over seeds includes which examples were kept. Validation keeps at least
  50 units, so that early stopping and checkpoint selection never run on a handful of
  examples. A train split under 1,600 examples is repeated up to 1,600 per epoch, so
  that small fractions still get optimizer steps. Baselines fit once on train and
  validation, so they see the reduced data too.
- **Noise.** The noise level is set from the RMS of the channels that carry signal, and
  channels that are zero throughout a segment (padding, flat references) get none. The
  SNR is that of the signal's part below a frequency every model of the device samples
  (`NoiseInjection.BANDS`), and the noise has the same spectral density
  whatever a model's sampling rate, so models that read the recordings at different
  rates get the same noise in the band they share. Each noisy segment is then scaled back
  to the RMS of the clean one, as the scaling of a noisy recording would: models see
  inputs of their usual amplitude in which the signal is weaker, rather than inputs many
  times larger than in training (about 8 times at −18 dB), which frozen encoders never
  saw. Each segment gets the same noise in every epoch and run, so models are compared
  on the same degraded data.
- **Sparsity.** The sites are picked once, by k-means on the head positions of the
  channels, so every model gets the same channels at a given `n`. With
  `channel_order: unique` (EEG, MEG), every recording keeps the same channels, picked
  among those all recordings have on their mean positions; with `per_recording` (iEEG
  implants), each recording keeps sites of its own. Channels without a
  position, and channels flat over the first seconds of the recordings (e.g. the
  reference electrode of an EGI net), are never kept. The largest level, `n` = 1,024, is
  above the size of any montage and keeps every other channel.

## Scores

A model's score on each item and level is normalized as on the main leaderboard
(0 = Dummy, 100 = the metric's perfect score), averaged over seeds and clipped to
[0, 100]. Each curve is then summarized over its levels rescaled to [0, 1], in log for
few-shot and sparsity:

| Subscore | Definition | What it rewards |
|:--|:--|:--|
| `auc` | Area under the curve | Performance across the whole axis |
| `degraded` | Mean over the degraded levels | Performance once conditions degrade, without the anchor |
| `worst` | Score at the most degraded level | Performance in the hardest condition |
| `levels` | Mean over two levels of the axis (`capability.TABLE_LEVELS`): its most degraded level and a middle one | Performance in a condition that breaks models and one they still work in (the rows of the results table) |

`Clean` is the 100% level of the few-shot sweep: the model's score on the usual
protocol, but for the floor of 1,600 training examples per epoch. Subscores are averaged over items like the main scores, ± the standard
deviation over seeds. `levels` only needs a curve's table levels and its
least-degraded level, so it also scores a curve that misses other levels.

The subscores are absolute: a model at chance scores about 0 whatever it loses.
A score relative to the model's own anchor (retention) would instead give a model at
chance a perfect score, and divide by about 0 for models near Dummy. Retention is still
written to `perturb_scores.csv` (`robustness`, `robustness_norm`) for diagnostics.

## Running the sweeps

```bash
neuralbench eeg lite --sweep train_qty snr channels -m all_baseline eegnet reve
neuralbench eeg lite --sweep train_qty snr channels -m all_baseline eegnet reve --plot-cached
```

Keep `dummy` in the selection (`all_baseline` includes it): it is the 0 of every
score. Sweeps run five seeds (`sweep.SEEDS`), two more than the benchmark, as the
capability scores compare models on a few points. Each axis multiplies a clean run's
experiments by its number of levels and by 5/3: the three axes together run 20 times as
many experiments as a clean run. `-w` compares adaptation strategies of the
foundation models as on the main benchmark, each strategy as its own row.

`--plot-cached` writes to `SAVE_DIR/outputs/<device>/perturb/`:

| File | Content |
|:--|:--|
| `capability_leaderboard_{auc,degraded,worst,levels}.{md,tex,html}` | One row per model: `Clean` and one subscore per sweep |
| `capability_scores_{auc,degraded,worst,levels}.csv` | One row per model and column (`model_name`, `category`): `mean`, `std`, `n_tasks`, `n_tasks_total` and `anchor`, the least-degraded level of the sweep over the same items |
| `capability_dotplot_{auc,degraded,worst,levels}.{png,pdf}` | One panel per column on a shared scale; a band joins each subscore to the least-degraded level of its sweep, over the same items |
| `perturb_{axis}.png` | Score against the axis's levels per model, mean over items |
| `perturb_{axis}_curve.csv`, `perturb_scores.csv`, `perturb_model_scores.csv` | Per-item curves and retention scores |

Each seed's curve is scored only when it has every level of its axis, so that no
curve is scored on another range; a seed missing a level is left out of that item. A
model missing a task that another model completed is marked partial (†), with the
counts in `n_tasks` / `n_tasks_total`. Coverage is counted by task, a task's datasets
being averaged first, so a model missing one dataset of a task it completed elsewhere,
or a task no model completed, leaves no mark.
