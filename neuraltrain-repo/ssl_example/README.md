# `neuraltrain` self-supervised example

A self-supervised project: it pretrains an encoder by masked prediction on
unlabelled EEG, then hands it to NeuralBench for evaluation.

## What it does

It pools four public EEG datasets, some 240 subjects: image viewing
(`Gifford2022Large`), motor imagery (`Stieger2021Continuous`), sleep
(`Kemp2000Analysis`) and resting state (`Miltiadous2023Dice`). Each 4 s window is
cut into channel × time patches of 32 samples, half of them are replaced by a
learned mask token, and a linear layer reconstructs them from the encoder's output
(`MaeEncoder` in `neuraltrain.models.mae`, trained by `mae_module.py`). The loss is
an MSE over the hidden patches only, since scoring the visible ones would reward
copying the input.

The datasets share no montage, from a 63-channel cap to Sleep-EDF's two bipolar
derivations, so a channel is identified by its 3D position on the head, not its
index: each token carries a Fourier embedding of its channel's position beside that
of its time patch. Channels a recording lacks are zero-padded, get invalid
positions, and are left out of the attention and of the targets. This is also what
lets the encoder read the montage of any downstream task; the cost is sequences of
`n_channels × n_patches` tokens.

The encoder is encoder-only: unlike the original MAE, it encodes the mask tokens
too rather than leaving them to a decoder, which is simpler but costlier per step.

Compared with [`project_example`](../project_example), only what self-supervision
needs changes:

- several studies are pooled into one events table;
- windows tile the recordings on a `stride` instead of surrounding events;
- the segmenter has an `"input"` extractor and channel positions, but no
  `"target"`;
- the split holds out whole subjects, so the validation loss measures
  reconstruction of recordings the encoder has never seen;
- the run saves the encoder alone, without the mask token and reconstruction layer.

Preprocessing (sampling rate, filters, scaling) is NeuralBench's default for EEG
tasks, so the encoder sees the same signal in pretraining and in evaluation. The
grid sweeps `mask_ratio`, the fraction of patches hidden.

## Running it

From `neuraltrain-repo`:

1. Install the `lightning` extra, and `moabb` for `Stieger2021Continuous`:

   ```bash
   pip install 'neuraltrain[lightning]' 'moabb>=1.7.1'
   ```

2. Check the wiring on one batch of a small recording, which MNE fetches on first
   use:

   ```bash
   python -m ssl_example.grids.test_run
   ```

3. Download the four datasets, once per machine (about 1.1 TB): training reads
   what is on disk and never fetches.

   ```bash
   python -m ssl_example.grids.download
   ```

4. Pretrain. The first run caches the preprocessed datasets; the run prints the path
   of the encoder when it finishes. Set `wandb_config` to `None` in
   `grids/defaults.py` to train without Weights & Biases, and edit `STUDIES` there to
   pretrain on other datasets.

   ```bash
   python -m ssl_example.grids.defaults
   python -m ssl_example.grids.run_grid  # mask_ratio x seed, on Slurm
   ```

5. Evaluate the encoder on a NeuralBench task:

   ```bash
   neuralbench eeg motor_imagery -m mae --checkpoint <path>/encoder.ckpt -w frozen_mean_linear
   ```

   NeuralBench rebuilds the same encoder (`neuralbench/models/mae.yaml`, whose
   `dim` and `patch_size` must match the pretraining config) and loads the
   weights; `frozen_mean_linear` freezes it and trains a linear probe on its mean
   token, so the score measures the pretrained representation. This task's dataset
   is in the pretraining data: to measure generalization to unseen data, pick a task
   on another dataset.

## The biosignal challenge

This example is the starter kit of the training stage of the
[EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io/). The
[training walkthrough](https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_pretrain_mae.html)
covers the same steps for the competition: which datasets back which track, how to
keep `mae.yaml` in step with your pretraining config, and how to submit a model
trained outside this repository.
