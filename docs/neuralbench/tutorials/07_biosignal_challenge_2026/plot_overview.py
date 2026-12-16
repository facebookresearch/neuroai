"""
Overview: EEG/EMG Foundation Challenge 2026
============================================

If you landed here from the competition website, start with the three boxes
below: they say what NeuralBench is, what the challenge is, and why one
documentation site covers both.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: :fas:`flask` What is NeuralBench?
      :class-card: sd-shadow-sm

      An open-source benchmark suite for NeuroAI models, developed at Meta
      FAIR and documented on this site. One CLI and one Python API download a
      dataset, preprocess it, train a model on it, and report a metric --
      across dozens of brain-modeling tasks on EEG, MEG, iEEG, fMRI, fNIRS,
      EMG and ECG. It is a research tool that exists independently of any
      competition.

   .. grid-item-card:: :fas:`trophy` What is the challenge?
      :class-card: sd-shadow-sm

      A competition on shift-robust decoding of biosignals, hosted and
      operated by Yneuro, Inria and UC San Diego. Four tracks, with
      submissions on Codabench from 21 September to 21 November 2026 (now
      closed) and winners announced at the Brain & Body Workshop at NeurIPS
      2026. The `competition website
      <https://neural-interfaces26.github.io/>`_ is the authoritative source
      for all of that.

.. admonition:: How the two fit together
   :class: important

   The challenge used NeuralBench as its **starter kit**, and the kit still
   works now that submissions have closed. Every track maps onto a
   NeuralBench task, so ``neuralbench <device> <task>`` reproduces that
   track's baseline on public data, including the training releases of the
   2026 Track 2 and Track 3 corpora.

   The two are not interchangeable. NeuralBench gives you the data pipeline,
   the baselines, and a number to beat; **scoring happened on Codabench**,
   against labels that stay confidential, and the numbers on these pages are
   sanity checks rather than leaderboard entries. Nothing in the rules
   required training with NeuralBench either -- see
   :doc:`Training a model <plot_pretrain_mae>` for the
   bring-your-own-model route.

The competition is organized as **four tracks**, each isolating one kind of
distribution shift:

1. **Track 1 -- EEG-to-Image** (cross-stimulus, and cross-subject in the
   sealed phase): retrieve the image a
   subject is viewing from a single EEG epoch, ranked against held-out
   candidates in a frozen DINOv2 embedding space. Headline metric:
   **Top-5 retrieval accuracy** (higher is better).
2. **Track 2 -- BCI decoding** (cross-session, cross-participant): decode
   one of three cued mental commands (motor imagery, mental calculation,
   word association) from short EEG windows, training on the early
   sessions of the public participants and scoring on their later sessions
   and on new participants. Headline metric: **balanced accuracy**,
   averaged across participant, session and recording-context cells
   (higher is better).
3. **Track 3 -- Sleep onset** (cross-night, cross-user): predict the
   seconds remaining until the first N2 epoch, from four-channel wearable
   EEG recorded at home. The evaluation cohort holds both sleepers seen
   in training and sleepers never seen in training. Headline metric:
   **W-bMAE in seconds** (lower is better) -- absolute error computed
   inside four time-to-onset ranges, weighted 10x / 5x / 3x / 1x from the
   nearest range outwards, then macro-averaged over seen and unseen
   subjects. The Muse warm-up scored W-bMAE per recording, averaged over
   recordings, which is what this starter kit computes.
4. **Track 4 -- EMG-to-Pose** (cross-user): regress 20 hand-joint angle
   trajectories from 16-channel wrist sEMG, on users and movement stages
   never seen during training. Headline metric: **mean absolute angular
   error**, averaged per subject, reported in degrees by the competition
   and logged in radians here (lower is better).

All four tracks accepted both task-specific models and foundation models, and
all four were scored under the same reproducibility audit -- the organizers
re-ran the top three submissions of each track.
"""

# %%
# Your first hour, in order
# -------------------------
#
# 1. :doc:`Install NeuralBench </neuralbench/install>` and let the first run
#    prompt you for ``DATA_DIR``, ``CACHE_DIR`` and ``SAVE_DIR``.
# 2. Run the :doc:`quickstart
#    </neuralbench/auto_examples/quickstart/01_run_first_task>` on the 1.5 GB
#    MNE sample dataset, to confirm the install trains at all before you
#    download anything large.
# 3. Pick your track below and read its page. Each one names the matching
#    NeuralBench task and the exact commands that reproduce its baseline.
# 4. Start the track's ``--download`` early -- on the default corpora of
#    Tracks 1 and 4 it is the long pole, measured in hours, so start on the
#    smaller dataset the track page names (see `Budgeting disk and the first
#    download`_).
# 5. Iterate on your model. :doc:`How to submit a model
#    <plot_submission_guide>` shows how a run maps onto the Codabench
#    submission format.

# %%
# Starter kit pages
# -----------------
#
# - :doc:`Training a model -- masked prediction on EEG <plot_pretrain_mae>`
# - :doc:`Track 1 -- EEG-to-Image <plot_track1_eeg_to_image>`
# - :doc:`Track 2 -- BCI decoding <plot_track2_eeg_to_bci>`
# - :doc:`Track 3 -- Sleep onset <plot_track3_sleep_onset>`
# - :doc:`Track 4 -- EMG-to-Pose <plot_track4_emg_to_pose>`
# - :doc:`How to submit a model <plot_submission_guide>`
#
# The training page is track-agnostic: it shows how to pretrain a
# foundation model and hand it to ``neuralbench``, whichever track you
# then score it on. Each track page follows the same shape:
#
# 1. What the track measures (data, shift, headline metric).
# 2. Where to find the task in ``neuralbench``, and how to change it.
# 3. Its exact split and the metric that selects the final checkpoint.
# 4. The commands that reproduce its baseline, with what each one costs.
# 5. Where the official competition data diverges from the default.

# %%
# Representative results
# ----------------------
#
# The table below summarizes NeuralBench results on **publicly
# available datasets that are similar in paradigm and modality** to
# the ones the competition used. These numbers are *not* the
# competition leaderboard -- the official tracks used distinct
# datasets, hidden evaluation sets, and rerun protocols. They are
# useful as a sanity check that your training pipeline behaves like
# the published baselines on the closest open data.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 22 18 18 18 18
#
#    * - Model
#      - Image (Top-5 %, higher)
#      - BCI (Bal. acc %, higher)
#      - Sleep (bMAE s, lower)
#      - EMG pose (MAE deg, lower)
#    * - Chance
#      - 2.50 +/- 0.09
#      - 24.06 +/- 1.04
#      - 205.42 +/- 0.00
#      - --
#    * - Dummy
#      - 2.50 +/- 0.00
#      - 25.00 +/- 0.00
#      - 299.90 +/- 0.00
#      - --
#    * - EEGNet
#      - 26.65 +/- 0.53
#      - 60.10 +/- 0.14
#      - 137.54 +/- 1.01
#      - --
#    * - REVE (foundation model)
#      - 83.10 +/- 0.51
#      - 72.00 +/- 0.38
#      - 134.27 +/- 7.53
#      - --
#    * - VEMG2Pose
#      - --
#      - --
#      - --
#      - 16.46 +/- 0.17
#
# Each cell is the mean +/- standard deviation over three seeds. The Image
# column is ``test/full_retrieval/top5_acc_subject-agg`` of ``image`` on
# ``Gifford2022Large`` (``--dataset gifford2022``), not on the task's
# default NOD-EEG.
# The BCI and Sleep columns are the benchmark versions of the tasks,
# ``motor_imagery`` and ``sleep_onset``, on ``Stieger2021Continuous``
# (``--dataset stieger2021``) and Sleep-EDF. Tracks 2 and 3 use
# ``_motor_imagery_stream`` and ``_sleep_onset_stream``, which default to the
# competition's training releases instead (``Dreyer2026Proteus`` and
# ``Interaxon2026Muse``), so their scores are not comparable with these
# columns (see the :doc:`Track 2 <plot_track2_eeg_to_bci>` and
# :doc:`Track 3 <plot_track3_sleep_onset>` pages).
#
# The pose column is in degrees, to match the published baseline, while
# the task logs ``val/mae`` in radians: multiply by 180 / pi to compare.

# %%
# Budgeting disk and the first download
# --------------------------------------
#
# ``--download`` is a one-off step per machine, but not a small one, and
# the track pages put it first for that reason: the default corpora run
# from about a gigabyte to several hundred, and the upstream server is
# usually slower than your disk. Check free space before starting one, and
# run it somewhere you can leave going for hours.
#
# Budget for **both** directories. ``--download`` fills ``DATA_DIR``;
# ``--prepare`` then writes a separate preprocessing cache under
# ``CACHE_DIR``, which is not the small one of the two -- for Track 4 it is
# larger than the raw data. Point them at different filesystems if only one
# of them is large.
#
# Both columns are measured after a full download and prepare of the
# default dataset:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 16 30 27 27
#
#    * - Track
#      - Dataset
#      - ``DATA_DIR`` (raw)
#      - ``CACHE_DIR`` (prepared)
#    * - 1 -- Image
#      - ``Gifford2022Large``
#      - ~220 GB
#      - ~13 GB
#    * - 2 -- BCI
#      - ``Dreyer2026Proteus``
#      - ~1.5 GB
#      - ~0.7 GB
#    * - 3 -- Sleep onset
#      - ``Interaxon2026Muse``
#      - ~1.1 GB
#      - ~1.1 GB
#    * - 4 -- EMG pose
#      - ``Salter2024Emg2pose``
#      - ~330 GB
#      - ~440 GB
#
# Track 4's cache exceeds its raw data because the 20 joint angles are
# cached as a second 2 kHz pass (~230 GB) alongside the EMG itself
# (~185 GB). The benchmark-version defaults behind the BCI and Sleep columns
# above are larger: ``Stieger2021Continuous`` takes ~940 GB raw (the NEMAR
# original, the copy MOABB converts on first read, and a second converted
# tree) and ~96 GB of cache, Sleep-EDF ~7 GB raw and ~18 GB of cache.
#
# These figures are larger than the archive sizes the competition website
# lists, which describe the compressed upstream releases rather than what
# lands on your disk after download and conversion.
#
# One thing the table cannot show: the cache is keyed on the
# *preprocessing* config, and models disagree about it. ``reve`` asks for
# 200 Hz where the benchmark default is 120 Hz, so running both baselines
# warms two caches rather than reusing one. Budget per model family you
# intend to run, not per track.
#
# Tracks 2 and 3 need no shortcut: their defaults are the competition's own
# training releases, each under 2 GB. Tracks 1 and 4 open with a cheaper way
# in, and neither needs the default corpus to exercise the pipeline end to
# end. Among Track 1's alternatives, ``Xu2024Alljoined`` is ~5 GB and under
# a minute to fetch, ``Xu2025Alljoined`` (Alljoined-1.6M) ~8.5 GB and ~8
# minutes (mostly its many small sidecar files), and
# ``Grootswagers2022Human`` ~75 GB. Track 4's ``--download --debug``
# fetches three subjects instead of 193.

# %%
# How much wall-clock to expect
# ------------------------------
#
# The track pages quote measured times for each command. Three things about
# *how* the commands run explain most of the variance between what they say
# and what you will see, and only the first is under your control:
#
# - **SLURM or not.** ``--prepare`` and the training runs dispatch through
#   the ``CLUSTER`` key in your config (see :doc:`/neuralbench/install`).
#   Where SLURM is available, ``--prepare`` fans the preprocessing out over
#   10 to 128 jobs, so the quoted 15 minutes is 15 minutes of *job wall
#   time*, not of compute. On one machine the same work runs serially and
#   takes proportionally longer.
# - **Three seeds, not one.** A full run is one job per model x dataset x
#   seed, and the default grid is three seeds. On SLURM they run
#   concurrently, so the command finishes in roughly the time of its slowest
#   job; locally they run one after another, so budget three times the
#   per-seed figure the track pages quote.
# - **Cache warmth.** ``--debug`` is the odd one out: it always runs
#   in-process on one GPU with a single seed, never on SLURM. That makes it
#   a genuine end-to-end check, but it also means skipping ``--prepare``
#   does not skip the preprocessing -- it just moves it into your debug run,
#   which is how a nominally 45-second sanity check becomes a 45-minute one.

# %%
# .. _reading-results:
#
# Collecting and plotting your results
# -------------------------------------
#
# Each finished job logs Lightning's test-metric table and returns the same
# numbers as a dictionary, which is what lands on disk. From a real
# ``sleep_onset`` job, abridged:
#
# .. code-block:: python
#
#    {'n_total_params': 1425, 'n_trainable_params': 1425,
#     'peak_cpu_memory_mb': 2040.26, 'peak_gpu_memory_mb': 15.89,
#     'test/bmae': 140.209, 'test/mae': 257.191, 'test/pearsonr': 0.4220,
#     'test/r2_score': -1.3576, 'test/rmse': 298.825,
#     'training_time_s': 314.687}
#
# The headline metric each track is scored on is one key of that dictionary,
# named on the track page. The rest is there to keep you honest about what
# produced it -- parameter counts, peak memory, and training time.
#
# Where you read it depends on the backend. Submitted to SLURM, the command
# returns as soon as the grid is queued: the terminal shows the config banner
# and nothing else, while each job's output goes to
# ``<SAVE_DIR>/<experiment>/logs/<user>/<jobid>_<n>``. Running in-process --
# ``--debug``, or ``CLUSTER: null`` -- puts the same output in front of you as
# it happens, which is why the track pages open with a debug run.
#
# Every run caches that dictionary under ``SAVE_DIR``.
# After the experiments you care about have finished, re-invoke the
# same CLI command with ``--plot-cached`` to aggregate results into
# comparison plots and CSV tables without retraining:
#
# .. code-block:: bash
#
#    # 1. Run the three EEG tracks (cached automatically); --dataset applies
#    #    to every task listed, so Track 1 gets its own command
#    neuralbench eeg image --dataset gifford2022 -m eegnet reve
#    neuralbench eeg _motor_imagery_stream _sleep_onset_stream -m eegnet reve
#
#    # 2. Aggregate cached results -- no retraining
#    neuralbench eeg image --dataset gifford2022 -m eegnet reve --plot-cached
#    neuralbench eeg _motor_imagery_stream _sleep_onset_stream -m eegnet reve --plot-cached
#
#    # 3. Track 4 lives under another device -- aggregate separately
#    neuralbench emg pose -m vemg2pose --plot-cached
#
# ``--plot-cached`` aggregates within a single device, so the EMG
# track is collected by its own invocation. Every invocation rewrites its
# device's output folder, so copy Track 1's tables before the second
# ``eeg`` call. Each one produces, under
# ``<SAVE_DIR>/outputs/<device>/core/<strategy>/`` (``lpft_no-agg_attentive`` with a
# foundation model such as REVE, else ``default``):
#
# - ``core_bar_chart.png`` -- bar chart per task and model.
# - ``core_results_table.csv`` -- raw per-task metrics.
# - ``core_rank_table.csv`` -- ranks per task.
#
# ``core/`` holds each task's default dataset only. Track 1 runs ``image`` on
# a non-default dataset, so its results land in ``full/<strategy>/`` instead
# (``full_table.csv`` and ``full_bar_chart_letter.png``).
#
# For programmatic access to the same data, instantiate
# :class:`~neuralbench.aggregator.BenchmarkAggregator` directly. The
# :doc:`/neuralbench/auto_examples/guides/01_visualize_results`
# tutorial walks through the full Python API, including how to
# customize the loss-to-metric mapping and the output directory.

# %%
# Resources and dependencies
# ---------------------------
#
# This starter kit relies on the following organizer-maintained
# open-source libraries:
#
# - :doc:`NeuralBench </neuralbench/index>` (this package): unified
#   benchmark suite.
# - `NeuralSet <https://facebookresearch.github.io/neuroai/stable/neuralset/index.html>`__
#   (`paper <https://arxiv.org/abs/2605.03169>`_): data loading, study
#   registry, event system.
# - `Braindecode <https://github.com/braindecode/braindecode>`_ and
#   `MOABB <https://github.com/NeuroTechX/moabb>`_: deep-learning EEG
#   architectures and BCI benchmarks.
# - `MNE-Python <https://mne.tools/>`_ and
#   `EEG-Dash <https://eegdash.org/>`_: signal-processing primitives.
#
# If ``neuralbench`` is not yet installed, follow the
# :doc:`installation guide </neuralbench/install>` and the
# :doc:`quickstart </neuralbench/auto_examples/quickstart/01_run_first_task>`
# before continuing.

# %%
# Known gaps in this starter kit
# -------------------------------
#
# The Track 2 and Track 3 pages run on the training releases of the
# competition corpora, but three pieces of the competition setup are
# missing here:
#
# 1. **Official Track 2 split (MI / Calc / Word, later sessions and new
#    participants, Graz + BrainHero).** The training release is on NEMAR as
#    ``nm000290`` (112 runs from 14 sessions of 10 participants, 41 EEG
#    channels at 500 Hz), and is the default dataset of
#    ``_motor_imagery_stream``, as a local subject-disjoint baseline, not
#    the official cross-session and cross-participant split or the sealed
#    evaluation. Add ``--dataset dreyer2023`` for ``Dreyer2023Large``, 2
#    classes on held-out subjects, the corpus of the early warm-up.
#    ``Scherer2015Individually`` covers the cross-session, multi-command
#    side of the task.
# 2. **Sealed Muse sleep-onset score.** The training set is on NEMAR as
#    ``nm000287`` (540 recordings from 203 participants, four EEG channels
#    at 128 Hz), and is the default dataset of ``_sleep_onset_stream``, as
#    the warm-up set. It uses the supplied 500/40 session split and scores
#    the warm-up's per-recording W-bMAE, not the sealed seen/unseen
#    macro-average. Sleep-EDF (``--dataset kemp2000analysis``) and the
#    additional clinical PSG datasets remain proxy datasets; see Track 3 for
#    the evaluation limitations.
# 3. **Hidden evaluation sets.** All four tracks are scored against labels
#    that stay confidential (the Alljoined evaluation cohort, later
#    Graz/BrainHero sessions, the Muse evaluation cohort, and the EMG2Pose
#    evaluation cohort). The numbers above are sanity checks, not
#    leaderboard scores.
#
# If you spot something out of date, or anything else in this starter
# kit that could be clearer, please open an issue or a pull request on
# `the neuroai repository <https://github.com/facebookresearch/neuroai>`_.
