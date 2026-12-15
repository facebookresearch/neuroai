"""
Track 2 -- BCI decoding (cross-session, cross-participant)
===========================================================

.. image:: https://neural-interfaces26.github.io/exports/bci-decoding.gif
   :alt: Three cued mental commands decoded on an unseen later session
   :target: https://neural-interfaces26.github.io/tracks.html
   :width: 100%

Given short EEG windows recorded while a user performs one of three
cued mental commands (kinesthetic motor imagery, mental calculation, or
word association), decode the active command. The competition tested
**cross-session** and **cross-participant** generalization: models trained
on the early sessions of the public participants and were scored on later
sessions of those participants and on entirely new participants, without
access to the hidden labels.

- **Shift**: early sessions -> later sessions of the same users, and seen
  users -> new users (Graz and BrainHero interfaces).
- **Headline metric**: balanced accuracy averaged across participant,
  session and recording-context (Graz or BrainHero) cells (higher is
  better).
- **Data**: the PROTEUS acquisition program (Inria Bordeaux). The public
  release has 112 runs from 14 sessions of 10 participants (two with their
  first three sessions, eight with their first session), 41 EEG channels at
  500 Hz. The sealed evaluation set combines later sessions of those
  participants with new participants; its composition is undisclosed, and
  its windows were not served in acquisition order.

.. note::
   The training release of the official Track 2 corpus is available as
   `NEMAR nm000290, version 1.0.0 <https://doi.org/10.82901/nemar.nm000290>`__:
   112 runs from 14 sessions of 10 participants, 41 EEG channels at
   500 Hz (CC-BY-4.0). It is the default dataset of ``neuralbench eeg
   _motor_imagery_stream``, which runs a local subject-disjoint benchmark
   on it, not the official split or the sealed evaluation.
   `Starter-kit analogs`_ below lists the other NeuralBench tasks that
   come closest, one per axis of the official task.
"""

# %%
# New to NeuralBench? Start here
# ------------------------------
#
# This page is a track guide, not an introduction to the ecosystem. If you
# arrived straight from the competition website:
#
# - :doc:`Challenge overview <plot_overview>` -- what NeuralBench is, how it
#   relates to the competition, and the baseline numbers for all four tracks.
# - :doc:`Installation </neuralbench/install>` and the :doc:`quickstart
#   </neuralbench/auto_examples/quickstart/01_run_first_task>` -- get a task
#   running on a 1.5 GB dataset before you download anything large.
# - `Official Track 2 guide <https://neural-interfaces26.github.io/tracks.html>`__
#   -- rules, data access, prizes, leaderboard. Authoritative on every
#   competition matter; this page only covers the code.
# - :doc:`How to submit a model <plot_submission_guide>`.

# %%
# Where to find this task in NeuralBench
# --------------------------------------
#
# NeuralBench has two versions of this task. **``_motor_imagery_stream`` is
# the one closer to the competition**: same corpus, same three classes,
# windows scored one at a time.
#
# - ``_motor_imagery_stream`` scores each session one window at a time,
#   forward in time: test windows come one per batch, its runs in recording
#   order, and a model's optional ``reset_state()`` is called on a fresh copy
#   of the model at the start of each session (``stream_by: stream_id``, a
#   ``data.group_ids`` field over ``[subject, session]``, see :doc:`Modifying the training loop
#   </neuralbench/auto_examples/guides/04_modify_training_loop>`). A stateful
#   model can therefore adapt to a session as it goes, across its runs, but
#   carries nothing over to the next one. The sealed phase did not serve
#   windows in acquisition order, so a model that relies on time order
#   within a session gains nothing there. Validation stays batched; set
#   ``data.val_batch_size: 1`` to select checkpoints on streams too, at
#   several times the training cost. The leading underscore only keeps the
#   task out of ``neuralbench eeg all``.
# - :doc:`/neuralbench/tasks/eeg/motor_imagery` is the NeuralBench benchmark
#   version, which scores windows independently, in batches. The baseline
#   numbers in the :doc:`challenge overview <plot_overview>` come from it, on
#   ``Stieger2021Continuous`` (``--dataset stieger2021``, 62 subjects of
#   4-class MI). With ``--dataset dreyer2026proteus`` it tests on the same
#   trials as ``_motor_imagery_stream``, but with its own preprocessing and
#   a 0.5-2.5 s window that ends before the feedback (from ~2.6 s).
#
# Both versions share the split, target and loss. ``_motor_imagery_stream``
# also feeds the signal in microvolts, without the default per-recording
# scaler or clamping (resampling and filters stay; to scale each window, see
# :ref:`preprocessing-inside-the-model`), adds the per-session
# balanced accuracy, defaults to the competition corpus, and ships
# only the two other dataset variants these pages use, ``dreyer2023`` and
# ``tangermann2012``; the other MI corpora are variants of ``motor_imagery``.
#
# - **CLI**: ``neuralbench eeg _motor_imagery_stream``
# - **Dataset**: ``Dreyer2026Proteus`` (NEMAR nm000290, ~1.5 GB), the
#   training release of the official corpus: 10 participants, 41-channel
#   EEG, the three cued commands -- motor imagery, mental subtraction, word
#   generation -- with the Graz and BrainHero interfaces. Each window covers
#   1-5 s after a cue. Every run mixes the three commands in random order.
# - **Shift**: held-out subjects, the cross-participant half of the
#   competition's shift but not its cross-session half. Use it to validate
#   the training pipeline and architecture choice.
# - **Headline metric key**: ``test/bal_acc_stream_mean`` (balanced accuracy
#   per subject and session, averaged over sessions). The competition also
#   split each session by recording context, which this key does not.
#
# ``--dataset dreyer2023`` selects ``Dreyer2023Large`` (87 subjects,
# 27-channel EEG, 2-class motor imagery -- left hand / right hand, ~19 GB),
# the corpus Codabench scored Track 2 against during the early warm-up
# phase (the competition site lists it as the legacy warm-up).
#
# **What the config is.** A NeuralBench task is one ``config.yaml``, and
# nothing else: a YAML overlay on the ``neuralbench/defaults/`` configs naming
# the study to load, how to split it, what the target is, the loss, and the
# metrics. Reading it is the fastest way to know exactly what the baseline
# does.
#
# .. dropdown:: Show ``tasks/eeg/_motor_imagery_stream/config.yaml``
#
#    .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/_motor_imagery_stream/config.yaml
#       :language: yaml
#       :lines: 7-
#
# .. dropdown:: Show ``tasks/eeg/_motor_imagery_stream/datasets/dreyer2023.yaml``
#
#    .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/_motor_imagery_stream/datasets/dreyer2023.yaml
#       :language: yaml
#       :lines: 7-
#
# **How to change it**, in increasing order of effort:
#
# - ``--dataset <name>`` merges
#   ``tasks/eeg/_motor_imagery_stream/datasets/<name>.yaml`` over the base config.
# - ``-m <model>`` and ``-w <preset>`` swap the architecture and the
#   adaptation strategy (frozen probe, LoRA, full fine-tuning) without
#   touching any file.
# - Anything else -- window length, learning rate, split -- is a config edit.
#   From Python, pass dotted keys to :func:`~neuralbench.evaluate_model`
#   (``overrides={"data.duration": 3.0}``). From a source checkout
#   (``pip install -e``), edit ``config.yaml`` directly, or add your own
#   ``datasets/*.yaml`` variant beside the existing ones and select it with
#   ``--dataset``. Both routes are described in :doc:`Adding a new task
#   </neuralbench/auto_examples/guides/02_add_task>`. The split is
#   the field to reach for here: see `Adapting to the competition setup`_.

# %%
# Split and model selection
# --------------------------
#
# **Split (task default ``Dreyer2026Proteus``).** Subject-level
# 60 / 20 / 20 drawn by ``SklearnSplit`` with ``split_by: subject`` and both
# seeds fixed at 33, which on 10 participants resolves to **6 train /
# 2 validation / 2 test** (1,521 / 379 / 755 windows). Every session of a
# participant lands in the same fold.
#
# **Split (``--dataset dreyer2023``).** Subject-level and predefined, not
# random. ``Dreyer2023Large`` pools the study's parts A (subjects 1-60),
# B (61-81) and C (82-87); ``PredefinedSplit`` assigns **all 21 subjects of
# part B to test** and everything else to train, then holds out 20 % of the
# remaining subjects as validation (``valid_split_by: subject``, seed 33).
# Part B is used for test because six part-C subjects are re-recordings of
# part-A subjects under different IDs, so carving test out of A or C could
# leak a person across folds. Every subject therefore appears in exactly one
# fold, and the partition is identical on every machine.
#
# That part-B test partition was the early Codabench warm-up evaluation
# set, so a ``test/bal_acc_stream_mean`` from this configuration and a score
# from that warm-up are computed on the same windows.
#
# Either way the starter-kit shift is *cross-subject* only, while the sealed
# phase combined *cross-session* and *cross-participant* shifts. See
# `Adapting to the competition setup`_ for what changes.
#
# **Model selection.** The checkpoint with the highest
# **``val/bal_acc_stream_mean``** is kept -- the headline metric, just on the
# validation fold. Training runs for at most 40 epochs and stops early after
# 10 epochs without improvement; only that single best checkpoint is scored on
# test.
#
# Averaging over sessions makes every session count equally regardless of
# how many windows it holds. ``test/bal_acc``, also logged, pools all
# windows instead -- a different number from the same predictions.

# %%
# Reproducing the baseline
# ------------------------
#
# .. code-block:: bash
#
#    # 1. Download Dreyer2026Proteus into DATA_DIR: ~1.5 GB. One-off per
#    #    machine, and safe to interrupt and re-run.
#    neuralbench eeg _motor_imagery_stream --download
#
#    # 2. Preprocess into CACHE_DIR -- resample, filter and window
#    #    every recording once, so each later run reads the cache instead.
#    #    No GPU needed, and it fans out over SLURM when one is configured.
#    neuralbench eeg _motor_imagery_stream --prepare
#
#    # 3. Sanity check before you queue anything: 2 epochs, a data subset, one
#    #    seed, always in-process, so progress lands in your terminal. Name
#    #    the model you actually plan to run -- a bare --debug takes the
#    #    config default, which is EEGNet.
#    neuralbench eeg _motor_imagery_stream -m eegnet --debug
#
#    # 4. Same check for the foundation model. The first build pulls REVE's
#    #    weights from the HuggingFace Hub, which needs network access; doing
#    #    it here rather than in a queued run keeps any failure in your
#    #    terminal instead of a job log.
#    neuralbench eeg _motor_imagery_stream -m reve --debug
#
#    # 5. Full baseline -- task-specific model (EEGNet). The default grid is
#    #    three seeds (concurrent on SLURM).
#    neuralbench eeg _motor_imagery_stream -m eegnet
#
#    # 6. Full baseline -- foundation model (REVE): an attentive probe, then
#    #    fine-tuned end to end (the default lpft_no-agg_attentive preset).
#    #    ~69M parameters against EEGNet's ~1.5k, all of them trainable here,
#    #    so this one wants a data-center GPU rather than a laptop; it also
#    #    applies its own preprocessing (200 Hz, scaled) instead of the
#    #    task's, warming a second cache. Its scaler is fit on each whole
#    #    recording, which a streamed submission cannot do, so its test score
#    #    is optimistic.
#    neuralbench eeg _motor_imagery_stream -m reve
#
# Add ``--dataset dreyer2023`` to any of these commands to run on the
# warm-up corpus (~19 GB), or ``--dataset tangermann2012`` for BCI
# Competition IV-2a: 9 subjects of 22-channel four-class MI in under 1 GB,
# with the whole download-prepare-train loop in well under an hour (~15 min
# to prepare, ~2 min per training seed) against a well-known published
# baseline. Both are served by MOABB, which the base install does not pull,
# so install it first: ``pip install 'moabb>=1.7.1'``.
#
# The baseline numbers in the :doc:`challenge overview <plot_overview>` come
# from ``neuralbench eeg motor_imagery --dataset stieger2021``, on
# ``Stieger2021Continuous``: 62
# subjects split **36 train / 13 validation / 13 test** by the same
# ``SklearnSplit``. Budget ~940 GB on disk (~640 GB, plus ~300 GB for the
# copy MOABB converts on first read), ~96 GB of cache and ~65 min of
# preparation over 75 SLURM jobs, then ~30 min per EEGNet seed and ~2.5 h
# per REVE seed. Do not skip ``--prepare`` there: a cold-cache ``--debug``
# on that corpus spent ~45 min doing the same work serially in-process.
#
# :ref:`pretrained-weights` covers the hub cache, and no run has a CPU
# fallback -- ``--debug`` included.
#
# Steps 5 and 6 cache the test-metric dictionary under ``SAVE_DIR``, and
# re-running the same command with ``--plot-cached`` turns those cached
# metrics into comparison plots and CSV tables without retraining. Those
# plots and tables rank on ``test/bal_acc``, pooled over windows; read
# ``test/bal_acc_stream_mean`` from each run's dictionary. On SLURM they
# return as soon as the grid is queued, so the numbers appear in the job logs
# rather than your terminal; see :ref:`reading-results`.

# %%
# Evaluating a model of your own
# ------------------------------
#
# A model that lives in your own codebase needs no YAML here:
# :func:`~neuralbench.evaluate_model` takes the built instance, wraps it in a
# probe sized to the task, and returns the scores as a DataFrame.
#
# .. code-block:: python
#
#    from neuralbench import check_model, evaluate_model
#
#    print(check_model(my_model, "eeg", "_motor_imagery_stream"))  # shapes only, seconds
#    scores = evaluate_model(my_model, "eeg", "_motor_imagery_stream", name="my-fm", debug=True)
#
# See :doc:`Evaluating your own model
# </neuralbench/auto_examples/quickstart/03_evaluate_your_own_model>` for what
# ``forward`` has to accept, the adaptation presets, and how to fan the runs
# out to SLURM.

# %%
# Starter-kit analogs
# ---------------------
#
# The training release of the official corpus (first row) has the three
# mental commands and both interfaces. The four public corpora the competition
# pointed to are split across four NeuralBench tasks; each covers a different
# axis of Track 2, and all are worth training on:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 34 30 36
#
#    * - Command
#      - Dataset
#      - What it gives you
#    * - ``neuralbench eeg _motor_imagery_stream``
#      - ``Dreyer2026Proteus`` (task default, NEMAR nm000290)
#      - The training release of the official corpus: the three commands
#        with the Graz and BrainHero interfaces, 41 EEG channels, split on
#        held-out subjects.
#    * - ``neuralbench eeg _motor_imagery_stream --dataset dreyer2023``
#      - ``Dreyer2023Large`` (warm-up corpus)
#      - 87 subjects of 2-class MI, split on held-out subjects, and the
#        corpus Codabench scored against during the early warm-up.
#    * - ``neuralbench eeg motor_imagery --dataset stieger2021``
#      - ``Stieger2021Continuous``
#      - The most data by far (62 subjects, 615 h) for the motor-imagery
#        class, cross-subject, and the source of the published baseline
#        numbers.
#    * - ``neuralbench eeg mental_imagery``
#      - ``Scherer2015Individually``
#      - The closest paradigm match: five cued mental tasks including
#        arithmetic and letter association, split **cross-session**
#        (session 1 held out as test).
#    * - ``neuralbench eeg mental_arithmetic``
#      - ``Zyma2019Electroencephalograms``
#      - Mental calculation against a rest baseline, 36 subjects.
#
# Every other MI corpus registered in
# :doc:`/neuralbench/tasks/eeg/motor_imagery` (Barachant2012, Zhou2016, ...)
# can be selected with ``neuralbench eeg motor_imagery --dataset <name>``.

# %%
# Adapting to the competition setup
# ----------------------------------
#
# The task already runs on the public release of the official corpus, with
# its three classes, and its subject-disjoint split already covers the
# cross-participant half of the sealed regime. The cross-session half cannot
# be rebuilt locally: the later sessions are private, and only two public
# participants have more than one session. The closest proxy holds out the
# last released session of those two participants as test, with the
# ``neuralbench.transforms.PredefinedSplit`` already used by
# ``mental_imagery``, ``reaction_time`` and ``psychopathology`` and a
# ``test_split_query`` on subject and session.
#
# Submissions could dispatch internally to per-subject sub-models using the
# per-example metadata dictionary ``m`` (subject, session, run, paradigm),
# but only for participants seen in training. Re-training on the hidden
# later sessions was forbidden.
