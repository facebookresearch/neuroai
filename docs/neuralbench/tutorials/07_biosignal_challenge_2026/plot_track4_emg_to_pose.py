"""
Track 4 -- EMG-to-Pose (cross-user regression)
================================================

.. image:: https://neural-interfaces26.github.io/exports/emg-to-pose.gif
   :alt: 20 hand-joint angles regressed from 16-channel wrist sEMG
   :target: https://neural-interfaces26.github.io/tracks.html
   :width: 100%

Given 16-channel surface EMG (sEMG) recorded from a wristband during
everyday movement, predict the corresponding trajectory of 20 hand-joint
angles. The competition tests **cross-user** generalization, and adds two
more held-out axes on top, so a model has to survive changes in anatomy,
wristband placement and kinematic context at once.

- **Shift**: held-out users, held-out movement stages, and unseen
  combinations of known users and stages.
- **Headline metric**: mean absolute angular error, averaged within each
  subject and then equally across subjects (lower is better). The task
  trains and logs radians; the competition and the paper report the error
  in degrees.
- **Data**: ``emg2pose`` / NM000281 (193 participants, 25,253
  recordings, 370 hours, 29 movement stages, 2 kHz). The hidden evaluation
  cohort follows the same protocol, pairing 16-channel wrist sEMG with
  20 UmeTrack joint angles.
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
# - `Official Track 4 guide <https://neural-interfaces26.github.io/tracks.html>`__
#   -- rules, data access, prizes, leaderboard. Authoritative on every
#   competition matter; this page only covers the code.
# - :doc:`How to submit a model <plot_submission_guide>`.
#
# Note that this is the one track on another device: its tasks live under
# ``neuralbench emg``, not ``neuralbench eeg``, which also means it is
# aggregated separately by ``--plot-cached``.

# %%
# Where to find this task in NeuralBench
# --------------------------------------
#
# The matching task in NeuralBench is :doc:`/neuralbench/tasks/emg/pose`.
#
# - **CLI**: ``neuralbench emg pose``
# - **Default dataset**: ``Salter2024Emg2pose`` (16-channel sEMG paired
#   with motion-capture hand pose).
# - **Model**: ``VEMG2Pose``, the paper's regression baseline.
# - **Target**: a dense 20-joint angle trajectory for each 5-s window.
# - **Test split**: the paper scores three held-out sets separately, and this
#   task keeps the ``user_stage`` one -- unseen combinations of known users
#   and stages -- so a single ``test/mae`` means something.
# - **Headline metric key**: ``test/mae`` (radians; x57.29578 for
#   degrees), pooled over windows. ``test/mae_subject_mean`` averages per
#   subject first, as the competition's metric does.
#
# **What the config is.** A NeuralBench task is one ``config.yaml``, and
# nothing else: a YAML overlay on the ``neuralbench/defaults/`` configs naming
# the study to load, how to split it, what the target is, the loss, and the
# metrics. Reading it is the fastest way to know exactly what the baseline
# does.
#
# .. dropdown:: Show ``tasks/emg/pose/config.yaml``
#
#    .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/emg/pose/config.yaml
#       :language: yaml
#       :lines: 7-

# %%
# Split and model selection
# --------------------------
#
# **Split.** The emg2pose paper's own train / validation / test partition
# is used verbatim: ``PredefinedSplit`` reads the ``split`` column the
# study carries from the upstream metadata rather than drawing folds here,
# so nothing is randomized and ``valid_split_by`` is left unset.
#
# The paper scores three held-out scenarios separately -- unseen users,
# unseen movement stages, and unseen *combinations* of the two -- and a
# pooled ``test/mae`` over all three would match none of them. The task
# therefore keeps only the third at test time, via
# ``query: "split != 'test' or generalization == 'user_stage'"``.
# Validation keeps both of its scenarios.
#
# So this is **not** a held-out-user split. Both the users and the movement
# stages in the test set appear elsewhere in the data; what the model has
# never seen is a given user performing a given stage. That is also exactly
# the partition Codabench scored during warm-up, so the errors here and a
# warm-up leaderboard score come from the same windows -- after converting
# radians to the degrees Codabench reported. ``test/mae_subject_mean`` is the
# one that, like the competition's metric, averages per subject first.
#
# **Model selection.** The checkpoint with the lowest **``val/mae``** is
# kept -- validation mean absolute angular error in radians, the same
# quantity as the headline ``test/mae``. This track trains longer than the
# EEG ones: at most 100 epochs, with early stopping after 20 epochs without
# improvement. (The paper allows 500 epochs with patience 50; the task caps
# it to fit inside SLURM's two-day limit.)
#
# **How to change it**, in increasing order of effort:
#
# - ``-m <model>`` and ``-w <preset>`` swap the architecture and the
#   adaptation strategy (frozen probe, LoRA, full fine-tuning) without
#   touching any file. ``-m neuropose`` and ``-m sensingdynamics`` select the
#   paper's other two regression baselines.
# - This task ships no ``datasets/`` variants -- emg2pose is the only corpus
#   registered for it -- so there is nothing to select with ``--dataset``.
# - Anything else -- window length, learning rate, the split -- is a config
#   edit. From Python, pass dotted keys to
#   :func:`~neuralbench.evaluate_model` (``overrides={"data.duration":
#   2.0}``). From a source checkout (``pip install -e``), edit
#   ``config.yaml`` directly, or add a ``datasets/*.yaml`` variant and select
#   it with ``--dataset``. Both routes are described in :doc:`Adding a new
#   task </neuralbench/auto_examples/guides/02_add_task>`.

# %%
# Reproducing the baseline
# ------------------------
#
# emg2pose is served through EEG-Dash, which the base install does not
# pull, so install it first: ``pip install 'eegdash>=0.8.2'``.
#
# .. tip::
#    This task ships no smaller dataset variant, but ``Salter2024Emg2pose``
#    scopes its download to the study query, so ``--download --debug`` fetches
#    only the three subjects the debug run uses instead of all 193. Following
#    it with a plain ``--debug``, which builds its own cache in-process,
#    exercises the whole path before you commit to the ~330 GB corpus;
#    ``--prepare`` and the full runs need all of it.
#
# Every command below passes ``-m vemg2pose``, ``--download`` and
# ``--prepare`` included. That is not decoration: the model config widens
# ``data.duration`` to 5.895 s, adding the 1790 samples of TDS left context
# the model needs to emit the 10000 frames emg2pose scores. Preparing the
# cache without it caches 5.0 s windows the training run cannot use.
#
# .. code-block:: bash
#
#    # 1. Download emg2pose / NM000281 into DATA_DIR: ~330 GB across 76k files,
#    #    hours over a typical link. One-off per machine, and safe to interrupt
#    #    and re-run.
#    neuralbench emg pose -m vemg2pose --download
#
#    # 2. Preprocess into CACHE_DIR -- window the ~25k recordings and pair
#    #    them with the joint-angle trajectories once, so every later run reads
#    #    the cache instead. ~25 min spread over 128 SLURM jobs. Budget
#    #    ~440 GB: more than the raw download, because the 20 joint angles are
#    #    cached as a second 2 kHz pass (~230 GB) alongside the EMG (~185 GB).
#    neuralbench emg pose -m vemg2pose --prepare
#
#    # 3. Sanity check before you queue anything: 2 epochs, a data subset, one
#    #    seed, always in-process, so progress lands in your terminal. ~1 min
#    #    on one V100 with the cache warm.
#    neuralbench emg pose -m vemg2pose --debug
#
#    # 4. Full paper regression baseline. ~2.5 h per seed, and the default grid
#    #    is three seeds (concurrent on SLURM). ``-m neuropose`` is ~4 h.
#    neuralbench emg pose -m vemg2pose
#
# Step 4 caches the test-metric dictionary under ``SAVE_DIR`` -- ``test/mae``
# in radians, so multiply by 57.29578 to compare with the paper's degrees --
# and re-running with ``--plot-cached`` turns those cached metrics into
# comparison plots and CSV tables without retraining. On SLURM it returns as
# soon as the grid is queued, so the numbers appear in the job logs rather
# than your terminal; see :ref:`reading-results`.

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
#    print(check_model(my_model, "emg", "pose"))  # shapes only, seconds
#    scores = evaluate_model(my_model, "emg", "pose", name="my-fm", debug=True)
#
# See :doc:`Evaluating your own model
# </neuralbench/auto_examples/quickstart/03_evaluate_your_own_model>` for what
# ``forward`` has to accept, the adaptation presets, and how to fan the runs
# out to SLURM.

# %%
# Scope and data handling
# -----------------------
#
# NeuralBench implements the paper's ``regression_vemg2pose`` setting.
# The autoregressive tracking setting, which also conditions on an initial
# pose and previous predictions, is outside this task's scope.
#
# The paper split comes from the BIDS ``scans.tsv``, falling back to the
# upstream ``emg2pose_metadata.csv`` on releases whose ``scans.tsv`` omits it.
# ``BAD_IK`` events mark intervals without inverse-kinematics labels, and any
# window overlapping one is dropped from every split; padded recording tails
# are not segmented into training windows either. Joint angles stay in the
# radians emg2pose trains on, so the loss and metrics are radians too. EMG is
# scaled from SI volts to microvolts (``scale_factor: 1e6``) to match emg2pose.
# Alongside pooled ``test/mae``, the task logs the mean and sample SD of the
# per-user MAE as ``test/mae_subject_mean`` and ``test/mae_subject_std``.
#
# .. warning::
#
#    emg2pose is released under CC-BY-NC-SA-4.0, and UmeTrack under
#    CC-BY-NC-4.0. Both licenses are non-commercial.
