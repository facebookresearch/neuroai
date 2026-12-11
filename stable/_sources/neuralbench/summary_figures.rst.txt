.. _summary_figures:

Summary figures
===============

``--plot-cached`` turns the results on disk into tables and figures. It
retrains nothing, and skips experiments that have not run:

.. code-block:: bash

   neuralbench meg all -m all --dataset all --plot-cached

The examples below show what each figure looks like, on the NB-MEG results
of December 2026 (the capability sweeps: November 2026).

Output layout
-------------

Outputs are nested by device, suite, then foundation-model adaptation preset.
Every preset folder holds the same files, with the baselines and task-specific
models as the shared reference (``default/`` when no foundation model ran).

.. code-block:: text

   SAVE_DIR/outputs/<device>/
   ├── core/                     # NeuralBench (one dataset per task)
   │   ├── lpft_no-agg_attentive/  # the default preset; one folder per -w preset
   │   └── all_strategies/         # cross-preset views (several -w presets)
   ├── full/<preset>/            # Extended (every dataset)
   ├── lite/all_strategies/      # cross-preset summary on the Lite items
   ├── perturb/                  # capability sweeps
   ├── sensitivity/              # sensitivity sweeps (tables only)
   └── other/                    # computational stats, data scaling

Leaderboard
-----------

``core/<preset>/category_leaderboard_perfect.{md,tex,html}`` is the
leaderboard: each model's NeuralBench score (the ``Global`` column) and
category scores, mean ± std over seeds, ``†`` for a partial category.
``category_scores_perfect.csv`` holds the same scores on the 0--1 scale, with
the ``n_tasks`` / ``n_tasks_total`` coverage behind each.

.. figure:: images/summary_figures/category_dotplot_perfect.png
   :alt: Dot plot of each model's NeuralBench score and category scores

   ``category_dotplot_perfect``: the leaderboard as a dot plot, with the 95 %
   interval of the NeuralBench score over resampled task sets; hollow markers
   cover part of a category.

.. figure:: images/summary_figures/category_rank_intervals_perfect.png
   :alt: Each model's rank in every column of the leaderboard, with intervals

   ``category_rank_intervals_perfect``: each model's rank in every column, with
   its 95 % interval; the CSV of the same name adds each model's probability of
   ranking first.

Per-task results
----------------

.. figure:: images/summary_figures/core_bar_chart.png
   :alt: One panel per task, one bar per model, grouped by category

   ``core_bar_chart``: one panel per task and one bar per model, grouped by
   category, with each category's mean normalized rank on the left; hatched
   bars mark models that saw the dataset in pretraining.

.. figure:: images/summary_figures/core_rank_boxplot.png
   :alt: Box plot of each model's per-task ranks

   ``core_rank_boxplot``: the distribution of each model's per-task ranks,
   from the best to the worst mean normalized rank.

.. figure:: images/summary_figures/core_normalized_summary.png
   :alt: Best and mean foundation and task-specific models per task

   ``core_normalized_summary``: the best and the mean foundation and
   task-specific models on each task, on the normalized scale.
   ``core_normalized_summary_task_max`` normalizes by the best model on each
   task instead of the perfect score.

The same results as tables: ``core_results_table.csv`` (mean ± std),
``core_rank_table.csv`` (ranks) and ``core_results_long.csv`` (one row per
model, task and seed, for your own analyses).

Adaptation presets
------------------

With several ``-w`` presets, ``core/all_strategies/`` compares every model and
preset pair, and ``lite/all_strategies/`` holds the ``adaptation_summary`` of
the Lite items.

.. figure:: images/summary_figures/adaptation_summary.png
   :alt: Mean normalized score of each foundation model per preset

   ``adaptation_summary``: on the tasks every preset ran, each foundation
   model's mean normalized score per preset, the gain per category over the
   cheapest preset, and how often each preset is the best.

.. figure:: images/summary_figures/adaptation_rank_boxplot.png
   :alt: Box plot of per-task ranks of every model and preset pair

   ``adaptation_rank_boxplot``: per-task ranks of every model and preset pair,
   ordered as ``core_rank_boxplot``.

Extended suite
--------------

.. figure:: images/summary_figures/full_bar_chart_letter.png
   :alt: Per-dataset bar chart

   ``full/<preset>/full_bar_chart_letter``: per-dataset results of the tasks
   with several datasets, one row per task (here the NB-MEG ``image`` row).

``full_table.csv`` and ``full_results_long.csv`` hold the per-dataset results;
the latter is the input of :ref:`Lite selection <lite-selection>`.

Capability sweeps
-----------------

``perturb/`` holds the outputs of the :doc:`capability sweeps <capability>`:
a leaderboard and a CSV per subscore, and the figures below.

.. figure:: images/summary_figures/capability_dotplot_levels.png
   :alt: Clean score and capability subscores of each model

   ``capability_dotplot_<subscore>`` (here ``levels``): each model's clean
   score and capability subscores, each band showing the loss from the sweep's
   least-degraded level.

``perturb_<axis>.png`` draws each model's score against the levels of one
sweep.

The :doc:`sensitivity sweeps <sensitivity>` write tables only.

Other outputs
-------------

``other/computational_stats.json`` records the training time, peak memory and
parameter count of each experiment. ``neuralbench-repo/neuralbench/scripts/count_model_params.py``,
run from the repository root, writes the parameter counts the tables and figures
read; rerun it when model arguments change.
