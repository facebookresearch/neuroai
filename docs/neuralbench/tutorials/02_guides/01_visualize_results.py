"""
Visualizing benchmark results
=============================

Use :class:`~neuralbench.aggregator.BenchmarkAggregator` to collect test
metrics from completed experiments and produce comparison plots and
summary tables.
"""

# %%
# How it works
# -------------
#
# ``BenchmarkAggregator`` is the built-in tool for visualizing
# results.  It wraps a list of
# :class:`~neuralbench.main.Experiment` objects and, when
# ``.run()`` is called:
#
# 1. Calls ``experiment.run()`` on each experiment to collect
#    (or retrieve from cache) the test-metric dictionary.
# 2. Merges each result dict with the experiment config into a
#    single DataFrame.
# 3. Maps each loss type to a primary metric and produces:
#
#    - A **bar chart** (``SAVE_DIR/outputs/eeg/core/lpft_no-agg_attentive/core_bar_chart.png``)
#    - A **results table** (``SAVE_DIR/outputs/eeg/core/lpft_no-agg_attentive/core_results_table.csv``)
#    - A **rank table** (``SAVE_DIR/outputs/eeg/core/lpft_no-agg_attentive/core_rank_table.csv``)
#
# Outputs are organized by device (``SAVE_DIR/outputs/eeg/``, ``.../meg/``, ...),
# then into four subfolders: ``core/`` (NeuralBench: one dataset per task,
# e.g. ``NeuralBench-EEG v2.0`` for an EEG run), ``full/`` (Extended:
# per-dataset breakdowns, e.g. ``NeuralBench-EEG-Extended v2.0``), ``lite/``
# (adaptation comparisons on the Lite items) and ``other/`` (data scaling,
# computational stats, ...).  Sweeps add ``perturb/`` and ``sensitivity/``.  ``core/`` and ``full/`` hold one folder per
# foundation-model adaptation strategy (``lpft_no-agg_attentive/`` unless ``-w`` is
# passed, ``default/`` when no foundation model ran).

# %%
# Triggering it from the CLI
# ----------------------------
#
# The simplest way to use ``BenchmarkAggregator`` is the
# ``--plot-cached`` flag.  After experiments have been run (and
# cached), re-invoke the CLI with ``--plot-cached`` to collect the
# stored results and generate all outputs without retraining:
#
# .. code-block:: bash
#
#    # First, run experiments (results are cached automatically)
#    neuralbench eeg audiovisual_stimulus sleep_stage -m eegnet eegconformer
#
#    # Then, re-run with --plot-cached to generate comparison outputs
#    neuralbench eeg audiovisual_stimulus sleep_stage -m eegnet eegconformer --plot-cached
#
# ``--plot-cached`` does not launch any experiments; it only reads the
# results already persisted by ``exca`` and drives
# ``BenchmarkAggregator``.

# %%
# Configuration
# ---------------
#
# ``BenchmarkAggregator`` has a few configurable attributes:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 35 65
#
#    * - Field
#      - Default
#    * - ``max_workers``
#      - 256
#    * - ``collect_max_workers``
#      - 32
#    * - ``debug``
#      - False
#    * - ``output_dir``
#      - ``"<SAVE_DIR>/outputs"``

# %%
# Loss-to-metric mapping
# ~~~~~~~~~~~~~~~~~~~~~~~~
#
# The ``loss_to_metric_mapping`` attribute determines which metric
# is used as the **primary performance indicator** for each task
# type.  This is used for plotting and ranking:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 40 60
#
#    * - Loss
#      - Primary metric
#    * - ``CrossEntropyLoss``
#      - ``test/bal_acc``
#    * - ``BCEWithLogitsLoss``
#      - ``test/f1_score_macro``
#    * - ``MSELoss``
#      - ``test/pearsonr``
#    * - ``L1Loss``
#      - ``test/mae``
#    * - ``MultiLoss``
#      - ``test/bmae``
#    * - ``ClipLoss``, ``DistributedClipLoss``
#      - ``test/full_retrieval/inv_norm_rank_mean``
#    * - ``CTCLoss``
#      - ``test/CER``
