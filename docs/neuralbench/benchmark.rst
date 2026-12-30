.. _benchmark:

The benchmark
=============

NeuralBench evaluates every model with one protocol on the downstream tasks of
five device benchmarks. EMG and ECG tasks are also provided, outside any
benchmark (:doc:`tasks/emg/index`, :doc:`tasks/ecg/index`).

.. neuralbench-devices:: eeg meg ieeg fmri fnirs
   :datasets: eeg=97 meg=24 ieeg=66 fmri=21 fnirs=27

Tasks counts the tasks in the NeuralBench score: the Signal tasks (properties of the
recording itself) are reported but not counted, nor are the datasets only they use.
Datasets counts NeuralBench's datasets, one per task, as the paper reports them.
Extended datasets counts the Extended suite's, on which NeuralBench is validated and
Lite is selected: it ships in full for EEG; for the other devices, the datasets
that ship (NeuralBench's, Lite's and a few extra) follow in parentheses. Version
is the NeuralBench and Extended suites'.

.. _benchmark-suites:

Suites
------

Results are reported on a named, versioned suite,
``NeuralBench-<Device>[-<Variant>] v<Major>.<Minor>``: for example
``NeuralBench-EEG v2.0``, the default benchmark, or ``NeuralBench-EEG-Lite v2.0``.
Without a device, *NeuralBench* names the framework.

.. list-table::
   :header-rows: 1
   :widths: 12 58 30

   * - Suite
     - Content
     - Command
   * - NeuralBench
     - One dataset per task, the task's default.
     - ``neuralbench eeg all``
   * - Extended
     - Every dataset of every task. A superset of NeuralBench and Lite. Ships
       in full for EEG only: for the other devices, the paper describes it and
       Lite is selected from it, and ``extended`` runs the datasets that ship
       (each task's default dataset and the extra datasets its page lists).
     - ``neuralbench eeg extended``
   * - Lite
     - A few default datasets, one per task category, whose scores track the
       Extended benchmark's, to screen models at a few percent of the cost. The
       items are listed on each device's task index. fNIRS has none:
       NeuralBench-fNIRS is cheap.
     - ``neuralbench eeg lite``

A minor version adds to a suite and a major version changes it; scores are
compared within one version. Lite suites carry their own version: a Lite suite is
reselected, with a new version, when its benchmark changes (tasks, datasets, splits,
metrics or categories), not when models are added. The suites and versions are those
of the installed release, which ``neuralbench --version`` lists; ``--plot-cached``
records the suite a command ran, its version and the code in
``SAVE_DIR/outputs/<device>/version.json``.

.. _validation:

Validated tasks and datasets
----------------------------

A task or dataset is scored only if its scores rank the models reliably: over every
model (Chance and Dummy aside) and its three seeds of the default adaptation, the
reliability of the seed-averaged score, ICC(1,k) = (MS_between - MS_within) / MS_between,
is at least 0.75 (MS_between: between the models' mean scores; MS_within: between the
seeds of a model). The others stay, unvalidated (``_``-prefixed) for reproducibility:
``neuralbench <device> all`` skips them, and each device's task index lists them.

.. _task-categories:

Task categories
---------------

Every device benchmark sorts its tasks into the same seven scored categories,
and a task has the same category on every device. ``Signal`` (artifacts, anatomy,
another modality's simultaneous signal) is reported but not scored.

.. figure:: images/task_categories.png
   :width: 100%

   The validated tasks of the five device benchmarks. Border: classification
   (none), regression (solid) or retrieval (dashed). Dots: the devices that have
   the task.

.. _scores:

Scores
------

- **Normalized score**: each task's metric mapped to 0 (the Dummy baseline) to
  100 (the metric's perfect score), averaged over three seeds. The seeds set
  initialization and dropout; data order and splits are fixed, so the spread
  over seeds reflects training only. Redrawing a split moves scores more than
  the seed does (``--sweep split_state``, :doc:`sensitivity`).
- **Category score**: the mean normalized score over a category's tasks
  (:ref:`task-categories`).
- **NeuralBench score**: the mean of a model's category scores on one device
  benchmark (the *NB-EEG score*, *NB-MEG score*, ...), with a 95 % interval
  over resampled task sets. ``Signal`` is reported but left out. Like a GLUE
  score, it averages one benchmark's own tasks: it is not comparable across
  devices or suite versions. Each category weighs the same, so a task weighs
  more in a small category. The interval reflects which tasks the benchmark
  includes, not split or test-set noise.
- **Capability subscores**: how scores hold up with fewer labels, more noise or
  fewer channels (:doc:`capability`).

A model that misses tasks is scored on the tasks it has and marked partial
(``†``): compare it with other models on the tasks they share.

On a task with a known shortcut that needs no brain data (a clinical cohort's
acquisition site, a class order shared by participants), 0 is still the Dummy
baseline, so the score bounds from above what a model decodes of the intended
process; the task page reports the control.

.. _reporting:

Reporting results
-----------------

A NeuralBench result names the suite and its version
(``NeuralBench-EEG v2.0``), the adaptation preset of each foundation model,
the number of seeds, the coverage of partial models (tasks with results out of
the suite's) and the datasets each model saw during pretraining. When models
are close, compare their 95 % intervals rather than their ranks.

.. _adaptation:

Adaptation
----------

Task-specific models train from scratch on each task. Foundation models are
adapted with a preset named ``{approach}_{aggregation}_{probe}``; the default,
and the headline of every leaderboard, is ``lpft_no-agg_attentive``.

- **approach**: ``frozen`` (only the head trains), ``ft`` (every weight
  trains), ``lpft`` (the head is fitted on the frozen backbone for 3 epochs,
  then every weight trains) or ``lplora-r8`` (as ``lpft``, but rank-8 adapters
  train after the probe epochs; each model's YAML lists their targets).
- **aggregation**: how encoder outputs are reduced before the head: ``mean``,
  ``flatten`` or ``no-agg`` (the probe reads the tokens).
- **probe**: ``linear`` or ``attentive`` (attention pooling, then a linear
  layer; tokens only).

The aggregation and the probe read the whole window, except on the tasks whose
YAML sets ``output_per_time_step: true``, as their target varies over the window.
They then apply to each time step, along the axis that the model's YAML names
(``downstream_model_wrapper.time_dim``, required there):

- **time bins** (e.g. a velocity every 20 ms): each step reads out the bins it
  spans;
- **a label sequence** (CTC loss): 12.5 steps per second or more give class
  log-probabilities. Consecutive tokens are grouped into a step, or the embedding
  of a model with fewer tokens is split into several.

Figures and tables name the two-phase approaches after the probe they fit
first: ``lpft_no-agg_attentive`` is AP-FT (the LP-FT of Kumar et al., 2022,
with an attentive probe) and ``lplora-r8_no-agg_attentive`` AP-LoRA r8; with a
linear probe they stay LP-FT and LP-LoRA.

``-w main`` runs the four presets of the paper (``lpft_no-agg_attentive``,
``frozen_mean_linear``, ``frozen_no-agg_attentive`` and
``lplora-r8_no-agg_attentive``) and ``-w all`` the eleven shipped ones. Each
preset is reported as its own entry.

Pretraining overlap
-------------------

A result bar is hatched when the model saw data from that dataset during
pretraining (the NeuralBench datasets listed on each model page), including
when it saw only the dataset's training subjects. This marks prior exposure to
the dataset's distribution, not test leakage; hatched results count in every
score.

.. _lite-selection:

Selecting a Lite suite
----------------------

Lite suites are selected from an Extended grid with ``python -m neuralbench.lite``:

.. code-block:: bash

   python -m neuralbench.lite \
       $SAVE_DIR/outputs/eeg/full/lpft_no-agg_attentive/full_results_long.csv \
       --device eeg --version 3.0 --out lite/ --compare \
       --exclude 'Universal Brain Model*' \
       --stats $SAVE_DIR/outputs/eeg/other/computational_stats.json \
       --default-datasets $SAVE_DIR/outputs/eeg/core/lpft_no-agg_attentive/core_results_long.csv

For each category, the suite takes the dataset whose normalized scores are
closest to the category's Extended score across the reference models: the grid's
non-baseline models except those matching an ``--exclude`` pattern (here
Universal Brain Model, so that the suite does not favor it).
Candidates are validated datasets that every reference model completed, with a
median training run under ``--max-minutes`` (60); the released suites also pass
``--default-datasets`` (the NeuralBench results of the same collect, in ``core/``),
so that each category's dataset is a task's default dataset. The Lite score
aggregates the suite as the NeuralBench score aggregates the Extended benchmark,
on the same scale. ``--out`` receives the suite YAML, a report of its agreement
with the Extended score (Spearman and Kendall, leave-one-model-out, held-out models,
bootstrap pick rates) and, with ``--compare``, the same checks for the other
selection criteria. Lite sorts models into tiers: the selection beats random
suites of one dataset per category by a modest margin, so close models need
NeuralBench or Extended.

Responsible use
---------------

The ``emotion`` tasks are for research benchmarking only: they should not be
used to infer individuals' emotions (for example in workplace or education
settings) or to make decisions about them.
