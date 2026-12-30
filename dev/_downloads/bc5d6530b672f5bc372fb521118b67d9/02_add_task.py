"""
Adding a new task
=================

A task is a directory ``tasks/<device>/<task>/`` with a ``config.yaml`` that
overrides the default config.  The CLI finds it by scanning the ``tasks/``
folders, so nothing else needs registering for it to run.
"""

# %%
# Directory layout
# ----------------
#
# .. code-block:: text
#
#    neuralbench/tasks/eeg/my_new_task/
#        config.yaml          # required
#        datasets/            # optional: other datasets for the task
#            other_study.yaml
#        grid.yaml            # optional: task-specific hyperparameter grid
#
# A package registered under the ``neuralbench.tasks`` entry point adds the
# ``tasks/`` and ``defaults/`` folders next to its module the same way (for
# example a ``mypkg.bench`` package of your own).  Its
# ``defaults/<device>/config.yaml`` is merged over NeuralBench's.
#
# A directory whose name starts with ``_`` (e.g. ``_my_new_task``) is an
# unvalidated task: it runs when named, but ``neuralbench eeg all`` skips it.
#
# ``--debug`` runs the task in the current process on a small config (2 epochs
# of 5 batches), on the part of the study selected by its query in
# ``defaults/debug_study.yaml``:
#
# .. code-block:: bash
#
#    neuralbench eeg my_new_task --debug

# %%
# The task config
# ---------------
#
# ``config.yaml`` is merged over ``defaults/config.yaml`` and the device
# defaults in ``defaults/<device>/config.yaml`` (extractor, preprocessing,
# default model).  It sets the study and its split, the target, the windows,
# the output size, the loss and the metrics.  Start from a shipped task close
# to yours, e.g. ``eeg audiovisual_stimulus``:
#
# .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/audiovisual_stimulus/config.yaml
#    :language: yaml
#    :lines: 7-
#
# ``data.study.source.name``
#   The Study class that loads the dataset, e.g. from NeuralFetch.
#
# ``data.study.split``
#   The splitter, e.g. ``SklearnSplit``, ``ChronologicalSplit``,
#   ``PredefinedSplit`` or ``DeterministicSplit``.
#
# ``data.target``
#   The target extractor: ``LabelEncoder`` for classification, ``EventField``
#   for regression, an embedding extractor such as ``HuggingFaceImage`` for
#   retrieval.
#
# ``trigger_event_type``, ``start``, ``duration``, ``stride``
#   A window of ``duration`` seconds starts ``start`` seconds from each event
#   of the trigger type.  With ``stride``, windows are instead tiled every
#   ``stride`` seconds along each trigger event (e.g. a whole recording).
#
# ``brain_model_output_size``
#   The output width of the model.  The YAML anchor passes it to the metric
#   factory.
#
# ``output_per_time_step: true``
#   For a target that varies over the window, e.g. a velocity every 20 ms or a
#   label sequence (CTC loss): a foundation model's probe reads each time step
#   apart, not the whole window, and a model with its own head gets the target's
#   time bins.
#
# ``=replace=: true``
#   Replaces the default subtree instead of merging into it.  A dotted key
#   such as ``trainer_config.monitor`` sets one nested value.
#
# ``!!python/object/apply:``
#   Calls a function at load time: ``neuralbench.metric_configs`` returns the
#   standard metric lists (``get_classification_metric_configs``,
#   ``get_regression_metric_configs``, ...).

# %%
# Other datasets
# --------------
#
# ``--dataset <name>`` merges ``datasets/<stem>.yaml`` over ``config.yaml``,
# selected by its study name or file stem; ``--dataset all`` runs every
# dataset of the task.  A variant sets its study and whatever differs for it.
# It must redefine ``metrics`` if it changes ``brain_model_output_size``, as
# YAML anchors do not cross files.  A variant whose stem starts with ``_`` runs
# only when named by its stem.  For example,
# ``tasks/eeg/motor_imagery/datasets/barachant2012.yaml``:
#
# .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/motor_imagery/datasets/barachant2012.yaml
#    :language: yaml
#    :lines: 7-

# %%
# A hyperparameter grid
# ---------------------
#
# Every run expands ``defaults/grid.yaml`` (three seeds).  ``--grid`` adds the
# task's ``grid.yaml`` on top, as a product; ``--debug`` ignores it and keeps
# one seed.  Keys are dotted config paths mapped to lists of values (only the
# unvalidated ``ieeg _neuroprobe`` ships one):
#
# .. code-block:: yaml
#
#    data.batch_size: [16, 32]
#    lightning_optimizer_config.optimizer.lr: [1.0e-3, 5.0e-4, 1.0e-4]
#
# .. code-block:: bash
#
#    neuralbench eeg my_new_task --grid

# %%
# Checklist
# ---------
#
# 1. Create ``tasks/<device>/<task>/config.yaml``, and ``datasets/`` variants
#    if the task has several datasets.
# 2. Add a query for each new study to ``defaults/debug_study.yaml``.
# 3. Run ``neuralbench <device> <task> --debug``.
# 4. Add the task to its category in ``TASK_CATEGORIES`` in
#    ``neuralbench/plots/_constants.py``, so it counts in that category score,
#    and give it a name in ``TASK_DISPLAY_NAMES``.
# 5. Add a page ``docs/neuralbench/tasks/<device>/<task>.rst`` from
#    ``docs/neuralbench/tasks/_TEMPLATE.rst``.  Its ``.. neuralbench-task::``
#    directive renders what the config says, so the page only describes the
#    task.
