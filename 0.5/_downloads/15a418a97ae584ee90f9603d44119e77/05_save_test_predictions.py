"""
Saving and reusing test predictions
===================================

An experiment returns aggregate test metrics only.  With
``save_test_predictions`` on, it also writes the prediction and target of every
test window to disk, so you can compute other metrics or inspect errors later
without rerunning it.
"""

# %%
# Saving the predictions
# ----------------------
#
# ``save_test_predictions`` is a field of :class:`~neuralbench.main.Experiment`.
# The CLI has no flag for it: set ``save_test_predictions: true`` at the top
# level of a task or model YAML, or on the config in Python:
#
# .. code-block:: python
#
#    from neuralbench.experiment_config import build_experiment_configs
#    from neuralbench.main import Experiment
#
#    config = build_experiment_configs("eeg", "audiovisual_stimulus", debug=True)[0]
#    config["save_test_predictions"] = True
#    experiment = Experiment(**config)
#    experiment.run()
#
# The flag is part of the cache key, so turning it on starts a new run instead
# of reusing a cached one.  During the test loop, a ``WindowPredictionCollector``
# callback writes the predictions batch by batch to
# ``<experiment.infra.uid_folder()>/test_predictions``, next to the cached
# result, so they survive cache hits.

# %%
# Reading them back
# -----------------
#
# Build the same config again, e.g. in a new session, and call
# :meth:`~neuralbench.main.Experiment.test_predictions`.  It only reads from
# disk; ``run()`` before it is a cache hit.
#
# .. code-block:: python
#
#    experiment = Experiment(**config)  # same config, flag on
#    preds = experiment.test_predictions()
#    metadata = preds["metadata"]  # DataFrame, one row per test window
#    y_pred, y_true = preds["y_pred"], preds["y_true"]  # (n_windows, ...)
#
# ``metadata`` has the columns ``timeline``, ``batch_idx`` and
# ``dataloader_idx``, plus ``subject_id`` and ``group`` when every window has
# one.  ``group`` is the stimulus identity of the window's trigger event (its
# ``text``, else ``category``, else ``filepath``), e.g. the word in a retrieval
# task, so de-duplicating ``y_true`` per ``group`` rebuilds the retrieval set.
#
# ``y_pred`` and ``y_true`` are what the test step returns, rows aligned with
# ``metadata``: the raw model outputs (e.g. class logits) and the target as the
# loss sees it (class indices for ``CrossEntropyLoss``, standardized values when
# the task sets ``target_scaler``).

# %%
# Recomputing a metric offline
# ----------------------------
#
# For a classification task, balanced accuracy from the saved logits:
#
# .. code-block:: python
#
#    import torch
#    import torchmetrics
#
#    y_pred = torch.from_numpy(preds["y_pred"])
#    y_true = torch.from_numpy(preds["y_true"]).long()
#    balanced_acc = torchmetrics.Accuracy(
#        task="multiclass", num_classes=y_pred.shape[1], average="macro"
#    )
#    print("balanced accuracy:", balanced_acc(y_pred, y_true).item())
#
# To score per subject, group ``metadata`` by ``subject_id`` and index the
# arrays with each group's row positions.

# %%
# Caveats
# -------
#
# - Writing holds one batch in memory, but ``test_predictions()`` concatenates
#   all batches, so reading loads the full arrays.  For very large outputs
#   (word or video embeddings, fMRI voxels), read the per-batch chunks from the
#   underlying ``exca.cachedict.CacheDict`` instead.
# - The test loop always runs on one device, so the predictions cover the whole
#   test set even after multi-GPU training.
# - Arrays are stored uncompressed, at the dtype the model returns.
