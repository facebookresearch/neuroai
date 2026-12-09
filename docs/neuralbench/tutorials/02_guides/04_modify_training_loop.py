"""
Modifying the training loop
===========================

NeuralBench trains, validates and tests every model with one PyTorch Lightning
module, :class:`~neuralbench.pl_module.BrainModule`.  To change the loop,
subclass it and make an :class:`~neuralbench.main.Experiment` subclass use it.
"""

# %%
# How BrainModule works
# ---------------------
#
# ``training_step``, ``validation_step`` and ``test_step`` all call
# ``_run_step(batch, step_name, batch_idx)``, which returns
# ``(loss, y_pred, y_true)``.  It:
#
# 1. reads the target from ``batch.data["target"]``, applies the target scaler
#    if there is one, and converts the target for the loss (one-hot to class
#    indices for ``CrossEntropyLoss``);
# 2. calls ``model_forward(batch)``, which also passes the model the inputs its
#    ``forward`` names (``subject_ids``, ``channel_positions``, ``ch_names``,
#    ...);
# 3. computes and logs ``<split>/loss``;
# 4. updates the metrics of the split, which are logged at the end of each
#    epoch.
#
# ``training_step`` returns the loss; the validation and test steps return
# ``(y_pred, y_true)``.  ``configure_optimizers`` builds the optimizer and
# scheduler from ``lightning_optimizer_config``.  The code is in
# ``neuralbench/pl_module.py``.

# %%
# Subclassing BrainModule
# -----------------------
#
# Override the methods you need; data loading, checkpointing and testing stay
# the same.  This example adds an L2 penalty on the weights to the training
# loss:

from neuralbench.main import Experiment
from neuralbench.pl_module import BrainModule


class RegularizedBrainModule(BrainModule):
    """BrainModule with an L2 penalty on the model weights."""

    def __init__(self, *args, l2_lambda: float = 1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.l2_lambda = l2_lambda

    def training_step(self, batch, batch_idx):
        loss, _, _ = self._run_step(batch, step_name="train", batch_idx=batch_idx)
        l2_reg = sum(p.pow(2).sum() for p in self.model.parameters())
        self.log("train/l2_reg", l2_reg)
        return loss + self.l2_lambda * l2_reg


# %%
# Using it in an experiment
# -------------------------
#
# ``Experiment.prepare_pl_module`` builds the model and the ``BrainModule``.  A
# subclass can rebuild the module as the new class, reusing what the config
# built:


class RegularizedExperiment(Experiment):
    l2_lambda: float = 1e-4  # a config field, so it is part of the cache key

    def prepare_pl_module(self, train_loader, val_loader=None):
        super().prepare_pl_module(train_loader, val_loader)
        module = self._brain_module
        self._brain_module = RegularizedBrainModule(
            model=module.model,
            loss=module.loss,
            metrics=dict(module.metrics),
            lightning_optimizer_config=module.lightning_optimizer_config,
            target_scaler=module.target_scaler,
            ch_names=module._ch_names,
            l2_lambda=self.l2_lambda,
        )


# %%
# The CLI always builds an ``Experiment``, so run the subclass from Python, on a
# config assembled from the same YAML files:
#
# .. code-block:: python
#
#    from neuralbench.experiment_config import build_experiment_configs
#
#    config = build_experiment_configs("eeg", "audiovisual_stimulus", debug=True)[0]
#    RegularizedExperiment(**config, l2_lambda=1e-3).run()
#
# Other things to override:
#
# - ``model_forward``, to change how predictions are computed;
# - ``_run_step``, to change target handling or the loss for every split;
# - ``configure_optimizers``, to change the optimizer or scheduler;
# - any other Lightning hook (``on_train_epoch_end``,
#   ``on_before_optimizer_step``, ...), see the
#   `Lightning docs <https://lightning.ai/docs/pytorch/stable/>`_.

# %%
# Sequential evaluation
# ---------------------
#
# To feed each recording to a model one window at a time, in time order, set
# ``data.val_batch_size=1`` and/or ``data.test_batch_size=1``.  Validation and
# test windows are ordered by timeline then time unless
# ``data.val_shuffle``/``data.test_shuffle`` is set.  Keeping validation batched
# (only ``test_batch_size=1``) keeps epochs fast and multi-GPU training
# available.  ``eeg _sleep_onset_stream`` and ``eeg _motor_imagery_stream``
# stream their test split this way.
#
# ``stream_by`` names the batch field that identifies a stream, e.g.
# ``timeline_id`` for one stream per recording, or a ``data.group_ids`` field
# such as ``LabelEncoder(event_field=[subject, session])`` for one per session,
# whose timelines must then be listed contiguously.  It adds a
# `callback <https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html>`_
# that acts whenever a new stream starts.  During evaluation, it runs each
# stream on a fresh copy of the model as it was when evaluation began and calls
# the copy's optional ``reset_state()``, so nothing the model changes while
# predicting (weights, buffers, attributes) carries over to the next stream; the
# original model is restored when evaluation ends.  ``reset_state()`` also runs
# at each new stream during training, which with shuffled batches is almost
# every batch.  The downstream wrapper forwards it to its backbone.
# ``PerGroupMetric`` metrics then score each stream separately, unless their
# ``group_by`` names another batch field (e.g. ``subject_id``).
#
# As an illustration only (not a NeuralBench model), a recurrent backbone could
# carry its hidden state across windows and clear it in ``reset_state()``:
#
# .. code-block:: python
#
#    class RecurrentBackbone(nn.Module):
#        def __init__(self, n_chans: int, n_hidden: int = 64):
#            super().__init__()
#            self.gru = nn.GRU(n_chans, n_hidden, batch_first=True)
#            self.hidden: torch.Tensor | None = None
#
#        def reset_state(self) -> None:
#            self.hidden = None
#
#        def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
#            out, hidden = self.gru(x.transpose(1, 2), self.hidden)
#            self.hidden = hidden.detach()  # next backward() would hit a freed graph
#            return out[:, -1]
