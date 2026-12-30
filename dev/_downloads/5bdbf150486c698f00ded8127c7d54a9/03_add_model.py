"""
Adding a new model
==================

A model is a YAML file ``models/<name>.yaml``, selected with ``-m <name>``.  It
names a model config class, and the architecture behind that class must be
importable when the config is loaded.
"""

# %%
# The architecture
# ----------------
#
# ``brain_model_config.name`` in the YAML picks a subclass of NeuralTrain's
# :class:`~neuraltrain.models.base.BaseModelConfig` by class name.  Two kinds
# exist:
#
# - **Braindecode models** (``EEGNet``, ``Deep4Net``, ``EEGConformer``, ...)
#   are registered under their braindecode class name when NeuralTrain is
#   imported.  Their constructor arguments go in ``kwargs``.
# - **Custom models** subclass
#   :class:`~neuraltrain.models.base.BaseBrainModelConfig`.  Hyperparameters
#   are pydantic fields, and ``build()`` returns the ``nn.Module``:

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig, BrainModelBuildContext


class MyModel(BaseBrainModelConfig):
    """Hyperparameters are pydantic fields, set from the model YAML."""

    hidden_size: int = 256
    dropout: float = 0.3

    def build(
        self, n_spatial_locations: int, n_temporal_samples: int, n_outputs: int
    ) -> nn.Module:
        return nn.Sequential(
            nn.Flatten(1),  # (batch, channels, time) -> (batch, channels * time)
            nn.Linear(n_spatial_locations * n_temporal_samples, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, n_outputs),
        )


# %%
# ``build()`` takes its arguments by the names of the
# :class:`~neuraltrain.models.base.BrainModelBuildContext` fields
# (``n_spatial_locations``, ``n_temporal_samples``, ``n_outputs``,
# ``frequency``, ``ch_names``, ...), which NeuralBench fills from the data.
# The model receives ``(batch, channels, time)``, plus ``channel_positions``,
# ``subject_ids`` or ``ch_names`` when its ``forward`` names them, and
# ``session_ids`` when its config also sets ``data.group_ids.session_id``.  A
# quick check with a made-up context:

ctx = BrainModelBuildContext(n_spatial_locations=60, n_temporal_samples=120, n_outputs=4)
model = MyModel(hidden_size=64).build_from_context(ctx)
print(model(torch.randn(2, 60, 120)).shape)

# %%
# The class is registered when its module is imported, and NeuralBench must
# import that module.  Either put it in ``neuraltrain/models/my_model.py`` and
# import it in ``neuraltrain/models/__init__.py``:
#
# .. code-block:: python
#
#    from . import my_model as _my_model  # noqa: F401
#
# or keep it in a package registered under the ``neuralbench.models`` entry
# point, which NeuralBench imports and whose folder it also searches for model
# YAMLs (for example ``mypkg.bench.models``).

# %%
# The model YAML
# --------------
#
# The YAML is merged over the task config.  For a model trained from scratch
# it can be as short as ``models/eegnet.yaml``:
#
# .. literalinclude:: ../../../../neuralbench-repo/neuralbench/models/eegnet.yaml
#    :language: yaml
#    :lines: 7-
#
# ``=replace=: true`` replaces the device's default ``brain_model_config``
# instead of merging into it.  For the custom model above,
# ``models/my_model.yaml`` would be:
#
# .. code-block:: yaml
#
#    brain_model_config:
#      =replace=: true
#      name: MyModel
#      hidden_size: 128
#
# .. code-block:: bash
#
#    neuralbench eeg audiovisual_stimulus -m my_model --debug

# %%
# A foundation model
# ------------------
#
# A pretrained model also sets the preprocessing it was pretrained with, its
# checkpoint and how to adapt it, as in ``models/reve.yaml``:
#
# .. literalinclude:: ../../../../neuralbench-repo/neuralbench/models/reve.yaml
#    :language: yaml
#    :lines: 7-
#
# ``data.neuro``
#   Sampling rate, filters and scaling, matching the pretraining.
#
# ``brain_model_config.from_pretrained_name``
#   A Hugging Face Hub repository or a local path; braindecode loads the
#   weights.  ``from_pretrained_revision`` pins a commit, so a re-upload cannot
#   change the weights behind an unchanged config.
#
# ``downstream_model_wrapper``
#   How the backbone output reaches the task head
#   (:class:`~neuralbench.modules.DownstreamWrapper`).  The adaptation preset
#   of ``-w`` (``defaults/downstream_wrappers.yaml``, by default
#   ``lpft_no-agg_attentive``) is merged over it and sets what is frozen.
#   The model YAML keeps what is specific to the model, e.g.
#   ``lora_target_modules``, the ``nn.Linear`` modules LoRA adapters attach to
#   (the authors' LoRA targets when their paper or code gives them, otherwise
#   the attention projections).  Without it, the ``lplora-r8_*`` presets are
#   skipped for the model; see :ref:`adaptation`.
#
# The YAML can also override ``trainer_config`` and
# ``lightning_optimizer_config``, with the values of the model's paper or
# reference code (e.g. ``models/bendr.yaml``).

# %%
# Config layering
# ---------------
#
# .. code-block:: text
#
#    defaults/config.yaml              base: trainer, optimizer, data
#    defaults/<device>/config.yaml     device: extractor, preprocessing, default model
#    tasks/<device>/<task>/config.yaml task: study, split, target, loss, metrics
#    models/<model>.yaml               model: architecture, preprocessing
#    datasets/<stem>.yaml              --dataset variant of the task
#    defaults/grid.yaml (+ grid.yaml)  seeds (and --grid values)
#    defaults/downstream_wrappers.yaml -w preset, foundation models only
#
# Each file is merged over the ones above it; ``=replace=: true`` replaces a
# subtree instead.

# %%
# Checklist
# ---------
#
# 1. Make the architecture available: a braindecode class, or a custom config
#    class in an imported module.
# 2. Create ``models/<name>.yaml``.
# 3. For a foundation model, match the preprocessing to the pretraining.
# 4. Run ``neuralbench eeg audiovisual_stimulus -m <name> --debug``.
# 5. To include it in ``-m all``, ``all_classic`` or ``all_fm`` and in the
#    plots, add a ``ModelEntry`` with ``cli_name="<name>"`` to ``MODELS`` in
#    ``neuralbench/plots/_models.py`` (a plugin lists its entries as keyword
#    dicts in ``MODEL_ENTRIES`` of its ``model_entries`` module).
# 6. Add a page ``docs/neuralbench/models/<name>.rst`` from
#    ``docs/neuralbench/models/_TEMPLATE.rst``.
