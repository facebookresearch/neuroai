# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Pretraining by masked reconstruction
====================================

``neuraltrain.pretrain`` trains one transformer on any set of *modalities*: brain
recordings, stimulus features, labels. Each modality is cut into patches and
projected to tokens, the tokens of all modalities form one sequence, and the model
learns to reconstruct the tokens it does not see. Which tokens are hidden defines
what it learns: hide random brain patches and it is self-supervised, hide the
stimulus and it decodes, hide the brain and it encodes.

This tutorial shows the masking strategies, then pretrains a small model on MEG and
stimulus labels of the MNE sample dataset, and reads its decoding back from the
checkpoint. The :doc:`../pretrain` guide describes every component. It needs the
``pretrain`` extra (``pip install 'neuraltrain[pretrain]'``).
"""

# %%
# Masks define the objective
# --------------------------
#
# A :class:`~neuraltrain.pretrain.masking.MaskingStrategy` returns, for every
# modality, a boolean mask over its token positions. The positions are named (here
# ``space`` and ``time`` for a brain recording, ``time`` for a stimulus feature), so a
# strategy can hide whole time steps, whole channels, or a whole modality:

import matplotlib.pyplot as plt
import torch

from neuraltrain import pretrain
from neuraltrain.pretrain.named import NamedTensor

tokens = {
    "neuro": NamedTensor(torch.zeros(1, 1, 16, 12), ("batch", "hidden", "space", "time")),
    "stim": NamedTensor(torch.zeros(1, 1, 12), ("batch", "hidden", "time")),
}
strategies = {
    "RandomMask": pretrain.RandomMask(mask_ratio=0.5),
    "DimensionMask\n(time)": pretrain.DimensionMask(dim_name="time"),
    "DimensionMask\n(space)": pretrain.DimensionMask(dim_name="space"),
    "ForecastingMask": pretrain.ForecastingMask(dim_name="time"),
    "ModalityMask\n(neuro): encoding": pretrain.ModalityMask(modality="neuro"),
    "ModalityMask\n(stim): decoding": pretrain.ModalityMask(modality="stim"),
}
fig, axes = plt.subplots(
    2, len(strategies), figsize=(11, 3.6), gridspec_kw={"height_ratios": [16, 2]}
)
generator = torch.Generator().manual_seed(0)
for column, (label, strategy) in enumerate(strategies.items()):
    masks = strategy.sample_masks(tokens, generator)
    for row, modality in enumerate(tokens):
        mask = masks[modality].tensor[0].reshape(-1, 12)
        axes[row, column].imshow(mask, cmap="Reds", vmin=0, vmax=1.3, aspect="auto")
        axes[row, column].set_xticks([])
        axes[row, column].set_yticks([])
    axes[0, column].set_title(label, fontsize=9)
    axes[1, column].set_xlabel("time")
axes[0, 0].set_ylabel("neuro: space")
axes[1, 0].set_ylabel("stim", rotation=0, ha="right", va="center")
fig.suptitle("Masked token positions (red) per strategy")
fig.tight_layout()

# %%
# :class:`~neuraltrain.pretrain.masking.MultiMask` samples one strategy per training
# step, :class:`~neuraltrain.pretrain.masking.CombinedMask` unions several in the
# same step, and the ``modality`` field restricts any strategy to one modality.

# %%
# A pretraining experiment
# ------------------------
#
# :class:`~neuraltrain.pretrain.main.PretrainingExperiment` holds the whole run. Its
# ``brain_model_config`` is a :class:`~neuraltrain.pretrain.model.PretrainedModel`,
# with one :class:`~neuraltrain.pretrain.tokenizer.Tokenizer` per modality. A
# tokenizer owns its ``neuralset`` extractor (the experiment adds it to the
# segmenter), its patchifiers, and its targets: here the patch itself
# (``Reconstruction``), with its loss and its metrics:
#
# - ``neuro``: the MEG of each window, cut into time patches of 5 samples, each
#   patch of all 306 channels a token, reconstructed with an MSE;
# - ``labels``: the stimulus code, one token, reconstructed with a cross-entropy.
#
# Training alternates between hiding half of all tokens and hiding the label.
# Validation scores the two objectives separately, under the labels of
# ``validation_masking``.

import tempfile
from pathlib import Path

import neuralset as ns

folder = Path(tempfile.mkdtemp())
experiment = pretrain.PretrainingExperiment(
    data={
        "study": [
            {"name": "Mne2013Sample", "path": ns.CACHE_FOLDER},
            {
                "name": "SklearnSplit",
                "split_by": "_index",
                "valid_split_ratio": 0.2,
                "test_split_ratio": 0.2,
            },
        ],
        "segmenter": {
            "trigger_query": "type == 'Stimulus'",
            "start": -0.1,
            "duration": 0.5,
            "extractors": {},
        },
        "batch_size": 16,
        "num_workers": 0,
        "include_test": True,
    },
    brain_model_config={
        "encoder": {"depth": 2, "heads": 4},
        "encoder_dim": 128,
        "tokenizers": {
            "neuro": {
                "extractor": {
                    "name": "MegExtractor",
                    "frequency": 120.0,
                    "filter": (0.5, 25.0),
                    "baseline": (0.0, 0.1),
                    "scaler": "RobustScaler",
                    "clamp": 16.0,
                },
                "patchifiers": {
                    "time": {"name": "NonOverlapping", "dim": -1, "patch_size": 5}
                },
                "targets": {
                    "patch": {
                        "name": "Reconstruction",
                        "loss": {"name": "MSELoss"},
                        "metrics": [
                            {"name": "OnlinePearsonCorr", "log_name": "pearson", "dim": 1}
                        ],
                    }
                },
            },
            "labels": {
                "extractor": {
                    "name": "LabelEncoder",
                    "event_types": "Stimulus",
                    "event_field": "code",
                    "return_one_hot": True,
                },
                "targets": {
                    "patch": {
                        "name": "Classes",
                        "loss": {"name": "CrossEntropyLoss"},
                        "metrics": [
                            {
                                "name": "Accuracy",
                                "log_name": "acc",
                                "kwargs": {"task": "multiclass"},
                            }
                        ],
                    }
                },
            },
        },
        "train_masking": {
            "name": "MultiMask",
            "masks": [
                {"name": "RandomMask", "mask_ratio": 0.5},
                {"name": "ModalityMask", "modality": "labels"},
            ],
        },
        "validation_masking": {
            "reconstruction": {"name": "RandomMask", "modality": "neuro"},
            "decoding": {"name": "ModalityMask", "modality": "labels"},
        },
    },
    optim={
        "name": "LightningOptimizer",
        "optimizer": {"name": "AdamW", "lr": 1e-3, "kwargs": {"weight_decay": 0.05}},
        "scheduler": {"name": "OneCycleLR", "kwargs": {"max_lr": 1e-3}},
    },
    n_epochs=30,
    accelerator="cpu",
    enable_progress_bar=False,
    infra={"folder": folder, "gpus_per_node": 1},
)

# %%
# ``run`` builds the model from the shapes of a first batch, trains it, keeps the
# best checkpoint by ``val/loss``, and tests it. Metrics are logged as
# ``{split}/{masking label}/{modality}/{metric}``, e.g.
# ``test/decoding/labels/acc``:

experiment.run()
print(sorted(path.name for path in folder.iterdir() if path.suffix in (".ckpt", ".yaml")))

# %%
# Reading the checkpoint back
# ---------------------------
#
# :func:`~neuraltrain.pretrain.encoder.load_pretrained_model` rebuilds the model from
# a checkpoint and the run's ``config.yaml``. Calling it with a masking strategy
# returns, for every modality and strategy, the predictions at the hidden positions
# and their targets: hiding the label decodes it from the MEG.

from sklearn.metrics import ConfusionMatrixDisplay

from neuraltrain.pretrain import encoder
from neuraltrain.pretrain.dataloader import unpacked

model = encoder.load_pretrained_model(
    folder / "best.ckpt", folder / "config.yaml", modalities=["neuro", "labels"]
).eval()
predicted, true = [], []
with torch.no_grad():
    for batch in experiment.data.get_loaders()["test"]:
        outputs = model(
            unpacked(batch),
            masking={"decoding": pretrain.ModalityMask(modality="labels")},
        )
        decoded = outputs["labels"]["decoding"]["patch"]
        predicted.append(decoded["pred"].argmax(dim=-1))
        true.append(decoded["target"][decoded["mask"]])
predicted, true = torch.cat(predicted), torch.cat(true)

fig, ax = plt.subplots(figsize=(4, 3.5))
ConfusionMatrixDisplay.from_predictions(
    true,
    predicted,
    display_labels=["auditory L", "auditory R", "visual L", "visual R"],
    xticks_rotation=45,
    colorbar=False,
    ax=ax,
)
ax.set_title(f"Test decoding: {(predicted == true).float().mean():.0%} (chance 25%)")
fig.tight_layout()

# %%
# :meth:`~neuraltrain.pretrain.model.PretrainedModule.encode` returns the encoder's
# representation of every token with nothing hidden, the features a downstream probe
# reads:

with torch.no_grad():
    representations = model.encode(unpacked(batch))
print(
    {
        name: (tokens.dims, tuple(tokens.tensor.shape))
        for name, tokens in representations.items()
    }
)

# %%
# At scale
# --------
#
# The same configuration scales to the Universal Brain Model: one
# tokenizer per device (EEG, MEG, iEEG, fMRI, fNIRS) with channel-position
# embeddings, stimulus modalities from pretrained feature extractors, random and
# modality masks, multi-node training. Its encoder loads with
# :func:`~neuraltrain.pretrain.encoder.load_encoder` and is evaluated by NeuralBench
# (``neuralbench eeg lite -m universal_brain_eeg``). See :doc:`../pretrain`.
