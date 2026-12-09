# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone BrainMass neuraltrain model."""

from __future__ import annotations

import typing as tp

import torch
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig

from . import loader
from .encoder import BrainMassEncoder, ledoit_wolf_correlation


class _BrainMassBackbone(nn.Module):
    """Turn each parcel time-series window into connectivity, then features."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"BrainMass expects (batch, ROI, time), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != loader.N_ROIS:
            raise ValueError(
                f"BrainMass was pretrained on {loader.N_ROIS} ROIs, got {x.shape[1]}."
            )
        if x.shape[-1] < 2:
            raise ValueError("BrainMass needs at least two time frames per window.")
        tokens = self.encoder(ledoit_wolf_correlation(x))
        return tokens.flatten(1).unsqueeze(1)


class NtBrainMass(BaseBrainModelConfig):
    """BrainMass's pretrained brain-network encoder for downstream features.

    The checkpoint-compatible encoder in ``encoder.py`` reproduces the encoder
    of BrainMass (Yang, Ye et al., IEEE TMI 2024) at revision
    ``6543c9869cbb7f5369ff8f69b6dea5875f85df02``: 16 post-norm
    ``nn.TransformerEncoderLayer`` layers (model width 100, 10 heads,
    feed-forward width 2048) over the 100 ROI tokens of a functional-connectivity
    matrix, then the authors' readout, a shared ``Linear(100, 8)`` and LeakyReLU
    per ROI. The BYOL projection head, predictor, target network and masked-ROI
    heads are pretraining-only and not included.

    It is headless: the probe belongs to a downstream wrapper. It computes the
    connectivity matrix of each window itself, like ``NtConnectome``, and does
    not filter, resample or parcellate; these are pipeline steps (see the
    recipe below).

    Input and output
    ----------------
    Input: ``(batch, 100, N)`` parcel time series for any number of frames
    ``N >= 2``, in the 7-network order of the Schaefer-2018 100-parcel atlas.
    Each window is z-scored per ROI and turned into its ``(100, 100)``
    Ledoit-Wolf correlation matrix (as ``nilearn``'s
    ``ConnectivityMeasure(kind="correlation")``).

    Output: ``(batch, 1, 800)``, a single token holding the 8 readout features of
    each ROI, ROI-major (feature ``roi * 8 + k``): the 800 features the authors
    classify. One token keeps all of them under any pooling of the downstream
    wrapper.

    Reproducing the authors' downstream setting
    -------------------------------------------
    The authors parcellate C-PAC-preprocessed MNI152 scans (24 motion
    regressors, 0.01-0.08 Hz band-pass, no detrending) and use each whole scan
    (NeuralBench's ``brainmass`` cleans each scan the same way, then correlates
    each task window):

    .. code-block:: python

        extractor = neuralset.extractors.FmriExtractor(
            projection=neuralset.extractors.AtlasProjector(
                atlas="schaefer_2018",
                atlas_kwargs={"n_rois": 100, "yeo_networks": 7, "resolution_mm": 2},
                resampling_target="labels",
            ),
            cleaning=neuralset.extractors.FmriCleaner(
                confounds="friston24",
                detrend=False,
                high_pass=0.01,
                low_pass=0.08,
                filter="butterworth",
            ),
        )

    then classify the 800 features with a standard scaler and an SVM.

    Checkpoint
    ----------
    When its path is omitted, the checkpoint the authors release with their
    code (``checkpoints/checkpoints_test/test.pth``, 101,696,233 bytes, a plain
    file at the revision above on GitHub) is downloaded into ``cache_dir`` (by
    default ``~/.cache/neuraltrain/brainmass``). Its online encoder is loaded.
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    def build(
        self,
        n_spatial_locations: int,
        n_outputs: int | None = None,
    ) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtBrainMass is a headless feature extractor; use a downstream "
                "wrapper to add the output head."
            )
        if n_spatial_locations != loader.N_ROIS:
            raise ValueError(
                f"NtBrainMass requires the {loader.N_ROIS} Schaefer-2018 ROIs, "
                f"got {n_spatial_locations}."
            )
        encoder = BrainMassEncoder()
        if self.pretrained:
            checkpoint_path = self.checkpoint_path or loader.fetch_checkpoint(
                self.cache_dir
            )
            loader.load_checkpoint(encoder, checkpoint_path)
        return _BrainMassBackbone(encoder)
