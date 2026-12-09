# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Omni-fMRI's official MAE pretraining checkpoint: download and strict loading."""

import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from numpy._core import multiarray
from torch import nn

from neuraltrain.models.common import weights_cache

# pretraining TR: 0.72 s
PRETRAINING_FREQUENCY = 1 / 0.72

CHECKPOINT_URL = (
    "https://huggingface.co/OneMore1/Omni-fMRI/resolve/"
    "0bd3c34ba191e6ed9ac2a453b314f79178b7dfb2/checkpoint.pth"
)
CHECKPOINT_FILENAME = "omnifmri_checkpoint.pth"
CHECKPOINT_SIZE_BYTES = 1_880_318_274
PREFIX = "encoder."
# aliases of loaded tensors and two unused buffers
_SKIPPED = (
    "mixed_patch.cls_token",
    "mixed_patch.base_pos_embed",
    "mixed_patch.patch_embed.",
    "patch_tokenizer.",
)


def fetch_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the authors' official checkpoint once and check its size."""
    destination = Path(cache_dir or weights_cache("omnifmri")) / CHECKPOINT_FILENAME
    if destination.is_file() and destination.stat().st_size == CHECKPOINT_SIZE_BYTES:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(CHECKPOINT_URL, temporary)
        if temporary.stat().st_size != CHECKPOINT_SIZE_BYTES:
            raise ValueError(f"Incomplete Omni-fMRI checkpoint from {CHECKPOINT_URL}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the encoder tensors of the official checkpoint strictly (no decoder)."""
    # the numpy scalars of the training state saved with the weights
    with torch.serialization.safe_globals(
        [multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    ):
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True, mmap=True
        )
    tensors = {
        key.removeprefix(PREFIX): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith(PREFIX)
    }
    encoder.load_state_dict(
        {key: value for key, value in tensors.items() if not key.startswith(_SKIPPED)}
    )
