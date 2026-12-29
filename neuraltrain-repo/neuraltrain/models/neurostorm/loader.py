# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""NeuroSTORM's official MAE pretraining checkpoint: download and strict loading."""

import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn

from neuraltrain.models.common import weights_cache

# Every pretraining recording was resampled to a 0.8 s TR.
PRETRAINING_FREQUENCY = 1 / 0.8

CHECKPOINT_FILENAME = "pt_neurostorm_mae_5ds.ckpt"
CHECKPOINT_URL = (
    "https://huggingface.co/zxcvb20001/NeuroSTORM/resolve/"
    "ac47adae70e487400fff4e9d0a8933d8c1af4ca7/pretraining/pt_neurostorm_mae_5ds.ckpt"
)
CHECKPOINT_SIZE_BYTES = 93_061_240
PREFIX = "model."
# the MAE decoder and mask tokens
TRAINING_ONLY = (
    "mask_token",
    "window_mask_token",
    "atlas_mask_token",
    "first_patch_expanding.",
    "layers_up.",
    "norm_up.",
    "decoder_pred.",
)


def fetch_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the authors' official checkpoint once and check its size."""
    destination = Path(cache_dir or weights_cache("neurostorm")) / CHECKPOINT_FILENAME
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
            raise ValueError(f"Incomplete NeuroSTORM checkpoint from {CHECKPOINT_URL}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the encoder tensors of the official Lightning checkpoint, strictly."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(
        {
            key.removeprefix(PREFIX): value
            for key, value in checkpoint["state_dict"].items()
            if not key.removeprefix(PREFIX).startswith(TRAINING_ONLY)
        }
    )
