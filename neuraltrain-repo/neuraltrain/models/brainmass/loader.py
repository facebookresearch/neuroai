# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""BrainMass artifacts: checkpoint download and loading."""

from __future__ import annotations

import logging
import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn

from neuraltrain.models.common import weights_cache

logger = logging.getLogger(__name__)

N_ROIS = 100
# The pretraining scans keep their native repetition times (about 0.7 to 3 s,
# not resampled); this is the UK Biobank rate, the largest pretraining dataset.
PRETRAINING_FREQUENCY = 1 / 0.735

CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/podismine/BrainMass/"
    "6543c9869cbb7f5369ff8f69b6dea5875f85df02/checkpoints/checkpoints_test/test.pth"
)
CHECKPOINT_FILENAME = "test.pth"
CHECKPOINT_SIZE_BYTES = 101_696_233
ENCODER_KEY = "online_network_state_dict"
# BYOL projection head of the online network, used only by the pretraining loss.
TRAINING_ONLY = ("g.",)
ALLOWED_MISSING: frozenset[str] = frozenset()


def fetch_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the authors' released checkpoint once and check its size."""
    destination = Path(cache_dir or weights_cache("brainmass")) / CHECKPOINT_FILENAME
    if destination.is_file():
        if destination.stat().st_size == CHECKPOINT_SIZE_BYTES:
            return destination
        logger.warning("Replacing incomplete BrainMass checkpoint at %s", destination)
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(CHECKPOINT_URL, temporary)
        temporary.replace(destination)
    except OSError as exc:
        raise ValueError(
            f"Failed to download {CHECKPOINT_URL}. "
            "Pre-fetch it into the cache directory on a networked node."
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
    if destination.stat().st_size != CHECKPOINT_SIZE_BYTES:
        destination.unlink()
        raise ValueError(
            "The downloaded BrainMass checkpoint does not have the expected "
            f"{CHECKPOINT_SIZE_BYTES} bytes."
        )
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the online encoder; the BYOL projection head is dropped."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {
        key: value
        for key, value in checkpoint[ENCODER_KEY].items()
        if not key.startswith(TRAINING_ONLY)
    }
    missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
    if set(missing) - ALLOWED_MISSING or unexpected:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not match the BrainMass encoder: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )
    logger.info(
        "Loaded %d BrainMass checkpoint tensors from %s", len(state_dict), checkpoint_path
    )
