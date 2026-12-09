# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-JEPA ViT-B ep300 artifacts: download and checkpoint loading."""

import logging
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuraltrain.models.common import weights_cache

logger = logging.getLogger(__name__)

N_ROIS = 450
NUM_FRAMES = 160
PATCH_SIZE = 16
EMBED_DIM = 768
# UK Biobank TR (0.735 s) with every 3rd frame kept, as in ep300 pretraining.
PRETRAINING_FREQUENCY = 1 / (3 * 0.735)

GRADIENT_MAPPING_URL = (
    "https://raw.githubusercontent.com/Eric-LRL/Brain-JEPA/"
    "b1dfa93eb331d1e70476446b06fc8a1ac3c92345/data/gradient_mapping_450.csv"
)
CHECKPOINT_FILENAME = "jepa-ep300.pth.tar"
CHECKPOINT_GOOGLE_DRIVE_ID = "1LL3gM-i5SLDWCFyvj71M3peLeU6V2qMR"
CHECKPOINT_SIZE_BYTES = 1_513_861_285


def fetch_gradient_mapping(cache_dir: str | Path | None = None) -> Path:
    """Download the public 450-ROI gradient mapping into ``cache_dir``."""
    destination = (
        Path(cache_dir or weights_cache("brainjepa")) / "gradient_mapping_450.csv"
    )
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(GRADIENT_MAPPING_URL, temporary)
        temporary.replace(destination)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            "Failed to download the Brain-JEPA gradient mapping from "
            f"{GRADIENT_MAPPING_URL}. Pre-fetch it into the cache directory "
            "on a networked node."
        ) from exc
    return destination


def fetch_brain_jepa_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the authors' official ep300 checkpoint and check its size."""
    destination = Path(cache_dir or weights_cache("brainjepa")) / CHECKPOINT_FILENAME
    if destination.is_file():
        if destination.stat().st_size == CHECKPOINT_SIZE_BYTES:
            return destination
        logger.warning("Replacing incomplete Brain-JEPA checkpoint at %s", destination)
        destination.unlink()
    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "Downloading the official Brain-JEPA checkpoint needs gdown, from the optional "
            "brainjepa extra: `pip install 'neuraltrain[brainjepa]'`, or pass an existing "
            "checkpoint_path."
        ) from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=CHECKPOINT_GOOGLE_DRIVE_ID, output=str(destination), quiet=False)
    if destination.stat().st_size != CHECKPOINT_SIZE_BYTES:
        destination.unlink()
        raise ValueError(
            "The downloaded Brain-JEPA checkpoint does not have the expected "
            f"{CHECKPOINT_SIZE_BYTES} bytes."
        )
    return destination


def load_gradient_embeddings(gradient_path: str | Path) -> torch.Tensor:
    """Load the exact 450-ROI gradient table used by the ep300 checkpoint."""
    arr = np.loadtxt(gradient_path, delimiter=",", dtype=np.float32)
    if arr.shape != (N_ROIS, 30):
        raise ValueError(
            f"Expected the Brain-JEPA (450, 30) gradient mapping, got "
            f"{arr.shape} from {gradient_path}."
        )
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def load_brain_jepa_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the ep300 ``target_encoder``; only the gradient buffer may be absent."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {
        key.removeprefix("module."): value
        for key, value in checkpoint["target_encoder"].items()
    }
    missing, unexpected = encoder.load_state_dict(state_dict, strict=False)
    if set(missing) - {"gradient_pos_embed"} or unexpected:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not a compatible Brain-JEPA target "
            f"encoder: missing={sorted(missing)}, unexpected={sorted(unexpected)}."
        )
    logger.info("Loaded the Brain-JEPA ep300 weights from %s", checkpoint_path)
