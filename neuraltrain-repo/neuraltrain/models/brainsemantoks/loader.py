# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Brain-Semantoks artifacts: ROI layout, checkpoint download and loading."""

import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn

from neuraltrain.models.common import weights_cache

# 2 s TR (0.5 Hz); pretraining crops hold 100 frames, i.e. 5 patches of 20 frames
PRETRAINING_FREQUENCY = 0.5
PATCH_SIZE = 20
PRETRAINING_PATCHES = 5
EMBED_DIM = 768

# In Schaefer-400's 7-network order, each hemisphere (left, then right) lists the
# parcels of Vis, SomMot, DorsAttn, SalVentAttn, Limbic, Cont and Default.
SCHAEFER400_7N_PARCELS = ((31, 37, 23, 22, 13, 22, 52), (30, 40, 23, 25, 13, 30, 39))
N_CORTEX = 400
N_SUBCORTEX = 50  # Tian-S3, one network
N_CEREBELLUM = 7  # Buckner-7, one network
N_ROIS = N_CORTEX + N_SUBCORTEX + N_CEREBELLUM

CHECKPOINT_FILENAME = "brainsemantoks_ckpt_epoch_100.pth"
CHECKPOINT_URL = (
    "https://huggingface.co/SamGijsen/Brain-Semantoks/resolve/"
    f"e7d7bcd8fada4a182204b0d78188ca47bd3f3eb6/{CHECKPOINT_FILENAME}"
)
CHECKPOINT_SIZE_BYTES = 987_216_594
ENCODER_PREFIX = "teacher_encoder."
# never used by the authors' forward pass: the tokenizer copies kept under the
# other atlas names, and the transformer's own final norm
UNUSED = (
    "network_tokenizers.tian3.",
    "network_tokenizers.buckner7.",
    "inter_network_transformer.norm.",
)


def roi_networks() -> torch.Tensor:
    """Network of each of the 457 input rows: cortex 0-6, subcortex 7, cerebellum 8."""
    cortex = [
        torch.arange(7).repeat_interleave(torch.tensor(hemisphere))
        for hemisphere in SCHAEFER400_7N_PARCELS
    ]
    return torch.cat(
        [*cortex, torch.full((N_SUBCORTEX,), 7), torch.full((N_CEREBELLUM,), 8)]
    )


def fetch_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the authors' official checkpoint once and check its size."""
    destination = Path(cache_dir or weights_cache("brainsemantoks")) / CHECKPOINT_FILENAME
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
            raise ValueError(
                f"Incomplete Brain-Semantoks checkpoint from {CHECKPOINT_URL}"
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the teacher encoder strictly (the authors extract features with it)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    teacher = {
        key.removeprefix(ENCODER_PREFIX): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith(ENCODER_PREFIX)
    }
    encoder.load_state_dict(
        {k: v for k, v in teacher.items() if not k.startswith(UNUSED)}
    )
