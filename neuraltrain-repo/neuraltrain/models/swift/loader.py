# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SwiFT's official contrastive checkpoint: download and strict loading."""

import tempfile
import urllib.request
from pathlib import Path

import torch
from torch import nn

from neuraltrain.models.common import weights_cache

REVISION = "0b07cb156d77a7de33078c8f6fe3ddffa7b5ae9c"
CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/Transconnectome/SwiFT/"
    f"{REVISION}/pretrained_models/contrastive_pretrained.ckpt"
)
CHECKPOINT_SIZE_BYTES = 52_998_337
# the contrastive projection head, and a final norm that SwiFT's forward skips
_UNUSED = ("model.head.", "emb_mlp.", "model.norm.")


def fetch_swift_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the official checkpoint into ``cache_dir`` and check its size."""
    destination = (
        Path(cache_dir or weights_cache("swift")) / "contrastive_pretrained.ckpt"
    )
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
            raise ValueError(f"Incomplete SwiFT checkpoint from {CHECKPOINT_URL}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_swift_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load every encoder tensor (strict), leaving out the unused ones."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(
        {k: v for k, v in state["state_dict"].items() if not k.startswith(_UNUSED)}
    )
