# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE's official MAE checkpoints (flat maps, volume, parcels): download and strict
loading, and the cortex cubes of the volume model.

``cube_index`` follows ``_make_volume_patch_gather_ids`` in ``src/cortex_mae/transforms.py``
of https://github.com/MedARC-AI/CortexMAE at revision
``a2919e9f4018b16093c4e7b3114b814ef2132dab`` (Apache-2.0, copyright the CortexMAE authors,
MedARC), and ``volume_index`` reads the cortex mask as its ``MNICortexUnmask`` does.
"""

import functools
import hashlib
import tempfile
import typing as tp
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuraltrain.models.common import require, weights_cache

NUM_FRAMES = 16
EMBED_DIM = 768
DEPTH = 12
NUM_HEADS = 12
# the authors resample every recording to a TR of 1 s
PRETRAINING_FREQUENCY = 1.0

URL = (
    "https://huggingface.co/medarc/CortexMAE/resolve/"
    "6b687aee7ce8a921f8ddf042c23e73b6c01acf99/"
    "input_space_v3/{run}/pretrain/checkpoint-last.pth"
)
ENCODER_PREFIX = "encoder."


class Variant(tp.NamedTuple):
    """One input space of the authors' ``input_space_v3`` runs."""

    run: str  # folder of the model repository
    img_size: tuple[int, int]  # rows and columns of a frame
    patch_size: tuple[int, int, int]  # frames, rows, columns
    filename: str  # in the cache
    size_bytes: int
    sha256: str


VARIANTS = {
    # 224 x 560 flat maps, 16 x 16-pixel patches
    "flat": Variant(
        "flat_lr1e-3_1",
        (224, 560),
        (4, 16, 16),
        "cortex_mae_flat_checkpoint-last.pth",
        1_197_272_291,
        "e8f528635c806e9e871b680a83812683f34a3c88b9b255882d7d6fd2514fa7a3",
    ),
    # 465 cubes of 8 x 8 x 8 voxels of the cortex mask, one per row
    "volume": Variant(
        "mni_cortex_lr1e-3_1",
        (465, 512),
        (4, 1, 512),
        "cortex_mae_volume_checkpoint-last.pth",
        1_209_477_347,
        "30650b25845314e1317001e7c7d692e0acdaee9933757f1e22aade45ca728f57",
    ),
    # the 400 Schaefer parcels, one per row
    "parcel": Variant(
        "schaefer400_lr3e-4_1",
        (400, 1),
        (4, 1, 1),
        "cortex_mae_parcel_checkpoint-last.pth",
        1_183_349_987,
        "ad370eaf880029292a1ef062e106d788e709a063155e71a8c440abbb08845551",
    ),
}

# the volume model's grid: FSL's MNI152 2 mm grid, 91 x 109 x 91, read in RAS order
FSL_SHAPE = (91, 109, 91)
# mni6_96 is FSL's LAS grid padded by 3 voxels before x and z and cut by 7 before y
MNI6_96_SHAPE = (96, 96, 96)
MNI6_96_OFFSET = (3, -7, 3)
CUBE = 8
# a cube is kept when more than this fraction of its voxels is cortex
CUBE_VALID_FRACTION = 0.1


def fetch_checkpoint(variant: Variant, cache_dir: str | Path | None = None) -> Path:
    """Download one official checkpoint once; check its size, and its SHA-256 when
    downloaded."""
    destination = Path(cache_dir or weights_cache("cortexmae")) / variant.filename
    if destination.is_file() and destination.stat().st_size == variant.size_bytes:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = URL.format(run=variant.run)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(url, temporary)
        if temporary.stat().st_size != variant.size_bytes:
            raise ValueError(f"Incomplete CortexMAE checkpoint from {url}")
        with temporary.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != variant.sha256:
                raise ValueError(f"Unexpected SHA-256 for the checkpoint from {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load the encoder tensors of the official MAE checkpoint strictly (no decoder),
    each block's q, k and v projections fused into timm's ``qkv``."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix(ENCODER_PREFIX): value
        for key, value in checkpoint["model"].items()
        if key.startswith(ENCODER_PREFIX)
    }
    for key in [k for k in state if k.endswith((".attn.q.weight", ".attn.q.bias"))]:
        block, kind = key.rsplit(".q.", 1)
        state[f"{block}.qkv.{kind}"] = torch.cat(
            [state.pop(f"{block}.{name}.{kind}") for name in "qkv"]
        )
    encoder.load_state_dict(state)


def cube_index(mask: np.ndarray) -> np.ndarray:
    """The authors' cortex cubes of a ``(z, y, x)`` mask: ``(cubes, 512)``, the position of
    each cube voxel among the mask voxels (C order), -1 outside the mask.

    As ``_make_volume_patch_gather_ids`` in ``src/cortex_mae/transforms.py``: the mask is
    padded at the end of each axis to a multiple of 8, cut into 8 x 8 x 8 cubes (C
    order, voxels in (z, y, x) order) and the cubes with more than 10% cortex are kept.
    """
    mask = np.pad(mask, [(0, -n % CUBE) for n in mask.shape])
    ids = np.full(mask.shape, -1, dtype=np.int64)
    ids[mask] = np.arange(mask.sum())
    z, y, x = (n // CUBE for n in mask.shape)

    def cubes(a: np.ndarray) -> np.ndarray:
        a = a.reshape(z, CUBE, y, CUBE, x, CUBE).transpose(0, 2, 4, 1, 3, 5)
        return a.reshape(-1, CUBE**3)

    keep = cubes(mask).mean(axis=1) > CUBE_VALID_FRACTION
    return cubes(ids)[keep]


@functools.cache
def volume_index() -> tuple[np.ndarray, np.ndarray]:
    """The volume model's input: ``voxels``, the mni6_96 voxels (flat indices) of the
    authors' cortex mask in their order, and ``cubes``, :func:`cube_index` of the mask.

    The mask is the Schaefer-400 (17 networks) parcellation on FSL's MNI152 2 mm grid,
    non-zero voxels (132,032), read as the authors do: RAS, ``(z, y, x)`` order. The file
    is nilearn's copy of the CBIG release, identical to the authors'.
    """
    require("neuralset", "pretrain")  # the atlas file, fetched through nilearn
    import nibabel

    from neuralset.extractors.neuro import AtlasProjector

    atlas = AtlasProjector(
        atlas="schaefer_2018",
        atlas_kwargs={"n_rois": 400, "yeo_networks": 17, "resolution_mm": 2},
    ).get_atlas()
    image = tp.cast(nibabel.Nifti1Image, nibabel.load(atlas.maps))
    if image.shape != FSL_SHAPE or image.affine[0, 0] > 0:
        raise ValueError(f"Expected the LAS FSL 2 mm Schaefer atlas, got {atlas.maps}")
    mask = (np.asarray(image.dataobj) > 0)[::-1].T  # LAS (x, y, z) -> RAS (z, y, x)
    z, y, x = np.nonzero(mask)
    position = np.stack([FSL_SHAPE[0] - 1 - x, y, z]) + np.array(MNI6_96_OFFSET)[:, None]
    voxels = np.ravel_multi_index(tuple(position), MNI6_96_SHAPE)
    return voxels, cube_index(mask)
