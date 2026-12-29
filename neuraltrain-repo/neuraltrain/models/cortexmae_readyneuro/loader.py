# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE-ReadyNeuro's official encoder and its cortical template mask: download and
strict loading."""

import functools
import hashlib
import logging
import tempfile
import typing as tp
import urllib.request
from pathlib import Path

import numpy as np
from torch import nn

from neuraltrain.models.common import require, weights_cache

LOGGER = logging.getLogger(__name__)

# the authors resample every run to a TR of 1 s
PRETRAINING_FREQUENCY = 1.0
CLIP_FRAMES = 16
PATCH_SIZE = 6
TEMPORAL_PATCH_SIZE = 4
# a 6^3 cube is a patch when more than this fraction of its voxels is cortex
PATCH_VALID_FRACTION = 0.1
CLIP_VALUE = 3.0

REVISION = "7b8f5e2ce72f1e93a5190d88de9526c99d9d73c5"
URL = "https://huggingface.co/medarc/CortexMAE-ReadyNeuro/resolve/{revision}/{folder}/model.safetensors"
# 837 OpenNeuro studies, 22,373 h, in each subject's native space (the paper's model)
CHECKPOINT_FOLDER = "readyneuro-22373h/seed42"
CHECKPOINT_SHA256 = "a8d0e57ea47cc0e5abd518075e76312111c0e972b098b0066e27eb86197b5588"
CHECKPOINT_SIZE_BYTES = 1_211_731_968

# FSL's MNI152NLin6Asym 2 mm grid (LAS), the authors' MNI grid
FSL_SHAPE = (91, 109, 91)
FSL_AFFINE = np.array(
    [[-2.0, 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]], dtype=np.float64
)
CORTEX_MASK_FILENAME = "cortex_mask_MNI152NLin6Asym_res-02.nii.gz"
CORTICAL_GM_LABELS = (3, 42)  # aseg: left and right cerebral cortex


def fetch_checkpoint(cache_dir: str | Path | None = None) -> Path:
    """Download the official encoder once; check its size, and its SHA-256 when downloaded."""
    destination = (
        Path(cache_dir or weights_cache("cortexmae_readyneuro"))
        / CHECKPOINT_FOLDER
        / "model.safetensors"
    )
    if destination.is_file() and destination.stat().st_size == CHECKPOINT_SIZE_BYTES:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = URL.format(revision=REVISION, folder=CHECKPOINT_FOLDER)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".part", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        urllib.request.urlretrieve(url, temporary)
        if temporary.stat().st_size != CHECKPOINT_SIZE_BYTES:
            raise ValueError(f"Incomplete CortexMAE-ReadyNeuro checkpoint from {url}")
        with temporary.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError(f"Unexpected SHA-256 for the checkpoint from {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(encoder: nn.Module, checkpoint_path: str | Path) -> None:
    """Load an exported encoder strictly, as the authors' ``load_weights`` does for a
    ``.safetensors`` file (its 196 tensors include the two rotary buffers)."""
    from safetensors.torch import load_file

    tensors = load_file(str(checkpoint_path))
    encoder.load_state_dict(tensors, strict=True)
    LOGGER.info("Loaded %d tensors from %s", len(tensors), checkpoint_path)


@functools.lru_cache
def cortex_mask(cache_dir: str | None = None) -> np.ndarray:
    """The cortical gray matter on the FSL MNI152NLin6Asym 2 mm grid, ``(91, 109, 91)``
    booleans in LAS order (read-only), built once by :func:`make_cortex_mask`."""
    path = Path(cache_dir or weights_cache("cortexmae_readyneuro")) / CORTEX_MASK_FILENAME
    if not path.is_file():
        make_cortex_mask(path)
    require("nibabel", "cortexmae_readyneuro")
    import nibabel

    image = tp.cast(nibabel.Nifti1Image, nibabel.load(path))
    if image.shape != FSL_SHAPE or not np.allclose(image.affine, FSL_AFFINE):
        raise ValueError(f"{path} is not on the FSL MNI152NLin6Asym 2 mm grid")
    mask = np.asarray(image.dataobj) > 0
    mask.setflags(write=False)
    return mask


def make_cortex_mask(path: str | Path, n_iter: int = 100) -> None:
    """Write the template cortex mask: TemplateFlow's MNI152NLin2009cAsym aseg
    (1 mm, labels 3 and 42) carried onto FSL's MNI152NLin6Asym 2 mm grid by nearest
    neighbor through TemplateFlow's composite warp between the two templates, as the
    authors carry each subject's SynthSeg aseg through fMRIPrep's T1w-to-MNI warp.

    Read with nitransforms, TemplateFlow's ``from-MNI152NLin2009cAsym`` warp maps
    MNI152NLin2009cAsym points to MNI152NLin6Asym points, so the aseg is sampled at
    its inverse, solved for each voxel by fixed-point iteration.
    """
    for package in ("nibabel", "nitransforms", "templateflow"):
        require(package, "cortexmae_readyneuro")
    import nibabel
    import templateflow.api as tflow
    from nitransforms.io.itk import ITKCompositeH5
    from nitransforms.linear import Affine
    from nitransforms.manip import TransformChain
    from nitransforms.nonlinear import DenseFieldTransform

    aseg = tp.cast(
        nibabel.Nifti1Image,
        nibabel.load(
            tflow.get("MNI152NLin2009cAsym", resolution=1, seg="aseg", suffix="dseg")
        ),
    )
    warp = tflow.get(
        "MNI152NLin6Asym",
        suffix="xfm",
        mode="image",
        extension=".h5",
        **{"from": "MNI152NLin2009cAsym"},
    )
    affines: list[tp.Any] = []
    fields: list[tp.Any] = []
    for component in ITKCompositeH5.from_filename(str(warp)):
        if hasattr(component, "to_ras"):
            affines.append(Affine(component.to_ras()))
        else:
            fields.append(DenseFieldTransform(component))
    chain = TransformChain([fields[0], affines[0]])
    ijk = np.indices(FSL_SHAPE).reshape(3, -1).T.astype(np.float64)
    targets = nibabel.affines.apply_affine(FSL_AFFINE, ijk)
    points = targets.copy()
    for _ in range(n_iter):
        points += targets - chain.map(points)
    source = np.rint(
        nibabel.affines.apply_affine(np.linalg.inv(aseg.affine), points)
    ).astype(int)
    labels = np.asarray(aseg.dataobj)
    inside = np.all((source >= 0) & (source < np.array(labels.shape)), axis=1)
    cortex = np.zeros(len(points), dtype=bool)
    cortex[inside] = np.isin(labels[tuple(source[inside].T)], CORTICAL_GM_LABELS)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nibabel.save(
        nibabel.Nifti1Image(cortex.reshape(FSL_SHAPE).astype(np.uint8), FSL_AFFINE), path
    )
