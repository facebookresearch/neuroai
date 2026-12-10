# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CortexMAE-ReadyNeuro's pretrained encoder as a headless neuraltrain model.

The patch grid and the frame standardization follow ``build_patch_grid``,
``volume_to_patches``, ``world_coordinates`` and ``standardize_frames``
(``src/fmrifm/pretrain_data.py``) and the clip splitting follows ``EvalWrapper``
(``src/brainmarks/models/fmrifm.py``) of https://github.com/SophontAI/CortexMAE-ReadyNeuro
at revision ``e4e298c92a49ef6c97db994bed11d667897f9292`` (MIT License, copyright 2026
Sophont AI).
"""

import typing as tp

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from neuraltrain.models.base import BaseBrainModelConfig
from neuraltrain.models.common import require

from . import loader

if tp.TYPE_CHECKING:
    from exca import ConfDict

    from .encoder import Encoder

# mni6_96 (FmriCropOrPad widths [[3, 2], [-7, -6], [3, 2]] after the flip to LAS): voxel
# (i, j, k) of the FSL grid is voxel (i + 3, j - 7, k + 3) of the 96^3 volume
_MNI6_96_OFFSET = (3, -7, 3)
_MNI6_96_SHAPE = (96, 96, 96)


def _patch_grid(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The authors' ``build_patch_grid``: 6^3 cubes from voxel 0 of each axis (padded at
    the end), kept when more than 10% of their voxels are in ``mask``. Returns each
    kept cube's voxels as indices into ``mask.nonzero()`` (C order; -1 outside the
    mask), ``(N, 216)``, and its center in voxels (start + 2.5), ``(N, 3)``."""
    size = loader.PATCH_SIZE

    def to_patches(volume: np.ndarray) -> np.ndarray:
        depth, height, width = volume.shape
        volume = volume.reshape(
            depth // size, size, height // size, size, width // size, size
        )
        return volume.transpose(0, 2, 4, 1, 3, 5).reshape(-1, size**3)

    padded = np.pad(mask, [(0, -length % size) for length in mask.shape])
    valid_voxels = to_patches(padded)
    sparse_ids = np.full(padded.shape, -1, dtype=np.int64)
    sparse_ids[mask.nonzero()] = np.arange(mask.sum())
    gather_ids = to_patches(sparse_ids)
    starts = np.mgrid[tuple(slice(0, length, size) for length in padded.shape)]
    centers = starts.reshape(3, -1).T.astype(np.float32) + (size - 1) / 2
    included = valid_voxels.mean(axis=1) > loader.PATCH_VALID_FRACTION
    return gather_ids[included], centers[included]


def _world_coordinates(voxels: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """The authors' ``world_coordinates``: ``(N, 3)`` voxel coordinates in millimetres."""
    homogeneous = np.concatenate(
        [voxels.astype(np.float64), np.ones((len(voxels), 1))], axis=1
    )
    return (homogeneous @ affine.T)[:, :3].astype(np.float32)


def _pad_frames(values: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Pad ``(B, T, V)`` to ``n_frames`` by reflecting the tail back on itself without
    repeating the last frame, as the authors' ``EvalWrapper``; a window too short to
    reflect repeats its first frame."""
    pad = n_frames - values.shape[1]
    if pad <= 0:
        return values
    mirror = (values.shape[1] - 2 - torch.arange(pad, device=values.device)).clamp(min=0)
    return torch.cat([values, values.index_select(1, mirror)], dim=1)


def _standardize_frames(values: torch.Tensor) -> torch.Tensor:
    """Z-score each frame of ``(B, T, V)`` over the voxels that are not zero in every
    frame (in float64, std plus 1e-6, as the authors' ``standardize_frames``); the
    others, outside the recording's coverage, stay at zero."""
    covered = (values != 0).any(dim=1, keepdim=True)
    weights = covered.double()
    count = weights.sum(dim=-1, keepdim=True).clamp(min=1)
    values64 = values.double()
    mean = (values64 * weights).sum(dim=-1, keepdim=True) / count
    std = (((values64 - mean) * weights) ** 2).sum(dim=-1, keepdim=True).div(count).sqrt()
    return ((values64 - mean) / (std + 1e-6) * weights).to(values.dtype)


class _ReadyNeuroBackbone(nn.Module):
    """Cortical cubes of 16-frame clips, encoded clip by clip; returns their tokens."""

    voxels: torch.Tensor
    patches: torch.Tensor
    coords: torch.Tensor

    def __init__(self, encoder: "Encoder", mask: np.ndarray) -> None:
        super().__init__()
        self.encoder = encoder
        # the encoder runs under bfloat16 autocast on GPU (False: in the input's dtype)
        self.autocast = True
        voxels = np.stack(mask.nonzero(), axis=1) + np.array(_MNI6_96_OFFSET)
        if (voxels < 0).any() or (voxels >= np.array(_MNI6_96_SHAPE)).any():
            raise ValueError("the cortex mask reaches past the mni6_96 volume")
        gather_ids, centers = _patch_grid(mask)
        # -1 (outside the cortex) reads the zero appended after the last voxel
        gather_ids = np.where(gather_ids < 0, len(voxels), gather_ids)
        flat = np.ravel_multi_index(tuple(voxels.T), _MNI6_96_SHAPE)
        self.register_buffer("voxels", torch.from_numpy(flat), persistent=False)
        self.register_buffer("patches", torch.from_numpy(gather_ids), persistent=False)
        coords = _world_coordinates(centers, loader.FSL_AFFINE)
        self.register_buffer("coords", torch.from_numpy(coords), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 96, 96, 96, T) mni6_96 volumes -> (B, tokens, 1024)."""
        values = x.flatten(1, 3).index_select(1, self.voxels).transpose(1, 2)
        n_frames = values.shape[1]
        clip = loader.CLIP_FRAMES
        if n_frames >= clip:
            target = -(-n_frames // clip) * clip
        else:
            target = (
                -(-n_frames // loader.TEMPORAL_PATCH_SIZE) * loader.TEMPORAL_PATCH_SIZE
            )
        values = _standardize_frames(_pad_frames(values, target))
        values = F.pad(values, (0, 1))  # the zero read outside the cortex
        patches = values[..., self.patches].clamp(-loader.CLIP_VALUE, loader.CLIP_VALUE)
        coords = self.coords[None]
        tokens = []
        with torch.autocast(
            x.device.type, torch.bfloat16, enabled=self.autocast and x.is_cuda
        ):
            for start in range(0, target, clip):
                encoded = self.encoder(
                    patches[:, start : start + clip], coords.to(x.dtype)
                )
                tokens.append(encoded.flatten(1, 2))
        return torch.cat(tokens, dim=1).to(x.dtype)


class NtCortexMaeReadyNeuro(BaseBrainModelConfig):
    """CortexMAE-ReadyNeuro's pretrained encoder (official checkpoint), headless.

    CortexMAE-ReadyNeuro is the masked autoencoder of Liu, Lane, Muhammad, Abraham and
    Scotti, "Scaling fMRI Foundation Models with Native-Space Data from Heterogeneous
    Public Studies" (MedARC / Sophont, 2026): a ViT-L (24 blocks, 1024 dimensions, 16
    heads; RMSNorm, query-key norms, no biases) over cortical 6 x 6 x 6-voxel cubes of
    4 frames at 1 s, placed by a 4-D simplex rotary embedding of their world
    coordinates in millimetres; ``encoder.py`` gives the sources. This class loads the
    paper's model, ``readyneuro-22373h`` (837 OpenNeuro studies, 22,373 h, each subject in
    native space).

    Input: ``(batch, 96, 96, 96, T)`` MNI152NLin6Asym volumes at 2 mm and 1 Hz in LAS
    order, zero outside the brain, on the ``mni6_96`` grid (FSL's 91 x 109 x 91 grid
    padded by (3, 2) along x and z and cropped to its y slices 7-102). The model reads
    the voxels of a template cortex mask (:func:`loader.cortex_mask`) back on FSL's
    grid, z-scores each frame over them (the voxels that are zero in every frame
    excepted), takes the 6^3 cubes of FSL's grid with more than 10% cortex (929; the
    other voxels of a cube are zero), clips them to ±3 and places each at its center in
    millimetres. Output: ``(batch, tokens, 1024)`` patch tokens, (clip, frame, cube)
    order: a window of at least 16 frames is padded to whole 16-frame clips by
    reflecting its tail, as the authors do, and each clip gives 4 x 929 tokens; a
    shorter window is padded to whole 4-frame temporal patches (its tail reflected) and
    gives one token per patch and cube, which is the 16-frame clip with its fully
    padded patches dropped. The encoder runs under bfloat16 autocast.

    The authors' preprocessing: each run in MNI152NLin6Asym at 2 mm (fMRIPrep), every
    voxel z-scored over the run (``numpy.std``; flat voxels set to zero), then resampled
    to 1 s (an order-8 Chebyshev type I anti-aliasing filter when downsampling, then
    cubic interpolation); per subject, the cortical gray matter of SynthSeg (labels 3
    and 42) carried into MNI through fMRIPrep's warp and intersected with the BOLD
    coverage; 16-frame clips, frames z-scored over the cortex, cubes as above, clipped
    to ±3; the encoder under float16 autocast. For this model, NeuralBench's ``mni6_96``
    space z-scores each voxel over the run without detrending, resamples it to 1 Hz at
    the true times with the same anti-aliasing filter, then linear interpolation
    (:meth:`adapt_neuralbench_config`), and keeps zeros outside the brain.

    When its path is omitted, the official encoder (``model.safetensors`` of
    https://huggingface.co/medarc/CortexMAE-ReadyNeuro at revision
    ``7b8f5e2ce72f1e93a5190d88de9526c99d9d73c5``, 1,211,731,968 bytes, CC BY-NC 4.0) is
    downloaded once into ``cache_dir`` (by default ``~/.cache/neuraltrain/cortexmae_readyneuro``).
    """

    pretraining_frequency: tp.ClassVar[float] = loader.PRETRAINING_FREQUENCY

    pretrained: bool = True
    checkpoint_path: str | None = None
    cache_dir: str | None = None

    @classmethod
    def adapt_neuralbench_config(cls, config: "ConfDict") -> list["ConfDict"]:
        """Low-pass before the 1 Hz resampling and a z-score per voxel without detrending,
        as the authors do: ``mni6_96``, layered after the model YAML, replaces
        ``data.neuro``, so its clean and resample steps are set here."""
        if config.get("data.neuro.pipeline.resample.name") != "FmriResample":
            raise ValueError(f"{cls.__name__} reads mni6_96, an FmriResample pipeline")
        cell = config.copy()
        cell["data.neuro.pipeline.clean.cleaning.detrend"] = False
        cell["data.neuro.pipeline.resample.antialias"] = True
        return [cell]

    def build(self, n_outputs: int | None = None) -> nn.Module:
        if n_outputs is not None:
            raise ValueError(
                "NtCortexMaeReadyNeuro is headless; use a downstream wrapper for the head."
            )
        require("timm")  # the encoder's MLPs are timm's
        from .encoder import Encoder

        encoder = Encoder(
            patch_size=loader.PATCH_SIZE, temporal_patch_size=loader.TEMPORAL_PATCH_SIZE
        )
        if self.pretrained:
            checkpoint = self.checkpoint_path or loader.fetch_checkpoint(self.cache_dir)
            loader.load_checkpoint(encoder, checkpoint)
        return _ReadyNeuroBackbone(encoder, loader.cortex_mask(self.cache_dir))
