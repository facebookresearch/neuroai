# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""SiT (Surface vision Transformer) model.

Implements the Surface Vision Transformer of Dahan, Simon, et al. "Surface
Vision Transformers: Attention-Based Modelling applied to Cortical Analysis."
MIDL 2022.  See https://arxiv.org/abs/2203.16414
"""

import functools
import logging
import typing as tp
from enum import Enum
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .base import BaseBrainModelConfig, BaseModelConfig
from .common import Mlp, get_1d_sincos_pos_embed
from .transformer import TitanTransformer

logger = logging.getLogger(__name__)


class Density(Enum):
    """Surface meshes, and the coarser triangle grids that cut them into patches.

    ``FS<d>`` is fsaverage<d>, the ``d``-th subdivision of MNE's icosphere.
    ``FSLR32K`` is fs_LR 32k, the cortical mesh of HCP's CIFTI 91k
    grayordinates: an icosahedron whose edges are split into 57 = 3 x 19
    segments, so its nested grids split them into 1 (``FSLR_F1``: the 20
    faces), 3 (``FSLR_F3``, the default) or 19 (``FSLR_F19``) segments.
    """

    FS1 = 1
    FS2 = 2
    FS3 = 3
    FS4 = 4
    FS5 = 5
    FS6 = 6
    FSLR32K = "fsLR32k"
    FSLR_F1 = "fsLR_f1"
    FSLR_F3 = "fsLR_f3"
    FSLR_F19 = "fsLR_f19"


# (n_patches_per_hemi, n_vertices_per_patch) for each (mesh, grid) pair
DENSITY_TO_PATCH_VERTEX_SIZE = {
    Density.FS6: {
        Density.FS1: (80, 561),
        Density.FS2: (320, 153),
        Density.FS3: (1280, 45),
        Density.FS4: (5120, 15),
        Density.FS5: (20480, 6),
    },
    Density.FS5: {
        Density.FS1: (80, 153),
        Density.FS2: (320, 45),
        Density.FS3: (1280, 15),
        Density.FS4: (5120, 6),
    },
    # 20 f^2 triangles of (57 / f + 1) (57 / f + 2) / 2 vertices
    Density.FSLR32K: {
        Density.FSLR_F1: (20, 1711),
        Density.FSLR_F3: (180, 210),
        Density.FSLR_F19: (7220, 10),
    },
}
#: grid of fs_LR data when the configured one is an fsaverage grid
FSLR_DEFAULT_GRID = Density.FSLR_F3
#: vertices per hemisphere of the fs_LR 32k mesh
FSLR32K_VERTICES = 32492
#: grayordinates of a CIFTI 91k file: the fs_LR 32k cortex without its medial
#: wall (29,696 left, then 29,716 right vertices), then 31,870 subcortical voxels
CIFTI_91K_SIZE = 91282
#: its cortical grayordinates, which come first: the axis of a cortex-only selection
CIFTI_91K_CORTEX_SIZE = 59412
_FSLR_EDGE_SEGMENTS = 57
_FSLR_GRID_FREQUENCY = {Density.FSLR_F1: 1, Density.FSLR_F3: 3, Density.FSLR_F19: 19}
_TEMPLATEFLOW_FSLR = "https://templateflow.s3.amazonaws.com/tpl-fsLR/"
#: TemplateFlow's fs_LR 32k files used by the surface models, pinned by SHA-256
FSLR_FILES = {
    "tpl-fsLR_hemi-L_den-32k_sphere.surf.gii": (
        "1846b053f870405466776d004d714cc1da0cec7361761c65a864782dd09f30a8"
    ),
    # re-released 2026-12-11: named labels and int32 data, the same mask
    "tpl-fsLR_hemi-L_den-32k_desc-nomedialwall_dparc.label.gii": (
        "34fd152d654402a36b48fb3f1fa26d53722447f9b8817a86b616a53ff1b01b87"
    ),
    "tpl-fsLR_hemi-R_den-32k_desc-nomedialwall_dparc.label.gii": (
        "fe644de10a84f1f2e693aa51c394610a389db452cf51035550c6dfcb434710b8"
    ),
    "tpl-fsLR_den-32k_hemi-L_midthickness.surf.gii": (
        "036a8b6c84fa4b581b7ad7b36d99190b57ad6755c9d7ef7adc3e9ffc6448f1af"
    ),
    "tpl-fsLR_den-32k_hemi-R_midthickness.surf.gii": (
        "9d2cef05096c433b134870456abebe7ff201cdda60ce5741d7b794018eeccda7"
    ),
}


def _fsaverage_vertices(density: Density) -> int:
    """Vertices per hemisphere of fsaverage<d>."""
    value = density.value
    if not isinstance(value, int):
        raise ValueError(f"{density} is not an fsaverage mesh")
    return 10 * 4**value + 2


# input size -> mesh: both hemispheres of fsaverage<d>, or a CIFTI 91k file or its cortex
_N_VERTICES_TO_DENSITY = {
    **{2 * _fsaverage_vertices(d): d for d in Density if isinstance(d.value, int)},
    CIFTI_91K_SIZE: Density.FSLR32K,
    CIFTI_91K_CORTEX_SIZE: Density.FSLR32K,
}
# MNE icosphere coordinates are only accurate to ~8e-5: a tighter tolerance
# drops vertices lying on patch edges and corners.
_PATCH_TOLERANCE = 1e-4


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@functools.cache
def surface_patches(mesh: Density, grid: Density) -> np.ndarray:
    """Vertex indices of the ``mesh`` inside each triangle of the ``grid``.

    fsaverage tables are computed from MNE's icospheres, whose vertices are the
    fsaverage vertices; fs_LR 32k tables by cutting the mesh along its own grid
    lines (:func:`_fslr_patches`).  A vertex belongs to a patch if it lies
    inside or on the edges of the coarse triangle, so vertices on a shared edge
    belong to every adjacent patch.

    Returns an int array of shape ``(n_vertices_per_patch, n_patches)``; each
    column is one patch, with sorted vertex indices.  fsaverage patch ``j`` is
    the ``j``-th triangle of the coarse icosphere; fs_LR patches go icosahedron
    face by face, row by row.  Results are cached, so the array is read-only.
    """
    try:
        n_patches, n_vertices = DENSITY_TO_PATCH_VERTEX_SIZE[mesh][grid]
    except KeyError:
        raise ValueError(f"Unsupported (mesh, grid) pair: ({mesh}, {grid})") from None
    if mesh is Density.FSLR32K:
        return _fslr_patches(grid)
    from mne.surface import _get_ico_surface
    from scipy.spatial import cKDTree

    fine = _unit(_get_ico_surface(mesh.value)["rr"])
    coarse = _get_ico_surface(grid.value)
    tree = cKDTree(fine)
    patches: list[np.ndarray] = []
    for a, b, c in _unit(coarse["rr"])[coarse["tris"]]:
        centre = _unit(a + b + c)
        radius = 1.05 * max(np.linalg.norm(centre - p) for p in (a, b, c))
        candidates = np.array(sorted(tree.query_ball_point(centre, radius)))
        sign = np.sign(np.cross(b - a, c - a) @ a)
        planes = np.stack([np.cross(a, b), np.cross(b, c), np.cross(c, a)])
        inside = (sign * (fine[candidates] @ planes.T) >= -_PATCH_TOLERANCE).all(axis=1)
        patch = candidates[inside]
        if len(patch) != n_vertices:
            raise ValueError(
                f"fs{mesh.value} patch {len(patches)} of the fs{grid.value} grid has "
                f"{len(patch)} vertices, expected {n_vertices}"
            )
        patches.append(patch)
    if len(patches) != n_patches:
        raise ValueError(f"Got {len(patches)} patches, expected {n_patches}")
    table = np.stack(patches, axis=1)
    table.flags.writeable = False
    return table


def fslr_file(name: str) -> Path:
    """Local copy of one of TemplateFlow's :data:`FSLR_FILES`.

    Fetched once into torch hub's cache (``$TORCH_HOME/hub/templateflow``) and
    checked against its SHA-256.
    """
    path = Path(torch.hub.get_dir()) / "templateflow" / "tpl-fsLR" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.hub.download_url_to_file(
                _TEMPLATEFLOW_FSLR + name,
                str(path),
                hash_prefix=FSLR_FILES[name],
                progress=False,
            )
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Could not fetch {name} into {path.parent}: fetch it from "
                f"{_TEMPLATEFLOW_FSLR} on a networked node"
            ) from exc
    return path


def _fslr_patches(grid: Density) -> np.ndarray:
    """fs_LR 32k patches of the ``grid``, from the mesh's own topology.

    The 12 icosahedron corners are the only vertices with 5 neighbors, 57 hops
    apart along each icosahedron edge.  The grid lines are these edges and,
    inside each icosahedron face, the straight lines through the points every
    ``57 / f`` hops along them; the triangles still connected once the mesh is
    cut along the grid lines form the patches.  The right sphere mirrors the
    left one vertex for vertex, so one table serves both hemispheres.
    """
    from nibabel.gifti import GiftiImage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path

    n_patches, n_vertices = DENSITY_TO_PATCH_VERTEX_SIZE[Density.FSLR32K][grid]
    n_seg, frequency = _FSLR_EDGE_SEGMENTS, _FSLR_GRID_FREQUENCY[grid]
    step = n_seg // frequency
    sphere = GiftiImage.from_filename(
        fslr_file("tpl-fsLR_hemi-L_den-32k_sphere.surf.gii")
    )
    faces = np.asarray(sphere.agg_data("NIFTI_INTENT_TRIANGLE"), dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n = FSLR32K_VERTICES
    adjacency = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)
    ).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.int8)
    corners = np.flatnonzero(np.asarray(adjacency.sum(axis=1)).ravel() == 5)
    if len(corners) != 12:
        raise ValueError(f"fs_LR sphere has {len(corners)} 5-neighbor vertices, not 12")
    dist, pred = shortest_path(
        adjacency, unweighted=True, indices=corners, return_predecessors=True
    )

    def path(predecessors: np.ndarray, row: int, src: int, dst: int) -> list[int]:
        out = [dst]
        while out[-1] != src:
            out.append(int(predecessors[row, out[-1]]))
        return out[::-1]

    hops = dist[:, corners]
    sides: dict[tuple[int, int], list[int]] = {}
    for i in range(12):
        for j in range(i + 1, 12):
            if hops[i, j] == n_seg:
                sides[i, j] = path(pred, i, int(corners[i]), int(corners[j]))
                sides[j, i] = sides[i, j][::-1]
    ico_faces = [
        (i, j, k)
        for i in range(12)
        for j in range(i + 1, 12)
        for k in range(j + 1, 12)
        if hops[i, j] == hops[i, k] == hops[j, k] == n_seg
    ]
    if len(sides) != 60 or len(ico_faces) != 20:
        raise ValueError("fs_LR sphere is not a subdivided icosahedron")
    # inside each face (a, b, c): the lines parallel to its sides, every `step`
    # hops, as (start, end, length)
    chords = []
    for a, b, c in ico_faces:
        ab, ac, bc = sides[a, b], sides[a, c], sides[b, c]
        for t in range(step, n_seg, step):
            chords += [
                (ab[t], ac[t], t),
                (ab[n_seg - t], bc[t], t),
                (ac[t], bc[t], n_seg - t),
            ]
    starts = sorted({start for start, _, _ in chords})
    row = {start: r for r, start in enumerate(starts)}
    lines = list(sides.values())
    if chords:  # the 1-segment grid has none: its patches are the 20 faces
        chord_dist, chord_pred = shortest_path(
            adjacency, unweighted=True, indices=starts, return_predecessors=True
        )
    for start, end, length in chords:
        if chord_dist[row[start], end] != length:
            raise ValueError("fs_LR sphere is not a regular subdivision")
        lines.append(path(chord_pred, row[start], start, end))
    cut = {(min(u, v), max(u, v)) for line in lines for u, v in zip(line[:-1], line[1:])}
    # triangles sharing an uncut edge belong to the same patch
    keys = np.sort(edges, axis=1)
    owner = np.tile(np.arange(len(faces)), 3)
    uncut = np.array([(u, v) not in cut for u, v in keys.tolist()])
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, owner, uncut = keys[order], owner[order], uncut[order]
    shared = (keys[1:] == keys[:-1]).all(axis=1) & uncut[1:]
    links = coo_matrix(
        (np.ones(int(shared.sum())), (owner[:-1][shared], owner[1:][shared])),
        shape=(len(faces), len(faces)),
    )
    n_found, labels = connected_components(links, directed=False)
    if n_found != n_patches or len(set(np.bincount(labels).tolist())) != 1:
        raise ValueError(f"Got {n_found} fs_LR patches, expected {n_patches} equal ones")
    grouped = faces[np.argsort(labels, kind="stable")].reshape(n_patches, -1)
    members = [np.unique(group) for group in grouped]
    if {len(m) for m in members} != {n_vertices}:
        raise ValueError(f"fs_LR patches do not all have {n_vertices} vertices")
    patches = np.stack(members)
    # order: icosahedron face by face, rows from its first corner, left to right.
    # Inside face (a, b, c), a vertex is 2 x 57 hops from the 3 corners in total.
    mean_hops = dist[:, patches].mean(axis=2).T  # (n_patches, 12)
    tri = np.array(ico_faces)
    totals = mean_hops[:, tri].sum(axis=2)
    face = totals.argmin(axis=1)
    a, b, c = (mean_hops[np.arange(n_patches), tri[face, k]] for k in range(3))
    rows = np.floor(a / step).astype(int)
    expected = np.tile(2 * np.arange(frequency) + 1, 20)
    if not np.allclose(totals.min(axis=1), 2 * n_seg) or not np.array_equal(
        np.bincount(face * frequency + rows, minlength=20 * frequency), expected
    ):
        raise ValueError("fs_LR patches do not fill the icosahedron faces row by row")
    table = np.ascontiguousarray(patches[np.lexsort((b - c, rows, face))].T)
    table.flags.writeable = False
    return table


@functools.cache
def fslr_cifti_patches(grid: Density) -> np.ndarray:
    """fs_LR ``grid`` patches as indices into the grayordinates of a CIFTI 91k file.

    Returns an int array of shape ``(n_vertices_per_patch, 2 * n_patches)``:
    the left hemisphere's patches, then the right one's, each in the order of
    :func:`surface_patches`.  CIFTI files leave out the medial wall: its
    vertices point to ``CIFTI_91K_SIZE``, one past the last grayordinate, where
    the caller appends a zero.  Subcortical grayordinates are never read, so the
    indices also address an axis holding only the cortex (see
    :func:`cifti_axis_indices`).  Results are cached, so the array is read-only.
    """
    from nibabel.gifti import GiftiImage

    table = surface_patches(Density.FSLR32K, grid)
    hemis: list[np.ndarray] = []
    offset = 0
    for hemi in "LR":
        label = fslr_file(
            f"tpl-fsLR_hemi-{hemi}_den-32k_desc-nomedialwall_dparc.label.gii"
        )
        cortex = np.flatnonzero(
            np.asarray(GiftiImage.from_filename(label).agg_data()) > 0
        )
        lookup = np.full(FSLR32K_VERTICES, CIFTI_91K_SIZE, dtype=np.int64)
        lookup[cortex] = offset + np.arange(len(cortex))
        hemis.append(lookup[table])
        offset += len(cortex)
    if offset != CIFTI_91K_CORTEX_SIZE:
        raise ValueError(
            f"Got {offset} cortex grayordinates, expected {CIFTI_91K_CORTEX_SIZE}"
        )
    out = np.concatenate(hemis, axis=1)
    out.flags.writeable = False
    return out


def cifti_axis_indices(indices: torch.Tensor, n_grayordinates: int) -> torch.Tensor:
    """:func:`fslr_cifti_patches` indices for an axis of ``n_grayordinates``.

    The axis holds a whole CIFTI 91k file (``CIFTI_91K_SIZE``) or only its
    cortex (``CIFTI_91K_CORTEX_SIZE``, the first grayordinates, e.g. neuralset's
    ``CiftiProjector(selected_rois={"cortex"})``).  The medial wall reads the
    zero that the caller appends right after the axis.
    """
    if n_grayordinates == CIFTI_91K_SIZE:
        return indices
    if n_grayordinates == CIFTI_91K_CORTEX_SIZE:
        return torch.where(indices == CIFTI_91K_SIZE, n_grayordinates, indices)
    raise ValueError(
        f"Expected the {CIFTI_91K_SIZE} grayordinates of a CIFTI 91k file or its "
        f"{CIFTI_91K_CORTEX_SIZE} cortical ones (fs_LR 32k), got {n_grayordinates}"
    )


class PositionalEmbeddingConfig(BaseModelConfig):
    """Positional embedding configuration.

    Parameters
    ----------
    pe_type :
        Type of positional encoding (``'trainable'``, ``'sin-cos'``,
        or ``None`` to disable).
    exclude_cls_token :
        Whether to exclude the class token from positional embedding.
    """

    pe_type: tp.Literal["trainable", "sin-cos"] | None = "sin-cos"
    exclude_cls_token: bool = True

    def build(
        self,
        n_patches: int,
        embed_dim: int,
        has_cls_token: bool = False,
    ) -> "PositionalEmbedding":
        return PositionalEmbedding(
            self,
            n_patches,
            embed_dim,
            has_cls_token,
        )


class PositionalEmbedding(nn.Module):
    """Positional embedding supporting learnable and fixed sinusoidal encodings.

    Parameters
    ----------
    config :
        Positional embedding configuration.
    n_patches :
        Number of patches (excluding class token).
    embed_dim :
        Dimension of embeddings.
    """

    def __init__(
        self,
        config: PositionalEmbeddingConfig,
        n_patches: int,
        embed_dim: int,
        has_cls_token: bool = False,
    ):
        super().__init__()
        self.config = config
        self.n_patches = n_patches
        self.embed_dim = embed_dim

        self.pe_len = n_patches
        if not config.exclude_cls_token and has_cls_token:
            self.pe_len += 1

        self.pos_embedding: torch.Tensor | None
        if config.pe_type is None:
            self.pos_embedding = None
        elif config.pe_type == "trainable":
            self.pos_embedding = nn.Parameter(
                torch.randn(1, self.pe_len, embed_dim) * 0.02,
                requires_grad=True,
            )
        elif config.pe_type == "sin-cos":
            pos_embed = get_1d_sincos_pos_embed(
                embed_dim, np.arange(self.pe_len, dtype=np.float32)
            )
            self.register_buffer(
                "pos_embedding", torch.from_numpy(pos_embed).float().unsqueeze(0)
            )
        else:
            raise ValueError(f"Unknown pe_type: {config.pe_type}")

    def add(self, x: torch.Tensor, has_cls_token: bool = False) -> torch.Tensor:
        """Add positional embeddings to input of shape ``(B, N, D)``."""
        if self.pos_embedding is None:
            return x
        if self.config.exclude_cls_token and has_cls_token:
            return torch.cat([x[:, :1], x[:, 1:] + self.pos_embedding], dim=1)
        return x + self.pos_embedding


class TokenizerConfig(BaseModelConfig):
    """Surface-based tokenization configuration.

    Parameters
    ----------
    mesh_resolution :
        Input mesh: fsaverage (e.g. ``FS6`` = fsaverage6), or ``FSLR32K`` for
        the grayordinates of a CIFTI 91k file.
    grid_resolution :
        Patch sampling grid (e.g. ``FS2`` = 320 patches/hemi on fsaverage;
        ``FSLR_F1`` = 20, ``FSLR_F3`` = 180 or ``FSLR_F19`` = 7,220 patches/hemi
        on fs_LR).
    hemi :
        Which hemisphere(s) to tokenize (``'both'``, ``'left'``, or ``'right'``).
    """

    mesh_resolution: Density = Density.FS6
    grid_resolution: Density = Density.FS2
    hemi: tp.Literal["both", "left", "right"] = "both"

    def build(self, n_frames: int) -> "Tokenizer":
        return Tokenizer(self, n_frames)


class Tokenizer(nn.Module):
    """Tokenize full-resolution surface data into patches.

    Each patch contains vertices from the high-resolution mesh that fall
    within a triangle of the coarser sampling grid.  On fs_LR, the input is the
    grayordinate axis of a CIFTI 91k file, or its cortex only: patches read the
    cortex, and the medial-wall vertices, which CIFTI leaves out, read zero.

    Parameters
    ----------
    config :
        Tokenizer configuration.
    n_frames :
        Number of temporal frames.
    """

    patch_indices: torch.Tensor

    def __init__(self, config: TokenizerConfig, n_frames: int) -> None:
        super().__init__()
        self.config = config
        self.n_frames = n_frames

        if config.mesh_resolution not in DENSITY_TO_PATCH_VERTEX_SIZE:
            raise ValueError(
                f"mesh_resolution {config.mesh_resolution} is not supported. "
                f"Supported values: {list(DENSITY_TO_PATCH_VERTEX_SIZE.keys())}"
            )
        if (
            config.grid_resolution
            not in DENSITY_TO_PATCH_VERTEX_SIZE[config.mesh_resolution]
        ):
            valid_grids = list(
                DENSITY_TO_PATCH_VERTEX_SIZE[config.mesh_resolution].keys()
            )
            raise ValueError(
                f"grid_resolution {config.grid_resolution} is not compatible with "
                f"mesh_resolution {config.mesh_resolution}. "
                f"Valid: {valid_grids}"
            )

        self.n_patches_per_hemi, self.n_vertices = DENSITY_TO_PATCH_VERTEX_SIZE[
            config.mesh_resolution
        ][config.grid_resolution]

        if config.hemi == "both":
            self.n_patches_sampling_grid = self.n_patches_per_hemi * 2
        else:
            self.n_patches_sampling_grid = self.n_patches_per_hemi

        if config.mesh_resolution is Density.FSLR32K:
            self.n_vertices_per_hemi = FSLR32K_VERTICES
            # (2 * n_patches_per_hemi, n_vertices_per_patch) grayordinate indices
            indices = fslr_cifti_patches(config.grid_resolution).T
            n = self.n_patches_per_hemi
            indices = {"left": indices[:n], "right": indices[n:], "both": indices}[
                config.hemi
            ]
        else:
            self.n_vertices_per_hemi = _fsaverage_vertices(config.mesh_resolution)
            indices = surface_patches(config.mesh_resolution, config.grid_resolution).T
        self.register_buffer("patch_indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tokenize surface data into patches.

        Parameters
        ----------
        x :
            Input of shape ``(B, n_vertices_total, T)``, with both hemispheres of
            the fsaverage mesh (left first), or on fs_LR the ``CIFTI_91K_SIZE``
            grayordinates of a CIFTI 91k file or its ``CIFTI_91K_CORTEX_SIZE``
            cortical ones, whatever ``hemi`` selects.

        Returns
        -------
        torch.Tensor
            Patches of shape ``(B, T, n_patches, n_vertices_per_patch)``.
        """
        if self.config.mesh_resolution is Density.FSLR32K:
            indices = cifti_axis_indices(self.patch_indices, x.shape[1])
            # one zero after the last grayordinate, read by the medial wall
            x = nn.functional.pad(x, (0, 0, 0, 1))
            return x.transpose(1, 2)[..., indices]
        n_verts_hemi = self.n_vertices_per_hemi
        if x.shape[1] != 2 * n_verts_hemi:
            raise ValueError(
                f"Expected {2 * n_verts_hemi} vertices (both hemispheres of "
                f"fsaverage{self.config.mesh_resolution.value}), got {x.shape[1]}"
            )
        batch, _, n_times = x.shape
        x = x.permute(0, 2, 1).reshape(batch, n_times, 2, n_verts_hemi)
        hemis = {"left": [0], "right": [1], "both": [0, 1]}[self.config.hemi]
        # (B, T, n_hemis, n_patches_per_hemi, n_vertices_per_patch)
        patches = x[:, :, hemis][..., self.patch_indices]
        return patches.flatten(2, 3)


def _check_pool(config: "SiTConfig") -> None:
    if config.pool == "cls" and not config.use_cls_token:
        raise ValueError("pool='cls' requires use_cls_token=True")


class SiTConfig(BaseBrainModelConfig):
    """SiT (Surface vision Transformer) encoder configuration [1].

    Parameters
    ----------
    dim :
        Dimension of token embeddings.
    transformer_config :
        Configuration for the transformer encoder.
    tokenizer_config :
        Configuration for surface tokenization.
    pos_emb_config :
        Configuration for positional embeddings.
    pool :
        Pooling strategy (``'mean'``, ``'cls'``, or ``None``).
    emb_dropout :
        Dropout rate for embeddings.
    use_cls_token :
        Whether to prepend a learnable class token.
    in_time_agg :
        Temporal aggregation strategy before patch embedding.

        Space-only (sequence length = n_patches):
            ``in_channels`` — concatenate vertices and time into each token.
            ``in_mean`` — average across time dimension.

        Time-only (sequence length = n_frames):
            ``in_patch_mean`` — mean over vertices, one token per time point.

        Space-time (sequence length = n_patches × n_frames):
            ``in_concat`` — one token per (patch, frame) pair.

    patch_embed_activation :
        Optional activation after patch embedding projection.
    output_head_config :
        Configuration for output head(s).

    References
    ----------
    [1] Dahan, Simon, et al. "Surface Vision Transformers: Attention-Based
        Modelling applied to Cortical Analysis." MIDL 2022.
        See https://arxiv.org/abs/2203.16414
    """

    dim: int = 192
    transformer_config: TitanTransformer = TitanTransformer(
        heads=3, depth=12, pos_embed="none"
    )
    tokenizer_config: TokenizerConfig = TokenizerConfig()
    pos_emb_config: PositionalEmbeddingConfig = PositionalEmbeddingConfig()
    pool: tp.Literal["mean", "cls"] | None = None
    emb_dropout: float = 0.0
    use_cls_token: bool = False
    in_time_agg: tp.Literal[
        "in_channels",
        "in_mean",
        "in_concat",
        "in_patch_mean",
    ] = "in_channels"
    patch_embed_activation: tp.Literal["relu", "gelu", "elu", "prelu"] | None = None
    output_head_config: Mlp | dict[str, Mlp] | None = None

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        _check_pool(self)

    def build(
        self,
        n_temporal_samples: int = 3,
        mesh: str | None = None,
        n_spatial_locations: int | None = None,
    ) -> nn.Module:
        """Build a SiT from context-named parameters.

        The surface mesh resolution is a property of the *data*, read from
        ``mesh`` (e.g. ``"FS6"``) or else inferred from ``n_spatial_locations``:
        the both-hemisphere vertex count of an fsaverage mesh (e.g. 20484 for
        fsaverage5), or the 91282 grayordinates of a CIFTI 91k file or its 59412
        cortical ones (fs_LR 32k).
        It overrides the tokenizer config's default when present; the patch
        sampling ``grid_resolution`` stays a model hyperparameter, and must be a
        grid of that mesh, except that fs_LR data with an fsaverage grid use
        :data:`FSLR_DEFAULT_GRID`.
        ``n_temporal_samples`` (fMRI TRs) maps onto the model's ``n_frames``.
        """
        if mesh is None and n_spatial_locations is not None:
            density = _N_VERTICES_TO_DENSITY.get(n_spatial_locations)
            if density is None:
                raise ValueError(
                    f"{n_spatial_locations} input vertices match no fsaverage mesh "
                    f"nor CIFTI 91k axis; expected one of "
                    f"{sorted(_N_VERTICES_TO_DENSITY)}"
                )
            mesh = density.name
        config = self
        if mesh is not None:
            update = {"mesh_resolution": Density[mesh]}
            fslr_grids = DENSITY_TO_PATCH_VERTEX_SIZE[Density.FSLR32K]
            if (
                update["mesh_resolution"] is Density.FSLR32K
                and self.tokenizer_config.grid_resolution not in fslr_grids
            ):
                update["grid_resolution"] = FSLR_DEFAULT_GRID
            tokenizer_config = self.tokenizer_config.model_copy(update=update)
            config = self.model_copy(update={"tokenizer_config": tokenizer_config})
        return SiT(config, n_frames=n_temporal_samples)


class SiT(nn.Module):
    """SiT (Surface vision Transformer) encoder [1].

    Encodes surface-based fMRI data using patch-based tokenization and
    a transformer architecture.

    References
    ----------
    [1] Dahan, Simon, et al. "Surface Vision Transformers: Attention-Based
        Modelling applied to Cortical Analysis." MIDL 2022.
        See https://arxiv.org/abs/2203.16414
    """

    def __init__(self, config: SiTConfig, n_frames: int = 3):
        from einops.layers.torch import Rearrange, Reduce

        super().__init__()
        # configs made with model_copy(update=...) skip model_post_init
        _check_pool(config)
        self.config = config

        self.tokenizer = config.tokenizer_config.build(n_frames=n_frames)
        self.mesh_resolution = self.tokenizer.config.mesh_resolution
        self.n_frames = self.tokenizer.n_frames
        self.n_patches_sampling_grid = self.tokenizer.n_patches_sampling_grid
        self.n_vertices = self.tokenizer.n_vertices

        self.transformer = config.transformer_config.build(dim=config.dim)

        # Temporal aggregation + patch embedding; n_patches is the sequence length
        layers: list[nn.Module]
        n_grid = self.n_patches_sampling_grid
        if config.in_time_agg == "in_channels":
            # (B, T, N, V) -> (B, N, V*T)
            layers = [Rearrange("b t n v -> b n (v t)")]
            patch_dim, self.n_patches = n_frames * self.n_vertices, n_grid
        elif config.in_time_agg == "in_mean":
            # (B, T, N, V) -> (B, N, V)
            layers = [Reduce("b t n v -> b n v", "mean")]
            patch_dim, self.n_patches = self.n_vertices, n_grid
        elif config.in_time_agg == "in_concat":
            # (B, T, N, V) -> (B, N*T, V)
            layers = [Rearrange("b t n v -> b (n t) v")]
            patch_dim, self.n_patches = self.n_vertices, n_grid * n_frames
        elif config.in_time_agg == "in_patch_mean":
            # (B, T, N, V) -> (B, T, N) via mean over V
            layers = [Reduce("b t n v -> b t n", "mean")]
            patch_dim, self.n_patches = n_grid, n_frames

        layers.append(nn.Linear(patch_dim, config.dim))
        if config.patch_embed_activation is not None:
            layers.append(Mlp._get_activation_layer(config.patch_embed_activation)())

        self.to_patch_embedding = nn.Sequential(*layers)
        self.dropout = nn.Dropout(config.emb_dropout)
        self.num_prefix_tokens = int(config.use_cls_token)

        self.pos_embedding = config.pos_emb_config.build(
            n_patches=self.n_patches,
            embed_dim=config.dim,
            has_cls_token=config.use_cls_token,
        )

        self.cls_token = (
            nn.Parameter(torch.randn(1, 1, config.dim)) if config.use_cls_token else None
        )

        logger.info(
            "SiT: n_patches=%d  n_patches_grid=%d  cls=%s  agg=%s",
            self.n_patches,
            self.n_patches_sampling_grid,
            config.use_cls_token,
            config.in_time_agg,
        )

        # Output head(s)
        self.output_head: nn.Module | None = None
        if isinstance(config.output_head_config, dict):
            self.output_head = nn.ModuleDict(
                {
                    name: head_config.build(input_size=config.dim)
                    for name, head_config in config.output_head_config.items()
                }
            )
        elif config.output_head_config is not None:
            self.output_head = config.output_head_config.build(input_size=config.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        # (B, V_total, T) -> (B, T, N, V_patch) -> (B, N_seq, D)
        x = self.tokenizer(x)
        x = self.to_patch_embedding(x)

        if self.cls_token is not None:
            x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)

        x = self.pos_embedding.add(x, has_cls_token=self.config.use_cls_token)
        x = self.dropout(x)
        x = self.transformer(x)

        if self.config.pool == "cls":
            x = x[:, 0, :]
        elif self.config.pool == "mean":
            x = x.mean(dim=1)
        else:
            return x

        if isinstance(self.output_head, nn.ModuleDict):
            return {name: head(x) for name, head in self.output_head.items()}
        if self.output_head is not None:
            return self.output_head(x)
        return x
