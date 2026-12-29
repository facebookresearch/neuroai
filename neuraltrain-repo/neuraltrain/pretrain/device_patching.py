# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Patchifiers of fMRI surfaces (fsaverage, fs_LR) and of fNIRS source-detector pairs."""

import typing as tp
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import torch

import neuralset as ns

from . import patching
from .named import BATCH, NamedTensor

# fsaverage (mesh, grid) -> (patches per hemi, vertices per patch). Mirrors
# ssl_fmri's ``DENSITY_TO_PATCH_VERTEX_SIZE``. The grid is the coarse triangle
# sampling mesh; the mesh is the high-res surface the BOLD signal lives on.
_FSAVERAGE_PATCH_VERTEX: dict[tuple[str, str], tuple[int, int]] = {
    ("fsaverage6", "fsaverage1"): (80, 561),
    ("fsaverage6", "fsaverage2"): (320, 153),
    ("fsaverage6", "fsaverage3"): (1280, 45),
    ("fsaverage6", "fsaverage4"): (5120, 15),
    ("fsaverage6", "fsaverage5"): (20480, 6),
    ("fsaverage5", "fsaverage1"): (80, 153),
    ("fsaverage5", "fsaverage2"): (320, 45),
    ("fsaverage5", "fsaverage3"): (1280, 15),
    ("fsaverage5", "fsaverage4"): (5120, 6),
}
# Vertices per hemisphere, used to bake the right-hemi index offset into the
# merged both-hemi index table (mirrors ssl_fmri ``DENSITY_TO_VERTICES_PER_HEMI``).
_FSAVERAGE_VERTICES_PER_HEMI: dict[str, int] = {
    "fsaverage5": 10242,
    "fsaverage6": 40962,
}


def _merge_hemis(left: np.ndarray, vertices_per_hemi: int, hemi: str) -> torch.Tensor:
    """``(patches, vertices)`` table of the selected hemispheres from the left one."""
    left = left.astype(np.int64)
    if hemi == "both":
        merged = np.concatenate([left, left + vertices_per_hemi], axis=0)
    elif hemi == "right":
        merged = left + vertices_per_hemi
    else:
        merged = left
    return torch.from_numpy(merged).long()


@cache
def _load_fsaverage_patch_indices(
    csv_file: str, n_patches_per_hemi: int, vertices_per_hemi: int, hemi: str
) -> torch.Tensor:
    """Load and merge the per-hemi triangle-to-vertex index table (cached)."""
    df = pd.read_csv(csv_file)
    left = np.stack([df[str(j)].to_numpy() for j in range(n_patches_per_hemi)])
    return _merge_hemis(left, vertices_per_hemi, hemi)


@cache
def _computed_patch_indices(
    mesh: str, grid: str, vertices_per_hemi: int, hemi: str
) -> torch.Tensor:
    """The per-hemi table computed from MNE's icospheres as neuraltrain's SiT does,
    merged as the CSV one (cached)."""
    from neuraltrain.models.sit import Density, surface_patches

    mesh_density, grid_density = (
        Density[f"FS{name.removeprefix('fsaverage')}"] for name in (mesh, grid)
    )
    # (vertices per patch, patches) -> (patches, vertices per patch)
    left = surface_patches(mesh_density, grid_density).T
    return _merge_hemis(left, vertices_per_hemi, hemi)


@cache
def _midthickness_vertices(mesh: str) -> np.ndarray:
    """Vertices of the fsaverage ``mesh`` mid-thickness surface, left then right
    hemisphere, in meters: halfway between the pial and white surfaces, which
    :class:`~neuralset.extractors.neuro.SurfaceProjector` samples the BOLD between."""
    from nilearn import surface

    from neuralset.extractors.neuro import SurfaceProjector

    fsaverage = SurfaceProjector(mesh=mesh).get_mesh()
    hemis = [
        (
            surface.load_surf_mesh(fsaverage[f"pial_{hemi}"]).coordinates
            + surface.load_surf_mesh(fsaverage[f"white_{hemi}"]).coordinates
        )
        / 2
        for hemi in ("left", "right")
    ]
    return np.concatenate(hemis).astype(np.float64) / 1000.0


class FsaveragePatches(patching.Patchifier):
    """Fsaverage surface spatial patches from a coarse triangle sampling grid.

    ``triangles`` says where the vertices of each patch come from: ``"csv"`` reads
    the ``fs<mesh>_vertices_from_fs<grid>_triangles.csv`` table of ``csv_path`` (or
    ``csv_file``); ``"computed"`` computes them, with no file, from MNE's icospheres
    as neuraltrain's SiT does (:func:`neuraltrain.models.sit.surface_patches`). Both
    hold the same vertex sets, sorted; computed patches follow MNE's triangle
    order, which differs from the tables' on the fsaverage1 and fsaverage2 grids.

    Unless a ``position_extractor`` gives them positions, the patches sit at the centroids
    of their vertices on the mid-thickness surface: meters in the coordinates of the
    fsaverage surfaces (FreeSurfer's MNI305, within a few mm of MNI152), the frame of the
    iEEG contacts' MNI positions. A
    :class:`~neuraltrain.pretrain.pos_embedding.ChannelPositionEmbeddings` then gives a
    patch the code of an iEEG contact at the same place, whatever the patch order;
    embeddings of the patch index ignore them.
    """

    mesh: str = "fsaverage5"
    grid: str = "fsaverage2"
    hemi: tp.Literal["both", "left", "right"] = "both"
    csv_path: str | None = None
    csv_file: str | None = None
    triangles: tp.Literal["csv", "computed"] = "csv"

    _vertices: torch.Tensor | None = pydantic.PrivateAttr(default=None)

    def layout(self) -> str:
        return f"{self.mesh}/{self.grid}/{self.hemi}/{self.triangles}"

    @classmethod
    def _exclude_from_cls_uid(cls) -> list[str]:
        return ["csv_path", "csv_file"]

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.triangles == "computed":
            if self.csv_path is not None or self.csv_file is not None:
                raise ValueError(
                    "computed triangles read no table: drop csv_path and csv_file"
                )
            return
        # the csv is not in the uid, so only the table of (mesh, grid) is accepted
        if self.csv_file is not None and Path(self.csv_file).name != self._csv_name():
            raise ValueError(
                f"csv_file must be the {self._csv_name()} table of mesh={self.mesh!r} "
                f"and grid={self.grid!r}, got {self.csv_file!r}"
            )

    def default_positions(self, dim_size: int) -> torch.Tensor:
        """Mid-thickness positions, in meters, of the first ``dim_size`` vertices."""
        if self._vertices is None:
            self._vertices = torch.from_numpy(_midthickness_vertices(self.mesh)).float()
        if dim_size > len(self._vertices):
            raise ValueError(
                f"{self.mesh} has {len(self._vertices)} vertices (lh then rh), "
                f"got {dim_size} spatial locations"
            )
        return self._vertices[:dim_size]

    def _layout(self) -> tuple[int, int]:
        key = (self.mesh, self.grid)
        if key not in _FSAVERAGE_PATCH_VERTEX:
            raise ValueError(
                f"unsupported (mesh, grid) = {key}; supported: "
                f"{sorted(_FSAVERAGE_PATCH_VERTEX)}"
            )
        return _FSAVERAGE_PATCH_VERTEX[key]

    def _vertices_per_hemi(self) -> int:
        if self.hemi == "left":
            return 0
        if self.mesh not in _FSAVERAGE_VERTICES_PER_HEMI:
            raise ValueError(
                f"vertices-per-hemi unknown for mesh {self.mesh!r}; required to "
                f"offset the right hemisphere for hemi={self.hemi!r}"
            )
        return _FSAVERAGE_VERTICES_PER_HEMI[self.mesh]

    def _csv_name(self) -> str:
        mesh_n = self.mesh.removeprefix("fsaverage")
        grid_n = self.grid.removeprefix("fsaverage")
        return f"fs{mesh_n}_vertices_from_fs{grid_n}_triangles.csv"

    def _csv_file(self) -> str:
        if self.csv_file is not None:
            return self.csv_file
        if self.csv_path is None:
            raise ValueError(
                "FsaveragePatches needs triangles='computed', or csv_file or csv_path, "
                "the folder of the fs*_vertices_from_fs*_triangles.csv tables"
            )
        return str(Path(self.csv_path) / self._csv_name())

    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        del dim_size, positions, training
        n_patches_per_hemi, n_vertices = self._layout()
        if self.triangles == "computed":
            source = f"computed {self.mesh} patches of the {self.grid} grid"
            indices = _computed_patch_indices(
                self.mesh, self.grid, self._vertices_per_hemi(), self.hemi
            )
        else:
            source = self._csv_file()
            indices = _load_fsaverage_patch_indices(
                source,
                n_patches_per_hemi,
                self._vertices_per_hemi(),
                self.hemi,
            )
        expected_patches = n_patches_per_hemi * (2 if self.hemi == "both" else 1)
        if tuple(indices.shape) != (expected_patches, n_vertices):
            raise ValueError(
                f"{source} produced patch table {tuple(indices.shape)}, "
                f"expected ({expected_patches}, {n_vertices})"
            )
        return indices


#: HCP Pipelines' CIFTI 91k template (BSD-style): url, file, SHA-256, torch hub folder
_CIFTI_91K_TEMPLATE = (
    "https://raw.githubusercontent.com/Washington-University/HCPpipelines/"
    "6b33da5a22d302c8f1c236b84d3121f7844f798b/global/templates/91282_Greyordinates/",
    "91282_Greyordinates.dscalar.nii",
    "46a61fff09392e1f3216debaf6c859b4d024e3d7633be72cc9b71478e3de9552",
    "hcp",
)
#: the same for HCP-MMP1.0's areas of the grayordinates, from hcp-utils (MIT)
_CIFTI_91K_GLASSER = (
    "https://raw.githubusercontent.com/rmldj/hcp-utils/"
    "41a3f1567dd1fa95da09113acc0a62dad4516fb2/hcp_utils/data/",
    "mmp_1.0.npz",
    "b1e6545bbb6c992d4cddfbe16d1bd40e4e6ce741caa6c675a7de5e070c26f0d6",
    "hcp_utils",
)
_GLASSER_AREAS = 360
#: the left hemisphere's cortical grayordinates, the first ones of a CIFTI 91k file
_CIFTI_91K_LEFT_CORTEX_SIZE = 29696


def _pinned_file(url: str, name: str, sha256: str, folder: str) -> Path:
    """Local copy of ``url + name``, fetched once into torch hub's cache
    (``$TORCH_HOME/hub/<folder>``) and checked against its SHA-256."""
    path = Path(torch.hub.get_dir()) / folder / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.hub.download_url_to_file(
                url + name, str(path), hash_prefix=sha256, progress=False
            )
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"Could not fetch {name} into {path.parent}: fetch it from "
                f"{url} on a networked node"
            ) from exc
    return path


def _bisect(part: np.ndarray, voxels: np.ndarray, n_voxels: int) -> list[np.ndarray]:
    """``part`` (rows of ``voxels``) cut along its longest extent, into halves
    holding whole multiples of ``n_voxels``, until no part exceeds ``n_voxels``."""
    if len(part) <= n_voxels:
        return [part]
    xyz = voxels[part]
    axis = int(np.argmax(np.ptp(xyz, axis=0)))
    others = [a for a in range(3) if a != axis]
    order = part[np.lexsort((xyz[:, others[1]], xyz[:, others[0]], xyz[:, axis]))]
    n_parts = -(-len(part) // n_voxels)
    cut = len(part) * (n_parts // 2) // n_parts
    return _bisect(order[:cut], voxels, n_voxels) + _bisect(order[cut:], voxels, n_voxels)


@cache
def cifti_subcortex_patches(n_voxels: int) -> tuple[np.ndarray, np.ndarray]:
    """The subcortical grayordinates of a CIFTI 91k file, in compact patches.

    Each of the 19 subcortical structures of HCP's template (``_CIFTI_91K_TEMPLATE``:
    31,870 voxels of 2 mm in MNI152 space, after the cortex) is cut into the fewest
    patches of at most ``n_voxels``, by recursive halving along the longest extent;
    no patch mixes structures. Short patches point to the axis size for the rest,
    where :class:`FsLRPatches` appends a zero.

    Returns the ``(n_voxels, n_patches)`` grayordinate indices, oriented as
    :func:`neuraltrain.models.sit.fslr_cifti_patches`, and the ``(n_patches, 3)``
    centroids of the patches' voxels in MNI millimetres. Results are cached, so the
    arrays are read-only.
    """
    import nibabel
    from nibabel.affines import apply_affine

    from neuraltrain.models.sit import CIFTI_91K_CORTEX_SIZE, CIFTI_91K_SIZE

    template = nibabel.load(_pinned_file(*_CIFTI_91K_TEMPLATE))
    brain_models = template.header.get_axis(1)  # type: ignore[attr-defined]
    patches: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    for _, rows, _ in brain_models.iter_structures():
        if rows.start < CIFTI_91K_CORTEX_SIZE:
            continue
        voxels = brain_models.voxel[rows]
        mm = apply_affine(brain_models.affine, voxels)
        for part in _bisect(np.arange(len(voxels)), voxels, n_voxels):
            padding = (0, n_voxels - len(part))
            patches.append(
                np.pad(rows.start + part, padding, constant_values=CIFTI_91K_SIZE)
            )
            centroids.append(mm[part].mean(axis=0))
    table = np.stack(patches, axis=1)
    read = np.sort(table[table != CIFTI_91K_SIZE])
    if not np.array_equal(read, np.arange(CIFTI_91K_CORTEX_SIZE, CIFTI_91K_SIZE)):
        raise ValueError(
            f"{_CIFTI_91K_TEMPLATE[1]} does not hold the subcortex of a CIFTI 91k file"
        )
    out = table, np.stack(centroids)
    for array in out:
        array.flags.writeable = False
    return out


def _cortex_midthickness() -> np.ndarray:
    """``(59412, 3)`` positions of the cortical grayordinates of a CIFTI 91k file on
    HCP's fs_LR 32k mid-thickness surface, in MNI millimetres."""
    from nibabel.gifti import GiftiImage

    from neuraltrain.models.sit import fslr_file

    positions = []
    for hemi in "LR":
        label = fslr_file(
            f"tpl-fsLR_hemi-{hemi}_den-32k_desc-nomedialwall_dparc.label.gii"
        )
        cortex = np.asarray(GiftiImage.from_filename(label).agg_data()) > 0
        surface = GiftiImage.from_filename(
            fslr_file(f"tpl-fsLR_den-32k_hemi-{hemi}_midthickness.surf.gii")
        )
        vertices = np.asarray(surface.agg_data("NIFTI_INTENT_POINTSET"), np.float64)
        positions.append(vertices[cortex])
    return np.concatenate(positions)


@cache
def cifti_glasser_patches(
    max_vertices: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """HCP-MMP1.0's 360 cortical areas as patches of CIFTI 91k grayordinates.

    The 180 areas of the left hemisphere, then the 180 of the right, in the atlas's
    order (``_CIFTI_91K_GLASSER``), each area's grayordinates sorted by distance from
    its centroid on HCP's fs_LR 32k mid-thickness surface: one patch per area, as wide
    as the largest (839), or, with ``max_vertices``, areas cut into the fewest compact
    patches of at most ``max_vertices`` (halving along the longest extent). Short
    patches point to the axis size for the rest, where :class:`FsLRPatches` appends a
    zero.

    Returns the ``(n_vertices_per_patch, n_patches)`` grayordinate indices, oriented
    as :func:`neuraltrain.models.sit.fslr_cifti_patches`, and the ``(n_patches, 3)``
    centroids of the patches' vertices on the mid-thickness surface, in MNI
    millimetres. Results are cached, so the arrays are read-only.
    """
    from neuraltrain.models.sit import CIFTI_91K_CORTEX_SIZE, CIFTI_91K_SIZE

    path = _pinned_file(*_CIFTI_91K_GLASSER)
    areas = np.load(path)["map_all"][:CIFTI_91K_CORTEX_SIZE]
    if not np.array_equal(np.unique(areas), np.arange(1, _GLASSER_AREAS + 1)):
        raise ValueError(f"{path} does not label the cortex with {_GLASSER_AREAS} areas")
    positions = _cortex_midthickness()
    groups: list[np.ndarray] = []
    for area in range(1, _GLASSER_AREAS + 1):
        rows = np.flatnonzero(areas == area)
        whole = np.arange(len(rows))
        parts = (
            [whole]
            if max_vertices is None
            else _bisect(whole, positions[rows], max_vertices)
        )
        for part in parts:
            members = rows[part]
            offsets = positions[members] - positions[members].mean(axis=0)
            distances = np.linalg.norm(offsets, axis=1)
            groups.append(members[np.argsort(distances, kind="stable")])
    width = max(len(members) for members in groups)
    table: np.ndarray = np.full((width, len(groups)), CIFTI_91K_SIZE, dtype=np.int64)
    for column, members in enumerate(groups):
        table[: len(members), column] = members
    out = table, np.stack([positions[g].mean(axis=0) for g in groups])
    for array in out:
        array.flags.writeable = False
    return out


_FSLR_HEMI_ROWS = {"left": slice(0, 1), "right": slice(1, 2), "both": slice(0, 2)}


@cache
def _glasser_hemi(hemi: str, max_vertices: int | None) -> torch.Tensor:
    """Which Glasser patches (:func:`cifti_glasser_patches`) lie in the selected
    hemispheres."""
    left = torch.from_numpy(
        cifti_glasser_patches(max_vertices)[0][0] < _CIFTI_91K_LEFT_CORTEX_SIZE
    )
    return {"left": left, "right": ~left, "both": torch.ones_like(left)}[hemi]


@cache
def _fslr_patch_indices(
    grid: str, hemi: str, n_grayordinates: int, max_vertices: int | None = None
) -> torch.Tensor:
    """``(patches, vertices)`` indices of the fs_LR ``grid`` patches of the selected
    hemispheres, left first, into an axis of ``n_grayordinates``: a CIFTI 91k file
    or its cortex (cached)."""
    from neuraltrain.models.sit import Density, cifti_axis_indices, fslr_cifti_patches

    if grid == "glasser":
        table = torch.from_numpy(np.array(cifti_glasser_patches(max_vertices)[0].T))
        table = cifti_axis_indices(table, n_grayordinates)
        return table[_glasser_hemi(hemi, max_vertices)].long()
    # (2 * patches, vertices), left first
    table = torch.from_numpy(np.array(fslr_cifti_patches(Density(grid)).T))
    table = cifti_axis_indices(table, n_grayordinates)
    halves = table.reshape(2, -1, table.shape[1])
    return halves[_FSLR_HEMI_ROWS[hemi]].flatten(0, 1).long()


@cache
def _fslr_centroids(
    grid: str, hemi: str, max_vertices: int | None = None
) -> torch.Tensor:
    """``(patches, 3)`` centroids of the fs_LR ``grid`` patches of the selected
    hemispheres on HCP's fs_LR 32k mid-thickness surface, in meters (cached)."""
    from nibabel.gifti import GiftiImage

    from neuraltrain.models.sit import Density, fslr_file, surface_patches

    if grid == "glasser":
        centroids = cifti_glasser_patches(max_vertices)[1] / 1000.0
        return torch.from_numpy(centroids).float()[_glasser_hemi(hemi, max_vertices)]
    # the right sphere mirrors the left one vertex for vertex: one table for both
    table = surface_patches(Density.FSLR32K, Density(grid)).T
    hemis = []
    for name in ("L", "R")[_FSLR_HEMI_ROWS[hemi]]:
        surface = GiftiImage.from_filename(
            fslr_file(f"tpl-fsLR_den-32k_hemi-{name}_midthickness.surf.gii")
        )
        vertices = np.asarray(surface.agg_data("NIFTI_INTENT_POINTSET"), dtype=np.float64)
        hemis.append(vertices[table].mean(axis=1) / 1000.0)
    return torch.from_numpy(np.concatenate(hemis)).float()


@cache
def _fslr_subcortex(width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(patches, width)`` CIFTI 91k indices of the subcortical patches of at most
    ``width`` voxels, and their ``(patches, 3)`` voxel centroids in meters (cached)."""
    indices, centroids = cifti_subcortex_patches(width)
    return (
        torch.from_numpy(np.array(indices.T)).long(),
        torch.from_numpy(centroids / 1000.0).float(),
    )


# not private attributes: missing on patchifiers pickled before them
_INDICES_ON_DEVICE: dict[tuple[tp.Any, ...], torch.Tensor] = {}
_CENTROIDS_ON_DEVICE: dict[tuple[tp.Any, ...], torch.Tensor] = {}


class FsLRPatches(patching.Patchifier):
    """fs_LR 32k surface patches of the grayordinates of a CIFTI 91k file.

    fs_LR 32k is an icosahedron whose edges are split into 57 = 3 x 19 segments;
    ``grid`` cuts it into the triangles of its edges split into 1 (``"fsLR_f1"``:
    the 20 faces, of 1,711 vertices), 3 (``"fsLR_f3"``, the default: 180 patches per
    hemisphere of 210 vertices) or 19 (``"fsLR_f19"``: 7,220 of 10),
    computed from the mesh as neuraltrain's SiT does
    (:func:`neuraltrain.models.sit.surface_patches`). As in
    :class:`FsaveragePatches`, vertices on a shared edge belong to every adjacent
    patch. ``"glasser"`` makes HCP-MMP1.0's 360 cortical areas the patches instead
    (:func:`cifti_glasser_patches`): one per area, of 31 to
    839 vertices, or, with ``max_vertices``, areas cut into compact patches of at most
    ``max_vertices``; patches shorter than the widest read zeros for the rest.

    The patchified axis holds the 91,282 grayordinates of a CIFTI 91k file (e.g.
    fMRIPrep's and HCP's ``space-fsLR_den-91k`` BOLD), or only its 59,412 cortical
    ones, which come first (e.g. neuralset's
    ``CiftiProjector(selected_rois={"cortex"})``): patches read the cortex, left
    hemisphere first; the medial-wall vertices, which CIFTI leaves out, read zero,
    and the subcortical grayordinates are never read.
    The patches sit at the centroids of their vertices on HCP's fs_LR 32k
    mid-thickness surface, in meters in MNI152 coordinates, within a few mm of the
    frame of :class:`FsaveragePatches`' positions.

    ``subcortex`` also reads the 31,870 subcortical grayordinates of a whole CIFTI
    91k axis, in patches as wide as the cortical ones placed after them
    (:func:`cifti_subcortex_patches`: 161 patches at
    ``"fsLR_f3"``), at the centroids of their voxels. The rows must follow HCP's
    voxel order, e.g. neuralset's
    ``CiftiProjector(selected_rois={"cortex", "subcortical"}, standard_order=True)``.
    A subcortical patch that reads only zeros in an example (runs without
    subcortex, such as fsaverage data resampled to fs_LR, or a cortex-only axis)
    is missing: its position is ``ChannelPositions.INVALID_VALUE``, so it is never
    sampled nor a valid token.
    """

    grid: tp.Literal["fsLR_f1", "fsLR_f3", "fsLR_f19", "glasser"] = "fsLR_f3"
    hemi: tp.Literal["both", "left", "right"] = "both"
    subcortex: bool = False
    max_vertices: int | None = pydantic.Field(default=None, gt=0)

    def layout(self) -> str:
        subcortex = "+subcortex" if self.subcortex else ""
        return f"fsLR32k/{self.grid}{self.max_vertices or ''}/{self.hemi}{subcortex}"

    def model_post_init(self, __context: tp.Any) -> None:
        super().model_post_init(__context)
        if self.position_extractor is not None:
            raise ValueError(
                "FsLRPatches places its patches itself: drop position_extractor"
            )
        if self.subcortex and self.hemi != "both":
            raise ValueError(
                f"subcortex reads the structures of both hemispheres, got hemi={self.hemi!r}"
            )
        if self.max_vertices is not None and self.grid != "glasser":
            raise ValueError(
                f"max_vertices cuts Glasser areas: it needs grid='glasser', got {self.grid!r}"
            )

    # getattr: configs pickled before the fields
    def _reads_subcortex(self) -> bool:
        return getattr(self, "subcortex", False)

    def _cortex(self, n_grayordinates: int) -> torch.Tensor:
        max_vertices = getattr(self, "max_vertices", None)
        return _fslr_patch_indices(self.grid, self.hemi, n_grayordinates, max_vertices)

    def _cortex_centroids(self) -> torch.Tensor:
        max_vertices = getattr(self, "max_vertices", None)
        return _fslr_centroids(self.grid, self.hemi, max_vertices)

    def _table_key(self) -> tuple[str, str, int | None, bool]:
        max_vertices = getattr(self, "max_vertices", None)
        return self.grid, self.hemi, max_vertices, self._reads_subcortex()

    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        del positions, training
        from neuraltrain.models.sit import CIFTI_91K_CORTEX_SIZE, CIFTI_91K_SIZE

        # select_patches appends the zero that the medial wall reads
        if dim_size - 1 in (CIFTI_91K_SIZE, CIFTI_91K_CORTEX_SIZE):
            dim_size -= 1
        cortex = self._cortex(dim_size)
        if not self._reads_subcortex():
            return cortex
        subcortex = _fslr_subcortex(cortex.shape[1])[0]
        if dim_size == CIFTI_91K_CORTEX_SIZE:
            subcortex = torch.full_like(subcortex, dim_size)  # the appended zero
        return torch.cat([cortex, subcortex])

    @torch.compiler.disable  # type: ignore[misc]
    def _validated_patch_indices(
        self,
        data: NamedTensor,
        positions: torch.Tensor | None,
        training: bool,
    ) -> torch.Tensor:
        key = (*self._table_key(), data.tensor.device, int(data.tensor.shape[-1]))
        if key not in _INDICES_ON_DEVICE:
            _INDICES_ON_DEVICE[key] = super()._validated_patch_indices(
                data, positions, training
            )
        return _INDICES_ON_DEVICE[key]

    def valid_patches(
        self, data: NamedTensor, indices: torch.Tensor
    ) -> torch.Tensor | None:
        if not self._reads_subcortex():
            return None
        rows = data.tensor.flatten(1, -2).ne(0).any(dim=1)  # (batch, dim_size)
        valid = self._group_members(rows, indices).any(dim=-1)
        valid[:, : len(self._cortex_centroids())] = True  # the cortex
        return valid

    def select_patches(
        self,
        data: NamedTensor,
        dim_name: str,
        training: bool = False,
        subsample: bool = False,
        rows: torch.Tensor | None = None,
    ) -> NamedTensor:
        # one zero after the last grayordinate, read by the medial wall
        pad = [0, 0] * (data.tensor.ndim - 1 - data.axis(dim_name)) + [0, 1]
        padded = data.like(torch.nn.functional.pad(data.tensor, pad))
        out = super().select_patches(padded, dim_name, training, subsample, rows)
        # centroids over all the patches' vertices, medial wall included: the CIFTI
        # axis has no row for it, so no default_positions
        rows = out.dim_indices.get(dim_name)
        positions = self._batch_centroids(out.size(BATCH), out.tensor.device, rows)
        if self._reads_subcortex():
            others = [dim for dim in out.dims if dim not in (BATCH, dim_name)]
            patches = out.align_to(BATCH, dim_name, *others).tensor.flatten(2)
            if rows is None:
                rows = torch.arange(patches.shape[1], device=patches.device)
            subcortical = rows >= len(self._cortex_centroids())
            missing = subcortical & ~patches.ne(0).any(dim=-1)
            positions = positions.masked_fill(
                missing[..., None], ns.extractors.ChannelPositions.INVALID_VALUE
            )
        return out.like(
            out.tensor, dim_positions={**out.dim_positions, dim_name: positions}
        )

    def patch_centroids(self) -> torch.Tensor:
        """``(patches, 3)`` centroids of the patches' mid-thickness vertices (and
        subcortical voxels), in meters."""
        from neuraltrain.models.sit import CIFTI_91K_SIZE

        cortex = self._cortex_centroids()
        if not self._reads_subcortex():
            return cortex
        width = self._cortex(CIFTI_91K_SIZE).shape[1]
        return torch.cat([cortex, _fslr_subcortex(width)[1]])

    @torch.compiler.disable  # type: ignore[misc]
    def _batch_centroids(
        self, batch: int, device: torch.device, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Centroids of every patch, or of each example's sampled ``rows``."""
        key = (*self._table_key(), device)
        if key not in _CENTROIDS_ON_DEVICE:
            _CENTROIDS_ON_DEVICE[key] = self.patch_centroids().to(device)
        centroids = _CENTROIDS_ON_DEVICE[key]
        if rows is None:
            return centroids.expand(batch, -1, -1)
        return centroids[rows.to(device)]


class SourceDetectorPairs(patching.Patchifier):
    """Spatial patches of fNIRS source-detector pairs, each with both its hemoglobin
    channels: one pair per patch (``pairs_per_patch=1``), or groups of nearby pairs.

    Channels ``2i`` and ``2i + 1`` must be the HbO and HbR channels of pair ``i``,
    which share its position, as :class:`~neuralset.extractors.PairedFnirsExtractor`
    lays them out (under either ``channel_order``); pairs whose channels disagree on
    their position raise. A patch holds both, so a token reads the two chromophores of a
    location, as a fMRI patch reads its voxels, and needs no chromophore embedding.

    With ``pairs_per_patch > 1``, each recording's valid pairs are grouped as
    :class:`~neuraltrain.pretrain.patching.NonOverlappingSpatial` groups channels:
    farthest-point anchors spread over the montage, each taking its nearest
    still-unassigned pairs, a patch holding the anchor's channels then those of
    its neighbors by distance; the remainder pairs are dropped. The grouping
    depends on the recording's positions only (their first three columns, xyz, when
    they carry more, as ``IeegChannelFeatures`` rows), and recordings with fewer patches
    than the widest of the batch get padding patches, of invalid positions.
    """

    pairs_per_patch: int = pydantic.Field(default=1, ge=1)

    # (pairs_per_patch, channels, coordinate bytes) -> (patches, members) CPU indices
    _group_cache: dict[tuple[int, int, bytes], torch.Tensor] = pydantic.PrivateAttr(
        default_factory=dict
    )

    def layout(self) -> str:
        return f"{self.pairs_per_patch}-pair"

    @property
    def members(self) -> int:
        """Channels per patch: both hemoglobin channels of each pair."""
        return 2 * self.pairs_per_patch

    def patch_shape(self, dim_size: int) -> tuple[int, int]:
        """The most patches a recording of ``dim_size`` channels gives, and their width."""
        return dim_size // self.members, self.members

    @torch.compiler.disable  # type: ignore[misc]
    def patch_indices(
        self,
        dim_size: int,
        positions: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """``(patches, members)`` indices of every pair for single pairs, else
        batched ``(batch, patches, members)`` ones of each example's groups."""
        if positions is None:
            raise ValueError("SourceDetectorPairs requires channel positions")
        if positions.ndim != 3 or positions.shape[1] != dim_size:
            raise ValueError(
                f"positions must be (batch, {dim_size}, coordinates), got "
                f"{tuple(positions.shape)}"
            )
        if dim_size % 2:
            raise ValueError(
                f"{dim_size} channels: fNIRS hemoglobin channels come in (HbO, HbR) pairs"
            )
        invalid = (positions == ns.extractors.ChannelPositions.INVALID_VALUE).all(-1)
        valid_pairs = ~(invalid[:, 0::2] | invalid[:, 1::2])
        mismatch = (positions[:, 0::2] - positions[:, 1::2]).abs().amax(-1) > 1e-6
        message = (
            "consecutive channels 2i and 2i + 1 must be the HbO and HbR channels "
            "of one source-detector pair, at one position"
        )
        if positions.is_cuda:  # bool() would sync every step
            torch._assert_async(~(mismatch & valid_pairs).any(), message)
        elif bool((mismatch & valid_pairs).any()):
            raise ValueError(message)
        if self.pairs_per_patch == 1:
            return torch.arange(dim_size, device=positions.device).reshape(-1, 2)
        return self._batch_groups(dim_size, positions, valid_pairs)

    def _batch_groups(
        self, dim_size: int, positions: torch.Tensor, valid_pairs: torch.Tensor
    ) -> torch.Tensor:
        """``(batch, patches, members)`` channel indices of each example's groups of
        pairs, padded to the batch's widest with the channels of an invalid pair."""
        cpu_positions = positions.detach().float().cpu().contiguous()
        groups = []
        for index in range(positions.shape[0]):
            key = (
                self.pairs_per_patch,
                dim_size,
                cpu_positions[index].numpy().tobytes(),
            )
            if key not in self._group_cache:
                self._group_cache[key] = self._group_pairs(
                    cpu_positions[index, 0::2, :3], valid_pairs[index].cpu()
                )
            groups.append(self._group_cache[key])
        n_patches = max(1, max(len(group) for group in groups))
        out = []
        for group, pair_ok in zip(groups, valid_pairs.cpu()):
            missing = n_patches - len(group)
            if missing:
                # the channels of an invalid pair slot: an invalid patch
                if bool(pair_ok.all()):
                    raise ValueError(
                        f"a recording of {len(pair_ok)} pairs, fewer than "
                        f"pairs_per_patch={self.pairs_per_patch}"
                    )
                slot = int(torch.where(~pair_ok)[0][0])
                pad = torch.arange(2 * slot, 2 * slot + 2).repeat(self.pairs_per_patch)
                group = torch.cat([group, pad.expand(missing, -1)])
            out.append(group)
        return torch.stack(out).to(positions.device)

    def _group_pairs(
        self, coordinates: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """``(patches, members)`` channel indices of one recording's valid pairs."""
        pairs = torch.where(valid)[0]
        n_patches = len(pairs) // self.pairs_per_patch
        if n_patches == 0:
            return torch.empty(0, self.members, dtype=torch.long)
        anchors, distances = patching._geometry_spread_anchors(
            coordinates[pairs], n_patches
        )
        assigned = torch.zeros(len(pairs), dtype=torch.bool)
        assigned[anchors] = True
        rows = []
        for anchor in anchors:
            # stable sort: ties keep the pair order
            nearest = distances[anchor].masked_fill(assigned, float("inf"))
            nearest = nearest.sort(stable=True).indices[: self.pairs_per_patch - 1]
            assigned[nearest] = True
            members = pairs[torch.cat([anchor[None], nearest])]
            rows.append(torch.stack([2 * members, 2 * members + 1], dim=-1).flatten())
        return torch.stack(rows)
