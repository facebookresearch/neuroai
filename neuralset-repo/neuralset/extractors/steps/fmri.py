# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import itertools
import tarfile
import typing as tp

import nibabel
import numpy as np
import pydantic
import scipy.sparse
import scipy.spatial

from neuralset import base, utils
from neuralset.events import etypes
from neuralset.extractors import neuro, steps

from .base import find_steps


class FmriRead(base.Step):
    """Read the recording of an fMRI event: volumetric ``[x, y, z, time]``, within the
    event's brain mask if it has one, or surface ``[n_vertices, time]``.

    Parameters
    ----------
    fwhm : float | None
        Width of the Gaussian smoothing kernel in mm (``nilearn.image.smooth_img``);
        volumetric data only.
    """

    fwhm: float | None = None

    def item_uid(self, event: etypes.Fmri) -> str:
        return event._splittable_event_uid()

    def _run(self, event: etypes.Fmri) -> neuro.FmriTimedArray:
        image = event.read()
        volumetric = len(image.shape) == 4
        if volumetric and event.mask_filepath is not None:
            image = utils.get_masked_bold_image(image, event.read_mask())
        if self.fwhm is not None:
            if not volumetric:
                raise ValueError(
                    f"fwhm={self.fwhm} requires volumetric 4-D fMRI, "
                    f"got shape={image.shape}"
                )
            from nilearn.image import smooth_img

            image = smooth_img(image, self.fwhm)
        header: dict[str, tp.Any] = {"preproc": event.preproc, "space": event.space}
        if volumetric:  # surface affine is identity, i.e. no geometry to restore
            header["affine"] = np.asarray(image.affine, dtype=np.float64)
        return neuro.FmriTimedArray(
            data=image.get_fdata(dtype=np.float32),
            frequency=event.frequency,
            start=base._UNSET_START,
            duration=event.duration,
            header=header,
        )


def _projected(
    value: neuro.FmriTimedArray, data: np.ndarray, **updates: tp.Any
) -> neuro.FmriTimedArray:
    header = dict(value.header) | updates
    header.pop("affine", None)  # absent already for surface input
    return value.copy(data=np.asarray(data, dtype=np.float32), header=header)


def _non_infra_fields(step: base.Step) -> dict[str, tp.Any]:
    # adapter until projectors are Step-native
    return {name: value for name, value in step if name != "infra"}


class FmriSurface(base.Step):
    """Project a volume, or finer fsaverage data, onto an fsaverage mesh:
    ``[n_vertices, time]``, both hemispheres.

    Fields: those of :class:`~neuralset.extractors.neuro.SurfaceProjector`.
    """

    mesh: str
    radius: float = 3.0
    interpolation: tp.Literal["linear", "nearest"] = "linear"
    kind: tp.Literal["auto", "line", "ball"] = "auto"
    n_samples: int | None = None
    mask_img: tp.Any | None = None
    depth: list[float] | None = None
    spatial_downsampling: tp.Literal["decimate", "mean"] = "decimate"
    _projector: neuro.SurfaceProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._projector = neuro.SurfaceProjector(**_non_infra_fields(self))

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        rec = value.to_native() if value.data.ndim == 4 else np.asarray(value.data)
        return _projected(value, self._projector.apply(rec), space=self.mesh)


class FmriFsaverageSmooth(base.Step):
    """Smooth fsaverage surface data by repeated neighbor averaging.

    Parameters
    ----------
    support_radius_mm : float
        Target smoothing radius in mm, rounded to the nearest whole number of
        neighbor-averaging steps (at least one, ties to fewer), each step counting
        as the mean distance between neighboring midthickness vertices.
    """

    support_radius_mm: pydantic.PositiveFloat
    _operator_data: dict[tuple[str, str], tuple[tp.Any, float]] = pydantic.PrivateAttr(
        default_factory=dict
    )

    def _operator(self, mesh: str, hemi: str) -> tuple[tp.Any, float]:
        key = (mesh, hemi)
        if key not in self._operator_data:
            import nilearn.datasets
            import nilearn.surface
            import scipy.sparse

            fsaverage = nilearn.datasets.fetch_surf_fsaverage(mesh)
            white = nilearn.surface.load_surf_mesh(fsaverage[f"white_{hemi}"])
            pial = nilearn.surface.load_surf_mesh(fsaverage[f"pial_{hemi}"])
            faces = np.asarray(white.faces)
            edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            edges.sort(axis=1)
            edges = np.unique(edges, axis=0)
            midthickness = (
                np.asarray(white.coordinates) + np.asarray(pial.coordinates)
            ) / 2
            mean_edge_mm = float(
                np.linalg.norm(
                    midthickness[edges[:, 0]] - midthickness[edges[:, 1]], axis=1
                ).mean()
            )
            rows, columns = np.concatenate([edges, edges[:, ::-1]]).T
            n_vertices = len(white.coordinates)
            operator = scipy.sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, columns)),
                shape=(n_vertices, n_vertices),
            )
            operator += scipy.sparse.eye(n_vertices, dtype=np.float32, format="csr")
            sizes = np.asarray(operator.sum(axis=1)).ravel()
            operator = (scipy.sparse.diags(1 / sizes) @ operator).tocsr()
            self._operator_data[key] = operator, mean_edge_mm
        return self._operator_data[key]

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        mesh = value.header.get("space")
        if mesh == "fsaverage":  # fMRIPrep's and nilearn's name for fsaverage7
            mesh = "fsaverage7"
        if mesh not in neuro.FSAVERAGE_SIZES:
            raise ValueError(
                f"surface smoothing requires an fsaverage space, got {mesh!r}; "
                f"expected one of {list(neuro.FSAVERAGE_SIZES)}"
            )
        data = np.asarray(value.data)
        n_vertices = neuro.FSAVERAGE_SIZES[mesh]
        if data.ndim != 2 or data.shape[0] != 2 * n_vertices:
            raise ValueError(
                f"surface smoothing in {mesh!r} expects shape "
                f"({2 * n_vertices}, time), got {data.shape}"
            )

        operator_data = [self._operator(mesh, hemi) for hemi in ("left", "right")]
        mean_edge_mm = float(np.mean([edge_mm for _, edge_mm in operator_data]))
        lower = max(1, int(np.floor(self.support_radius_mm / mean_edge_mm)))
        iterations = min(
            (lower, lower + 1),
            key=lambda candidate: (
                abs(candidate * mean_edge_mm - self.support_radius_mm),
                candidate,
            ),
        )

        hemis = []
        for hemi_data, (operator, _) in zip(
            np.split(data, 2), operator_data, strict=True
        ):
            for _ in range(iterations):
                hemi_data = operator @ hemi_data
            hemis.append(np.asarray(hemi_data, dtype=np.float32))
        return value.copy(data=np.concatenate(hemis))


class FmriMask(base.Step):
    """Keep the voxels of a template mask: ``[x, y, z, time]`` to
    ``[n_voxels, time]``; :class:`FmriUnmask` rebuilds the volume.

    Fields: those of :class:`~neuralset.extractors.neuro.MaskProjector`.
    """

    mask: tp.Literal[
        "mni152_brain", "mni152_gm", "mni152_wm", "subcortical", "MNI152NLin6Asym"
    ] = "mni152_gm"
    resolution: tp.Literal[1, 2] = 2
    _projector: neuro.MaskProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._projector = neuro.MaskProjector(**_non_infra_fields(self))

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        data = self._projector.apply(value.to_native())
        return _projected(value, data, mask=self.mask, resolution=self.resolution)


class FmriAtlas(base.Step):
    """Project a volume to the parcels of an atlas: ``[x, y, z, time]`` to
    ``[n_parcels, time]``.

    Fields: those of :class:`~neuralset.extractors.neuro.AtlasProjector`.
    """

    atlas: str
    atlas_kwargs: dict[str, tp.Any] | None = None
    resampling_target: tp.Literal["data", "labels"] = "data"
    keep_all_labels: bool = False
    _projector: neuro.AtlasProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._projector = neuro.AtlasProjector(**_non_infra_fields(self))

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        return _projected(value, self._projector.apply(value.to_native()))


class FmriGlasser(base.Step):
    """Select the HCP grayordinates or fsaverage vertices of Glasser ROIs, from
    ``[n_nodes, time]`` data.

    Fields: those of :class:`~neuralset.extractors.neuro.GlasserProjector`.
    """

    selected_rois: set[str]
    mode: tp.Literal["drop", "zero", "mean"] = "drop"
    subset_size: int | None = None
    subset_seed: int = 0
    _projector: neuro.GlasserProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._projector = neuro.GlasserProjector(**_non_infra_fields(self))

    def _run(self, value: base.TimedArray) -> base.TimedArray:
        data = self._projector.apply_after_cache(np.asarray(value.data))
        return value.copy(data=data)


class FmriCifti(base.Step):
    """Select CIFTI grayordinates by Glasser ROI or CIFTI structure, from
    ``[n_nodes, time]`` data.

    Fields: those of :class:`~neuralset.extractors.neuro.CiftiProjector`, except
    ``standard_order`` (unsupported).
    """

    selected_rois: set[str]
    mode: tp.Literal["drop", "zero", "mean"] = "drop"
    subset_size: int | None = None
    subset_seed: int = 0
    standard_order: bool = False
    _projector: neuro.CiftiProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        if self.standard_order:
            raise NotImplementedError(
                "standard_order needs each file's brain models: FmriExtractor applies "
                "it before caching, while FmriCifti selects rows of cached data"
            )
        self._projector = neuro.CiftiProjector(**_non_infra_fields(self))

    def _run(self, value: base.TimedArray) -> base.TimedArray:
        data = self._projector.apply_after_cache(np.asarray(value.data))
        return value.copy(data=data)


class FmriCiftiParcelAverage(base.Step):
    """Average HCP 91k CIFTI grayordinates within the parcels of a dlabel atlas:
    ``[n_parcels, time]``.

    Fields: those of :class:`~neuralset.extractors.neuro.CiftiParcelAverageProjector`.
    """

    atlas: str
    _projector: neuro.CiftiParcelAverageProjector = pydantic.PrivateAttr()

    def model_post_init(self, context: tp.Any) -> None:
        super().model_post_init(context)
        self._projector = neuro.CiftiParcelAverageProjector(**_non_infra_fields(self))

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        return _projected(value, self._projector.project(value.data))


class FmriClean(base.Step):
    """Clean each feature along time with ``nilearn.signal.clean``.

    Parameters
    ----------
    cleaning : FmriCleaner | None
        Detrending, standardization, filtering and confounds, see
        :class:`~neuralset.extractors.neuro.FmriCleaner`; ``None`` passes the data
        through.
    """

    cleaning: neuro.FmriCleaner | None = neuro.FmriCleaner()

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        if self.cleaning is None:
            return value
        data = self.cleaning.clean(np.asarray(value.data), t_r=1 / value.frequency)
        return value.copy(data=data)


class FmriResample(base.Step):
    """Resample along time, by linear interpolation at the new sample times.

    Parameters
    ----------
    frequency : "native" | float
        Target frequency in Hz; ``"native"`` keeps the recording's.
    antialias : bool
        Before downsampling, ``scipy.signal.decimate``'s zero-phase Chebyshev I
        low-pass (order 8, 0.05 dB, cut-off at 0.8 of the new Nyquist frequency).
    """

    frequency: tp.Literal["native"] | pydantic.PositiveFloat = "native"
    antialias: bool = False

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        data = np.asarray(value.data)
        frequency: float = value.frequency
        if self.frequency not in ("native", value.frequency):
            target = float(self.frequency)
            if self.antialias and target < frequency:
                data = neuro.FmriExtractor._antialias(data, 0.8 * target / frequency)
            data, _ = neuro.FmriExtractor._resample_trs(
                data,
                orig_tr=1 / value.frequency,
                new_tr=1 / target,
            )
            frequency = target
        return value.copy(
            data=data.astype(np.float32),
            frequency=frequency,
            start=base._UNSET_START,
        )


class FrameStandardize(base.Step):
    """Z-scores each time point over the features (e.g. a frame over the cortex), then
    optionally clips.

    Parameters
    ----------
    ddof : int
        Delta degrees of freedom of the std, as in ``numpy.std``: it divides
        by ``N - ddof``. A constant time point becomes zeros.
    clip : float | None
        Clip the standardized values to ``[-clip, clip]``.
    """

    ddof: int = 0
    clip: pydantic.PositiveFloat | None = None

    def _run(self, value: base.TimedArray) -> base.TimedArray:
        data = np.asarray(value.data, dtype=np.float32)
        features = tuple(range(data.ndim - 1))
        std = data.std(axis=features, ddof=self.ddof, keepdims=True)
        data = (data - data.mean(axis=features, keepdims=True)) / np.where(
            std > 0, std, 1
        )
        if self.clip is not None:
            data = np.clip(data, -self.clip, self.clip)
        return value.copy(data=data)


class FmriPad(base.Step):
    """Zero-pad ``[n_features, time]`` data to a fixed feature count, for recordings
    whose feature count varies (e.g. :class:`FmriAtlas` with
    ``resampling_target="data"``).

    Parameters
    ----------
    padding : int | "auto" | None
        Feature count to pad to; ``"auto"`` takes the largest over the events, from
        :meth:`FmriPipeline.prepare`; ``None`` passes the data through.
    """

    padding: int | tp.Literal["auto"] | None = None
    # set by FmriPipeline.prepare when padding="auto"
    _size: int | None = pydantic.PrivateAttr(None)

    def _run(self, value: base.TimedArray) -> base.TimedArray:
        size = self._size if self.padding == "auto" else self.padding
        if size is None:
            if self.padding == "auto":
                raise RuntimeError("FmriPipeline.prepare must run before auto padding")
            return value
        data = np.asarray(value.data)
        if data.ndim != 2:
            raise ValueError(f"fMRI padding requires 2-D data, got shape={data.shape}")
        padding = size - data.shape[0]
        if padding < 0:
            raise ValueError(f"cannot pad shape={data.shape} to {size} rows")
        return value.copy(data=np.pad(data, [(0, padding), (0, 0)]))


@functools.cache
def _mask_projector(mask: str, resolution: int) -> neuro.MaskProjector:
    return neuro.MaskProjector(mask=mask, resolution=resolution)  # type: ignore[arg-type]


class FmriUnmask(base.Step):
    """Rebuild the [x, y, z, time] volume of ``FmriMask`` voxels (mask from the
    header), with zeros outside the mask.
    """

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        projector = _mask_projector(value.header["mask"], value.header["resolution"])
        return value.copy(data=projector.unmask(np.asarray(value.data)))


class FmriFlip(base.Step):
    """Reverse one spatial axis of the volume, for example RAS to LAS with ``axis=0``."""

    axis: int = 0

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        data = np.flip(np.asarray(value.data), axis=self.axis)
        return value.copy(data=np.ascontiguousarray(data))


class FmriCropOrPad(base.Step):
    """Crop or pad the spatial axes of the volume (``Crop`` selects the time window).

    ``widths`` holds one ``(before, after)`` pair per spatial axis: positive widths
    pad with zeros, negative widths crop.
    """

    widths: list[tuple[int, int]]

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        data = np.asarray(value.data)
        kept = tuple(
            slice(max(-before, 0), max(size + min(after, 0), 0))
            for (before, after), size in zip(self.widths, data.shape[:-1], strict=True)
        )
        padding = [(max(before, 0), max(after, 0)) for before, after in self.widths]
        return value.copy(data=np.pad(data[kept], [*padding, (0, 0)]))


# ---------------------------------------------------------------------------
# Flat maps: fs_LR 91k CIFTI grayordinates on CortexMAE-F's 224 x 560 pixel grid
# ---------------------------------------------------------------------------


def _flat_surface() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fs_LR 32k flat patches, left then right: vertices, faces, Schaefer-1000 labels."""
    urls = FmriFlatMap._URLS
    archive = neuro._fetch_atlas_file(urls["32k_fs_LR.tar.gz"], "32k_fs_LR.tar.gz")
    codes = nibabel.nifti1.intent_codes
    points: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    # in memory: parallel workers never see a half-extracted file
    with tarfile.open(archive) as stream:
        for hemi in ("lh", "rh"):
            file = stream.extractfile(f"32k_fs_LR/surfaces/flat_{hemi}.gii")
            assert file is not None
            image = nibabel.GiftiImage.from_bytes(file.read())
            arrays = {a.intent: np.asarray(a.data) for a in image.darrays}
            faces.append(
                arrays[codes["NIFTI_INTENT_TRIANGLE"]] + sum(len(p) for p in points)
            )
            points.append(arrays[codes["NIFTI_INTENT_POINTSET"]])
    dlabel = "Schaefer2018_1000Parcels_17Networks_order.dlabel.nii"
    labels = nibabel.load(neuro._fetch_atlas_file(urls[dlabel], dlabel))
    return (
        np.concatenate(points),
        np.concatenate(faces),
        np.asarray(labels.get_fdata()).reshape(-1),  # type: ignore[attr-defined]
    )


def _flat_inside(
    vertices: np.ndarray, faces: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """``shape`` mask of the pixels whose upper-left corner falls in a triangle."""
    xmin, _, _, ymax = FmriFlatMap._RECT
    size = FmriFlatMap._PIXEL
    corners = vertices[faces]  # (triangles, 3 corners, x and y)
    a = corners[:, 0]
    (abx, aby), (acx, acy) = (corners[:, 1] - a).T, (corners[:, 2] - a).T
    first_row = np.floor((ymax - corners[..., 1].max(axis=1)) / size).astype(int)
    first_col = np.floor((corners[..., 0].min(axis=1) - xmin) / size).astype(int)
    span = int(np.ptp(corners, axis=1).max() / size) + 2
    area = abx * acy - aby * acx
    mask = np.zeros(shape, dtype=bool)
    for dr, dc in itertools.product(range(span), repeat=2):
        row, col = first_row + dr, first_col + dc
        apx, apy = xmin + size * col - a[:, 0], ymax - size * row - a[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            weight_b = (apx * acy - apy * acx) / area
            weight_c = (abx * apy - aby * apx) / area
        inside = (
            np.minimum(np.minimum(1 - weight_b - weight_c, weight_b), weight_c) >= -1e-9
        )
        inside &= (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
        mask[row[inside], col[inside]] = True
    return mask


def _flat_cifti_to_fslr() -> scipy.sparse.csr_matrix:
    """(fs_LR 32k vertices, 91282 grayordinates): the cortical grayordinates."""
    name = "91282_Greyordinates.dscalar.nii"
    template = nibabel.load(neuro._fetch_atlas_file(FmriFlatMap._URLS[name], name))
    axis = template.header.get_axis(1)  # type: ignore[attr-defined]
    left, right = "CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"
    offsets = {left: 0, right: axis.nvertices[left]}
    rows, columns = [], []
    for name, indices, model in axis.iter_structures():
        if name in offsets:
            rows.append(offsets[name] + model.vertex)
            columns.append(np.arange(neuro.HCP_CIFTI_91K_SIZE)[indices])
    rows_, columns_ = np.concatenate(rows), np.concatenate(columns)
    return scipy.sparse.csr_matrix(
        (np.ones(len(rows_)), (rows_, columns_)),
        shape=(axis.nvertices[left] + axis.nvertices[right], neuro.HCP_CIFTI_91K_SIZE),
    )


@functools.lru_cache(maxsize=1)
def _flat_operator() -> tuple[np.ndarray, scipy.sparse.csr_matrix]:
    """Pixel mask (224, 560) and the (pixels, 91282 grayordinates) interpolation."""
    flat = FmriFlatMap
    points, faces, labels = _flat_surface()
    half = len(points) // 2
    points = points.copy()
    points[:half, 0] -= points[:half, 0].max() + flat._GAP
    points[half:, 0] -= points[half:, 0].min() - flat._GAP
    valid = (np.abs(points[:, 2]) < 1e-5) & (labels > 0)
    points = points[:, :2]
    xmin, xmax, ymin, ymax = flat._RECT
    shape = (round((ymax - ymin) / flat._PIXEL), round((xmax - xmin) / flat._PIXEL))
    rows, cols = np.indices(shape).reshape(2, -1)
    pixels = np.stack([xmin + flat._PIXEL * cols, ymax - flat._PIXEL * rows], axis=1)
    patch = faces[valid[faces].all(axis=1)]
    sides = np.linalg.norm(points[patch] - points[np.roll(patch, 1, axis=1)], axis=2)
    patch = (np.cumsum(valid) - 1)[patch[sides.max(axis=1) < flat._MAX_SIDE]]
    mask = _flat_inside(points[valid], patch, shape).reshape(-1)
    delaunay = scipy.spatial.Delaunay(points[valid])
    simplex = delaunay.find_simplex(pixels[mask])
    if (simplex < 0).any():
        raise ValueError(
            f"{(simplex < 0).sum()} flat-map pixels fall outside the triangulation"
        )
    transform = delaunay.transform[simplex]
    partial = np.einsum("nij,nj->ni", transform[:, :2], pixels[mask] - transform[:, 2])
    weights = np.concatenate([partial, 1 - partial.sum(axis=1, keepdims=True)], axis=1)
    columns = np.flatnonzero(valid)[delaunay.simplices[simplex]]
    operator = scipy.sparse.csr_matrix(
        (weights.ravel(), (np.repeat(np.arange(mask.sum()), 3), columns.ravel())),
        shape=(int(mask.sum()), len(valid)),
    )
    return mask.reshape(shape), operator @ _flat_cifti_to_fslr()


class FmriFlatMap(base.Step):
    """Resample fs_LR 91k CIFTI data, ``(grayordinates, time)``, onto the cortex pixels of
    CortexMAE-F's flat maps, ``(77763, time)``; ``FmriFlatUnmask`` places them in the grid.

    The grid is CortexMAE's, ``flat_resampler_fslr64k_224_560`` in
    ``src/cortex_mae/nisc.py`` of https://github.com/MedARC-AI/CortexMAE at revision
    ``a2919e9f4018b16093c4e7b3114b814ef2132dab`` (Apache-2.0, copyright the CortexMAE
    authors). The cortical grayordinates are placed on the pycortex flat patches of the
    32k fs_LR surfaces, the hemispheres side by side ``_GAP`` units apart. Vertices
    lifted out of the plane (pycortex's cuts) or outside the Schaefer-1000 parcels (the
    medial wall) are dropped; the others are linearly interpolated (Delaunay
    triangulation) at the corners of ``_PIXEL``-unit pixels in the ``_RECT`` box (xmin,
    xmax, ymin, ymax), upper row first. A pixel is inside the cortex when its corner
    falls in a patch triangle whose sides are shorter than ``_MAX_SIDE`` units: 224 x 560
    pixels, 77763 inside.

    ``_URLS`` pins the files, downloaded once: the pycortex ``32k_fs_LR`` subject of
    https://github.com/MedARC-AI/brainmarks (MIT), the Schaefer-1000 17-network fs_LR
    parcellation of https://github.com/ThomasYeoLab/CBIG (MIT), and the
    ``91282_Greyordinates`` template of https://github.com/Washington-University/HCPpipelines
    (BSD-style), which lists the cortex vertices of the 91k grayordinates.
    """

    _URLS: tp.ClassVar[dict[str, str]] = {
        "32k_fs_LR.tar.gz": (
            "https://raw.githubusercontent.com/MedARC-AI/brainmarks/"
            "02c2fbdfbd699afa90a48c3335b0e2a90f0d098d/resources/32k_fs_LR.tar.gz"
        ),
        "Schaefer2018_1000Parcels_17Networks_order.dlabel.nii": (
            "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/"
            "634f676630929a71297852d01dd92a287103e861/stable_projects/brain_parcellation/"
            "Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti/"
            "Schaefer2018_1000Parcels_17Networks_order.dlabel.nii"
        ),
        "91282_Greyordinates.dscalar.nii": (
            "https://raw.githubusercontent.com/Washington-University/HCPpipelines/"
            "0aef592a9128b6f2090f6be0f495f310419bba3c/global/templates/91282_Greyordinates/"
            "91282_Greyordinates.dscalar.nii"
        ),
    }
    _RECT: tp.ClassVar[tuple[float, float, float, float]] = (-336.0, 336.0, -122.8, 146.0)
    _PIXEL: tp.ClassVar[float] = 1.2
    _GAP: tp.ClassVar[float] = 8.0
    _MAX_SIDE: tp.ClassVar[float] = 16.0

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        _, operator = _flat_operator()
        data = np.asarray(value.data, dtype=np.float32)
        if data.shape[0] != operator.shape[1]:
            raise ValueError(
                f"flat maps need ({operator.shape[1]} grayordinates, time) CIFTI data, "
                f"got {data.shape}"
            )
        return value.copy(data=np.asarray(operator @ data, dtype=np.float32))


class FmriFlatUnmask(base.Step):
    """Place ``FmriFlatMap`` pixels in their ``(224, 560, time)`` grid, NaN outside the
    cortex, so that a model can tell the background from zero signal."""

    def _run(self, value: neuro.FmriTimedArray) -> neuro.FmriTimedArray:
        mask, _ = _flat_operator()
        data = np.asarray(value.data, dtype=np.float32)
        image = np.full((*mask.shape, data.shape[-1]), np.nan, np.float32)
        image[mask] = data
        return value.copy(data=image)


class FmriPipeline(steps.PipelineExtractor):
    """fMRI extractor: read and clean per event, then crop and pad per segment.

    Default ``pipeline``, in order:

    - ``"read"``: :class:`FmriRead` ``()``, the recording as stored;
    - ``"clean"``: :class:`FmriClean` ``()``, detrend then z-score each feature;
    - ``"resample"``: :class:`FmriResample` ``()``, at the native frequency;
    - ``"crop"``: :class:`~neuralset.extractors.steps.Crop` ``(margin=1)``
      (``margin`` deprecated, ignored), the segment window; steps from here run
      per segment;
    - ``"pad"``: :class:`FmriPad` ``()``, no padding.

    Any step can be inserted, e.g. a projection to ``[n_features, time]`` after
    ``"read"`` (:class:`FmriMask`, :class:`FmriSurface`, :class:`FmriAtlas`...), or
    :class:`FmriUnmask` after ``"crop"`` to rebuild the volume of masked voxels.

    Parameters
    ----------
    pipeline : dict[str, Step]
        Patch of the default pipeline above, keyed by step name — see
        :class:`~neuralset.extractors.steps.PipelineExtractor`.
    select : EventSelector
        Its ``query`` selects one fMRI space when the events carry
        several (e.g. ``'space == "MNI"'``); selected events in several spaces are
        an error.
    infra : Backend | None
        Backend for the whole pre-``crop`` phase, one item per event — see
        :class:`~neuralset.extractors.steps.PipelineExtractor`.

    Examples
    --------
    .. code-block:: python

        ops = exca.ConfDict.ops
        FmriPipeline(infra={"backend": "Cached", "folder": folder})
        FmriPipeline(pipeline={"resample.frequency": 1.0})
        FmriPipeline(pipeline={"clean": ops.DELETE})
        FmriPipeline(
            pipeline={
                "surface": {ops.AFTER: "read", "name": "FmriSurface", "mesh": mesh},
                "smooth": {
                    ops.BEFORE: "clean",
                    "name": "FmriFsaverageSmooth",
                    "support_radius_mm": 6.0,
                },
            }
        )
    """

    requirements: tp.ClassVar[tp.Any] = ("nilearn",)
    select: steps.EventSelector = steps.EventSelector(types="Fmri")
    frequency: tp.Literal["native"] = "native"
    pipeline: dict[str, base.Step] = {
        "read": FmriRead(),
        "clean": FmriClean(),
        "resample": FmriResample(),
        "crop": steps.Crop(margin=1),  # deprecated margin, kept for the uid
        "pad": FmriPad(),
    }

    @staticmethod
    def _check_spaces(events: list[etypes.Event]) -> list[etypes.Event]:
        spaces = {tp.cast(etypes.Fmri, event).space for event in events}
        if len(spaces) > 1:
            raise ValueError(
                f"multiple fMRI spaces found {sorted(spaces)}; "
                "set select.query to select one"
            )
        return events

    def _get_relevant_events(
        self,
        events: tp.Any,
        trigger: etypes.Event | None,
        *,
        start: float,
        duration: float,
    ) -> list[etypes.Event]:
        return self._check_spaces(
            super()._get_relevant_events(events, trigger, start=start, duration=duration)
        )

    def prepare(self, obj: tp.Any) -> None:
        candidates = tp.cast(list[etypes.Fmri], self._event_types_helper.extract(obj))
        events = self._check_spaces(self.select(candidates))
        if candidates and not events:
            available_spaces = sorted({event.space for event in candidates})
            preprocs = sorted({event.preproc for event in candidates})
            studies = sorted({event.extra.get("study") for event in candidates}, key=str)
            raise ValueError(
                f"select.query={self.select.query!r} matched no fMRI events; "
                f"available spaces={available_spaces}, preprocs={preprocs}, "
                f"studies={studies}"
            )
        recordings = list(self.phases.event.run_many(events))
        segment = self.phases.segment
        if segment is not None:
            if not isinstance(segment.steps, dict):
                raise TypeError("FmriPipeline segment phase must be named")
            pads = find_steps(segment.steps, FmriPad)
            if len(pads) > 1:
                raise ValueError(f"expected at most one FmriPad, got {list(pads)}")
            if pads and recordings:
                pad_name, pad = next(iter(pads.items()))
            else:
                pad = None
            if pad is not None and pad.padding == "auto":
                requests = (
                    steps.Request(  # one sample: only the row count matters
                        recording,
                        event,
                        event.start,
                        min(event.duration, 1 / recording.frequency),
                    )
                    for event, recording in zip(events, recordings, strict=True)
                )
                before = segment[: list(segment.steps).index(pad_name)]
                values = before.run_many(requests)
                counts = []
                for value in values:
                    if not isinstance(value, base.TimedArray):
                        raise TypeError(
                            "auto FmriPad requires TimedArray input, "
                            f"got {type(value).__name__}"
                        )
                    counts.append(value.data.shape[0])
                pad._size = max(counts)
        if events:
            self.extract(
                events[0], start=events[0].start, duration=0.001, trigger=events[0]
            )
