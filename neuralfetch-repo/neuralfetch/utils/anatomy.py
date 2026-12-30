# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Positions and anatomical regions of recording contacts: MNI152 transforms, the
fsaverage parcellation and surfaces, ``DKT_ATLAS`` regions and contact midpoints."""

import functools
import io
import json
import re
import shutil
import typing as tp
from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import mne
import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

from neuralset.extractors.channels import MNI152_TO_MNI305

from . import dkt_crosswalk

if tp.TYPE_CHECKING:
    from dipy.align.imwarp import DiffeomorphicMap
    from scipy import spatial


def mni152_brain() -> SpatialImage:
    """Return the skull-stripped MNI152NLin2009aSym template nilearn ships.

    Register against this rather than the bare template: the mask matches a
    skull-stripped volume such as FreeSurfer ``brain.mgz``, and leaving the
    skull on either side degrades the fit silently.
    """
    from nilearn.datasets import load_mni152_brain_mask, load_mni152_template

    template = load_mni152_template(resolution=1)
    mask = load_mni152_brain_mask(resolution=1)
    data = np.asarray(template.dataobj) * np.asarray(mask.dataobj)
    return nib.Nifti1Image(data, template.affine)


def register_head_to_mni152(
    head: SpatialImage, nonlinear: bool = True
) -> tuple[np.ndarray, "DiffeomorphicMap | None"]:
    """Register a whole-head (skull-on) T1 against :func:`mni152_brain`.

    Args:
        head: T1 volume, skull included.
        nonlinear: Add an SDR warp to the affine registration of the brain.

    Returns:
        ``(reg_affine, sdr_morph)``, as :func:`scanner_ras_to_mni152` takes them
        (``sdr_morph`` is None without *nonlinear*).
    """
    from nilearn.datasets import load_mni152_brain_mask, load_mni152_template
    from nilearn.image import resample_to_img

    head = nib.Nifti1Image(np.squeeze(np.asarray(head.dataobj, float)), head.affine)
    head_affine, _ = mne.transforms.compute_volume_registration(
        head, load_mni152_template(resolution=1), pipeline="affines", verbose=False
    )
    mask = load_mni152_brain_mask(resolution=1)
    mask = nib.Nifti1Image(np.asarray(mask.dataobj, float), head_affine @ mask.affine)
    mask = resample_to_img(mask, head, interpolation="nearest")
    brain = nib.Nifti1Image(
        np.asarray(head.dataobj) * np.asarray(mask.dataobj), head.affine
    )
    pipeline = "all" if nonlinear else "affines"
    return mne.transforms.compute_volume_registration(
        brain, mni152_brain(), pipeline=pipeline, verbose=False
    )


def scanner_ras_to_mni152(
    coords_mm: np.ndarray,
    reg_affine: np.ndarray,
    sdr_morph: "DiffeomorphicMap | None" = None,
) -> np.ndarray:
    """Warp positions in a registered volume's world frame into MNI152NLin2009aSym.

    Args:
        coords_mm: ``(N, 3)`` positions in the world (scanner RAS) frame of the
            registered volume, in millimetres.
        reg_affine: Template-to-subject affine from
            :func:`mne.transforms.compute_volume_registration` against
            :func:`mni152_brain`.
        sdr_morph: Its companion warp, when one was estimated.

    Returns:
        ``(N, 3)`` positions in MNI152NLin2009aSym, in millimetres.
    """
    coords_mm = np.asarray(coords_mm, dtype=float)
    if coords_mm.ndim != 2 or coords_mm.shape[1] != 3:
        raise ValueError(f"coords_mm must be (N, 3), got {coords_mm.shape}")
    reg_affine = np.asarray(reg_affine, dtype=float)
    if reg_affine.shape != (4, 4):
        raise ValueError(f"reg_affine must be (4, 4), got {reg_affine.shape}")

    coords = nib.affines.apply_affine(np.linalg.inv(reg_affine), coords_mm)
    if sdr_morph is None:
        return coords
    # already world mm: a coord2world here would read them as voxel indices
    return sdr_morph.transform_points_inverse(coords)


def surface_ras_to_mni152(
    coords_mm: np.ndarray,
    subject_brain: nib.MGHImage,
    reg_affine: np.ndarray,
    sdr_morph: "DiffeomorphicMap | None" = None,
) -> np.ndarray:
    """Warp FreeSurfer surface RAS positions into MNI152NLin2009aSym.

    Args:
        coords_mm: ``(N, 3)`` positions in the surface RAS (tkrRAS) frame of
            *subject_brain*, in millimetres.
        subject_brain: The volume *coords_mm* is expressed against. Must be an
            ``.mgz``, since surface RAS is read off its FreeSurfer header.
        reg_affine: Template-to-subject affine, as for
            :func:`scanner_ras_to_mni152`.
        sdr_morph: Its companion warp, when one was estimated.

    Returns:
        ``(N, 3)`` positions in MNI152NLin2009aSym, in millimetres.
    """
    coords_mm = np.asarray(coords_mm, dtype=float)
    if coords_mm.ndim != 2 or coords_mm.shape[1] != 3:
        raise ValueError(f"coords_mm must be (N, 3), got {coords_mm.shape}")

    header = subject_brain.header
    to_scanner = header.get_vox2ras() @ np.linalg.inv(header.get_vox2ras_tkr())
    scanner = nib.affines.apply_affine(to_scanner, coords_mm)
    return scanner_ras_to_mni152(scanner, reg_affine, sdr_morph)


def cvs_avg35_to_mni152(coords_mm: np.ndarray) -> np.ndarray:
    """Shift ``cvs_avg35_inMNI152`` surface RAS (mm) by its ``T1.mgz`` header ``c_ras``."""
    coords_mm = np.asarray(coords_mm, dtype=float)
    if coords_mm.ndim != 2 or coords_mm.shape[1] != 3:
        raise ValueError(f"coords_mm must be (N, 3), got {coords_mm.shape}")
    return coords_mm + np.array([-1.0, -17.0, 19.0])


def talairach_to_mni(coords_mm: np.ndarray) -> np.ndarray:
    """Map Talairach positions to MNI space with the inverse of Brett's ``mni2tal``.

    The transform is piecewise linear, with separate maps above and below the
    AC-PC plane. It approximates MNI to within a few millimetres, without
    distinguishing between the MNI templates.

    Args:
        coords_mm: ``(N, 3)`` Talairach positions, in millimetres.

    Returns:
        ``(N, 3)`` MNI positions, in millimetres.
    """
    coords_mm = np.asarray(coords_mm, dtype=float)
    if coords_mm.ndim != 2 or coords_mm.shape[1] != 3:
        raise ValueError(f"coords_mm must be (N, 3), got {coords_mm.shape}")
    above = np.array([[0.99, 0, 0], [0, 0.9688, 0.0460], [0, -0.0485, 0.9189]])
    below = np.array([[0.99, 0, 0], [0, 0.9688, 0.0420], [0, -0.0485, 0.8390]])
    mni = coords_mm @ np.linalg.inv(above).T
    low = mni[:, 2] < 0
    mni[low] = coords_mm[low] @ np.linalg.inv(below).T
    return mni


_FSAVERAGE_PARCELLATION = Path("download") / "fsaverage_aparc+aseg.mgz"


def download_fsaverage_parcellation(study_path: Path, overwrite: bool = False) -> None:
    """Copy fsaverage's ``aparc+aseg`` under *study_path*, fetching fsaverage into
    MNE's data folder if needed, for :func:`fsaverage_parcellation` to read offline."""
    target = study_path / _FSAVERAGE_PARCELLATION
    if target.exists() and not overwrite:
        return
    fsaverage = Path(mne.datasets.fetch_fsaverage(verbose=False))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fsaverage / "mri" / "aparc+aseg.mgz", target)


_FSAVERAGE_SURFACES = Path("download") / "fsaverage"
_SURFACE_FILES = (
    "surf/lh.pial",
    "surf/rh.pial",
    "label/lh.aparc.annot",
    "label/rh.aparc.annot",
)


def download_fsaverage_surfaces(study_path: Path, overwrite: bool = False) -> None:
    """Copy fsaverage's pial surfaces and Desikan ``aparc`` annotations under
    *study_path*, as a FreeSurfer subject directory for :func:`fsaverage_surfaces`."""
    fsaverage = None
    for name in _SURFACE_FILES:
        target = study_path / _FSAVERAGE_SURFACES / name
        if target.exists() and not overwrite:
            continue
        fsaverage = fsaverage or Path(mne.datasets.fetch_fsaverage(verbose=False))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fsaverage / name, target)


def fsaverage_surfaces(study_path: Path) -> Path:
    """fsaverage subject directory (pial surfaces and ``aparc``; its surface RAS is
    MNI305) where :func:`download_fsaverage_surfaces` copies it under *study_path*."""
    return study_path / _FSAVERAGE_SURFACES


def fsaverage_parcellation(study_path: Path) -> Path:
    """FreeSurfer ``aparc+aseg`` of fsaverage, whose scanner RAS is MNI305, where
    :func:`download_fsaverage_parcellation` copies it under *study_path*. Only read
    when needed (:func:`dkt_parcels`), which raises if the copy is missing."""
    return study_path / _FSAVERAGE_PARCELLATION


def _dkt_name(name: str) -> str | None:
    """``DKT_ATLAS`` label standing for FreeSurfer LUT label ``name``, if any."""
    from neuralset.extractors.channels import DKT_ATLAS

    for side, hemi in (("Left", "lh"), ("Right", "rh")):
        if name.startswith(f"wm-{hemi}-") or name == f"{side}-UnsegmentedWhiteMatter":
            return f"{side}-Cerebral-White-Matter"
    name = name.replace("Thalamus-Proper", "Thalamus")  # MNE's LUT name for 10 / 49
    return name if name in DKT_ATLAS and name != "Unknown" else None


@functools.lru_cache(maxsize=2)
def dkt_parcels(parcellation: Path, *, surface_ras: bool) -> dict[str, "spatial.KDTree"]:
    """Positions (mm) of the *parcellation* voxels of each ``DKT_ATLAS`` label,
    in scanner RAS, or surface RAS (tkrRAS) if *surface_ras*."""
    from scipy import spatial

    if not Path(parcellation).exists():
        raise FileNotFoundError(
            f"{parcellation} is missing; run the study's download() to copy it there"
        )
    image = nib.load(parcellation)
    volume = np.asarray(image.dataobj).astype(np.int64)  # type: ignore[attr-defined]
    lut, _ = mne.read_freesurfer_lut()
    names = {code: name for name, code in lut.items()}
    labels = {
        code: label
        for code in np.unique(volume).tolist()
        if (label := _dkt_name(names.get(code, ""))) is not None
    }
    if not labels:
        raise ValueError(
            f"{parcellation}: no voxel carries a FreeSurfer label in DKT_ATLAS; "
            "expected an aparc+aseg, aparc.DKTatlas+aseg or wmparc volume"
        )
    keep = np.isin(volume, list(labels))
    header = image.header  # type: ignore[attr-defined]
    affine = header.get_vox2ras_tkr() if surface_ras else image.affine  # type: ignore[attr-defined]
    codes = volume[keep]
    order = np.argsort(codes)
    positions = nib.affines.apply_affine(affine, np.argwhere(keep)[order])
    present, starts = np.unique(codes[order], return_index=True)
    blocks: dict[str, list[np.ndarray]] = {}
    for code, block in zip(present.tolist(), np.split(positions, starts[1:])):
        blocks.setdefault(labels[code], []).append(block)
    return {
        label: spatial.KDTree(np.concatenate(blocks[label])) for label in sorted(blocks)
    }


def dkt_labels(
    coords_mm: np.ndarray,
    parcellation: Path,
    *,
    surface_ras: bool = False,
    max_distance_mm: float = 10.0,
) -> list[str | None]:
    """``DKT_ATLAS`` label of the *parcellation* voxel nearest each position.

    Only voxels whose FreeSurfer label has a ``DKT_ATLAS`` counterpart count,
    so a Desikan-only parcel (``bankssts``, ``frontalpole``, ``temporalpole``)
    takes its nearest DKT neighbor, and a ``wmparc`` white-matter subdivision
    its hemisphere's ``Cerebral-White-Matter``.

    Args:
        coords_mm: ``(N, 3)`` positions, in millimetres, in the scanner RAS of
            *parcellation*, or its surface RAS (tkrRAS) if *surface_ras*.
        parcellation: FreeSurfer ``aparc+aseg``-style volume (``.mgz``).
        surface_ras: Read *coords_mm* in surface rather than scanner RAS.
        max_distance_mm: Farthest a labeled voxel may lie from a position.

    Returns:
        One label per position; ``None`` where no labeled voxel lies within
        *max_distance_mm*, or the position is not finite.
    """
    coords_mm = np.asarray(coords_mm, dtype=float)
    if coords_mm.ndim != 2 or coords_mm.shape[1] != 3:
        raise ValueError(f"coords_mm must be (N, 3), got {coords_mm.shape}")
    finite = np.isfinite(coords_mm).all(axis=1)
    out: list[str | None] = [None] * len(coords_mm)
    if not finite.any():
        return out
    parcels = dkt_parcels(Path(parcellation), surface_ras=surface_ras)
    labels = list(parcels)
    points = coords_mm[finite]
    distance = np.stack(  # shape: (labels, points)
        [
            parcels[label].query(points, distance_upper_bound=max_distance_mm)[0]
            for label in labels
        ]
    )
    for row, dist in zip(np.flatnonzero(finite), distance.T):
        if np.isfinite(dist.min()):
            out[row] = labels[dist.argmin()]
    return out


def dkt_label(
    name: str,
    hemisphere: str,
    xyz: np.ndarray,
    parcellation: Path | None,
    candidates: Mapping[str, Sequence[str]] | None = None,
) -> str | None:
    """``DKT_ATLAS`` label of a contact in source region *name* at MNI152 *xyz* (mm).

    The candidates are ``candidates[name]`` (by default
    :data:`~neuralfetch.utils.dkt_crosswalk.DKT_CANDIDATES`; cortical or aseg
    parcels, main one first), else *name* itself; among several, the one whose
    fsaverage *parcellation* voxels lie nearest *xyz*, else (no *parcellation*, no
    finite *xyz* or no *hemisphere*) the first. Without an ``L``/``R`` *hemisphere*,
    the label is hemisphere-less, as ``ChannelRegions`` reads it.
    """
    table = dkt_crosswalk.DKT_CANDIDATES if candidates is None else candidates
    options = [p for p in table.get(name, (name,)) if p in dkt_crosswalk.DKT_PARCELS]
    if not options:
        return None
    if hemisphere not in dkt_crosswalk.HEMISPHERES:
        parcel = options[0]
        return f"ctx-{parcel}" if parcel in dkt_crosswalk.CORTICAL_PARCELS else parcel
    hemi, side = dkt_crosswalk.HEMISPHERES[hemisphere]
    labels = [
        f"ctx-{hemi}-{parcel}"
        if parcel in dkt_crosswalk.CORTICAL_PARCELS
        else parcel  # a midline structure has no side
        if parcel in dkt_crosswalk.MIDLINE_PARCELS
        else f"{side}-{parcel}"
        for parcel in options
    ]
    if len(labels) > 1 and parcellation is not None and np.isfinite(xyz).all():
        parcels = dkt_parcels(parcellation, surface_ras=False)
        present = [label for label in labels if label in parcels]
        if present:
            mni305 = nib.affines.apply_affine(MNI152_TO_MNI305, xyz)
            return min(present, key=lambda label: parcels[label].query(mni305)[0])
    return labels[0]


@functools.lru_cache(maxsize=2)
def _pial_vertices(subject_dir: Path, annot: str) -> tuple["spatial.KDTree", list[str]]:
    """KD-tree of a FreeSurfer subject's pial vertices (both hemispheres) and each
    vertex's *annot* parcel (``ctx-lh-precentral``, ``unknown``)."""
    from scipy import spatial

    vertices, labels = [], []
    for hemi in ("lh", "rh"):
        surface, _ = nib.freesurfer.read_geometry(subject_dir / "surf" / f"{hemi}.pial")
        codes, _, names = nib.freesurfer.read_annot(
            subject_dir / "label" / f"{hemi}.{annot}.annot"
        )
        parcels = [f"ctx-{hemi}-{name.decode()}" for name in names]
        vertices.append(surface)
        labels += [parcels[c] if c >= 0 else "unknown" for c in codes]
    return spatial.KDTree(np.concatenate(vertices)), labels


def pial_dkt_labels(
    coords_mm: np.ndarray,
    subject_dir: Path,
    max_distance_mm: float = 10.0,
    annot: str = "aparc.DKTatlas",
) -> list[str | None]:
    """``DKT_ATLAS`` label of the pial vertex nearest each position, from a FreeSurfer
    subject's ``surf/?h.pial`` and ``label/?h.<annot>.annot``.

    Args:
        coords_mm: ``(N, 3)`` positions in the subject's surface RAS (tkrRAS), mm.
        subject_dir: The FreeSurfer subject directory.
        max_distance_mm: Farthest a vertex may lie from a position.
        annot: The parcellation; with the Desikan ``aparc``, its parcels DKT lacks
            (``bankssts``, ``frontalpole``, ``temporalpole``) come back as
            ``ctx-?h-<parcel>`` for :func:`channel_regions` to crosswalk.

    Returns:
        One label per position (``ctx-lh-precentral``); ``None`` where no labeled
        vertex lies within *max_distance_mm*, or the position is not finite.
    """
    tree, labels = _pial_vertices(Path(subject_dir), annot)
    coords_mm = np.asarray(coords_mm, dtype=float)
    out: list[str | None] = [None] * len(coords_mm)
    finite = np.isfinite(coords_mm).all(axis=1)
    if not finite.any():
        return out
    distance, index = tree.query(coords_mm[finite])
    for i, d, j in zip(np.flatnonzero(finite), distance, index):
        label = _dkt_name(labels[j])
        if label is None and labels[j].rsplit("-", 1)[-1] in dkt_crosswalk.DKT_CANDIDATES:
            label = labels[j]  # Desikan-only parcel
        if d <= max_distance_mm and label is not None:
            out[i] = label
    return out


def mni152_dkt_regions(
    positions_mm: dict[str, np.ndarray], parcellation: Path
) -> dict[str, str]:
    """``DKT_ATLAS`` label of every MNI152 position (mm) that the fsaverage
    *parcellation* (see :func:`fsaverage_parcellation`) labels; see :func:`dkt_labels`."""
    if not positions_mm:
        return {}
    names = list(positions_mm)
    mni305 = nib.affines.apply_affine(
        MNI152_TO_MNI305, np.stack([np.asarray(positions_mm[ch]) for ch in names])
    )
    labels = dkt_labels(mni305, parcellation)
    return {ch: label for ch, label in zip(names, labels) if label is not None}


def channel_regions(
    raw: mne.io.BaseRaw,
    parcellation: Path | None,
    labels: Mapping[tp.Any, tp.Any] | None = None,
    candidates: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, str]:
    """``DKT_ATLAS`` region of every seeg / ecog / dbs channel of *raw*.

    A channel's shipped label in *labels* (channel name -> label in any atlas, e.g.
    a ``Series.to_dict()``: NaN or empty is no label; read by
    :func:`~neuralfetch.utils.dkt_crosswalk.split_label`, then crosswalked by
    :func:`dkt_label` with *candidates*) comes first; else, where the montage is MNI
    (``mni_tal``), the *parcellation* voxel nearest its position
    (:func:`mni152_dkt_regions`). A label without hemisphere takes the side of the
    MNI position (x < 0: left); one placing the contact outside the brain
    (``outside-brain``) gives no region. Positions in another frame, or any position
    without a *parcellation* (labels only), give no region and break no tie between
    a label's candidates: the first one is taken. The *parcellation* is only read for
    MNI positions that need it, so label-only and head-frame recordings never require
    the file.
    """
    montage = raw.get_montage()
    positions = montage.get_positions() if montage is not None else {}
    mni = parcellation is not None and positions.get("coord_frame") == "mni_tal"
    ch_pos = positions.get("ch_pos", {}) if mni else {}
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    regions: dict[str, str] = {}
    unlabelled: dict[str, np.ndarray] = {}
    for ch in raw.ch_names:
        if types[ch] not in ("seeg", "ecog", "dbs"):
            continue
        xyz = np.asarray(ch_pos.get(ch, [np.nan] * 3), dtype=float) * 1e3
        if not xyz.any():  # an all-zero loc is MNE's unknown position too
            xyz = np.full(3, np.nan)
        label = (labels or {}).get(ch)
        if isinstance(label, str) and label.strip():
            name, hemisphere = dkt_crosswalk.split_label(label)
            if name in dkt_crosswalk.OUTSIDE_BRAIN:
                continue
            if hemisphere not in dkt_crosswalk.HEMISPHERES and np.isfinite(xyz).all():
                hemisphere = "L" if xyz[0] < 0 else "R"
            region = dkt_label(name, hemisphere, xyz, parcellation, candidates)
            if region is not None:
                regions[ch] = region
                continue
        if np.isfinite(xyz).all():
            unlabelled[ch] = xyz
    if parcellation is not None:
        regions.update(mni152_dkt_regions(unlabelled, parcellation))
    return regions


def set_channel_regions(raw: mne.io.BaseRaw, regions: dict[str, str]) -> mne.io.BaseRaw:
    """Record *regions* as ``info["description"]``, where
    :class:`~neuralset.extractors.ChannelRegions` reads them."""
    unknown = sorted(set(regions) - set(raw.ch_names))
    if unknown:
        raise ValueError(
            f"regions name channels {unknown[:5]} absent from the recording; "
            f"expected a subset of {raw.ch_names[:5]}..."
        )
    if regions:
        raw.info["description"] = json.dumps({"ch_regions": regions})
    return raw


def nwb_units(
    path: Path, set_anatomy: tp.Callable[[mne.io.BaseRaw], mne.io.BaseRaw]
) -> h5py.File:
    """The units of an NWB file, without their waveforms, and its electrodes table, in
    memory: what ``SpikesExtractor``, ``ChannelPositions`` and ``ChannelRegions`` read.

    *set_anatomy* gives an empty ``seeg`` Raw, one channel per electrodes-table row (``e0``,
    ``e1``...), the montage and regions the study gives its iEEG. Each electrode's
    ``x``, ``y``, ``z`` and ``location`` become its channel's position (meters, NaN
    where none) and ``ch_regions`` region (``""`` where none). The spike times are
    copied unchanged.
    """
    out = h5py.File(io.BytesIO(), "w")
    with h5py.File(path, "r") as nwb:
        units = out.create_group("units")
        for name in nwb["units"]:
            if not name.startswith("waveform"):
                nwb.copy(nwb["units"][name], units, name=name)
        ephys = out.require_group("general/extracellular_ephys")
        nwb.copy(nwb["general/extracellular_ephys/electrodes"], ephys, name="electrodes")
    table = out["general/extracellular_ephys/electrodes"]
    names = [f"e{i}" for i in range(len(table["id"]))]
    info = mne.create_info(names, 1.0, "seeg")
    wires = set_anatomy(mne.io.RawArray(np.zeros((len(names), 1)), info, verbose=False))
    if wires.ch_names != names:
        raise ValueError(
            f"{path}: set_anatomy must keep the {len(names)} channels it is given, one "
            f"per electrodes-table row, got {len(wires.ch_names)}"
        )
    positions = np.array([ch["loc"][:3] for ch in wires.info["chs"]], dtype=float)
    positions[~positions.any(axis=1)] = np.nan  # an all-zero loc is MNE's unset one
    description = wires.info["description"]
    regions = json.loads(description).get("ch_regions", {}) if description else {}
    for axis, column in zip("xyz", positions.T):
        if axis in table:
            del table[axis]
        table[axis] = column
    if "location" in table:
        del table["location"]
    locations = [regions.get(name, "") for name in names]
    table["location"] = np.array(locations, dtype=h5py.string_dtype())
    return out


def _on_side(region: str, side: str | None) -> str:
    """*region* on *side* (``"L"``, ``"R"``), or without its hemisphere (None)."""
    if cortex := re.fullmatch(r"ctx-(?:lh|rh)-(.+)", region):
        return "ctx-" + {"L": "lh-", "R": "rh-"}.get(side or "", "") + cortex[1]
    if other := re.fullmatch(r"(?:Left|Right)-(.+)", region):
        return {"L": "Left-", "R": "Right-"}.get(side or "", "") + other[1]
    return region


def set_implanted_side(raw: mne.io.BaseRaw, side: str | None) -> mne.io.BaseRaw:
    """Move *raw*'s ``mni_tal`` positions, all projected onto the left hemisphere,
    and its regions (:func:`set_channel_regions`) to the implanted *side*: ``"L"``
    keeps them, ``"R"`` mirrors them to x > 0 and the right hemisphere, None (side
    unknown) drops the positions and the regions' hemisphere."""
    if side not in ("L", "R", None):
        raise ValueError(f"side must be 'L', 'R' or None, got {side!r}")
    description = raw.info["description"] or ""
    if description.startswith("{"):
        payload = json.loads(description)
        if "ch_regions" in payload:
            regions = payload["ch_regions"].items()
            payload["ch_regions"] = {ch: _on_side(r, side) for ch, r in regions}
            raw.info["description"] = json.dumps(payload)
    montage = raw.get_montage()
    if side == "L" or montage is None:
        return raw
    if side is None:
        return raw.set_montage(None)
    positions = montage.get_positions()
    if positions["coord_frame"] != "mni_tal":
        raise ValueError(f"expected mni_tal positions, got {positions['coord_frame']}")
    ch_pos = {
        ch: np.array([abs(x), y, z]) for ch, (x, y, z) in positions["ch_pos"].items()
    }
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="mni_tal")
    return raw.set_montage(montage, on_missing="ignore", verbose="ERROR")


def contact_midpoints(
    channels: Mapping[str, Sequence[str]], contacts: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Position each channel at the mean of its contacts' positions.

    Args:
        channels: the contacts of each channel, one for a referential channel and
            two for a bipolar derivation.
        contacts: the position of each contact.

    Returns:
        The position of each channel whose contacts are all in ``contacts``.
    """
    return {
        ch: np.mean([contacts[c] for c in names], axis=0)
        for ch, names in channels.items()
        if names and all(c in contacts for c in names)
    }


def ieeg_org_contact(name: str) -> str:
    """Contact name without its IEEG.org decoration or zero-padding: ``EEG LF 01-Ref``,
    ``LF01`` and ``LF1`` are all ``LF1``."""
    return re.sub(r"^EEG |-Ref$| |(?<=\D)0+(?=\d)", "", name)


def fsaverage_contact_positions(tsv: Path) -> dict[str, np.ndarray]:
    """MNI152 positions (m) of a ``space-fsaverage`` ``_electrodes.tsv``'s contacts
    (ds004100's), keyed by :func:`ieeg_org_contact` name."""
    import pandas as pd

    elec = pd.read_csv(tsv, sep="\t", index_col="name", encoding="utf-8-sig")
    xyz = elec[list("xyz")].dropna()
    to_mni152 = np.linalg.inv(MNI152_TO_MNI305)
    mni = nib.affines.apply_affine(to_mni152, xyz.to_numpy()) * 1e-3  # mm -> m
    positions = dict(zip(map(ieeg_org_contact, xyz.index), mni))
    assert len(positions) == len(xyz), f"{tsv}: contact names collide"
    return positions
