# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from . import _output

_COLELAB = "https://raw.githubusercontent.com/ColeLab/ColeAnticevicNetPartition/ef7090a85186b1e0f99721fb78ad16ee52c484c0"
_HCP = (
    "https://raw.githubusercontent.com/Washington-University/HCPpipelines/"
    "eee524bcf0a9168dbe569a87b4457415b3042619/global/templates/"
    "standard_mesh_atlases/resample_fsaverage"
)
_INPUTS = {
    "atlas.dlabel.nii": (
        f"{_COLELAB}/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_netassignments_LR.dlabel.nii",
        "ca8911cadf668702e35b32fa5fe5edcc65228e7c52f2c298fe069140a45b5cae",
    ),
    "left.surf.gii": (
        f"{_HCP}/fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii",
        "31987d139b6cdf1040188d1795bf23c213c57f8e84fb45f2c04823d996b0defc",
    ),
    "right.surf.gii": (
        f"{_HCP}/fs_LR-deformed_to-fsaverage.R.sphere.32k_fs_LR.surf.gii",
        "8c1f67fa8fb3024ad3b292be995d5c9bae07dc4dbdd53fbac48e511e1366553d",
    ),
}
_MESH_SIZES = dict(
    fsaverage3=642, fsaverage4=2562, fsaverage5=10242, fsaverage6=40962, fsaverage7=163842
)
_SOURCE_VERSION = hashlib.sha256(
    "".join(digest for _, digest in _INPUTS.values()).encode("ascii")
).hexdigest()[:16]


def _cache_dir() -> Path:
    home_cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return home_cache.expanduser().resolve() / "neuralreport" / "atlases"


def _download_inputs(directory: Path) -> None:
    for name, (url, sha256) in _INPUTS.items():
        try:
            with urlopen(url, timeout=15) as response:  # noqa: S310 (pinned HTTPS)
                payload = response.read(4 * 1024 * 1024 + 1)
        except OSError as exc:
            raise FileNotFoundError(
                f"Could not retrieve CAB-NP input {url}: {exc}"
            ) from exc
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError(f"CAB-NP input failed SHA-256 verification: {url}")
        (directory / name).write_bytes(payload)


def _load_fslr_labels(path: Path) -> dict[str, np.ndarray]:
    image = nib.load(str(path))
    if not isinstance(image, nib.Cifti2Image):
        raise ValueError("CAB-NP atlas is not a CIFTI image")
    header = image.header
    if not isinstance(header, nib.cifti2.Cifti2Header):
        raise ValueError("CAB-NP atlas has no CIFTI header")
    axis = header.get_axis(1)
    if not isinstance(axis, nib.cifti2.BrainModelAxis):
        raise ValueError("CAB-NP atlas has no brain model axis")
    values = np.asarray(image.get_fdata()).ravel().astype(np.int64)
    structures = {
        f"CIFTI_STRUCTURE_CORTEX_{hemi.upper()}": hemi for hemi in ("left", "right")
    }
    labels = {}
    for name, span, model in axis.iter_structures():
        if name in structures:
            full = np.zeros(int(model.nvertices[str(name)]), dtype=np.int64)
            full[np.asarray(model.vertex)] = values[span]
            labels[structures[name]] = full
    if labels.keys() != {"left", "right"}:
        raise ValueError("CAB-NP input must contain both cortical hemispheres")
    return labels


def _unit(vertices: np.ndarray) -> np.ndarray:
    magnitudes = np.linalg.norm(vertices, axis=1, keepdims=True)
    magnitudes[magnitudes == 0] = 1.0
    return vertices / magnitudes


def _generate_labels(mesh: str) -> np.ndarray:
    from nilearn.datasets import load_fsaverage

    try:
        target = load_fsaverage(mesh)["sphere"]
    except OSError as exc:
        raise FileNotFoundError(f"Could not retrieve geometry for {mesh}: {exc}") from exc
    with tempfile.TemporaryDirectory(prefix="neuralreport-cabnp-") as temp:
        directory = Path(temp)
        _download_inputs(directory)
        source_labels = _load_fslr_labels(directory / "atlas.dlabel.nii")
        result = []
        for hemi in ("left", "right"):
            source = nib.load(str(directory / f"{hemi}.surf.gii"))
            if not isinstance(source, nib.gifti.GiftiImage):
                raise ValueError(f"CAB-NP registration sphere is not GIFTI for {hemi}")
            source_sphere = np.asarray(source.agg_data("pointset"), dtype=np.float64)
            target_sphere = np.asarray(target.parts[hemi].coordinates, dtype=np.float64)
            if len(source_sphere) != len(source_labels[hemi]):
                raise ValueError(f"CAB-NP sphere and label counts differ for {hemi}")
            if target_sphere.shape != (_MESH_SIZES[mesh], 3):
                raise ValueError(f"Unexpected {mesh} geometry for {hemi}")
            _, indices = cKDTree(_unit(source_sphere)).query(_unit(target_sphere), k=1)
            result.append(source_labels[hemi][indices])
    return np.concatenate(result)


def load_labels(mesh: str) -> np.ndarray:
    """Materialize CAB-NP labels for one mesh in the local atlas cache."""
    if mesh == "fsaverage":
        mesh = "fsaverage7"
    if mesh not in _MESH_SIZES:
        raise FileNotFoundError(f"CAB-NP labels are not available for mesh {mesh!r}")
    directory = _cache_dir()
    name = f"cabnp-v1-{_SOURCE_VERSION}-{mesh}.hex"
    count = 2 * _MESH_SIZES[mesh]
    with _output.open_output_directory(Path(directory.anchor), directory) as fd:
        try:
            data = _output.read_bytes_at(fd, name, max_bytes=2 * count)
        except FileNotFoundError:
            labels = _generate_labels(mesh)
            if labels.shape != (count,) or np.any((labels < 0) | (labels > 12)):
                raise ValueError(f"Invalid CAB-NP labels generated for {mesh}") from None
            _output.write_text_at(fd, name, labels.astype(np.uint8).tobytes().hex())
            return labels.astype(int, copy=False)
    labels = np.frombuffer(bytes.fromhex(data.decode("ascii")), dtype=np.uint8)
    if labels.shape != (count,) or np.any(labels > 12):
        raise ValueError(f"Invalid cached CAB-NP labels for {mesh}: {directory / name}")
    return labels.astype(int)
