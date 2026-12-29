# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Spatial score maps averaged across the studies of an index matrix cell.

Each report's encoding section records its grand-average spatial scores
(:data:`neuralreport.figures.SPATIAL_FILE`): a head-normalized topomap grid for
scalp sensors, per-vertex fsaverage scores for fMRI, or every participant's
electrodes for intracranial recordings.  :func:`spatial_figure` averages them
(within each study first, so a study with several reports counts once) and
renders one figure into ``<output>/_overview/``, keyed by the source contents
so unchanged scores are never redrawn.
"""

import hashlib
import json
import logging
import os
import re
import stat
import time
import warnings
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from ._output import open_existing_directory, open_output_directory, write_text_at
from ._utils import metric_label

logger = logging.getLogger(__name__)

#: Folder of the output dir holding the index's own overview figures.
OVERVIEW_DIR_NAME = "_overview"

#: Bump when the rendering changes, so existing figures are redrawn.
_OVERVIEW_SCHEMA = 2

_KINDS = ("topomap", "surface", "electrodes")


def _load_spatial(path: Path) -> tuple[dict, str] | None:
    """Read a sidecar and hash the same bytes used by the renderer."""
    try:
        content = path.read_bytes()
        data = json.loads(content)
    except (OSError, ValueError) as exc:
        logger.warning("Skipping unreadable spatial scores %s: %s", path, exc)
        return None
    if not isinstance(data, dict) or data.get("kind") not in _KINDS:
        logger.warning("Skipping spatial scores of unknown kind in %s", path)
        return None
    return data, hashlib.sha256(content).hexdigest()


def _as_array(values: list) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _nanmean(stack: list[np.ndarray]) -> np.ndarray:
    # An all-NaN pixel (off every map) stays NaN without a RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.stack(stack), axis=0)


def _study_mean(by_study: dict[str, list[np.ndarray]]) -> np.ndarray:
    """Mean of the per-study means: each study weighs the same."""
    return _nanmean([_nanmean(arrays) for arrays in by_study.values()])


def _topomap_svg(grid: np.ndarray, metric: str) -> str:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle

    from .figures import _fig_to_svg
    from .plots.encoding import _HEAD_GRID_MARGIN

    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    vmax = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 1.0
    image = ax.imshow(
        grid,
        origin="lower",
        extent=(-_HEAD_GRID_MARGIN, _HEAD_GRID_MARGIN) * 2,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )
    image.set_clip_path(Circle((0, 0), 1, transform=ax.transData))
    theta = np.linspace(0, 2 * np.pi, 101)
    ax.plot(np.cos(theta), np.sin(theta), color="k", linewidth=1)
    ax.plot([-0.1, 0, 0.1], [0.995, 1.1, 0.995], color="k", linewidth=1)  # nose
    for side in (-1, 1):  # ears
        ears_x = side * np.array([0.99, 1.06, 1.06, 0.99])
        ax.plot(ears_x, [0.1, 0.08, -0.12, -0.15], color="k", linewidth=1)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.1, 1.15)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, shrink=0.8, label=metric)
    return _fig_to_svg(fig)


def _surface_html(values: np.ndarray, mesh: str, metric: str) -> str:
    from .figures._filedir import _wrap_html5_fragment
    from .plots import _fmri_surface_stat_html

    fragment = _fmri_surface_stat_html(np.nan_to_num(values), mesh=mesh, metric=metric)
    if "<svg" not in fragment:
        # The renderer reports failure as a note; never store that as the map.
        raise RuntimeError(f"surface map for {mesh} failed: {fragment}")
    return _wrap_html5_fragment(fragment)


def _electrodes_html(points: list[tuple[str, list]], metric: str) -> str:
    import plotly.graph_objects as go

    coords = np.array([p[:4] for _, p in points], dtype=float)
    vmax = float(np.nanmax(np.abs(coords[:, 3]))) or 1.0
    # Plotly embeds labels in an inline script and can render them as markup.
    fig = go.Figure(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers",
            text=[
                f"{escape(study)}: {value:.3f}"
                for (study, _), value in zip(points, coords[:, 3], strict=True)
            ],
            hoverinfo="text",
            marker={
                "size": 3,
                "color": coords[:, 3],
                "colorscale": "RdBu_r",
                "cmin": -vmax,
                "cmax": vmax,
                "colorbar": {"title": {"text": escape(metric)}},
            },
        )
    )
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        scene={
            "aspectmode": "data",
            **{a: {"visible": False} for a in ("xaxis", "yaxis", "zaxis")},
        },
    )
    return fig.to_html(full_html=True, include_plotlyjs="cdn")


def _render(kind: str, metric: str, payloads: list[tuple[str, dict]]) -> str:
    from .plots import _FSAVERAGE_HEMI_VERTICES, _coarsen_surface

    if kind == "electrodes":
        points = [(study, point) for study, p in payloads for point in p["points"]]
        return _electrodes_html(points, metric)
    by_study: dict[str, list[np.ndarray]] = {}
    if kind == "topomap":
        for study, p in payloads:
            grid = np.array([_as_array(row) for row in p["grid"]])
            by_study.setdefault(study, []).append(grid)
        return _topomap_svg(_study_mean(by_study), metric)
    mesh = min((p["mesh"] for _, p in payloads), key=_FSAVERAGE_HEMI_VERTICES.__getitem__)
    for study, p in payloads:
        values = _coarsen_surface(_as_array(p["values"]), p["mesh"], mesh)
        by_study.setdefault(study, []).append(values)
    return _surface_html(_study_mean(by_study), mesh, metric)


def _cached_figure(directory_fd: int, name: str) -> bool:
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Overview cache entry {name} is not a regular file")
    return True


def spatial_figure(
    output_dir: Path,
    sources: list[tuple[str, Path, str | None]],
    *,
    write_dir: Path | None = None,
) -> dict | None:
    """Average spatial scores from ``(study, sidecar path, scorer identity)``.

    The result includes the output-relative URL, presentation kind (image or
    HTML), map kind, metric, study count, and whether other metrics were
    excluded. Return ``None`` when no source is usable. For mixed inputs, the
    most common map kind and then the most common metric within it are used.
    Each study votes at most once per kind or metric, regardless of variants.
    """
    loaded = [
        (study, *source, scorer)
        for study, path, scorer in sources
        if scorer and (source := _load_spatial(path))
    ]
    if not loaded:
        return None
    kind_votes = {(study, data["kind"]) for study, data, _, _ in loaded}
    kind = Counter(value for _, value in sorted(kind_votes)).most_common(1)[0][0]
    compatible = [row for row in loaded if row[1]["kind"] == kind]
    metric_votes = {(study, scorer) for study, _, _, scorer in compatible}
    identity = Counter(scorer for _, scorer in sorted(metric_votes)).most_common(1)[0][0]
    selected = [
        (study, data, digest)
        for study, data, digest, scorer in compatible
        if scorer == identity
    ]
    # Keep render order and cache identity aligned, including electrode draw order.
    selected.sort(key=lambda source: (source[0], source[2]))
    mixed_metrics = len(selected) != len(compatible) or any(
        scorer is None for _, _, scorer in sources
    )
    if kind == "electrodes":
        # Coordinates alone do not identify a contact across report variants.
        # Keep the most complete payload per study; digest order breaks ties.
        per_study: dict[str, tuple[str, dict, str]] = {}
        for study, data, digest in selected:
            previous = per_study.get(study)
            if previous is None or len(data["points"]) > len(previous[1]["points"]):
                per_study[study] = (study, data, digest)
        selected = list(per_study.values())
    labels = [metric_label(str(data.get("metric") or "Score")) for _, data, _ in selected]
    metric = next((label for label in labels if label != "Score"), "Score")
    used = [(study, digest) for study, _, digest in selected]
    digest = hashlib.sha256(
        json.dumps([_OVERVIEW_SCHEMA, kind, identity, metric, used]).encode()
    ).hexdigest()
    name = f"{digest[:16]}.{'svg' if kind == 'topomap' else 'html'}"
    root = output_dir.resolve()
    dest_root = root if write_dir is None else write_dir.resolve()
    cached = False
    if dest_root != root:
        try:
            with open_existing_directory(root, root / OVERVIEW_DIR_NAME) as existing_fd:
                cached = _cached_figure(existing_fd, name)
        except FileNotFoundError:
            cached = False
    if not cached:
        with open_output_directory(
            dest_root, dest_root / OVERVIEW_DIR_NAME
        ) as directory_fd:
            if not _cached_figure(directory_fd, name):
                payloads = [(study, data) for study, data, _ in selected]
                write_text_at(directory_fd, name, _render(kind, metric, payloads))
    return {
        "url": f"{OVERVIEW_DIR_NAME}/{name}",
        "kind": "image" if kind == "topomap" else "html",
        "map": kind,
        "n_studies": len({study for study, _, _ in selected}),
        "metric": metric,
        "mixed_metrics": mixed_metrics,
    }


def prune_spatial_figures(output_dir: Path, referenced: set[str]) -> None:
    """Remove old generated figures after an offline index rebuild."""
    root = output_dir.resolve()
    directory = root / OVERVIEW_DIR_NAME
    if not directory.exists() and not directory.is_symlink():
        return
    cutoff = time.time() - 24 * 60 * 60
    with open_existing_directory(root, directory) as fd:
        for name in os.listdir(fd):
            if not re.fullmatch(r"[0-9a-f]{16}\.(svg|html)", name):
                continue
            if f"{OVERVIEW_DIR_NAME}/{name}" in referenced:
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                os.unlink(name, dir_fd=fd)
                logger.info("Removed stale overview figure %s", directory / name)
