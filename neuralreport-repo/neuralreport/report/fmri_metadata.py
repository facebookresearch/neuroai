# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Human-facing fMRI acquisition and representation metadata (no data loading)."""

from __future__ import annotations

import math
import re
import typing as tp

from ..config import StudyValidation
from ..router.defaults import resolve_mesh
from ._common import _fmri_mesh, _is_fmri

if tp.TYPE_CHECKING:
    import pandas as pd


def _positive(value: tp.Any) -> float | None:
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _mesh_label(mesh: str) -> str:
    name = "fsaverage7" if mesh == "fsaverage" else mesh
    try:
        _, count = resolve_mesh(name)
    except ValueError:
        return mesh
    return f"{name} ({count:,} vertices)"


def fmri_metadata_rows(
    validation: StudyValidation,
    events: pd.DataFrame | None = None,
    *,
    fallback_frequency: float | None = None,
) -> list[tuple[str, str]]:
    """Label native TR separately from resampling, projection and display mesh.

    Observed Fmri event rates win over declared metadata. Video/audio rows are
    never considered. The supplied frame is already in memory; this function
    must not open recordings, probe files, or invoke any extractor.
    """
    if not _is_fmri(validation):
        return []
    neuro = validation.neuro or {}
    meta = validation.fmri_meta
    query = neuro.get("query")
    recordings = None
    if events is not None and "type" in events:
        frame = events
        if query:
            from neuralset.events.utils import query_with_index

            try:
                frame = query_with_index(frame, query)
            except (ValueError, KeyError):
                frame = events
        recordings = frame[frame["type"] == "Fmri"]
    frequencies = []
    if recordings is not None and "frequency" in recordings:
        frequencies = [
            f for x in recordings["frequency"] if (f := _positive(x)) is not None
        ]
    frequencies = sorted({round(f, 12) for f in frequencies})
    if not frequencies:
        if meta is not None and (tr := _positive(meta.tr)) is not None:
            frequencies = [1 / tr]
        elif (f := _positive(fallback_frequency)) is not None:
            frequencies = [f]
    trs = sorted(1 / f for f in frequencies)
    rows = []
    if len(trs) == 1:
        rows.append(
            ("fMRI TR", f"{trs[0]:.3g} s (BOLD sampling: {frequencies[0]:.3g} Hz)")
        )
    elif trs:
        if len(trs) <= 3:
            label = ", ".join(f"{t:.3g} s" for t in trs)
        else:
            label = f"{trs[0]:.3g}–{trs[-1]:.3g} s"
        rows.append(("fMRI TR", label + " (varies across recordings)"))
    else:
        rows.append(("fMRI TR", "Not available"))
    analysis = _positive(neuro.get("frequency"))
    if analysis is not None and (
        not frequencies
        or any(not math.isclose(analysis, f, rel_tol=1e-6) for f in frequencies)
    ):
        rows.append(
            (
                "Analysis sampling rate",
                f"{analysis:.3g} Hz (resampled BOLD, not acquisition TR)",
            )
        )
    spaces = []
    if recordings is not None and "space" in recordings:
        spaces = sorted({str(s) for s in recordings["space"].dropna() if str(s)})
    if not spaces and isinstance(query, str):
        match = re.search(r"\bspace\s*==\s*(['\"])(.*?)\1", query)
        if match:
            spaces = [match.group(2)]
    if not spaces and neuro.get("from_space") not in (None, "auto"):
        spaces = [str(neuro["from_space"])]
    if spaces:
        rows.append(("BOLD source space", ", ".join(spaces)))
    projection = neuro.get("projection") or {}
    name = projection.get("name")
    mesh = None
    if name == "AtlasProjector":
        atlas = str(projection.get("atlas") or "Unspecified atlas")
        count = (projection.get("atlas_kwargs") or {}).get("n_rois")
        if count is None and meta is not None:
            count = meta.n_vertices
        count = _positive(count)
        if atlas.lower() == "schaefer_2018":
            label = "Schaefer-2018"
            label += (
                f" ({int(count)} cortical parcels)"
                if count is not None
                else " (cortical parcels; count not specified)"
            )
        else:
            label = atlas.replace("_", " ")
            if count is not None:
                label += f" ({int(count)} parcels)"
        rows.append(("Projection", label))
    elif name == "SurfaceProjector":
        mesh = str(
            projection.get("mesh")
            or (meta.space if meta is not None else "")
            or "Unspecified surface"
        )
        rows.append(("Projection", _mesh_label(mesh)))
    elif name:
        rows.append(("Projection", str(name)))
    else:
        rows.append(("Projection", "Native feature space (unprojected)"))
    display = _fmri_mesh(validation)
    if not name and meta is not None and meta.parcellation is not None:
        parcels = meta.parcellation
        rows.append(
            (
                "Source parcellation",
                f"Schaefer-2018 ({parcels.n_rois:,} cortical parcels; Yeo-{parcels.yeo_networks} order)",
            )
        )
        if display:
            rows.append(
                (
                    "Display surface",
                    _mesh_label(display) + " — display only; parcel scores unchanged",
                )
            )
    if (
        display
        and name in ("AtlasProjector", "SurfaceProjector")
        and display != mesh
        and (
            name != "AtlasProjector"
            or str(projection.get("atlas", "")).lower() == "schaefer_2018"
        )
    ):
        rows.append(
            (
                "Display surface",
                _mesh_label(display) + " — display only; parcel scores unchanged"
                if name == "AtlasProjector"
                else _mesh_label(display),
            )
        )
    # Stimulus rates are task-local and explicitly named, never confused with TR.
    event_type = validation.event_type
    if (
        events is not None
        and event_type in ("Video", "Audio")
        and "type" in events
        and "frequency" in events
    ):
        selected = events[events["type"] == event_type]
        rates = sorted(
            {f for x in selected["frequency"] if (f := _positive(x)) is not None}
        )
        if rates:
            unit = "fps" if event_type == "Video" else "Hz"
            label = (
                ", ".join(f"{f:g} {unit}" for f in rates)
                if len(rates) <= 3
                else f"{rates[0]:g}–{rates[-1]:g} {unit}"
            )
            rows.append(
                (
                    "Video frame rate" if event_type == "Video" else "Audio sample rate",
                    label,
                )
            )
        feature = validation.extractor or {}
        pooled = feature.get("name") == "ToStatic"
        if pooled:
            feature = feature.get("extractor") or {}
        if (rate := _positive(feature.get("frequency"))) is not None:
            rows.append(
                (
                    "Feature sampling rate",
                    f"{rate:g} Hz" + (" (before clip pooling)" if pooled else ""),
                )
            )
    return rows
