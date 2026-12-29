# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re

import pandas as pd

from ..config import ConfigMapping
from .classify import RouteError


def source_atlas(events: pd.DataFrame, space: str) -> tuple[str, str] | None:
    """Find the declared atlas and parcel order for the selected fMRI space."""
    if not {"type", "spec"} <= set(events.columns):
        return None
    fmri = events.loc[events["type"] == "Fmri"]
    if "space" in fmri:
        fmri = fmri.loc[
            (fmri["space"] == space) | (fmri["space"].isna() & (space == "custom"))
        ]
    variants = set()
    for spec in fmri["spec"]:
        if isinstance(spec, dict):
            fields = spec
        elif isinstance(spec, str):
            fields = dict(part.split("=", 1) for part in spec.split("&") if "=" in part)
        else:
            fields = {}
        atlas = str(fields.get("atlas") or "").strip()
        parcel = str(fields.get("parcel") or "").strip() if atlas else ""
        variants.add((atlas, parcel))
    if not any(atlas for atlas, _ in variants):
        return None
    if len(variants) != 1:
        raise RouteError(
            "Selected fMRI recordings have inconsistent source parcellations."
        )
    return variants.pop()


def source_parcellation(
    declaration: tuple[str, str] | None, study_name: str
) -> ConfigMapping | None:
    """Resolve source parcel order independently of the display atlas."""
    if declaration is None:
        # Parcel order from the Gifford loader's HDF5 source
        if study_name.lower() == "gifford2025algonauts":
            return {"atlas": "schaefer_2018", "n_rois": 1000, "yeo_networks": 7}
        return None
    atlas, parcel = declaration
    if str(atlas).lower() not in ("schaefer18", "schaefer_2018"):
        return None
    match = re.fullmatch(r"(\d+)Par(7|17)Net", str(parcel))
    if match is None or int(match[1]) not in range(100, 1001, 100):
        raise RouteError(f"Unsupported Schaefer source parcel order {parcel!r}.")
    return {
        "atlas": "schaefer_2018",
        "n_rois": int(match[1]),
        "yeo_networks": int(match[2]),
    }
