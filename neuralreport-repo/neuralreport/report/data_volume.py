# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Data Volume section: training-example counts, duration, and disk usage."""

from __future__ import annotations

import logging
import os
import time
import typing as tp
from pathlib import Path

import numpy as np

from .._utils import dir_size, human_bytes
from ..config import StudyValidation
from ..template import fragment_template

logger = logging.getLogger(__name__)

if tp.TYPE_CHECKING:
    import pandas as pd

#: Data-volume intro list. Autoescaping: ``target`` is escaped; the counts are
#: pre-formatted strings/ints. Literal ``&times;`` in the template text is left
#: intact (autoescape only touches ``{{ ... }}`` values, not template literals).
_INTRO_TMPL = fragment_template(
    "<ul>"
    "<li><strong>Target event (example unit):</strong> {{ target }}</li>"
    "<li><strong>Total examples:</strong> {{ n_total }} "
    "across {{ n_participants }} participant(s)</li>"
    "{% if duration %}"
    "<li><strong>Total duration:</strong> {{ duration }}</li>"
    "{% endif %}"
    "{% if n_vertices %}"
    "<li><strong>Features per example ({{ unit_plural }}):</strong> {{ n_vertices }}</li>"
    "<li><strong>Per-participant data matrix (mean):</strong> "
    "~{{ mean_per_part }} examples &times; {{ n_vertices }} {{ unit_plural }}</li>"
    "{% endif %}"
    "</ul>"
)

#: Disk-usage block. ``study_path`` and each folder ``name`` are escaped; the
#: human-readable sizes are pre-formatted.
_DISK_USAGE_TMPL = fragment_template(
    "<h4>Disk usage</h4>"
    '<p style="color:var(--color-foreground-secondary); margin:0 0 0.4em;">'
    "Study path: <code>{{ study_path }}</code></p>"
    '<p style="margin:0 0 0.4em;"><strong>Total on disk:</strong> '
    "{{ total_human }} across {{ n_folders }} folder(s)</p>"
    '<details style="margin-top:0.5em;">'
    '<summary style="cursor:pointer;">Per-folder breakdown</summary>'
    '<table class="table table-sm table-striped table-bordered" '
    'style="width:auto; margin-top:0.5em;"><thead class="table-dark"><tr>'
    "<th>Folder</th><th>Size</th></tr></thead><tbody>"
    "{% for name, size_human in sized %}"
    "<tr><td><code>{{ name }}</code></td>"
    '<td style="text-align:right;">{{ size_human }}</td></tr>'
    "{% endfor %}</tbody></table></details>"
)


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``Hh Mm Ss`` (omitting empty leaders)."""
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def _total_recording_seconds(events: pd.DataFrame) -> float | None:
    """Total recording time across timelines, as the summed per-timeline span.

    Each timeline (or participant, when timelines are absent) contributes
    ``max(stop) - min(start)``; ``stop`` is derived from ``start + duration``
    when a ``stop`` column is unavailable.  Returns ``None`` when no usable
    timing is present.
    """
    import pandas as pd

    cols = events.columns
    if "start" not in cols:
        return None
    start = pd.to_numeric(events["start"], errors="coerce")
    stop = (
        pd.to_numeric(events["stop"], errors="coerce")
        if "stop" in cols
        else pd.Series(np.nan, index=events.index)
    )
    if "duration" in cols:
        stop = stop.fillna(start + pd.to_numeric(events["duration"], errors="coerce"))
    stop = stop.fillna(start)
    frame = pd.DataFrame({"start": start, "stop": stop})
    grp = "timeline" if "timeline" in cols else "subject" if "subject" in cols else None
    try:
        if grp is not None:
            frame[grp] = events[grp].values
            g = frame.groupby(grp)
            total = float((g["stop"].max() - g["start"].min()).sum())
        else:
            total = float(frame["stop"].max() - frame["start"].min())
    except Exception:
        logger.debug("recording-duration aggregation failed", exc_info=True)
        return None
    if not np.isfinite(total) or total <= 0:
        return None
    return total


#: Schema version for the persisted ``disk_usage`` block (bump on shape change).
_DISK_USAGE_SCHEMA = 0


def _disk_usage_from_cache(
    study_path: Path, cache: dict[str, tp.Any] | None
) -> list[tuple[str, int]] | None:
    """Return ``[(folder, bytes), ...]`` from a persisted block, or ``None``.

    Only reused when the block is for *this same* ``study_path`` and matches the
    current schema; any shape mismatch falls through to a fresh walk.
    """
    if (
        not cache
        or type(cache.get("schema")) is not int
        or cache["schema"] != _DISK_USAGE_SCHEMA
    ):
        return None
    if cache.get("study_path") != str(study_path):
        return None
    folders = cache.get("folders")
    if not isinstance(folders, list):
        return None
    try:
        return [(str(f["name"]), int(f["size_bytes"])) for f in folders]
    except (KeyError, TypeError, ValueError):
        return None


def _build_disk_usage_html(
    study_path: Path | None,
    *,
    cache: dict[str, tp.Any] | None = None,
    out: dict[str, tp.Any] | None = None,
) -> str:
    """On-disk size for the study dir: a one-line total plus a collapsed
    per-folder breakdown (largest first).  Empty string if no subfolders.

    Sizing a large study tree over NFS is the dominant cost of this section, so
    the result is cacheable.  When *cache* holds a prior ``disk_usage`` block for
    this same ``study_path``, the walk is skipped and the breakdown is rendered
    from it (and carried forward into *out* unchanged).  Otherwise the folders
    are walked fresh and, when *out* is given, the freshly computed block is
    written into it in place for the caller to persist in the summary sidecar.
    Callers force a recompute simply by passing ``cache=None`` (e.g. on a
    ``--mode force`` run).
    """
    if study_path is None:
        return ""
    study_path = Path(study_path)

    sized = _disk_usage_from_cache(study_path, cache)
    if sized is not None:
        # Cache hit: no walk; carry the block forward untouched.
        if out is not None:
            out.clear()
            out.update(cache or {})
    else:
        if not study_path.is_dir():
            return ""
        try:
            subdirs = [
                e for e in os.scandir(study_path) if e.is_dir(follow_symlinks=False)
            ]
        except OSError:
            return ""
        if not subdirs:
            return ""
        sized = sorted(
            ((e.name, dir_size(Path(e.path))) for e in subdirs),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if out is not None:
            out.clear()
            out.update(
                {
                    "schema": _DISK_USAGE_SCHEMA,
                    "study_path": str(study_path),
                    "computed_at": time.time(),
                    "total_bytes": sum(size for _, size in sized),
                    "folders": [
                        {"name": name, "size_bytes": size} for name, size in sized
                    ],
                }
            )

    if not sized:
        return ""
    total = sum(size for _, size in sized)

    return _DISK_USAGE_TMPL.render(
        study_path=str(study_path),
        total_human=human_bytes(total),
        n_folders=len(sized),
        sized=[(name, human_bytes(size)) for name, size in sized],
    )


def _feature_unit(validation: StudyValidation) -> str:
    """The noun for one fMRI feature, inferred from the neuro front-end.

    ``"region"`` for a parcellation (``AtlasProjector``), ``"vertex"`` for a
    surface projection (``SurfaceProjector``), otherwise ``"voxel"`` for a
    volume.  Falls back to the analysis space when no projection is declared
    (an ``fsaverage*`` space is surface vertices).
    """
    proj = (validation.neuro or {}).get("projection")
    proj = proj if isinstance(proj, dict) else {}
    name = proj.get("name")
    if name == "AtlasProjector":
        return "region"
    if name == "SurfaceProjector":
        return "vertex"
    if validation.fmri_meta is not None and validation.fmri_meta.parcellation is not None:
        return "region"
    space = validation.fmri_meta.space if validation.fmri_meta is not None else None
    if space and str(space).lower().startswith("fsaverage"):
        return "vertex"
    return "voxel"


def _build_data_volume_html(
    validation: StudyValidation,
    events: pd.DataFrame,
    study_path: Path | None = None,
    *,
    disk_cache: dict[str, tp.Any] | None = None,
    disk_out: dict[str, tp.Any] | None = None,
) -> str:
    """Summarise how much data the model trains on.

    Reports the number of training examples (target-type events) overall and
    per participant, the total recording duration, the number of runs/timelines
    per participant, and -- for fMRI -- the number of features (vertices) per
    example so the per-participant data matrix size is visible at a glance.  All
    counts are derived from the loaded events, so they reflect the active
    ``--query``.  When ``study_path`` is given, a per-folder disk-usage table
    is appended.

    Parameters
    ----------
    validation : StudyValidation
        Declarative validation config (provides the target ``event_type`` and,
        for fMRI, ``fmri_meta.n_vertices``).
    events : pandas.DataFrame
        Loaded events for the queried timelines.
    study_path : Path or None
        Root folder of the study data; when provided, its immediate subfolders
        are sized and reported as a disk-usage table.
    """
    if events is None or "type" not in events.columns:
        return ""
    import pandas as pd

    target = validation.event_type
    tgt = events[events["type"] == target]
    if tgt.empty:
        return ""

    has_participant = "subject" in tgt.columns
    n_total = len(tgt)
    n_participants = int(tgt["subject"].nunique()) if has_participant else 1
    n_vertices = (
        validation.fmri_meta.n_vertices if validation.fmri_meta is not None else None
    )
    if (
        validation.fmri_meta is not None
        and validation.fmri_meta.parcellation is not None
        and validation.neuro.get("projection") is None
    ):
        n_vertices = validation.fmri_meta.parcellation.n_rois
    total_seconds = _total_recording_seconds(events)
    unit = _feature_unit(validation)
    unit_plural = {"vertex": "vertices"}.get(unit, f"{unit}s")

    parts: list[str] = [
        _INTRO_TMPL.render(
            target=str(target),
            n_total=f"{n_total:,}",
            n_participants=n_participants,
            duration=(
                _format_duration(total_seconds) if total_seconds is not None else None
            ),
            n_vertices=f"{n_vertices:,}" if n_vertices is not None else None,
            mean_per_part=(
                f"{n_total // max(n_participants, 1):,}"
                if n_vertices is not None
                else None
            ),
            unit_plural=unit_plural,
        )
    ]

    if has_participant:
        rows: list[dict[str, tp.Any]] = []
        for part, sub in tgt.groupby("subject"):
            if "timeline" in sub.columns:
                n_runs = int(sub["timeline"].nunique())
            else:
                entity_cols = [c for c in ("session", "run") if c in sub.columns]
                n_runs = (
                    int(sub.drop_duplicates(subset=entity_cols).shape[0])
                    if entity_cols
                    else 1
                )
            rows.append(
                {
                    "participant": str(part),
                    "runs / timelines": n_runs,
                    "examples": len(sub),
                }
            )
        vol_df = pd.DataFrame(rows)

        def _vol_table(df: pd.DataFrame) -> str:
            table = df.to_html(
                index=False,
                classes="table table-sm table-striped table-hover table-bordered",
                border=0,
            )
            table = table.replace("<thead>", '<thead class="table-dark">')
            return (
                '<div style="overflow-x: auto; max-width: 100%; display: block;">'
                f"{table}</div>"
            )

        # Only a short preview is shown inline; the full per-participant list can
        # be long (hundreds of participants), so it goes in an expandable block.
        preview_n = 5
        parts.append(_vol_table(vol_df.head(preview_n)))
        if len(vol_df) > preview_n:
            parts.append(
                '<details style="margin-top:0.5em;">'
                '<summary style="cursor:pointer;">'
                f"Show all {len(vol_df)} participants</summary>"
                f"{_vol_table(vol_df)}</details>"
            )

    disk_html = _build_disk_usage_html(study_path, cache=disk_cache, out=disk_out)
    if disk_html:
        parts.append(disk_html)

    return "\n".join(parts)
