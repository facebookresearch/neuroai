# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Results/events widget builders used by the report coordinator.

Holds the encoding/TRF grand-average-vs-participant comparison widget and the
per-participant events-browser helpers.
"""

from __future__ import annotations

import typing as tp
from pathlib import Path

from ..plots import _brain_comparison_html, _encoding_comparison_html
from ._common import _figure_section_url, _linked_panel_ids

if tp.TYPE_CHECKING:
    import pandas as pd


def _comparison_widget(
    report_figures: tp.Any | None,
    section: str,
    output_dir: Path,
    served_root: Path | None = None,
    *,
    fmri: bool,
    section_title: str,
    n_participants: int | None = None,
) -> str | None:
    """Build the encoding/TRF comparison widget from cached figure files.

    Renders *section* (``encoding`` or ``trf``) via :func:`_figure_section_url`
    — writing ``grand_average`` plus one ``<short_id>`` panel per scored participant
    into the colocated cache — then returns the grand-average-vs-participant
    comparison widget HTML (magnitude-collapsed topomaps for EEG/MEG, interactive
    brain-surface iframes for fMRI) linking to those cached files by URL.

    *n_participants* is the number of scored participants (the grand average's
    size); with exactly one, and its panel present, only that panel is shown.

    Returns ``None`` when no panels were produced (e.g. no scored participants or no
    projectable topomaps).  Raises when the cache is not under the served root.
    """
    dir_path, base_url = _figure_section_url(
        report_figures, section, output_dir, served_root
    )
    if base_url is None or dir_path is None:
        return None
    ext = ".html" if fmri else ".svg"
    has_grand_average = (dir_path / f"grand_average{ext}").is_file()
    if fmri and not has_grand_average:
        return None
    # Cached panel files are ``<short_id>.<ext>``; short IDs are zero-padded so a
    # plain sort reproduces participant order for the dropdown.
    short_ids, note = _linked_panel_ids(
        sorted(p.stem for p in dir_path.glob(f"*{ext}") if p.stem != "grand_average"),
        ext,
    )
    if not short_ids:
        return note or None
    entries = [{"short_id": s, "label": f"Participant {s}"} for s in short_ids]
    label = section_title.lower()
    widget = (
        _brain_comparison_html(
            short_ids[0],
            entries,
            base_url=base_url,
            label=label,
            n_participants=n_participants,
        )
        if fmri
        else _encoding_comparison_html(
            short_ids[0],
            entries,
            base_url=base_url,
            label=label,
            n_participants=n_participants,
            has_grand_average=has_grand_average,
        )
    )
    return note + widget


def _timeline_label(raw: str, fallback: str) -> str:
    """Turn a verbose timeline key into a compact dropdown label.

    Timeline identifiers look like
    ``Study:acquisition=None,extension=.fif,run=None,session=01,...``.  We keep
    only the distinguishing ``key=value`` pairs (session/run/acquisition/split/
    task) whose value is not ``None`` and render them as ``ses-01 run-02``.
    Falls back to ``fallback`` when nothing useful can be parsed.
    """
    if not raw:
        return fallback
    body = raw.split(":", 1)[1] if ":" in raw else raw
    abbr = {
        "session": "ses",
        "run": "run",
        "acquisition": "acq",
        "split": "split",
        "task": "task",
    }
    parts: list[str] = []
    for token in body.split(","):
        if "=" not in token:
            continue
        key, _, value = token.partition("=")
        key, value = key.strip(), value.strip()
        if key not in abbr or value in ("", "None"):
            continue
        parts.append(f"{abbr[key]}-{value}")
    return " ".join(parts) if parts else fallback


def _participant_timeline_events(
    events: pd.DataFrame,
    participant_id: str,
) -> list[tuple[str, pd.DataFrame]]:
    """Split one participant's events into per-timeline frames (all events).

    Returns an ordered list of ``(timeline_label, events_df)`` pairs - one per
    timeline the participant has - with each frame containing *all* of that
    timeline's events sorted by ``start`` (no time clipping, so durations are
    the true recorded values).  ``neuralset.events.viz.plot_events`` requires a
    single timeline, which is why each timeline is kept separate and selected
    via the timeline dropdown in the events browser.

    Parameters
    ----------
    events : pd.DataFrame
        Full events DataFrame.
    participant_id : str
        Full participant identifier (e.g. ``"Grootswagers2022Human/1"``).

    Returns
    -------
    list of (str, pd.DataFrame)
        One entry per timeline (empty when the participant has no usable events).
    """
    part = events[events["subject"] == participant_id]
    if part.empty or "type" not in part.columns:
        return []
    if "timeline" not in part.columns:
        return [("", part.sort_values("start"))]
    labels = list(dict.fromkeys(str(t) for t in part["timeline"].tolist()))
    out: list[tuple[str, pd.DataFrame]] = []
    for label in labels:
        df = part[part["timeline"].astype(str) == label].sort_values("start")
        if not df.empty:
            out.append((label, df))
    return out
