# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Participant-id helpers shared by the figures, plots, and report modules.

These are pure string/id utilities with no plotting dependencies, kept in a
matplotlib-free module so they can be imported at top level without pulling in
the (heavy) plotting stack.
"""

from __future__ import annotations

import typing as tp

if tp.TYPE_CHECKING:
    import pandas as pd
    import xarray


def _participant_set(scores: xarray.DataArray | None) -> set[str]:
    """Return the set of participant IDs present in *scores*, or an empty set."""
    if scores is None:
        return set()
    return set(scores.coords["subject"].values.tolist())


def _report_participants(
    decoding_scores: xarray.DataArray | None,
    encoding_scores: xarray.DataArray | None,
    events: pd.DataFrame | None,
) -> list[str]:
    """One participant ordering for scored and event-derived report panels."""
    participants = _participant_set(decoding_scores) | _participant_set(encoding_scores)
    if events is not None and "subject" in events:
        participants.update(str(s) for s in events["subject"].dropna().unique())
    return sorted(participants, key=_participant_sort_key)


def _participant_sort_key(participant_id: str) -> tuple[int, int, str]:
    """Natural sort key for participant IDs of the form ``"StudyName/N"``.

    Numeric suffixes (e.g. ``"Grootswagers2022Human/10"``) are ordered as
    integers so the sequence is 1, 2, 3 … rather than 1, 10, 11, 2 ….
    Non-numeric suffixes fall back to plain string comparison.
    """
    suffix = participant_id.split("/", 1)[-1] if "/" in participant_id else participant_id
    # (group, int_value, str_value): numeric suffixes sort before non-numeric,
    # numerically within each group.
    try:
        return (0, int(suffix), "")
    except ValueError:
        return (1, 0, suffix)


def _short_participant_labels(participant_ids: list[str]) -> list[str]:
    """Shorten participant identifiers for the per-study clickable legend.

    The study name prefix (e.g. ``"Grootswagers2022Human/"``) is stripped
    since the section is already scoped to one study, and purely numeric
    suffixes are zero-padded to a common width so sorted labels align
    visually (``"0" -> "00"``, ``"49" -> "49"``).  Non-numeric suffixes
    are left untouched beyond prefix stripping.
    """
    stripped = [s.split("/", 1)[-1] if "/" in s else s for s in participant_ids]
    if all(part.isdigit() for part in stripped) and stripped:
        width = max(2, max(len(p) for p in stripped))
        return [p.zfill(width) for p in stripped]
    return stripped


def _participant_short_id_map(participant_ids: list[str]) -> dict[str, str]:
    """Map each participant id to its short display label.

    Convenience wrapper over :func:`_short_participant_labels` for the common
    ``{participant_id: short_id}`` lookup used across the figure sections.
    """
    return dict(zip(participant_ids, _short_participant_labels(participant_ids)))
