# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Task-local source labels and analysis purpose, without fitting or file reads."""

import pandas as pd
from markupsafe import Markup

from ..config import StudyValidation
from ..transforms import DescriptionToWord, normalize_label
from ._common import _kv_table, _resolve_metric

_MAX_LISTED_LABELS = 10


def _text_values(frame: pd.DataFrame, fields: list[str]) -> tuple[pd.Series, list[str]]:
    """Vectorized first-nonempty fallback selection; mirrors DescriptionToWord."""
    values = pd.Series("", index=frame.index, dtype=object)
    used = []
    for field in fields:
        if field not in frame:
            continue
        candidates = frame[field].fillna("").astype(str).str.strip()
        take = values.eq("") & candidates.ne("")
        if take.any():
            values.loc[take] = candidates.loc[take]
            used.append(field)
    return values, used


def task_event_summary_html(
    validation: StudyValidation, events: pd.DataFrame | None
) -> str:
    """Explain Stimulus/Action labels and distinguish classification from embeddings.

    Counts describe the selected source-event frame, not final scored epochs.
    Source text normalization follows the configured description transform,
    so the list names the categories actually embedded (not synthetic words
    accidentally presented as text stimuli). No analysis object is constructed.
    """
    if events is None or "type" not in events:
        return ""
    description = next(
        (
            t
            for t in validation.events_transforms or []
            if t.get("name") == "DescriptionToWord"
        ),
        None,
    )
    source_type = (
        description.get("trigger_event", "Stimulus")
        if description
        else validation.event_type
    )
    if source_type not in ("Stimulus", "Action"):
        return ""
    frame = events.loc[events["type"] == source_type].reset_index(drop=True)
    if frame.empty:
        return ""
    extractor = validation.extractor or {}
    if description:
        configured = str(description.get("description_field", "description"))
        fields = [
            configured,
            *(f for f in DescriptionToWord._FALLBACK_FIELDS if f != configured),
        ]
        labels, used = _text_values(frame, fields)
        normalizes = description.get("normalize", True)
        if normalizes:
            mapping = {s: normalize_label(s) for s in labels.unique()}
            labels = labels.map(mapping)
        field_label = configured + " (fallbacks: " + ", ".join(fields[1:]) + ")"
        directions = []
        if validation.encoding is not None:
            directions.append("Encoding")
        if validation.decoding is not None:
            directions.append("decoding" if directions else "Decoding")
        purpose = "/".join(directions) or "Analysis"
        meaning = (
            f"{purpose} of synthetic text embeddings of the {source_type} descriptions "
            "(i.e., not presented word stimuli or label classification)."
        )
    elif extractor.get("name") == "LabelEncoder":
        configured_fields = extractor.get("event_field", "code")
        fields = (
            [configured_fields]
            if isinstance(configured_fields, str)
            else list(configured_fields)
        )
        if not fields or any(field not in frame for field in fields):
            labels = pd.Series("", index=frame.index, dtype=object)
            used = []
        elif len(fields) == 1:
            labels, used = _text_values(frame, fields)
        else:
            complete = frame[fields].notna().all(axis=1)
            labels = frame[fields].astype(str).agg(" | ".join, axis=1).where(complete, "")
            used = fields
        field_label = " + ".join(fields)
        meaning = "Label classification: neural signal → categorical label"
        if validation.decoding is not None:
            meaning += f" ({_resolve_metric(validation.decoding, validation)})"
        meaning += "."
        normalizes = False
    else:
        fields = ["description", "state", "code", "label"]
        labels, used = _text_values(frame, fields)
        field_label = ", ".join(used) or "Not available"
        meaning = "Source-event labels; see this task's effective configuration for the analysis target."
        normalizes = False
    # Sort labels first, then stably rank by frequency so ties have a
    # deterministic alphabetical order independent of source row order.
    counts = (
        labels[labels.ne("")]
        .value_counts()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    rows: list[tuple[str, str]] = [
        ("Source event type", str(source_type)),
        ("Source event occurrences", f"{len(frame):,}"),
        ("Distinct label categories", str(len(counts))),
        ("Label field", field_label),
        ("Analysis purpose", meaning),
    ]
    if used and description:
        rows.append(("Fields used in this cohort", ", ".join(used)))
    missing = int(labels.eq("").sum())
    if missing:
        rows.append(("Missing/empty labels", f"{missing:,} source events"))
    if counts.size:
        top = counts.iloc[:_MAX_LISTED_LABELS]
        items = Markup("").join(
            Markup("<li><code>{}</code> — {:,} events</li>").format(
                str(label), int(count)
            )
            for label, count in top.items()
        )
        heading = (
            f"Top {_MAX_LISTED_LABELS} of {len(counts)} labels"
            if counts.size > _MAX_LISTED_LABELS
            else "Labels (most frequent first)"
        )
        rows.append(
            (heading, Markup('<ul class="task-event-labels">{}</ul>').format(items))
        )
        if counts.size > _MAX_LISTED_LABELS:
            rows.append(
                (
                    "Remaining labels",
                    f"{len(counts) - _MAX_LISTED_LABELS} categories; inspect the Events browser for the full set.",
                )
            )
    note = "Counts are source events in the selected cohort, before task transforms, onset deduplication and epoch eligibility checks—not final scored sample counts."
    if normalizes:
        note += " Listed labels use the configured text normalization; machine-label separators are converted to spaces."
    return str(
        Markup(
            '<div class="task-event-summary"><h3>Event labels and analysis</h3>{}<p class="task-provenance">{}</p></div>'
        ).format(Markup(_kv_table(rows)), note)
    )
