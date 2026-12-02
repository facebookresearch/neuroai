# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Study overview section (lead description + key-facts table)."""

from __future__ import annotations

import logging
import typing as tp

from markupsafe import Markup

from ..config import StudyValidation
from . import _common
from .fmri_metadata import fmri_metadata_rows
from .task_events import task_event_summary_html

logger = logging.getLogger(__name__)

if tp.TYPE_CHECKING:
    import pandas as pd

    from neuralset.events import study


def _build_overview_html(
    study_cls: type[study.Study],
    validation: StudyValidation,
    events: pd.DataFrame | None,
    analyzed_participants: list[str] | None = None,
) -> str:
    """High-level study overview: lead description plus a key-facts table.

    A compact MOABB/eegdash-style key-facts table so a reader immediately sees
    what kind of study this is.
    """
    info = study_cls._info
    # Values are plain text (autoescaped by _kv_table); rows carrying real HTML
    # use markupsafe.Markup so only the literal tags survive escaping.
    rows: list[tuple[str, str]] = []

    modality = _common._modality_label(study_cls, validation)
    fmri = _common._is_fmri(validation)
    if fmri and validation.fmri_meta is not None and validation.fmri_meta.device:
        modality = f"{modality} ({validation.fmri_meta.device})"
    if modality:
        rows.append(("Modality", modality))
    if fmri:
        rows.extend(
            fmri_metadata_rows(
                validation,
                events,
                fallback_frequency=info.frequency if info is not None else None,
            )
        )

    # Sensor montage + channel count for EEG/MEG-type recordings (not fMRI).
    # The count comes from the dataset's recorded data shape (channels first).
    if not fmri and modality:
        if validation.montage:
            rows.append(("Montage", validation.montage))
        if info is not None and info.data_shape:
            ch_label = (
                "Electrodes"
                if "EEG" in modality
                else "Sensors"
                if "MEG" in modality
                else "Channels"
            )
            rows.append((ch_label, str(info.data_shape[0])))

    n_analyzed: int | None = None
    if analyzed_participants:
        n_analyzed = len(analyzed_participants)
    elif events is not None and "subject" in getattr(events, "columns", []):
        try:
            n_analyzed = int(events["subject"].nunique())
        except Exception:
            logger.debug("subject-count probe failed for events frame", exc_info=True)
            n_analyzed = None
    if info is not None and info.num_subjects:
        part = f"{info.num_subjects} in dataset"
        if n_analyzed is not None and n_analyzed != info.num_subjects:
            part += f" ({n_analyzed} analyzed)"
        rows.append(("Participants", part))
    elif n_analyzed is not None:
        rows.append(("Participants", f"{n_analyzed} analyzed"))

    if info is not None and info.num_timelines:
        rows.append(("Sessions / timelines", str(info.num_timelines)))
    if not fmri and info is not None and info.frequency:
        rows.append(("Sampling rate", f"{info.frequency:g} Hz"))

    stim = (validation.event_type or "").strip()
    feat = _common._feature_model_label(validation)
    if stim and feat:
        rows.append(
            (
                "Stimulus / target",
                Markup("{} \u2014 features from <code>{}</code>").format(stim, feat),
            )
        )
    elif stim:
        rows.append(("Stimulus / target", stim))
    elif feat:
        rows.append(
            ("Stimulus / target", Markup("features from <code>{}</code>").format(feat))
        )

    population = _common._population_label(events)
    if population:
        rows.append(("Population", population))

    if study_cls.aliases:
        rows.append(("Also known as", ", ".join(study_cls.aliases)))
    if url := study_cls.url:
        link = (
            Markup('<a href="{}">{}</a>').format(url, url)
            if _common._web_link(url)
            else url
        )
        rows.append(("Dataset URL", link))
    if study_cls.licence:
        rows.append(("Licence", study_cls.licence))

    lead = (validation.description or study_cls.description or "").strip()
    parts: list[str] = []
    if lead:
        parts.append(
            Markup('<p style="font-size:1.05em; margin:0 0 1em;">{}</p>').format(lead)
        )
    if (
        study_cls.description
        and validation.description
        and study_cls.description.strip() != lead
    ):
        rows.append(("Dataset", study_cls.description.strip()))
    parts.append(_common._kv_table(rows))
    event_summary = task_event_summary_html(validation, events)
    if event_summary:
        parts.append(event_summary)
    return "\n".join(parts)
