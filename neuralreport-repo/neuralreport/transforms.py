# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""neuralreport-local :class:`~neuralset.EventsTransform` subclasses.

These live in ``neuralreport`` rather than ``neuralset`` because they encode
report-routing policy, not general neuralset primitives:

* :class:`DescriptionToWord` -- turn a study's categorical trigger into a
  synthetic ``Word`` so the shared word-decoding chain applies.
* :class:`DropDuplicateOnsets` -- narrow the trigger mask to one unambiguous
  event per ``(type, timeline, start)`` so the ``Segmenter``'s collision guard
  does not reject studies whose triggers pile onto a shared onset.
* :class:`FilterCategoricalEvents` -- remove ignored or unlabelled code triggers.
* :class:`FilterReadingEvents` -- exclude explicitly non-reading Text/Sentence
  annotations before their static reading analysis.

Step-name resolution is a global exca discriminated-subclass registry
(``exca.steps.Step``, ``discriminator_key="name"``), so importing this module
before a chain is built is enough for ``{"name": "DescriptionToWord"}`` /
``{"name": "DropDuplicateOnsets"}`` to resolve. :mod:`neuralreport.builders`
imports it in ``_build_events_transforms`` so the router-emitted config resolves
to the classes below.
"""

import logging
import re
import typing as tp

import numpy as np
import pandas as pd
import pydantic

import neuralset as ns

logger = logging.getLogger(__name__)

# camelCase boundary: a lowercase/digit followed by an uppercase letter (NonTarget,
# rightHand) -- split with a space so each part tokenizes to its own spaCy vector.
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# separators that join multi-word machine labels (left_hand, palmar-grasp, a/b).
_LABEL_SEPARATORS = re.compile(r"[_/\\\-.]+")
_LABEL_WS = re.compile(r"\s+")


def normalize_label(text: str) -> str:
    """Turn a machine label into spaCy-embeddable words.

    ``SpacyEmbedding`` averages the *token* vectors of ``nlp(text)``; an
    underscored / camelCase / hyphenated label (``"left_hand"``, ``"NonTarget"``,
    ``"palmar-grasp"``) is a single out-of-vocabulary token, so its vector is
    **all zeros** -- the description target degenerates. Splitting on separators
    + camelCase boundaries (``"left hand"``, ``"Non Target"``, ``"palmar grasp"``)
    lets each word contribute its GloVe vector, restoring the semantic contrast
    the decode needs.
    """
    text = _LABEL_SEPARATORS.sub(" ", text)
    text = _CAMEL_BOUNDARY.sub(" ", text)
    return _LABEL_WS.sub(" ", text).strip()


def categorical_code_mask(codes: pd.Series) -> pd.Series:
    """Finite numeric class codes, excluding nulls and the -100 ignore marker."""
    valid = codes.notna()
    numeric = codes.loc[valid].astype(float)
    valid.loc[valid] = numeric.ne(-100) & np.isfinite(numeric)
    return valid


class FilterCategoricalEvents(ns.events.EventsTransform):
    """Remove unlabeled code triggers; preserve recordings and other event types."""

    event_type: str

    @staticmethod
    def filter(events: pd.DataFrame, event_type: str) -> pd.DataFrame:
        trigger = events["type"].eq(event_type)
        keep = ~trigger
        if trigger.any():
            if "code" not in events:
                raise ValueError("Categorical triggers require a code column.")
            keep.loc[trigger] = categorical_code_mask(events.loc[trigger, "code"])
        return events.loc[keep].copy()

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        return self.filter(events, self.event_type)


class FilterReadingEvents(ns.events.EventsTransform):
    """Keep read/unspecified Text and Sentence targets; preserve other event types."""

    @staticmethod
    def filter(events: pd.DataFrame) -> pd.DataFrame:
        if "modality" not in events:
            return events.copy()
        text = events["type"].isin(("Sentence", "Text"))
        reading = events["modality"].isna() | events["modality"].eq("read")
        return events.loc[~text | reading].copy()

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        return self.filter(events)


class DescriptionToWord(ns.events.EventsTransform):
    """Emit a synthetic ``Word`` event per trigger event, ``text`` = its description.

    Turns each trial's *categorical* trigger event (default ``Stimulus``, which
    carries a free-text ``description`` plus an int ``code``) into a co-located
    synthetic ``Word`` event whose ``text`` is that description. The unchanged
    ``SpacyEmbedding`` extractor (which is locked to ``Word.text``) can then embed
    the description, so a ``SlidingWindow`` decode chain can recover the trial's
    semantics from the neural epoch -- exactly the word-decoding shape, but for
    studies whose "stimulus" is a BCI/motor-imagery cue, an ERP target/non-target
    label, etc. rather than a heard/read word.

    Parameters
    ----------
    trigger_event : str, default="Stimulus"
        Event type whose rows are converted (``"Action"`` for motor studies). Each
        such row gets a co-located ``Word`` event (same ``start`` / ``duration`` /
        ``timeline``).
    description_field : str, default="description"
        Field read for the word ``text``. Tries this first, then a small fallback
        list (``description`` -> ``state`` -> ``code`` -> ``label``), so it also
        works for events that carry a constrained ``state`` label instead of free
        text.
    keep_trigger : bool, default=True
        Keep the original trigger rows in the table; the Segmenter triggers on the
        synthetic ``Word`` regardless.
    normalize : bool, default=True
        Split machine labels into spaCy-embeddable words via
        :func:`normalize_label` -- e.g. ``"left_hand" -> "left hand"`` so the
        ``SpacyEmbedding`` target is a real (non-zero) GloVe vector. The
        non-naturalistic BCI/ERP labels are overwhelmingly ``snake_case`` /
        ``CamelCase``, so without this most of them embed to the zero vector.
    """

    trigger_event: str = "Stimulus"
    description_field: str = "description"
    keep_trigger: bool = True
    normalize: bool = True

    _FALLBACK_FIELDS: tp.ClassVar[tuple[str, ...]] = (
        "description",
        "state",
        "code",
        "label",
    )

    def _text_of(self, row: pd.Series) -> str:
        """The description string for a trigger row, trying the configured field
        then the fallbacks; empty / missing values become ``""`` (dropped
        downstream)."""
        fields = (
            self.description_field,
            *(f for f in self._FALLBACK_FIELDS if f != self.description_field),
        )
        for field in fields:
            if field in row and pd.notna(row[field]) and str(row[field]).strip():
                text = str(row[field]).strip()
                return normalize_label(text) if self.normalize else text
        return ""

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        is_trig = (events["type"] == self.trigger_event).to_numpy()
        if not is_trig.any():
            return events.reset_index(drop=True)
        trig = events.loc[is_trig].copy()
        words = trig.copy()
        words["type"] = "Word"
        if "modality" in words.columns:
            words["modality"] = None
        words["text"] = [self._text_of(r) for _, r in trig.iterrows()]
        # spaCy en_core_web_md; the descriptions are English labels.
        words["language"] = "en"
        # Word.text must be non-empty (BaseText enforces min_length=1).
        words = words[words["text"].astype(str).str.len() > 0]
        kept = events if self.keep_trigger else events.loc[~is_trig]
        out = pd.concat([kept, words], ignore_index=True)
        return out.sort_values("start").reset_index(drop=True)


class DropDuplicateOnsets(ns.events.EventsTransform):
    """Drop trigger events that collide on ``(type, timeline, start)``, keeping the first.

    The neuralset ``Segmenter`` rejects two triggers of the same type starting at
    the same time on the same timeline (``neuralset.segments``: *"N triggers of the
    same type start at the same time on the same timeline ... Narrow the ``triggers``
    mask."*) because they define ambiguous / duplicate segments that can corrupt
    train/test splits.  Several studies carry exactly such collisions on the very
    event the route triggers on:

    * WhisperX word-onset alignment occasionally snaps neighbouring words onto one
      onset (e.g. ``Accou2024Sparrkulee``), so real ``Word`` triggers collide.
    * :class:`DescriptionToWord` co-locates a synthetic ``Word`` on every categorical
      trigger, so a study with more than one trigger event at a single onset (e.g.
      ``Hinss2023Open``) yields duplicate synthetic ``Word`` onsets.
    * Competing-talker paradigms present two simultaneous ``Audio`` streams (e.g.
      ``Fuglsang2017Noise``), so both stimulus events share an onset.

    Keeping the first event per ``(type, timeline, start)`` group narrows the trigger
    mask to one unambiguous segment per onset -- the guard's own advice -- without
    touching any non-trigger row (the neural signal, other event types).  The router
    appends this transform after trigger-changing transforms
    (``DescriptionToWord`` / ``ChunkEvents``), so it operates on the final trigger
    events the ``Segmenter`` will fire on. Reading-subject eligibility follows it.

    Parameters
    ----------
    event_type : str
        Only rows of this type are de-duplicated; every other row passes through
        unchanged.  The router sets it to the route's ``Segmenter`` trigger type.
    """

    event_type: str

    @staticmethod
    def filter(events: pd.DataFrame, event_type: str) -> pd.DataFrame:
        if "type" not in events.columns or "start" not in events.columns:
            return events
        is_trig = events["type"] == event_type
        if not is_trig.to_numpy().any():
            return events
        keys = [k for k in ("type", "timeline", "start") if k in events.columns]
        # ``duplicated`` keys on ``type`` too, so only trigger-type rows can match
        # each other; ANDing with ``is_trig`` is belt-and-braces (a non-trigger row
        # can never share ``type`` with the trigger group).
        dup = is_trig & events.duplicated(subset=keys, keep="first")
        if not dup.to_numpy().any():
            return events
        return events.loc[~dup].reset_index(drop=True)

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        return self.filter(events, self.event_type)


class KeepUsableReadingSubjects(ns.events.EventsTransform):
    """Apply routing eligibility to actual post-transform subjects before scoring."""

    device: str
    event_type: tp.Literal["Sentence", "Text"]
    min_targets: pydantic.PositiveInt

    def _run(self, events: pd.DataFrame) -> pd.DataFrame:
        # The classifier imports transforms; defer this shared-policy import.
        from .router.classify import (
            _FAMILY_EMBEDDING,
            _MAX_CATEGORICAL_CLASSES,
            _RESPONSE_TRANSIENT,
            _TIMING_DISCRETE,
            TaskRoute,
            _recording_covered_events,
            _route_for_subject,
            _subjects_for_route,
        )

        route = TaskRoute(
            self.device,
            _FAMILY_EMBEDDING,
            _TIMING_DISCRETE,
            _RESPONSE_TRANSIENT,
            self.event_type,
            0,
        )
        subjects = _subjects_for_route(
            events, route, min_reading_targets=self.min_targets
        )
        if subjects is None:
            candidate = _route_for_subject(
                _recording_covered_events(events, self.device),
                self.event_type,
                device=self.device,
                rt=_RESPONSE_TRANSIENT,
                max_classes=_MAX_CATEGORICAL_CLASSES,
                min_reading_targets=self.min_targets,
            )
            if candidate:
                return events.copy()
        elif subjects:
            return events.loc[events["subject"].astype(str).isin(subjects)].copy()
        logger.warning(
            "Skipping reading targets: no subject has %s usable events.", self.min_targets
        )
        return events.loc[~events["type"].eq(self.event_type)].copy()
