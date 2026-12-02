# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-item cache steps (exca.steps.Step + Backend).

Each of these is a small per-item ``exca.steps.Step``.  The item's identity
(``subject_id`` / ``section``) is a *field*, so it flows into the step's cache
key (one cache folder per item, keyed by the full embedded analysis config);
the heavy, non-serializable runtime context (prepared extractor + events, or
the live ReportFigures) is passed as the ``run()`` value and deliberately kept
out of the key via a constant :meth:`item_uid`.  The context is a zero-arg
callable (or the ReportFigures itself) so it is only realized on a cache miss
-- a full cache hit never prepares the extractor or loads events.
"""

from __future__ import annotations

import logging
import typing as tp

import numpy as np
from exca import steps

from ..config import StudyValidation

if tp.TYPE_CHECKING:
    import mne

    from .model import ReportFigures


class _SensorMatrix(tp.TypedDict):
    matrix: np.ndarray | None
    nodes: list[list[str]]


logger = logging.getLogger(__name__)


class _EvokedBuildStep(steps.Step):
    """Build one participant's ``(evoked, label, native)`` (or ``None`` to skip), cached.

    Replaces the per-participant body of :meth:`ReportFigures.participant_evokeds`.  The
    ``ctx`` value is a callable returning ``(prepared_extractor, events)``.
    ``schema_version`` (from ``_EVOKED_BUILD_SCHEMA``) re-keys the cache when the
    cached result changes meaning.
    """

    subject_id: str
    validation: StudyValidation
    neuro_extractor: tp.Any = None
    schema_version: int = 0
    CACHE_TYPE: tp.ClassVar[str | None] = "Pickle"

    def item_uid(self, value: tp.Any) -> str:
        # Identity lives in the fields (step_uid); the runtime ctx must not key
        # the cache, so every participant-step folder holds a single constant key.
        return "evoked"

    def _run(self, ctx: tp.Any) -> tuple[mne.Evoked, str, bool] | None:
        from ..analysis import build_participant_evoked

        neuro_extractor, events = ctx()
        if neuro_extractor is None:
            return None
        try:
            return build_participant_evoked(
                neuro_extractor, events, self.validation, self.subject_id
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Evoked build failed for %s: %s", self.subject_id, exc)
            return None


class _ConnectivityMatrixStep(steps.Step):
    """Cache a participant's matrix and the channel order of sensor data.

    A sensor result of ``None`` means no usable timeseries. A record with no
    matrix means unverifiable sensor identities, which prevent cohort analysis.
    """

    subject_id: str
    validation: StudyValidation
    neuro_extractor: tp.Any = None
    fmri: bool = False
    schema_version: int = 0

    def item_uid(self, value: tp.Any) -> str:
        return "matrix"

    def _run(self, ctx: tp.Any) -> np.ndarray | _SensorMatrix | None:
        from ..connectivity_analysis import (
            MAX_CONNECTIVITY_FEATURES,
            _load_subject_timeseries,
            _SensorIdentityError,
            compute_connectivity_matrix,
            load_subject_timeseries,
        )

        conn_cfg = self.validation.connectivity
        matrix_kind = (conn_cfg.matrix_kind if conn_cfg else None) or (
            "correlation" if self.fmri else "covariance"
        )
        wrapper, events = ctx()
        if self.fmri:
            ts = load_subject_timeseries(wrapper, events, self.subject_id)
            if ts is None or ts.shape[1] > MAX_CONNECTIVITY_FEATURES:
                return np.zeros((0, 0))
            return compute_connectivity_matrix(ts, kind=matrix_kind)
        try:
            result = _load_subject_timeseries(wrapper, events, self.subject_id)
        except _SensorIdentityError as exc:
            logger.warning("Unverified sensor nodes for %r: %s", self.subject_id, exc)
            return {"matrix": None, "nodes": []}
        if result is None:
            return None
        ts, nodes = result
        if not nodes:
            return {"matrix": None, "nodes": []}
        if ts.shape[1] > MAX_CONNECTIVITY_FEATURES:
            return None
        # Store both axes in deterministic order; warm reads need no permutation.
        order = sorted(range(len(nodes)), key=nodes.__getitem__)
        matrix = np.atleast_2d(compute_connectivity_matrix(ts, kind=matrix_kind))
        if nodes != tuple(nodes[i] for i in order):
            matrix = matrix[np.ix_(order, order)]
        return {"matrix": matrix, "nodes": [list(nodes[i]) for i in order]}


class _RenderSectionStep(steps.Step):
    """Render one report section into a ``{filename: content}`` mapping, cached.

    Replaces the per-section body of :meth:`ReportFigures.render`.  Mirrors every
    ReportFigures config field the section renderers touch so a config change
    busts the right cache; ``schema_version`` (from ``_SECTION_SCHEMA``) re-keys a
    single section independently of the sibling connectivity / evoked caches.
    The ``ctx`` value is the live :class:`ReportFigures`, whose lazy
    ``_render_section`` is only invoked on a cache miss.
    """

    section: str
    schema_version: int = 0
    validation: StudyValidation
    fmri: bool = False
    mesh: str | None = None
    dec_metric: str = "Score"
    enc_metric: str = "Score"
    study: tp.Any = None
    decoding: tp.Any = None
    encoding: tp.Any = None
    neuro_extractor: tp.Any = None
    CACHE_TYPE: tp.ClassVar[str | None] = "FileDir"

    def item_uid(self, value: tp.Any) -> str:
        return "section"

    def _run(self, figs: ReportFigures) -> dict[str, str]:
        return figs._render_section(self.section)
