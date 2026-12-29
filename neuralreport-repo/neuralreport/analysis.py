# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Analysis-orchestration seam between the runner and the renderers.

The renderers (``figures/`` and ``report/``) and the per-item cache steps
(``figures/_steps.py``) reach analysis logic *only* through this module rather
than importing the raw analysis modules (``connectivity_analysis``, ``builders``,
``evoked``) directly.  Centralising the analysis surface here keeps a single
place that owns "given a validation + prepared inputs, produce an analysis
artifact", makes the analysis<->render boundary explicit, and gives the shared
computations (neuro-extractor preparation, connectivity target extraction +
prediction) one home so they are expressed once instead of duplicated across the
figure and report code paths.

The connectivity matrix / network-ordering helpers are re-exported so callers
depend on the seam, not the underlying module; the extra indirection is free
because ``connectivity_analysis`` only imports numpy at module load (its heavy
mne / nilearn / sklearn imports are deferred to call time).
"""

from __future__ import annotations

import logging
import typing as tp

from .connectivity_analysis import (
    MAX_CONNECTIVITY_FEATURES,
    collapse_matrix_by_network,
    compute_connectivity_matrix,
    load_subject_timeseries,
    predict_from_connectivity,
    resolve_sort_order,
    within_between_network_summary,
)

if tp.TYPE_CHECKING:
    import pandas as pd

    from .config import ConnectivityConfig

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_CONNECTIVITY_FEATURES",
    "build_neuro_wrapper",
    "build_participant_evoked",
    "collapse_matrix_by_network",
    "compute_connectivity_matrix",
    "connectivity_targets",
    "load_subject_timeseries",
    "participant_target_values",
    "predict_connectivity",
    "prepare_neuro_extractor",
    "resolve_sort_order",
    "within_between_network_summary",
]


def build_participant_evoked(
    neuro_extractor: tp.Any,
    events: pd.DataFrame,
    validation: tp.Any,
    participant_id: str,
) -> tp.Any | None:
    """Build one participant's ``(evoked, label, native)`` (or ``None``).

    Thin boundary wrapper over :func:`neuralreport.evoked._build_subject_evoked`
    (imported lazily so this module does not pull ``mne`` until an evoked is
    actually built) so the cache step depends on the analysis boundary, not
    ``evoked`` directly.  ``participant_id`` is the user-facing name; the private
    ``evoked`` helper keeps ``subject_id`` since it maps straight onto the
    neuralset events ``subject`` column.
    """
    from .evoked import _build_subject_evoked

    return _build_subject_evoked(neuro_extractor, events, validation, participant_id)


def build_neuro_wrapper(neuro_extractor: tp.Any) -> tp.Any:
    """Wrap a deep clone of *neuro_extractor* in ``_NeuroExtractorWithInfo``.

    A clone is wrapped so the caller's embedded extractor stays pristine for
    exca's figure-uid deepcopy (a prepared extractor holds unpicklable state).
    """
    from .builders import _NeuroExtractorWithInfo

    return _NeuroExtractorWithInfo(neuro_extractor.model_copy(deep=True))


def prepare_neuro_extractor(
    neuro_extractor: tp.Any, events: pd.DataFrame
) -> tuple[tp.Any | None, list[str] | None]:
    """Clone + prepare the neuro extractor; return ``(wrapper, ordered_ch_names)``.

    Returns ``(None, None)`` when the extractor cannot be built/prepared.  The
    caller is responsible for deciding *whether* preparation is warranted (e.g.
    only for sensor-space evoked / 3D-sensor sections); this just performs it.
    """
    try:
        wrapper = build_neuro_wrapper(neuro_extractor)
        wrapper.prepare(events)
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not build/prepare neuro extractor: %s", exc)
        return None, None
    ch_names: list[str] | None = None
    try:
        ch_map = wrapper._extractor._channels
        ch_names = [k for k, _ in sorted(ch_map.items(), key=lambda kv: kv[1])]
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not read channel map from extractor: %s", exc)
    return wrapper, ch_names


def participant_target_values(events: pd.DataFrame, field: str) -> dict[str, tp.Any]:
    """Return participants with one distinct non-missing, non-blank target."""
    if "subject" not in events or field not in events:
        return {}
    targets: dict[str, tp.Any] = {}
    conflicts = 0
    for participant, values in events.groupby("subject", observed=True)[field]:
        distinct = [
            v for v in values.dropna().unique() if not isinstance(v, str) or v.strip()
        ]
        if len(distinct) == 1:
            # The NeuralSet event schema normalizes subject IDs to strings.
            targets[tp.cast(str, participant)] = distinct[0]
        elif len(distinct) > 1:
            conflicts += 1
    if conflicts:
        logger.warning(
            "Excluding %d participant(s) with conflicting connectivity targets for %r.",
            conflicts,
            field,
        )
    return targets


def connectivity_targets(
    conn_cfg: ConnectivityConfig,
    conn_matrices: dict[str, tp.Any],
    events: pd.DataFrame,
) -> dict[str, tp.Any]:
    """Extract unambiguous targets for participants with usable matrices."""
    if (
        conn_cfg.target_field is None
        or conn_cfg.target_type is None
        or "subject" not in events
    ):
        return {}
    return participant_target_values(
        events.loc[events["subject"].isin(conn_matrices)], conn_cfg.target_field
    )


def predict_connectivity(
    conn_cfg: ConnectivityConfig,
    conn_matrices: dict[str, tp.Any],
    events: pd.DataFrame,
) -> dict[str, tp.Any] | None:
    """Predict a participant-level target from connectivity features (or ``None``).

    Shared by the connectivity figure SVGs and the inline report section so the
    (cross-validated) prediction is expressed once.  Needs at least three
    participants with a target value; returns ``None`` otherwise or on failure.
    """
    target_values = connectivity_targets(conn_cfg, conn_matrices, events)
    if len(target_values) < 3 or conn_cfg.target_type is None:
        return None
    try:
        return predict_from_connectivity(
            conn_matrices, target_values, conn_cfg.target_type
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Connectivity prediction failed: %s", exc)
        return None
