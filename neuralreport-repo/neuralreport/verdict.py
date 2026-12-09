# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build machine-readable verdicts from held-out analysis scores."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import typing as tp
from pathlib import Path

import numpy as np

from . import _verdict_stats
from ._verdict_config import load_verdict_criteria

_CRITERIA = load_verdict_criteria()

logger = logging.getLogger(__name__)

if tp.TYPE_CHECKING:
    import pandas as pd
    import xarray

    from .config import StudyValidation

# ---------------------------------------------------------------------------
# Thresholds and per-modality expectations
# ---------------------------------------------------------------------------

#: Correlation-scale magnitude floor for a meaningful effect.
FLAT_EPS: float = _CRITERIA.correlation.min_effect

#: Default correlation-scale threshold for a leakage warning.
LEAKAGE_THRESHOLD: float = _CRITERIA.correlation.leakage_high

#: Encoding channel correlations at or above this magnitude are treated as
#: *degenerate* rather than real focal encoding.  Single-trial neural encoding
#: cannot reach a near-perfect correlation, so a channel pinned at |r| ~ 1 across
#: the whole epoch (including the pre-stimulus baseline) is a dead / duplicated /
#: trigger-contaminated sensor or a rank-deficient fold, not signal.  A handful
#: of such channels would otherwise dominate the max-over-channel peak search and
#: drive a spurious latency / leakage verdict, so they are dropped from the
#: encoding peak search; see :func:`_analysis_arrays`.
DEGENERATE_CORR: float = _CRITERIA.encoding.degenerate_corr

#: When more than this fraction of encoding channels are degenerate the inflation
#: is *pervasive* -- a genuine leakage signature (train/test contamination,
#: filepath ambiguity) rather than a few bad sensors -- so the channels are kept
#: (not silently cleaned) and the analysis is flagged ``leakage_suspect``.
DEGENERATE_LEAKAGE_FRAC: float = _CRITERIA.encoding.degenerate_leakage_frac

#: Expected peak-latency band per neuro modality, in seconds, for an *aligned*
#: time-resolved curve (peri-event sweep or TRF lag sweep).  A healthy peak
#: outside its band signals a timing bug.
PEAK_LATENCY_BANDS: dict[str, tuple[float, float]] = {
    key: (band[0], band[1]) for key, band in _CRITERIA.peak_latency_bands.items()
}

#: Substrings of the ``[neuro]`` extractor ``name`` that map to a modality key.
#: Checked in order; first match wins.
_NEURO_NAME_TO_MODALITY: tuple[tuple[str, str], ...] = tuple(
    (entry.match, entry.modality) for entry in _CRITERIA.neuro_modalities
)

#: Metrics whose chance level is 0 and for which the flat/leakage bands apply.
_CORRELATION_METRICS = frozenset(_CRITERIA.metric_families.correlation)


@dataclasses.dataclass(frozen=True)
class VerdictThresholds:
    """Decision thresholds for one analysis, resolved per metric family / modality.

    * ``min_effect`` -- magnitude floor (on the metric's own scale) below which a
      result is treated as "flat" even if statistically significant.  Avoids
      blessing a trivially small but consistent effect.
    * ``leakage_high`` -- headline above which a result is leakage-suspicious
      (train/test contamination, filepath ambiguity, label leakage).  On the
      correlation scale for correlation metrics; an "implausibly high" accuracy
      band for classification.
    * ``alpha`` -- significance level for the across-subject test of the peak.
    * ``consistency_min`` -- minimum fraction of subjects that must beat chance
      before a positive effect is trusted (guards against one lucky subject).
    """

    min_effect: float
    leakage_high: float
    alpha: float
    consistency_min: float


#: Default thresholds for correlation-scale metrics (chance == 0).
_CORR_THRESHOLDS = VerdictThresholds(**_CRITERIA.correlation.model_dump())

#: Default thresholds for classification metrics (known non-zero chance).  The
#: leakage band here is an "implausibly high" accuracy rather than a small r.
_CLASS_THRESHOLDS = VerdictThresholds(**_CRITERIA.classification.model_dump())

#: Per-modality correlation leakage overrides.  Front-ends with intrinsically
#: higher SNR can legitimately exceed the generic 0.2 band, so widen it for them
#: to avoid false leakage flags.  Modalities absent here use the default.
#:
#: ``fast_ep`` (EEG/MEG/iEEG) is widened to 0.4 because a genuine time-resolved
#: decoding correlation can legitimately clear 0.2 -- notably the word-frequency
#: alignment probe, whose target is autocorrelated across neighbouring words so
#: the peri-event epochs (which overlap adjacent words) inflate the peak without
#: any train/test contamination.
_CORR_LEAKAGE_BY_MODALITY: dict[str, float] = {
    str(key): value for key, value in _CRITERIA.correlation_leakage_by_modality.items()
}


def resolve_thresholds(metric: str, modality: str | None) -> VerdictThresholds:
    """Resolve the decision thresholds for *metric* (and *modality* when known).

    The metric family (correlation vs. classification) selects the base table;
    the modality may widen the correlation leakage band for high-SNR front-ends.
    """
    correlation_like = metric in _CORRELATION_METRICS
    base = _CORR_THRESHOLDS if correlation_like else _CLASS_THRESHOLDS
    if correlation_like and modality in _CORR_LEAKAGE_BY_MODALITY:
        return dataclasses.replace(base, leakage_high=_CORR_LEAKAGE_BY_MODALITY[modality])
    return base


def modality_from_neuro(neuro: dict[str, tp.Any] | None) -> str | None:
    """Infer a modality key (e.g. ``"fast_ep"``, ``"fmri"``) from a neuro config.

    Returns ``None`` when the extractor name is missing or unrecognised, in
    which case the latency-band check is skipped.
    """
    if not neuro:
        return None
    name = str(neuro.get("name", "")).lower()
    for needle, modality in _NEURO_NAME_TO_MODALITY:
        if needle in name:
            return modality
    return None


def _metric_name(
    step_scoring: dict[str, tp.Any], default_scoring: dict[str, tp.Any]
) -> str:
    """Resolve the scoring metric name, falling back to the top-level config then ``corr``."""
    scoring = step_scoring or default_scoring or {}
    return str(scoring.get("name", "corr")).lower()


#: Scoring names (lowercased, incl. the ``bac`` alias) with chance ``1 / n_classes``.
_BALANCED_ACCURACY_METRICS = frozenset(_CRITERIA.metric_families.balanced_accuracy)


def balanced_accuracy_target(
    validation: StudyValidation,
) -> tuple[list[str], str] | None:
    """``(event_types, event_field)`` of a ``LabelEncoder`` balanced-accuracy decoding.

    ``None`` when the decoding step is not such a classification.
    """
    dec = validation.decoding
    if dec is None:
        return None
    if _metric_name(dec.scoring, validation.scoring) not in _BALANCED_ACCURACY_METRICS:
        return None
    extractor = dec.extractor or validation.extractor
    if extractor.get("name") != "LabelEncoder" or "event_field" not in extractor:
        return None
    types = extractor.get("event_types", validation.event_type)
    return ([types] if isinstance(types, str) else list(types)), extractor["event_field"]


def _subject_chance(
    validation: StudyValidation, events: pd.DataFrame
) -> pd.Series | None:
    """Per-subject chance of a ``LabelEncoder`` balanced-accuracy decoding.

    ``1 / k`` for the ``k`` distinct labels the subject's decoding target takes on
    the training side of *events* (``PresetSplit`` train labels, ``train_query``):
    the classes its classifier is fitted on, so a ``test_query`` does not change
    it.  Subjects with fewer than two classes are not scoreable and are dropped.
    ``None`` when the decoding step is not such a classification.
    """
    target = balanced_accuracy_target(validation)
    if target is None or validation.decoding is None:
        return None
    types, field = target
    if field not in events.columns:
        return None
    dec = validation.decoding
    triggers = events.loc[events["type"].isin(types)]
    cv = dec.cv or validation.cv
    if cv.get("name") == "PresetSplit":
        column = cv.get("split_column", "split")
        triggers = triggers[triggers[column].isin(cv.get("train_labels", ("train",)))]
    if dec.train_query is not None:
        triggers = triggers.query(dec.train_query)
    labels = triggers[["subject", field]].dropna()
    n_classes = labels.groupby("subject")[field].nunique()
    return 1.0 / n_classes[n_classes >= 2]


def balanced_accuracy_chance(
    validation: StudyValidation, events: pd.DataFrame
) -> float | None:
    """Chance level of a ``LabelEncoder`` balanced-accuracy decoding, from *events*.

    The mean over subjects of :func:`_subject_chance` (``1 / k`` for ``k`` classes).
    ``None`` when the decoding step is not such a classification, or when no
    subject has two classes.
    """
    chance = _subject_chance(validation, events)
    if chance is None or chance.empty:
        return None
    return float(chance.mean())


def with_decoding_chance(
    validation: StudyValidation, events: pd.DataFrame
) -> StudyValidation:
    """Return *validation* with its decoding ``chance_level`` set from *events*.

    For a balanced-accuracy classification the chance level is fixed by the
    classes actually scored (:func:`balanced_accuracy_chance`), so it replaces a
    configured value (warning when the two disagree).  *validation* is returned
    unchanged otherwise.
    """
    chance = balanced_accuracy_chance(validation, events)
    if chance is None:
        return validation
    assert validation.decoding is not None  # implied by a non-None chance
    configured = validation.decoding.chance_level
    if configured is not None and not math.isclose(configured, chance, abs_tol=1e-6):
        logger.warning(
            "Decoding chance_level=%g disagrees with the scored classes; using "
            "balanced-accuracy chance %g (mean 1/n_classes over subjects)",
            configured,
            chance,
        )
    dump = validation.model_dump()
    dump["decoding"]["chance_level"] = chance
    return type(validation).model_validate(dump)


#: Maximum number of points kept for the downsampled curve stored in
#: ``summary.json``.  Enough to draw a faithful ASCII sparkline without bloating
#: the JSON; the headline peak is computed on the *full* curve, not this one.
_CURVE_MAX_POINTS: int = 64


def _downsample_curve(
    times: np.ndarray, values: np.ndarray, max_points: int = _CURVE_MAX_POINTS
) -> dict[str, list[float]]:
    """Evenly subsample ``(times, values)`` to at most *max_points* for storage."""
    n = len(values)
    if n > max_points:
        idx = np.linspace(0, n - 1, max_points).round().astype(int)
        times = times[idx]
        values = values[idx]
    return {
        "times": [round(float(t), 4) for t in times],
        "values": [round(float(v), 5) for v in values],
    }


#: Score coordinate names, in priority order, that carry the "time relative to
#: the trigger" axis the verdict scans over.  ``SlidingWindow`` emits ``time``,
#: ``StepwiseMapper`` emits ``lag``, ``TimeGen`` emits ``train_time`` -- all are
#: the same peri-event latency axis (mirrors ``plots._to_time_df``).  Must stay
#: in sync with the estimators so the curve / latency checks run on real scores
#: rather than the aggregate path.
_TIME_AXES: tuple[str, ...] = ("train_time", "time", "lag")

#: Per-channel / per-vertex axis, present only when scoring ran with
#: ``mean=False`` (encoding).  It is *searched* for encoding rather than
#: averaged, so a spatially focal effect is not diluted to chance.
_CHANNEL_AXIS: str = "dim"


def _time_axis_name(columns: tp.Iterable[str]) -> str | None:
    """First recognised latency axis present in *columns* (``None`` if absent)."""
    cols = set(columns)
    for name in _TIME_AXES:
        if name in cols:
            return name
    return None


@dataclasses.dataclass(frozen=True)
class _AnalysisArrays:
    """Per-subject score matrix over the *searched* positions, plus a display curve.

    ``matrix`` is ``[n_subject, n_position]`` where a *position* is a searched
    coordinate combination: the latency axis alone for decoding, or latency x
    channel for encoding (``search_channel=True``).  Every other non-subject
    dimension (CV split, ``test_query``, and -- for decoding -- the target
    ``dim``) is averaged out.  ``pos_time`` is the latency of each position
    (``None`` when the scores carry no latency axis); ``curve_times`` /
    ``curve_values`` are the channel-collapsed grand-average curve used for the
    sparkline and the latency check (``None`` when there is no latency axis).
    """

    matrix: np.ndarray
    pos_time: np.ndarray | None
    subjects: list[str]
    curve_times: np.ndarray | None
    curve_values: np.ndarray | None
    #: Fraction of searched channels dropped as degenerate (encoding only; 0.0
    #: otherwise).  Reported in the verdict and, when pervasive, escalated to a
    #: leakage flag by :func:`_verdict_for_analysis`.
    degenerate_frac: float = 0.0


def _analysis_arrays(
    scores: xarray.DataArray,
    *,
    search_channel: bool,
    degenerate_cap: float | None = None,
) -> _AnalysisArrays | None:
    """Reduce *scores* to a per-subject matrix over the searched positions.

    The searched positions are the latency axis and, when ``search_channel``
    (encoding), the per-channel ``dim`` axis.  A focal encoding effect lives in a
    few channels/vertices, so averaging over channels (as decoding does over its
    target ``dim``) would dilute it toward chance; scanning over them instead --
    with the leave-one-subject-out selection in :func:`~neuralreport._verdict_stats.loso_peak_values` -- keeps
    the focal peak while still controlling the across-subject selection bias.

    ``degenerate_cap`` (encoding correlation only) drops channels whose grand
    ``|score|`` reaches the cap from the search, so a few dead / duplicated /
    trigger-contaminated sensors pinned at ``|r| ~ 1`` cannot dominate the
    max-over-channel peak.  The dropped fraction is recorded on the result; when
    it is pervasive (``>= DEGENERATE_LEAKAGE_FRAC``) the channels are *kept* and
    the caller flags leakage instead (see :func:`_verdict_for_analysis`).

    Returns ``None`` when the scores carry no ``subject`` axis or no searchable
    (latency / channel) axis, so the caller falls back to the scalar-aggregate
    path.
    """
    df = scores.to_dataframe("score").reset_index()
    if "subject" not in df.columns:
        return None
    time_axis = _time_axis_name(df.columns)
    has_channel = search_channel and _CHANNEL_AXIS in df.columns
    search: list[str] = []
    if time_axis is not None:
        search.append(time_axis)
    if has_channel:
        search.append(_CHANNEL_AXIS)
    if not search:
        return None

    piv = df.groupby(["subject", *search])["score"].mean().unstack(search)
    subjects = [str(s) for s in piv.index]
    matrix = piv.to_numpy(dtype=float)
    if time_axis is None:
        pos_time = None
    elif has_channel:
        # unstack(search) -> MultiIndex columns ordered (time_axis, dim).
        pos_time = np.array([float(col[0]) for col in piv.columns], dtype=float)
    else:
        pos_time = piv.columns.to_numpy(dtype=float)

    # Drop degenerate channels (encoding) from the searched positions so a few
    # non-physical near-perfect sensors cannot set the peak / latency.  Columns
    # are removed outright (rather than NaN-masked) so no all-NaN position leaks
    # into the grand mean / significance test.
    degenerate_frac = 0.0
    if degenerate_cap is not None and has_channel and matrix.size:
        if time_axis is not None:
            pos_channel = np.array([col[-1] for col in piv.columns])
        else:
            pos_channel = piv.columns.to_numpy()
        grand = _verdict_stats.column_means(matrix)
        degen_pos = np.abs(grand) >= degenerate_cap
        channels = np.unique(pos_channel)
        degen_channels = np.unique(pos_channel[degen_pos])
        if len(channels):
            degenerate_frac = float(len(degen_channels) / len(channels))
        # Only clean a *minority* of bad sensors; pervasive inflation is real
        # leakage and is kept so the caller's leakage check fires on it.
        if 0.0 < degenerate_frac < DEGENERATE_LEAKAGE_FRAC:
            keep = ~np.isin(pos_channel, degen_channels)
            matrix = matrix[:, keep]
            if pos_time is not None:
                pos_time = pos_time[keep]

    curve_times: np.ndarray | None = None
    curve_values: np.ndarray | None = None
    if pos_time is not None:
        grand = _verdict_stats.column_means(matrix)
        uniq = np.unique(pos_time)
        # Collapse channels per latency with a max (the focal envelope) so the
        # curve's peak equals the searched grand peak.  Without a channel axis
        # this is a no-op (one position per latency).
        curve_times = uniq
        curve_values = np.array(
            [_nanmax_or_nan(grand[pos_time == t]) for t in uniq], dtype=float
        )
    return _AnalysisArrays(
        matrix, pos_time, subjects, curve_times, curve_values, degenerate_frac
    )


def _nanmax_or_nan(values: np.ndarray) -> float:
    """``nanmax`` that returns ``nan`` (not a warning/error) for an all-nan slice."""
    if values.size == 0 or not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmax(values))


def _per_subject_from_matrix(arrays: _AnalysisArrays) -> list[dict[str, tp.Any]]:
    """Per-subject peak score (and latency, when available) from the matrix.

    The peak is over the searched positions -- latency for decoding, the best
    (latency, channel) for encoding -- so a subject's focal region drives its
    reported peak rather than its channel average.
    """
    rows: list[dict[str, tp.Any]] = []
    for i, sid in enumerate(arrays.subjects):
        row = arrays.matrix[i]
        if not bool(np.any(np.isfinite(row))):
            continue
        peak_pos = int(np.nanargmax(row))
        name = sid.split("/", 1)[-1] if "/" in sid else sid
        entry: dict[str, tp.Any] = {"subject": name, "peak_r": float(row[peak_pos])}
        if arrays.pos_time is not None:
            entry["peak_time"] = float(arrays.pos_time[peak_pos])
        rows.append(entry)
    return rows


def _subject_means(scores: xarray.DataArray) -> pd.Series | None:
    """Per-subject mean score (over all non-subject dims), for the aggregate path."""
    df = scores.to_dataframe("score").reset_index()
    if "subject" not in df.columns:
        return None
    return df.groupby("subject")["score"].mean()


def _subject_null(
    subjects: tp.Iterable[tp.Any],
    chance: float,
    subject_chance: dict[str, float] | None,
) -> float | np.ndarray:
    """*chance*, or one null per subject from *subject_chance* (keyed without study prefix)."""
    if subject_chance is None:
        return chance
    return np.array(
        [subject_chance.get(str(s).split("/", 1)[-1], chance) for s in subjects]
    )


def _constant_curve_chance(
    matrix: np.ndarray, subjects: list[str], subject_chance: dict[str, float]
) -> float | None:
    """Return one baseline only if it applies to every plotted time point."""
    valid = np.isfinite(matrix)
    # An infinity makes the raw average unplottable, even if other scores are finite.
    valid = valid[:, ~np.isinf(matrix).any(axis=0)]
    contributors = valid.any(axis=1)
    if not contributors.any():
        return None
    chances = np.array(
        [
            subject_chance.get(s.split("/", 1)[-1], np.nan)
            for s, keep in zip(subjects, contributors, strict=True)
            if keep
        ]
    )
    if not np.isfinite(chances).all():
        return None
    mask = valid[contributors][:, valid.any(axis=0)]
    baselines = chances @ mask / mask.sum(axis=0)
    return float(baselines[0]) if np.allclose(baselines, baselines[0]) else None


def _empty_verdict_block(
    *,
    metric: str,
    chance: float | None,
    thr: VerdictThresholds,
    modality: str | None,
    per_subject: list[dict[str, tp.Any]],
    degenerate_frac: float,
) -> dict[str, tp.Any]:
    """Verdict block pre-populated with metadata and null result fields.

    Shared by both the scalar-aggregate and matrix paths of
    :func:`_verdict_for_analysis`.  The result fields (grand peak/mean,
    significance, curve) are filled in by the caller once the scores are reduced;
    :func:`_finalize_verdict` sets the final ``flags`` and ``verdict``.
    """
    return {
        "metric": metric,
        "chance": chance,
        "n_subjects_scored": len(per_subject),
        "grand_peak_r": None,
        "grand_peak_time": None,
        "grand_mean_r": None,
        "curve": None,
        "mean_subject_peak_r": (
            float(np.mean([r["peak_r"] for r in per_subject])) if per_subject else None
        ),
        "per_subject": per_subject,
        "p_value": None,
        "sign_p": None,
        "frac_subjects_above_chance": None,
        "significant": None,
        "peak_in_expected_window": None,
        "expected_peak_window": (
            list(PEAK_LATENCY_BANDS[modality]) if modality in PEAK_LATENCY_BANDS else None
        ),
        "degenerate_frac": degenerate_frac,
        "thresholds": dataclasses.asdict(thr),
        "flags": [],
        "verdict": "no_signal_check",
    }


def _finalize_verdict(block: dict[str, tp.Any], flags: list[str]) -> None:
    """Record the final *flags* on *block* and derive its verdict from them."""
    block["flags"] = flags
    block["verdict"] = _verdict_from_flags(flags)


def _verdict_for_analysis(
    scores: xarray.DataArray,
    metric: str,
    modality: str | None,
    chance_override: float | None = None,
    *,
    per_channel: bool = False,
    subject_chance: dict[str, float] | None = None,
) -> dict[str, tp.Any]:
    """Build the verdict block for one scored analysis (decoding / encoding).

    ``chance_override`` (from a step's ``chance_level`` config, e.g. ``1/n`` for
    an ``n``-way classification) takes precedence over the metric-derived chance.

    ``subject_chance`` (subject name -> chance, e.g. ``1/k`` when subjects have
    different class counts) replaces the scalar chance in the across-subject test.

    ``per_channel`` marks a per-channel / per-vertex analysis (encoding, scored
    with ``mean=False``).  Encoding effects are spatially *focal* -- only a few
    channels/vertices are predictable, unless the expected response region is
    known a priori -- so the ``dim`` axis is **searched** (peak over the best
    (latency, channel), with the across-subject leave-one-out selection removing
    the spatial selection bias) rather than **averaged**, which would dilute a
    real focal effect toward chance and spuriously flag it ``flat`` /
    ``not_significant``.  Decoding leaves ``per_channel`` false, so its target
    ``dim`` is averaged (the usual mean decoding correlation).

    The "is there signal?" decision rests on the across-subject significance of
    the per-subject value *at the leave-one-out grand peak* (removing the
    peak-picking bias) plus a sign check on the grand-average *mean* (so a
    uniformly negative map -- a sign error -- is caught even though its max is
    near zero).  The headline ``grand_peak_r`` feeds the latency-band check.
    """
    correlation_like = metric in _CORRELATION_METRICS
    if chance_override is not None:
        chance: float | None = chance_override
    else:
        # Correlation baseline is 0; classification chance (1/n_classes) must
        # arrive via ``chance_override`` -- never assume 0.5 -> ``chance_unknown``.
        chance = 0.0 if correlation_like else None
    thr = resolve_thresholds(metric, modality)

    # Encoding correlations cannot physically reach |r| ~ 1 on single-trial data,
    # so drop such degenerate channels from the peak search (unless pervasive).
    degenerate_cap = DEGENERATE_CORR if (per_channel and correlation_like) else None
    if np.isinf(scores).any().item():
        scores = scores.where(np.isfinite(scores))
    arrays = _analysis_arrays(
        scores, search_channel=per_channel, degenerate_cap=degenerate_cap
    )
    means = _subject_means(scores) if arrays is None else None
    if arrays is not None:
        per_subject = _per_subject_from_matrix(arrays)
    elif means is not None:
        per_subject = [
            {"subject": str(subject).split("/", 1)[-1], "peak_r": float(score)}
            for subject, score in means.dropna().items()
        ]
    else:
        per_subject = []

    block: dict[str, tp.Any] = _empty_verdict_block(
        metric=metric,
        chance=chance,
        thr=thr,
        modality=modality,
        per_subject=per_subject,
        degenerate_frac=(arrays.degenerate_frac if arrays is not None else 0.0),
    )

    if arrays is None:
        # No subject axis / no searchable (latency or channel) axis: fall back to
        # the scalar-aggregate path (mean score + per-subject means).
        mean_score = float(scores.mean().item())
        if not np.isfinite(mean_score):
            _finalize_verdict(block, ["insufficient_support"])
            return block
        block["grand_peak_r"] = mean_score
        block["grand_mean_r"] = mean_score
        sig = _verdict_stats.significance(
            None if means is None else means.to_numpy(dtype=float),
            _subject_null(
                [] if means is None else means.index,
                chance if chance is not None else 0.0,
                subject_chance,
            ),
            alpha=thr.alpha,
            minimum_subjects=_CRITERIA.minimum_subjects,
        )
        _record_significance(block, sig)
        flags = _analysis_flags(
            metric=metric,
            chance=chance,
            chance_override=chance_override,
            modality=modality,
            thr=thr,
            grand_peak_r=mean_score,
            grand_peak_time=None,
            grand_mean_r=mean_score,
            mean_subject_peak_r=mean_score,
            sig=sig,
            has_curve=False,
            per_channel=per_channel,
        )
        _finalize_verdict(block, flags)
        return block

    matrix = arrays.matrix
    grand = _verdict_stats.column_means(matrix)
    if not np.isfinite(grand).any():
        _finalize_verdict(block, ["insufficient_support"])
        return block
    peak_pos = int(np.nanargmax(grand))
    peak_r = float(grand[peak_pos])
    peak_time = float(arrays.pos_time[peak_pos]) if arrays.pos_time is not None else None
    grand_mean_r = float(np.nanmean(grand))
    block["grand_peak_r"] = peak_r
    block["grand_peak_time"] = peak_time
    block["grand_mean_r"] = grand_mean_r
    if arrays.curve_times is not None and arrays.curve_values is not None:
        block["curve"] = _downsample_curve(arrays.curve_times, arrays.curve_values)
        if metric in _BALANCED_ACCURACY_METRICS:
            block["curve"]["chance"] = (
                chance_override
                if subject_chance is None
                else _constant_curve_chance(matrix, arrays.subjects, subject_chance)
            )

    # Test each subject at the leave-one-subject-out grand-peak position, so the
    # position (latency, and channel for encoding) is selected independently of
    # the subject being tested (no double-dipping over time *or* space).
    loso_values = _verdict_stats.loso_peak_values(matrix)
    null = _subject_null(
        arrays.subjects, chance if chance is not None else 0.0, subject_chance
    )
    sig = _verdict_stats.significance(
        loso_values, null, alpha=thr.alpha, minimum_subjects=_CRITERIA.minimum_subjects
    )
    _record_significance(block, sig)

    has_curve = arrays.curve_times is not None
    flags = _analysis_flags(
        metric=metric,
        chance=chance,
        chance_override=chance_override,
        modality=modality,
        thr=thr,
        grand_peak_r=peak_r,
        grand_peak_time=peak_time,
        grand_mean_r=grand_mean_r,
        mean_subject_peak_r=block["mean_subject_peak_r"],
        sig=sig,
        has_curve=has_curve,
        per_channel=per_channel,
    )
    # Pervasive near-perfect channels are real leakage, not a few bad sensors:
    # they were kept in the search, so flag them explicitly (unless the effect
    # was already judged absent -- flat / not_significant / negative).
    if (
        arrays.degenerate_frac >= DEGENERATE_LEAKAGE_FRAC
        and "leakage_suspect" not in flags
        and not (_ALIGNMENT_FLAGS & set(flags))
        and "negative" not in flags
    ):
        flags.append("leakage_suspect")

    if (
        modality in PEAK_LATENCY_BANDS
        and peak_time is not None
        and "latency_out_of_band" not in flags
    ):
        # Recorded for the report even when the band check is skipped (no signal).
        lo, hi = PEAK_LATENCY_BANDS[modality]
        block["peak_in_expected_window"] = bool(lo <= peak_time <= hi)
    elif "latency_out_of_band" in flags:
        block["peak_in_expected_window"] = False

    _finalize_verdict(block, flags)
    return block


def _record_significance(block: dict[str, tp.Any], sig: dict[str, tp.Any]) -> None:
    """Copy the significance summary into the verdict *block*."""
    block["p_value"] = sig["p_value"]
    block["sign_p"] = sig["sign_p"]
    block["frac_subjects_above_chance"] = sig["frac_above"]
    block["significant"] = sig["significant"]


def _analysis_flags(
    *,
    metric: str,
    chance: float | None,
    chance_override: float | None,
    modality: str | None,
    thr: VerdictThresholds,
    grand_peak_r: float,
    grand_peak_time: float | None,
    grand_mean_r: float,
    mean_subject_peak_r: float | None,
    sig: dict[str, tp.Any],
    has_curve: bool,
    per_channel: bool = False,
) -> list[str]:
    """Flags for one analysis from its headline, sign, and across-subject test.

    Decision order: an unknown chance short-circuits to ``chance_unknown``; a
    clearly-below-chance result is ``negative`` (a correlation sign error or a
    classifier worse than random); otherwise the result must clear both a
    magnitude floor (``min_effect``) and the across-subject significance test to
    count as real signal -- failing either yields ``flat`` / ``not_significant``.
    Only a real, trusted signal is then checked for leakage, cross-subject
    inconsistency, and (when a curve exists) an out-of-band peak latency.

    ``per_channel`` (encoding) changes only the leakage check: the headline
    ``grand_peak_r`` is a single best channel/vertex, which for a good encoder is
    legitimately high, so leakage is judged on the *mean* map (pervasive
    inflation across the whole array) rather than that focal peak.
    """
    if chance is None:
        return ["chance_unknown"]
    if sig["n"] < _CRITERIA.minimum_subjects:
        return ["insufficient_support"]

    correlation_like = metric in _CORRELATION_METRICS

    # Sign error / below-chance: for correlation, judge the *mean* of the curve
    # (a flipped sign depresses the whole curve while its max stays near zero);
    # for classification, the headline below chance is the meaningful signal.
    sign_stat = grand_mean_r if correlation_like else grand_peak_r
    if sign_stat < chance - thr.min_effect:
        return ["negative"]

    # Signal statistic: per-subject peak for correlation (a focal evoked effect
    # has a low mean but a real peak), the headline for classification.
    signal = mean_subject_peak_r if correlation_like else grand_peak_r
    if signal is None:
        signal = grand_peak_r
    effect = signal - chance

    flags: list[str] = []
    weak = effect <= thr.min_effect
    not_significant = sig["significant"] is False
    if weak:
        flags.append("flat")
    if not_significant:
        flags.append("not_significant")
    if weak or not_significant:
        return flags

    # Real, significant signal: now look for pathologies.
    corr_leakage = correlation_like and chance_override is None
    class_leakage = not correlation_like
    # For encoding (per-channel) a single focal vertex above ``leakage_high`` is
    # expected, not suspicious; pervasive inflation across the whole array is, so
    # judge leakage on the mean map there and on the peak otherwise.
    corr_leak_stat = grand_mean_r if per_channel else grand_peak_r
    if (corr_leakage and corr_leak_stat > thr.leakage_high) or (
        class_leakage and grand_peak_r >= thr.leakage_high
    ):
        flags.append("leakage_suspect")

    frac = sig["frac_above"]
    if (
        frac is not None
        and sig["n"] >= _CRITERIA.minimum_subjects
        and frac < thr.consistency_min
    ):
        flags.append("inconsistent")

    if has_curve and grand_peak_time is not None and modality in PEAK_LATENCY_BANDS:
        lo, hi = PEAK_LATENCY_BANDS[modality]
        if not (lo <= grand_peak_time <= hi):
            flags.append("latency_out_of_band")

    return flags


#: Per-analysis verdict severity, worst-first.  The overall study verdict is the
#: worst (highest-severity) analysis verdict.  Leakage (data contamination)
#: outranks a latency mismatch: a too-good-to-be-true result is more dangerous
#: than a real effect at an unexpected time.
_VERDICT_SEVERITY: dict[str, int] = {
    str(key): rank for key, rank in _CRITERIA.severity.items()
}

#: Flags that mark an absent / untrustworthy effect (-> ``alignment_suspect``).
_ALIGNMENT_FLAGS = frozenset(_CRITERIA.verdict_flags["alignment_suspect"])


def _verdict_from_flags(flags: list[str]) -> str:
    present = set(flags)
    for verdict in _CRITERIA.flag_priority:
        if present.intersection(_CRITERIA.verdict_flags[verdict]):
            return verdict
    return "ok"


def worst_verdict(verdicts: tp.Iterable[str]) -> str:
    """Return the highest-severity verdict in *verdicts* (the rollup verdict).

    Used both to roll the per-analysis verdicts into a study/task verdict and to
    roll per-task verdicts into a single study-level verdict for the automation
    loop.  An empty iterable yields ``"no_signal_check"``.
    """
    items = list(verdicts)
    if not items:
        return "no_signal_check"
    return max(items, key=lambda v: _VERDICT_SEVERITY.get(v, 0))


def _has_scored_subjects(result: tp.Any) -> bool:
    count = result.get("n_subjects_scored") if isinstance(result, dict) else None
    return type(count) is int and count > 0


def aggregate_task_verdicts(
    tasks: tp.Iterable[tuple[dict[str, tp.Any], tp.Iterable[str]]],
) -> str:
    """Roll up tasks conservatively using their configured analysis directions.

    Failure/suspicion severity remains canonical. An OK aggregate requires
    every task's verdict and positive scored-subject counts for every configured
    analysis; absent results are not evidence of a passing signal check.
    """
    verdicts: list[str] = []
    for summary, directions in tasks:
        value = summary.get("verdict")
        value = (
            value
            if isinstance(value, str) and value in _VERDICT_SEVERITY
            else "no_signal_check"
        )
        configured = list(directions)
        analyses = summary.get("analyses")
        complete = bool(configured) and isinstance(analyses, dict)
        for name in configured:
            result = analyses.get(name) if isinstance(analyses, dict) else None
            complete = complete and _has_scored_subjects(result)
        if value == "ok" and not complete:
            value = "no_signal_check"
        verdicts.append(value)
    overall = worst_verdict(verdicts)
    return (
        "no_signal_check"
        if overall == "ok" and "no_signal_check" in verdicts
        else overall
    )


def build_summary(
    *,
    study_name: str,
    validation: StudyValidation,
    decoding_scores: xarray.DataArray | None = None,
    encoding_scores: xarray.DataArray | None = None,
    events: pd.DataFrame | None = None,
    scored_events: pd.DataFrame | None = None,
    dataset_info: tp.Any | None = None,
    task: str | None = None,
    tier: str | None = None,
) -> dict[str, tp.Any]:
    """Assemble the machine-readable validation summary for one (task of a) study.

    Parameters
    ----------
    study_name : str
        Registered study name.
    validation : StudyValidation
        Effective (already task-merged) validation config.
    decoding_scores, encoding_scores : xarray.DataArray or None
        Score arrays from the corresponding analysis steps; ``None`` skips that
        block.
    events : pd.DataFrame or None
        Built events, used for the dataset event-count summary when available.
    scored_events : pd.DataFrame or None
        *events* after the validation's ``events_transforms`` (what decoding
        scores), for the per-subject chance of a classification; ``None`` keeps
        the scalar chance for every subject.
    dataset_info : Study._info or None
        Study info object (``num_subjects`` / ``num_timelines`` /
        ``event_types_in_query``) for the dataset summary.
    task : str or None
        Task name for multi-task studies; ``None`` for single-task.
    tier : str or None
        Tier the run was executed at (e.g. ``"light"``); recorded so the agent
        knows which scope/compute the verdict was computed under.

    Returns
    -------
    dict
        The ``summary.json`` payload, including a top-level ``verdict`` that is
        the worst per-analysis verdict.
    """
    modality = modality_from_neuro(validation.neuro)
    default_scoring = validation.scoring or {}

    analyses: dict[str, dict[str, tp.Any]] = {}
    if decoding_scores is not None:
        dec = validation.decoding
        dec_scoring = dec.scoring if dec is not None else {}
        subject_chance = (
            None if scored_events is None else _subject_chance(validation, scored_events)
        )
        chance_by_subject = (
            None
            if subject_chance is None
            else {str(s).split("/", 1)[-1]: c for s, c in subject_chance.items()}
        )
        block = analyses["decoding"] = _verdict_for_analysis(
            decoding_scores,
            _metric_name(dec_scoring, default_scoring),
            modality,
            chance_override=getattr(dec, "chance_level", None),
            subject_chance=chance_by_subject,
        )
        if chance_by_subject is not None:
            scored_chances = [
                chance_by_subject.get(row["subject"]) for row in block["per_subject"]
            ]
            known_chances = [c for c in scored_chances if c is not None]
            if known_chances:
                block["class_counts"] = sorted({round(1 / c) for c in known_chances})
    if encoding_scores is not None:
        enc = validation.encoding
        enc_scoring = enc.scoring if enc is not None else {}
        analyses["encoding"] = _verdict_for_analysis(
            encoding_scores,
            _metric_name(enc_scoring, default_scoring),
            modality,
            chance_override=getattr(enc, "chance_level", None),
            # Encoding scores per channel/vertex (mean=False): search the spatial
            # ``dim`` for a focal effect instead of averaging it away.
            per_channel=True,
        )
    verdicts = [block["verdict"] for block in analyses.values()]
    overall = worst_verdict(verdicts)
    if overall == "ok" and "no_signal_check" in verdicts:
        overall = "no_signal_check"

    reasons = [
        f"{step}: {block['verdict']} (peak_r={block['grand_peak_r']}, flags={block['flags']})"
        for step, block in analyses.items()
        if block["verdict"] != "ok"
    ]

    dataset: dict[str, tp.Any] = {}
    if dataset_info is not None:
        dataset = {
            "n_subjects": getattr(dataset_info, "num_subjects", None),
            "n_timelines": getattr(dataset_info, "num_timelines", None),
            "event_types": sorted(
                getattr(dataset_info, "event_types_in_query", []) or []
            ),
        }
    if events is not None:
        dataset["n_events"] = int(len(events))
        if "type" in events.columns:
            dataset.setdefault(
                "event_types", sorted(str(t) for t in events["type"].unique())
            )

    # Subjects present in the dataset but absent from every scored analysis.
    n_excluded: int | None = None
    if events is not None and "subject" in events.columns and analyses:
        all_subjects = {str(s).split("/", 1)[-1] for s in events["subject"].unique()}
        scored_subjects: set[str] = set()
        for block in analyses.values():
            scored_subjects |= {str(r["subject"]) for r in block.get("per_subject", [])}
        n_excluded = max(0, len(all_subjects) - len(scored_subjects))

    return {
        "study": study_name,
        "task": task,
        "tier": tier,
        "event_type": validation.event_type,
        "epoch_window": [validation.start, validation.stop],
        "modality": modality,
        "dataset": dataset,
        "qc": {"n_subjects_excluded": n_excluded},
        "analyses": analyses,
        "verdict": overall,
        "verdict_reasons": reasons,
        "criteria": _CRITERIA.model_dump(mode="json"),
        "thresholds": {
            "flat_eps": FLAT_EPS,
            "leakage_threshold": LEAKAGE_THRESHOLD,
            "peak_latency_bands": {k: list(v) for k, v in PEAK_LATENCY_BANDS.items()},
        },
    }


def write_summary_json(summary: dict[str, tp.Any], output_dir: str | Path) -> Path:
    """Write *summary* to ``<output_dir>/summary.json`` and return the path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
