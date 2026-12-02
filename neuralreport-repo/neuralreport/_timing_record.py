# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Small validators for stored invocation and cached subject timings."""

import logging
import math
from collections.abc import Mapping
from numbers import Integral, Real

logger = logging.getLogger(__name__)


def _mapping(value: object) -> dict:
    if not isinstance(value, Mapping):
        logger.warning("Skipping malformed timing mapping")
        return {}
    out = {}
    for key, item in value.items():
        if isinstance(key, str):
            out[key] = item
        else:
            logger.warning("Skipping non-string timing key")
    return out


def _seconds(value: object) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except (OverflowError, ValueError):
            seconds = math.nan
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    logger.warning("Skipping invalid timing duration")
    return None


def _durations(value: object) -> dict[str, float]:
    out = {}
    for key, duration in _mapping(value).items():
        seconds = _seconds(duration)
        if seconds is not None:
            out[key] = seconds
    return out


def _count(value: object) -> int | None:
    if isinstance(value, Integral) and not isinstance(value, bool):
        count = int(value)
        if count >= 0:
            return count
    logger.warning("Skipping invalid timing count")
    return None


def parse_phase_timings(value: object) -> dict[str, float]:
    """Validate report phase pairs without losing valid rows to a malformed one."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return _durations(value)
    if not isinstance(value, (list, tuple)):
        logger.warning("Skipping malformed phase timings")
        return {}
    phases = {}
    for row in value:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 2
            or not isinstance(row[0], str)
        ):
            logger.warning("Skipping malformed phase timing row")
            continue
        seconds = _seconds(row[1])
        if seconds is not None:
            phases[row[0]] = seconds
    return phases


def parse_subject_timings(value: object) -> dict[str, dict]:
    """Validate ``{subject: measurement}``; missing stages remain absent.

    Keep valid load/fit/score seconds, computation date, measurement identity,
    effective device and worker count. Malformed fields are logged and omitted
    without losing the other subjects or valid fields of the same measurement.
    """
    out = {}
    for subject, measurement in _mapping(value).items():
        record = _mapping(measurement)
        own: dict = {}
        for key in ("load_s", "fit_s", "score_s"):
            if key in record:
                seconds = _seconds(record[key])
                if seconds is not None:
                    own[key] = seconds
        for key in ("computed_at", "device", "measurement_id"):
            if key in record:
                if isinstance(record[key], str) and record[key]:
                    own[key] = record[key]
                else:
                    logger.warning("Skipping invalid subject timing metadata: %s", key)
        if "num_workers" in record:
            count = _count(record["num_workers"])
            if count is not None:
                own["num_workers"] = count
        if own:
            out[subject] = own
    return out


def parse_timing_block(value: object) -> dict:
    """Normalize a supported schema-0 block, skipping malformed observations.

    An absent or unsupported schema yields ``{}``. No duration is invented for
    a missing field, and invalid observations cannot contaminate statistics.
    """
    if value is None:
        return {}
    record = _mapping(value)
    if type(record.get("schema")) is not int or record["schema"] != 0:
        logger.warning("Skipping unsupported timing schema")
        return {}
    out: dict = {"schema": 0}
    for key in ("total_s", "accounted_s", "overhead_s"):
        if key in record:
            seconds = _seconds(record[key])
            if seconds is not None:
                out[key] = seconds
    for group in ("phases", "extractors", "sections", "slurm_jobs", "slurm_queue"):
        if group in record:
            out[group] = _durations(record[group])
    if "steps" in record:
        out["steps"] = {
            phase: _durations(steps) for phase, steps in _mapping(record["steps"]).items()
        }
    if "subject_compute" in record:
        out["subject_compute"] = {
            phase: parse_subject_timings(subjects)
            for phase, subjects in _mapping(record["subject_compute"]).items()
        }
    if "extractor_prepare" in record:
        prepared = {}
        for name, measurement in _mapping(record["extractor_prepare"]).items():
            own: dict = {}
            rec = _mapping(measurement)
            for key in ("seconds", "wait_s", "slurm_task_max_s", "slurm_task_total_s"):
                if key in rec:
                    seconds = _seconds(rec[key])
                    if seconds is not None:
                        own[key] = seconds
            for key in (
                "items",
                "cached",
                "computed",
                "from_concurrent_run",
                "slurm_tasks",
                "unaccounted",
            ):
                if key in rec:
                    count = _count(rec[key])
                    if count is not None:
                        own[key] = count
            if "provenance_available" in rec:
                if isinstance(rec["provenance_available"], bool):
                    own["provenance_available"] = rec["provenance_available"]
                else:
                    logger.warning("Skipping invalid prepare provenance availability")
            for key in ("slurm_jobs", "slurm_task_states"):
                if key in rec:
                    if isinstance(rec[key], list) and all(
                        isinstance(item, str) for item in rec[key]
                    ):
                        own[key] = list(rec[key])
                    else:
                        logger.warning("Skipping invalid prepare metadata: %s", key)
            if own:
                prepared[name] = own
        out["extractor_prepare"] = prepared
    for key in ("cluster", "mode", "recorded_at", "recorded_at_source"):
        if key in record:
            if isinstance(record[key], str) or (
                record[key] is None and key in ("cluster", "mode")
            ):
                out[key] = record[key]
            else:
                logger.warning("Skipping invalid timing metadata: %s", key)
    if "context" in record:
        out["context"] = {}
        for key, item in _mapping(record["context"]).items():
            if key in ("study", "task", "tier", "analysis", "cluster"):
                if item is None or isinstance(item, str):
                    out["context"][key] = item
                else:
                    logger.warning("Skipping invalid timing context: %s", key)
    return out
