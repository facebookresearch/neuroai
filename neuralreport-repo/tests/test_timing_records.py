# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Stored timing validation and aggregation over isolated synthetic snapshots."""

import copy
import math
import typing as tp
from pathlib import Path
from types import MappingProxyType

import pytest
from helpers import write_snapshot

from neuralreport._timing_record import parse_subject_timings, parse_timing_block
from neuralreport.report.runtime import render_timing_tables
from neuralreport.timings import (
    _stats,
    aggregate_timings,
    grouped_timings,
    load_timing_blocks,
)


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "bad",
        {"schema": 1},
        {"schema": 2},
        {},
        {"schema": True},
        {"schema": False},
        {"schema": 0.0},
    ],
)
def test_unsupported_or_malformed_blocks_are_skipped(value: object) -> None:
    assert parse_timing_block(value) == {}


@pytest.mark.parametrize(
    "value", [None, [], "1", True, -1, float("nan"), float("inf"), 10**400]
)
def test_invalid_durations_never_become_measurements(
    value: object, caplog: tp.Any
) -> None:
    block = parse_timing_block(
        {
            "schema": 0,
            "total_s": value,
            "phases": {"bad": value, "zero": 0},
            "steps": {"decoding": {"bad": value, "good": 2}},
            "extractor_prepare": {"bad": {"seconds": value}},
            "subject_compute": {"decoding": {"a": {"load_s": value, "fit_s": 3}}},
        }
    )
    assert "total_s" not in block
    assert block["phases"] == {"zero": 0.0}
    assert block["steps"] == {"decoding": {"good": 2.0}}
    assert block["extractor_prepare"] == {}
    assert block["subject_compute"] == {"decoding": {"a": {"fit_s": 3.0}}}
    assert "Skipping invalid timing duration" in caplog.text


def test_preserves_supported_fields_without_mutating_input() -> None:
    value = {
        "schema": 0,
        "total_s": 10,
        "accounted_s": 8,
        "overhead_s": 2,
        "phases": {"decoding": 5},
        "extractors": {"Feature": 2},
        "sections": {"runtime": 0},
        "steps": {"decoding": {"load": 3}},
        "slurm_jobs": {"123": 4},
        "slurm_queue": {"123": 0},
        "extractor_prepare": {
            "Feature": {
                "provenance_available": False,
                "seconds": 2,
                "unaccounted": 1,
                "wait_s": 0,
                "items": 2,
                "cached": 1,
                "computed": 1,
                "from_concurrent_run": 0,
                "slurm_tasks": 2,
                "slurm_task_max_s": 2,
                "slurm_task_total_s": 3,
                "slurm_jobs": ["123"],
                "slurm_task_states": ["TIMEOUT"],
            }
        },
        "subject_compute": {
            "decoding": {
                "a": {
                    "computed_at": "2026-11-07T00:00:00+00:00",
                    "device": "cuda:2",
                    "fit_s": 2,
                    "load_s": 1,
                    "measurement_id": "id-a",
                    "num_workers": 4,
                    "score_s": 0,
                }
            }
        },
        "context": {
            "study": "StudyA",
            "task": None,
            "tier": None,
            "analysis": "digest",
            "cluster": "inline",
        },
        "cluster": "inline",
        "mode": "cached",
        "recorded_at": "2026-11-07T00:00:00+00:00",
        "recorded_at_source": "file_mtime",
    }
    original = copy.deepcopy(value)
    parsed = parse_timing_block(MappingProxyType(value))
    assert parsed == original
    assert value == original
    parsed["extractor_prepare"]["Feature"]["slurm_jobs"].append("456")
    assert value == original
    assert isinstance(parsed["total_s"], float)


@pytest.mark.parametrize(
    "group",
    [
        "extractors",
        "extractor_prepare",
        "phases",
        "sections",
        "slurm_jobs",
        "slurm_queue",
        "steps",
        "subject_compute",
        "context",
    ],
)
def test_malformed_groups_do_not_hide_valid_totals(group: str) -> None:
    block = parse_timing_block({"schema": 0, "total_s": 0, group: [1, 2]})
    assert block["total_s"] == 0
    assert block[group] == {}


def test_malformed_nested_mappings_and_metadata() -> None:
    block = parse_timing_block(
        {
            "schema": 0,
            "steps": {"bad": None, "ok": {"a": 1, 123: 2}},
            "subject_compute": {"bad": [], "ok": {"a": None, "b": {"score_s": 2}}},
            "extractor_prepare": {
                "bad": None,
                "ok": {
                    "seconds": 0,
                    "items": -1,
                    "cached": True,
                    "computed": 1.5,
                    "slurm_jobs": "123",
                    "slurm_task_states": [None],
                },
            },
            "context": {"study": [], "tier": None, "analysis": "digest"},
            "mode": [],
            "recorded_at": {},
        }
    )
    assert block == {
        "schema": 0,
        "steps": {"bad": {}, "ok": {"a": 1.0}},
        "subject_compute": {"bad": {}, "ok": {"b": {"score_s": 2.0}}},
        "extractor_prepare": {"ok": {"seconds": 0.0}},
        "context": {"tier": None, "analysis": "digest"},
    }
    assert (
        parse_subject_timings(
            {
                "a": {
                    "device": [],
                    "num_workers": True,
                    "measurement_id": "",
                    "computed_at": 1,
                }
            }
        )
        == {}
    )


@pytest.mark.parametrize("count,p95", [(1, 1), (12, 12), (19, 19), (20, 19), (100, 95)])
def test_p95_is_nearest_rank(count: int, p95: int) -> None:
    stats = _stats([float(i) for i in range(1, count + 1)])
    assert stats.p95_s == p95
    assert stats.n == count
    assert stats.mean_s == (count + 1) / 2
    assert stats.median_s == (count + 1) / 2


def test_finite_extreme_durations_do_not_overflow_statistics() -> None:
    stats = _stats([1e308, 1e308])
    assert stats.mean_s == stats.median_s == stats.p95_s == 1e308
    assert math.isfinite(stats.mean_s)


def test_default_mode_counts_cold_cached_work_and_only_latest_snapshots(
    tmp_path: Path,
) -> None:
    for key, seconds, mode, stamp in (
        ("a", 999, "force", "20260101T000000Z"),
        ("a", 10, "cached", "20260102T000000Z"),
        ("b", 30, "force", "20260101T000000Z"),
    ):
        write_snapshot(
            tmp_path,
            key,
            {"timings": {"schema": 0, "mode": mode, "total_s": seconds}},
            stamp=stamp,
        )
    stats = aggregate_timings(tmp_path)["total"]["total_s"]
    assert stats.n == 2 and stats.mean_s == 20
    assert len(load_timing_blocks(tmp_path)) == 2
    assert aggregate_timings(tmp_path, mode="force")["total"]["total_s"].mean_s == 30
    assert load_timing_blocks(tmp_path, mode="cached")[0]["total_s"] == 10


def test_invalid_entries_do_not_abort_aggregation_and_missing_is_not_zero(
    tmp_path: Path,
) -> None:
    for key, block in (
        (
            "a",
            {
                "schema": 0,
                "total_s": 0,
                "phases": {"good": 0, "bad": "bad"},
                "subject_compute": {"decoding": {"a": {"load_s": 0}, "bad": None}},
            },
        ),
        (
            "b",
            {
                "schema": 0,
                "total_s": float("nan"),
                "phases": [],
                "steps": {"bad": None},
                "subject_compute": {"decoding": {"a": {"fit_s": 4, "score_s": -1}}},
            },
        ),
        ("c", {"schema": 2, "total_s": 99}),
    ):
        write_snapshot(tmp_path, key, {"timings": block})
    stats = aggregate_timings(tmp_path)
    assert stats["total"]["total_s"].n == 1
    assert stats["total"]["total_s"].mean_s == 0
    assert stats["phases"]["good"].n == 1
    assert stats["subject_compute"]["decoding: load_s"].n == 1
    assert stats["subject_compute"]["decoding: fit_s"].mean_s == 4
    assert "decoding: score_s" not in stats["subject_compute"]


def test_invalid_entries_do_not_abort_subject_or_prepare_rendering() -> None:
    table = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "subject_compute": {
                    "decoding": {
                        "bad-subject": None,
                        "partial": {"load_s": 0, "fit_s": "bad", "score_s": float("nan")},
                    }
                },
            }
        )
    )
    assert "bad-subject" not in table
    assert '<td class="num">0.0s</td>' in table
    assert '<td class="num"></td>' in table
    prepared = render_timing_tables(
        parse_timing_block(
            {
                "schema": 0,
                "extractor_prepare": {
                    "bad-extractor": None,
                    "good": {"seconds": 0, "wait_s": float("inf")},
                },
            }
        )
    )
    assert "bad-extractor" not in prepared
    assert "0.0s" in prepared
    assert "nan" not in table and "inf" not in prepared


def _populations(tmp_path: Path) -> None:
    for key, tier, analysis, subjects in (
        (
            "a_light",
            "light",
            "config-a",
            {"a": {"load_s": 10, "measurement_id": "id-a", "device": "cpu"}},
        ),
        (
            "a_full",
            "full",
            "config-a",
            {
                "a": {"load_s": 10, "measurement_id": "id-a", "device": "cpu"},
                "b": {"load_s": 20, "measurement_id": "id-b", "device": "cuda"},
            },
        ),
        (
            "a_variant",
            "full",
            "config-b",
            {"a": {"load_s": 60, "measurement_id": "id-c", "device": "cuda"}},
        ),
    ):
        write_snapshot(
            tmp_path,
            key,
            {
                "study": "StudyA",
                "task": "word",
                "tier": tier,
                "timings": {
                    "schema": 0,
                    "total_s": 100,
                    "accounted_s": 80,
                    "overhead_s": 20,
                    "context": {"analysis": analysis, "cluster": "inline"},
                    "subject_compute": {"decoding": subjects},
                    "slurm_jobs": {"job": 5},
                    "slurm_queue": {"job": 0},
                },
            },
        )


def test_unique_measurements_not_subject_labels_define_sampling(tmp_path: Path) -> None:
    _populations(tmp_path)
    unique = aggregate_timings(tmp_path)
    appearances = aggregate_timings(tmp_path, subject_sampling="appearances")
    stats = unique["subject_compute"]["decoding: load_s"]
    assert stats.n == 3 and stats.mean_s == 30
    weighted = appearances["subject_compute"]["decoding: load_s"]
    assert weighted.n == 4 and weighted.mean_s == 25
    assert unique["total"]["total_s"].n == appearances["total"]["total_s"].n == 3
    assert unique["total"]["accounted_s"].mean_s == 80
    assert unique["total"]["overhead_s"].mean_s == 20
    assert unique["slurm_jobs"]["job"].mean_s == 5
    assert unique["slurm_queue"]["job"].mean_s == 0


def test_measurements_without_ids_are_not_deduplicated_by_subject(tmp_path: Path) -> None:
    for key in ("a_light", "a_full"):
        write_snapshot(
            tmp_path,
            key,
            {
                "timings": {
                    "schema": 0,
                    "subject_compute": {"decoding": {"same-subject": {"load_s": 10}}},
                }
            },
        )
    assert aggregate_timings(tmp_path)["subject_compute"]["decoding: load_s"].n == 2


def test_unique_sampling_preserves_valid_stages_from_partial_appearances(
    tmp_path: Path,
) -> None:
    for key, stages in (
        ("a_light", {"load_s": 10}),
        ("a_full", {"load_s": 10, "fit_s": 0}),
    ):
        write_snapshot(
            tmp_path,
            key,
            {
                "timings": {
                    "schema": 0,
                    "subject_compute": {
                        "decoding": {"a": {"measurement_id": "id-a", **stages}}
                    },
                }
            },
        )
    stats = aggregate_timings(tmp_path)["subject_compute"]
    assert stats["decoding: load_s"].n == 1
    assert stats["decoding: fit_s"].n == 1
    assert stats["decoding: fit_s"].mean_s == 0


@pytest.mark.parametrize(
    "by,value", [("study", "StudyA"), ("task", "word"), ("cluster", "inline")]
)
def test_grouping_by_shared_context(tmp_path: Path, by: tp.Any, value: str) -> None:
    _populations(tmp_path)
    groups = grouped_timings(tmp_path, by=by)
    assert set(groups) == {value}
    assert groups[value]["subject_compute"]["decoding: load_s"].n == 3


def test_grouped_populations_separate_analyses_tiers_and_devices(tmp_path: Path) -> None:
    _populations(tmp_path)
    analyses = grouped_timings(tmp_path, by="analysis")
    assert analyses["config-a"]["subject_compute"]["decoding: load_s"].mean_s == 15
    assert analyses["config-b"]["subject_compute"]["decoding: load_s"].mean_s == 60
    tiers = grouped_timings(tmp_path, by="tier")
    assert tiers["light"]["subject_compute"]["decoding: load_s"].n == 1
    assert tiers["full"]["subject_compute"]["decoding: load_s"].n == 3
    devices = grouped_timings(tmp_path, by="device")
    assert set(devices["cpu"]) == {"subject_compute"}
    assert devices["cpu"]["subject_compute"]["decoding: load_s"].n == 1
    assert devices["cuda"]["subject_compute"]["decoding: load_s"].mean_s == 40
    weighted = grouped_timings(tmp_path, by="device", subject_sampling="appearances")
    assert weighted["cpu"]["subject_compute"]["decoding: load_s"].n == 2


def test_context_envelope_and_missing_context_are_preserved(tmp_path: Path) -> None:
    write_snapshot(
        tmp_path,
        "a",
        {
            "study": "IndexStudy",
            "tier": "full",
            "device": "MEG",
            "timings": {
                "schema": 0,
                "total_s": 1,
                "context": {"study": "ActualStudy", "task": None, "tier": None},
                "subject_compute": {"decoding": {"a": {"load_s": 1}}},
            },
        },
    )
    block = load_timing_blocks(tmp_path)[0]
    assert block["context"] == {"study": "ActualStudy", "task": None, "tier": None}
    assert grouped_timings(tmp_path, by="study")["ActualStudy"]["total"]["total_s"].n == 1
    assert set(grouped_timings(tmp_path, by="tier")) == {None}
    assert set(grouped_timings(tmp_path, by="analysis")) == {None}
    assert set(grouped_timings(tmp_path, by="device")) == {None}


def test_invalid_aggregation_arguments_and_empty_results(tmp_path: Path) -> None:
    assert aggregate_timings(tmp_path) == {}
    assert grouped_timings(tmp_path, by="study") == {}
    with pytest.raises(ValueError, match="subject_sampling"):
        aggregate_timings(tmp_path, subject_sampling="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="subject_sampling"):
        grouped_timings(tmp_path, by="study", subject_sampling="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="by must"):
        grouped_timings(tmp_path, by="bad")  # type: ignore[arg-type]
