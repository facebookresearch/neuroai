# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
import sqlite3
import subprocess
import typing as tp
from pathlib import Path

import pytest

from neuralreport import _slurm_timing


def _write_registry(folder: Path, rows: list[tuple[str, str, str, float]]) -> None:
    """Write an exca-shaped ``jobs.db`` of ``(item_uid, cluster, job_id, submitted_at)``."""
    folder.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(folder / "jobs.db")
    con.execute(
        "CREATE TABLE jobs (item_uid TEXT PRIMARY KEY, cluster TEXT NOT NULL, "
        "job_id TEXT NOT NULL, submitted_at REAL NOT NULL)"
    )
    con.executemany("INSERT INTO jobs VALUES (?, ?, ?, ?)", rows)
    con.commit()
    con.close()


def _fake_sacct(monkeypatch, stdout: str) -> dict[str, tp.Any]:
    """Stub ``sacct`` and capture the command and subprocess options."""
    seen: dict[str, tp.Any] = {"calls": 0}

    def run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        seen["calls"] += 1
        seen["cmd"] = cmd
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(_slurm_timing.subprocess, "run", run)
    return seen


def _failing_sacct(monkeypatch: pytest.MonkeyPatch, failure: str) -> list:
    """Stub ``sacct`` failing as *failure* says; returns the commands it ran."""
    calls = []

    def run(cmd: tp.Any, **kwargs: tp.Any) -> tp.Any:
        calls.append(cmd)
        if failure == "missing":
            raise FileNotFoundError("sacct")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        if failure == "failed":
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(_slurm_timing.subprocess, "run", run)
    return calls


def _step(cache: Path, name: str, rows: list[tuple[str, str, str, float]]) -> Path:
    """A step folder holding a ``jobs.db``; returns its ``cache`` folder, which is
    what the run records as touched."""
    step = cache / name
    _write_registry(step, rows)
    return step / "cache"


def test_collect_reads_job_ids_and_asks_sacct(tmp_path: Path, monkeypatch) -> None:
    touched = _step(
        tmp_path,
        "name=Demo2025-abc/step-1",
        [
            ("sub-01", "slurm", "4062364_0", 100.0),
            ("sub-02", "slurm", "4062364_1", 100.0),
        ],
    )
    seen = _fake_sacct(
        monkeypatch,
        "4062364_0|COMPLETED|7875\n4062364_1|COMPLETED|14249\n",
    )
    timings = _slurm_timing.collect_slurm_timings([touched], since=50.0)
    msg = "array tasks are accounted under their parent: sacct is asked once"
    assert "4062364" in seen["cmd"], msg
    assert "4062364_0" not in seen["cmd"], msg
    assert timings == [
        _slurm_timing.JobTiming("4062364_1", "COMPLETED", 14249.0),
        _slurm_timing.JobTiming("4062364_0", "COMPLETED", 7875.0),
    ], "longest first: the slowest job is the run's critical path"


def test_collect_ignores_jobs_from_earlier_runs(tmp_path: Path, monkeypatch) -> None:
    touched = _step(tmp_path, "s", [("sub-01", "slurm", "111", 100.0)])
    seen = _fake_sacct(monkeypatch, "111|COMPLETED|60\n")
    msg = "a cache-hit rerun submits nothing: no ids, sacct never invoked"
    assert _slurm_timing.collect_slurm_timings([touched], since=200.0) == [], msg
    assert "cmd" not in seen, msg


def test_collect_reads_only_the_steps_this_run_touched(
    tmp_path: Path, monkeypatch
) -> None:
    mine = _step(tmp_path, "name=Demo2025-abc/decod", [("a", "slurm", "111", 100.0)])
    _step(tmp_path, "name=Demo2025-abc/encod", [("b", "slurm", "222", 100.0)])
    _step(tmp_path, "name=Demo2025Bold-def/decod", [("c", "slurm", "333", 100.0)])
    seen = _fake_sacct(monkeypatch, "111|COMPLETED|60\n")
    _slurm_timing.collect_slurm_timings(
        [mine, tmp_path / "name=Demo2025-abc"], since=50.0
    )
    msg = "concurrent runs share the cache root and time window, not the steps"
    assert seen["cmd"][seen["cmd"].index("--jobs") + 1] == "111", msg


def test_collect_survives_a_missing_sacct_or_registry(
    tmp_path: Path, monkeypatch
) -> None:
    touched = _step(tmp_path, "s", [("a", "slurm", "111", 100.0)])
    _failing_sacct(monkeypatch, "missing")
    msg = "off-cluster the report still renders, without the table"
    assert _slurm_timing.collect_slurm_timings([touched], since=50.0) == [], msg
    assert (
        _slurm_timing.collect_slurm_timings([tmp_path / "missing" / "cache"], since=0.0)
        == []
    )
    assert _slurm_timing.collect_slurm_timings([], since=0.0) == []


def test_rows_annotate_only_unhappy_states() -> None:
    rows = _slurm_timing.as_timing_rows(
        [
            _slurm_timing.JobTiming("1", "COMPLETED", 10.0),
            _slurm_timing.JobTiming("2", "TIMEOUT", 20.0),
            _slurm_timing.JobTiming("3", "OUT_OF_MEMORY", 30.0),
        ]
    )
    assert rows == {"1": 10.0, "2 (TIMEOUT)": 20.0, "3 (OUT_OF_MEMORY)": 30.0}


def test_sacct_queue_time_from_submit_and_start(monkeypatch) -> None:
    _fake_sacct(
        monkeypatch,
        "9_0|COMPLETED|100|2026-10-02T17:38:10|2026-10-02T17:40:10\n"
        "9_1|CANCELLED by 1|0|2026-10-02T17:38:10|Unknown\n",
    )
    timings = _slurm_timing._sacct(["9"])
    assert timings == [
        _slurm_timing.JobTiming("9_0", "COMPLETED", 100.0, 120.0),
        _slurm_timing.JobTiming("9_1", "CANCELLED", 0.0, None),
    ], "submit-to-start is the queue wait; a job that never started has none"
    assert _slurm_timing.as_queue_rows(timings) == {"9_0": 120.0}


@pytest.mark.parametrize(
    "submit,start",
    [
        ("2026-03-08T01:50:00-0500", "2026-03-08T03:10:00-0400"),
        ("2026-11-01T01:50:00-0400", "2026-11-01T01:10:00-0500"),
    ],
    ids=["spring-forward", "fall-back"],
)
def test_sacct_queue_time_across_clock_changes(
    monkeypatch: pytest.MonkeyPatch, submit: str, start: str
) -> None:
    seen = _fake_sacct(monkeypatch, f"9_0|COMPLETED|100|{submit}|{start}\n")
    timings = _slurm_timing._sacct(["9"])
    assert seen["env"]["SLURM_TIME_FORMAT"].endswith("%z")
    assert timings == [_slurm_timing.JobTiming("9_0", "COMPLETED", 100.0, 1200.0)]
    assert _slurm_timing.as_queue_rows(timings) == {"9_0": 1200.0}


@pytest.mark.parametrize("time_format", [None, "%a %H:%M", "relative", "standard"])
def test_sacct_overrides_only_its_timestamp_environment(
    monkeypatch: pytest.MonkeyPatch, time_format: str | None
) -> None:
    if time_format is None:
        monkeypatch.delenv("SLURM_TIME_FORMAT", raising=False)
    else:
        monkeypatch.setenv("SLURM_TIME_FORMAT", time_format)
    monkeypatch.setenv("NR_TIMING_TEST", "inherited")
    parent = dict(os.environ)
    seen = _fake_sacct(
        monkeypatch,
        "9_0|COMPLETED|100|2026-10-02T23:59:10|2026-10-03T00:01:10\n",
    )
    assert _slurm_timing._sacct(["9", "9"]) == [
        _slurm_timing.JobTiming("9_0", "COMPLETED", 100.0, 120.0)
    ]
    assert seen["env"] == {**parent, "SLURM_TIME_FORMAT": "%Y-%m-%dT%H:%M:%S%z"}
    assert dict(os.environ) == parent
    assert seen["timeout"] == 30
    assert seen["check"] is True
    assert "--array" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--jobs") + 1] == "9"


def test_sacct_expands_compressed_array_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_sacct(
        monkeypatch,
        "9_[0-2,4-8:2%3]|PENDING|0|2026-10-02T17:38:10|Unknown\n",
    )
    tasks = _slurm_timing._sacct(["9_[0-2,4-8:2%3]", "9_0"])
    expected = [f"9_{i}" for i in (0, 1, 2, 4, 6, 8)]
    assert [t.job_id for t in tasks] == expected
    assert all(t.queue_s is None for t in tasks)
    assert seen["cmd"][seen["cmd"].index("--jobs") + 1] == ",".join(expected)


def test_task_stats_batches_and_partitions_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_sacct(
        monkeypatch,
        "12_0|COMPLETED|10\n"
        "12_1|TIMEOUT|20\n"
        "12_2|RUNNING|30\n"
        "123_0|COMPLETED|999\n"
        "9_[0-2,4]|PENDING|0\n"
        "8|COMPLETED|7\n",
    )
    stats: dict[str, dict[str, tp.Any]] = {
        "all": {"slurm_jobs": ["12", "12", "8"]},
        "empty": {"slurm_jobs": []},
        "missing": {"slurm_jobs": ["7"]},
        "no_jobs": {"seconds": 1.0},
        "pending": {"slurm_jobs": ["9"]},
        "selected": {"slurm_jobs": ["12_1", "9_[1-2]"]},
        "shared": {"slurm_jobs": ["12", "12_0"]},
    }
    _slurm_timing.add_task_stats(stats)
    assert seen["calls"] == 1
    assert seen["cmd"][seen["cmd"].index("--jobs") + 1] == ("12,12_0,12_1,7,8,9,9_1,9_2")
    assert stats["all"] == {
        "slurm_jobs": ["12", "12", "8"],
        "slurm_tasks": 4,
        "slurm_task_max_s": 30.0,
        "slurm_task_total_s": 67.0,
        "slurm_task_states": ["TIMEOUT"],
    }
    assert stats["pending"]["slurm_tasks"] == 4
    assert stats["pending"]["slurm_task_total_s"] == 0
    assert stats["pending"]["slurm_task_states"] == ["PENDING"]
    assert stats["selected"]["slurm_tasks"] == 3
    assert stats["selected"]["slurm_task_total_s"] == 20
    assert stats["shared"]["slurm_tasks"] == 3
    assert stats["shared"]["slurm_task_total_s"] == 60
    assert stats["empty"] == {"slurm_jobs": []}
    assert stats["missing"] == {"slurm_jobs": ["7"]}
    assert stats["no_jobs"] == {"seconds": 1.0}


def test_task_stats_does_not_query_without_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_sacct(monkeypatch, "")
    _slurm_timing.add_task_stats({})
    _slurm_timing.add_task_stats({"a": {}, "b": {"slurm_jobs": []}})
    assert seen["calls"] == 0


@pytest.mark.parametrize("failure", ["empty", "missing", "timeout", "failed"])
def test_task_stats_accounting_failure_is_one_best_effort_query(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    calls = _failing_sacct(monkeypatch, failure)
    stats = {"a": {"slurm_jobs": ["1"]}, "b": {"slurm_jobs": ["2"]}}
    _slurm_timing.add_task_stats(stats)
    assert len(calls) == 1
    assert stats == {"a": {"slurm_jobs": ["1"]}, "b": {"slurm_jobs": ["2"]}}


def test_collect_unions_scoring_and_extractors_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched = _step(tmp_path, "score", [("a", "slurm", "12_0", 100.0)])
    seen = _fake_sacct(
        monkeypatch,
        "12_0|COMPLETED|10\n12_1|TIMEOUT|20\n23_0|COMPLETED|100\n",
    )
    stats: dict[str, dict[str, tp.Any]] = {
        "shared": {"slurm_jobs": ["12", "12"]},
        "extractor": {"slurm_jobs": ["23"]},
        "missing": {"slurm_jobs": ["34"]},
    }
    rows = _slurm_timing.collect_slurm_timings(
        iter([touched, touched]), 50, prepare_stats=stats
    )
    assert seen["calls"] == 1
    assert seen["cmd"][seen["cmd"].index("--jobs") + 1] == "12,23,34"
    assert rows == [
        _slurm_timing.JobTiming("12_1", "TIMEOUT", 20),
        _slurm_timing.JobTiming("12_0", "COMPLETED", 10),
    ]
    assert stats["shared"]["slurm_tasks"] == 2
    assert stats["shared"]["slurm_task_total_s"] == 30
    assert stats["extractor"]["slurm_task_max_s"] == 100
    assert stats["missing"] == {"slurm_jobs": ["34"]}


@pytest.mark.parametrize("registry_fails", [False, True])
def test_collect_extractors_without_scoring_cluster(
    monkeypatch: pytest.MonkeyPatch, registry_fails: bool
) -> None:
    if registry_fails:

        def fail(*args: tp.Any) -> tp.NoReturn:
            raise OSError("unreadable registry")

        monkeypatch.setattr(_slurm_timing, "_registry_job_ids", fail)
    seen = _fake_sacct(monkeypatch, "23_0|COMPLETED|100\n")
    stats: dict[str, dict[str, tp.Any]] = {"extractor": {"slurm_jobs": ["23"]}}
    assert _slurm_timing.collect_slurm_timings([], 50, prepare_stats=stats) == []
    assert seen["calls"] == 1, "a registry failure still queries the extractors"
    assert stats["extractor"]["slurm_task_total_s"] == 100


@pytest.mark.parametrize("failure", ["empty", "missing", "timeout"])
def test_union_query_missing_accounting_does_not_retry(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched = _step(tmp_path, "score", [("a", "slurm", "12", 100.0)])
    calls = _failing_sacct(monkeypatch, failure)
    stats = {"extractor": {"slurm_jobs": ["23"]}}
    assert _slurm_timing.collect_slurm_timings([touched], 50, prepare_stats=stats) == []
    assert len(calls) == 1
    assert stats == {"extractor": {"slurm_jobs": ["23"]}}


@pytest.mark.parametrize(
    "timings", [[], [_slurm_timing.JobTiming("12_1", "COMPLETED", 7)]]
)
def test_add_task_stats_reuses_optional_preread_even_when_empty(
    timings: list[_slurm_timing.JobTiming], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_sacct(monkeypatch, "99|COMPLETED|999\n")
    stats: dict[str, dict[str, tp.Any]] = {
        "extractor": {"slurm_jobs": ["12"]},
        "unrelated": {"slurm_jobs": ["34"]},
    }
    _slurm_timing.add_task_stats(stats, timings=timings)
    assert seen["calls"] == 0
    assert stats["unrelated"] == {"slurm_jobs": ["34"]}
    if timings:
        assert stats["extractor"]["slurm_task_total_s"] == 7
    else:
        assert stats["extractor"] == {"slurm_jobs": ["12"]}
