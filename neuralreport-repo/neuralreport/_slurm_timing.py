# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-job wall-clock accounting for the work a run sends to SLURM.

The driver blocks on the jobs it submits, so a phase timing does measure real
end-to-end wall time even once the per-subject scoring fans out
(:func:`neuralreport._placement._make_analysis_infra`).  What it cannot say is
anything *inside* that number: how the work split across workers, how much was
queue wait rather than compute, or that one subject died on its walltime while
its siblings finished early.  One four-hour encoding phase covering three
subjects can mean three balanced two-hour jobs or one straggler.

The jobs are recoverable after the fact.  exca records every submission in an
advisory ``jobs.db`` (``exca.steps.jobregistry``) in the step's folder, and
SLURM keeps start/end/elapsed in its accounting database.  Joining the two gives
real per-job wall times without instrumenting the workers.

This does not replace the phase breakdown, it decomposes it; the phase timings
stay the right headline, on the cluster and off it.

Everything here is best-effort: a missing ``sacct``, an unreadable registry or a
non-SLURM run yields an empty result rather than an error, because this only
feeds the report's Runtime section.
"""

import contextlib
import datetime
import logging
import os
import re
import sqlite3
import subprocess
import typing as tp
from pathlib import Path

logger = logging.getLogger(__name__)

# Job states that need no annotation in the report; anything else (TIMEOUT,
# FAILED, OUT_OF_MEMORY, CANCELLED) is worth showing next to the duration.
_QUIET_STATES = frozenset({"COMPLETED"})

_SACCT_TIMEOUT_S = 30

# ``infra.cluster`` values that can put jobs on SLURM (``auto`` resolves to it
# where it is reachable); any other route has nothing for ``sacct`` to report.
SLURM_CLUSTERS = frozenset({"slurm", "auto"})


class JobTiming(tp.NamedTuple):
    job_id: str
    state: str
    seconds: float
    #: Submit-to-start wait; ``None`` for a job that never started.
    queue_s: float | None = None


def _queue_seconds(submit: str, start: str) -> float | None:
    try:
        wait = (
            datetime.datetime.fromisoformat(start)
            - datetime.datetime.fromisoformat(submit)
        ).total_seconds()
    except ValueError:  # "Unknown" / "None" until the job starts
        return None
    return max(wait, 0.0)


def _registry_job_ids(folders: tp.Iterable[Path | str], since: float) -> set[str]:
    """SLURM job ids recorded in the step registries beside *folders*.

    *folders* are the ``CacheDict`` folders this run touched
    (:func:`neuralreport.cache_graph.record_cache_usage`); exca keeps a step's
    ``jobs.db`` in the step folder, the parent of its ``cache`` folder.  Reading
    only those confines the scan to this invocation's own steps -- a concurrent
    run of another study, task or config writes to other step folders -- and
    costs no walk over the shared cache.  Rows older than *since* belong to
    previous runs: a re-run that hits the cache submits nothing and should
    report nothing.
    """
    ids: set[str] = set()
    dbs = {p / "jobs.db" for f in folders for p in (Path(f), Path(f).parent)}
    for db in sorted(dbs):
        if not db.is_file():
            continue
        try:
            # ``closing``: sqlite3's own context manager ends the transaction but
            # leaves the connection (and its fd) open.  Read-only so the scan
            # never writes into the shared cache.
            with contextlib.closing(
                sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            ) as con:
                rows = con.execute(
                    "SELECT job_id FROM jobs WHERE cluster = 'slurm' "
                    "AND submitted_at >= ?",
                    (since,),
                ).fetchall()
        except sqlite3.Error as e:  # advisory registry: never fail the report
            logger.error("Could not read SLURM job registry (%s)", type(e).__name__)
            continue
        # An array task ("123_4") is accounted under its parent id.
        ids.update(str(job_id).split("_", 1)[0] for (job_id,) in rows)
    return ids


def _expand_job_id(job_id: str) -> set[str]:
    """Expand a compressed array id such as ``123_[0-3,5]`` into task ids."""
    match = re.fullmatch(r"(\d+)_\[([\d,:%\-]+)\]", job_id)
    if match is None:
        return {job_id}
    parent, array = match.groups()
    ids: set[str] = set()
    try:
        for span in array.split("%", 1)[0].split(","):
            bounds, _, stride = span.partition(":")
            first, _, last = bounds.partition("-")
            ids.update(
                f"{parent}_{i}"
                for i in range(int(first), int(last or first) + 1, int(stride or 1))
            )
    except ValueError:
        logger.warning("Could not expand SLURM array id %s", job_id)
        return {job_id}
    return ids


def _sacct(job_ids: tp.Iterable[str]) -> list[JobTiming]:
    """Ask SLURM for each job's state, elapsed seconds and queue wait."""
    ids = sorted({task for job_id in job_ids for task in _expand_job_id(job_id)})
    if not ids:
        return []
    cmd = [
        "sacct",
        "--jobs",
        ",".join(ids),
        "--allocations",  # one row per job, not per .batch/.extern step
        "--array",  # pending array tasks must not collapse into one row
        "--parsable2",
        "--noheader",
        "--format=JobID,State,ElapsedRaw,Submit,Start",
    ]
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_SACCT_TIMEOUT_S,
            check=True,
            env={**os.environ, "SLURM_TIME_FORMAT": "%Y-%m-%dT%H:%M:%S%z"},
        ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        logger.error("sacct unavailable (%s); skipping SLURM timings", e)
        return []
    timings: list[JobTiming] = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) not in (3, 5):
            continue
        job_id, state, elapsed = parts[:3]
        try:
            seconds = float(elapsed)
        except ValueError:
            continue
        queue_s = _queue_seconds(*parts[3:]) if len(parts) == 5 else None
        # "CANCELLED by 12345" and friends carry the reason in the state.
        state = state.split()[0] if state else ""
        timings.extend(
            JobTiming(task, state, seconds, queue_s)
            for task in sorted(_expand_job_id(job_id))
        )
    return timings


def collect_slurm_timings(
    folders: tp.Iterable[Path | str],
    since: float,
    *,
    prepare_stats: dict[str, dict[str, tp.Any]] | None = None,
) -> list[JobTiming]:
    """Query scoring and extractor jobs once; return scoring rows longest first.

    Scoring IDs come from the touched cache registries since *since* (epoch
    seconds). Extractor IDs come from *prepare_stats*, which is enriched in place.
    Empty scoring folders still allow extractor accounting off the scoring cluster.
    """
    try:
        ids = _registry_job_ids(folders, since)
    except OSError as e:
        logger.error("Could not read job registries: %s", e)
        ids = set()
    extractor_ids = {
        job
        for rec in (prepare_stats or {}).values()
        for job in rec.get("slurm_jobs") or ()
    }
    timings = _sacct(ids | extractor_ids)
    if prepare_stats is not None:
        add_task_stats(prepare_stats, timings=timings)
    return sorted(
        (t for t in timings if t.job_id in ids or t.job_id.split("_", 1)[0] in ids),
        key=lambda t: t.seconds,
        reverse=True,
    )


def _row_label(t: JobTiming) -> str:
    return t.job_id if t.state in _QUIET_STATES else f"{t.job_id} ({t.state})"


def add_task_stats(
    prepare_stats: dict[str, dict[str, tp.Any]],
    *,
    timings: tp.Sequence[JobTiming] | None = None,
) -> None:
    """Add SLURM task times to each :func:`collect_prepare_stats` record in place.

    ``slurm_task_max_s`` is the longest array task (that extractor's critical
    path once it started running); the gap to the record's ``seconds`` is queue
    wait plus driver overhead. ``slurm_task_total_s`` is job time consumed.
    Passing *timings*, including an empty sequence, reuses accounting already
    read by the caller. Omitting it preserves the standalone batched query.
    """
    jobs = {
        name: {
            task for job in rec.get("slurm_jobs") or () for task in _expand_job_id(job)
        }
        for name, rec in prepare_stats.items()
    }
    tasks = (
        _sacct({job for ids in jobs.values() for job in ids})
        if timings is None
        else timings
    )
    for name, rec in prepare_stats.items():
        own = {
            t.job_id: t
            for t in tasks
            if t.job_id in jobs[name] or t.job_id.split("_", 1)[0] in jobs[name]
        }
        if not own:
            continue
        rec["slurm_tasks"] = len(own)
        rec["slurm_task_max_s"] = max(t.seconds for t in own.values())
        rec["slurm_task_total_s"] = sum(t.seconds for t in own.values())
        failed = sorted({t.state for t in own.values()} - _QUIET_STATES - {"RUNNING"})
        if failed:
            rec["slurm_task_states"] = failed


def as_timing_rows(timings: tp.Sequence[JobTiming]) -> dict[str, float]:
    """``{label: seconds}`` for the Runtime table, annotating unhappy states."""
    return {_row_label(t): t.seconds for t in timings}


def as_queue_rows(timings: tp.Sequence[JobTiming]) -> dict[str, float]:
    """``{label: queue seconds}``, keyed like :func:`as_timing_rows`."""
    return {_row_label(t): t.queue_s for t in timings if t.queue_s is not None}
