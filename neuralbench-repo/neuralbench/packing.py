# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pack pending experiments into fewer scheduler jobs via exca's ``Parallel``.

One job per experiment hits array limits on large grids. This dispatches the
pending experiments as one ``Parallel`` sweep into ``ceil(pending / N)`` array
elements. Each variant delegates to the experiment's own ``run()``, so results
still cache under each experiment's ``TaskInfra`` — re-running without packing
reuses them.
"""

from __future__ import annotations

import logging
import math
import time
import typing as tp

import exca
import pydantic
from exca.steps import backends, identity, items, utils
from exca.steps.base import Runner, Step
from exca.steps.helpers import Parallel

from neuraltrain.utils import BaseExperiment

LOGGER = logging.getLogger(__name__)

# TaskInfra.cluster -> steps backend class, for every value TaskInfra accepts.
_BACKENDS = {
    None: "Cached",
    "auto": "Auto",
    "local": "LocalProcess",
    "slurm": "Slurm",
    "debug": "SubmititDebug",
}


class _ExperimentStep(Step):
    """A steps wrapper delegating to a ``TaskInfra`` experiment's ``run()``.

    Identity is the experiment's uid (``exp_uid``); the experiment rides in a
    ``PrivateAttr`` because ``BaseExperiment`` is not a discriminated model and
    would not survive ``Parallel``'s step re-validation as a field — a private
    attr is excluded from the uid yet pickled to workers. A failure is isolated
    (logged, not raised) so it does not abort the rest of the packed element; it
    is still recorded in the experiment's own ``TaskInfra`` (status ``failed``).
    """

    exp_uid: str
    _experiment: BaseExperiment = pydantic.PrivateAttr()

    def bind(self, experiment: BaseExperiment) -> _ExperimentStep:
        self._experiment = experiment
        return self

    def _run(self, value: tp.Any = None) -> None:
        try:
            self._experiment.run()  # caches under the experiment's own TaskInfra
        except Exception:
            LOGGER.exception("Packed experiment %s failed; skipping", self.exp_uid)


def _should_submit_experiment(experiment: BaseExperiment) -> bool:
    """Whether an experiment needs (re-)submission (TaskInfra status/mode filter)."""
    status = experiment.infra.status()
    mode = experiment.infra.mode
    if mode == "read-only":
        return False
    return (
        status == "not submitted"
        or mode == "force"
        or (status == "failed" and mode == "retry")
    )


def _backend_config(infra: tp.Any, folder: tp.Any, max_jobs: int) -> dict[str, tp.Any]:
    """Translate one experiment's ``TaskInfra`` into a steps backend config.

    Resources come from a single infra (group by resources before packing if they
    differ). Keeps every infra field the backend also accepts — ``TaskInfra``
    prefixes slurm-only fields (``slurm_partition``), the backend does not.
    The mode stays ``"cached"``: exca's ``"force"`` cancels the whole array of any
    job recorded for a step, even a dead one whose siblings still run.
    ``submit_packed`` clears the wrappers' own markers instead.
    """
    cluster = getattr(infra, "cluster", None)
    if cluster not in _BACKENDS:
        raise ValueError(f"unsupported infra.cluster={cluster!r}")
    name = _BACKENDS[cluster]
    fields = getattr(backends, name).model_fields
    shared = {
        k.removeprefix("slurm_"): v
        for k, v in infra.model_dump(exclude_defaults=True).items()
    }
    cfg = {k: v for k, v in shared.items() if k in fields}
    cfg |= {"backend": name, "folder": folder, "mode": "cached"}
    if name != "Cached":  # Cached runs in-process; no packing knob
        cfg["max_jobs"] = max_jobs
    return cfg


class _Sweep(Parallel):
    """A ``Parallel`` whose jobs can be submitted without waiting for them."""

    def submit(self) -> list[tp.Any]:
        """Submit and return the jobs; none if the backend ran the steps in-process."""
        assert self.infra is not None
        runs = []
        for variant in self.steps:
            step = utils.resolved_step(variant)
            uid = identity.materialize_uid(step, identity.NoValue())
            batch = items.StepItems(source={uid: identity.NoValue()}, uids=[uid])
            runs.append((Runner(outer_step=variant), step, batch))
        submission = backends.CacheDispatch(self.infra, runs).submit()
        return [] if submission is None else submission._jobs


def _step(experiment: BaseExperiment, backend: tp.Any) -> _ExperimentStep:
    # cluster=None so run() computes in-process in the worker (not a nested
    # submission); cluster is excluded from the uid, so caching is unchanged.
    return _ExperimentStep(exp_uid=experiment.infra.uid(), infra=backend).bind(
        experiment.infra.clone_obj({"infra.cluster": None})
    )


class _InFlight:
    """A packed experiment that an earlier submission is running, as a job."""

    POLL_S: tp.ClassVar[float] = 30.0

    def __init__(self, step: _ExperimentStep) -> None:
        self.step = step

    def done(self) -> bool:
        # its TaskInfra reads "not submitted" until a packed experiment finishes
        return self.step.lookup().status != "running"

    def result(self) -> None:
        while not self.done():
            time.sleep(self.POLL_S)


def submit_packed(
    experiments: tp.Sequence[BaseExperiment],
    experiments_per_job: int | tp.Literal["all"] = "all",
) -> tuple[int, list[tp.Any]]:
    """Submit pending experiments as packed jobs; return their count and the jobs.

    Like the unpacked path, returns once every job is submitted; see
    :func:`wait_packed`.  One sweep per distinct resource request (gpus, time,
    partition, ...), each run on those resources.  ``experiments_per_job``:
    ``"all"`` packs a sweep into one job; int ``N`` caps it at ``ceil(n / N)``
    array elements.  An experiment that a packed job is already running is left to
    it, unless its mode is ``"force"``, which cancels the job array it is in.
    """
    # each uid once: two sweep levels can share a config, as in aggregator._by_submission
    unique = {e.infra.uid(): e for e in experiments}
    # one sweep per resource request, so no experiment runs on another's resources
    groups: dict[str, list[BaseExperiment]] = {}
    jobs: list[tp.Any] = []
    for e in unique.values():
        if not _should_submit_experiment(e):
            continue
        infra = e.infra
        if infra.folder is None:
            raise RuntimeError("experiments need infra.folder set to pack")
        if (infra.tasks_per_node or 1) * (infra.nodes or 1) > 1:
            raise ValueError(
                "Cannot pack experiments that run several tasks (infra.tasks_per_node="
                f"{infra.tasks_per_node}, infra.nodes={infra.nodes}): every rank would "
                "cache its own result. Use one experiment per job."
            )
        backend = _backend_config(infra, infra.folder, 1)
        if infra.mode != "force":
            in_flight = _InFlight(_step(e, backend))
            if not in_flight.done():
                LOGGER.info("Experiment %s is already in a packed job", infra.uid())
                jobs.append(in_flight)
                continue
        groups.setdefault(repr(sorted(backend.items())), []).append(e)
    for group in groups.values():
        n = len(group)
        per_job = n if experiments_per_job == "all" else int(experiments_per_job)
        infra = group[0].infra
        if infra.cluster is not None and min(n, per_job) > 1 and infra.timeout_min:
            LOGGER.warning(
                "Up to %d experiments share each job's time limit of %d min "
                "(infra.timeout_min): those it cuts off run when you submit again",
                min(n, per_job),
                infra.timeout_min,
            )
        # tp.Any: the dict is validated into a steps Backend at construction.
        packed: tp.Any = _backend_config(infra, infra.folder, math.ceil(n / per_job))
        steps = [_step(e, packed) for e in group]
        for step in steps:
            # never the wrapper's marker: the experiment's own TaskInfra is the cache
            if (handle := step.lookup()).status is not None:
                handle.clear_cache()
        sweep = _Sweep(steps=steps, infra=packed)
        jobs.extend(sweep.submit())
        for e in group:  # as TaskInfra.job_array: "force" and "retry" apply once
            state: tp.Any = exca.base._fast_state(e.infra)
            state.computed = True
    return sum(map(len, groups.values())), jobs


def wait_packed(jobs: tp.Iterable[tp.Any]) -> None:
    """Wait for every packed job; one that died (time limit, out of memory) is logged,
    and leaves the experiments it did not finish without a result."""
    for job in jobs:
        try:
            job.result()
        except Exception:
            LOGGER.exception("Packed job %s failed", getattr(job, "job_id", job))
