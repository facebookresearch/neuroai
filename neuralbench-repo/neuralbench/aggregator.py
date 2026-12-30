# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Orchestrate multiple benchmark experiments and collect/plot results."""

from __future__ import annotations

import json
import logging
import typing as tp
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from exca import ConfDict
from pydantic import Field
from tqdm import tqdm

import neuralset as ns

from .plots._constants import NO_AGG, AdaptationMode
from .plots.benchmark import plot_all_results
from .plots.sensitivity import aggregate_sensitivity
from .plots.tables import print_skip_table
from .sweep import aggregate_perturbations, experiment_perturbation

if tp.TYPE_CHECKING:
    from .main import Experiment

LOGGER = logging.getLogger(__name__)


def _infer_eval_mode(experiment: Experiment) -> str:
    """Classify *experiment* by adaptation strategy, as an :class:`AdaptationMode` tag."""
    # derived rather than an Experiment field, which would change the config hash
    wrapper = experiment.downstream_model_wrapper
    if wrapper is None:
        return AdaptationMode("ft").tag
    aggregation = NO_AGG if wrapper.aggregation is None else str(wrapper.aggregation)
    if wrapper.probe_config is None:
        probe = "no-probe"
    elif wrapper.probe_config == "attention":
        probe = "attentive"
    elif wrapper.probe_config == "linear":
        probe = "linear"
    else:  # the field is typed Mlp | "linear" | "attention" | None
        probe = "mlp"
    rank = None
    if wrapper.lora_config is not None:
        approach = "lora" if wrapper.unfreeze_at_epoch is None else "lplora"
        rank = wrapper.lora_config.r
    elif wrapper.unfreeze_at_epoch is not None:
        approach = "lpft"
    elif wrapper.layers_to_unfreeze == [""]:
        approach = "frozen"
    else:
        approach = "ft"
    return AdaptationMode(approach, aggregation, probe, rank).tag


def _default_output_dir() -> str:
    # imported late: importing the aggregator must not prompt for a config
    from neuralbench.config_manager import get_config

    return str(Path(get_config()["SAVE_DIR"]) / "outputs")


def _experiment_variant(experiment: Experiment) -> str:
    """Tag of what tells apart the runs of one ``brain_model_name`` (wrappers,
    checkpoints, model hyperparameters), which aggregation would otherwise average.

    ``;``-separated ``ckpt=<checkpoint stem>``, ``cfg=<exca uid of
    brain_model_config>`` and the wrapper's non-default fields; ``build_results_df``
    shows only the components that differ between a model's variants.
    """
    parts: list[str] = []
    if experiment.pretrained_weights_fname:
        parts.append(f"ckpt={Path(experiment.pretrained_weights_fname).stem}")
    parts.append(f"cfg={ConfDict.from_model(experiment.brain_model_config).to_uid()}")
    wrapper = experiment.downstream_model_wrapper
    if wrapper is not None:
        overrides = wrapper.model_dump(exclude_defaults=True, exclude_none=True)
        parts.extend(f"{key}={overrides[key]}" for key in sorted(overrides))
    return ";".join(parts)


#: Infra fields a job array takes from its first job (resources, placement, setup).
_SUBMISSION_FIELDS = (
    "cluster",
    "logs",
    "job_name",
    "timeout_min",
    "nodes",
    "tasks_per_node",
    "cpus_per_task",
    "gpus_per_node",
    "mem_gb",
    "max_pickle_size_gb",
    "slurm_constraint",
    "slurm_partition",
    "slurm_account",
    "slurm_qos",
    "slurm_use_srun",
    "slurm_additional_parameters",
    "slurm_setup",
    "conda_env",
    "workdir",
)


def _by_submission(experiments: tp.Sequence[tp.Any]) -> dict[str, list[tp.Any]]:
    """Group *experiments* by their submission settings, in order: e.g. the
    host-memory-bound sklearn baselines (``infra.mem_gb`` in their model YAMLs)
    must not run with the resources of the array's first experiment. Each uid is
    submitted once: a sensitivity level that leaves a config unchanged (a model whose
    own preprocessing is the shared one) is its default point's run, which a job array
    would reject as a duplicate."""
    groups: dict[str, list[tp.Any]] = {}
    uids: set[str] = set()
    for experiment in experiments:
        infra = experiment.infra
        if (uid := infra.uid()) in uids:
            continue
        uids.add(uid)
        key = repr([getattr(infra, field, None) for field in _SUBMISSION_FIELDS])
        groups.setdefault(key, []).append(experiment)
    return groups


def _resubmits(mode: str, status: str) -> bool:
    """Whether a job array submits an experiment of *status* in exca's *mode*."""
    if mode == "force":
        return True
    if mode == "retry":
        return status not in ("completed", "running")
    return status == "not submitted"  # cached: failures stay until retried


def _worker_budgets(sizes: tp.Sequence[int], max_workers: int) -> list[int]:
    """Split *max_workers* across job arrays of *sizes* experiments to submit: one
    each, the rest in proportion (largest remainders), summing to *max_workers*."""
    if len(sizes) > max_workers:
        raise ValueError(
            f"max_workers={max_workers} cannot run {len(sizes)} job arrays (one per "
            "resource request) concurrently: raise max_workers"
        )
    if len(sizes) == max_workers:
        return [1] * len(sizes)
    spare = max_workers - len(sizes)
    shares = [spare * size / sum(sizes) for size in sizes]
    budgets = [1 + int(share) for share in shares]
    by_remainder = sorted(
        range(len(sizes)), key=lambda i: shares[i] - int(shares[i]), reverse=True
    )
    for i in by_remainder[: max_workers - sum(budgets)]:
        budgets[i] += 1
    return budgets


class BenchmarkAggregator(ns.BaseModel):
    """Orchestrate multiple :class:`Experiment` runs and visualize results.

    Experiments are submitted (possibly via Slurm) with :meth:`prepare`,
    gathered with :meth:`collect`, and turned into figures and tables by
    :meth:`run`.
    """

    experiments: list[Experiment]
    max_workers: int = 256
    # >1 (or "all") packs pending experiments into ceil(n / N) scheduler jobs
    experiments_per_job: tp.Annotated[int, Field(ge=1)] | tp.Literal["all"] = 1
    _packed_jobs: list[tp.Any] = []
    collect_max_workers: int = 32
    debug: bool = False

    output_dir: str = Field(default_factory=_default_output_dir)
    device: str | None = None
    # axes of defaults/sweep/ the run sweeps: degradation axes are reduced to robustness
    # scores, sensitivity axes compared with their default point
    sweep_axes: list[str] = []

    # Each unique loss name picks one headline metric for plots/tables.  This
    # is a per-loss (not per-task) mapping: when two tasks would share a loss
    # but need different headline metrics, give one of them a dedicated loss
    # class (or, as the sleep-onset task does, wrap it in ``MultiLoss``).
    loss_to_metric_mapping: dict[str, str] = {
        "CrossEntropyLoss": "test/bal_acc",
        "BCEWithLogitsLoss": "test/f1_score_macro",
        "MSELoss": "test/pearsonr",
        "L1Loss": "test/mae",  # currently emg/pose only
        "MultiLoss": "test/bmae",  # currently sleep-onset only
        "ClipLoss": "test/full_retrieval/inv_norm_rank_mean",
        "DistributedClipLoss": "test/full_retrieval/inv_norm_rank_mean",  # multi-GPU
        "CTCLoss": "test/CER",  # currently emg/typing only
        "PoissonNLLLoss": "test/bits_per_spike",  # spike counts
    }

    def prepare(self) -> None:
        statuses = [exp.infra.status() for exp in self.experiments]
        counts = Counter(statuses)
        if counts["completed"] + counts["running"] == len(statuses):
            forced = self.experiments[0].infra.mode == "force"
            parts = [
                f"{counts['completed']} completed",
                f"{counts['running']} still running",
            ]
            LOGGER.info(
                "All %d experiment(s) already cached/running (%s). %s",
                len(statuses),
                ", ".join(p for p in parts if not p.startswith("0 ")),
                "Re-running with --force." if forced else "Use --force to re-run.",
            )
            if not forced:
                return

        if self.debug:
            for experiment in self.experiments:
                experiment.run()
        elif self.experiments_per_job != 1:
            from .packing import submit_packed

            n, self._packed_jobs = submit_packed(
                self.experiments, self.experiments_per_job
            )
            LOGGER.info(
                "Packed %d experiment(s), %s per job; each reads 'not submitted' until "
                "it finishes",
                n,
                self.experiments_per_job,
            )
        else:
            # a job array takes the resources of its first job: one array per request,
            # sharing the concurrency limit among the experiments each will submit
            submitted = {
                id(exp)
                for exp, status in zip(self.experiments, statuses)
                if _resubmits(exp.infra.mode, status)
            }
            groups = [
                group
                for group in _by_submission(self.experiments).values()
                if any(id(exp) in submitted for exp in group)  # else a no-op array
            ]
            sizes = [sum(id(exp) in submitted for exp in group) for group in groups]
            budgets = _worker_budgets(sizes, self.max_workers)
            for experiments, workers in zip(groups, budgets):
                tmp = experiments[0].infra.clone_obj()
                with tmp.infra.job_array(max_workers=workers) as tasks:
                    tasks.extend(experiments)

    @staticmethod
    def _process_one_experiment(
        experiment: Experiment, cached_only: bool
    ) -> tuple[dict[str, tp.Any] | None, str, str, str]:
        """Process one experiment, returning ``(result_or_None, task, model, status)``.

        The status distinguishes an experiment that errored out from one that
        simply has not run yet, which otherwise look identical in the table.
        """
        task = experiment.task_name
        model = experiment.brain_model_name
        if cached_only and (status := experiment.infra.status()) != "completed":
            return None, task, model, status
        out = experiment.run()
        out["task_name"] = experiment.task_name
        study = experiment.data.study
        if experiment.dataset_name is not None:
            out["dataset_name"] = experiment.dataset_name
        else:
            source = study[0] if isinstance(study, ns.Chain) else study
            out["dataset_name"] = (
                source.label
                if isinstance(source, ns.events.study.ConcatStudies)
                else type(source).__name__
            )
        out["space_name"] = experiment.space_name
        out["brain_model_name"] = experiment.brain_model_name
        out["model_variant"] = _experiment_variant(experiment)
        out["loss"] = {"name": type(experiment.loss).__name__}
        out["seed"] = experiment.seed
        out["eval_mode"] = _infer_eval_mode(experiment)
        out["perturb_axis"], out["perturb_value"] = experiment_perturbation(experiment)
        out["sweep_axis"], out["sweep_level"] = (
            experiment.sweep_axis,
            experiment.sweep_level,
        )
        return out, task, model, "completed"

    def wait_packed(self) -> None:
        """Wait for the packed jobs :meth:`prepare` submitted, if any."""
        from .packing import wait_packed

        wait_packed(self._packed_jobs)

    def collect(self, cached_only: bool = True) -> list[dict[str, tp.Any]]:
        """Gather results, without the plots, tables and stats files :meth:`run` writes.

        *cached_only* skips the experiments that did not complete; reading cached
        results is I/O-bound, so they are read in threads.
        """
        if cached_only:
            n_workers = min(self.collect_max_workers, len(self.experiments))
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [
                    pool.submit(self._process_one_experiment, exp, True)
                    for exp in self.experiments
                ]
                outcomes = tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Collecting cached results",
                )
                results = self._tally(future.result() for future in outcomes)
        else:
            self.wait_packed()
            results = self._tally(
                self._process_one_experiment(exp, False) for exp in self.experiments
            )
        for result in results:
            result["device"] = self.device
        return results

    def _tally(
        self, outcomes: tp.Iterable[tuple[dict[str, tp.Any] | None, str, str, str]]
    ) -> list[dict[str, tp.Any]]:
        """Keep the results out of *outcomes*, tabling what was skipped."""
        results: list[dict[str, tp.Any]] = []
        total: Counter[tuple[str, str]] = Counter()
        skipped: Counter[tuple[str, str]] = Counter()
        failed: Counter[tuple[str, str]] = Counter()
        for out, task, model, status in outcomes:
            total[task, model] += 1
            if out is None:
                skipped[task, model] += 1
                if status == "failed":
                    failed[task, model] += 1
            else:
                results.append(out)
        if skipped:
            print_skip_table(total, skipped, failed)
        return results

    @property
    def device_output_dir(self) -> Path:
        """``output_dir/<device>``, or ``output_dir`` when no device is set."""
        root = Path(self.output_dir)
        return root if self.device is None else root / self.device

    def _save_computational_stats(self, results: list[dict[str, tp.Any]]) -> Path:
        """Write the per-experiment compute stats to ``other/computational_stats.json``."""
        keys = ["training_time_s", "peak_gpu_memory_mb", "peak_cpu_memory_mb"]
        keys += ["n_total_params", "n_trainable_params"]
        stats = [
            {
                "task_name": r.get("task_name"),
                "dataset_name": r.get("dataset_name"),
                "model": r.get("brain_model_name", "unknown"),
                "seed": r.get("seed"),
                **{k: r.get(k) for k in keys},
            }
            for r in results
        ]
        out_path = self.device_output_dir / "other" / "computational_stats.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, indent=2), encoding="utf8")
        LOGGER.info("Saved computational stats to %s", out_path)
        return out_path

    def run(self, cached_only: bool = False) -> list[dict[str, tp.Any]]:
        results = self.collect(cached_only=cached_only)
        if not results:
            if cached_only:
                # --plot-cached only finds canonical (non-debug) runs: --debug
                # uses a reduced config (fewer epochs, smaller batch, subset
                # query) and is therefore cached under a different key.
                LOGGER.info(
                    "No cached results found. Nothing to plot.\n"
                    "  --plot-cached looks for completed canonical runs only; "
                    "--debug runs are cached separately and are not picked up.\n"
                    "  To populate the cache, run the canonical command first "
                    "(drop --debug), e.g.:\n"
                    "      neuralbench <device> <task> -m <model>\n"
                    "  then re-run with --plot-cached:\n"
                    "      neuralbench <device> <task> -m <model> --plot-cached"
                )
            else:
                LOGGER.info("No results found. Nothing to plot.")
            return []
        self._save_computational_stats(results)
        # a sweep has one score per level, which plot_all_results would average
        if self.sweep_axes:
            for aggregate in (aggregate_perturbations, aggregate_sensitivity):
                aggregate(
                    results,
                    self.loss_to_metric_mapping,
                    self.device_output_dir,
                    self.device,
                )
        else:
            plot_all_results(
                results, self.loss_to_metric_mapping, self.device_output_dir, self.device
            )
        return results
