# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CLI entry point and programmatic API for NeuralBench.

Parse command-line arguments (``run_benchmark_cli``) or call the Python
API directly (``run_benchmark``).  Task/model discovery, validation, and
config assembly are delegated to :mod:`neuralbench.registry` and
:mod:`neuralbench.experiment_config`.
"""

import argparse
import difflib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import traceback
import typing as tp
import warnings
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from neuralbench import registry

# torch, lightning and the model zoo load when a command runs: --help answers at once

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """INFO logs, without the chatty third-party loggers and duplicated lines."""
    logging.basicConfig(level=logging.INFO)
    for name in ("numexpr", "fontTools", "fontTools.subset", "fontTools.ttLib"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in ("httpx", "httpx2"):  # a line per Hugging Face request
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    for name in ("exca", "neuralset"):  # they have their own handlers
        logging.getLogger(name).propagate = False
    # MNE's filter designs and joblib progress (read when mne is imported, after this)
    os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")
    for name in ("lightning.pytorch", "lightning.fabric"):
        logging.getLogger(f"{name}.utilities.rank_zero").addFilter(_drop_lightning_tips)
    # srun hint of local runs in an allocation; CPU notes of Dummy and CPU-only machines
    noise = "The `srun` command is available|GPU available but not used|'pin_memory'"
    warnings.filterwarnings("ignore", message=f"({noise})")


def _drop_lightning_tips(record: logging.LogRecord) -> bool:
    return not str(record.msg).startswith("💡 Tip:")  # litlogger, litmodels ads


def _package_version() -> str | None:
    try:
        return importlib.metadata.version("neuralbench")
    except importlib.metadata.PackageNotFoundError:  # a source tree on sys.path
        return None


def _code_commit() -> str | None:
    """The commit of the git checkout neuralbench runs from, ``None`` for a release."""
    git = ["git", "-C", str(Path(__file__).resolve().parent)]
    try:
        # untracked: a release installed in another repository's virtual environment
        tracked = subprocess.run(
            [*git, "ls-files", "--error-unmatch", "cli.py"],
            capture_output=True,
            timeout=10,
        )
        head = subprocess.run(
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):  # no git
        return None
    if tracked.returncode or head.returncode:
        return None
    return head.stdout.strip()


def _version_text() -> str:
    """The installed neuralbench, then each device's suites and their versions."""
    lines = [f"neuralbench {_package_version() or '(not installed)'}"]
    for device in registry.BENCHMARK_VERSIONS:
        tasks = ["all", registry.EXTENDED, *registry.SUITES.get(device, {})]
        suites = filter(None, (registry.selected_suite(device, t, None) for t in tasks))
        lines.append(", ".join(f"{name} v{version}" for name, version in suites))
    return "\n".join(lines)


def run_benchmark(
    device: str,
    task: str | list[str],
    *,
    model: str | list[str] | None = None,
    dataset: str | list[str] | None = None,
    space: str | list[str] | None = None,
    checkpoint: str | None = None,
    downstream_wrapper: str | list[str] | None = None,
    grid: bool = False,
    debug: bool = False,
    max_neuro_hours_per_epoch: float | None = None,
    force: bool = False,
    retry: bool = False,
    prepare: bool = False,
    download: bool = False,
    plot_cached: bool = False,
    optuna_trials: int | None = None,
    optuna_batch: int = 1,
    sweep: list[str] | None = None,
) -> list[dict[str, tp.Any]]:
    """Run one or more NeuralBench experiments from Python.

    This is the programmatic equivalent of the ``neuralbench`` CLI: it
    assembles experiment configs from the same YAML files and launches them.
    For a model built outside this repo, and for the results of the runs in
    hand, see :func:`neuralbench.evaluate_model`.

    Parameters
    ----------
    device : str
        Brain recording device (``"eeg"``, ``"meg"``, ``"fmri"``, ...).
    task : str or list of str
        Task name(s), ``"all"``, ``"all_multi_dataset"``, or a suite name such as
        ``"lite"`` (a fixed task/dataset subset, run on its own and without *dataset*).
        ``"task:dataset1,dataset2"`` runs a task on those datasets, overriding
        *dataset* for that task.
    model : str or list of str or None
        Predefined model name(s), ``"all"``, ``"all_classic"``, ``"all_fm"``,
        ``"all_baseline"`` (chance / dummy / classical sklearn pipelines),
        or ``None`` (uses default model from ``defaults/<device>/config.yaml``).
    dataset : str or list of str or None
        Dataset variant(s) or ``"all"``. ``None`` uses the base config.
    space : str or list of str or None
        fMRI only (no other device defines spaces). Data-representation
        variant(s), by the stem of a file in ``defaults/fmri/spaces/`` or in the
        task's own ``spaces/`` folder, or ``"all"`` for the base config plus every
        variant. ``None`` uses each model's ``default_space``, else the dataset's.
        Spaces a dataset does not offer (its ``default_space``, its task's
        ``spaces/`` files and its ``available_spaces``) or outside a model's
        ``compatible_spaces`` are skipped.
    checkpoint : str or None
        Path to a model checkpoint to reload, or what the model's config class
        reads instead (``adapt_neuralbench_config``).
    downstream_wrapper : str or list of str or None
        Adaptation-strategy preset name(s) from
        ``defaults/downstream_wrappers.yaml``, or a group from
        ``registry.DOWNSTREAM_WRAPPER_GROUPS`` (``"all"``, ``"main"``).  Swept
        over foundation models only.  ``None`` uses
        ``registry.DEFAULT_DOWNSTREAM_WRAPPER``.
    grid : bool
        Expand the task-specific hyperparameter grid.
    debug : bool
        Run locally with a reduced config (2 epochs, 5 batches).
    max_neuro_hours_per_epoch : float or None
        Cap each training epoch to a fresh random draw of this many hours of
        training windows, so large datasets train in comparable time.
    force : bool
        Force re-running experiments.
    retry : bool
        Retry failed experiments while keeping completed results.
    prepare : bool
        Run a single experiment to warm the preprocessing cache.
    download : bool
        Only download the dataset; do not run experiments.
    plot_cached : bool
        Generate plots and tables from cached results only, without
        running any new experiments.
    optuna_trials : int or None
        Instead of the grid, run this many Optuna trials per (task, model,
        dataset, space), on the first seed, over ``defaults/search_space.yaml``
        and the task's ``search_space.yaml``.  Trials maximise (or minimise, per
        ``trainer_config.mode``) the validation ``trainer_config.monitor``; the
        best parameters are logged.  Tuned scores are not suite results.  Failed
        trials do not count: running again replaces them.
    optuna_batch : int
        Trials submitted together per round with *optuna_trials*.
    sweep : list of str or None
        Axes of ``defaults/sweep/``, or groups of them
        (``neuralbench.sweep.AXIS_GROUPS``), each swept on its own: degradation
        axes (``"train_qty"``, ``"snr"``, ``"channels"``, ``"spatial"`` for fMRI) are
        reduced to robustness scores, sensitivity axes compared with the unchanged run
        (``neuralbench.sweep``).

    Returns
    -------
    list of dict
        One result dict per experiment, with ``plot_cached=True`` only.  Every
        other mode launches experiments and returns an empty list, the results
        being written to the results folder.
    """
    setup_logging()
    if plot_cached and (force or retry or prepare):
        raise ValueError(
            "Cannot use force, retry, or prepare flags when plotting cached results."
        )
    from neuralbench import experiment_config

    configs = experiment_config.build_experiment_configs(
        device,
        task,
        model=model,
        dataset=dataset,
        space=space,
        checkpoint=checkpoint,
        downstream_wrapper=downstream_wrapper,
        grid=grid,
        debug=debug,
        max_neuro_hours_per_epoch=max_neuro_hours_per_epoch,
        force=force,
        retry=retry,
        prepare=prepare,
        download=download,
        quiet=plot_cached,
        sweep=sweep,
    )
    suite = registry.selected_suite(device, task, dataset)
    if suite is not None:
        logger.info("%s v%s (neuralbench %s)", *suite, _package_version())

    if download:
        return []
    if plot_cached:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from neuralbench.main import BenchmarkAggregator
    from neuralset.extractors.hf import HuggingFaceMixin

    if optuna_trials is not None:
        if grid or prepare or plot_cached:
            raise ValueError(
                "optuna_trials cannot be combined with grid, prepare or plot_cached"
            )
        if optuna_trials < 1 or optuna_batch < 1:
            raise ValueError(
                f"optuna_trials and optuna_batch must be >= 1, got "
                f"{optuna_trials} and {optuna_batch}"
            )
        from neuralbench.tuning import check_installed, load_search_space, tune

        check_installed()

        def run_batch(trial_configs: list[tp.Any]) -> list[dict[str, tp.Any] | None]:
            agg = BenchmarkAggregator(
                experiments=trial_configs, debug=debug, device=device
            )
            if not debug:  # which would run them here, outside the try below
                agg.prepare()
            results: list[dict[str, tp.Any] | None] = []
            for experiment in agg.experiments:
                try:
                    results.append(experiment.run())
                except Exception:  # a failed trial must not end the search
                    logger.exception("Optuna trial failed")
                    results.append(None)
            return results

        if any((c.get("infra.gpus_per_node") or 0) > 1 for c in configs):
            # optuna-integration prunes multi-GPU (DDP) runs only with an RDB storage
            logger.warning(
                "Optuna pruning is off for the multi-GPU runs of this selection"
            )
        first_seed = configs[0]["seed"]
        without_result: list[str] = []
        for task_name in dict.fromkeys(c["task_name"] for c in configs):
            task_configs = [
                c
                for c in configs
                if c["task_name"] == task_name and c["seed"] == first_seed
            ]
            search_space = load_search_space(device, task_name)
            studies = tune(
                task_configs,
                search_space,
                run_batch,
                optuna_trials,
                storage_dir=Path(task_configs[0]["infra.folder"]) / "optuna",
                batch_size=optuna_batch,
            )
            if not all(
                any(t.state.name == "COMPLETE" for t in s.trials) for s in studies
            ):
                without_result.append(task_name)
        if without_result:
            raise RuntimeError(
                f"No Optuna trial completed for a model or dataset of {without_result}, "
                "see the errors logged above; run the command again once fixed"
            )
        return []

    # cached results need no model weights: fetch no snapshot (~7 GB on eeg all)
    with HuggingFaceMixin.no_snapshot_download() if plot_cached else nullcontext():
        agg = BenchmarkAggregator(
            # ConfDicts, which the pydantic model coerces into Experiment instances.
            experiments=configs,  # type: ignore[arg-type]
            debug=debug,
            device=device,
            sweep_axes=sweep or [],
        )
        if not plot_cached:
            agg.prepare()
            _log_next_steps(agg.experiments, debug=debug)
            return []
        logger.info("--- PREPARING GLOBAL PLOTS AND TABLES ---")
        results = agg.run(cached_only=True)
        if results:
            name, version = suite or (None, None)
            info = {
                "suite": name,
                "version": version,
                "neuralbench": _package_version(),
                "commit": _code_commit(),
            }
            path = agg.device_output_dir / "version.json"
            path.write_text(json.dumps(info, indent=1) + "\n", "utf8")
            logger.info("Saved the suite and code versions to %s", path)
        return results


def _log_next_steps(experiments: tp.Sequence[tp.Any], *, debug: bool) -> None:
    """How the runs just launched stand, and what to run next."""
    from neuralbench.config_manager import SAVE_DIR

    counts = Counter(exp.infra.status() for exp in experiments)
    states = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
    if debug:
        nxt = "drop --debug for the full config"
    else:
        nxt = f"results in {SAVE_DIR}; once completed, add --plot-cached for figures"
    if counts["failed"]:
        nxt += "; add -r to rerun the failed ones"
    logger.info("%d experiment(s): %s. Next: %s.", len(experiments), states, nxt)


def _task_arg(token: str) -> str:
    """A task, aggregate or suite name, optionally followed by ``:datasets``."""
    _, sep, datasets = token.partition(":")
    if sep and not all(datasets.split(",")):
        raise argparse.ArgumentTypeError(f"empty dataset name in {token!r}")
    return token


def _device_task_names(device: str) -> list[str]:
    tasks = registry.TASKS.get(device, []) + registry.UNVALIDATED_TASKS.get(device, [])
    return [*registry.TASK_ALIASES, *registry.SUITES.get(device, {}), *tasks]


def _suggest(name: str, names: tp.Sequence[str]) -> str:
    """`` Did you mean ...?`` for the names *name* is a prefix or near-miss of."""
    close = [n for n in names if n.startswith(name)][:3]
    close = close or difflib.get_close_matches(name, names, n=3)
    return f" Did you mean {' or '.join(map(repr, close))}?" if close else ""


def _check_names(device: str, tasks: list[str], models: list[str] | None) -> str | None:
    """An error for the first task or model *device* does not have, else ``None``."""
    names = _device_task_names(device)
    if bad := [n for n in (t.partition(":")[0] for t in tasks) if n not in names]:
        others = [d for d in registry.ALL_DEVICES if bad[0] in _device_task_names(d)]
        where = f" (a task of {', '.join(others)})" if others else ""
        return f"{device} has no task {bad[0]!r}{where}.{_suggest(bad[0], names)} See --help."
    known = [*registry.MODEL_ALIASES, *registry.ALL_MODELS]
    if bad := [m for m in models or [] if m not in known]:
        return f"unknown model {bad[0]!r}.{_suggest(bad[0], known)} See --help."
    return None


def run_benchmark_cli() -> None:
    """CLI entry point for ``neuralbench``: parses the arguments of :func:`run_benchmark`."""
    parser = argparse.ArgumentParser(
        description="Run NeuralBench, e.g. neuralbench eeg audiovisual_stimulus -m reve dummy.",
        epilog=registry._format_datasets_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=_version_text(),
        help="Print the neuralbench version and the version of each suite.",
    )
    parser.add_argument(
        "device",
        type=str,
        choices=registry.ALL_DEVICES,
        help="Brain device on which the desired task relies.",
    )
    parser.add_argument(
        "task",
        nargs="+",
        type=_task_arg,
        metavar="TASK",
        help=(
            "Task(s) to run. Use 'all' to run all tasks on their default dataset "
            "(NeuralBench-<Device>), 'extended' to run them on every dataset that "
            "ships (NeuralBench-<Device>-Extended, in full for EEG only; as "
            "'all --dataset all'), "
            "'all_multi_dataset' to run only tasks with multiple dataset variants, "
            f"a suite ({', '.join(registry.ALL_SUITES)}) to run its fixed task/dataset subset, "
            "or specify one or more task names (listed per device below). "
            "TASK:DATASET1,DATASET2 runs a task on those datasets (study names, "
            "file stems or 'all'), e.g. image:gifford2022,xu2025alljoined; "
            "tasks without one follow --dataset."
        ),
    )
    parser.add_argument(
        "-g",
        "--grid",
        action="store_true",
        help=(
            "Expand the task's grid.yaml, if it has one (e.g. ieeg _neuroprobe), on top "
            "of the default seed grid."
        ),
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Run in debug mode (locally, on a data subset, 2 epochs of 5 batches).",
    )
    parser.add_argument(
        "--max-neuro-hours-per-epoch",
        type=float,
        default=None,
        metavar="HOURS",
        help="Cap each training epoch to a fresh random draw of HOURS of training windows.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "-f", "--force", action="store_true", help="Force rerunning of experiment."
    )
    mode_group.add_argument(
        "-r",
        "--retry",
        action="store_true",
        help="Retry failed experiments (keep completed results).",
    )
    parser.add_argument(
        "-p",
        "--prepare",
        action="store_true",
        help="Run single experiment to prepare cache.",
    )
    parser.add_argument(
        "-m",
        "--model",
        nargs="*",
        metavar="MODEL",
        help=(
            "Model(s) to run instead of the device's default, each in the grid: a "
            f"group ({', '.join(registry.MODEL_ALIASES)}) or a model name, as listed "
            "on https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html."
        ),
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        help=(
            "Path to a model checkpoint to reload, or what the model config class's "
            "adapt_neuralbench_config reads instead."
        ),
    )
    wrapper_choices = [
        *registry.DOWNSTREAM_WRAPPER_GROUPS,
        *registry.ALL_DOWNSTREAM_WRAPPERS,
    ]
    parser.add_argument(
        "-w",
        "--downstream-wrapper",
        nargs="*",
        choices=wrapper_choices,
        metavar="WRAPPER",
        help=(
            "Adaptation strategy preset(s) to sweep over; applied to foundation "
            f"models only (default: {registry.DEFAULT_DOWNSTREAM_WRAPPER}). Choose from: "
            f"{', '.join(wrapper_choices)}."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the study. The experiment(s) will not be run.",
    )
    parser.add_argument(
        "--pdb",
        action="store_true",
        help="On an exception, open the pdb post-mortem debugger instead of exiting.",
    )
    parser.add_argument(
        "--plot-cached",
        action="store_true",
        help="Plot from cached results only, without running any experiments.",
    )
    parser.add_argument(
        "--optuna",
        type=int,
        metavar="N_TRIALS",
        help=(
            "Tune with N_TRIALS Optuna trials per task/model/dataset instead of the "
            "grid, on the validation monitor (pip install 'neuralbench[optuna]')."
        ),
    )
    parser.add_argument(
        "--optuna-batch",
        type=int,
        default=1,
        metavar="K",
        help="Optuna trials submitted together per round (default: 1).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "Specify a dataset for the task, by study name (as listed below) or "
            "by the stem of its file in the task's datasets/ folder, in any case. "
            "Use 'all' to run on all available datasets. "
            "A dataset other than the task's default merges datasets/<stem>.yaml "
            "over the base config.yaml. "
            "Example: --dataset Schalk2004Bci2000 or --dataset all"
        ),
    )
    parser.add_argument(
        "--space",
        type=str,
        nargs="+",
        default=None,
        help=(
            "fMRI only. Data representation(s) to run on, by the stem of their "
            "file in defaults/fmri/spaces/ or in the task's own spaces/ folder "
            "(merged over the base config.yaml). "
            "Use 'all' for the base config plus every space. Spaces a dataset "
            "or model does not support are skipped with a warning. "
            "Example: --space mni fsaverage5 or --space all"
        ),
    )
    from neuralbench.registry import SWEEP_AXIS_GROUPS as AXIS_GROUPS
    from neuralbench.registry import available_sweep_axes

    sweep_choices = [*available_sweep_axes(), *AXIS_GROUPS]
    parser.add_argument(
        "--sweep",
        nargs="+",
        choices=sweep_choices,
        metavar="AXIS",
        help=(
            "Axes of defaults/sweep/, each swept on its own: degradation axes are "
            "reduced to robustness scores, sensitivity axes compared with the "
            "unchanged run. Groups: "
            + "; ".join(f"{g} = {' '.join(a)}" for g, a in AXIS_GROUPS.items())
            + f". Choose from: {', '.join(sweep_choices)}."
        ),
    )
    args = parser.parse_args()
    error = _check_names(args.device, args.task, args.model)
    if error:
        parser.error(error)

    from neuralbench.config_manager import ConfigNotFoundError
    from neuralbench.experiment_config import UnreleasedDatasetError
    from neuralset.base import MissingRequirementError

    try:
        run_benchmark(
            device=args.device,
            task=args.task,
            model=args.model,
            dataset=args.dataset,
            space=args.space,
            checkpoint=args.checkpoint,
            downstream_wrapper=args.downstream_wrapper,
            grid=args.grid,
            debug=args.debug,
            max_neuro_hours_per_epoch=args.max_neuro_hours_per_epoch,
            force=args.force,
            retry=args.retry,
            prepare=args.prepare,
            download=args.download,
            plot_cached=args.plot_cached,
            optuna_trials=args.optuna,
            optuna_batch=args.optuna_batch,
            sweep=args.sweep,
        )
    # what the user fixes, not the code: a message, not a traceback
    except (UnreleasedDatasetError, MissingRequirementError, ConfigNotFoundError) as err:
        sys.exit(f"neuralbench: error: {err}")
    except Exception:
        if not args.pdb:
            raise
        import pdb

        tb = sys.exc_info()[2]
        traceback.print_exc()
        pdb.post_mortem(tb)


if __name__ == "__main__":
    run_benchmark_cli()
