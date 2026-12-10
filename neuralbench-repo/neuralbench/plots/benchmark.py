# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Every plot and table ``neuralbench`` ships, from the results of one device
(:func:`plot_all_results`)."""

import importlib.metadata
import types
import typing as tp
from pathlib import Path

import matplotlib
import seaborn as sns
from tqdm import tqdm

from neuralbench import registry
from neuralbench.plots import tables
from neuralbench.plots._constants import (
    DEFAULT_EVAL_MODE,
    DEVICE_TASK_METRICS,
    eval_mode_label,
)
from neuralbench.plots._filters import filter_core_dataset
from neuralbench.plots.adaptation import plot_adaptation_comparison
from neuralbench.plots.bar_charts import plot_bar_chart, plot_full_bar_chart
from neuralbench.plots.category_summary import (
    make_tidy_results_csv,
    plot_category_dotplot,
    plot_rank_intervals,
    save_category_leaderboard,
)
from neuralbench.plots.normalized_summary import plot_normalized_lines_summary
from neuralbench.plots.rank_chart import plot_core_rank_boxplot

OUTPUT_SUBFOLDERS: tuple[str, ...] = ("core", "full", "lite", "other")
"""Output groups written by :func:`plot_all_results`.

* ``core/<eval_mode>/`` -- single-dataset (default-study) plots and tables for
  NeuralBench (one dataset per task).
* ``core/all_strategies/`` -- cross-strategy foundation-model views (summary
  + global rank boxplot), only with several FM ``eval_mode`` values.
* ``full/<eval_mode>/`` -- per-dataset breakdowns for NeuralBench-Extended
  (all datasets per task).
* ``lite/all_strategies/`` -- the cross-strategy adaptation figures on the
  device's Lite suite items, only with several FM ``eval_mode`` values.
* ``other/`` -- everything else (data scaling, computational stats).

There is one ``<eval_mode>`` folder per foundation-model adaptation strategy
(:data:`DEFAULT_EVAL_MODE` when there are no FM results), each also holding
every baseline and task-specific model as the shared reference.
"""


def _core_full_steps(
    core_df,
    full_df,
    core_dir: Path,
    full_dir: Path,
) -> dict[str, tp.Callable[[], tp.Any]]:
    """The core and full artifacts of one result frame (a single adaptation
    strategy), by label; :func:`plot_all_results` adds the cross-strategy ones."""
    return {
        "core_bar_chart": lambda: plot_bar_chart(core_df, core_dir),
        "core_rank_boxplot": lambda: plot_core_rank_boxplot(core_df, core_dir),
        "core_results_table": lambda: tables.make_results_table(core_df, core_dir),
        "core_rank_table": lambda: tables.make_rank_table(core_df, core_dir),
        "core_normalized_summary": lambda: plot_normalized_lines_summary(
            core_df, core_dir
        ),
        "core_normalized_summary_task_max": lambda: plot_normalized_lines_summary(
            core_df, core_dir, ceiling="task_max"
        ),
        # seed-level numeric results, for offline aggregation
        "core_results_long": lambda: make_tidy_results_csv(core_df, core_dir),
        "core_category_leaderboard": lambda: save_category_leaderboard(core_df, core_dir),
        "core_category_dotplot": lambda: plot_category_dotplot(core_df, core_dir),
        "core_category_rank_intervals": lambda: plot_rank_intervals(core_df, core_dir),
        "full_bar_chart_letter": lambda: plot_full_bar_chart(full_df, full_dir),
        "full_table": lambda: tables.make_full_table(full_df, full_dir),
        # input of ``python -m neuralbench.lite``
        "full_results_long": lambda: make_tidy_results_csv(
            full_df, full_dir, filename="full_results_long.csv"
        ),
    }


def _plugin_scaling_modules() -> list[types.ModuleType]:
    """The ``plots.scaling`` module of each ``neuralbench.tasks`` plugin that has one:
    its ``plot_data_scaling`` and ``make_data_scaling_table`` write to ``other/``."""
    modules = []
    for ep in importlib.metadata.entry_points(group="neuralbench.tasks"):
        try:
            modules.append(importlib.import_module(f"{ep.value}.plots.scaling"))
        except ImportError:
            pass
    return modules


def plot_all_results(
    results: list[dict[str, tp.Any]],
    loss_to_metric_mapping: dict[str, str],
    output_dir: str | Path,
    device: str | None = None,
) -> None:
    """Build a results DataFrame and produce all plots and tables.

    Artifacts are written into subfolders of *output_dir*; see
    :data:`OUTPUT_SUBFOLDERS` for the layout.  *device* selects its
    per-task headline metrics (:data:`~neuralbench.plots._constants.DEVICE_TASK_METRICS`),
    and the Lite suite of the ``lite/`` figures (skipped if it has none).
    """
    # one font family for every text element; TrueType (selectable) text in PDFs
    sns.set_theme(context="paper", style="white", font="sans-serif")
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    task_metrics = DEVICE_TASK_METRICS.get(device or "", {})
    full_df = tables.build_results_df(
        results, loss_to_metric_mapping, task_metrics=task_metrics
    )
    out_dir = Path(output_dir)
    core_dir = out_dir / "core"
    full_dir = out_dir / "full"
    other_dir = out_dir / "other"
    other_dir.mkdir(parents=True, exist_ok=True)

    core_df = filter_core_dataset(full_df, device=device)
    fm_modes = tables.foundation_eval_modes(results) or [DEFAULT_EVAL_MODE]

    # one unsuffixed set per strategy, each keeping every baseline / classic
    steps: list[tp.Callable[[], tp.Any]] = []
    for mode in fm_modes:
        sub_full = tables.build_results_df(
            tables.filter_results_for_eval_mode(results, mode),
            loss_to_metric_mapping,
            suffix_eval_mode=False,
            task_metrics=task_metrics,
        )
        sub_core = filter_core_dataset(sub_full, device=device)
        core_m = core_dir / mode
        full_m = full_dir / mode
        core_m.mkdir(parents=True, exist_ok=True)
        full_m.mkdir(parents=True, exist_ok=True)
        steps += _core_full_steps(sub_core, sub_full, core_m, full_m).values()
    for step in tqdm(steps, desc="Generating plots"):
        step()

    if len(fm_modes) > 1:
        # every model x strategy together, on the suffixed names
        strategies_dir = core_dir / "all_strategies"
        strategies_dir.mkdir(parents=True, exist_ok=True)
        plot_core_rank_boxplot(core_df, strategies_dir, stem="adaptation_rank_boxplot")
        plot_adaptation_comparison(core_df, strategies_dir)
        # the same comparison on the device's Lite suite items, if it has one
        suites = registry.SUITES.get(device or "", {})
        if device is not None and "lite" in suites and "dataset_name" in full_df:
            evals = registry.load_suite(device, "lite")["evals"]
            items = {
                (e["task"], registry._dataset_label(device, e["task"], e["dataset"]))
                for e in evals
            }
            pairs = zip(full_df["task_name"], full_df["dataset_name"])
            lite_df = full_df[[pair in items for pair in pairs]]
            plot_adaptation_comparison(lite_df, out_dir / "lite" / "all_strategies")

    for scaling in _plugin_scaling_modules():
        scaling.plot_data_scaling(full_df, other_dir)
        scaling.make_data_scaling_table(full_df, other_dir)

    first = f"core/{fm_modes[0]}"
    modes = ", ".join(f"`{m}/` ({eval_mode_label(m)})" for m in fm_modes)
    (out_dir / "README.md").write_text(
        f"""# NeuralBench outputs

Open first `{first}/category_leaderboard_perfect.md` (NeuralBench and category scores), then `{first}/core_bar_chart.png` (each task's score per model).

`core/` holds NeuralBench (one dataset per task), `full/` NeuralBench-Extended (every dataset), `lite/` the Lite suite, `other/` compute and data scaling; inside `core/` and `full/`, one folder per foundation-model adaptation strategy: {modes}.

`_perfect` scores run from Dummy (0) to the metric's perfect score, `_task_max` ones to the task's best model: 0-100 in the leaderboards, 0-1 in the CSV files and figures. The results tables keep each task's own metric.
""",
        encoding="utf8",
    )
    print(f"\nOutputs (README.md first) under {out_dir.resolve()}: {OUTPUT_SUBFOLDERS}")
