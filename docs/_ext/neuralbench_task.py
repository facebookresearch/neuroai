# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""``.. neuralbench-task:: <device> <task>``: a task page's facts, read from the registry.

The header, the usage commands, the datasets that ship with the task and its ``config.yaml``
come from the task's resolved config, so no page restates them by hand: see
``neuralbench/tasks/_TEMPLATE.rst``. ``.. neuralbench-devices::`` (task and dataset
counts per device benchmark) and ``.. neuralbench-lite:: <device>`` (a Lite suite's
items) do the same for the benchmark overview and the device task indexes.
"""

import functools
import json
import os
import tempfile
import typing as tp
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective
from unnamed_datasets import PLACEHOLDER, is_unnamed, names_unnamed

DEVICE_LABELS = {
    "eeg": "EEG",
    "meg": "MEG",
    "ieeg": "iEEG",
    "fmri": "fMRI",
    "emg": "EMG",
    "ecg": "ECG",
    "fnirs": "fNIRS",
}
BADGES = {
    "Binary classification": "info",
    "Multiclass classification": "info",
    "Classification": "info",
    "Multilabel classification": "primary",
    "Regression": "success",
    "Retrieval": "dark",
}
# a trigger on the recording itself: windows tile it
RECORDING_EVENTS = ("Eeg", "Meg", "Ieeg", "Fmri", "Emg", "BidsEmg", "Ecg", "Fnirs")
# devices whose tasks belong to no suite (outside the device benchmarks)
SUITELESS_DEVICES = ("emg", "ecg")
# a cell or YAML that would name an unnamed dataset (unnamed_datasets.py)
NOT_SHOWN = "not shown (it names a dataset under review)"


def _use_throwaway_neuralbench_config() -> None:
    """Point ``NEURALBENCH_CONFIG`` at a throwaway config when the build has none."""
    from neuralbench import config_manager

    if (
        "NEURALBENCH_CONFIG" in os.environ
        or config_manager.get_default_config_path().exists()
    ):
        return
    root = Path(tempfile.mkdtemp(prefix="neuralbench_docs_"))
    config = dict.fromkeys(("USER", "ENTITY_NAME", "PROJECT_NAME"), "neuralbench")
    config |= {
        f"{name.upper()}_DIR": str(root / name) for name in ("data", "cache", "save")
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf8")
    os.environ["NEURALBENCH_CONFIG"] = str(root / "config.json")


@functools.cache
def _study_classes() -> dict[str, type]:
    import neuralset as ns

    return ns.Study.catalog()


def _study(name: str, described: bool = False) -> str:
    if "+" in name:  # a dataset pooling studies (ConcatStudies)
        return ", ".join(_study(part, described) for part in name.split("+"))
    if is_unnamed(name):
        return PLACEHOLDER
    cls = _study_classes().get(name)
    if cls is None:
        return f"``{name}``"
    text = f":py:class:`~{cls.__module__}.{cls.__name__}`"
    if described and cls.description:
        text += f": {' '.join(cls.description.split()).rstrip('.')}"
    return f"{text} (`source <{cls.url}>`__)" if cls.url else text


def _target(config: tp.Any) -> str:
    chain = [config.get("data.target") or {}]
    while isinstance(chain[-1].get("extractor"), dict):
        chain.append(chain[-1]["extractor"])
    inner = chain[-1]
    detail = inner.get("model_name")
    if detail is None and inner.get("event_field") is not None:
        types = inner.get("event_types")
        types = "/".join(types) if isinstance(types, list) else types
        detail = f"{types}.{inner['event_field']}"
    text = " of ".join(f"``{extractor.get('name')}``" for extractor in chain)
    return f"{text} (``{detail}``)" if detail is not None else text


def _n_classes(config: tp.Any) -> tuple[str | None, int | None]:
    for metric in config.get("metrics") or []:
        if not isinstance(metric, dict) or metric.get("log_name") != "acc":
            continue
        kwargs = metric.get("kwargs") or {}
        if "task" in kwargs:
            return kwargs["task"], kwargs.get("num_classes") or kwargs.get("num_labels")
    return None, None


def _objective(config: tp.Any) -> str:
    loss = config.get("loss.name")
    if loss == "MultiLoss":  # the objective of its first loss
        losses = config.get("loss.losses") or {}
        loss = next(iter(losses.values()), {}).get("name", loss)
    if loss == "ClipLoss":
        return "Retrieval"
    if loss in ("MSELoss", "L1Loss"):
        return "Regression"
    kind, n_classes = _n_classes(config)
    if kind == "multilabel":
        return "Multilabel classification"
    if n_classes is not None:
        return "Binary classification" if n_classes == 2 else "Multiclass classification"
    fallback = {
        "CrossEntropyLoss": "Classification",
        "BCEWithLogitsLoss": "Multilabel classification",
        "CTCLoss": "Sequence decoding",
    }
    return fallback.get(loss, str(loss))


def _metric(device: str, task: str, config: tp.Any) -> str:
    from neuralbench.aggregator import BenchmarkAggregator
    from neuralbench.plots import _constants

    by_loss = BenchmarkAggregator.model_fields["loss_to_metric_mapping"].default
    key = _constants.DEVICE_TASK_METRICS.get(device, {}).get(task)
    key = key or by_loss.get(config.get("loss.name"))
    if key is None:
        return "-"
    text = f"{_constants.METRIC_DISPLAY_NAMES.get(key, key)} (``{key}``)"
    _, n_classes = _n_classes(config)
    if "inv_norm_rank" in key:
        return f"{text}, chance 0.5"
    if key.endswith("pearsonr"):
        return f"{text}, chance 0"
    if key.endswith("bal_acc") and n_classes is not None:
        return f"{text}, chance {100 / n_classes:.3g} %"
    return text


def _split(config: tp.Any) -> str:
    split = config.get("data.study.split") or {}
    if split.get("test_split_query") is not None:
        return f"predefined test set (``{split['test_split_query']}``)"
    if split.get("name") == "ChronologicalSplit":
        return f"chronological, within each ``{split.get('group_by')}``"
    if split.get("split_by") is not None:
        return f"held out by ``{split['split_by']}``"
    if split.get("name") == "PredefinedSplit":
        return f"predefined (``{split.get('col_name')}`` column)"
    if split.get("name") == "CreateColumn":  # writes the split column itself
        source = split.get("query_column_name")
        origin = f", from ``{source}``" if source else ""
        return f"predefined (``{split.get('column')}`` column{origin})"
    return f"``{split.get('name')}``"


def _window(config: tp.Any) -> str:
    start, duration = config.get("data.start"), config.get("data.duration")
    stride, trigger = config.get("data.stride"), config.get("data.trigger_event_type")
    if duration is None:
        return "-"
    if trigger in RECORDING_EVENTS:
        every = (
            f", every {stride:g} s" if stride is not None and stride != duration else ""
        )
        return f"{duration:g} s windows tiling each recording{every}"
    start = 0.0 if start is None else start
    where = "from" if start >= 0 else "around"
    text = f"{start:g} to {start + duration:g} s {where} each ``{trigger}`` onset"
    offset = config.get("data.neuro.offset")
    if offset is None or offset == 0:
        return text
    return f"{text}, recording offset by {offset:g} s"


def _spaces(device: str, task: str, config: tp.Any) -> str | None:
    from neuralbench import registry

    default = config.get("default_space")
    spaces = [
        *(config.get("available_spaces") or []),
        *registry._task_variant_paths(device, task, "spaces"),
    ]
    if default is None and not spaces:
        return None
    others = [s for s in dict.fromkeys(spaces) if s != default]
    return ", ".join(
        [f"``{default}`` (default)"] * (default is not None)
        + [f"``{s}``" for s in others]
    )


def task_lines(device: str, task: str, doc_dir: Path) -> list[str]:
    """The reStructuredText the directive writes for *device*'s *task*."""
    from neuralbench import registry
    from neuralbench.experiment_config import merge_task_config
    from neuralbench.plots import _constants

    task_dir = registry._resolve_task_dir(device, task)
    variants = registry._shipped_datasets(device, task)
    core = merge_task_config(device, task)
    validated = not task.startswith("_")
    objective = _objective(core)
    fields = [
        ("Name", f"``{task}``"),
        ("Device", DEVICE_LABELS.get(device, device)),
        ("Category", _constants.task_to_category().get(task)),
        (
            "Status",
            None if validated else f"unvalidated: ``neuralbench {device} all`` skips it",
        ),
        ("Dataset", _study(variants[0][0], described=True)),
        ("Objective", f":bdg-{BADGES.get(objective, 'secondary')}:`{objective}`"),
        ("Target", _target(core)),
        ("Metric", _metric(device, task, core)),
        ("Split", _split(core)),
        ("Window", _window(core)),
        ("Spaces", _spaces(device, task, core)),
    ]
    if validated and device not in SUITELESS_DEVICES:
        suites = (
            ["NeuralBench", "Extended"]
            if device in registry.FULL_SUITE_DEVICES
            else ["NeuralBench"]
        )
        if "lite" in registry.SUITES.get(device, {}):
            lite = [
                e["dataset"]
                for e in registry.load_suite(device, "lite")["evals"]
                if e["task"] == task
            ]
            if lite:
                named = (PLACEHOLDER if is_unnamed(x) else x for x in lite)
                suites.append(
                    "Lite" if lite == [variants[0][0]] else f"Lite ({', '.join(named)})"
                )
        fields.append(("Suites", ", ".join(suites)))
    lines = [
        f"| **{name}**: {NOT_SHOWN if names_unnamed(value) else value}"
        for name, value in fields
        if value is not None
    ]
    lines += [
        "",
        "Usage",
        "~~~~~",
        "",
        ".. code-block:: bash",
        "",
        f"   neuralbench {device} {task}",
    ]
    others = variants[1:]
    named = [stem for study, stem in others if not is_unnamed(study)]
    if named:
        lines.append(f"   neuralbench {device} {task} --dataset {named[0]}")
    config_path = os.path.relpath(task_dir / "config.yaml", doc_dir)
    if names_unnamed((task_dir / "config.yaml").read_text(encoding="utf8")):
        lines += ["", f"The ``config.yaml`` is {NOT_SHOWN}.", ""]
    else:
        lines += [
            "",
            ".. dropdown:: Show ``config.yaml``",
            "",
            f"   .. literalinclude:: {config_path}",
            "      :language: yaml",
            "",
        ]
    if others:
        lines += ["Datasets", "~~~~~~~~", "", ".. list-table::", "   :header-rows: 1", ""]
        rows = [
            ("Study", "``--dataset``", "Split"),
            (_study(variants[0][0]), "(default)", _split(core)),
        ]
        for study, stem in others:
            config = merge_task_config(device, task, stem)
            status = " (unvalidated)" if stem.startswith("_") else ""
            same = config.get("data.study.split") == core.get("data.study.split")
            rows.append(
                (
                    _study(study),
                    "not shown" if is_unnamed(study) else f"``{stem}``{status}",
                    "as default" if same else _split(config),
                )
            )
        for row in rows:
            row = tuple(NOT_SHOWN if names_unnamed(cell) else cell for cell in row)
            lines += [f"   * - {row[0]}", *[f"     - {cell}" for cell in row[1:]]]
        lines.append("")
        # each variant's YAML, whose comments give the reasons for its choices
        paths = registry._task_variant_paths(device, task, "datasets")
        for study, stem in others:
            path = paths.get(stem)
            if path is None or is_unnamed(study):
                continue
            if names_unnamed(Path(path).read_text(encoding="utf8")):
                continue
            lines += [
                f".. dropdown:: Show ``datasets/{stem}.yaml``",
                "",
                f"   .. literalinclude:: {os.path.relpath(path, doc_dir)}",
                "      :language: yaml",
                "",
            ]
    return lines


class NeuralbenchTask(SphinxDirective):
    """``.. neuralbench-task:: <device> <task>``."""

    required_arguments = 2
    has_content = False

    def run(self) -> list:
        device, task = self.arguments
        doc_dir = Path(self.env.doc2path(self.env.docname)).parent
        try:
            lines = task_lines(device, task, doc_dir)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise self.error(f"neuralbench-task {device} {task}: {exc!r}") from exc
        self.state_machine.insert_input(lines, f"<neuralbench-task {device} {task}>")
        return []


def _list_table(rows: list[tuple[str, ...]]) -> list[str]:
    lines = [".. list-table::", "   :header-rows: 1", ""]
    for row in rows:
        lines += [f"   * - {row[0]}", *[f"     - {cell}" for cell in row[1:]]]
    return [*lines, ""]


def _scored_tasks(device: str) -> list[str]:
    """The device's validated tasks in the NeuralBench score: the Signal category is reported, not counted (as the
    paper)."""
    from neuralbench import registry
    from neuralbench.plots import _constants

    category = _constants.task_to_category()
    return [t for t in registry.TASKS.get(device, []) if category.get(t) != "Signal"]


def _counts(device: str) -> tuple[int, int]:
    """Scored validated tasks and the distinct studies their shipped, validated datasets read."""
    from neuralbench import registry

    tasks = _scored_tasks(device)
    studies = {
        study
        for task in tasks
        for study, stem in registry._shipped_datasets(device, task)
        if not (stem or "").startswith("_")
    }
    return len(tasks), len(studies)


def _core_count(device: str) -> int:
    """NeuralBench's (Core) datasets: the distinct studies of the scored tasks' primary datasets."""
    from neuralbench import registry

    tasks = _scored_tasks(device)
    return len({registry._task_datasets(device, task)[0][0] for task in tasks})


def _lite(device: str) -> dict[str, tp.Any] | None:
    from neuralbench import registry

    if "lite" not in registry.SUITES.get(device, {}):
        return None
    return registry.load_suite(device, "lite")


def devices_lines(
    devices: list[str], datasets: dict[str, int] | None = None
) -> list[str]:
    """One row per device benchmark: tasks, NeuralBench's and Extended's datasets and
    suite versions.

    *datasets* gives a device's Extended dataset count (the paper's) when fewer ship;
    the shipped count follows it in parentheses.
    """
    from neuralbench import registry

    rows = [("Benchmark", "Tasks", "Datasets", "Extended datasets", "Version", "Lite")]
    for device in devices:
        label = DEVICE_LABELS.get(device, device)
        n_tasks, n_studies = _counts(device)
        extended = (datasets or {}).get(device, n_studies)
        version = registry.BENCHMARK_VERSIONS.get(device)
        lite = _lite(device)
        rows.append(
            (
                f":doc:`NeuralBench-{label} </neuralbench/tasks/{device}/index>`",
                str(n_tasks),
                str(_core_count(device)),
                f"{extended} ({n_studies} ship)"
                if extended > n_studies
                else str(n_studies),
                f"v{version}" if version is not None else "none",
                f"v{lite['version']} ({len(lite['evals'])} items)" if lite else "none",
            )
        )
    return _list_table(rows)


def lite_lines(device: str) -> list[str]:
    """A device's Lite suite, one row per item, or a sentence when it has none."""
    label = DEVICE_LABELS.get(device, device)
    lite = _lite(device)
    if lite is None:
        return [f"NeuralBench-{label} has no Lite suite.", ""]
    rows = [("Category", "Task", "Dataset")]
    for item in lite["evals"]:
        rows.append(
            (
                item.get("category", ""),
                f":doc:`{item['task']} </neuralbench/tasks/{device}/{item['task']}>`",
                _study(item["dataset"]),
            )
        )
    head = (
        f"``NeuralBench-{label}-Lite v{lite['version']}`` "
        f"(``neuralbench {device} lite``):"
    )
    return [head, "", *_list_table(rows)]


class NeuralbenchDevices(SphinxDirective):
    """``.. neuralbench-devices:: <device> ...`` with ``:datasets: meg=24 ...``.

    The Extended datasets that don't ship are not in the registry, so the page passes
    them.
    """

    required_arguments = 1
    optional_arguments = 10
    option_spec = {"datasets": str}
    has_content = False

    def run(self) -> list:
        pairs = (self.options.get("datasets") or "").split()
        datasets = {k: int(v) for k, v in (pair.split("=", 1) for pair in pairs)}
        lines = devices_lines(list(self.arguments), datasets)
        self.state_machine.insert_input(lines, "<neuralbench-devices>")
        return []


class NeuralbenchLite(SphinxDirective):
    """``.. neuralbench-lite:: <device>``: the items of a device's Lite suite."""

    required_arguments = 1
    has_content = False

    def run(self) -> list:
        (device,) = self.arguments
        self.state_machine.insert_input(
            lite_lines(device), f"<neuralbench-lite {device}>"
        )
        return []


def setup(app: Sphinx) -> dict[str, tp.Any]:
    _use_throwaway_neuralbench_config()
    app.add_directive("neuralbench-task", NeuralbenchTask)
    app.add_directive("neuralbench-devices", NeuralbenchDevices)
    app.add_directive("neuralbench-lite", NeuralbenchLite)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
