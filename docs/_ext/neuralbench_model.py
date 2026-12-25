# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""``.. neuralbench-model:: <-m name> ...`` and ``.. neuralbench-model-table::``.

A model page's facts (devices, class, checkpoint, parameters, the preprocessing it
reads, the NeuralBench datasets in its pretraining data, its config) come from the
registry and ``models/<name>.yaml``, so no page restates them by hand: see
``neuralbench/models/_TEMPLATE.rst``.
"""

import functools
import os
import re
import typing as tp
from pathlib import Path

import neuralbench_task as nt
from exca import ConfDict
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective
from unnamed_datasets import PLACEHOLDER, is_unnamed, names_unnamed, redact

NEURO_ROWS = {
    "frequency": "Sampling rate",
    "filter": "Band-pass",
    "notch_filter": "Notch",
    "scaler": "Scaler",
    "scale_factor": "Scale factor",
    "clamp": "Clamp",
    "baseline": "Baseline",
    "picks": "Channels",
}
NEURO_SKIPPED = ("infra", "name", "store_dtype", "on_filter_too_long")
FAMILIES = {"foundation": "Foundation model", "classic": "Task-specific model"}
# the devices with task pages: placeholder devices (ECG) are left out
TASK_DOCS = Path(__file__).parents[1] / "neuralbench" / "tasks"
DEVICES = tuple(d for d in nt.DEVICE_LABELS if (TASK_DOCS / d / "index.rst").exists())


@functools.cache
def _model_classes() -> dict[str, type]:
    from neuraltrain.models.base import BaseModelConfig

    def subclasses(cls: type) -> set[type]:
        return {s for c in cls.__subclasses__() for s in {c, *subclasses(c)}}

    return {c.__name__: c for c in subclasses(BaseModelConfig)}


@functools.cache
def _config(cli: str) -> tp.Any:
    from neuralbench import registry

    return ConfDict(registry.load_model_config(cli))


@functools.cache
def _devices(cli: str) -> tuple[str, ...]:
    from neuralbench import registry

    lists = (registry.DEVICE_CLASSIC_MODELS, registry.DEVICE_FM_MODELS)
    listed = tuple(d for d in DEVICES if any(cli in lst.get(d, []) for lst in lists))
    return listed or tuple(d for d in DEVICES if d == _entry(cli).device)  # not in -m all


def _entry(cli: str) -> tp.Any:
    from neuralbench.plots import _models

    config = _config(cli)
    name = config.get("brain_model_name") or config.get("brain_model_config.name")
    entry = _models.lookup_by_cli_name(cli) or next(
        (m for m in _models.MODELS if m.cli_name is None and m.config_name == name), None
    )
    if entry is None:
        raise ValueError(
            f"no ModelEntry has cli_name {cli!r}, nor config_name {name!r} without one"
        )
    return entry


def _plain(text: str) -> str:
    """The LaTeX of a ``ModelEntry`` field (for the paper's tables), as plain text."""
    text = text.replace(r"${\sim}$", "~").replace(r"\%", "%").replace(r"\&", "&")
    return re.sub(r"\$([^$]*)\$", r"\1", text)


def _class(cli: str) -> str:
    name = _config(cli).get("brain_model_config.name")
    cls = _model_classes().get(name)
    # a braindecode model's config, registered at import time, has no API page
    registered = cls is not None and "_MODEL_CLASS" in cls.__dict__
    if cls is None or (registered and cls.__module__ == "neuraltrain.models.base"):
        return f"``{name}``"
    return f":py:class:`~{cls.__module__}.{name}`"


CHECKPOINT_KEYS = (
    "from_pretrained_name",
    "checkpoint",
    "checkpoint_path",
    "pretrained_weights_fname",
    "upstream_checkpoint",
)


WEIGHTS_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".h5", ".npz", ".pkl")


def _is_path(value: tp.Any) -> bool:
    """Whether *value* names weights (a URI, path or weights file), not a variant label
    such as MtReNIRS's ``checkpoint: 10s`` or a dotted one (``v2.1``)."""
    return isinstance(value, str) and ("/" in value or value.endswith(WEIGHTS_SUFFIXES))


def _checkpoint(cli: str) -> str | None:
    """From the model's YAML, else its class's defaults; ``None`` for a model trained
    from scratch."""
    model = dict(_config(cli).get("brain_model_config") or {})
    cls = _model_classes().get(model.get("name"))
    fields = getattr(cls, "model_fields", {})
    for key in (*CHECKPOINT_KEYS, "pretrained_filename"):
        if model.get(key) is None and key in fields and fields[key].default is not None:
            model[key] = fields[key].default
    hub_id = model.get("from_pretrained_name")
    if hub_id is not None:
        text = f"`{hub_id} <https://huggingface.co/{hub_id}>`__"
        filename = model.get("pretrained_filename")
        return f"{text}, ``{filename}``" if filename is not None else text
    for key in CHECKPOINT_KEYS[1:]:
        if _is_path(model.get(key)):
            return f"``{model[key]}`` (``{key}``)"
    if _entry(cli).family == "foundation":
        return f"fetched by {_class(cli)}"
    return None


def _parameters(entry: tp.Any) -> str | None:
    from neuralbench.plots import _constants

    count = _constants.MODEL_PARAMS.get(entry.name, entry.param_count)
    # unknown, or set by the input space (0: an fMRI baseline)
    if count is None or count == 0:
        return None
    return f"{count / 1e6:.1f} M" if count >= 1e6 else f"{count / 1e3:.1f} K"


def _value(key: str, value: tp.Any) -> str:
    if value is None or value == []:
        return "none"
    if isinstance(value, bool):
        return str(value).lower()
    if key == "frequency":
        return value if isinstance(value, str) else f"{value:g} Hz"
    if key == "filter" and isinstance(value, list | tuple):
        low, high = value
        if low is None:
            return f"low-pass {high:g} Hz"
        return f"high-pass {low:g} Hz" if high is None else f"{low:g}-{high:g} Hz"
    if key == "notch_filter":
        values = value if isinstance(value, list | tuple) else [value]
        return ", ".join(f"{v:g}" for v in values) + " Hz"
    if isinstance(value, list | tuple):
        return ", ".join(map(str, value))
    if isinstance(value, dict):
        return ", ".join(f"{k} {_value(k, v)}" for k, v in value.items())
    return f"{value:g}" if isinstance(value, float) else str(value)


def _resolved(cli: str, device: str) -> tp.Any:
    from neuralbench import registry

    config = ConfDict(registry.load_default_config(device))
    config.update(_config(cli))
    return config


def _preprocessing(clis: list[str]) -> list[str]:
    from neuralbench import registry

    columns = [(cli, d) for cli in clis for d in _devices(cli)]
    devices = list(dict.fromkeys(d for _, d in columns))
    if not columns:
        return []
    resolved = {(cli, d): _resolved(cli, d) for cli, d in columns}
    defaults = {d: registry.load_default_config(d) for d in devices}
    set_by_model = {
        key
        for cli in clis
        for key in (_config(cli).get("data.neuro") or {})
        if key not in NEURO_SKIPPED
    }
    # what the model's YAML sets: the rest is the device default
    keys = [k for k in NEURO_ROWS if k in set_by_model]
    keys += sorted(set_by_model - set(keys))
    on_the_fly = "downstream_model_wrapper.on_the_fly_preprocessor"
    header = [""] + [f"``{cli}`` on {nt.DEVICE_LABELS[d]}" for cli, d in columns]
    header += [f"{nt.DEVICE_LABELS[d]} default" for d in devices]
    rows = []
    neuro = {c: resolved[c].get("data.neuro") or {} for c in columns}
    neuro |= {d: defaults[d].get("data", {}).get("neuro") or {} for d in devices}

    def cell(source: tp.Any, key: str) -> str:
        # a key no YAML sets takes the extractor's own default
        return (
            _value(key, neuro[source][key])
            if key in neuro[source]
            else "extractor default"
        )

    for key in keys:
        row = [NEURO_ROWS.get(key, f"``{key}``")]
        row += [cell(c, key) for c in columns] + [cell(d, key) for d in devices]
        rows.append(row)
    if any(_config(cli).get("compatible_spaces") is not None for cli in clis):
        row = ["Spaces"]
        for cli, _ in columns:
            default = _config(cli).get("default_space")
            default = default if isinstance(default, list) else [default]
            spaces = _config(cli).get("compatible_spaces") or []
            spaces = ["all"] if spaces == "all" else spaces
            row.append(
                ", ".join(
                    f"``{s}``" + (" (default)" if s in default else "") for s in spaces
                )
            )
        rows.insert(0, row + ["each task's"] * len(devices))
    if any(resolved[c].get(on_the_fly) is not None for c in columns):
        row = ["Per window"] + [_value("", resolved[c].get(on_the_fly)) for c in columns]
        rows.append(row + ["none"] * len(devices))
    lines = ["Preprocessing", "~~~~~~~~~~~~~", ""]
    if not rows:  # a list-table needs a body row
        return lines + ["The model's YAML sets none: the device default applies.", ""]
    lines += [".. list-table::", "   :header-rows: 1", ""]
    for row in [header, *rows]:
        lines += [f"   * - {row[0]}", *[f"     - {cell}" for cell in row[1:]]]
    return lines + [""]


def _overlap(clis: list[str]) -> list[str]:
    from neuralbench import registry

    lines = ["Pretraining data overlap", "~~~~~~~~~~~~~~~~~~~~~~~~", ""]
    seen = [_entry(cli).pretraining_overlap for cli in clis]
    if all(s is None for s in seen):
        return lines + ["Not recorded in the model registry.", ""]
    studies = set().union(*(s for s in seen if s is not None))
    devices = list(dict.fromkeys(d for cli in clis for d in _devices(cli)))
    found: list[tuple[str, list[str]]] = []
    for device in devices:
        for task in registry.TASKS.get(device, []):
            names = [
                f"{label} (default)" if stem is None else label
                for study, stem in registry._shipped_datasets(device, task)
                if study in studies and (stem is None or not stem.startswith("_"))
                for label in [PLACEHOLDER if is_unnamed(study) else study]
            ]
            if names:
                found.append((f"``{device}/{task}``", list(dict.fromkeys(names))))
    if not found:
        return lines + ["No NeuralBench dataset is in the pretraining data.", ""]
    lines += [
        "NeuralBench datasets whose recordings were in the pretraining data: results "
        "on them may be inflated, and their bars are hatched.",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "",
        "   * - Task",
        "     - Datasets",
    ]
    for task, names in found:
        lines += [f"   * - {task}", f"     - {', '.join(names)}"]
    return lines + [""]


def model_lines(clis: list[str], doc_dir: Path) -> list[str]:
    """The reStructuredText the ``neuralbench-model`` directive writes."""
    from neuralbench import registry

    entries = [_entry(cli) for cli in clis]
    by_name = list(dict.fromkeys(e.name for e in entries))
    runs = ", ".join(
        f"``-m {cli}`` ({', '.join(nt.DEVICE_LABELS[d] for d in _devices(cli)) or 'no device list'})"
        for cli in clis
    )
    unique = lambda values: "; ".join(dict.fromkeys(v for v in values if v is not None))  # noqa: E731
    first = entries[0]
    data = first.pretrain_data
    variants = list(dict.fromkeys(entries))
    if (
        len({e.variant for e in variants}) > 1
        and len({e.pretrain_data for e in variants}) > 1
    ):
        # checkpoints pretrained on different data, each labeled by its variant
        data = "; ".join(
            f"{e.variant}: {e.pretrain_data}" for e in variants if e.pretrain_data
        )
    pretraining = "; ".join(_plain(v) for v in (first.pretrain_strategy, data) if v)
    fields = [
        ("Name", "; ".join(by_name)),
        ("Family", FAMILIES.get(first.family, first.family)),
        ("CLI", runs),
        ("Class", unique(_class(cli) for cli in clis)),
        ("Checkpoint", unique(_checkpoint(cli) for cli in clis)),
        ("Parameters", unique(_parameters(e) for e in dict.fromkeys(entries))),
        ("Architecture", first.architecture),
        ("Pretraining", pretraining or None),
        ("Year", None if first.year is None else str(first.year)),
    ]
    lines = [f"| **{name}**: {redact(value)}" for name, value in fields if value]
    usage = [f"   neuralbench {d} <task> -m {cli}" for cli in clis for d in _devices(cli)]
    if usage:
        lines += ["", "Usage", "~~~~~", "", ".. code-block:: bash", "", *usage, ""]
    for cli in clis:
        config = registry._resolve_model_config_path(cli)
        if names_unnamed(Path(config).read_text(encoding="utf8")):
            lines += [f"The ``models/{cli}.yaml`` is {nt.NOT_SHOWN}.", ""]
            continue
        path = os.path.relpath(config, doc_dir)
        lines += [
            f".. dropdown:: Show ``models/{cli}.yaml``",
            "",
            f"   .. literalinclude:: {path}",
            "      :language: yaml",
            "",
        ]
    if first.family == "foundation":
        lines += _preprocessing(clis) + _overlap(clis)
    return lines


def _pages(doc_dir: Path) -> dict[str, str]:
    """``-m`` name -> the page of *doc_dir* whose directive renders it."""
    pages = {}
    for path in sorted(doc_dir.glob("[!_]*.rst")):
        for match in re.finditer(
            r"^\.\. neuralbench-model:: (.+)$", path.read_text("utf8"), re.MULTILINE
        ):
            for cli in match.group(1).split():
                pages.setdefault(cli, path.stem)
    return pages


def table_lines(family: str, doc_dir: Path) -> list[str]:
    """The ``neuralbench-model-table`` of *family* (``foundation`` or ``classic``)."""
    from neuralbench import registry

    lists = (
        registry.DEVICE_FM_MODELS
        if family == "foundation"
        else registry.DEVICE_CLASSIC_MODELS
    )
    # the models whose config ships with neuralbench: a plugin's stay out
    clis = list(
        dict.fromkeys(
            cli
            for d in DEVICES
            for cli in lists.get(d, [])
            if registry._resolve_model_config_path(cli).parent == registry.MODELS_DIR
        )
    )
    by_name: dict[str, list[str]] = {}
    for cli in clis:
        by_name.setdefault(_entry(cli).name, []).append(cli)
    pages = _pages(doc_dir)
    last = "Pretraining data" if family == "foundation" else "Class"
    lines = [".. list-table::", "   :header-rows: 1", ""]
    header = ["Model", "``-m``", "Devices", "Year", "Parameters", last]
    lines += [f"   * - {header[0]}", *[f"     - {cell}" for cell in header[1:]]]
    for name, group in sorted(
        by_name.items(), key=lambda kv: (_entry(kv[1][0]).year or 0, kv[0])
    ):
        entry = _entry(group[0])
        page = next((pages[cli] for cli in group if cli in pages), None)
        devices = list(dict.fromkeys(d for cli in group for d in _devices(cli)))
        cells = [
            f":doc:`{name} <{page}>`" if page is not None else name,
            ", ".join(f"``{cli}``" for cli in group),
            ", ".join(nt.DEVICE_LABELS[d] for d in devices),
            str(entry.year or ""),
            _parameters(entry) or "\\-",  # escaped: a bare "-" cell is a bullet list
            redact(_plain(entry.pretrain_data or ""))
            if family == "foundation"
            else _class(group[0]),
        ]
        lines += [f"   * - {cells[0]}", *[f"     - {cell}" for cell in cells[1:]]]
    return lines + [""]


class NeuralbenchModel(SphinxDirective):
    """``.. neuralbench-model:: <-m name> [<-m name> ...]``."""

    required_arguments = 1
    optional_arguments = 8
    has_content = False

    def run(self) -> list:
        doc_dir = Path(self.env.doc2path(self.env.docname)).parent
        try:
            lines = model_lines(list(self.arguments), doc_dir)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise self.error(
                f"neuralbench-model {' '.join(self.arguments)}: {exc!r}"
            ) from exc
        self.state_machine.insert_input(
            lines, f"<neuralbench-model {' '.join(self.arguments)}>"
        )
        return []


class NeuralbenchModelTable(SphinxDirective):
    """``.. neuralbench-model-table:: foundation`` (or ``classic``)."""

    required_arguments = 1
    has_content = False

    def run(self) -> list:
        family = self.arguments[0]
        if family not in FAMILIES:
            raise self.error(
                f"neuralbench-model-table: {family!r} is not one of {list(FAMILIES)}"
            )
        doc_dir = Path(self.env.doc2path(self.env.docname)).parent
        self.state_machine.insert_input(
            table_lines(family, doc_dir), "<neuralbench-model-table>"
        )
        return []


def setup(app: Sphinx) -> dict[str, tp.Any]:
    nt._use_throwaway_neuralbench_config()
    app.add_directive("neuralbench-model", NeuralbenchModel)
    app.add_directive("neuralbench-model-table", NeuralbenchModelTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
