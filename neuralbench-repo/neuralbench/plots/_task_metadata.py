# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Task metadata read from the task yamls (``{root}/{device}/{task}/config.yaml``
and ``datasets/*.yaml``, for every task root the registry discovers) and from
``neuralbench_stats.json``: default studies, split kinds and example counts, for
the bar-chart badges and the core / full filtering."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from neuralbench.plots._style import SplitKind

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Other ``data:`` fields (e.g. fNIRS preprocessing) may come before ``study:``:
# indented, blank or comment lines, never a top-level key.
_DATA_TO_STUDY = r"^data:[^\n]*(?:\n(?:[ \t][^\n]*|#[^\n]*)?)*?\n[ \t]+study:"

# Strict pattern: matches ``source: name: <id>`` directly, with no
# intermediate fields.  Used by the default-study lookup to mirror the
# historical ``benchmark.py`` semantics exactly.
_CONFIG_NAME_STRICT: re.Pattern[str] = re.compile(
    _DATA_TO_STUDY + r"\s*\n\s+source:\s*\n\s+name:\s*(\S+)",
    re.MULTILINE,
)

# Tolerant pattern: accepts intermediate fields (``path:``, ``infra:``,
# ...) between the ``source:`` header and the ``name:`` line.  Required
# for per-dataset override yamls that ``=replace=: true`` the entire
# study spec and therefore have to restate ``source.path`` etc.
_CONFIG_NAME_TOLERANT: re.Pattern[str] = re.compile(
    _DATA_TO_STUDY
    + r"(?:\s*\n\s+.*)*?\n\s+source:(?:\s*\n\s+[^\n]*)*?\n\s+name:\s*(\S+)",
    re.MULTILINE,
)
_DATASET_NAME_TOLERANT: re.Pattern[str] = re.compile(
    r"(?:^|\n)\s+source:(?:\s*\n\s+[^\n]*)*?\n\s+name:\s*(\S+)",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Filesystem walker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TaskYamlSpec:
    """A task's ``config.yaml``, or one of its ``datasets/*.yaml`` overrides."""

    device: str
    task_name: str
    yaml_path: Path
    yaml_text: str
    is_dataset_override: bool


def iter_task_yamls() -> Iterator[_TaskYamlSpec]:
    """Every task yaml of the registered task roots, in registry order, then
    sorted by device and task, each task's ``config.yaml`` before its dataset
    yamls; folders starting with ``_`` are skipped."""
    # deferred: registry imports neuralbench.plots._models at its module bottom
    from neuralbench import registry

    for base in registry._all_task_roots():
        if not base.is_dir():
            continue
        for device_dir in sorted(base.iterdir()):
            if not device_dir.is_dir() or device_dir.name.startswith("_"):
                continue
            device = device_dir.name
            for task_dir in sorted(device_dir.iterdir()):
                if not task_dir.is_dir() or task_dir.name.startswith("_"):
                    continue
                task_name = task_dir.name
                config_path = task_dir / "config.yaml"
                if config_path.exists():
                    yield _TaskYamlSpec(
                        device=device,
                        task_name=task_name,
                        yaml_path=config_path,
                        yaml_text=config_path.read_text("utf8"),
                        is_dataset_override=False,
                    )
                datasets_dir = task_dir / "datasets"
                if datasets_dir.exists():
                    for ds_path in sorted(datasets_dir.glob("*.yaml")):
                        yield _TaskYamlSpec(
                            device=device,
                            task_name=task_name,
                            yaml_path=ds_path,
                            yaml_text=ds_path.read_text("utf8"),
                            is_dataset_override=True,
                        )


def _study_label(spec: _TaskYamlSpec, name: str) -> str:
    """The results label of the study named *name* in *spec*: *name*, or for a task
    pooling studies (``ConcatStudies``) their names joined by ``+``."""
    from neuralbench import registry

    if name != registry.POOLED_SOURCE:
        return name
    config = registry.load_yaml_config(spec.yaml_path, safe=True)
    return registry.source_label(config["data"]["study"]["source"])


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def build_task_split_map() -> dict[tuple[str, str], SplitKind]:
    """Return ``{(task_name, study_name): split_kind}``.

    Per-dataset yamls override the task-level classification when they
    carry their own split spec; otherwise the task default is inherited
    so multi-dataset paradigms still receive a badge.  Where the stats JSON
    counts the test subjects also seen in train or validation, that count
    decides cross- vs within-subject.
    """
    out: dict[tuple[str, str], SplitKind] = {}
    # key: (device, task_name); a task's config.yaml is yielded before any dataset yaml
    task_kind: dict[tuple[str, str], SplitKind] = {}
    for spec in iter_task_yamls():
        if not spec.is_dataset_override:
            m = _CONFIG_NAME_TOLERANT.search(spec.yaml_text)
            if m is not None:
                kind = classify_split_yaml(spec.yaml_text)
                out[(spec.task_name, _study_label(spec, m.group(1)))] = kind
                task_kind[(spec.device, spec.task_name)] = kind
            continue
        m = _DATASET_NAME_TOLERANT.search(spec.yaml_text)
        if m is None:
            continue
        ds_study = _study_label(spec, m.group(1))
        if re.search(
            r"(split_by|test_split_query|valid_split_by|group_by):", spec.yaml_text
        ):
            out[(spec.task_name, ds_study)] = classify_split_yaml(spec.yaml_text)
        elif (spec.device, spec.task_name) in task_kind:
            out[(spec.task_name, ds_study)] = task_kind[(spec.device, spec.task_name)]
    # the data decides cross-subject: no test subject seen in train or val (collect_stats)
    for key, shared in _test_subjects_seen().items():
        if key in out:
            cross = out[key] == "cross_subject"
            out[key] = (
                "cross_subject"
                if shared == 0
                else ("within_subject" if cross else out[key])
            )
    return out


def _test_subjects_seen() -> dict[tuple[str, str], int]:
    """``{(task, study): test subjects also in train or val}`` from the stats JSON,
    the default variant's where several share a study."""
    path = _find_neuralbench_stats_path()
    variants = json.loads(path.read_text("utf8")).get("variants", []) if path else []
    labelled = [v for v in variants if v.get("test_subjects_seen") is not None]
    # core variants last, so they win
    labelled.sort(key=lambda v: v.get("variant") == "_primary")
    return {(v["task"], v["study"]): v["test_subjects_seen"] for v in labelled}


def default_studies_per_task(device: str | None = None) -> dict[str, list[str]]:
    """``{task_name: [default study, ...]}``, one per device (and task root) with
    that task (``meg/image`` and ``fmri/image``), or only *device*'s, in
    :func:`iter_task_yamls` order."""
    out: dict[str, list[str]] = {}
    for spec in iter_task_yamls():
        if spec.is_dataset_override or (device is not None and spec.device != device):
            continue
        m = _CONFIG_NAME_STRICT.search(spec.yaml_text)
        if m is not None:
            out.setdefault(spec.task_name, []).append(_study_label(spec, m.group(1)))
    return out


def default_study_names() -> dict[str, str]:
    """``{task_name: default study}``, the first device's for a task several
    devices share (see :func:`default_studies_per_task`)."""
    return {task: studies[0] for task, studies in default_studies_per_task().items()}


# ---------------------------------------------------------------------------
# Split-kind classifier
# ---------------------------------------------------------------------------


def classify_split_yaml(yaml_text: str) -> SplitKind:
    """Classify a task/dataset yaml into one of three coarse split buckets.

    Applies a cascade over the ``data.study.split`` fields:

    1. ``test_split_query`` (PredefinedSplit) -- string matched against
       ``subject``/``release``/``split == 'eval'`` (cross-subject) vs
       ``session``/``run``/``sequence_id`` (within-subject).
    2. ``split_by`` (SklearnSplit) -- ``subject``/``release``/``acquisition``
       → cross-subject, ``_index`` → random, anything else (timeline,
       session, concept, text, sequence_id) → within-subject.
    3. ``valid_split_by`` as a last-resort proxy for the test split when
       a PredefinedSplit uses an opaque ``col_name`` column.

    A ``ChronologicalSplit`` without a test query (contiguous stretches of
    each recording) is ``within_subject``.

    The default when no split spec is found is ``within_subject``; this
    default is never actually hit on the current task set, but is safer
    than ``random`` as a generic fallback.
    """
    # 1. test_split_query
    m = re.search(
        r"test_split_query:\s*\"([^\"]+)\"|test_split_query:\s*(null|\S+)",
        yaml_text,
    )
    if m:
        query = m.group(1) or m.group(2)
        if query not in (None, "null"):
            low = query.lower()
            if "subject" in low or "release" in low or "split == 'eval'" in low:
                return "cross_subject"
            if "session" in low or "run " in low or "run=" in low or "sequence_id" in low:
                return "within_subject"

    if re.search(r"name:\s*ChronologicalSplit", yaml_text):
        return "within_subject"

    # 2. split_by (direct SklearnSplit grouping key)
    m = re.search(r"^\s*split_by:\s*(\S+)", yaml_text, re.MULTILINE)
    if m:
        val = m.group(1)
        # acquisition: fNIRS hyperscanning dyads, which group whole subjects
        if val in ("subject", "release", "acquisition"):
            return "cross_subject"
        if val == "_index":
            return "random"
        return "within_subject"

    # 3. valid_split_by as a proxy when PredefinedSplit uses a `col_name`
    #    column without a queryable `test_split_query`.
    m = re.search(r"^\s*valid_split_by:\s*(\S+)", yaml_text, re.MULTILINE)
    if m:
        val = m.group(1)
        if val in ("subject", "release"):
            return "cross_subject"
        if val == "_index":
            return "random"
        return "within_subject"

    return "within_subject"


# ---------------------------------------------------------------------------
# n_examples (JSON, not yaml)
# ---------------------------------------------------------------------------


def _find_neuralbench_stats_path() -> Path | None:
    """The first ``plots/neuralbench_stats.json`` of neuralbench or of a
    ``neuralbench.tasks`` plugin, else ``None`` (no badges)."""
    from neuralbench import registry

    for plots_dir in registry._roots(Path(__file__).resolve().parent, "plots"):
        path = plots_dir / "neuralbench_stats.json"
        if path.exists():
            return path
    return None


def build_task_n_examples_map() -> dict[tuple[str, str], int]:
    """Return ``{(task_name, study_name): n_examples}`` from the stats JSON.

    Reads the ``variants`` list in ``neuralbench_stats.json``; only the
    default variant (``variant == "_primary"``) is retained per
    ``(task, study)`` pair.  Returns an empty dict when the stats file
    is unavailable -- callers should treat a missing entry as "unknown"
    and omit the example-count badge.
    """
    path = _find_neuralbench_stats_path()
    if path is None:
        return {}
    blob = json.loads(path.read_text("utf8"))
    mapping: dict[tuple[str, str], int] = {}
    for v in blob.get("variants", []):
        task = v.get("task")
        study = v.get("study")
        n = v.get("n_examples")
        if task is None or study is None or n is None:
            continue
        # Keep the default variant for each (task, study) if present;
        # otherwise accept the first seen (max n_subjects entry).
        if (task, study) in mapping and v.get("variant") != "_primary":
            continue
        mapping[(task, study)] = int(n)
    return mapping
