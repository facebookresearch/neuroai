# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export the NeuralBench release bundle: split membership, reference results and
the floor of every item.

``splits`` writes which recordings, and where the split holds out stimuli which
stimuli, every item of the released suites puts in train, validation and test. It
builds the study events of every model's runs, extracting no signal. ``results``
copies the tidy results of a ``--plot-cached`` collect per suite and adaptation
preset, with the floors (Dummy scores) as :func:`compute_item_bounds
<neuralbench.plots.normalized_summary.compute_item_bounds>` returns them.
``manifest`` gathers both into ``manifest.json``; ``check`` recomputes the split of
items and compares it with a bundle.

Usage::

    python neuralbench-repo/neuralbench/scripts/release_bundle.py splits BUNDLE eeg
    python neuralbench-repo/neuralbench/scripts/release_bundle.py results BUNDLE eeg \\
        --core SAVE_DIR/outputs/eeg/core --full SAVE_DIR/outputs/eeg/full
    python neuralbench-repo/neuralbench/scripts/release_bundle.py manifest BUNDLE
    python neuralbench-repo/neuralbench/scripts/release_bundle.py check BUNDLE eeg n170
"""

import argparse
import dataclasses
import gzip
import hashlib
import json
import logging
import math
import os
import platform
import re
import subprocess
import time
import typing as tp
import warnings
from importlib import metadata
from pathlib import Path

import pandas as pd
import pydantic

import neuralset as ns
from neuralbench import config_manager, registry
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.plots import normalized_summary

LOGGER = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SUITES = ("core", "lite", "full")
#: packages whose studies ship publicly
_PUBLIC_PACKAGES = ("neuralfetch", "neuralset")
#: event columns that identify a recording or an event, not a held-out stimulus
_NOT_STIMULI = frozenset(
    {"timeline", "subject", "split", "index", "_index", "type", "start", "duration"}
)
#: step fields that hold local paths or resources, left out of the manifest
_LOCAL_FIELDS = frozenset({"infra", "path", "cluster_cache", "timelines"})
_VERSIONED = (
    "neuralbench",
    "neuralset",
    "neuralfetch",
    "neuraltrain",
    "exca",
    "pandas",
    "numpy",
    "scikit-learn",
)


@dataclasses.dataclass(frozen=True)
class Item:
    """A task on one dataset, in the released suites that list it."""

    device: str
    task: str
    stem: str | None  # datasets/ file stem, None for the task's default study
    dataset: str  # the dataset_name of its results
    suites: tuple[str, ...]
    fold_of: str | None = None  # an extra fold of this task (registry.TASK_FOLDS)

    @property
    def key(self) -> str:
        """The item's key in the results and floors."""
        return f"{self.fold_of or self.task}|{self.dataset}"

    @property
    def folder(self) -> Path:
        return Path("splits", self.device, self.task, self.dataset)

    def record(self) -> dict[str, tp.Any]:
        return {
            "device": self.device,
            "task": self.task,
            "dataset": self.dataset,
            "variant": self.stem,
            "fold_of": self.fold_of,
            "suites": list(self.suites),
            "key": self.key,
        }


def _dataset_label(device: str, task: str, stem: str | None) -> str:
    default = registry._task_datasets(device, task)[0][0]
    return registry._dataset_label(device, task, stem or default)


def released_items(device: str) -> list[Item]:
    """The items of *device*'s NeuralBench and Lite suites and, on
    :data:`~neuralbench.registry.FULL_SUITE_DEVICES`, of its Extended suite, then the
    extra folds of its tasks."""
    tasks = registry.TASKS.get(device, [])
    suites: dict[tuple[str, str | None], list[str]] = {(t, None): ["core"] for t in tasks}
    if "lite" in registry.SUITES.get(device, {}):
        for entry in registry.load_suite(device, "lite")["evals"]:
            stem = registry._resolve_dataset_stem(device, entry["task"], entry["dataset"])
            suites.setdefault((entry["task"], stem), []).append("lite")
    if device in registry.FULL_SUITE_DEVICES:
        for task in tasks:
            for _, stem in registry._shipped_datasets(device, task):
                if stem is None or not stem.startswith("_"):  # as --dataset all
                    suites.setdefault((task, stem), []).append("full")
    items = [
        Item(device, task, stem, _dataset_label(device, task, stem), tuple(names))
        for (task, stem), names in sorted(
            suites.items(), key=lambda pair: (pair[0][0], pair[0][1] or "")
        )
    ]
    items += [
        Item(device, fold, None, _dataset_label(device, fold, None), ("core",), task)
        for fold, task in registry.TASK_FOLDS.get(device, {}).items()
        if task in tasks
    ]
    return items


# ---------------------------------------------------------------------------
# Split membership
# ---------------------------------------------------------------------------


def _study_configs(
    item: Item,
) -> list[tuple[dict[str, tp.Any], list[str], list[str | None]]]:
    """The distinct ``(data.study, trigger types)`` of the item's runs, all models
    included, each with the spaces (fMRI) of the runs that read it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. the spaces a model skips
        configs = build_experiment_configs(
            item.device, item.task, model="all", dataset=item.stem, quiet=True
        )
    groups: dict[str, tuple[dict[str, tp.Any], list[str], list[str | None]]] = {}
    for config in configs:
        study = json.loads(json.dumps(config["data"]["study"], default=str))
        trigger = config["data"]["trigger_event_type"]
        triggers = [trigger] if isinstance(trigger, str) else list(trigger)
        key = json.dumps([study, triggers], sort_keys=True)
        spaces = groups.setdefault(key, (study, triggers, []))[2]
        if config.get("space_name") not in spaces:
            spaces.append(config.get("space_name"))
    return list(groups.values())


def _steps(chain: ns.Step) -> list[ns.Step]:
    steps = getattr(chain, "steps", [chain])
    return list(steps.values()) if isinstance(steps, dict) else list(steps)


def _events(study: dict[str, tp.Any], workers: int) -> tuple[ns.Step, pd.DataFrame]:
    """The study chain, loading timelines in at most *workers* processes, and its events."""
    pool = {"backend": "ProcessPool", "keep_in_ram": True, "max_jobs": workers}
    source = {**study["source"], "timelines": {"infra": pool}}  # out of the study uid
    chain = pydantic.TypeAdapter(ns.Step).validate_python({**study, "source": source})
    return chain, chain.run()


def stimulus_columns(chain: ns.Step, triggers: pd.DataFrame) -> list[str]:
    """The trigger columns whose values the split holds out together and that vary
    within a recording: the stimuli, or concepts, of a stimulus-level split."""
    named: set[str] = set()
    for step in _steps(chain):
        for field in ("split_by", "valid_split_by"):
            value = getattr(step, field, None)
            if isinstance(value, str):
                named.add(value)
        for field in ("test_split_query", "valid_split_query"):
            named.update(re.findall(r"[A-Za-z_]\w*", getattr(step, field, None) or ""))
    columns = sorted((named & set(triggers.columns)) - _NOT_STIMULI)
    if not columns:
        return []
    per_recording = triggers[columns].astype(str).groupby(triggers["timeline"]).nunique()
    return [column for column in columns if per_recording[column].max() > 1]


def _count(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    counts = rows.groupby(by, dropna=False, sort=False).size()
    return counts.rename("n_triggers").reset_index()


def _portable(values: pd.Series, study: str, folders: tp.Iterable[str]) -> pd.Series:
    """*values* with every path into the study's folder, wherever it is stored and
    whichever of its *folders* names it, starting at *study*."""
    names = "|".join(re.escape(name) for name in sorted({study, *folders} - {""}))
    folder = re.compile(rf"/[^,=\s]*?/(?:{names})(?=[/,]|$)")
    out = values.map(lambda v: folder.sub(study, v) if isinstance(v, str) else v)
    local = out[out.map(lambda v: isinstance(v, str) and bool(re.search("(^|[=,])/", v)))]
    if not local.empty:
        raise ValueError(f"Local path outside the {study} folder: {local.iloc[0]!r}")
    return out


def membership(
    events: pd.DataFrame,
    triggers: list[str],
    chain: ns.Step,
    study: str,
    folders: tp.Iterable[str] = (),
) -> dict[str, pd.DataFrame]:
    """The split membership tables of a study chain's events, by file name.

    ``recordings.csv`` counts the triggers of each recording (timeline) in each split;
    ``stimuli.csv`` those of each held-out stimulus (:func:`stimulus_columns`);
    ``triggers.csv.gz``, written when a recording holds several splits, gives the
    split of each trigger. Paths into the study folder (named *study* or one of
    *folders*) start with *study*.
    """
    if "split" not in events.columns:
        raise ValueError(f"No split column in the events: {sorted(events.columns)}")
    rows = events[events["type"].isin(triggers) & events["split"].isin(SPLITS)]
    if rows.empty:
        raise ValueError(f"No {triggers} event in the {SPLITS} splits")
    columns = stimulus_columns(chain, rows)
    portable = {c: _portable(rows[c], study, folders) for c in ["timeline", *columns]}
    rows = rows.assign(**portable)
    tables = {"recordings.csv": _count(rows, ["timeline", "subject", "split"])}
    if columns:
        tables["stimuli.csv"] = _count(rows, [*columns, "split"])
    if tables["recordings.csv"]["timeline"].duplicated().any():
        kinds = ["type"] if len(triggers) > 1 else []
        tables["triggers.csv.gz"] = rows[["timeline", "start", *kinds, "split", *columns]]
    return tables


def _cell(value: tp.Any) -> str:
    missing = value is None or value is pd.NA
    if missing or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def canonical_csv(table: pd.DataFrame) -> str:
    """*table* as the CSV text that the bundle writes and hashes.

    Cells are text, missing values empty and ``start`` with 6 decimals; rows are
    sorted on that text, ``start`` on its value.
    """
    text = table.astype(object).map(_cell)
    keys = text.drop(columns="n_triggers", errors="ignore")
    if "start" in table:
        text["start"] = table["start"].map("{:.6f}".format)
        keys["start"] = table["start"].astype(float)
    order = keys.sort_values(list(keys.columns), kind="stable").index
    return text.loc[order].to_csv(index=False, lineterminator="\n")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read(path: Path) -> str:
    """Text of a bundle file, decompressed."""
    if path.suffix == ".gz":
        return gzip.decompress(path.read_bytes()).decode()
    return path.read_text("utf8")


def _write(path: Path, text: str) -> None:
    data = text.encode()
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def _counts(tables: dict[str, pd.DataFrame]) -> dict[str, tp.Any]:
    recordings = tables["recordings.csv"]
    stimuli = tables.get("stimuli.csv")
    counts: dict[str, tp.Any] = {}
    for split in SPLITS:
        part = recordings[recordings["split"] == split]
        counts[split] = {
            "recordings": int(part["timeline"].nunique()),
            "subjects": int(part["subject"].nunique()),
            "triggers": int(part["n_triggers"].sum()),
        }
        if stimuli is not None:
            counts[split]["stimuli"] = int((stimuli["split"] == split).sum())
    subjects = {s: set(recordings["subject"][recordings["split"] == s]) for s in SPLITS}
    seen = subjects["test"] & (subjects["train"] | subjects["val"])
    counts["test_subjects_also_in_train_or_val"] = len(seen)
    return counts


def _split_steps(study: dict[str, tp.Any]) -> dict[str, tp.Any]:
    """The configured study steps that assign or read the split."""
    return {
        name: {k: v for k, v in step.items() if k not in _LOCAL_FIELDS}
        for name, step in study.items()
        if name != "source" and "split" in (name + json.dumps(step)).lower()
    }


def item_splits(item: Item, workers: int) -> tuple[dict[str, tp.Any], dict[Path, str]]:
    """The manifest record of *item* and the text of its membership files, by path.

    Runs whose study chains give the same membership (e.g. fMRI spaces that keep
    the same recordings) share one group of files; otherwise each group has its
    own ``space-<space>`` folder.
    """
    groups: list[tuple[dict[str, tp.Any], dict[str, str]]] = []
    for study, triggers, spaces in _study_configs(item):
        chain, events = _events(study, workers)
        source = _steps(chain)[0]
        path = Path(getattr(source, "path", "."))
        folders = {path.name, path.resolve().name}  # e.g. a symlinked study folder
        tables = membership(events, triggers, chain, type(source).__name__, folders)
        texts = {name: canonical_csv(table) for name, table in tables.items()}
        same = [group for group, known in groups if known == texts]
        if same:
            same[0]["spaces"] += spaces
            continue
        stimuli = tables.get("stimuli.csv", pd.DataFrame(columns=["split", "n_triggers"]))
        group: dict[str, tp.Any] = {
            "spaces": spaces,
            "study": {
                "name": type(source).__name__,
                "version": study["source"].get("version"),
                "query": study["source"].get("query"),
                "public": type(source).__module__.split(".")[0] in _PUBLIC_PACKAGES,
            },
            "trigger_event_type": triggers,
            "split_steps": _split_steps(study),
            "stimulus_columns": list(stimuli.columns[:-2]),
            "counts": _counts(tables),
            "files": {
                name: {"sha256": _sha256(text), "rows": len(tables[name])}
                for name, text in texts.items()
            },
        }
        groups.append((group, texts))
    files: dict[Path, str] = {}
    for group, texts in groups:
        folder = item.folder
        if len(groups) > 1:
            folder /= f"space-{group['spaces'][0]}"
        group["folder"] = folder.as_posix()
        files.update({folder / name: text for name, text in texts.items()})
    return {**item.record(), "groups": [group for group, _ in groups]}, files


def code_info() -> dict[str, tp.Any]:
    """The code that computes the bundle: commit and package versions."""
    root = Path(__file__).resolve().parents[3]

    def git(*args: str) -> str:
        command = ["git", "-C", str(root), *args]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()

    versions: dict[str, str | None] = {}
    for package in _VERSIONED:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "commit": git("rev-parse", "HEAD") or None,
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "packages": versions,
    }


def _clear(folder: Path) -> None:
    """Remove the membership files of an earlier export of an item."""
    for path in [*folder.glob("*.csv*"), *folder.glob("space-*/*.csv*")]:
        path.unlink()


def export_splits(
    bundle: Path,
    device: str,
    *,
    tasks: list[str] | None = None,
    shard: tuple[int, int] = (0, 1),
    workers: int = 1,
    force: bool = False,
) -> list[dict[str, tp.Any]]:
    """Write the membership files and ``item.json`` of *device*'s items (one *shard* of
    them), skipping those already exported at this commit unless *force*."""
    commit = code_info()["commit"]
    items = [i for i in released_items(device) if tasks is None or i.task in tasks]
    records = []
    for item in items[shard[0] :: shard[1]]:
        path = bundle / item.folder / "item.json"
        if not force and path.exists():
            done = json.loads(path.read_text("utf8"))
            if done.get("status") == "ok" and done.get("commit") == commit:
                continue
        start = time.perf_counter()
        try:
            record, files = item_splits(item, workers)
            record["status"] = "ok"
        except Exception as error:  # one failed item must not stop the export
            LOGGER.exception("Failed: %s", item)
            message = f"{type(error).__name__}: {error}"
            record, files = {**item.record(), "status": "failed", "error": message}, {}
        record["commit"] = commit
        record["seconds"] = round(time.perf_counter() - start, 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        _clear(path.parent)
        for file, text in files.items():
            (bundle / file).parent.mkdir(parents=True, exist_ok=True)
            _write(bundle / file, text)
        path.write_text(json.dumps(record, indent=1) + "\n", "utf8")
        print(
            f"{record['status']:6} {item.device}/{item.task}/{item.dataset}", flush=True
        )
        records.append(record)
    return records


def check(
    bundle: Path, device: str, task: str, dataset: str | None, workers: int
) -> bool:
    """Recompute the membership of *task* (on *dataset*, else every dataset of the
    bundle) and compare it with *bundle*; True if every file matches."""
    items = [
        i
        for i in released_items(device)
        if i.task == task and dataset in (None, i.dataset, i.stem)
    ]
    if not items:
        raise ValueError(f"No released item {device}/{task} on dataset {dataset!r}")
    matches = True
    for item in items:
        _, files = item_splits(item, workers)
        shipped = {
            p.relative_to(bundle)
            for p in (bundle / item.folder).glob("**/*.csv*")
            if p.is_file()
        }
        for path in sorted(set(files) | shipped):
            if path not in files or path not in shipped:
                where = "the bundle" if path in shipped else "this install"
                print(f"ONLY IN {where}: {path}")
                matches = False
                continue
            theirs = _read(bundle / path)
            if theirs == files[path]:
                print(f"OK: {path}")
                continue
            matches = False
            ours, bundled = set(files[path].splitlines()), set(theirs.splitlines())
            print(
                f"DIFFERS: {path}: {len(ours - bundled)} rows here only, "
                f"{len(bundled - ours)} in the bundle only"
            )
            for line in sorted(ours - bundled)[:5]:
                print(f"  here:   {line}")
            for line in sorted(bundled - ours)[:5]:
                print(f"  bundle: {line}")
    return matches


# ---------------------------------------------------------------------------
# Reference results and floors
# ---------------------------------------------------------------------------


def _read_collect(folder: Path | None, suite: str) -> dict[str, pd.DataFrame]:
    """``{preset: results}`` of a collect's ``<preset>/<suite>_results_long.csv``."""
    if folder is None:
        return {}
    paths = sorted(folder.glob(f"*/{suite}_results_long.csv"))
    if not paths:
        raise FileNotFoundError(f"No */{suite}_results_long.csv under {folder}")
    return {path.parent.name: pd.read_csv(path) for path in paths}


def _keep(df: pd.DataFrame, keys: set[str]) -> pd.DataFrame:
    return df[normalized_summary._item_key(df).isin(keys)]


def _suite_frames(
    device: str, core: dict[str, pd.DataFrame], full: dict[str, pd.DataFrame]
) -> dict[str, dict[str, pd.DataFrame]]:
    """``{suite: {preset: results}}`` on the released items of each suite. A Lite item
    takes its NeuralBench results if the core/ collect has it, else its Extended ones."""
    items = [i for i in released_items(device) if i.fold_of is None]
    keys = {suite: {i.key for i in items if suite in i.suites} for suite in SUITES}
    frames = {"core": {p: _keep(df, keys["core"]) for p, df in core.items()}}
    if device in registry.FULL_SUITE_DEVICES:
        frames["full"] = {p: _keep(df, keys["full"]) for p, df in full.items()}
    frames["lite"] = {}
    for preset in sorted(set(core) | set(full)) if keys["lite"] else []:
        parts, left = [], keys["lite"]
        for source in (core, full):
            if preset in source:
                parts.append(_keep(source[preset], left))
                left = left - set(normalized_summary._item_key(parts[-1]))
        frames["lite"][preset] = pd.concat(parts, ignore_index=True).sort_values(
            ["category", "task_name", "model_name", "seed"], kind="stable"
        )
    for suite in ("core", "full") if device in registry.FULL_SUITE_DEVICES else ("core",):
        for preset, df in (core if suite == "core" else full).items():
            unreleased = set(normalized_summary._item_key(df)) - keys[suite]
            if unreleased:
                print(f"{device} {suite}/{preset}: left out {sorted(unreleased)}")
    kept = {s: {p: df for p, df in f.items() if not df.empty} for s, f in frames.items()}
    return {suite: by_preset for suite, by_preset in kept.items() if by_preset}


def export_results(
    bundle: Path, device: str, core_dir: Path, full_dir: Path | None = None
) -> dict[str, tp.Any]:
    """Write ``results/<device>/<suite>/<preset>.csv`` and ``floors.json`` per suite
    from a collect's NeuralBench and Extended results, and return their summary (also written to
    ``results/<device>/results.json``)."""
    core = _read_collect(core_dir, "core")
    full = _read_collect(full_dir, "full")
    items = [i for i in released_items(device) if i.fold_of is None]
    summary: dict[str, tp.Any] = {}
    for suite, by_preset in _suite_frames(device, core, full).items():
        folder = bundle / "results" / device / suite
        folder.mkdir(parents=True, exist_ok=True)
        floors: dict[str, tuple[float, float]] = {}
        differ: set[str] = set()
        present: set[str] = set()
        with_dummy: set[str] = set()
        for preset, df in sorted(by_preset.items()):
            df.to_csv(folder / f"{preset}.csv", index=False)
            for key, bounds in normalized_summary.compute_item_bounds(df).items():
                if not math.isclose(floors.setdefault(key, bounds)[0], bounds[0]):
                    differ.add(key)
            present |= set(normalized_summary._item_key(df))
            with_dummy |= set(
                normalized_summary._item_key(df[df["model_name"] == "Dummy"])
            )
        floors = dict(sorted(floors.items()))
        (folder / "floors.json").write_text(json.dumps(floors, indent=1) + "\n", "utf8")
        released = {i.key for i in items if suite in i.suites}
        summary[suite] = {
            "presets": {
                preset: {"rows": len(df), "models": int(df["model_name"].nunique())}
                for preset, df in sorted(by_preset.items())
            },
            "items": len(released),
            "items_with_results": len(present),
            "missing": sorted(released - present),
            "without_floor": sorted(present - set(floors)),
            "chance_floor": sorted(set(floors) - with_dummy),
            "floor_differs_across_presets": sorted(differ),
        }
    path = bundle / "results" / device / "results.json"
    path.write_text(json.dumps(summary, indent=1) + "\n", "utf8")
    return summary


# ---------------------------------------------------------------------------
# Manifest and CLI
# ---------------------------------------------------------------------------


def write_manifest(bundle: Path) -> dict[str, tp.Any]:
    """Gather every ``item.json`` and ``results.json`` of *bundle* into
    ``manifest.json``."""
    items = [
        json.loads(path.read_text("utf8"))
        for path in sorted((bundle / "splits").glob("*/*/*/item.json"))
    ]
    results = {
        path.parent.name: json.loads(path.read_text("utf8"))
        for path in sorted((bundle / "results").glob("*/results.json"))
    }
    manifest = {
        "code": code_info(),
        "item_commits": sorted({str(item.get("commit")) for item in items}),
        "items": items,
        "results": results,
    }
    text = json.dumps(manifest, indent=1) + "\n"
    (bundle / "manifest.json").write_text(text, "utf8")
    return manifest


def _cpus() -> int:
    """CPUs this process may use: its allocation, not the whole node."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def main(argv: tp.Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    splits = commands.add_parser("splits", help="split membership of released items")
    splits.add_argument("bundle", type=Path)
    splits.add_argument("device", choices=registry.ALL_DEVICES)
    splits.add_argument("--task", nargs="+", help="these tasks only")
    splits.add_argument("--shard", default="0/1", help="i/n: every n-th item from i")
    splits.add_argument("--workers", type=int, default=_cpus())
    splits.add_argument("--force", action="store_true", help="recompute exported items")
    results = commands.add_parser("results", help="reference results and floors")
    results.add_argument("bundle", type=Path)
    results.add_argument("device", choices=registry.ALL_DEVICES)
    results.add_argument("--core", type=Path, required=True, help="core/ of a collect")
    results.add_argument("--full", type=Path, help="full/ of a collect (Lite, Extended)")
    manifest = commands.add_parser("manifest", help="gather the bundle's records")
    manifest.add_argument("bundle", type=Path)
    checks = commands.add_parser("check", help="compare items with a bundle")
    checks.add_argument("bundle", type=Path)
    checks.add_argument("device", choices=registry.ALL_DEVICES)
    checks.add_argument("task")
    checks.add_argument("--dataset", help="study name or file stem (default: all)")
    checks.add_argument("--workers", type=int, default=_cpus())
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    config_manager._ensure_initialized()
    if args.command == "splits":
        index, count = (int(n) for n in args.shard.split("/"))
        records = export_splits(
            args.bundle,
            args.device,
            tasks=args.task,
            shard=(index, count),
            workers=args.workers,
            force=args.force,
        )
        failed = [r for r in records if r["status"] != "ok"]
        print(f"{len(records)} items exported, {len(failed)} failed")
        for record in failed:
            print(f"  {record['task']}/{record['dataset']}: {record['error']}")
    elif args.command == "results":
        summary = export_results(args.bundle, args.device, args.core, args.full)
        print(json.dumps(summary, indent=1))
    elif args.command == "manifest":
        content = write_manifest(args.bundle)
        status = pd.Series([item["status"] for item in content["items"]]).value_counts()
        print(f"{len(content['items'])} items: {status.to_dict()}")
    elif not check(args.bundle, args.device, args.task, args.dataset, args.workers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
