# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Discover fMRI derivative trees in a study folder and turn them into events.

A *derivative tree* is the output of one preprocessing run (fMRIPrep, DeepPrep,
...): a folder of ``sub-<label>`` folders holding preprocessed BOLD files. Trees
are looked for below ``<study>/download`` and ``<study>/derivatives`` only, and
none is excluded by name.

:class:`~neuralset.events.study.Study` calls :func:`augment_events` on every
timeline: each raw BOLD ``Fmri`` event is copied once per derivative file of its
run, tagged with ``space``, ``preproc``, ``spec`` and ``derivatives_folder``.
Studies that only ship preprocessed data declare their runs instead
(``Study._fmri_run``, see :func:`add_run_events`).
When several trees provide a space, all are kept; select one with a
``QueryEvents`` step after the study, e.g.
``type != 'Fmri' or derivatives_folder == 'derivatives/fmriprep'``, which keeps
every non-``Fmri`` event and only the ``Fmri`` events of that tree.

Trees and their run folders are cached for the lifetime of the process. Set
this module's logger to ``DEBUG`` to trace discovery and matching.
"""

import dataclasses
import functools
import json
import logging
import os
import re
import typing as tp
from pathlib import Path

import pandas as pd

if tp.TYPE_CHECKING:
    from neuralset.events import etypes

logger = logging.getLogger(__name__)

SCAN_ROOTS = ("download", "derivatives")
_MAX_DEPTH = 4  # folders below a scan root
_MAX_RUN_DEPTH = 4  # below a subject folder (DeepPrep: BOLD/sub-*/ses-*/func)
_SUBJECT_DIR = re.compile(r"sub-[A-Za-z0-9]+")
_EXTENSIONS = (".dtseries.nii", ".func.gii", ".nii.gz", ".nii")
# file name entities preprocessing adds to those of the raw run
_ADDED_ENTITIES = frozenset(
    {"space", "res", "den", "desc", "hemi", "extension", "suffix"}
)
# fields describing a file, not copied from a raw BOLD event to its derivatives
_FILE_FIELDS = frozenset(
    {
        "type",
        "filepath",
        "space",
        "preproc",
        "spec",
        "mask_filepath",
        "derivatives_folder",
    }
)


@dataclasses.dataclass(frozen=True)
class FmriDerivative:
    """One derivative tree of a study.

    Parameters
    ----------
    root
        Study root; ``folder`` and the emitted ``derivatives_folder`` are relative to it.
    folder
        Tree folder, relative to ``root``.
    preproc
        Pipeline name emitted as the event ``preproc``.
    func_dir
        Template of a run's BOLD folder relative to ``folder``, with entity fields
        (e.g. ``"sub-{subject}/ses-{session}/func"``).
    """

    root: str
    folder: str
    preproc: str
    func_dir: str

    def outputs_of(
        self,
        raws: tp.Sequence[dict[str, str]],
        common: dict[str, tp.Any],
        partial: bool = False,
    ) -> list[dict]:
        """Event dicts of the files derived from a run (see :func:`augment_events`).

        With ``partial``, entities absent from ``raws`` match any value
        (see :func:`add_run_events`).
        """
        events = []
        for groups, func_dir in _run_folders(self):
            if any(
                (key in raws[0] or not partial) and not _same(raws[0].get(key), value)
                for key, value in groups.items()
            ):
                continue
            names = set(os.listdir(func_dir))
            for name in sorted(names):
                entities = _product_entities(name, names)
                if entities is None or not any(
                    _derived_from({**groups, **entities}, raw, partial) for raw in raws
                ):
                    continue
                fp = func_dir / name
                if _available(fp) and _available(
                    fp.with_name(name.replace("hemi-L", "hemi-R"))
                ):
                    events.append(self._event(fp, entities, common))
                else:
                    logger.debug("%s: skipped, missing or not fetched", fp)
        return events

    def _event(
        self, fp: Path, entities: dict[str, str], common: dict[str, tp.Any]
    ) -> dict[str, tp.Any]:
        spec = {k: entities[k] for k in ("res", "den", "desc") if k in entities}
        if spec.get("desc") == "preproc":
            del spec["desc"]
        event = {
            **common,
            "type": "Fmri",
            "filepath": str(fp),
            "space": entities["space"],
            "preproc": self.preproc,
            "derivatives_folder": self.folder,
        }
        if spec:
            event["spec"] = spec
        mask = fp.with_name(fp.name.replace("_desc-preproc_bold", "_desc-brain_mask"))
        if fp.name.endswith("_desc-preproc_bold.nii.gz") and _available(mask):
            event["mask_filepath"] = str(mask)
        return event


@functools.cache
def find_derivatives(study_root: str | Path) -> tuple[FmriDerivative, ...]:
    """Derivative trees below ``<study_root>/download`` and ``<study_root>/derivatives``.

    A folder is a tree when one of its ``sub-<label>`` folders holds a
    preprocessed BOLD file; its run-folder layout is learned from that file.
    """
    root = Path(study_root)
    stack = [(root / name, 0) for name in reversed(SCAN_ROOTS)]
    trees = []
    while stack:
        folder, depth = stack.pop()
        rel = folder.relative_to(root).as_posix()
        children = _subfolders(folder)
        subjects = [child for child in children if _SUBJECT_DIR.fullmatch(child.name)]
        if subjects and _is_raw_bids(folder):
            logger.debug("%s: raw BIDS (dataset_description.json), not a tree", rel)
        elif subjects:
            func_dir = _learn_func_dir(folder, subjects)
            if func_dir is None:
                logger.debug("%s: not a tree, no preprocessed BOLD in sub-*", rel)
            else:
                preproc = _pipeline_name(folder, rel)
                trees.append(FmriDerivative(str(root), rel, preproc, func_dir))
                logger.debug("%s: tree (preproc=%s, layout=%s)", rel, preproc, func_dir)
        if depth < _MAX_DEPTH:
            stack.extend(
                (child, depth + 1)
                for child in reversed(children)
                if child not in subjects
            )
    return tuple(sorted(trees, key=lambda tree: tree.folder))


def has_raw_bold(events: pd.DataFrame) -> bool:
    """Whether ``events`` holds a raw BOLD ``Fmri`` event (see :func:`augment_events`)."""
    if "type" not in events.columns or "filepath" not in events.columns:
        return False
    return any(_is_raw_bold(fp) for fp in events.loc[events.type == "Fmri", "filepath"])


def augment_events(
    events: pd.DataFrame, derivatives: tp.Iterable[FmriDerivative]
) -> pd.DataFrame:
    """Append the derivatives of each raw BOLD ``Fmri`` event in ``events``.

    A raw BOLD event points to a ``*_bold.nii[.gz]`` file without a ``space``
    entity. Its derivatives carry the same entities, read from the filename,
    plus only those preprocessing adds (``space``, ``res``, ``den``, ``desc``,
    ``hemi``), as fMRIPrep and DeepPrep name them:

    - ``echo`` is ignored: a multi-echo run matches the combined output only;
    - a ``part-mag`` run also matches outputs without ``part``, and a
      ``part-phase`` run gets none.

    Each match is a copy of the raw event (``start``, ``frequency``, ``split``,
    ...) with its own file fields. Missing or unfetched (datalad / git-annex)
    files are skipped, and a missing ``duration`` is read from the raw BOLD
    header (given ``frequency``) so surface and CIFTI files are not loaded to
    infer it. Events that already include a derivative are returned unchanged:
    the study selects its own.
    """
    if not has_raw_bold(events):
        return events
    runs = []
    for _, row in events.loc[events.type == "Fmri"].iterrows():
        raws = _raw_run_entities(row.filepath) if _is_raw_bold(row.filepath) else []
        if not raws:
            continue
        common = {
            str(key): value
            for key, value in row.items()
            if key not in _FILE_FIELDS and not _missing(value)
        }
        if "duration" not in common and "frequency" in common:
            volumes = _n_volumes(row.filepath)
            if volumes is not None:
                common["duration"] = volumes / common["frequency"]
        runs.append((Path(row.filepath).name, raws, common))
    return _append_outputs(events, tuple(derivatives), runs)


def add_run_events(
    events: pd.DataFrame,
    derivatives: tp.Iterable[FmriDerivative],
    run: tp.Mapping[str, tp.Any],
) -> pd.DataFrame:
    """Append the derivatives of a run declared without a raw BOLD file.

    For studies that only ship preprocessed data. ``run["entities"]`` are BIDS
    entities as written in the derivative file names (e.g.
    ``{"subject": "01", "task": "s01e02a"}``); entities not given match any
    value, so give enough to single out the run. The other keys are copied to
    every event (``start``, ``frequency``, ...), and ``duration`` is read from
    the header of one of the run's volume files when missing.
    """
    entities = {key: str(value) for key, value in run["entities"].items()}
    common = {key: value for key, value in run.items() if key != "entities"}
    label = "_".join(f"{key}-{value}" for key, value in entities.items())
    runs = [(label, [entities], common)]
    return _append_outputs(events, tuple(derivatives), runs, partial=True)


def _append_outputs(
    events: pd.DataFrame,
    derivatives: tuple[FmriDerivative, ...],
    runs: list[tuple[str, list[dict[str, str]], dict[str, tp.Any]]],
    partial: bool = False,
) -> pd.DataFrame:
    """Append the derivative events of ``runs`` (label, accepted entities, common fields)."""
    if not derivatives:
        return events  # no derivative tree in the study
    if {"type", "filepath"} <= set(events.columns) and any(
        _is_derivative(fp) for fp in events.loc[events.type == "Fmri", "filepath"]
    ):
        return events  # the study selects its derivatives itself
    additions = []
    for label, raws, common in runs:
        outputs = []
        for derivative in derivatives:
            found = derivative.outputs_of(raws, common, partial)
            logger.debug(
                "%s: %d event(s) from %s %s",
                label,
                len(found),
                derivative.folder,
                sorted(event["space"] for event in found),
            )
            keys = [(event["space"], str(event.get("spec", ""))) for event in found]
            if len(set(keys)) < len(keys):
                logger.warning(
                    "%s matches several files per space in %s; give more entities.",
                    label,
                    derivative.folder,
                )
            outputs.extend(found)
        if "duration" not in common and "frequency" in common:
            volume = next(
                (
                    e["filepath"]
                    for e in outputs
                    if e["filepath"].endswith((".nii.gz", ".nii"))
                ),
                None,
            )
            volumes = None if volume is None else _n_volumes(volume)
            if volumes is not None:
                for event in outputs:
                    event["duration"] = volumes / common["frequency"]
        additions.extend(outputs)
    folders: dict[tuple[str, str], list[str]] = {}
    for event in additions:
        key = (event["space"], str(event.get("spec", "")))
        folders.setdefault(key, []).append(event["derivatives_folder"])
    for (space, spec), names in folders.items():
        if len(names) > 1:
            _warn_duplicate(derivatives[0].root, space, spec, tuple(names))
    if not additions:
        return events
    return pd.concat([events, pd.DataFrame(additions)], ignore_index=True)


def is_unfetched(fpath: str | Path) -> bool:
    """Whether ``fpath`` is a datalad / git-annex placeholder for unfetched content.

    Annex keeps a broken symlink into ``.git/annex/objects`` (locked) or a small
    pointer file starting with ``/annex/objects/`` (unlocked or adjusted clones).
    """
    path = Path(fpath)
    if path.is_symlink():
        return not path.resolve().exists()
    try:
        if path.stat().st_size > 256:
            return False
        with path.open("rb") as f:
            return f.read(256).startswith(b"/annex/objects/")
    except OSError:
        return False


def confounds_filepath(bold: str | Path) -> Path | None:
    """The confounds table of a preprocessed BOLD file: the run's entities and
    ``desc-confounds_timeseries.tsv``, in the same folder. ``None`` for a file not
    named like a BIDS BOLD.
    """
    bold = Path(bold)
    if _parse_entities(bold.name).get("suffix") != "bold":
        return None
    run = [
        token
        for token in bold.name.split("_")[:-1]
        # the run's table: no template cohort, one for all its echoes
        if token.partition("-")[0] not in _ADDED_ENTITIES | {"cohort", "echo"}
    ]
    return bold.with_name("_".join([*run, "desc-confounds_timeseries.tsv"]))


def motion_filepath(event: "etypes.Fmri") -> Path:
    """Head-motion parameters of the run of ``event``: the confounds table next to its
    BOLD file, else HCP's ``Movement_Regressors.txt``; for an event read by a study
    method, the file its study names (``Study._fmri_motion_filepath``).
    """
    event._resolve_special_loader()
    loader = event._special_loader
    if loader is not None:
        filepath = loader.method.__self__._fmri_motion_filepath(loader.timeline)
    else:
        bold = Path(str(event.filepath))
        filepath = confounds_filepath(bold) or bold.with_name("Movement_Regressors.txt")
    if filepath is None or not Path(filepath).exists():
        raise FileNotFoundError(f"No motion parameters for {event.filepath}: {filepath}")
    return Path(filepath)


@functools.cache
def _warn_duplicate(root: str, space: str, spec: str, folders: tuple[str, ...]) -> None:
    """Warn once per study and process."""
    logger.warning(
        "Space %s (spec=%s) is provided by %s; keep one with a QueryEvents step "
        "on 'derivatives_folder' after the study.",
        space,
        spec or "{}",
        list(folders),
    )


@functools.cache
def _run_folders(derivative: FmriDerivative) -> tuple[tuple[dict[str, str], Path], ...]:
    """Run folders of a tree, with the values of their template fields."""
    fields = re.findall(r"{(\w+)}", derivative.func_dir)
    pattern, regex = derivative.func_dir, re.escape(derivative.func_dir)
    for field in dict.fromkeys(fields):
        pattern = pattern.replace(f"{{{field}}}", "*")
        escaped = re.escape(f"{{{field}}}")
        regex = regex.replace(escaped, f"(?P<{field}>[^/]+)", 1).replace(
            escaped, f"(?P={field})"
        )
    tree = Path(derivative.root, derivative.folder)
    found = []
    for path in sorted(tree.glob(pattern)):
        match = re.fullmatch(regex, path.relative_to(tree).as_posix())
        if match is not None and path.is_dir():
            found.append((match.groupdict(), path))
    return tuple(found)


def _subfolders(folder: Path) -> list[Path]:
    """Visible subfolders of ``folder``, sorted; none when it can't be listed."""
    found = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if not entry.name.startswith(".") and entry.is_dir():
                        found.append(Path(entry.path))
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(found)


def _learn_func_dir(tree: Path, subjects: list[Path]) -> str | None:
    """Run-folder template of ``tree``, from the first preprocessed BOLD file found."""
    for subject_dir in subjects:
        for dirpath, dirnames, filenames in os.walk(subject_dir):
            depth = len(Path(dirpath).relative_to(subject_dir).parts)
            dirnames[:] = (
                sorted(d for d in dirnames if not d.startswith("."))
                if depth < _MAX_RUN_DEPTH
                else []
            )
            product = next(
                (name for name in sorted(filenames) if _product_entities(name, None)),
                None,
            )
            if product is None:
                continue
            entities = _parse_entities(product)
            placeholders = {
                f"sub-{entities.get('subject')}": "sub-{subject}",
                f"ses-{entities.get('session')}": "ses-{session}",
            }
            parts = Path(dirpath).relative_to(tree).parts
            return "/".join(placeholders.get(part, part) for part in parts)
    return None


def _product_entities(
    name: str, siblings: tp.Container[str] | None
) -> dict[str, str] | None:
    """Entities of a preprocessed BOLD time series, else ``None``.

    Volumes must be ``desc-preproc`` (or have no ``desc``); surfaces are counted
    by their left hemisphere, when the right one is in ``siblings`` (if given).
    """
    if "_space-" not in name or not name.endswith(_EXTENSIONS):
        return None
    entities = _parse_entities(name)
    if entities.get("suffix") != "bold":
        return None
    if entities["extension"] == ".func.gii":
        partner = name.replace("hemi-L", "hemi-R")
        if entities.get("hemi") != "L" or (
            siblings is not None and partner not in siblings
        ):
            return None
    elif (
        entities["extension"] != ".dtseries.nii"
        and entities.get("desc", "preproc") != "preproc"
    ):
        return None
    return entities


def _parse_entities(name: str) -> dict[str, str]:
    """``key-value`` entities, suffix and extension of a filename (``sub``/``ses`` spelled out)."""
    extension = next((ext for ext in _EXTENSIONS if name.endswith(ext)), "")
    tokens = name[: len(name) - len(extension)].split("_")
    entities = {"extension": extension}
    for token in tokens:
        key, sep, value = token.partition("-")
        if sep:
            entities[{"sub": "subject", "ses": "session"}.get(key, key)] = value
    if "-" not in tokens[-1]:
        entities["suffix"] = tokens[-1]
    return entities


def _raw_run_entities(filepath: str) -> list[dict[str, str]]:
    """Entity sets a derivative of raw BOLD ``filepath`` may carry (see :func:`augment_events`)."""
    entities = _parse_entities(Path(filepath).name)
    run = {k: v for k, v in entities.items() if k not in ("extension", "suffix", "echo")}
    if run.get("part") == "phase":
        return []
    if run.get("part") == "mag":
        return [run, {k: v for k, v in run.items() if k != "part"}]
    return [run]


def _derived_from(product: dict[str, str], raw: dict[str, str], partial: bool) -> bool:
    run = {k: v for k, v in product.items() if k not in _ADDED_ENTITIES}
    if not partial and run.keys() != raw.keys():
        return False
    return all(_same(run.get(key), value) for key, value in raw.items())


def _same(value: str | None, expected: str) -> bool:
    """Equal entity values; numbers compare by value (``run-1`` is ``run-01``)."""
    if value is None:
        return False
    return value == expected or (
        value.isdigit() and expected.isdigit() and int(value) == int(expected)
    )


def _is_raw_bold(filepath: tp.Any) -> bool:
    if _missing(filepath):
        return False
    entities = _parse_entities(Path(str(filepath)).name)
    return (
        entities["extension"] in (".nii.gz", ".nii")
        and entities.get("suffix") == "bold"
        and "space" not in entities
    )


def _is_derivative(filepath: tp.Any) -> bool:
    return not _missing(filepath) and "space" in _parse_entities(Path(str(filepath)).name)


def _available(fpath: Path) -> bool:
    return fpath.exists() and not is_unfetched(fpath)


def _n_volumes(filepath: str) -> int | None:
    """Number of volumes in a NIfTI header, or None when it can't be read."""
    import nibabel  # heavy; only needed once a raw BOLD event is found

    try:
        return int(nibabel.load(filepath).shape[-1])  # type: ignore[attr-defined]
    except (OSError, nibabel.filebasedimages.ImageFileError):
        return None


def _is_raw_bids(folder: Path) -> bool:
    """Whether ``folder``'s ``dataset_description.json`` says raw BIDS (no preprocessed BOLD).

    Only saves walking every raw subject; BIDS defaults ``DatasetType`` to raw.
    """
    try:
        meta = json.loads((folder / "dataset_description.json").read_text("utf8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and meta.get("DatasetType", "raw") != "derivative"


def _pipeline_name(folder: Path, rel: str) -> str:
    """``GeneratedBy`` name of the tree's description, else a pipeline named in ``rel``."""
    try:
        meta = json.loads((folder / "dataset_description.json").read_text("utf8"))
        name = meta["GeneratedBy"][0]["Name"]
        if isinstance(name, str) and name:
            return name.lower()
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        pass
    return next(
        (p for p in ("fmriprep", "deepprep") if p in rel.lower()), folder.name.lower()
    )


def _missing(value: tp.Any) -> bool:
    if isinstance(value, str):
        return value == ""
    return pd.api.types.is_scalar(value) and bool(pd.isna(value))
