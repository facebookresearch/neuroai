# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Group the per-report records into timestamped snapshots, newest first.

Every ``neuralreport validate`` run writes a *snapshot*: the report HTML plus
the record beside it, both named with the UTC instant of the run, so a rerun
never overwrites the one before it::

    <slug>/<slug>[_<task>][_<tier>]_20261027T130600Z_validation.html
    <slug>/<slug>[_<task>][_<tier>]_20261027T130600Z_validation.summary.json

The stem without that stamp is the snapshot **key**: every run of the same
study / task / tier shares it, and the newest stamp for a key is that key's
*latest* snapshot.

Nothing keeps a list of snapshots -- each record describes only its own run,
and the set on disk is whatever files are there, grouped by key here.  The
landing page describes only the latest snapshot of each key
(:func:`split_snapshots`). Export and tree-shaking also retain exact source
snapshots reachable from live presentations without promoting them into the
index. Unreferenced superseded snapshots stay on disk as history until
``neuralreport treeshake`` quarantines them.

The ownership record is the one field that spans snapshots: each run merges the
previous snapshot's ``cache_deps.owned`` into its own
(:func:`neuralreport.cache_graph.merge_owned`, fed by :func:`latest_record`) and
:func:`neuralreport.cache_graph.read_owned_branches` reads every record, so
retiring an old snapshot never drops a claim on a computed cache entry.
"""

import dataclasses
import logging
import os
import re
import typing as tp
from datetime import UTC, datetime
from pathlib import Path

from . import _utils

logger = logging.getLogger(__name__)

#: Every report/record stem ends with this; the snapshot stamp sits before it.
REPORT_SUFFIX = "_validation"

#: ``strftime`` form of the UTC stamp in a snapshot's filename.
#:
#: Second resolution, so two runs of the *same* key starting within one second
#: write the same pair of filenames and the later one wins -- no worse than the
#: single-file layout this replaced, and the record lock still orders the
#: record write.  Reruns are manual or batch-sequential and take far longer
#: than a second; a dispatcher that fans the same study/task/tier out in
#: parallel has to serialize per key to keep both runs' reports.
STAMP_FORMAT = "%Y%m%dT%H%M%SZ"

# The stamp as it appears at the tail of a stem: ``..._20261027T130600Z``.
_STAMP_RE = re.compile(r"_(\d{8}T\d{6}Z)$")


def format_stamp(moment: datetime) -> str:
    """The filename stamp for *moment*, in UTC at second resolution.

    Takes the ``datetime`` the run also derives its record's ``generated_at``
    from, so a snapshot's filename and the "Generated on" line in its report
    can never disagree.
    """
    return moment.astimezone(UTC).strftime(STAMP_FORMAT)


def parse_report_stem(stem: str) -> tuple[str, str]:
    """Split a report stem into its snapshot key and stamp.

    ``"bom2025large_light_20261027T130600Z_validation"`` ->
    ``("bom2025large_light", "20261027T130600Z")``.  A stem carrying no stamp
    yields an empty one, which orders before every real stamp, so a stamped
    snapshot always supersedes an unstamped report of the same key.
    """
    key = stem.removesuffix(REPORT_SUFFIX)
    match = _STAMP_RE.search(key)
    if match is None:
        return key, ""
    return key[: match.start()], match.group(1)


def record_stem(record_path: str | Path) -> str:
    """The report stem of a record file (``<stem>.summary.json`` -> ``<stem>``)."""
    name = Path(record_path).name
    return name.removesuffix(_utils.RECORD_SUFFIX)


def report_filename(key: str, stamp: str) -> str:
    """The report HTML filename of the *key* snapshot taken at *stamp*."""
    parts = [key, stamp] if stamp else [key]
    return "_".join(parts) + f"{REPORT_SUFFIX}.html"


def latest_record(directory: str | Path, key: str) -> Path | None:
    """The newest existing record for snapshot *key* in *directory*.

    What a new snapshot carries its predecessor's fields forward from (the
    ownership record, and on a cache-hit re-render the measured timings and
    on-disk sizes): the run's own record does not exist yet, so the previous
    one has to be found by key rather than read from the same path.  ``None``
    when the key has never been run here.
    """
    folder = Path(directory).expanduser()
    found: list[tuple[str, str, Path]] = []
    try:
        candidates = list(folder.glob(_utils.RECORD_GLOB))
    except OSError:
        return None
    for path in candidates:
        found_key, stamp = parse_report_stem(record_stem(path))
        if found_key == key:
            found.append((stamp, path.name, path))
    if not found:
        return None
    return max(found)[2]


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """One report snapshot: its record, and the report HTML it describes."""

    key: str
    stamp: str
    record_path: Path
    #: The whole record, for readers of fields outside its ``index`` block
    #: (``cache_deps.cache_root``, ``generated_at``, ``timings``).
    record: dict[str, tp.Any]
    #: Its index view (see :func:`neuralreport._utils.record_index`).
    index: dict[str, tp.Any]
    #: The recorded output-dir-relative path of the report HTML.
    report: str
    #: That path resolved under the output dir.  Always an existing file: a
    #: snapshot is a live report, so :func:`split_snapshots` drops a record
    #: whose HTML is missing or escapes the root rather than yield one here.
    report_path: Path

    @property
    def generated_at(self) -> str | None:
        """When the run that wrote this snapshot rendered its report (ISO UTC)."""
        value = self.record.get("generated_at")
        return value if isinstance(value, str) and value else None


#: ``(latest, superseded)`` as returned by :func:`split_snapshots`.
SnapshotSelection = tuple[list["Snapshot"], list["Snapshot"]]


def split_snapshots(
    output_dir: str | Path,
    exclude: str | Path | tp.Iterable[str | Path] | None = None,
    *,
    strict_records: bool = False,
) -> tuple[list[Snapshot], list[Snapshot]]:
    """Partition the records under *output_dir* into latest and superseded.

    Reads every per-report record (:func:`neuralreport._utils.iter_report_records`,
    which *exclude* keeps out of the colocated cache), groups them by snapshot
    key and returns ``(latest, superseded)``: one newest snapshot per key, and
    every older one.  Both lists are ordered by key, the superseded ones oldest
    first within a key.

    A record whose report HTML is gone, or whose recorded path escapes
    *output_dir*, is dropped from both, so deleting the newest HTML by hand
    promotes the snapshot before it back to latest rather than leaving the key
    with no live report.  Records with no ``index`` block are skipped, as every
    reader of them already does.
    """
    return _split(
        output_dir, _utils.iter_report_records(output_dir, exclude, strict=strict_records)
    )


def source_snapshot_closure(
    output_dir: str | Path,
    snapshots: tp.Iterable[Snapshot],
    available: tp.Iterable[Snapshot] | tp.Mapping[Path, Snapshot],
) -> tuple[list[Snapshot], set[Path]]:
    """Include exact presentation sources without changing latest selection.

    Return the selection plus its recursively reachable sources, and the record
    paths required to preserve their provenance. Resolve references relative to
    each presentation's HTML, then apply the output-root containment guard.
    Only already-discovered snapshots are accepted; references never cause new
    file reads. Invalid or missing sources block export/quarantine rather than
    silently breaking a live report. Repeated references and cycles are visited
    once per report path.
    """
    output_dir = Path(output_dir).expanduser()
    snapshots = list(snapshots)
    by_report = (
        available
        if isinstance(available, tp.Mapping)
        else {s.report_path: s for s in available}
    )
    included = {s.report_path for s in snapshots}
    records: set[Path] = set()
    for snapshot in snapshots:
        if "sources" not in snapshot.record:
            continue
        sources = snapshot.record["sources"]
        if not isinstance(sources, list):
            raise ValueError(
                f"Malformed sources in {snapshot.record_path}: expected a list"
            )
        if sources:
            records.add(snapshot.record_path)
        for source in sources:
            reference = source.get("report") if isinstance(source, dict) else None
            if (
                not isinstance(reference, str)
                or not reference
                or Path(reference).is_absolute()
            ):
                raise ValueError(
                    f"Invalid required source report {reference!r} in {snapshot.record_path}"
                )
            # Sibling study paths can contain '..'; normalize before applying
            # the output-root guard, not a stricter presentation-directory guard.
            relative = os.path.normpath(Path(snapshot.report).parent / reference)
            try:
                source_path = _utils.contained_path(output_dir, relative)
            except (OSError, RuntimeError, ValueError):
                source_path = None
            if source_path is None:
                raise ValueError(
                    f"Required source report {reference!r} in {snapshot.record_path} "
                    "escapes the output directory or is malformed"
                )
            dependency = by_report.get(source_path)
            if (
                dependency is None
                or dependency.record_path.resolve() != _utils.record_path_for(source_path)
            ):
                raise ValueError(
                    f"Required source report/record {reference!r} in {snapshot.record_path} "
                    "is missing or invalid"
                )
            records.add(dependency.record_path)
            if source_path not in included:
                included.add(source_path)
                snapshots.append(dependency)
    return snapshots, records


def presentation_companion_path(
    output_dir: str | Path,
    snapshot: Snapshot,
    field: tp.Literal["presentation_assets", "single_file_report"],
) -> Path | None:
    """Validate a recorded presentation companion without outside-tree probes."""
    if field not in snapshot.record and (
        field != "presentation_assets" or not snapshot.record.get("render_only")
    ):
        return None
    value = snapshot.record.get(field)
    error = (
        f"Invalid required {field.replace('_', ' ')} {value!r} in {snapshot.record_path}: "
        "expected an output-relative path without symlinks or escapes"
    )
    if not isinstance(value, str):
        raise ValueError(error)
    root = Path(output_dir).expanduser().resolve()
    try:
        target = _utils.contained_path(root, value)
    except (OSError, RuntimeError, ValueError):
        target = None
    if target is None or target != root / value:
        raise ValueError(error)
    if field == "single_file_report" and target != snapshot.report_path.with_name(
        snapshot.report_path.stem + ".single.html"
    ):
        raise ValueError(f"{error}; single file reports must be the exact native sibling")
    return target


def latest_study_snapshots(output_dir: str | Path, slug: str) -> list[Snapshot]:
    """The latest snapshot of each key in one study's ``<slug>/`` folder.

    What :func:`split_snapshots` returns for *slug*, read without walking every
    other study -- for a caller that has just run one study and only wants its
    own reports.  Report paths still resolve against *output_dir*, which is
    what the records record them relative to.
    """
    if not slug or slug.startswith(".") or Path(slug).name != slug:
        return []
    output_dir = Path(output_dir).expanduser()
    folder = output_dir / slug
    if folder.is_symlink():
        return []
    try:
        paths = sorted(folder.glob(_utils.RECORD_GLOB))
    except OSError:
        return []
    items = ((p, _utils.read_report_record(output_dir, p)) for p in paths)
    return _split(output_dir, ((p, r) for p, r in items if r is not None))[0]


def _split(
    output_dir: str | Path, records: tp.Iterable[tuple[Path, dict[str, tp.Any]]]
) -> tuple[list[Snapshot], list[Snapshot]]:
    """Group *records* by snapshot key into ``(latest, superseded)``."""
    groups: dict[str, list[Snapshot]] = {}
    for record_path, record in records:
        index = _utils.record_index(record)
        if index is None:
            continue  # no index fields (e.g. a record whose assembly failed)
        report = index.get("report")
        if not isinstance(report, str) or not report:
            continue
        report_path = _utils.contained_path(output_dir, report)
        if report_path is None:
            # Not servable from this root, so not a report of this study: one
            # of these must never take the latest slot from a valid snapshot,
            # which would both hide that report and retire it as superseded.
            logger.warning(
                "Report path %r in %s escapes %s; ignoring the snapshot",
                report,
                record_path,
                output_dir,
            )
            continue
        if not report_path.is_file():
            continue  # stale: the report was deleted or moved
        key, stamp = parse_report_stem(record_stem(record_path))
        groups.setdefault(key, []).append(
            Snapshot(
                key=key,
                stamp=stamp,
                record_path=record_path,
                record=record,
                index=index,
                report=report,
                report_path=report_path,
            )
        )

    latest: list[Snapshot] = []
    superseded: list[Snapshot] = []
    for key in sorted(groups):
        # The record name breaks a tie so two snapshots stamped the same second
        # (a rerun inside one second, or an unstamped pair) still order stably.
        ordered = sorted(groups[key], key=lambda s: (s.stamp, s.record_path.name))
        latest.append(ordered[-1])
        superseded.extend(ordered[:-1])
    return latest, superseded


def latest_snapshots(
    output_dir: str | Path, exclude: str | Path | tp.Iterable[str | Path] | None = None
) -> list[Snapshot]:
    """The latest snapshot of every key under *output_dir* (see
    :func:`split_snapshots`)."""
    return split_snapshots(output_dir, exclude)[0]
