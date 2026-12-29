# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import concurrent.futures
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import os
import tempfile
import typing as tp
from datetime import UTC, datetime
from pathlib import Path

from .. import _resource_roots
from .._snapshots import SnapshotSelection, format_stamp, split_snapshots
from .._utils import INDEX_MANIFEST_NAME, human_bytes, resolve_cache_dir
from .destinations import (
    Destination,
    LocalDestination,
    S3Destination,
    open_destination,
    register_destination,
    schemes,
)

__all__ = [
    "Destination",
    "LocalDestination",
    "PublishPlan",
    "PublishResult",
    "S3Destination",
    "STATE_NAME",
    "open_destination",
    "plan_publish",
    "publish",
    "register_destination",
    "schemes",
]

logger = logging.getLogger(__name__)

STATE_NAME = "publish-state.json"
STATE_FORMAT = "neuralreport-publish"
STATE_VERSION = 1
DESTINATION_ENV = "NEURALREPORT_PUBLISH_TO"
LAST_FILES = (INDEX_MANIFEST_NAME, "index.html")


@dataclasses.dataclass(frozen=True)
class PublishFile:
    """A destination key and its source: a local path or rendered bytes.

    ``sha256``/``size`` are planning-time values: what the diff expects to upload.
    """

    rel_path: str
    source: Path | bytes
    size: int
    sha256: str
    kind: str


@dataclasses.dataclass(frozen=True)
class StagedFile:
    """The private copy sent to a destination, with its actual byte digest."""

    rel_path: str
    path: Path
    size: int
    sha256: str


@dataclasses.dataclass
class PublishPlan:
    """What a publish would do (or did), computed without writing anything."""

    destination: str
    files: list[PublishFile]
    to_upload: list[PublishFile]
    #: Previously managed keys absent from this selection
    stale: list[str]
    #: rel -> {sha256, size} before this run
    previous: dict[str, dict[str, tp.Any]]
    warnings: list[str] = dataclasses.field(default_factory=list)

    @property
    def unchanged(self) -> int:
        return len(self.files) - len(self.to_upload)

    @property
    def upload_bytes(self) -> int:
        return sum(f.size for f in self.to_upload)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def index_payload(self) -> dict[str, bytes]:
        """The exact index bytes prepared for both local refresh and verification."""
        return {
            f.rel_path: f.source
            for f in self.files
            if f.rel_path in LAST_FILES and isinstance(f.source, bytes)
        }


@dataclasses.dataclass
class PublishResult:
    plan: PublishPlan
    dry_run: bool
    uploaded: int = 0
    deleted: int = 0
    #: Staged/planned hash mismatches
    changed_during_publish: int = 0
    verified: bool = False
    published_at: str = ""

    def to_dict(self) -> dict[str, tp.Any]:
        plan = self.plan
        return {
            "destination": plan.destination,
            "dry_run": self.dry_run,
            "published_at": self.published_at,
            "n_files": len(plan.files),
            "total_bytes": plan.total_bytes,
            "n_upload": len(plan.to_upload),
            "upload_bytes": plan.upload_bytes,
            "n_unchanged": plan.unchanged,
            "n_stale": len(plan.stale),
            "uploaded": self.uploaded,
            "deleted": self.deleted,
            "changed_during_publish": self.changed_during_publish,
            "verified": self.verified,
            "warnings": plan.warnings,
        }


def render_result(result: PublishResult) -> str:
    """A short human-readable summary of *result*."""
    plan = result.plan
    verb = "Would publish" if result.dry_run else "Published"
    lines = [
        f"{verb} {len(plan.files)} files ({human_bytes(plan.total_bytes)}) "
        f"to {plan.destination}",
        f"  upload:    {len(plan.to_upload)} new/changed "
        f"({human_bytes(plan.upload_bytes)}); {plan.unchanged} unchanged",
    ]
    if plan.stale:
        action = (
            f"deleted {result.deleted}"
            if result.deleted
            else "kept (pass --prune to delete them)"
        )
        lines.append(f"  stale:     {len(plan.stale)} previously published, {action}")
    if result.changed_during_publish:
        lines.append(
            f"  changed:   {result.changed_during_publish} files changed while "
            "publishing; their uploaded bytes are what the state records"
        )
    if not result.dry_run:
        lines.append(
            f"  verified:  {'yes' if result.verified else 'NO'} "
            "(index read back; its links are all in this publication)"
        )
    lines.extend(f"  warning:   {w}" for w in plan.warnings)
    return "\n".join(lines)


def expand_destination(uri: str, moment: datetime | None = None) -> str:
    """Substitute ``{stamp}`` in *uri* with the UTC filename stamp of *moment*."""
    if "{stamp}" not in uri:
        return uri
    return uri.replace("{stamp}", format_stamp(moment or datetime.now(UTC)))


# --------------------------------------------------------------------- hashing


def default_hash_cache_path() -> Path:
    """Where file hashes are memoised between publishes (keyed by size+mtime)."""
    explicit = os.environ.get("NEURALREPORT_PUBLISH_HASH_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(base).expanduser() / "neuralreport" / "publish-hashes.json"


def _hash_file(path: Path) -> tuple[int, str]:
    """``(size, sha256)`` of the bytes read from *path*."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


class _HashCache:
    """``abs path -> (size, mtime_ns, sha256)``, so unchanged files are not re-read."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: dict[str, list[tp.Any]] = {}
        self.dirty = False
        if path is not None:
            try:
                data = json.loads(path.read_text("utf-8"))
                if isinstance(data, dict):
                    self.entries = data
            except (OSError, ValueError):
                pass

    def sha256(self, path: Path) -> tuple[int, str]:
        st = path.stat()
        key = str(path)
        hit = self.entries.get(key)
        if hit is not None and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return st.st_size, hit[2]
        size, sha = _hash_file(path)
        self.entries[key] = [st.st_size, st.st_mtime_ns, sha]
        self.dirty = True
        return size, sha

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}")
            tmp.write_text(json.dumps(self.entries), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:  # a cache, never fatal
            logger.warning("Could not save the publish hash cache %s: %s", self.path, exc)


# ------------------------------------------------------------------------ state


def read_state(destination: Destination) -> dict[str, dict[str, tp.Any]]:
    """The ``files`` map of the destination's state, ``{}`` when it has none."""
    raw = destination.read(STATE_NAME)
    if raw is None:
        return {}
    try:
        state = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"Unreadable {STATE_NAME} at {destination.uri}: {exc}"
        ) from exc
    if not isinstance(state, dict) or state.get("format") != STATE_FORMAT:
        raise RuntimeError(
            f"{STATE_NAME} at {destination.uri} was not written by publish"
        )
    if state.get("version") != STATE_VERSION:
        raise RuntimeError(
            f"{STATE_NAME} at {destination.uri} has version {state.get('version')!r}; "
            f"this neuralreport understands version {STATE_VERSION}"
        )
    files = state.get("files")
    return files if isinstance(files, dict) else {}


def _neuralreport_version() -> str:
    try:
        return importlib.metadata.version("neuralreport")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _write_state(
    destination: Destination,
    files: dict[str, dict[str, tp.Any]],
    *,
    complete: bool,
    published_at: str,
) -> None:
    state = {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "complete": complete,
        "published_at": published_at,
        "neuralreport_version": _neuralreport_version(),
        "files": dict(sorted(files.items())),
    }
    destination.write_bytes(STATE_NAME, json.dumps(state, indent=1).encode("utf-8"))


# ------------------------------------------------------------------------ index


def _render_index_payload(
    output_dir: Path,
    cache_dir: Path,
    selection: SnapshotSelection,
    *,
    overview_dir: Path | None = None,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> dict[str, bytes]:
    """``index.html`` and its manifest, rendered from *selection*, as bytes."""
    from ..index import render_index

    html_text, manifest_json, _ = render_index(
        output_dir,
        cache_dir,
        selection=selection,
        overview_dir=overview_dir,
        resource_roots=resource_roots,
    )
    return {
        "index.html": html_text.encode("utf-8"),
        INDEX_MANIFEST_NAME: manifest_json.encode("utf-8"),
    }


def _existing_index_payload(output_dir: Path) -> dict[str, bytes]:
    """The index files already in *output_dir* (for ``--no-build-index``)."""
    payload: dict[str, bytes] = {}
    for name in ("index.html", INDEX_MANIFEST_NAME):
        try:
            payload[name] = (output_dir / name).read_bytes()
        except FileNotFoundError:
            continue
    if "index.html" not in payload:
        raise RuntimeError(
            f"No index.html in {output_dir}: nothing would link the reports "
            "(run without --no-build-index)"
        )
    return payload


def _index_report_links(manifest_json: bytes) -> set[str]:
    """Every ``report`` path an ``index.manifest.json`` payload links."""
    links: set[str] = set()

    def walk(node: tp.Any) -> None:
        if isinstance(node, dict):
            report = node.get("report")
            if isinstance(report, str) and report:
                links.add(report)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    try:
        walk(json.loads(manifest_json))
    except ValueError as exc:
        raise RuntimeError(f"Unreadable {INDEX_MANIFEST_NAME}: {exc}") from exc
    return links


# ------------------------------------------------------------------------- plan


def plan_publish(
    output_dir: str | Path,
    destination: Destination,
    cache_dir: str | Path | None = None,
    *,
    build_index: bool = True,
    refresh_output: bool = False,
    jobs: int = 8,
    hash_cache: Path | None = None,
    save_hash_cache: bool = True,
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> PublishPlan:
    """Select, render, collect, hash and diff one consistent publication.

    The index and export use the same snapshot selection. With *build_index*
    false, the existing index is checked against that selection instead.
    *refresh_output* writes the rendered index and static bundle before export;
    standalone planning leaves them alone. The hash cache is saved only when
    *save_hash_cache* is set.
    """
    from ..export import ExportFile, collect_export_files

    output_dir = Path(output_dir).expanduser().resolve()
    cache_dir = resolve_cache_dir(output_dir, cache_dir)
    roots = _resource_roots.resolve_resource_roots(output_dir, cache_dir, resource_roots)
    selection = split_snapshots(output_dir, exclude=(cache_dir, *roots.values()))
    with tempfile.TemporaryDirectory(prefix="neuralreport-publish-index-") as tmp:
        index_dir = Path(tmp).resolve()
        index_payload = (
            _render_index_payload(
                output_dir,
                cache_dir,
                selection,
                overview_dir=None if refresh_output else index_dir,
                resource_roots=resource_roots,
            )
            if build_index
            else _existing_index_payload(output_dir)
        )
        if build_index and refresh_output:
            from ..index import write_rendered_index

            # shared umask; current index before dependency traversal
            write_rendered_index(
                output_dir,
                index_payload["index.html"].decode("utf-8"),
                index_payload[INDEX_MANIFEST_NAME].decode("utf-8"),
            )
        for name, data in index_payload.items():
            (index_dir / name).write_bytes(data)
        manifest = collect_export_files(
            output_dir,
            cache_dir,
            selection=selection,
            index_dir=index_dir,
            resource_roots=resource_roots,
        )
        sources = [
            (f, f.path.read_bytes() if f.path.is_relative_to(index_dir) else f.path)
            for f in manifest.files
        ]

    if manifest.other_cache_root:
        raise RuntimeError(
            f"Cannot publish: {len(manifest.other_cache_root)} studies have unresolved "
            "report-resource roots; set the default analysis cache with --cache-dir "
            "or bind recorded cache_deps.cache_root IDs with --resource-root ROOT_ID=PATH"
        )
    if manifest.unsafe_paths:
        raise RuntimeError(
            f"Cannot publish: {len(manifest.unsafe_paths)} serving paths are unsafe "
            f"(e.g. {manifest.unsafe_paths[0]}); fix the report references or "
            "output/cache paths before publishing"
        )
    warnings: list[str] = []
    rels = {f.rel_path for f, _ in sources}
    if "index.html" not in rels:
        raise RuntimeError(f"No index.html to publish from {output_dir}")
    if STATE_NAME in rels:
        raise RuntimeError(f"{STATE_NAME} is reserved for the publish state")
    if INDEX_MANIFEST_NAME in index_payload:
        missing = sorted(_index_report_links(index_payload[INDEX_MANIFEST_NAME]) - rels)
        if missing:
            raise RuntimeError(
                f"The index links {len(missing)} reports this publication does not "
                f"carry (e.g. {', '.join(missing[:3])}); rebuild the index "
                "(drop --no-build-index) or re-run those reports"
            )
    else:
        warnings.append(
            f"no {INDEX_MANIFEST_NAME}: the index's report links were not checked"
        )
    if not (output_dir / "_static").is_dir():
        warnings.append(
            "the output dir has no _static/ bundle yet; a real publish writes and "
            "uploads it with the index"
        )

    cache = _HashCache(hash_cache)

    def describe(item: tuple[ExportFile, Path | bytes]) -> PublishFile:
        f, source = item
        if isinstance(source, bytes):
            size, sha = len(source), hashlib.sha256(source).hexdigest()
        else:
            size, sha = cache.sha256(source)
        return PublishFile(
            rel_path=f.rel_path, source=source, size=size, sha256=sha, kind=f.kind
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        files = list(pool.map(describe, sources))
    if save_hash_cache:
        cache.save()

    previous = read_state(destination)
    if not previous and destination.read("index.html") is not None:
        warnings.append(
            "the destination already serves an index.html but has no "
            f"{STATE_NAME}: every file is uploaded once, and files it holds that "
            "this publish does not write are left in place (--prune cannot see them)"
        )
    to_upload = [
        f
        for f in files
        if previous.get(f.rel_path, {}).get("sha256") != f.sha256
        or previous.get(f.rel_path, {}).get("size") != f.size
    ]
    stale = sorted(set(previous) - rels)
    return PublishPlan(
        destination=destination.uri,
        files=files,
        to_upload=to_upload,
        stale=stale,
        previous=previous,
        warnings=warnings,
    )


# ---------------------------------------------------------------------- publish


def _stage(files: tp.Sequence[PublishFile], stage: Path) -> list[StagedFile]:
    """Copy each source into *stage*, recording the digest of the bytes written."""
    staged = []
    for i, f in enumerate(files):
        target = stage / f"{i:06d}"
        digest = hashlib.sha256()
        size = 0
        with target.open("wb") as out:
            if isinstance(f.source, bytes):
                out.write(f.source)
                digest.update(f.source)
                size = len(f.source)
            else:
                with f.source.open("rb") as src:
                    for chunk in iter(lambda: src.read(1 << 20), b""):
                        out.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
        target.chmod(0o400)  # read-only upload snapshot
        staged.append(StagedFile(f.rel_path, target, size, digest.hexdigest()))
    return staged


def publish(
    output_dir: str | Path,
    to: str | Destination | None = None,
    cache_dir: str | Path | None = None,
    *,
    dry_run: bool = False,
    prune: bool = False,
    build_index: bool = True,
    jobs: int = 8,
    batch_size: int = 2000,
    hash_cache: Path | None | tp.Literal["default"] = "default",
    resource_roots: tp.Mapping[str, str | Path] | None = None,
) -> PublishResult:
    """Publish the latest reports under *output_dir* to *to*.

    Parameters
    ----------
    output_dir : str or Path
        The report output dir (``NEURALREPORT_OUTPUT_DIR``).
    to : str or Destination or None
        Destination URI (``{stamp}`` expands to the UTC publish time); defaults
        to ``NEURALREPORT_PUBLISH_TO``.
    cache_dir : str or Path or None
        Default analysis-cache root supplying the report's figures and events.
        This is separate from the local publish hash memo and destination state.
    dry_run : bool
        Render the index in memory and return the plan; write nothing anywhere.
    prune : bool
        Delete objects a previous publish wrote that are no longer needed.
    build_index : bool
        Render the index from the same snapshot selection as the export (and,
        unless *dry_run*, refresh the output dir's copy).  ``False`` publishes the
        output dir's existing index after checking its report links.
    jobs : int
        Parallel hashing / upload workers.
    batch_size : int
        Files per upload batch (and per staging copy); the state is saved after
        each batch.
    hash_cache : Path or None or "default"
        Local publish-file hash memo (``None`` disables it), never written by a
        dry run. It is not an analysis cache or the destination's publish state.
    resource_roots : mapping of str to str or Path, optional
        Explicit recorded analysis-cache ID to resource-directory bindings;
        passed to the shared export collector and index renderer.
    """
    if to is None:
        to = os.environ.get(DESTINATION_ENV) or None
    if to is None:
        raise ValueError(f"No destination: pass --to or set {DESTINATION_ENV}")
    moment = datetime.now(UTC)
    destination = (
        to
        if isinstance(to, Destination)
        else open_destination(expand_destination(to, moment))
    )
    if hash_cache == "default":
        hash_cache = default_hash_cache_path()

    plan = plan_publish(
        output_dir,
        destination,
        cache_dir,
        build_index=build_index,
        refresh_output=not dry_run,
        jobs=jobs,
        hash_cache=hash_cache,
        save_hash_cache=not dry_run,
        resource_roots=resource_roots,
    )
    published_at = moment.isoformat(timespec="seconds")
    result = PublishResult(plan=plan, dry_run=dry_run, published_at=published_at)
    if dry_run:
        return result

    state = {k: dict(v) for k, v in plan.previous.items()}
    first = [f for f in plan.to_upload if f.rel_path not in LAST_FILES]
    last = sorted(
        (f for f in plan.to_upload if f.rel_path in LAST_FILES),
        key=lambda f: LAST_FILES.index(f.rel_path),
    )

    def send(batch: list[PublishFile], workers: int) -> None:
        expected_hashes = {f.rel_path: f.sha256 for f in batch}
        with tempfile.TemporaryDirectory(prefix="neuralreport-publish-stage-") as tmp:
            staged = _stage(batch, Path(tmp))
            destination.upload([(f.path, f.rel_path) for f in staged], jobs=workers)
        for f in staged:
            state[f.rel_path] = {"sha256": f.sha256, "size": f.size}
            if f.sha256 != expected_hashes[f.rel_path]:
                result.changed_during_publish += 1
                logger.warning(
                    "%s changed while publishing; recorded as uploaded", f.rel_path
                )
        result.uploaded += len(staged)

    batch_size = max(1, batch_size)
    for start in range(0, len(first), batch_size):
        send(first[start : start + batch_size], jobs)
        _write_state(destination, state, complete=False, published_at=published_at)
        logger.info(
            "Uploaded %d/%d files to %s",
            result.uploaded,
            len(plan.to_upload),
            destination.uri,
        )
    for f in last:  # serial sidecar, then page
        send([f], 1)

    if prune and plan.stale:
        destination.delete(plan.stale)
        for rel in plan.stale:
            state.pop(rel, None)
        result.deleted = len(plan.stale)
    _write_state(destination, state, complete=True, published_at=published_at)

    for name, data in plan.index_payload.items():
        served = destination.read(name)
        if (
            served is None
            or hashlib.sha256(served).digest() != hashlib.sha256(data).digest()
        ):
            raise RuntimeError(f"{name} read back from {destination.uri} does not match")
    result.verified = True
    return result
