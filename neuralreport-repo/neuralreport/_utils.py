# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-cutting helpers shared by the report/cache tooling.

Several modules -- report rendering, ``treeshake``, ``export``, ``index``, and
the ``runner`` -- need the same handful of low-level operations over the report
output tree and its colocated cache. Defining them once here (rather than
copy-pasting per module) keeps the behaviour identical everywhere: sizes are
formatted the same way, the cache is discovered by the same rule, symlinks are
counted the same way, and manifests are located and parsed in one place.

Kept intentionally lightweight. Report-record reads import the pinned file
helpers lazily so low-level directory operations can still use ``shared_umask``.

Contents
--------
human_bytes
    Format a byte count with binary (1024-step) units for display.
resolve_cache_dir
    Resolve the cache root (``NEURALREPORT_CACHE_DIR``, else ``<output_dir>/.cache``).
shared_umask / writes_shared_outputs
    Keep what an operation writes group-writable when its target is a shared folder.
dir_size
    Recursively sum the on-disk size of a file or directory tree.
iter_report_records / record_index / record_path_for
    Locate and read the per-report ``<stem>.summary.json`` records in the output dir.
format_utc_stamp
    Render an ISO timestamp as the ``YYYY-MM-DD HH:MM UTC`` form pages display.
"""

import contextlib
import functools
import inspect
import json
import logging
import os
import secrets
import socket
import stat
import time
import typing as tp
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)
T = tp.TypeVar("T")


def toml_clean(value: object) -> object:
    """Drop dictionary nulls for TOML, preserving values and array positions."""
    if isinstance(value, dict):
        return {k: toml_clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        if any(v is None for v in value):
            raise TypeError("TOML arrays cannot contain None.")
        return [toml_clean(v) for v in value]
    return value


def human_bytes(n: float) -> str:
    """Format a byte count with binary (1024-step) units (e.g. ``1.5 GB``).

    Uses ``B`` with no decimals and one decimal place for larger units, and
    caps at ``EB`` so any conceivable size still renders.
    """
    step = 1024.0
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB", "EB"):
        if value < step or unit == "EB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= step
    return f"{value:.1f} EB"


def resolve_cache_dir(
    output_dir: str | Path, cache_dir: str | Path | None = None
) -> Path:
    """Resolve the cache root: *cache_dir*, else ``NEURALREPORT_CACHE_DIR``, else
    ``<output_dir>/.cache``.

    Centralises the cache-discovery rule every entry point shares
    (validate/index/serve/treeshake/export), so library callers get the same
    ``NEURALREPORT_CACHE_DIR`` default as the CLI's ``--cache-dir`` flag.
    """
    if cache_dir is None:
        cache_dir = os.environ.get("NEURALREPORT_CACHE_DIR") or None
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return Path(output_dir).expanduser() / ".cache"


def _current_umask() -> int:
    """The process umask, read without changing it where the OS allows.

    ``os.umask`` can only read by setting a new value, and a thread creating a
    file in between would get no umask at all; Linux reports it in
    ``/proc/self/status`` instead.
    """
    try:
        for line in Path("/proc/self/status").read_text("utf8").splitlines():
            if line.startswith("Umask:"):
                return int(line.split()[1], 8)
    except (OSError, ValueError):
        pass
    umask = os.umask(0)  # elsewhere, the only way to read it; restored at once
    os.umask(umask)
    return umask


def _shared_target_umask(umask: int, paths: tuple[str | Path, ...]) -> int:
    """The umask to write *paths* with: group bits cleared for a shared folder.

    A folder that is group-writable and setgid (``drwxrwsr-x``) has been set up
    for sharing: the kernel already gives new files there its group, but their
    permission bits come from the umask, which on most systems (022) strips
    group write. Each path, or its nearest existing ancestor (it may not exist
    yet), is checked; a group-writable folder without setgid only warns.
    """
    for path in paths:
        target = Path(path).expanduser()
        while not target.exists() and target != target.parent:
            target = target.parent
        try:
            mode = target.stat().st_mode
        except OSError:
            continue
        if not mode & stat.S_IWGRP:
            continue
        if mode & stat.S_ISGID:
            if umask & 0o070:
                logger.info(
                    "%s is a shared folder (group-writable, setgid): writing with "
                    "umask %03o so its group can update what this run creates",
                    target,
                    umask & ~0o070,
                )
            return umask & ~0o070
        if umask & stat.S_IWGRP:
            logger.warning(
                "%s is group-writable but not setgid, and the umask %03o removes "
                "group write from what this run creates there; set it up with "
                "exca.utils.setup_shared_folder or use umask 002.",
                target,
                umask,
            )
    return umask


@contextlib.contextmanager
def shared_umask(*paths: str | Path) -> tp.Iterator[None]:
    """Keep what is written in the block group-writable if a target is shared.

    When any of *paths* is a shared folder (see :func:`_shared_target_umask`),
    the group bits are cleared from the process umask for the block -- pool
    workers and SLURM jobs started inside inherit it -- and the previous umask
    is restored afterwards, so a long-lived process is not left changed.
    Private folders are left alone. The umask is process-wide: other threads
    creating files during the block see it too.
    """
    previous = _current_umask()
    wanted = _shared_target_umask(previous, paths)
    if wanted == previous:
        yield
        return
    os.umask(wanted)
    try:
        yield
    finally:
        os.umask(previous)


def writes_shared_outputs(func: tp.Callable[..., T]) -> tp.Callable[..., T]:
    """Run *func* under :func:`shared_umask` for its ``output_dir`` / ``cache_dir``."""
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args: tp.Any, **kwargs: tp.Any) -> T:
        bound = signature.bind_partial(*args, **kwargs)
        output_dir = bound.arguments.get("output_dir")
        cache_dir = bound.arguments.get("cache_dir")
        paths = [p for p in (output_dir, cache_dir) if p is not None]
        if output_dir is not None and cache_dir is None:
            paths.append(resolve_cache_dir(output_dir))
        with shared_umask(*paths):
            return func(*args, **kwargs)

    return wrapper


def dir_size(path: Path) -> int:
    """Total size in bytes of *path* (a file, or a dir walked recursively).

    Symlinks are measured by their own (link) size and never followed, so a
    shared target is never double-counted.  Unreadable entries are skipped.

    Walks with :func:`os.scandir` and reads each entry's size straight from the
    cached ``DirEntry`` (``entry.stat(follow_symlinks=False)``).  ``os.walk``
    would ``scandir`` internally and then force a *second* ``lstat`` per file
    here -- roughly doubling the ``stat`` syscalls -- which is the dominant cost
    when sizing a large study tree over NFS.  The directory kind is read from the
    ``DirEntry`` too (``entry.is_dir(follow_symlinks=False)``), so most files
    cost a single ``stat`` and directories often none.
    """
    try:
        st = path.lstat()
    except OSError:
        return 0
    if not path.is_dir() or path.is_symlink():
        return st.st_size
    total = 0
    stack: list[str] = [str(path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        # A dir symlink reports ``is_dir(follow_symlinks=False)``
                        # False, so it falls through and is counted by its own
                        # (link) size -- never traversed.
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


#: File-name suffix of the per-report record written next to each report HTML.
RECORD_SUFFIX = ".summary.json"
#: Glob for those records: every report stem ends in ``_validation``.
RECORD_GLOB = f"*_validation{RECORD_SUFFIX}"
#: The JSON sidecar of ``index.html`` that an open index page polls to refresh.
INDEX_MANIFEST_NAME = "index.manifest.json"
# 16 MiB ceiling for ownership metadata accumulated across runs
_MAX_REPORT_RECORD_BYTES = 16 * 1024 * 1024


class ReportRecordError(ValueError):
    """The report record inventory is not safe to use as cleanup authority."""


def _load_record(directory: Path, name: str) -> dict[str, tp.Any]:
    from ._output import open_existing_directory, read_bytes_at

    with open_existing_directory(Path(directory.anchor), directory) as fd:
        record = json.loads(
            read_bytes_at(fd, name, max_bytes=_MAX_REPORT_RECORD_BYTES).decode("utf-8")
        )
    if not isinstance(record, dict):
        raise ValueError("Report record must be a JSON object")
    return record


def record_path_for(report_path: str | Path) -> Path:
    """The per-report record (``<stem>.summary.json``) beside *report_path*."""
    report_path = Path(report_path)
    return report_path.parent / f"{report_path.stem}{RECORD_SUFFIX}"


def read_current_report_record(report_path: Path) -> dict[str, tp.Any]:
    """Read the exact record paired with a report returned by the runner."""
    record_path = record_path_for(report_path)
    try:
        absolute = Path(os.path.abspath(record_path))
        study_dir = absolute.parent.parent.resolve() / absolute.parent.name
        record = _load_record(study_dir, absolute.name)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Cannot read current report record {record_path}: {exc}"
        ) from exc
    if not report_path.is_file():
        raise ValueError(f"Current report HTML is missing: {report_path}")
    return record


def report_record_paths(
    output_dir: str | Path,
    exclude: str | Path | tp.Iterable[str | Path] | None = None,
    *,
    strict: bool = False,
) -> list[Path]:
    """The per-report record files under *output_dir* (see :func:`iter_report_records`).

    Scans the first-level, non-hidden subdirs of the output dir other than
    *exclude*: every report lives in its study's ``<slug>/`` folder, so a
    record directly in the output dir is not one.  Symlinks (record files or
    subdirs) are skipped, and every record must resolve inside the resolved
    output dir, so a scan (and any rewrite of what it finds) never escapes the
    output tree.  Sorted.
    """
    root = Path(output_dir).expanduser()
    if not root.is_dir():
        return []
    try:
        real_root = root.resolve()
        excluded = (
            ()
            if exclude is None
            else ((exclude,) if isinstance(exclude, (str, Path)) else exclude)
        )
        skip = {Path(path).expanduser().resolve() for path in excluded}
    except (OSError, RuntimeError) as exc:
        if strict:
            raise ReportRecordError(
                f"Cannot scan report directory {root}: {exc}"
            ) from exc
        return []
    try:
        dirs = [
            d
            for d in sorted(root.iterdir())
            if not d.name.startswith(".")
            and not d.is_symlink()
            and d.is_dir()
            and d.resolve() not in skip
        ]
    except (OSError, RuntimeError) as exc:
        if strict:
            raise ReportRecordError(
                f"Cannot scan report directory {root}: {exc}"
            ) from exc
        return []
    paths: list[Path] = []
    for folder in dirs:
        try:
            # iterdir (unlike glob) surfaces a failed directory listing.
            candidates = list(folder.iterdir()) if strict else folder.glob(RECORD_GLOB)
            for path in candidates:
                if strict and not path.match(RECORD_GLOB):
                    continue
                try:
                    if path.is_symlink() or not path.resolve().is_relative_to(real_root):
                        if strict:
                            raise ReportRecordError(f"Invalid report record path: {path}")
                        continue
                except (OSError, RuntimeError) as exc:
                    if strict:
                        raise ReportRecordError(
                            f"Cannot inspect report record {path}: {exc}"
                        ) from exc
                    continue
                paths.append(path)
        except OSError as exc:
            if strict:
                raise ReportRecordError(
                    f"Cannot scan report directory {folder}: {exc}"
                ) from exc
    return sorted(paths)


def read_report_record(
    output_dir: str | Path, record_path: Path, *, strict: bool = False
) -> dict[str, tp.Any] | None:
    """Read one generated record through a pinned, no-follow directory and file."""
    try:
        configured_root = Path(os.path.abspath(Path(output_dir).expanduser()))
        relative = Path(os.path.abspath(record_path)).relative_to(configured_root)
        root = configured_root.resolve()
        if len(relative.parts) != 2 or relative.parts[0].startswith("."):
            raise ValueError("A report record must be directly inside a study directory")
        return _load_record(root / relative.parent, relative.name)
    except (OSError, RuntimeError, ValueError) as exc:
        if strict:
            raise ReportRecordError(
                f"Cannot read report record {record_path}: {exc}"
            ) from exc
        logger.warning("Skipping unreadable report record %s: %s", record_path, exc)
        return None


def iter_report_records(
    output_dir: str | Path,
    exclude: str | Path | tp.Iterable[str | Path] | None = None,
    *,
    strict: bool = False,
) -> tp.Iterator[tuple[Path, dict[str, tp.Any]]]:
    """Yield ``(record_path, data)`` for each readable per-report record.

    Each report writes one ``<stem>.summary.json`` next to its HTML in its
    per-study ``<slug>/`` folder.  Only that one level is scanned, and hidden
    dirs (e.g. a colocated ``.cache``) and *exclude* (pass the cache dir, which
    may be colocated under a non-hidden name such as ``<output>/cache``) are
    never entered, so this stays cheap on large trees.  Symlinked records or
    dirs, and anything
    resolving outside the output dir, are skipped (see
    :func:`report_record_paths`).  Records
    are parsed as JSON in sorted order; unreadable or non-object ones are
    skipped with a warning by default. For a destructive operation, pass
    ``strict=True`` to stop when a report record cannot be inspected.
    """
    for record_path in report_record_paths(output_dir, exclude, strict=strict):
        data = read_report_record(output_dir, record_path, strict=strict)
        if data is not None:
            yield record_path, data


def metric_label(name: str) -> str:
    """Display name of a recorded score metric (``"corr"`` -> ``"Pearson r"``)."""
    from ._analysis.metrics import metric_identity

    return {
        "accuracy": "Accuracy",
        "balancedaccuracy": "Balanced accuracy",
        "correlation": "Pearson r",
        "spearmanr": "Spearman ρ",
    }.get(metric_identity(name), name)


def format_utc_stamp(value: tp.Any) -> str | None:
    """``YYYY-MM-DD HH:MM UTC`` for an ISO timestamp, or ``None`` if unparsable.

    Shared by the report page's "generated" stamp, the Runtime section's dates
    and the landing page's per-snapshot dates, so every timestamp a reader sees
    reads the same.  Every writer stamps a UTC-aware timestamp, so a naive one
    (only reachable from a hand-edited record) is read as UTC rather than local
    time.
    """
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def record_index(data: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
    """The index view of a report record, or ``None`` when it has none.

    Flattens the record's ``index`` block (study/task/device labels, the
    output-dir-relative ``report`` path, figure URLs, tier) together with its
    top-level ``verdict`` and ``cache_deps`` -- the fields the landing page,
    export and tree-shaker read.  A record without an ``index`` block (e.g. one
    from an older run) yields ``None``.
    """
    index = data.get("index")
    if not isinstance(index, dict):
        return None
    return {**index, "verdict": data.get("verdict"), "cache_deps": data.get("cache_deps")}


def contained_path(base: str | Path, rel: tp.Any) -> Path | None:
    """``base / rel`` resolved, or ``None`` unless it stays under *base*.

    For paths read from a per-report record (``index.report``,
    ``cache_deps.top_level`` / ``branches``): an absolute or non-string *rel*,
    a ``..`` escape, or a symlink resolving outside the resolved *base* is
    rejected, so a crafted record can never point a reader at (or a writer
    into) files outside the tree it belongs to.
    """
    if not isinstance(rel, str) or not rel:
        return None
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    try:
        root = Path(base).expanduser().resolve()
        target = (root / rel_path).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return target if target.is_relative_to(root) else None


#: How long a record lock is waited for (record writes take milliseconds).
LOCK_TIMEOUT_S = 5.0
_LOCK_POLL_S = 0.05


def _lock_path(record_path: Path) -> Path:
    return record_path.parent / f".{record_path.name}.lock"


def _try_create_lock(lock: Path, token: str) -> bool:
    """Create *lock* exclusively, holding *token*; ``False`` if it exists.

    ``O_CREAT | O_EXCL`` is atomic on local disks, SMB2/3, NFSv3/4 and Lustre,
    so exactly one writer wins; ``O_NOFOLLOW`` refuses a planted symlink.  Any
    other failure (e.g. a share refusing file creation) raises ``OSError``.
    """
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o666)
    except FileExistsError:
        return False
    try:
        try:
            view = memoryview(token.encode("utf-8"))
            while view:
                written = os.write(fd, view)
                if written == 0:
                    raise OSError("Could not write the record lock token")
                view = view[written:]
        finally:
            os.close(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            lock.unlink()
        raise
    return True


def describe_record_lock(record_path: str | Path) -> str:
    """A human description of *record_path*'s lock file, for warnings.

    Names the lock path, the holder's host and pid and the lock's age when
    readable, and says it can be removed by hand if a crashed run left it
    (locks are never broken automatically).
    """
    lock = _lock_path(Path(record_path))
    details = []
    try:
        fd = os.open(lock, os.O_RDONLY | _O_NOFOLLOW)  # never through a symlink
        try:
            fields = os.read(fd, 512).decode("utf-8", "replace").split()
        finally:
            os.close(fd)
        if len(fields) >= 2:
            details.append(f"host {fields[0]}, pid {fields[1]}")
    except OSError:
        pass
    try:
        details.append(f"age {time.time() - lock.lstat().st_mtime:.0f} s")
    except OSError:
        pass
    held = f" ({', '.join(details)})" if details else ""
    return f"lock file {lock}{held}; if a crashed run left it, remove it by hand"


@contextlib.contextmanager
def record_lock(record_path: str | Path) -> tp.Iterator[bool]:
    """Hold an exclusive lock on a per-report record for a read-modify-write.

    A portable lock file (no ``flock``, which some SMB shares lack): the hidden
    sidecar ``.<name>.lock`` next to the record, created with ``O_CREAT |
    O_EXCL | O_NOFOLLOW`` and holding the host, pid and a timestamp.  The
    runner's record write and ownership pruning both take it.  While another
    writer holds it, this waits and retries for up to :data:`LOCK_TIMEOUT_S`.
    An existing lock is never broken automatically (that would race with a
    writer that just took it): one left by a crashed run must be removed by
    hand, as the callers' warnings say (:func:`describe_record_lock`).  The
    lock is removed on exit (only if it is still ours).

    Yields ``True`` when locked and ``False`` when the lock could not be taken
    (timeout, or the share refuses creating the file); callers then decide:
    the report run still writes its record (with a warning), pruning skips it.
    """
    lock = _lock_path(Path(record_path))
    token = (
        f"{socket.gethostname()} {os.getpid()} {time.time():.3f} {secrets.token_hex(8)}"
    )
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    locked = False
    try:
        while True:
            if _try_create_lock(lock, token):
                locked = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(_LOCK_POLL_S)
    except OSError as exc:
        logger.debug("Cannot create record lock %s: %s", lock, exc)
    try:
        yield locked
    finally:
        if locked:
            try:
                if lock.read_text(encoding="utf-8") == token:
                    lock.unlink()
            except OSError:
                pass


#: ``O_NOFOLLOW`` where the platform has it (refuse to open through a symlink).
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def write_json_atomic(path: str | Path, data: tp.Any) -> None:
    """Write *data* as JSON to *path* via a temp file + ``os.replace``.

    Readers never see a half-written record.  The temp file is created with
    the process umask (group-writable under :func:`shared_umask`), like the
    file it replaces.
    """
    path = Path(path)
    payload = json.dumps(data, indent=2).encode("utf-8")
    # A fresh, unpredictable name created exclusively (``O_EXCL``) and never
    # through a symlink (``O_NOFOLLOW``), so nothing planted in the directory
    # can redirect the write; mode 0o666 minus the process umask.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
    for _attempt in range(8):
        tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp, flags, 0o666)
            break
        except FileExistsError:
            continue
    else:  # pragma: no cover - 8 random collisions in a row
        raise FileExistsError(f"could not create a temp file next to {path}")
    try:
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(fd, view) :]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def rewrite_record(
    path: str | Path,
    mutate: tp.Callable[[dict[str, tp.Any]], bool],
) -> bool:
    """Apply *mutate* to the record at *path* under its lock and write it back.

    Under :func:`record_lock`, the record is re-read, *mutate* edits it in place
    (returning ``False`` when there is nothing to change) and it is written
    atomically (:func:`write_json_atomic`).  When the lock cannot be taken the
    record is left untouched and a warning is logged.  Returns whether it wrote.
    """
    path = Path(path)
    with record_lock(path) as locked:
        if not locked:
            logger.warning(
                "Skipping rewrite of %s: could not take its %s",
                path,
                describe_record_lock(path),
            )
            return False
        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or not mutate(data):
            return False
        write_json_atomic(path, data)
        return True
