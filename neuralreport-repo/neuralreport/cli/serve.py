# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``neuralreport serve``: a minimal static HTTP server for the report dir.

Rebuilds ``index.html`` (best-effort) and serves the output directory with the
stdlib ``http.server``.  Kept apart from the analysis/orchestration code so the
serving path pulls in nothing heavy.
"""

import argparse
import logging
import os
import re
import stat
import threading
import typing as tp
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from .._utils import report_record_paths

logger = logging.getLogger(__name__)


def _add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("NEURALREPORT_OUTPUT_DIR"),
        help=(
            "Directory of generated reports to serve over HTTP. Defaults to "
            "the NEURALREPORT_OUTPUT_DIR environment variable when set."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("NEURALREPORT_CACHE_DIR"),
        help=(
            "Cache root served alongside reports (excluded from report-record scans). "
            "Defaults to the NEURALREPORT_CACHE_DIR "
            "environment variable when set, otherwise to <output-dir>/.cache."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local preview bind address (default: 127.0.0.1; no authentication).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--no-build-index",
        action="store_true",
        dest="no_build_index",
        help="Skip rebuilding index.html before serving.",
    )
    parser.add_argument(
        "--refresh-interval",
        type=float,
        default=5.0,
        dest="refresh_interval",
        help=(
            "Seconds between background checks of the per-report "
            "<stem>.summary.json records; when they change, index.html and index.manifest.json are rebuilt so an "
            "open tab (which polls index.manifest.json) picks up new reports "
            "without a manual reload. Set 0 to disable. Ignored with "
            "--no-build-index."
        ),
    )


type _RecordSignature = tuple[tuple[str, float], ...]


def _record_signature(output_dir: Path, exclude: Path | None = None) -> _RecordSignature:
    """A cheap change signature over the per-report ``<stem>.summary.json`` records.

    ``(relative path, mtime)`` pairs, sorted for stability, over the records
    beside the reports (flat or in a per-study ``<slug>/`` folder; hidden dirs
    such as a colocated ``.cache``, *exclude* -- the cache dir, whatever its
    name -- and symlinks escaping the output dir are skipped; see
    :func:`neuralreport._utils.report_record_paths`).  A missing/unreadable dir
    yields ``()`` so the watcher simply waits until records appear.
    """
    if not output_dir.is_dir():
        return ()
    try:
        paths = report_record_paths(output_dir, exclude)
        return tuple(
            sorted(
                (p.relative_to(output_dir).as_posix(), p.stat().st_mtime) for p in paths
            )
        )
    except OSError:
        return ()


def _watch_and_rebuild(
    root: Path,
    cache_dir: str | None,
    interval: float,
    stop_event: threading.Event,
    *,
    cache_root: Path | None,
    last_success: _RecordSignature | None,
) -> None:
    """Refresh on record changes; retry failures with capped backoff."""
    from ..index import build_index

    delay = interval
    while not stop_event.wait(delay):
        signature = _record_signature(root, cache_root)
        if signature == last_success:
            delay = interval
            continue
        try:
            build_index(root, cache_dir)
        except Exception as exc:  # noqa: BLE001 - refresh is best-effort
            logger.warning("Index refresh failed: %s", exc)
            delay = min(2 * delay, 8 * interval)
        else:
            last_success = signature
            delay = interval
            logger.info("Index refreshed after a report record changed.")


def _http_date(value: str) -> datetime | None:
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed
    except (TypeError, ValueError, OverflowError):
        return None


def _byte_range(value: str, size: int) -> tuple[int, int] | None:
    """Ignore unsupported/invalid ranges; raise for a valid unsatisfiable range."""
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", value.strip(), re.IGNORECASE)
    if match is None or not any(match.groups()):
        return None
    first, last = match.groups()
    try:
        start = int(first) if first else None
        end = int(last) if last else None
    except ValueError:  # Python limits the length of integer strings.
        return None
    if start is not None and end is not None and end < start:
        return None
    if size == 0 and start is None and end:
        # A nonzero suffix selects the whole empty file; ignore Range rather than
        # emitting a Content-Range with no representable byte positions.
        return None
    if size == 0 or (start is not None and start >= size) or (start is None and end == 0):
        raise ValueError("Unsatisfiable byte range")
    if start is None:
        assert end is not None
        return max(0, size - end), size - 1
    return start, min(end, size - 1) if end is not None else size - 1


def _make_handler(directory: Path, cache_root: Path | None) -> tp.Callable[..., tp.Any]:
    """A static handler for *directory* that also serves the virtual ``_cache/``.

    Reports link to a cache living outside the output dir through
    ``<output>/_cache/...`` (see :func:`neuralreport.cache_urls.cache_relative_url`);
    those requests are served from *cache_root*. Other files use
    ``SimpleHTTPRequestHandler``, except contained Parquet files also support
    single byte ranges through pinned no-follow handles.

    The virtual cache route serves only the current reports' dependency roots
    and export-supported figure/event extensions. Reads use pinned no-follow
    handles, and cache directories or build-only files are never served.
    """
    import functools
    from http.server import SimpleHTTPRequestHandler

    from .._output import open_existing_directory
    from .._snapshots import Snapshot, source_snapshot_closure, split_snapshots
    from ..cache_graph import cache_root_id, record_cache_root
    from ..cache_urls import CACHE_URL_PREFIX
    from ..export import _SERVED_EXTENSIONS

    directory = directory.expanduser().resolve()
    base = cache_root.expanduser().resolve() if cache_root is not None else None

    def allowed_cache_roots() -> frozenset[str]:
        """Re-read current report authority; filesystem mtimes are not access control."""
        assert base is not None
        latest, superseded = split_snapshots(directory, exclude=base)
        available = {s.report_path: s for s in [*latest, *superseded]}
        snapshots: list[Snapshot] = []
        for presentation in latest:
            try:
                closure, _records = source_snapshot_closure(
                    directory, [presentation], available
                )
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "Ignoring cache authority for invalid presentation %s: %s",
                    presentation.record_path,
                    exc,
                )
                continue
            # A failed closure must grant neither its own nor partial source authority.
            snapshots.extend(closure)
        identity = cache_root_id(base)
        tops: set[str] = set()
        for snapshot in snapshots:
            recorded_root = record_cache_root(snapshot.record)
            canonical_report = snapshot.record_path.parent / (
                snapshot.record_path.name.removesuffix(".summary.json") + ".html"
            )
            if (
                recorded_root != identity
                or snapshot.report_path != canonical_report
                or canonical_report.is_symlink()
            ):
                continue
            dependencies = snapshot.record.get("cache_deps")
            top_level = (
                dependencies.get("top_level") if isinstance(dependencies, dict) else None
            )
            if not isinstance(top_level, list):
                continue
            tops.update(
                top
                for top in top_level
                if isinstance(top, str)
                and top not in ("", ".", "..")
                and Path(top).name == top
            )
        return frozenset(tops)

    class _ReportHandler(SimpleHTTPRequestHandler):
        # host mime.types may lack .parquet (then octet-stream)
        extensions_map = {
            **SimpleHTTPRequestHandler.extensions_map,
            ".parquet": "application/vnd.apache.parquet",
        }
        _in_cache = False
        _remaining_bytes: int | None = None

        def translate_path(self, path: str) -> str:
            fs_path = Path(super().translate_path(path))
            rel = fs_path.relative_to(directory)
            self._in_cache = base is not None and rel.parts[:1] == (CACHE_URL_PREFIX,)
            if self._in_cache:
                assert base is not None
                return str(base.joinpath(*rel.parts[1:]))
            return str(fs_path)

        def send_head(self) -> tp.Any:
            self._remaining_bytes = None
            target = Path(self.translate_path(self.path))
            if not self._in_cache and target.suffix.lower() != ".parquet":
                return super().send_head()
            if self.path.split("?", 1)[0].endswith("/"):
                self.send_error(404, "File not found")
                return None
            root = directory
            if self._in_cache:
                assert base is not None
                root = base
                relative = target.relative_to(base)
                try:
                    allowed = (
                        len(relative.parts) > 1
                        and relative.parts[0] in allowed_cache_roots()
                        and target.suffix.lower() in _SERVED_EXTENSIONS
                    )
                except (OSError, ValueError, RuntimeError) as exc:
                    logger.warning("Cannot verify report cache dependencies: %s", exc)
                    allowed = False
                if not allowed:
                    self.send_error(404, "File not found")
                    return None
            stream = None
            try:
                with open_existing_directory(root, target.parent) as parent_fd:
                    fd = os.open(
                        target.name,
                        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                        dir_fd=parent_fd,
                    )
                    stream = os.fdopen(fd, "rb")
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("Report requests must name regular files")
            except (OSError, ValueError):
                if stream is not None:
                    stream.close()
                self.send_error(404, "File not found")
                return None
            try:
                stamp = datetime.fromtimestamp(info.st_mtime, UTC).replace(microsecond=0)
                since = self.headers.get("If-Modified-Since")
                if since and not self.headers.get("If-None-Match"):
                    modified = _http_date(since)
                    if modified is not None and stamp <= modified:
                        self.send_response(304)
                        self.end_headers()
                        stream.close()
                        return None
                requested = self.headers.get("Range") if self.command == "GET" else None
                if_range = self.headers.get("If-Range")
                # No ETag is emitted: only an exact Last-Modified date can match.
                if if_range is not None and _http_date(if_range) != stamp:
                    requested = None
                byte_range = None
                if requested:
                    try:
                        byte_range = _byte_range(requested, info.st_size)
                    except ValueError:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{info.st_size}")
                        self.send_header("Content-Length", "0")
                        self.send_header("Accept-Ranges", "bytes")
                        self.end_headers()
                        stream.close()
                        return None
                length = info.st_size
                if byte_range is not None:
                    start, end = byte_range
                    length = end - start + 1
                    stream.seek(start)
                self._remaining_bytes = length
                self.send_response(206 if byte_range is not None else 200)
                if byte_range is not None:
                    self.send_header(
                        "Content-Range", f"bytes {start}-{end}/{info.st_size}"
                    )
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-type", self.guess_type(str(target)))
                self.send_header("Content-Length", str(length))
                self.send_header("Last-Modified", self.date_time_string(info.st_mtime))
                self.end_headers()
                return stream
            except BaseException:
                stream.close()
                raise

        def copyfile(self, source: tp.Any, outputfile: tp.Any) -> None:
            if self._remaining_bytes is None:
                super().copyfile(source, outputfile)
                return
            # Never reopen the path or copy past Content-Length, even if it grows.
            remaining = self._remaining_bytes
            while remaining:
                data = source.read(min(64 * 1024, remaining))
                if not data:
                    break
                outputfile.write(data)
                remaining -= len(data)

    return functools.partial(_ReportHandler, directory=str(directory))


def _run_serve(args: argparse.Namespace) -> None:
    from http.server import ThreadingHTTPServer

    from ..cache_urls import external_cache_root

    if args.output_dir is None:
        raise SystemExit(
            "error: --output-dir is required (or set NEURALREPORT_OUTPUT_DIR)"
        )
    directory = Path(args.output_dir).expanduser()
    if not directory.is_dir():
        raise SystemExit(f"error: output dir does not exist: {directory}")

    watch_records = not args.no_build_index and args.refresh_interval > 0
    cache_root: Path | None = None
    last_success: _RecordSignature | None = None
    if watch_records:
        from .._utils import resolve_cache_dir

        try:
            cache_root = resolve_cache_dir(directory, args.cache_dir).resolve()
        except (OSError, RuntimeError, ValueError):
            pass  # A bad cache path must not prevent local serving.
    if not args.no_build_index:
        # Sample before building so a record arriving during the build is not missed.
        signature = _record_signature(directory, cache_root) if watch_records else None
        try:
            from ..index import build_index

            path = build_index(directory, args.cache_dir)
            last_success = signature
            print(f"Index rebuilt: {path}")
        except Exception as exc:  # noqa: BLE001 - never let index failure block serving
            logger.warning("Index generation failed: %s", exc)

    # Background refresh: open pages learn about newly finished reports.
    stop_event = threading.Event()
    if watch_records:
        threading.Thread(
            target=_watch_and_rebuild,
            args=(directory, args.cache_dir, args.refresh_interval, stop_event),
            kwargs={"cache_root": cache_root, "last_success": last_success},
            daemon=True,
        ).start()

    handler = _make_handler(directory, external_cache_root(directory, args.cache_dir))
    with ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        host, port = httpd.socket.getsockname()[:2]
        url_host = host if host not in ("0.0.0.0", "::") else "127.0.0.1"
        print(f"Serving {directory} at http://{url_host}:{port}/ (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping server.")
        finally:
            stop_event.set()
