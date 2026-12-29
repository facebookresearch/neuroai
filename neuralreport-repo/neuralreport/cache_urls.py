# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve exca cache entries to servable, report-relative URLs.

The report links directly to the files exca already wrote into the cache
(per-timeline event parquet, rendered figures) instead of copying them next to
the HTML.

exca's public ``CacheDict`` API loads *values* (e.g. a DataFrame), not the
on-disk path backing a key, so there is no public way to ask "where is this
entry's file?".  :func:`cache_entry_path` therefore reads the path exca
recorded for the entry; keeping that read in one place is the only spot in the
package that touches an exca internal.

:func:`cache_relative_url` enforces the servability invariant: a relative URL
only resolves in the browser when the target is reachable under the directory
that is served over HTTP.  A cache colocated under the output dir (the default
``<output>/.cache``) is linked to directly.  A cache living elsewhere (e.g. a
sibling ``NEURALREPORT_CACHE_DIR``) is linked to under the virtual
:data:`CACHE_URL_PREFIX`, which :func:`served_path` maps back to the cache:
``neuralreport serve`` serves it from there, and ``neuralreport export`` places
the files at that path so the exported tree is plain static files.
"""

from __future__ import annotations

import os
import re
import typing as tp
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from . import _utils, cache_graph

if tp.TYPE_CHECKING:
    from exca.cachedict import CacheDict

#: Virtual folder under the served root that stands for a cache living outside
#: it: ``<served_root>/_cache/<rel>`` is ``<cache_root>/<rel>``.
CACHE_URL_PREFIX = "_cache"

type _CacheTops = frozenset[str] | tp.Callable[[], frozenset[str]]


def external_cache_root(
    served_root: str | Path, cache_dir: str | Path | None = None
) -> Path | None:
    """Return only an explicitly configured cache outside the served tree.

    An implicit colocated default must not grant readers a second trusted root.
    """
    configured = (
        cache_dir if cache_dir is not None else os.environ.get("NEURALREPORT_CACHE_DIR")
    )
    if configured is None or configured == "":
        return None
    cache = Path(configured).expanduser().resolve()
    root = Path(served_root).expanduser().resolve()
    return None if cache.is_relative_to(root) else cache


def _external_cache_tops(
    record: tp.Any, report_path: Path, served_root: Path, cache_root: Path
) -> frozenset[str]:
    try:
        if not isinstance(record, dict) or not isinstance(record.get("index"), dict):
            raise ValueError(f"{report_path.name}: expected an indexed report record")
        try:
            recorded_path = _utils.contained_path(
                served_root, record["index"].get("report")
            )
        except (OSError, RuntimeError, ValueError):
            recorded_path = None
        if recorded_path != report_path or report_path.suffix != ".html":
            raise ValueError(
                f"{report_path.name}: source record does not identify this report"
            )
        if cache_graph.record_cache_root(record) != cache_graph.cache_root_id(cache_root):
            raise ValueError(
                f"{report_path.name}: source cache identity does not match the configured external cache"
            )
        tops = record["cache_deps"].get("top_level")
        if not isinstance(tops, list) or any(
            not isinstance(top, str)
            or top in ("", ".", "..")
            or Path(top).name != top
            or "\\" in top
            or any(ord(char) < 32 or ord(char) == 127 for char in top)
            for top in tops
        ):
            raise ValueError(
                f"{report_path.name}: cache_deps.top_level must list cache directory names"
            )
        return frozenset(tops)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot verify external cache authority: {exc}") from exc


def cache_entry_path(cache_dict: CacheDict[tp.Any], key: str) -> Path:
    """Return the absolute on-disk path backing a cache *key*.

    exca exposes no public way to map a key to its file (indexing a
    ``CacheDict`` returns the *loaded value*, not a path), so this reads the
    relative path exca recorded for the entry
    (``CacheDict._key_info[key].content["filename"]``) and joins it to the
    cache folder.  This function is the single place in the package that reaches
    into that internal, so the rest of the code stays on exca's public API.

    Parameters
    ----------
    cache_dict : CacheDict
        The exca cache dict (e.g. the study's per-timeline loader cache or a
        figure ``MapInfra.cache_dict``).  Its ``folder`` must be set and the
        *key* must be present (call ``cache_dict.keys()`` first).
    key : str
        A cache key as returned by ``cache_dict.keys()``.

    Returns
    -------
    Path
        Absolute, resolved path to the entry's data file or directory.
    """
    folder = cache_dict.folder
    if folder is None:
        raise ValueError("cache_dict.folder must be set to resolve a cache entry path")
    content = cache_dict._key_info[key].content
    return (Path(folder) / content["filename"]).resolve()


def cache_relative_url(
    target: str | Path,
    report_dir: str | Path,
    served_root: str | Path,
    cache_root: str | Path | None = None,
) -> str | None:
    """Return a posix relative URL from *report_dir* to *target*, if servable.

    A relative URL embedded in the report HTML only resolves in the browser
    when *target* is reachable under the HTTP-served root.  A *target* under
    *served_root* is linked to directly; one under a *cache_root* outside it is
    linked to through the virtual :data:`CACHE_URL_PREFIX` (see
    :func:`served_path`).  Anything else is not servable, so this returns
    ``None`` and the caller decides how to fail (the report pipeline raises).

    Parameters
    ----------
    target : str or Path
        Absolute (or resolvable) path to a cache file or directory.
    report_dir : str or Path
        Directory the report HTML lives in (the base for the relative URL).
    served_root : str or Path
        Directory expected to be served over HTTP.
    cache_root : str or Path or None
        The cache *target* belongs to, when it may live outside *served_root*.

    Returns
    -------
    str or None
        A percent-encoded relative URL, or ``None`` when not servable.
    """
    target = Path(target).resolve()
    report_dir = Path(report_dir).resolve()
    served_root = Path(served_root).resolve()
    if not target.is_relative_to(served_root):
        if cache_root is None:
            return None
        cache = Path(cache_root).resolve()
        if not target.is_relative_to(cache):
            return None
        target = served_root / CACHE_URL_PREFIX / target.relative_to(cache)
    if not report_dir.is_relative_to(served_root):
        return None
    relative = Path(os.path.relpath(target, report_dir)).as_posix()
    encoded = _quote_asset_path(relative)
    if encoded is None:
        raise ValueError(f"Cannot encode an unambiguous local asset path: {relative!r}")
    return encoded


# Older readers also check decoded forms, so literal percent escapes are ambiguous.
_ASSET_PATH_INVALID = re.compile(r"[\\\x00-\x1f\x7f]|%[a-f0-9]{2}", re.IGNORECASE)


def _quote_asset_path(path: str) -> str | None:
    if _ASSET_PATH_INVALID.search(path):
        return None
    if ":" in path.split("/", 1)[0]:
        path = "./" + path
    return quote(path, safe="/")


def is_figure_filename(name: str) -> bool:
    return (
        bool(name)
        and name not in {".", ".."}
        and "/" not in name
        and not _ASSET_PATH_INVALID.search(name)
    )


def figure_asset_url(base: str, filename: str) -> str:
    """Append a literal filename to a report-relative figure directory URL."""
    if not is_figure_filename(filename):
        raise ValueError(f"Invalid figure filename: {filename!r}")
    if _asset_url_path(base) is None:
        raise ValueError(f"Invalid local figure directory URL: {base!r}")
    return f"{base}/{quote(filename, safe='')}"


def _asset_url_path(url: str) -> str | None:
    if re.search(r"[\x00-\x1f\x7f]|%(?:2f|5c)", url, re.IGNORECASE) or "\\" in url:
        return None
    try:
        parts = urlsplit(url)
        path = unquote(parts.path, errors="strict")
    except ValueError:
        return None
    if (
        parts.scheme
        or parts.netloc
        or parts.query
        or parts.fragment
        or not path
        or path.startswith("/")
        or _ASSET_PATH_INVALID.search(path)
    ):
        return None
    return path


def resolve_cache_url(
    url: str,
    report_dir: Path,
    served_root: str | Path,
    cache_root: str | Path | None = None,
) -> Path | None:
    """Decode a report-relative asset URL once and resolve it under its served root."""
    path = _asset_url_path(url)
    return served_path(report_dir / path, served_root, cache_root) if path else None


def served_path(
    path: str | Path,
    served_root: str | Path,
    cache_root: str | Path | None = None,
) -> Path | None:
    """Map a *path* in the served tree to the on-disk file it serves.

    The inverse of :func:`cache_relative_url` for readers of report URLs (the
    single-file exporter, treeshake): ``<served_root>/_cache/<rel>`` maps to
    ``<cache_root>/<rel>`` when a *cache_root* is given, and any other path
    under *served_root* maps to itself.  *path* is normalised lexically first
    (``..`` collapsed, as a browser does to a URL), then resolved; a result
    outside its root -- a ``..`` or symlink escape -- returns ``None``.
    """
    lexical = Path(os.path.abspath(Path(path).expanduser()))
    roots = {Path(os.path.abspath(served_root)), Path(served_root).resolve()}
    rel = next((lexical.relative_to(r) for r in roots if lexical.is_relative_to(r)), None)
    if rel is None:
        return None
    base = Path(served_root).resolve()
    if cache_root is not None and rel.parts[:1] == (CACHE_URL_PREFIX,):
        base = Path(cache_root).expanduser().resolve()
        rel = Path(*rel.parts[1:])
    resolved = (base / rel).resolve()
    return resolved if resolved.is_relative_to(base) else None
