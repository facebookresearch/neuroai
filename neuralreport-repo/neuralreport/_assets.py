# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load the report's static JS/CSS assets shipped as package data.

The source lives in real ``.js`` / ``.css`` files under ``neuralreport/static/``
(for syntax highlighting, linting, and clean diffs).  CSS is read as text and
inlined into the report/index ``<style>`` tags at render time.  The interactive
JavaScript is shipped as **ES modules**: :func:`write_static_bundle` copies the
module files into a ``_static/`` directory colocated with the report/index HTML,
which reference them via ``<script type="module" src="_static/...">`` (see
:mod:`neuralreport.template` / :mod:`neuralreport.index`).  ``events_browser.js``
is one of these modules: its ``eventsBrowser`` factory is registered with Alpine
via ``Alpine.data()`` in ``report.js``, and each Events section mounts one
instance with ``x-data="eventsBrowser(...)"`` (on a jQuery-free DataTables 3 core
plus Select 4).
"""

import base64
import hashlib
import json
import os
import re
import stat
from functools import cache, lru_cache
from http.client import HTTPException
from importlib import resources
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener

from . import _export_style, _output
from ._utils import shared_umask
from ._wording import wording

#: Directory (colocated with the report/index HTML) the served ES modules are
#: copied into.  Referenced by the HTML shells via ``_static/<file>.js``.
STATIC_DIR_NAME = "_static"

#: The ES module files served from ``<served_root>/_static/`` and referenced by
#: the report/index HTML.  CSS is inlined into the ``<style>`` tag (read via
#: :func:`read_static`) rather than served, so it is intentionally excluded here.
STATIC_MODULE_FILES: tuple[str, ...] = (
    "dom_utils.js",
    "ui.js",
    "figure_switch.js",
    # Legacy: only already-generated reports reference it.  See the module.
    "grand_average_toggle.js",
    "index_app.js",
    "events_browser.js",
    "export_alpine.js",
    "report.js",
    "task_tabs.js",
    "index.js",
    "single_file_export.js",
)

# Pin the same release for the live page and both exporters.
ALPINE_CDN = "https://cdn.jsdelivr.net/npm/alpinejs@3.14.1/dist/cdn.min.js"
_ALPINE_SHA256 = "358d9afbb1ab5befa2f48061a30776e5bcd7707f410a606ba985f98bc3b1c034"
_ALPINE_LICENSE_URL = (
    "https://raw.githubusercontent.com/alpinejs/alpine/"
    "b4fa14e49d8175fc29b6e8a46f4e016d741b75a4/LICENSE.md"
)
_ALPINE_LICENSE_SHA256 = (
    "5f05c4925dd3edf049a70b4b403ac0dd43b20f72501d9359911ddd25d5ac657d"
)
EXPORT_MESSAGES_FILE = "export_messages.js"

#: Concatenation order for that bundle: dependencies before the entry module.
#: Function declarations hoist, but top-level ``const``\ s do not, so the order
#: is load-bearing.  ``events_browser.js`` is absent by design -- the export
#: drops the events section, so ``export_chrome.js`` stands in for ``report.js``
#: as an entry module that never references it.
_EXPORT_BUNDLE_ORDER: tuple[str, ...] = (
    "dom_utils.js",
    "figure_switch.js",
    "grand_average_toggle.js",
    "ui.js",
    "export_chrome.js",
)

#: Our modules' ``import``\ s are all single-line and resolve to siblings in the
#: bundle, so concatenation makes every imported name a plain top-level binding
#: and the statements themselves have to go (a classic ``<script>`` rejects
#: them).  ``export`` is stripped for the same reason.  Both are anchored to the
#: line start, and :func:`bundle_export_chrome`'s test asserts nothing survives.
_ES_IMPORT_RE = re.compile(r"^import\s[^;\n]*;[ \t]*\n", re.MULTILINE)
_ES_EXPORT_RE = re.compile(r"^export\s+(?=function|const|let|var|class)", re.MULTILINE)


@cache
def read_static(name: str) -> str:
    """Return the text of a static asset shipped under ``neuralreport/static``.

    Parameters
    ----------
    name : str
        Filename relative to the ``static`` directory, e.g. ``"report.css"``.

    Returns
    -------
    str
        The file's UTF-8 text contents.  Results are cached since the assets
        are immutable package data read repeatedly across many reports.
    """
    return (
        resources.files("neuralreport")
        .joinpath("static", name)
        .read_text(encoding="utf-8")
    )


@lru_cache(maxsize=1)
def neuralreport_icon_uri() -> str:
    """Return the existing NeuralReport icon for inline branding and favicons."""
    icon = resources.files("neuralreport").joinpath("static", "neuralreport.ico")
    encoded = base64.b64encode(icon.read_bytes()).decode("ascii")
    return f"data:image/x-icon;base64,{encoded}"


@lru_cache(maxsize=1)
def favicon_links() -> str:
    """Embed the package icons so reports and standalone exports need no fetch."""
    assets = resources.files("neuralreport").joinpath("static")
    links = []
    for relation, name, mime, sizes in (
        ("icon", "neuralreport.ico", "image/x-icon", ""),
        (
            "apple-touch-icon",
            "neuralreport-apple-touch-icon-180.png",
            "image/png",
            "180x180",
        ),
    ):
        if name == "neuralreport.ico":
            uri = neuralreport_icon_uri()
        else:
            encoded = base64.b64encode(assets.joinpath(name).read_bytes()).decode("ascii")
            uri = f"data:{mime};base64,{encoded}"
        size_attr = f' sizes="{sizes}"' if sizes else ""
        links.append(f'<link rel="{relation}" type="{mime}"{size_attr} href="{uri}">')
    return "\n".join(links)


@lru_cache(maxsize=1)
def bundle_export_chrome() -> str:
    """Return the page chrome as one classic script, for inlining in an export.

    The chrome ships as ES modules that import each other by relative URL, which
    a single-file export cannot honour: there is no ``_static/`` next to it to
    resolve them against.  Concatenating the modules in dependency order and
    dropping the now-redundant ``import``/``export`` statements turns them into
    one script that runs from an inline ``<script>`` tag.

    Returns
    -------
    str
        The concatenated source, each module preceded by a comment naming it so
        the inlined blob stays readable in an exported file's view-source.
    """
    parts = []
    for name in _EXPORT_BUNDLE_ORDER:
        src = _ES_EXPORT_RE.sub("", _ES_IMPORT_RE.sub("", read_static(name)))
        parts.append(f"/* ---- {name} ---- */\n{src.strip()}\n")
    return "\n".join(parts)


def write_static_bundle(served_root: str | Path) -> Path:
    """Copy the served ES module files into ``<served_root>/_static/``.

    Both public entry points that emit HTML referencing ``_static/`` call this so
    each is self-sufficient: :func:`neuralreport.report.generate_report` (per
    report) and :func:`neuralreport.index.build_index`.  A runner batch therefore
    asks to write the same bundle once per report plus once for the index, all
    into the same served root. Atomic no-follow writes are memoized by the root
    and static directory identities, so repeated calls avoid redundant writes
    while a replaced directory is checked again.

    The report/index HTML references these via
    ``<script type="module" src="_static/...">``.

    Parameters
    ----------
    served_root : str or Path
        Directory served over HTTP (where ``index.html`` / ``.cache`` live); the
        ``_static/`` dir is created directly under it.

    Returns
    -------
    Path
        The ``_static/`` directory that was written.
    """
    root = Path(os.path.abspath(Path(served_root).expanduser()))
    with shared_umask(root), _output.open_output_directory(Path(root.anchor), root) as fd:
        static_fd = _output.open_child_directory(fd, STATIC_DIR_NAME)
        try:
            root_stat = os.fstat(fd)
            static_stat = os.fstat(static_fd)
            _validate_bundle_entries(static_fd)
            return _write_static_bundle_once(
                root,
                (root_stat.st_dev, root_stat.st_ino),
                (static_stat.st_dev, static_stat.st_ino),
            )
        finally:
            os.close(static_fd)


@cache
def export_page_style() -> str:
    return "".join(
        read_static(name)
        for name in ("report.css", "brand.css", "plot_size.css", "task_tabs.css")
    )


_SCRIPT_END = re.compile(r"</script", re.IGNORECASE)


def _inline_script(source: str) -> str:
    return _SCRIPT_END.sub(lambda match: match[0].replace("/", r"\/"), source)


class _NoAlpineRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch_verified_alpine_asset(url: str, sha256: str, label: str, limit: int) -> str:
    try:
        with build_opener(_NoAlpineRedirect).open(url, timeout=10) as response:
            payload = response.read(limit + 1)
    except (OSError, ValueError, HTTPException) as exc:
        raise RuntimeError(
            f"Could not download {label} for single-file export. "
            f"Check access to {url} and retry."
        ) from exc
    if len(payload) > limit:
        raise RuntimeError(f"{label} exceeds the {limit}-byte download limit.")
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise RuntimeError(f"{label} failed its integrity check; no export was written.")
    return payload.decode("utf-8")


@cache
def export_alpine() -> str:
    """Fetch and verify Alpine and its MIT notice on demand."""
    source = _fetch_verified_alpine_asset(
        ALPINE_CDN, _ALPINE_SHA256, "Alpine.js", 128 * 1024
    )
    notice = _fetch_verified_alpine_asset(
        _ALPINE_LICENSE_URL, _ALPINE_LICENSE_SHA256, "The Alpine.js MIT notice", 8 * 1024
    )
    return _inline_script(f"/*!\n{notice}*/\n{source}")


@cache
def export_scripts() -> tuple[str, str]:
    """Return the first-party scripts; loading static assets never fetches Alpine."""
    tabs = _ES_EXPORT_RE.sub("", _ES_IMPORT_RE.sub("", read_static("task_tabs.js")))
    return _inline_script(bundle_export_chrome()), _inline_script(tabs)


def _asset_pin(url: str, sha256: str) -> dict[str, str]:
    return {
        "url": url,
        "integrity": "sha256-" + base64.b64encode(bytes.fromhex(sha256)).decode("ascii"),
    }


@cache
def _browser_export_module() -> str:
    export_assets = json.dumps(
        {
            "stylesheet": export_page_style(),
            "scripts": export_scripts(),
            "alpine": {
                "script": _asset_pin(ALPINE_CDN, _ALPINE_SHA256),
                "license": _asset_pin(_ALPINE_LICENSE_URL, _ALPINE_LICENSE_SHA256),
            },
            "styleProperties": _export_style.STYLE_PROPERTIES,
            "styleValuePattern": _export_style.STYLE_VALUE_PATTERN,
        }
    ).replace("<", "\\u003c")
    return f"const exportAssets = {export_assets};\n" + read_static(
        "single_file_export.js"
    )


def static_bundle_contents() -> dict[str, str]:
    """The served modules and export support, shared by both output writers."""
    written = {name: read_static(name) for name in STATIC_MODULE_FILES}
    written["single_file_export.js"] = _browser_export_module()
    messages = json.dumps(wording("export", "messages"), ensure_ascii=True).replace(
        "<", "\\u003c"
    )
    written[EXPORT_MESSAGES_FILE] = f"export const messages = {messages};\n"
    return written


def _validate_bundle_entries(directory_fd: int) -> None:
    for name in static_bundle_contents():
        try:
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"Static asset {name!r} must be a regular file, not a symlink"
            )


def _write_static_bundle_at(root_fd: int) -> None:
    static_fd = _output.open_child_directory(root_fd, STATIC_DIR_NAME)
    try:
        _validate_bundle_entries(static_fd)
        for name, text in static_bundle_contents().items():
            _output.write_text_at(static_fd, name, text)
    finally:
        os.close(static_fd)


@cache
def _write_static_bundle_once(
    served_root: Path, root_identity: tuple[int, int], static_identity: tuple[int, int]
) -> Path:
    """Atomically write each module once per pinned root/static directory pair."""
    dest = served_root / STATIC_DIR_NAME
    with (
        shared_umask(served_root),
        _output.open_existing_directory(Path(served_root.anchor), served_root) as fd,
    ):
        static_fd = _output.open_child_directory(fd, STATIC_DIR_NAME)
        try:
            root_info, static_info = os.fstat(fd), os.fstat(static_fd)
            if (root_info.st_dev, root_info.st_ino) != root_identity or (
                static_info.st_dev,
                static_info.st_ino,
            ) != static_identity:
                raise ValueError("Static output directory changed during publication")
            _write_static_bundle_at(fd)
        finally:
            os.close(static_fd)
    return dest
