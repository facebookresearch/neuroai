# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
import typing as tp
from pathlib import Path
from urllib.parse import urlsplit

from lxml import html

from . import _output, cache_urls

_MODULE_RE = re.compile(
    r"""(?:^|[;\n])\s*(?:import|export)\s+(?:[\w$\s{},*]+?\s+from\s+)?["']([^"']+)["']"""
)
_DYNAMIC_RE = re.compile(r"""\bimport\(\s*["']([^"']+)["']\s*\)""")
_CSS_RE = re.compile(
    r"""url\(\s*(?:"([^"]*)"|'([^']*)'|([^\s)'";]+))\s*\)|@import\s+["']([^"']+)["']"""
)


def _css_urls(text: str) -> tp.Iterator[str]:
    for match in _CSS_RE.finditer(re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)):
        yield next(value for value in match.groups() if value is not None)


def _module_urls(text: str) -> tp.Iterator[str]:
    for pattern in (_MODULE_RE, _DYNAMIC_RE):
        for match in pattern.finditer(text):
            url = match[1]
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            if not url.startswith(("./", "../", "/")):
                raise ValueError(f"Unresolved local module import {url!r}")
            yield url


def iter_urls(path: Path, root: Path) -> tp.Iterator[tuple[str, str]]:
    if path.suffix.lower() not in (".css", ".html", ".js", ".mjs", ".svg"):
        return
    with _output.open_existing_directory(root, path.parent) as directory_fd:
        content = _output.read_bytes_at(directory_fd, path.name)
    if path.suffix.lower() == ".css":
        yield from ((url, "resource") for url in _css_urls(content.decode("utf-8")))
        return
    if path.suffix.lower() in (".js", ".mjs"):
        yield from ((url, "module") for url in _module_urls(content.decode("utf-8")))
        return
    # repeated SVG IDs; dependency walk needs attributes, not an ID index
    parser = html.HTMLParser(huge_tree=True, collect_ids=False)
    document = html.fromstring(content, parser=parser)
    if parser.error_log:
        raise ValueError(
            f"Cannot parse serving dependencies in {path}: {parser.error_log}"
        )
    ids = {element.get("id") for element in document.iter() if element.get("id")}
    for element in document.iter():
        if not isinstance(element.tag, str):
            continue
        for attr in ("src", "href", "data-src", "data-url", "poster", "xlink:href"):
            url = element.get(attr)
            if url is not None:
                role = "resource"
                if element.tag == "a":
                    role = "navigation"
                    if attr == "href" and element.get("id") == "back-to-index":
                        role = "index-navigation"
                yield url, role
        yield from ((url, "resource") for url in _css_urls(element.get("style") or ""))
        config = (element.get("x-data") or "").strip()
        for factory in ("figureSwitch", "eventsBrowser"):
            if not config.startswith(factory + "("):
                continue
            if not config.endswith(")"):
                raise ValueError(f"Invalid {factory} dependency config in {path}")
            try:
                settings = json.loads(config[len(factory) + 1 : -1])
            except ValueError as error:
                raise ValueError(
                    f"Invalid {factory} dependency config in {path}"
                ) from error
            if not isinstance(settings, dict):
                raise ValueError(f"Invalid {factory} dependency config in {path}")
            if factory == "eventsBrowser":
                manifest = settings.get("manifest", {})
                if not isinstance(manifest, dict):
                    raise ValueError(f"Invalid events manifest in {path}")
                for timelines in manifest.values():
                    if not isinstance(timelines, list):
                        raise ValueError(
                            f"Invalid timeline list in events manifest in {path}"
                        )
                    for timeline in timelines:
                        if not isinstance(timeline, dict) or not isinstance(
                            timeline.get("url"), str
                        ):
                            raise ValueError(
                                f"Invalid timeline entry in events manifest in {path}"
                            )
                        yield timeline["url"], "resource"
                continue
            extensions = set()
            if settings.get("swapTarget") in ids:
                extensions.add(settings.get("swapExt", ""))
            if settings.get("dlBtn") in ids or settings.get("copyBtn") in ids:
                extensions.add(settings.get("toolbarExt", ".svg"))
            for option in element.xpath(".//option[@value]"):
                for extension in extensions:
                    if extension not in (".html", ".svg"):
                        raise ValueError(
                            f"Invalid figure extension {extension!r} in {path}"
                        )
                    base = settings.get("base")
                    if not isinstance(base, str):
                        raise ValueError(f"Invalid figure directory URL in {path}")
                    url = cache_urls.figure_asset_url(
                        base, option.get("value") + extension
                    )
                    yield url, "resource"
    for script in document.xpath('//script[not(@src) and @type="module"]'):
        yield from ((url, "module") for url in _module_urls(script.text or ""))
    for style in document.xpath("//style"):
        yield from ((url, "resource") for url in _css_urls(style.text or ""))
