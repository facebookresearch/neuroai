# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Redirect pages for moved docs pages.

``redirects`` in ``conf.py`` maps an old page to its new one, both as paths from the
docs root (``"neuralbench/paper_figures.html": "neuralbench/summary_figures.html"``).
After an HTML build, each old path that no real page took gets a small page that sends
the reader on, so links to the published site keep working.
"""

import posixpath
import typing as tp
from pathlib import Path

from sphinx.application import Sphinx

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page moved</title>
<link rel="canonical" href="{url}">
<meta http-equiv="refresh" content="0; url={url}">
<meta name="robots" content="noindex">
</head>
<body><p>This page has moved to <a href="{url}">{url}</a>.</p></body>
</html>
"""


def _write_redirects(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.format != "html":
        return
    out = Path(app.outdir)
    for old, new in app.config.redirects.items():
        path = out / old
        if path.exists():  # a real page at the old path wins
            continue
        url = posixpath.relpath(new, posixpath.dirname(old) or ".")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_PAGE.format(url=url), encoding="utf8")


def setup(app: Sphinx) -> dict[str, tp.Any]:
    app.add_config_value("redirects", {}, "html")
    app.connect("build-finished", _write_redirects)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
