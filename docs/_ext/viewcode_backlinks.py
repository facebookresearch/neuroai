# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Fix the ``[docs]`` links of the highlighted source pages (``_modules/``).

``sphinx.ext.viewcode`` builds each ``[docs]`` link from one module name per source
module (the first one it meets), so an object documented under another name, such as a
re-export (``neuralbench.main.Data`` defined in ``neuralbench.data``), gets a link to an
anchor that does not exist on its API page. After an HTML build, each such link is
pointed at the one anchor of its page that ends with the same object name
(``Data.prepare``); when there is none, or more than one, the link is left as is.
"""

import re
import typing as tp
from pathlib import Path

from sphinx.application import Sphinx

_BACKLINK = re.compile(
    r'(<div class="viewcode-block" id="([^"]+)">\s*<a class="viewcode-back" href=")'
    r'([^"#]+)#([^"]+)(")'
)
_ID = re.compile(r'\bid="([^"]+)"')


def _fix_backlinks(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.format != "html":
        return
    ids: dict[Path, set[str]] = {}

    def page_ids(page: Path) -> set[str]:
        if page not in ids:
            text = page.read_text(encoding="utf-8") if page.is_file() else ""
            ids[page] = set(_ID.findall(text))
        return ids[page]

    for source in (Path(app.outdir) / "_modules").rglob("*.html"):
        text = source.read_text(encoding="utf-8")

        def repl(match: re.Match[str]) -> str:
            name, href, anchor = match.group(2), match.group(3), match.group(4)
            known = page_ids((source.parent / href).resolve())
            if anchor in known:
                return match.group(0)
            # the same object, documented under another module name
            found = sorted(i for i in known if i.endswith("." + name))
            if len(found) != 1:
                return match.group(0)
            return f"{match.group(1)}{href}#{found[0]}{match.group(5)}"

        fixed = _BACKLINK.sub(repl, text)
        if fixed != text:
            source.write_text(fixed, encoding="utf-8")


def setup(app: Sphinx) -> dict[str, tp.Any]:
    app.connect("build-finished", _fix_backlinks)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
