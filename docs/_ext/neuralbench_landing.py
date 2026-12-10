# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""``.. neuralbench-landing::``: the interactive NeuralBench landing page, embedded in a page.

The page itself lives in ``docs/scripts/landing/site`` (``index.html``, ``nb-landing.js``,
``nb-landing.css``), where it is also viewed standalone: the directive reads it at build time
and does not copy it. It embeds the theme button and the content of ``<main>``, scopes
``nb-landing.css`` under ``#nb-landing`` so that it leaves the theme's styles alone, and loads the data that ``docs/scripts/landing/publish_docs.py`` splits into
``docs/_static/landing/data-*.json`` and ``sensors-*.json``. The loader points the page's
documentation links at the local pages and calls ``NBLanding.init`` once the data is in.
"""

import hashlib
import json
import posixpath
import re
import shutil
import typing as tp
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

DOCS = Path(__file__).resolve().parents[1]
SITE = DOCS / "scripts" / "landing" / "site"
DATA = DOCS / "_static" / "landing"
SCOPE = "#nb-landing"
PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@3.0.1/plotly.min.js"
# its Subresource Integrity hash (= npm plotly.js-dist-min@3.0.1 plotly.min.js); pack.py checks the same
PLOTLY_SRI = "sha384-8cEu0XVLh4s92OG4Ua4ZS75MN//b+0KqyCrhQqaXgHMVHnKC3DNVhwUyH5spa1J2"
# the page takes the width of the hidden table of contents, and shows its own title
PAGE_CSS = """<style>
.content:has(#nb-landing) { width: 100% !important; max-width: none !important; }
.article-container:has(#nb-landing) { max-width: 1280px; }
article:has(#nb-landing) > section > h1:first-child { display: none; }
#nb-landing [hidden] { display: none !important; }
/* the page has its own headings (kicker, size): no gradient text, bar, underline or dot of the docs' article h1 / h2 / h3 */
#nb-landing h1, #nb-landing h2, #nb-landing h3 { padding-left: 0; border: 0; background: none !important; -webkit-text-fill-color: currentColor !important; color: inherit !important; }
#nb-landing h1::before, #nb-landing h1::after, #nb-landing h2::before, #nb-landing h3::before { content: none !important; }
/* phones and tablets: the theme scrolls .content (sticky needs it visible) and keeps its own header on top, so the section bar sticks just under it */
@media (max-width: 63em) {
  .content:has(#nb-landing) { overflow: visible !important; box-sizing: border-box; }
  #nb-landing .pagenav { top: var(--header-height) !important; }
  #nb-landing section, #nb-landing header.hero { scroll-margin-top: calc(var(--header-height) + 56px) !important; }
}
</style>"""


def _blocks(css: str) -> tp.Iterator[tuple[str, str | None]]:
    """Top-level ``(prelude, block)`` pairs of *css*; *block* is None for ``@import ...;``. Assumes no brace inside a
    CSS string (``content: "{"``): true of nb-landing.css."""
    i, depth, start, prelude = 0, 0, 0, ""
    while i < len(css):
        char = css[i]
        if char == "{":
            if depth == 0:
                prelude, start = css[start:i].strip(), i + 1
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                yield prelude, css[start:i]
                start = i + 1
        elif char == ";" and depth == 0:
            yield css[start:i].strip(), None
            start = i + 1
        i += 1


def _split_selectors(prelude: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, char in enumerate(prelude):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(prelude[start:i])
            start = i + 1
    return [p.strip() for p in [*parts, prelude[start:]] if p.strip()]


_THEME = re.compile(r"^((?:html|:root)?(?:\[data-nb-theme[^\]]*\])*)\s*(.*)$", re.DOTALL)


def _scope_selector(selector: str) -> str:
    """Prefix *selector* with the scope; ``body`` and ``main`` become the scope itself,
    and the variable sets keyed on ``<html>`` (``:root``, ``[data-nb-theme]``) stay put."""
    match = _THEME.match(selector)
    assert match is not None
    theme, rest = match.groups()
    if not rest:
        return selector
    if re.match(r"(body|main)\b", rest):
        rest = SCOPE + rest[4:]
    else:
        rest = f"{SCOPE} {rest}"
    return f"{theme} {rest}" if theme else rest


def scope_css(css: str) -> str:
    """*css* with every rule restricted to the ``#nb-landing`` container."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    out = []
    for prelude, block in _blocks(css):
        if block is None:
            out.append(f"{prelude};")
        elif prelude.startswith(("@media", "@supports", "@container")):
            out.append(f"{prelude} {{\n{scope_css(block)}\n}}")
        elif prelude.startswith("@"):
            out.append(f"{prelude} {{{block}}}")
        else:
            selectors = ", ".join(_scope_selector(s) for s in _split_selectors(prelude))
            out.append(f"{selectors} {{{block}}}")
    return "\n".join(out) + "\n"


def _markup(html: str) -> tuple[str, str]:
    """``(head_scripts, body)`` of the standalone page: its inline ``<head>`` scripts, and
    its ``<body>`` without script tags, ``<main>`` turned into a ``div.nb-main``."""
    head = html.split("<body", 1)[0]
    inline = "".join(re.findall(r"<script>.*?</script>", head, flags=re.DOTALL))
    body = html.split("<body", 1)[1].split(">", 1)[1].rsplit("</body>", 1)[0]
    body = re.sub(r"<script\b[^>]*>.*?</script>", "", body, flags=re.DOTALL)
    body = re.sub(r"<main\b[^>]*>", '<div class="nb-main">', body)
    return inline, body.replace("</main>", "</div>")


def _version() -> str:
    """A hash of the page's files and data: appended to their URLs so a browser never mixes two builds' files."""
    h = hashlib.sha256()
    for path in sorted(
        [SITE / "index.html", SITE / "nb-landing.js", SITE / "nb-landing.css"]
        + [p for p in DATA.rglob("*") if p.is_file()]
    ):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def _loader(static: str, docs_base: str, version: str) -> str:
    files = {
        kind: sorted(p.name for p in DATA.glob(f"{kind}-*.json"))
        for kind in ("data", "sensors")
    }
    if not files["data"]:
        raise FileNotFoundError(
            f"no data-*.json in {DATA}: run docs/scripts/landing/publish_docs.py"
        )
    hero = sorted(p.name for p in (DATA / "hero").glob("*") if p.is_file())
    media = sorted(p.name for p in (DATA / "media").glob("*") if p.is_file())
    config = json.dumps(
        {
            "base": static,
            "docs": docs_base,
            "v": version,
            "hero": hero,
            "media": media,
            **files,
        }
    )
    return f"""<script src="{PLOTLY}" integrity="{PLOTLY_SRI}" crossorigin="anonymous" charset="utf-8"></script>
<script>
(function () {{
  var C = {config}, SENSORS = "nb-landing://sensors";  // a URL no real request uses
  // a part file is a list of [path, value]: the value at that path of the data object
  function load(files) {{
    return Promise.all(files.map(function (f) {{
      return fetch(C.base + f + "?v=" + C.v).then(function (r) {{ if (!r.ok) throw new Error(f + ": HTTP " + r.status); return r.json(); }});
    }})).then(function (chunks) {{
      var out = {{}};
      chunks.forEach(function (chunk) {{ chunk.forEach(function (p) {{
        var path = p[0], o = out;
        if (!path.length) {{ Object.assign(out, p[1]); return; }}
        for (var i = 0; i < path.length - 1; i++) o = o[path[i]] = o[path[i]] || {{}};
        o[path[path.length - 1]] = p[1];
      }}); }});
      return out;
    }});
  }}
  // the page fetches meta.sensors_file when its 3D tab opens
  var realFetch = window.fetch.bind(window);
  window.fetch = function (url, opts) {{
    if (url !== SENSORS) return realFetch(url, opts);
    return load(C.sensors).then(function (s) {{ return new Response(JSON.stringify(s), {{ headers: {{ "Content-Type": "application/json" }} }}); }});
  }};
  // the page's pictures (publish_docs.py copies them): an intro video by file name, the busts and pictograms as media/<name>
  if (C.hero.length || C.media.length) {{
    window.NB_HERO_MEDIA = {{}};
    C.hero.forEach(function (f) {{ window.NB_HERO_MEDIA[f] = C.base + "hero/" + f + "?v=" + C.v; }});
    C.media.forEach(function (f) {{ window.NB_HERO_MEDIA["media/" + f] = C.base + "media/" + f + "?v=" + C.v; }});
  }}
  load(C.data).then(function (data) {{
    data.meta.docs_base = C.docs;
    data.meta.sensors_file = SENSORS;
    data.meta.embedded = true;
    window.NB_LANDING_DATA = data;
    var s = document.createElement("script");
    s.src = C.base + "nb-landing.js?v=" + C.v;
    // loaded after DOMContentLoaded, so the page's own start-up handler never runs
    s.onload = function () {{ if (document.readyState !== "loading") window.NBLanding.init(data); }};
    document.body.appendChild(s);
  }}).catch(function (e) {{
    console.error("NeuralBench landing page:", e);
    document.getElementById("nb-landing").insertAdjacentHTML("afterbegin",
      '<p class="nb-load-error">The interactive results could not be loaded.</p>');
  }});
}})();
</script>"""


class NeuralbenchLanding(SphinxDirective):
    """``.. neuralbench-landing::`` with ``:docs-root:`` (default: this page's folder)."""

    has_content = False
    option_spec = {"docs-root": str}

    def run(self) -> list[nodes.Node]:
        index = SITE / "index.html"
        for path in (
            index,
            *DATA.glob("*.json"),
            *DATA.glob("hero/*"),
            *DATA.glob("media/*"),
        ):
            self.env.note_dependency(str(path))
        page_dir = posixpath.dirname(self.env.docname)
        to_root = "../" * (page_dir.count("/") + 1) if page_dir else ""
        root = self.options.get("docs-root", page_dir)
        docs_base = posixpath.relpath(root or ".", page_dir or ".")
        docs_base = "" if docs_base == "." else docs_base + "/"
        static = f"{to_root}_static/landing/"
        inline, body = _markup(index.read_text(encoding="utf8"))
        version = _version()
        html = (
            f'{PAGE_CSS}\n<link rel="stylesheet" href="{static}nb-landing.css?v={version}">\n'
            f'{inline}\n<div id="nb-landing">{body}</div>\n'
            f"{_loader(static, docs_base, version)}"
        )
        return [nodes.raw("", html, format="html")]


def _write_assets(app: Sphinx, exception: Exception | None) -> None:
    """The page's script, and its stylesheet scoped to ``#nb-landing``, into ``_static``."""
    if exception is not None or app.builder.format != "html":
        return
    out = Path(app.outdir) / "_static" / "landing"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SITE / "nb-landing.js", out / "nb-landing.js")
    css = scope_css((SITE / "nb-landing.css").read_text(encoding="utf8"))
    (out / "nb-landing.css").write_text(css, encoding="utf8")


def setup(app: Sphinx) -> dict[str, tp.Any]:
    app.add_directive("neuralbench-landing", NeuralbenchLanding)
    # before conf.py's own build-finished checks (priority 500)
    app.connect("build-finished", _write_assets, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
