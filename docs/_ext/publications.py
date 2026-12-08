# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import itertools
import re
import typing as tp
from pathlib import Path

import jinja2
import yaml
from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

FIELDS = {"title", "authors", "venue", "date", "url"}
UPCOMING_FIELDS = {"upcoming", "date", "feature"}
FEATURE_FIELDS = {"name", "kicker", "pitch", "facts"}
MEDIA_FIELDS = {"media", "media_size", "media_style", "alt"}
MEDIA_URL = "https://dl.fbaipublicfiles.com/neuroai/site-media/"


def slug(text: str, words: int = 6) -> str:
    return "-".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split()[:words])


def load(path: Path) -> list[dict[str, tp.Any]]:
    """The checked entries, newest first (equal dates keep the file's order)."""
    entries = yaml.safe_load(path.read_text("utf8"))
    for e in entries:
        where = f"{path.name}: {e.get('title') or e['feature']['name']!r}"
        fields, optional = (
            (UPCOMING_FIELDS, set()) if e.get("upcoming") else (FIELDS, {"feature"})
        )
        assert fields <= set(e) <= fields | optional, (
            f"{where}: needs {sorted(fields)}, got {sorted(e)}"
        )
        assert re.fullmatch(r"\d{4}(-\d{2}){0,2}", e["date"]), (
            f"{where}: date {e['date']!r} not YYYY[-MM[-DD]]"
        )
        if (f := e.get("feature")) is not None:
            optional = set() if e.get("upcoming") else {"links"}  # unreleased: no links
            optional |= MEDIA_FIELDS | {"blog_title"}
            assert FEATURE_FIELDS <= set(f) <= FEATURE_FIELDS | optional, (
                f"{where}: feature needs {sorted(FEATURE_FIELDS)}, optionally {sorted(optional)}; got {sorted(f)}"
            )
            if "media" in f:
                assert MEDIA_FIELDS <= set(f), (
                    f"{where}: media needs {sorted(MEDIA_FIELDS)}, got {sorted(f)}"
                )
                assert f["media_style"] in ("dark", "light", "photo"), (
                    f"{where}: media_style {f['media_style']!r} not dark, light or photo"
                )
                size = f["media_size"]
                assert len(size) == 2 and min(size) > 0, (
                    f"{where}: media_size {size} not [w, h]"
                )
                f["src"] = MEDIA_URL + f["media"]
                f["poster"] = re.sub(r"\.mp4$", ".poster.webp", f["src"])
            if "blog_title" in f:
                assert "Blog" in (f.get("links") or {}), (
                    f"{where}: blog_title without a Blog link"
                )
        e["anchor"] = "k-" + slug(f["name"]) if f else "p-" + slug(e["title"])
        e["year"] = "Next" if e.get("upcoming") else e["date"][:4]
    anchors = [e["anchor"] for e in entries]
    dup = {a for a in anchors if anchors.count(a) > 1}
    assert not dup, f"{path.name}: duplicate anchors {sorted(dup)}"
    return sorted(entries, key=lambda e: e["date"], reverse=True)


class Publications(SphinxDirective):
    """``.. publications:: <yaml>``: key-paper strip, then every paper by year;
    with ``:latest: N``, the N latest released key papers as cards;
    with ``:blog:``, the blog posts of the key papers that give a ``blog_title``."""

    required_arguments = 1
    option_spec = {"latest": directives.positive_int, "blog": directives.flag}

    def run(self) -> list[nodes.Node]:
        path = Path(self.env.srcdir) / self.arguments[0]
        templates = Path(self.env.srcdir) / "_templates"
        self.env.note_dependency(str(path))
        self.env.note_dependency(str(templates / "publications.html"))
        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(templates), autoescape=True
        )
        entries = load(path)
        years = [
            (y, list(g)) for y, g in itertools.groupby(entries, key=lambda e: e["year"])
        ]
        html = env.get_template("publications.html").render(
            entries=entries,
            years=years,
            latest=self.options.get("latest"),
            blog="blog" in self.options,
        )
        return [nodes.raw("", html, format="html")]


def setup(app: Sphinx) -> dict[str, tp.Any]:
    app.add_directive("publications", Publications)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
