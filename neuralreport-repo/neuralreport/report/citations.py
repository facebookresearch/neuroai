# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""References section: parse study BibTeX into APA-like citations."""

from __future__ import annotations

import html
import logging
import re
import typing as tp
from urllib.parse import quote

from ._common import _web_link

if tp.TYPE_CHECKING:
    from neuralset.events import study

logger = logging.getLogger(__name__)


def _clean_latex(text: str) -> str:
    """Strip common LaTeX markup/accents from a BibTeX field value."""
    if not text:
        return ""
    text = re.sub(r"\\[a-zA-Z]+", "", text)  # \textbf, \emph, ...
    text = re.sub(r"\\.", "", text)  # accent commands like \' \"
    return text.replace("{", "").replace("}", "").strip()


def _normalize_doi(doi: str) -> str:
    """Reduce a DOI field to the bare ``10.xxxx/...`` identifier."""
    doi = (doi or "").strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix) :]
            break
    return doi.strip()


def _format_bib_authors(author_field: str) -> str:
    """Format a BibTeX ``author`` field APA-like (``Last, A. B., & Last, C.``)."""
    if not author_field:
        return ""
    authors = [a.strip() for a in re.split(r"\s+and\s+", author_field) if a.strip()]
    formatted: list[str] = []
    for author in authors:
        author = author.replace("\n", " ").strip()
        if "," in author:
            last, first = (p.strip() for p in author.split(",", 1))
        else:
            tokens = author.split()
            last = tokens[-1] if tokens else author
            first = " ".join(tokens[:-1])
        initials = "".join(f"{p[0]}." for p in re.split(r"[\s.\-]+", first) if p)
        formatted.append(f"{last}, {initials}" if initials else last)
    if len(formatted) > 6:
        return ", ".join(formatted[:6]) + ", et al."
    if len(formatted) > 1:
        return ", ".join(formatted[:-1]) + ", & " + formatted[-1]
    return formatted[0]


def _format_citation(entry: dict[str, str]) -> str:
    """Render a parsed BibTeX entry as an APA-like HTML string with a DOI link."""
    authors = _format_bib_authors(_clean_latex(entry.get("author", "")))
    year = entry.get("year", "").strip()
    title = _clean_latex(entry.get("title", "")).rstrip(".")
    journal = _clean_latex(entry.get("journal") or entry.get("publisher") or "")
    volume = entry.get("volume", "").strip()
    number = entry.get("number", "").strip()
    doi = _normalize_doi(entry.get("doi", ""))
    raw_url = entry.get("url", "").strip()

    out: list[str] = []
    head = " ".join(p for p in (authors, f"({year})" if year else "") if p)
    if head:
        out.append(f"{html.escape(head)}.")
    if title:
        out.append(f" {html.escape(title)}.")
    if journal:
        jr = html.escape(journal)
        if volume:
            jr += f", {html.escape(volume)}"
            if number:
                jr += f"({html.escape(number)})"
        out.append(f" <em>{jr}</em>.")
    # Prefer a resolvable DOI link; fall back to a bare URL (e.g. dataset-only
    # @misc entries that carry just a repository ``url``) so they still render.
    label = f"https://doi.org/{doi}" if doi else raw_url
    if (
        doi
        and doi.startswith("10.")
        and all(p not in {".", ".."} for p in doi.split("/"))
    ):
        out.append(f' <a href="https://doi.org/{quote(doi)}">{html.escape(label)}</a>')
    elif not doi and _web_link(raw_url):
        out.append(f' <a href="{html.escape(raw_url)}">{html.escape(raw_url)}</a>')
    elif label:
        out.append(f" {html.escape(label)}")
    return "".join(out).strip()


def _build_citations_html(study_cls: type[study.Study]) -> str:
    """Format the study's BibTeX into APA-like article + data references.

    Parses ``study_cls.bibtex`` with ``bibtexparser`` (lazy import); on any
    import/parse failure it falls back to the raw escaped ``<pre>`` block so
    the section stays safe on offline nodes.  The raw BibTeX is always kept in
    a collapsed ``<details>`` for copy/paste.
    """
    raw = (study_cls.bibtex or "").strip()
    if not raw:
        return ""

    entries: list[dict[str, str]] = []
    try:
        import bibtexparser

        parser = bibtexparser.bparser.BibTexParser(common_strings=True)
        entries = bibtexparser.loads(raw, parser=parser).entries
    except Exception as exc:  # pragma: no cover - offline / parse failure
        logger.warning("BibTeX parse failed (%s); using raw fallback.", exc)

    if not entries:
        return f"<pre>{html.escape(raw)}</pre>"

    articles: list[dict[str, str]] = []
    data: list[dict[str, str]] = []
    for entry in entries:
        if entry.get("ENTRYTYPE", "").lower() in ("misc", "dataset"):
            data.append(entry)
        else:
            articles.append(entry)

    parts: list[str] = []

    def _group(singular: str, items: list[dict[str, str]]) -> None:
        # Drop entries that render to nothing (e.g. an empty/placeholder @misc)
        # so a heading is only emitted when there is a real citation to show.
        rendered = [c for c in (_format_citation(i) for i in items) if c]
        if not rendered:
            return
        label = singular + ("s" if len(rendered) != 1 else "")
        parts.append(f"<h3>{label}</h3>")
        parts.append('<ul style="padding-left:1.2em; margin:0.3em 0;">')
        for citation in rendered:
            parts.append(f'<li style="margin-bottom:0.6em;">{citation}</li>')
        parts.append("</ul>")

    _group("Article", articles)
    _group("Data citation", data)
    parts.append(
        '<details style="margin-top:0.5em;">'
        '<summary style="cursor:pointer;">Raw BibTeX</summary>'
        f"<pre>{html.escape(raw)}</pre></details>"
    )
    return "\n".join(parts)
