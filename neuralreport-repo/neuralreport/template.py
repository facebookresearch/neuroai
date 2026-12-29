# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HTML shell for validation reports.

Renders a thin, Furo-styled page (matching the project docs) with a
sticky table-of-contents sidebar grouped by section -- the same two-pane
feel as ``mne.Report`` -- plus a light/dark theme toggle.  The section
*fragments* themselves (Plotly figures, the events browser, the encoding
comparison widget, tables) are produced elsewhere (:mod:`.plots`) and are
embedded verbatim; this module only provides the surrounding shell, the
navigation, and the styling.
"""

import html
import typing as tp

from jinja2 import Environment, Template

from ._assets import ALPINE_CDN, favicon_links, read_static
from ._wording import wording
from .compute import _fmt_duration


# A single report section.  ``html`` is trusted, pre-rendered markup; ``group``
# is the TOC bucket the section is filed under (e.g. "Metadata", "Summary").
# ``duration_s`` is the optional builder render time, shown as a heading badge.
class Section(tp.TypedDict):
    id: str
    title: str
    group: str
    html: str
    duration_s: tp.NotRequired[float]


# ``report.css`` lives in ``neuralreport/static`` as a real ``.css`` file (for
# syntax highlighting and linting) and is inlined into the ``<style>`` tag below
# at render time.  It bakes the dark-theme variable overrides directly into both
# the ``[data-theme="dark"]`` selector (manual toggle) and the
# ``prefers-color-scheme: dark`` media query (OS default).
_STYLE = (
    read_static("report.css") + read_static("brand.css") + read_static("plot_size.css")
)
# The report's interactive JavaScript ships as ES modules served from a colocated
# ``_static/`` dir (written by :func:`neuralreport._assets.write_static_bundle`).
# The head references the ``report.js`` entry module, which imports the shared
# page chrome and registers the Alpine widget factories via ``Alpine.data()`` on
# ``alpine:init``.  It is placed *before* the deferred Alpine bundle so its
# ``alpine:init`` listener is attached before Alpine initializes.

#: Alpine.js is loaded from a CDN (a deferred ``<script>``), the same runtime
#: dependency tier as Plotly/DataTables/hyparquet in the interactive widgets.


#: ``autoescape=True`` is load-bearing: every value interpolated below (title,
#: generated, section id/title) is HTML-escaped by default. The few slots that
#: carry genuinely trusted, pre-rendered HTML (``style``, ``script``,
#: ``verdict_pill``, and each section's ``html`` fragment) opt back out via the
#: ``| safe`` filter, explicitly at the point of use.
_ENV = Environment(autoescape=True)
#: Reuse the shared duration formatter so the per-section heading badge reads
#: like the run-log phase summary (``4.2s`` / ``2m05s``).
_ENV.filters["duration"] = _fmt_duration
_TEMPLATE = _ENV.from_string(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{{ title }}</title>
  {{ favicon_links | safe }}
  <style id="report-style">{{ style | safe }}</style>
  <script type="module" src="{{ static_url }}/report.js"></script>
  <script defer src="{{ alpine_cdn }}"></script>
</head>
<body>
  <div class="layout">
    <nav class="toc" aria-label="Report contents">
      <div class="toc-brand">
        <span class="title">{{ title }}</span>
        {% if served_root_url is not none %}
        <a id="back-to-index" class="theme-toggle" href="{{ served_root_url }}index.html">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
               stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M3 10l9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1z"/>
          </svg>Home
        </a>
        {% endif %}
      </div>
      <details class="toc-details">
      <summary>Contents</summary>
      <div class="toc-links">
      {% for group in groups %}
      <div class="toc-group-label">{{ group }}</div>
      <ul>
        {% for s in sections if s.group == group %}
        <li><a href="#{{ s.id }}" data-target="{{ s.id }}">{{ s.title }}</a></li>
        {% endfor %}
      </ul>
      {% endfor %}
      {% for task in task_panels %}
      <div class="toc-task-group" data-task-toc="{{ task.key }}">
      <div class="toc-group-label">{{ task.label }}</div>
      <ul>
        {% for s in task.sections %}
        <li><a href="#{{ s.id }}" data-target="{{ s.id }}" data-owner-task="{{ task.key }}">{{ s.title }}</a></li>
        {% endfor %}
      </ul>
      </div>
      {% endfor %}
      </div>
      </details>
    </nav>
    <main class="content">
      <div class="content-header">
        <div class="header-titles">
          <h1>{{ title }}</h1>
          {% if generated %}<div class="subtitle">Generated on {{ generated }}</div>{% endif %}
        </div>
        <div class="header-actions">
          {{ verdict_pill | safe }}
          {% if task_panels|length > 1 %}
          <select id="export-layout" class="theme-toggle" aria-label="Single-file layout"
                  title="Choose the layout for the self-contained export">
            <option value="tabs" selected>Tabs</option>
            <option value="flat">Flat</option>
          </select>
          {% endif %}
          <button id="export-single-file" class="theme-toggle" type="button"
                  data-static-url="{{ static_url }}"{% if served_root_url is not none %} data-served-root="{{ served_root_url }}"{% endif %}
                  title="Download this report as one self-contained HTML file (figures as static images; events browser omitted)">Export</button>
          <button id="theme-toggle" class="theme-toggle" type="button" aria-label="Toggle theme">\u263e</button>
        </div>
      </div>
      {% for s in sections %}
      <section id="{{ s.id }}" class="report-section">
        <h2>{{ s.title }}{% if s.duration_s is defined %}<span class="section-timing" title="Section render time">{{ s.duration_s | duration }}</span>{% endif %}</h2>
        {{ s.html | safe }}
        {% if s.id == "results" and task_panels %}
        <div class="{{ 'task-tabs' if task_panels|length > 1 else 'task-export' }}"{% if task_panels|length > 1 %} data-task-tabs{% endif %}>
          {% if task_panels|length > 1 %}
          <div class="task-tablist" role="tablist" aria-label="Result tasks">
            {% for task in task_panels %}
            <button type="button" id="tab-{{ task.key }}" role="tab" data-task="{{ task.key }}"
              aria-controls="task-{{ task.key }}" aria-selected="{{ 'true' if loop.first else 'false' }}"
              tabindex="{{ '0' if loop.first else '-1' }}">
              {{ task.label }} <span class="task-state task-state-{{ task.state }}">{{ task.state_label }}</span>
            </button>
            {% endfor %}
          </div>
          {% endif %}
          {% for task in task_panels %}
          <div class="task-panel{{ ' task-export-section' if task_panels|length == 1 else '' }}" id="task-{{ task.key }}"{% if task_panels|length > 1 %}
            data-task-panel="{{ task.key }}" role="tabpanel" aria-labelledby="tab-{{ task.key }}"{% endif %}>
            <h3 class="task-title">{{ task.label }}</h3>
            {{ task.summary_html | safe }}
            {% for t in task.sections %}
            <section id="{{ t.id }}" class="report-section task-report-section">
              <h3>{{ t.title }}</h3>
              {{ t.html | safe }}
            </section>
            {% endfor %}
          </div>
          {% endfor %}
        </div>
        {% endif %}
      </section>
      {% endfor %}
    </main>
  </div>
</body>
</html>
"""
)


#: Human-readable labels per verdict id.  The single source of truth shared by
#: the report body (:mod:`neuralreport.report`), the sticky-header pill (here),
#: and the index landing page (:mod:`neuralreport.index`).
VERDICT_LABELS: dict[str, str] = wording("verdict", "labels")


def verdict_label(verdict: str | None) -> str:
    """Human-readable label for a verdict id ("" when unset)."""
    if not verdict:
        return ""
    return VERDICT_LABELS.get(verdict, verdict.replace("_", " "))


def verdict_pill_html(verdict: str | None, *, href: str | None = None) -> str:
    """A colored verdict pill (or "" when unset).

    Renders an ``<a>`` linking to *href* when given (e.g. the sticky-header pill
    linking to the Validation Verdict section), otherwise a plain ``<span>``.
    The class drives the color in CSS.
    """
    if not verdict:
        return ""
    label = verdict_label(verdict)
    cls = f"verdict-pill verdict-{html.escape(verdict)}"
    if href is not None:
        return (
            f'<a href="{html.escape(href)}" class="{cls}" '
            f'title="Validation verdict: {html.escape(label)}">{html.escape(label)}</a>'
        )
    return f'<span class="{cls}">{html.escape(label)}</span>'


def fragment_template(source: str) -> Template:
    """Compile a report *section fragment* template on the shared autoescaping env.

    Section builders (e.g. the key-facts table, the data-volume list, the
    comparison caption) precompile their small templates at import time via this
    helper and render them with a pre-computed context.  Because the environment
    is ``autoescape=True``, every interpolated value is HTML-escaped by default;
    values that are *already* trusted HTML (a nested fragment, a hand-built
    ``<code>``/``<a>`` snippet) are passed in as :class:`markupsafe.Markup` so
    they render verbatim.  This mirrors the shell template's escape-by-default
    model instead of the manual ``html.escape`` calls the fragments used before.
    """
    return _ENV.from_string(source)


def render_report(
    title: str,
    sections: list[Section],
    generated: str = "",
    verdict: str = "",
    static_url: str = "_static",
    task_panels: list[dict[str, tp.Any]] | None = None,
    served_root_url: str | None = None,
) -> str:
    """Render the full report HTML.

    Parameters
    ----------
    title : str
        Report title, shown in the browser tab, the sidebar header, and the
        sticky content header.
    sections : list of Section
        Ordered sections to render.  Each is a mapping with ``id`` (anchor /
        scrollspy target), ``title`` (heading + TOC label), ``group`` (TOC
        bucket), and ``html`` (trusted pre-rendered markup embedded verbatim).
    generated : str
        Optional human-readable generation timestamp shown as a subtitle under
        the report title (e.g. ``"2026-06-19 14:10 UTC"``).  Omitted from the
        header when blank.
    verdict : str
        Optional overall verdict id (e.g. ``"ok"``, ``"leakage_suspect"``).
        When set, a colored pill is shown in the sticky header, linking to the
        Validation Verdict section.
    static_url : str
        Report-relative URL of the ``_static/`` dir holding the served ES
        modules (``"_static"`` for a flat report, ``"../_static"`` when the
        report is nested in a per-study ``<slug>/`` folder).
    served_root_url : str or None
        Report-relative directory URL, with a trailing slash, for the index
        link and browser export. Omit it when rendering without a served root.

    Returns
    -------
    str
        A complete HTML document.
    """
    # Preserve first-seen group order so the TOC reads metadata -> summary -> qc.
    groups: list[str] = list(dict.fromkeys(s["group"] for s in sections))
    # title/generated/section id+title are plain text: the template's
    # autoescape handles them, so they are passed through unescaped here.
    # style/verdict_pill are trusted, pre-rendered HTML fragments and are marked
    # ``| safe`` at their point of use in the template.
    return _TEMPLATE.render(
        title=title,
        favicon_links=favicon_links(),
        groups=groups,
        sections=sections,
        task_panels=task_panels or [],
        served_root_url=served_root_url,
        style=_STYLE + (read_static("task_tabs.css") if task_panels else ""),
        static_url=static_url.rstrip("/"),
        alpine_cdn=ALPINE_CDN,
        generated=generated,
        verdict_pill=verdict_pill_html(verdict, href="#validation-verdict"),
    )
