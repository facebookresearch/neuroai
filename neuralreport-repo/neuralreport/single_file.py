# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rewrite a rendered report as one self-contained HTML file.

A generated report depends on sibling files. Its figures are interactive Plotly divs
and ``<iframe>``\\ s resolved against the colocated ``.cache`` tree, its
behaviour comes from ES modules under ``_static/``, and its events browser
pulls six libraries from CDNs at runtime.  Hand someone the ``.html`` alone and
they get an empty shell.

Every figure nevertheless already has a **static SVG twin** in that cache --
the one its toolbar's Download button points at -- so a self-contained copy
needs no re-rendering, only substitution:

* each figure is replaced by its twin, inlined as ``<svg>``; a figure with a
  participant dropdown contributes every panel, wrapped in ``<details>`` so all
  of them ship while only the selected one starts expanded,
* the events browser is dropped for a note (bundling it would mean several MB
  of third-party JavaScript plus the cached parquet),
* every ``<script>`` and off-origin stylesheet goes, replaced by the page
  chrome inlined as one classic script (:func:`~neuralreport._assets.
  bundle_export_chrome`) and a hash-verified Alpine runtime fetched from the
  CDN at export time.

The result references neither a CDN nor ``.cache``. Multi-task tabs are retained
by default; an explicit ``layout="flat"`` shows all tasks without a tab bar.
:mod:`neuralreport.static.single_file_export` (the report's "Export" button)
performs the same transform in the browser; ``tests/test_single_file.py``
asserts the same invariants over both so they cannot drift apart.
"""

import base64
import json
import logging
import os
import re
import typing as tp
from pathlib import Path
from urllib.parse import unquote, unquote_to_bytes, urlsplit

from lxml import etree, html

from . import _assets, _output, _utils, cache_urls
from ._export_style import report_inline_style
from ._wording import wording
from .cache_urls import CACHE_URL_PREFIX, external_cache_root

logger = logging.getLogger(__name__)

#: Suffix for the written file, next to the report it was built from.
SINGLE_FILE_SUFFIX = ".single.html"

#: Shown where a figure has no cached SVG twin (i.e. no toolbar to name one), so
#: an interactive-only panel is visibly absent rather than silently missing.
_MESSAGES = wording("export", "messages")
NO_TWIN_NOTE = _MESSAGES["no_twin"]

#: Shown in place of the events browser.
EVENTS_NOTE = _MESSAGES["events"]

#: ``x-data="figureSwitch({...})"`` -- the dropdown config is the only place the
#: full panel list and their URLs are written down.
_SWITCH_RE = re.compile(r"^figureSwitch\((.*)\)$", re.DOTALL)


def _by_class(root: tp.Any, name: str) -> list[tp.Any]:
    """Elements carrying *name* as a whole class token (not a substring)."""
    token = f" {name} "
    return list(
        root.xpath(f"//*[contains(concat(' ', normalize-space(@class), ' '), '{token}')]")
    )


def _next_element(el: tp.Any) -> tp.Any:
    """The next *element* sibling, skipping comments and processing instructions."""
    sib = el.getnext()
    while sib is not None and not isinstance(sib.tag, str):
        sib = sib.getnext()
    return sib


def _is_ga_toggle(el: tp.Any) -> bool:
    """Whether *el* is the wrapper around a grand-average participant toggle.

    Reports rendered now mark it with a ``ga-toggle`` class.  The ``x-data``
    fallback recognizes the Alpine component reports used before that, so
    exporting one still replaces the whole dead shell rather than leaving its
    button stranded beside the placeholder; drop it once those reports are gone.
    """
    if "ga-toggle" in (el.get("class") or "").split():
        return True
    return "gaToggle" in (el.get("x-data") or "")


def _plotly_wrapper(plot: tp.Any) -> tp.Any:
    """Return a Plotly sizing div if it has no other visible content."""
    parent = plot.getparent()
    if (
        parent is not None
        and parent.tag == "div"
        and set(parent.attrib) == {"style"}
        and not (parent.text or "").strip()
        and all(
            (child is plot or child.tag == "script" or not isinstance(child.tag, str))
            and not (child.tail or "").strip()
            for child in parent
        )
    ):
        return parent
    return plot


def _note(text: str) -> tp.Any:
    el = html.Element("p")
    el.set("class", "export-note")
    el.text = text
    return el


def _replace_with(target: tp.Any, nodes: list[tp.Any]) -> None:
    """Swap *target* for *nodes*, keeping its trailing text in place."""
    parent = target.getparent()
    if parent is None or not nodes:
        return
    index = parent.index(target)
    tail = target.tail
    parent.remove(target)
    for offset, node in enumerate(nodes):
        parent.insert(index + offset, node)
    nodes[-1].tail = tail


#: Static SVG vocabulary used by matplotlib and Plotly.  This is deliberately
#: an allowlist: an SVG is parsed as XML but then inserted into HTML, where
#: integration points such as ``<title>`` / ``<desc>`` can turn an otherwise
#: unknown child into an active HTML ``<object>`` or ``<img>``.  A blacklist can
#: never enumerate every such HTML element or future SVG animation primitive.
_SVG_ALLOWED_TAGS = frozenset(
    {
        "a",
        "circle",
        "clippath",
        "defs",
        "desc",
        "ellipse",
        "feblend",
        "fecolormatrix",
        "fecomponenttransfer",
        "fecomposite",
        "feconvolvematrix",
        "fediffuselighting",
        "fedisplacementmap",
        "fedistantlight",
        "fedropshadow",
        "feflood",
        "fefunca",
        "fefuncb",
        "fefuncg",
        "fefuncr",
        "fegaussianblur",
        "feimage",
        "femerge",
        "femergenode",
        "femorphology",
        "feoffset",
        "fepointlight",
        "fespecularlighting",
        "fespotlight",
        "fetile",
        "feturbulence",
        "filter",
        "g",
        "image",
        "line",
        "lineargradient",
        "marker",
        "mask",
        "path",
        "pattern",
        "polygon",
        "polyline",
        "radialgradient",
        "rect",
        "stop",
        "svg",
        "switch",
        "symbol",
        "text",
        "textpath",
        "title",
        "tspan",
        "use",
        "view",
    }
)

#: Attributes that address something.  Only a same-document reference (matplotlib
#: points glyphs and clip paths at ``#id``) and an inline image survive; anything
#: else is a fetch, which this file promises not to make.
_SVG_REF_ATTRS = frozenset({"href", "src"})
_SVG_FETCH_ATTRS = frozenset({"base", "data", "ping", "poster", "srcset"})

#: ``@import`` and ``url(...)`` reach the network from inside a stylesheet,
#: where the attribute rules above cannot see them.  Each is removed whole --
#: dropping only the keyword would strand the address in the output as text.
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_LINE_ESCAPE = re.compile(r"\\(?:\r\n|[\n\r\f])")
_CSS_ESCAPE = re.compile(r"\\([0-9a-f]{1,6}[ \t\r\n\f]?|[^\n\r\f])", re.IGNORECASE)
_CSS_IMPORT = re.compile(r"@import\b", re.IGNORECASE)
_CSS_EXTERNAL_URL = re.compile(r"url\((?!\s*['\"]?#[^\s)'\"]+['\"]?\s*\))", re.IGNORECASE)
_CSS_RESOURCE_FUNCTION = re.compile(r"\b(?:image-set|image|src)\s*\(", re.IGNORECASE)

#: The one root element this will inline.  ``_sanitize_svg`` reaches every
#: element except the root, which has no parent to be removed from, so a cache
#: file rooted at ``<iframe srcdoc=...>`` or ``<object data=...>`` would pass
#: through whole and come back as an active element once the export is parsed
#: as HTML.  Nothing but an ``<svg>`` belongs here in the first place.
_SVG_NS = "http://www.w3.org/2000/svg"

#: A hardened parser: matplotlib writes no DTD, so nothing legitimate needs
#: entity substitution, and refusing it here means a crafted figure cannot pull
#: in a local file or a remote one.
_SVG_PARSER = etree.XMLParser(
    resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False
)


def _canonical_css(text: str) -> str:
    """Resolve comments and escapes before looking for CSS fetch primitives."""

    def unescape(match: re.Match[str]) -> str:
        value = match.group(1)
        digits = value.rstrip(" \t\r\n\f")
        if digits and all(ch in "0123456789abcdefABCDEF" for ch in digits):
            codepoint = int(digits, 16)
            if (
                codepoint == 0
                or codepoint > 0x10FFFF
                or 0xD800 <= codepoint <= 0xDFFF
                or (codepoint < 0x20 and codepoint not in (0x09, 0x0A, 0x0D))
                or codepoint in (0xFFFE, 0xFFFF)
            ):
                return "\N{REPLACEMENT CHARACTER}"
            return chr(codepoint)
        return value

    text = _CSS_COMMENT.sub("", text)
    text = _CSS_LINE_ESCAPE.sub("", text)
    return _CSS_ESCAPE.sub(unescape, text)


def _strip_css_fetches(text: str) -> str:
    canonical = _canonical_css(text)
    if any(
        pattern.search(canonical)
        for pattern in (_CSS_RESOURCE_FUNCTION, _CSS_IMPORT, _CSS_EXTERNAL_URL)
    ):
        return "none"
    return text


def _is_inline_ref(tag: str, value: str) -> bool:
    value = value.strip()
    return value.startswith("#") or (
        tag in {"image", "feimage"}
        and re.match(r"data:image/(png|jpeg|gif|webp|avif);base64,", value, re.IGNORECASE)
        is not None
    )


def _sanitize_svg(node: tp.Any) -> None:
    """Strip everything active or off-origin from a parsed SVG, in place.

    The figures this inlines are matplotlib's own and contain none of it, so
    nothing here fires in practice.  It is enforcement rather than repair: the
    export's contract is a file that runs no scripts and touches no network,
    and SVG content is in its own namespace, so the document-level ``//script``
    and ``link`` cleanup steps right past it.  ``single_file_export.js`` applies
    the same rules.
    """
    for el in list(node.iter()):
        if not isinstance(el.tag, str):
            continue
        qname = etree.QName(el)
        local_tag = qname.localname.lower()
        if local_tag not in _SVG_ALLOWED_TAGS or qname.namespace not in (None, _SVG_NS):
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
            continue
        # SVG title/desc are HTML integration points.  Their children would be
        # reinterpreted as HTML when the final document is opened, so preserve
        # their accessible text but no nested markup.
        if local_tag in {"title", "desc"} and len(el):
            text = "".join(el.itertext())
            for child in list(el):
                el.remove(child)
            el.text = text
        for name, value in list(el.attrib.items()):
            local = name.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
            if local.startswith(("on", "x-")) or name.startswith(("@", ":")):
                del el.attrib[name]
            elif local in _SVG_REF_ATTRS and not _is_inline_ref(local_tag, value):
                del el.attrib[name]
            elif local in _SVG_FETCH_ATTRS:
                del el.attrib[name]
            else:
                # Every presentation attribute -- ``fill``, ``filter``,
                # ``mask``, ``clip-path``, ``marker-*``, ``cursor`` -- also
                # takes a ``url(...)``, so what decides this is the shape of
                # the value, not the name of the attribute.
                el.attrib[name] = _strip_css_fetches(value)


def _read_resource(
    path: Path,
    served_root: Path,
    cache_root: Path | None = None,
    allowed_tops: cache_urls._CacheTops = frozenset(),
) -> bytes:
    """Read an output/cache resource through pinned no-follow directory handles."""
    relative = path.relative_to(served_root)
    if ".." in relative.parts:
        raise ValueError("Resource must stay within its served root")
    root = served_root
    if cache_root is not None and relative.parts[:1] == (CACHE_URL_PREFIX,):
        try:
            with _output.open_existing_directory(served_root, path.parent) as parent_fd:
                return _output.read_bytes_at(parent_fd, path.name)
        except FileNotFoundError:
            pass
        tops = allowed_tops() if callable(allowed_tops) else allowed_tops
        if len(relative.parts) < 3 or relative.parts[1] not in tops:
            raise ValueError(
                f"External cache resource is not a source dependency: {path}"
            )
        root = cache_root
        path = root.joinpath(*relative.parts[1:])
    with _output.open_existing_directory(root, path.parent) as parent_fd:
        return _output.read_bytes_at(parent_fd, path.name)


def _svg_node(
    svg_path: Path,
    served_root: Path,
    cache_root: Path | None = None,
    allowed_tops: cache_urls._CacheTops = frozenset(),
) -> tp.Any | None:
    """Parse *svg_path* into a node ready to inline, or ``None`` if unusable.

    Parsed as XML, not HTML, so case-sensitive attribute names (``viewBox``)
    survive; the intrinsic ``width``/``height`` are dropped so the figure scales
    to the content column while ``viewBox`` holds the aspect ratio.
    """
    try:
        node = etree.fromstring(
            _read_resource(svg_path, served_root, cache_root, allowed_tops),
            parser=_SVG_PARSER,
        )
    except (OSError, ValueError, etree.XMLSyntaxError) as exc:
        logger.warning("Could not inline %s: %s", svg_path, exc)
        return None
    qname = etree.QName(node)
    if qname.localname.lower() != "svg" or qname.namespace not in (None, _SVG_NS):
        logger.warning("Refusing to inline %s: root is not an <svg>", svg_path)
        return None
    _sanitize_svg(node)
    # Matplotlib's only SVG stylesheet is ``* { stroke-linejoin: round;
    # stroke-linecap: butt }``.  A <style> inside inline SVG participates in
    # the whole HTML page's cascade, so preserve those inherited defaults as
    # presentation attributes and drop every stylesheet via the allowlist.
    if node.get("stroke-linejoin") is None:
        node.set("stroke-linejoin", "round")
    if node.get("stroke-linecap") is None:
        node.set("stroke-linecap", "butt")
    node.attrib.pop("width", None)
    node.attrib.pop("height", None)
    existing = node.get("class", "")
    node.set("class", f"{existing} exported-figure".strip())
    return node


def _controls_toolbar(cfg: dict, toolbar: tp.Any) -> bool:
    """Whether a ``figureSwitch`` config drives *toolbar*'s buttons.

    The dropdown repoints one toolbar by element id, which it records as
    ``dlBtn`` / ``copyBtn``.  A config naming neither controls no toolbar.
    """
    wanted = {cfg.get("dlBtn"), cfg.get("copyBtn")} - {None, ""}
    if not wanted:
        return False
    return any(el.get("id") in wanted for el in toolbar.xpath(".//*[@id]"))


def _switch_panels(section: tp.Any, toolbar: tp.Any) -> list[tuple[str, str, bool]]:
    """``(label, url, selected)`` per panel of the dropdown driving *toolbar*.

    Empty when no dropdown drives it, i.e. the figure is single-panel.

    A section can hold more than one toolbar against a single dropdown: the
    encoding comparison pairs a *fixed* grand average with a selectable
    participant.  Matching by section alone would hand the grand-average
    toolbar the participant panel list, replacing the group figure with a copy
    of every participant, so the dropdown is matched to the one toolbar whose
    buttons its config names.
    """
    if section is None:
        return []
    for select in section.xpath('.//select[starts-with(@x-data, "figureSwitch")]'):
        match = _SWITCH_RE.match((select.get("x-data") or "").strip())
        if match is None:
            continue
        try:
            cfg = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            logger.warning("Unreadable figureSwitch config: %s", exc)
            continue
        if not isinstance(cfg, dict):
            logger.warning("Unreadable figureSwitch config: expected an object")
            continue
        if not _controls_toolbar(cfg, toolbar):
            continue
        base = str(cfg.get("base", "")).rstrip("/")
        ext = str(cfg.get("toolbarExt") or ".svg")
        options = select.xpath(".//option")
        panels = []
        for i, opt in enumerate(options):
            value = opt.get("value") or ""
            selected = opt.get("selected") is not None or (
                i == 0 and not any(o.get("selected") is not None for o in options)
            )
            try:
                url = cache_urls.figure_asset_url(base, f"{value}{ext}")
            except ValueError as exc:
                logger.warning("Skipping invalid figure panel URL: %s", exc)
                continue
            panels.append((value, url, selected))
        return panels
    return []


def _details(label: str, svg: tp.Any, open_: bool) -> tp.Any:
    """A collapsible wrapper so every panel ships but only one starts open."""
    details = html.Element("details")
    details.set("class", "exported-panel")
    if open_:
        details.set("open", "")
    summary = html.Element("summary")
    summary.text = label
    details.append(summary)
    details.append(svg)
    return details


def _served_root(root: tp.Any, report_path: Path) -> Path:
    """Infer only roots inside the report directory; upward layouts need a trusted root."""
    from .combine import _safe_reference

    report_dir = report_path.parent.resolve()
    explicit = root.xpath('//*[@id="export-single-file"]/@data-served-root')
    candidates = root.xpath('//*[@id="export-single-file"]/@data-static-url')
    candidates += [
        src.rsplit("/", 1)[0]
        for src in root.xpath("//script/@src")
        if src.endswith("/report.js")
    ]
    hints = [(explicit[0], False)] if explicit else [(s, True) for s in candidates if s]
    for hint, static in hints:
        safe = _safe_reference(hint, local=True)
        if safe is None:
            raise ValueError(
                "Invalid HTML root hint; pass an explicit trusted served_root"
            )
        candidate = (report_dir / unquote(urlsplit(safe).path)).resolve()
        if static:
            candidate = candidate.parent
        if not candidate.is_relative_to(report_dir):
            raise ValueError(
                "HTML root hint expands outside the report tree; pass an explicit trusted served_root"
            )
        return candidate
    return report_dir


def _resolve(
    served_root: Path,
    report_path: Path,
    url: str,
    cache_root: Path | None = None,
    allowed_tops: cache_urls._CacheTops = frozenset(),
) -> Path | None:
    """Resolve a local URL inside the output tree or its explicit virtual cache.

    Return the lexical URL path; resource reads pin the selected output/cache
    root and refuse symlink components rather than trusting a resolved path.
    """
    from .combine import _safe_reference

    safe = _safe_reference(url, local=True)
    if not safe or safe.startswith("#"):
        return None
    value = urlsplit(safe).path
    for _ in range(8):
        decoded = unquote(value)
        if decoded == value:
            break
        value = decoded
    try:
        target = Path(os.path.normpath(report_path.parent / value))
    except (OSError, ValueError, RuntimeError):
        return None
    if served_root not in target.parents and target != served_root:
        logger.warning("Refusing figure outside the served root: %s", url)
        return None
    if target.is_file():
        return target
    relative = target.relative_to(served_root)
    if cache_root is not None and relative.parts[:1] == (CACHE_URL_PREFIX,):
        tops = allowed_tops() if callable(allowed_tops) else allowed_tops
        if len(relative.parts) < 3 or relative.parts[1] not in tops:
            logger.warning(
                "Refusing external cache resource outside source dependencies: %s", url
            )
            return None
        return target
    return None


def _in_task_panel(element: tp.Any) -> bool:
    return any(
        {"task-panel", "task-export-section"}.intersection(
            parent.get("class", "").split()
        )
        for parent in element.iterancestors()
    )


def _task_resource(element: tp.Any) -> str:
    source = element.get("src")
    if source is not None:
        return source
    return element.get("data-task-src", "") if _in_task_panel(element) else ""


def _resource_tops(
    element: tp.Any,
    authorities: tp.Callable[[], dict[tp.Any, cache_urls._CacheTops]] | None,
) -> cache_urls._CacheTops:
    if authorities is None:
        return frozenset()

    def allowed() -> frozenset[str]:
        by_element = authorities()
        tops = next(
            (
                by_element[node]
                for node in (element, *element.iterancestors())
                if node in by_element
            ),
            frozenset(),
        )
        return tops() if callable(tops) else tops

    return allowed


def _inline_figures(
    root: tp.Any,
    report_path: Path,
    served_root: Path,
    cache_root: Path | None = None,
    authorities: tp.Callable[[], dict[tp.Any, cache_urls._CacheTops]] | None = None,
) -> int:
    """Replace each toolbar's figure with its inlined SVG panels.

    The toolbar itself goes too: its Download/Copy buttons address cache files
    the exported document no longer sits beside.
    """
    inlined = 0
    for toolbar in _by_class(root, "figure-toolbar"):
        target = _next_element(toolbar)
        if target is None:
            continue
        section = next(iter(toolbar.iterancestors("section")), None)
        panels = _switch_panels(section, toolbar)
        if not panels:
            buttons = toolbar.xpath(".//*[@data-src]")
            if not buttons:
                continue
            panels = [("", buttons[0].get("data-src") or "", True)]
        multi = len(panels) > 1
        nodes = []
        allowed_tops = _resource_tops(toolbar, authorities)
        for label, url, selected in panels:
            resolved = _resolve(served_root, report_path, url, cache_root, allowed_tops)
            svg = (
                _svg_node(resolved, served_root, cache_root, allowed_tops)
                if resolved is not None
                else None
            )
            if svg is None:
                nodes.append(_note(NO_TWIN_NOTE))
            else:
                nodes.append(_details(label, svg, selected) if multi else svg)
                inlined += 1
        _replace_with(target, nodes)
        toolbar.getparent().remove(toolbar)
    return inlined


def _switch_title(select: tp.Any) -> str:
    """Static heading for an exported dropdown: its one panel, or all of them."""
    options = select.xpath(".//option")
    if len(options) == 1:
        return options[0].text_content().strip()
    return _MESSAGES["participants"]


def _remove_switch_controls(root: tp.Any) -> None:
    """Replace every participant dropdown and its label with a static title.

    A dropdown only meant anything while one frame was swapped in place; with
    every figure now inlined or replaced by a note, it selects nothing.  Its
    caption is a *sibling* ``<label for=...>`` in the widget's flex row, not an
    ancestor, so removing only the ``<select>`` would strand a bare "Select:"
    above the figure.  The row itself stays, titled like the fixed "Grand
    Average" panel beside it: dropping it would raise the participant figure
    above its neighbour by the row's height.

    Swept over the whole document at the end rather than per figure: a dropdown
    is the panel list for every toolbar it drives, so it has to outlive the
    inlining pass, and the fMRI brain comparison has no toolbar at all (it
    switches ``<iframe>`` panels) yet still carries a dropdown to clear.  The
    ``figure-switch`` class is the marker every widget sets; the older
    ``x-data`` match is kept for a report rendered before it existed.
    """
    selects = [el for el in _by_class(root, "figure-switch") if el.tag == "select"]
    seen = {id(el) for el in selects}
    selects += [el for el in root.xpath("//select[@x-data]") if id(el) not in seen]
    for select in selects:
        title = _switch_title(select)
        wrapper = next(iter(select.iterancestors("label")), None)
        doomed = wrapper if wrapper is not None else select
        parent = doomed.getparent()
        select_id = select.get("id")
        if select_id:
            for label in root.xpath(f'//label[@for="{select_id}"]'):
                if label.getparent() is not None:
                    label.getparent().remove(label)
        if parent is not None:
            parent.remove(doomed)
            if len(parent) == 0 and not (parent.text or "").strip():
                parent.text = title
                style = (parent.get("style") or "").rstrip().rstrip(";")
                parent.set(
                    "style",
                    f"{style}; justify-content:center; font-weight:600;".lstrip("; "),
                )

    # The component is not always on the dropdown: the fMRI brain comparison
    # puts it on the wrapping ``<div>`` so the select and both iframes share one
    # Alpine scope.  Removing the select therefore leaves the config behind --
    # and its ``base`` is a ``.cache`` URL carrying the exca uid, which this
    # file promises not to ship.  Alpine is still inlined for the theme toggle,
    # so it would also initialise a component with nothing left to switch.
    for el in root.xpath("//*[@x-data]"):
        if "figureSwitch" in (el.get("x-data") or ""):
            del el.attrib["x-data"]


def _embedded_surface_image(
    path: Path,
    title: str,
    served_root: Path,
    cache_root: Path | None = None,
    allowed_tops: cache_urls._CacheTops = frozenset(),
) -> tp.Any | None:
    """Reuse the SVG already embedded in a cached HTML surface figure.

    XML parsing preserves matplotlib's case-sensitive SVG attributes. The same
    sanitizer as .svg exports removes scripts/fetches; a data image isolates
    clip-path ids across independently cached participant figures.
    """
    import base64

    try:
        data = _read_resource(path, served_root, cache_root, allowed_tops)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read cached surface %s: %s", path, exc)
        return None
    match = re.search(rb"<svg\b[\s\S]*?</svg>", data)
    if match is None:
        return None
    try:
        svg = etree.fromstring(match.group(0), parser=_SVG_PARSER)
    except etree.XMLSyntaxError:
        return None
    _sanitize_svg(svg)
    image = html.Element("img", alt=title or _MESSAGES["cached_surface_result"])
    image.set(
        "src",
        "data:image/svg+xml;base64,"
        + base64.b64encode(etree.tostring(svg)).decode("ascii"),
    )
    image.set("style", "width:100%;height:auto")
    return image


def _offline_image(
    value: str,
    path: Path,
    served_root: Path,
    cache_root: Path | None = None,
    allowed_tops: cache_urls._CacheTops = frozenset(),
) -> str | None:
    """Inline a contained image or sanitize an already embedded SVG."""
    from .combine import _safe_reference

    safe = _safe_reference(value, image=True, local=True)
    if safe is None:
        return None
    mime = ""
    data = None
    if safe.lower().startswith("data:image/"):
        header, _, payload = safe.partition(",")
        mime = header[5:].split(";", 1)[0].lower()
        try:
            data = (
                base64.b64decode(payload, validate=True)
                if ";base64" in header.lower()
                else unquote_to_bytes(payload)
            )
        except (ValueError, UnicodeError):
            return None
    else:
        image_path = _resolve(served_root, path, safe, cache_root, allowed_tops)
        if image_path is None:
            return None
        mime = {
            ".avif": "image/avif",
            ".gif": "image/gif",
            ".ico": "image/x-icon",
            ".jpeg": "image/jpeg",
            ".jpg": "image/jpeg",
            ".png": "image/png",
            ".svg": "image/svg+xml",
            ".webp": "image/webp",
        }.get(image_path.suffix.lower(), "")
        if not mime:
            return None
        try:
            data = _read_resource(image_path, served_root, cache_root, allowed_tops)
        except (OSError, ValueError) as exc:
            logger.warning("Could not inline image %s: %s", image_path, exc)
            return None
    if mime == "image/svg+xml":
        try:
            node = etree.fromstring(data, parser=_SVG_PARSER)
            qname = etree.QName(node)
            if qname.localname.lower() != "svg" or qname.namespace not in (None, _SVG_NS):
                return None
            _sanitize_svg(node)
            data = etree.tostring(node)
        except (ValueError, etree.XMLSyntaxError):
            return None
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _clean_offline_resources(
    root: tp.Any,
    path: Path,
    served_root: Path,
    cache_root: Path | None = None,
    authorities: tp.Callable[[], dict[tp.Any, cache_urls._CacheTops]] | None = None,
) -> None:
    """Remove residual source code/fetches after consuming figure configurations."""
    from .combine import _safe_reference

    for svg in root.xpath('//*[local-name()="svg"]'):
        _sanitize_svg(svg)
    for el in list(root.iter()):
        if not isinstance(el.tag, str):
            continue
        tag = etree.QName(el).localname.lower()
        if tag in {
            "audio",
            "video",
            "source",
            "track",
            "object",
            "embed",
            "applet",
            "base",
            "iframe",
            "script",
            "style",
            "template",
            "frame",
            "frameset",
        }:
            if el.getparent() is not None:
                if tag in {"audio", "video", "object", "embed"}:
                    _replace_with(el, [_note(_MESSAGES["media"])])
                else:
                    el.getparent().remove(el)
            continue
        if tag == "meta":
            if el.get("charset", "").lower() == "utf-8":
                el.attrib.clear()
                el.set("charset", "utf-8")
            elif el.get("name", "").lower() == "viewport":
                content = el.get("content", "")
                el.attrib.clear()
                el.set("name", "viewport")
                el.set("content", content)
            else:
                el.getparent().remove(el)
            continue
        allowed_tops = _resource_tops(el, authorities)
        if tag == "img":
            image = _offline_image(
                _task_resource(el), path, served_root, cache_root, allowed_tops
            )
            if image is None:
                _replace_with(el, [_note(NO_TWIN_NOTE)])
                continue
            el.set("src", image)
        if tag == "link":
            relations = el.get("rel", "").lower().split()
            relation = next(
                (r for r in relations if r in {"icon", "apple-touch-icon"}), None
            )
            image = (
                _offline_image(
                    el.get("href", ""), path, served_root, cache_root, allowed_tops
                )
                if relation is not None
                else None
            )
            if image is None:
                el.getparent().remove(el)
                continue
            el.set("rel", relation)
            el.set("href", image)
        for name, value in list(el.attrib.items()):
            local = name.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
            if (
                local.startswith("on")
                or name.startswith(("x-", "@", ":"))
                or local
                in {
                    "srcdoc",
                    "srcset",
                    "poster",
                    "ping",
                    "action",
                    "formaction",
                    "background",
                    "lowsrc",
                    "dynsrc",
                    "data",
                    "codebase",
                    "archive",
                    "manifest",
                }
                or name
                in {
                    "data-src",
                    "data-base-svg",
                    "data-task-src",
                    "data-static-url",
                    "data-served-root",
                }
            ):
                del el.attrib[name]
            elif local == "src" and tag != "img":
                del el.attrib[name]
            elif local == "href" and tag not in {"link", "use", "image", "textpath"}:
                safe = _safe_reference(value) if tag in {"a", "area"} else None
                if safe is None:
                    del el.attrib[name]
                else:
                    el.set(name, safe)
            elif local == "style" and not (
                tag == "svg" or any(el.iterancestors("svg", f"{{{_SVG_NS}}}svg"))
            ):
                style = report_inline_style(value)
                if style:
                    el.set(name, style)
                else:
                    del el.attrib[name]


def _read_source_page(
    report_path: str | Path, served_root: str | Path | None
) -> tuple[Path, tp.Any, Path]:
    """Validate an explicit root before reading the requested regular HTML."""
    from ._output import open_existing_directory, read_text_at

    path = Path(report_path).expanduser().resolve()
    served = Path(served_root).expanduser().resolve() if served_root is not None else None
    if served is not None and not path.is_relative_to(served):
        raise ValueError(f"Source report lies outside {served}")
    with open_existing_directory(served or path.parent, path.parent) as parent_fd:
        root = html.document_fromstring(read_text_at(parent_fd, path.name))
    return path, root, served if served is not None else _served_root(root, path)


def build_single_file_html(
    report_path: str | Path,
    served_root: str | Path | None = None,
    *,
    layout: tp.Literal["tabs", "flat"] = "tabs",
    cache_dir: str | Path | None = None,
) -> str:
    """Return *report_path* rewritten as a self-contained HTML document.

    Parameters
    ----------
    report_path : str or Path
        A report HTML file as written by
        :func:`neuralreport.report.generate_report`.  Its figures are read from
        the ``.cache`` tree it links to, so it must still sit in its output dir.
    served_root : str or Path or None
        Directory the report is served from, i.e. the one holding ``.cache``.
        Required when resources are above the report directory. When omitted,
        root hints may identify only directories within the report directory;
        figures outside that root are refused.

    cache_dir : str or Path or None
        Explicit external cache, or ``NEURALREPORT_CACHE_DIR`` when omitted.
        External reads require this report's matching sidecar and are limited
        to its ``cache_deps.top_level`` directories.

    layout : {"tabs", "flat"}
        Preserve native task tabs when at least two task panels are present
        (default). ``"flat"`` makes every task visible without tab controls.
        Single-task and ordinary reports never gain a tab bar.

    Returns
    -------
    str
        The complete document.  Contains no ``<script src>``, no CDN reference
        and no ``.cache`` URL, so it renders standalone and offline.
    """
    path, root, served = _read_source_page(report_path, served_root)
    return _render_single_file_html(
        root, path, served, layout=layout, cache_dir=cache_dir
    )


def _prepare_offline_document(root: tp.Any, *, preserve_tabs: bool) -> None:
    if not preserve_tabs:
        for panel in root.xpath("//*[@data-task-panel]"):
            panel.attrib.pop("hidden", None)
            panel.attrib.pop("aria-hidden", None)
            panel.attrib.pop("role", None)
            panel.attrib.pop("aria-labelledby", None)
            panel.attrib.pop("data-task-panel", None)
            panel.set("class", "task-export-section")
        for tablist in root.xpath('//*[@role="tablist"]'):
            tablist.getparent().remove(tablist)
        for el in root.xpath("//*[@data-task-tabs]"):
            el.attrib.pop("data-task-tabs", None)
            el.set("class", "task-export")
    for el in root.xpath("//template"):
        if el.getparent() is not None:
            el.drop_tree()
    for el in root.xpath("//*[@data-task-toc]"):
        el.attrib.pop("hidden", None)
        el.attrib.pop("aria-hidden", None)
        if not preserve_tabs:
            el.attrib.pop("data-task-toc", None)
    if not preserve_tabs:
        for el in root.xpath("//*[@data-owner-task]"):
            el.attrib.pop("data-owner-task", None)
    for control in root.xpath(
        '//*[@id="export-single-file" or @id="export-layout" or @id="back-to-index"]'
    ):
        control.getparent().remove(control)


def _convert_offline_resources(
    root: tp.Any,
    path: Path,
    root_dir: Path,
    cache_root: Path | None,
    read_authorities: tp.Callable[[], dict[tp.Any, cache_urls._CacheTops]],
) -> None:
    _inline_figures(root, path, root_dir, cache_root, read_authorities)

    for browser in _by_class(root, "events-browser"):
        _replace_with(browser, [_note(EVENTS_NOTE)])

    # Replace interactive figures without static twins
    for leftover in root.xpath("//iframe") + _by_class(root, "plotly-graph-div"):
        if leftover.tag == "iframe":
            if _in_task_panel(leftover):
                allowed_tops = _resource_tops(leftover, read_authorities)
                cached = _resolve(
                    root_dir, path, _task_resource(leftover), cache_root, allowed_tops
                )
                if cached is not None:
                    image = _embedded_surface_image(
                        cached,
                        leftover.get("title", ""),
                        root_dir,
                        cache_root,
                        allowed_tops,
                    )
                    if image is not None:
                        _replace_with(leftover, [image])
                        continue
        target = leftover if leftover.tag == "iframe" else _plotly_wrapper(leftover)
        for ancestor in leftover.iterancestors():
            if _is_ga_toggle(ancestor):
                target = ancestor
                break
        _replace_with(target, [_note(NO_TWIN_NOTE)])

    # Last, so a dropdown survives every figure it feeds panels to.
    _remove_switch_controls(root)

    for link in _by_class(root, "task-provenance"):
        for anchor in link.xpath(".//a"):
            anchor.attrib.pop("href", None)
            anchor.text = _MESSAGES["source_provenance"]
    _clean_offline_resources(root, path, root_dir, cache_root, read_authorities)


def _append_offline_assets(root: tp.Any, *, preserve_tabs: bool) -> None:
    head = root.find("head")
    if head is None:
        head = html.Element("head")
        root.insert(0, head)
    etree.SubElement(head, "style", id="report-style").text = _assets.export_page_style()
    body = next(iter(root.xpath("//body")), root)
    chrome, tabs = _assets.export_scripts()
    etree.SubElement(body, "script").text = chrome
    etree.SubElement(body, "script").text = _assets.export_alpine()
    if preserve_tabs:
        etree.SubElement(body, "script").text = tabs


def _render_single_file_html(
    root: tp.Any,
    path: Path,
    served_root: str | Path | None = None,
    *,
    layout: tp.Literal["tabs", "flat"] = "tabs",
    cache_dir: str | Path | None = None,
) -> str:
    """Convert a parsed page, including an in-memory combined presentation."""
    if layout not in ("tabs", "flat"):
        raise ValueError(f"Unknown single-file layout {layout!r}; use 'tabs' or 'flat'")
    preserve_tabs = layout == "tabs" and len(root.xpath("//*[@data-task-panel]")) > 1
    # Before anything is stripped: the button and module tag carrying the depth
    # hint are both removed below.
    root_dir = (
        Path(served_root).expanduser().resolve()
        if served_root is not None
        else _served_root(root, path)
    )
    cache_root = external_cache_root(root_dir, cache_dir)
    panel_snapshots = (
        [
            (
                panel,
                panel.get("data-task-panel"),
                html.tostring(panel, encoding="unicode", with_tail=False),
            )
            for panel in root.xpath(
                "//main/section[@id='results']/div/div[@data-task-panel]"
            )
        ]
        if cache_root is not None
        else []
    )
    authorities: dict[tp.Any, cache_urls._CacheTops] | None = None

    def get_authorities() -> dict[tp.Any, cache_urls._CacheTops]:
        nonlocal authorities
        if authorities is not None:
            return authorities
        resolved: dict[tp.Any, cache_urls._CacheTops] = {}
        if cache_root is None:
            return resolved
        with _output.open_existing_directory(root_dir, path.parent) as parent_fd:
            record = json.loads(
                _output.read_text_at(parent_fd, _utils.record_path_for(path).name)
            )
        resolved[root] = cache_urls._external_cache_tops(
            record, path, root_dir, cache_root
        )
        if record.get("render_only") or "sources" in record:
            from . import combine  # circular single-file/fragment conversion

            sources = record.get("sources")
            if not isinstance(sources, list) or not sources:
                raise ValueError(
                    "Combined external-cache reads require validated source records"
                )
            resolved[root] = frozenset()
            keys = set()
            for entry in sources:
                reference = entry.get("report") if isinstance(entry, dict) else None
                if (
                    not isinstance(reference, str)
                    or not reference
                    or Path(reference).is_absolute()
                ):
                    raise ValueError("Invalid combined source report reference")
                source_path = Path(os.path.abspath(path.parent / reference))
                if not source_path.is_relative_to(root_dir):
                    raise ValueError(
                        "Combined source report lies outside the served root"
                    )
                cached_source = combine._load(source_path, root_dir, cache_root)
                if entry.get("task") != cached_source.task:
                    raise ValueError(
                        "Combined source task does not match its validated record"
                    )
                key = re.sub(r"[^a-z0-9]+", "-", cached_source.task.lower()).strip("-")
                if not key or key in keys:
                    raise ValueError(
                        "Combined source task keys must be nonempty and unique"
                    )
                keys.add(key)
                matching = [
                    (panel, html.fromstring(fragment))
                    for panel, panel_key, fragment in panel_snapshots
                    if panel_key == key
                ]
                if len(matching) != 1:
                    raise ValueError(f"Combined source {key!r} requires one task panel")
                panel, snapshot = matching[0]
                if entry.get("panel_sha256") != combine._panel_digest(snapshot):
                    raise ValueError(
                        f"Combined source {key!r} panel does not match its trusted record; "
                        "rebuild the combined report with combine"
                    )
                resolved[panel] = cached_source.resource_cache_tops
        authorities = resolved
        return resolved

    def read_authorities() -> dict[tp.Any, cache_urls._CacheTops]:
        try:
            return get_authorities()
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot verify external cache authority: {exc}") from exc

    _prepare_offline_document(root, preserve_tabs=preserve_tabs)
    _convert_offline_resources(root, path, root_dir, cache_root, read_authorities)
    _append_offline_assets(root, preserve_tabs=preserve_tabs)

    return "<!DOCTYPE html>\n" + html.tostring(root, encoding="unicode") + "\n"


def write_single_file(
    report_path: str | Path,
    dest_dir: str | Path | None = None,
    served_root: str | Path | None = None,
    *,
    layout: tp.Literal["tabs", "flat"] = "tabs",
    cache_dir: str | Path | None = None,
) -> Path:
    """Write the self-contained copy of *report_path* and return its path.

    Parameters
    ----------
    report_path : str or Path
        The report HTML to convert.
    dest_dir : str or Path or None
        Destination root preserving the report's directory relative to the
        served root. Defaults to the report's own directory, where the copy
        lands as ``<report stem>.single.html``.
    served_root : str or Path or None
        Passed through to :func:`build_single_file_html`; the output dir holding
        ``.cache``. Required for nested reports whose assets live above them.

    Returns
    -------
    Path
        The file written.
    """
    from ._output import open_output_directory, read_text_at, write_text_at
    from ._utils import contained_path, record_path_for

    path, root, served = _read_source_page(report_path, served_root)
    if not path.is_relative_to(served):
        raise ValueError(f"Source report lies outside {served}")
    destination_root = (
        Path(dest_dir).expanduser().resolve() if dest_dir is not None else None
    )
    out_dir = (
        destination_root / path.parent.relative_to(served)
        if destination_root is not None
        else path.parent
    )
    out_file = out_dir / f"{path.stem}{SINGLE_FILE_SUFFIX}"
    content = _render_single_file_html(
        root, path, served, layout=layout, cache_dir=cache_dir
    )
    # Pin the explicit destination root before walking derived study folders.
    # A planted nested directory link must not redirect a copy outside it.
    anchor = destination_root if destination_root is not None else served
    while not anchor.exists():
        anchor = anchor.parent
    with open_output_directory(anchor, out_dir) as parent_fd:
        if out_dir != path.parent:
            write_text_at(parent_fd, out_file.name, content)
            return out_file
        record_name = record_path_for(path).name
        lock_name = f".{record_name}.lock"
        lock_fd = os.open(
            lock_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o666,
            dir_fd=parent_fd,
        )
        try:
            os.close(lock_fd)
            try:
                raw_record = read_text_at(parent_fd, record_name)
            except FileNotFoundError:
                record = None
            else:
                record = json.loads(raw_record)
                if not isinstance(record, dict):
                    raise ValueError("Source report record must be an object")
                index = record.get("index")
                reference = index.get("report") if isinstance(index, dict) else None
                try:
                    recorded_path = contained_path(served, reference)
                except (OSError, RuntimeError, ValueError):
                    recorded_path = None
                if recorded_path != path:
                    raise ValueError("Source record does not identify this report")
            write_text_at(parent_fd, out_file.name, content)
            if record is not None:
                record["single_file_report"] = out_file.relative_to(served).as_posix()
                write_text_at(parent_fd, record_name, json.dumps(record, indent=2) + "\n")
        finally:
            os.unlink(lock_name, dir_fd=parent_fd)
    return out_file
