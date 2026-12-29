# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Assemble task-report snapshots into native tabs without invoking analysis.

Inputs are completed report HTML plus their existing sidecars. This module
never constructs a study, extractor, estimator, or figure renderer. A missing
report/record/cached decoding figure is an error, not permission to compute.
"""

import base64
import contextlib
import copy
import dataclasses
import functools
import hashlib
import html as html_std
import json
import logging
import math
import os
import re
import tomllib
import typing as tp
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from lxml import etree, html

from . import cache_urls
from ._assets import static_bundle_contents
from ._export_style import report_inline_style
from ._output import (
    open_child_directory,
    open_existing_directory,
    open_output_directory,
    read_text_at,
    write_text_at,
)
from ._snapshots import parse_report_stem
from ._utils import contained_path, metric_label, record_path_for
from ._wording import wording
from .cache_urls import external_cache_root
from .template import Section, render_report, verdict_pill_html
from .verdict import aggregate_task_verdicts


@dataclasses.dataclass
class _Source:
    path: Path
    tree: tp.Any
    record: dict[str, tp.Any]
    config: dict[str, tp.Any]
    task: str
    resource_cache_root: Path | None = None
    resource_cache_tops: cache_urls._CacheTops = frozenset()

    @property
    def sections(self) -> list[tp.Any]:
        return self.tree.xpath("//main/section[contains(@class, 'report-section')]")


def _load(
    path: Path, served_root: Path, resource_cache_root: Path | None = None
) -> _Source:
    with open_existing_directory(served_root, path.parent) as parent_fd:
        record = json.loads(read_text_at(parent_fd, record_path_for(path).name))
        if not isinstance(record, dict) or not isinstance(record.get("index"), dict):
            raise ValueError(f"{path.name}: expected an indexed report record")
        reference = record["index"].get("report")
        try:
            recorded_path = contained_path(served_root, reference)
        except (OSError, RuntimeError, ValueError):
            recorded_path = None
        if recorded_path != path:
            raise ValueError(f"{path.name}: source record does not identify this report")
        resource_cache_tops: cache_urls._CacheTops = (
            functools.cache(
                functools.partial(
                    cache_urls._external_cache_tops,
                    record,
                    path,
                    served_root,
                    resource_cache_root,
                )
            )
            if resource_cache_root is not None
            else frozenset()
        )
        tree = html.fromstring(read_text_at(parent_fd, path.name))
    codes = tree.xpath("//*[@id='merged-config-toml']")
    if len(codes) != 1:
        raise ValueError(f"{path.name}: expected one effective configuration")
    config = tomllib.loads(codes[0].text_content())
    task = record.get("task")
    if not isinstance(task, str) or not task:
        task = str(
            record.get("index", {}).get("task_name")
            or record.get("index", {}).get("task")
            or "results"
        )
    return _Source(
        path, tree, record, config, task, resource_cache_root, resource_cache_tops
    )


def _projection(config: dict[str, tp.Any]) -> dict[str, tp.Any] | None:
    return config.get("neuro", {}).get("projection")


def _scope(source: _Source) -> tuple[tp.Any, ...]:
    record, config = source.record, source.config
    invocation = record.get("invocation_id")
    if (
        not isinstance(invocation, str)
        or not invocation
        or "effective_query" not in record
    ):
        raise ValueError(
            "Source records require invocation_id and effective_query to verify cohort identity"
        )
    query = record["effective_query"]
    if query is not None and not isinstance(query, str):
        raise ValueError("Source effective_query must be a string or null")
    index = record.get("index", {})
    # Require a single scientific snapshot, not a silent mixture of dates,
    # cohorts, spaces or projections. Task-specific transforms remain local.
    return (
        config.get("study_name"),
        invocation,
        query,
        record.get("generated_at"),
        index.get("tier"),
        index.get("tier_query"),
        json.dumps(
            {
                k: v
                for k, v in config.get("neuro", {}).items()
                if k in ("name", "query", "from_space", "projection")
            },
            sort_keys=True,
        ),
        record.get("cache_deps", {}).get("cache_root"),
    )


logger = logging.getLogger(__name__)
_EXPORT_MESSAGES = wording("export", "messages")
_SOURCE_PLOT_NOTE = _EXPORT_MESSAGES["source_plot"]
_ACTIVE_TAGS = {
    "applet",
    "base",
    "embed",
    "frame",
    "frameset",
    "link",
    "meta",
    "object",
    "script",
    "style",
    "xmp",
    "plaintext",
    "noscript",
    "noembed",
    "noframes",
}
_SHELL_ATTRIBUTES = frozenset(
    {
        "data-owner-task",
        "data-served-root",
        "data-static-url",
        "data-target",
        "data-task",
        "data-task-panel",
        "data-task-src",
        "data-task-tabs",
        "data-task-toc",
    }
)
_WIDGET_ATTRS = {
    "figureSwitch": {
        "@change": {"swap($event.target.value)"},
        "@load": {"fit($el)"},
        "x-init": {"fit($el)"},
    },
    "eventsBrowser": {
        "@change": {
            "onParticipant()",
            "onTimeline()",
            "applyTypeFilter()",
            "toggleSelectAll()",
        },
        ":checked": {"totalCount > 0 && selCount === totalCount"},
        ":key": {"t.i", "t"},
        ":style": {"'background:' + (colors[t] || '#888')"},
        ":title": {"t"},
        ":value": {"t.i"},
        "x-effect": {
            "if ($refs.selall) $refs.selall.indeterminate = (selCount > 0 && selCount < totalCount)"
        },
        "x-for": {"t in timelines", "t in allTypes"},
        "x-model": {"participant", "timeline", "types[t]"},
        "x-ref": {"plot", "slider", "selall", "table"},
        "x-show": {"allTypes.length"},
        "x-text": {
            "t.label",
            "loadingMsg",
            "windowLabel",
            "t.length > 44 ? '…' + t.slice(-44) : t",
        },
    },
}


def _safe_reference(
    value: str, *, image: bool = False, local: bool = False
) -> str | None:
    value = "".join(c for c in value if ord(c) >= 32 and ord(c) != 127).strip()
    probe = value
    for _ in range(8):
        try:
            parts = urlsplit(probe.replace("\\", "/"))
        except ValueError:
            return None
        if parts.scheme.lower() == "data":
            return (
                value
                if image
                and re.match(
                    r"data:image/(png|jpeg|gif|webp|avif|svg\+xml|x-icon|vnd\.microsoft\.icon)[;,]",
                    probe,
                    re.IGNORECASE,
                )
                else None
            )
        if (local and (parts.scheme or parts.netloc)) or parts.scheme.lower() not in (
            "",
            "http",
            "https",
        ):
            return None
        decoded = unquote(probe)
        if decoded == probe:
            return value
        probe = decoded
    return None


def _json_data(value: tp.Any) -> bool:
    if isinstance(value, dict):
        return all(
            k not in {"__proto__", "constructor", "prototype"} and _json_data(v)
            for k, v in value.items()
        )
    if isinstance(value, list):
        return all(_json_data(v) for v in value)
    return (
        value is None
        or type(value) in (str, int, bool)
        or (type(value) is float and math.isfinite(value))
    )


def _relative_url(value: str, source: Path, output: Path) -> str:
    safe = _safe_reference(value, image=True)
    if safe is None:
        raise ValueError("Unsafe source resource URL")
    value = safe
    if not value or value.startswith(("#", "data:")):
        return value
    parts = urlsplit(value)
    if parts.scheme or parts.netloc:
        return value
    target = (source.parent / unquote(parts.path)).resolve()
    if not target.is_relative_to(source.parent.parent):
        raise ValueError(f"Report resource lies outside its served tree: {value}")
    rel = os.path.relpath(target, output.parent)
    if ":" in rel.split("/", 1)[0]:
        rel = "./" + rel
    return urlunsplit(
        ("", "", quote(rel, safe="/,.=+-_{}:'"), parts.query, parts.fragment)
    )


def _map_urls(value: tp.Any, source: Path, output: Path) -> tp.Any:
    if isinstance(value, dict):
        return {
            k: _relative_url(v, source, output)
            if k in ("url", "base") and isinstance(v, str)
            else _map_urls(v, source, output)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_map_urls(x, source, output) for x in value]
    return value


def _widget_config(element: tp.Any, factory: str) -> dict[str, tp.Any] | None:
    text = element.get("x-data", "")
    if not (text.startswith(factory + "(") and text.endswith(")")):
        return None
    try:
        cfg = json.loads(text[len(factory) + 1 : -1])
        if not isinstance(cfg, dict) or not _json_data(cfg):
            return None
    except (ValueError, RecursionError):
        return None
    if factory == "figureSwitch":
        keys = {
            "base",
            "swapTarget",
            "swapExt",
            "toolbarExt",
            "dlBtn",
            "copyBtn",
            "filePrefix",
            "fileSuffix",
        }
        if set(cfg) - keys or any(
            v is not None and not isinstance(v, str) for v in cfg.values()
        ):
            return None
        if cfg.get("base") and _safe_reference(cfg["base"], local=True) is None:
            return None
    elif factory == "eventsBrowser":
        keys = {"manifest", "default", "scoredType", "neuralTypes", "plotlyUrl"}
        if set(cfg) - keys or any(
            cfg.get(k) is not None and not isinstance(cfg[k], str)
            for k in ("default", "scoredType", "plotlyUrl")
        ):
            return None
        if not isinstance(cfg.get("neuralTypes", []), list) or any(
            not isinstance(v, str) for v in cfg.get("neuralTypes", [])
        ):
            return None
        manifest = cfg.get("manifest", {})
        if not isinstance(manifest, dict):
            return None
        for rows in manifest.values():
            if not isinstance(rows, list):
                return None
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or set(row) != {"i", "label", "url"}
                    or type(row["i"]) is not int
                    or not isinstance(row["label"], str)
                    or not isinstance(row["url"], str)
                ):
                    return None
                if _safe_reference(row["url"], local=True) is None:
                    return None
        from .plots._common import plotly_cdn_url

        cfg["plotlyUrl"] = plotly_cdn_url()
    else:
        return None
    return cfg


def _static_frame_image(value: str, source: _Source, served_root: Path) -> tp.Any:
    """Read inert cached image data, never embed a cached HTML document."""
    from . import single_file  # circular single-file/fragment conversion

    note = html.Element("p", {"class": "source-plot-omission"})
    note.text = _EXPORT_MESSAGES["static_frame_missing"]
    safe = _safe_reference(value, image=True, local=True)
    if not safe:
        return note
    if safe.lower().startswith("data:image/"):
        image = single_file._offline_image(safe, source.path, served_root)
        return (
            html.Element("img", src=image, alt="Cached static result") if image else note
        )
    decoded = urlsplit(safe).path
    for _ in range(8):
        next_path = unquote(decoded)
        if next_path == decoded:
            break
        decoded = next_path
    cached = Path(os.path.abspath(source.path.parent / decoded))
    if not cached.is_relative_to(served_root):
        return note
    candidates = [cached]
    if cached.suffix.lower() in {".html", ".htm"}:
        candidates = [cached.with_suffix(".svg"), cached.with_suffix(".png"), cached]
    mime_types = {
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    for candidate in candidates:
        mime = mime_types.get(candidate.suffix.lower())
        if mime is None and candidate.suffix.lower() not in {".html", ".htm"}:
            continue
        resolved = single_file._resolve(
            served_root,
            source.path,
            quote(candidate.as_posix(), safe="/"),
            source.resource_cache_root,
            source.resource_cache_tops,
        )
        if resolved is None:
            continue
        try:
            raw = single_file._read_resource(
                resolved,
                served_root,
                source.resource_cache_root,
                source.resource_cache_tops,
            )
        except (OSError, ValueError):
            continue
        if mime is None:
            match = re.search(rb"<svg\b[\s\S]*?</svg>", raw, re.IGNORECASE)
            if match is None:
                continue
            raw = match.group(0)
            mime = "image/svg+xml"
        encoded = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        image = single_file._offline_image(encoded, source.path, served_root)
        if image:
            return html.Element("img", src=image, alt="Cached static result")
    return note


def _sanitize_fragment(node: tp.Any, source: _Source, output: Path) -> tp.Any:
    """Keep data/packaged widgets, never executable code from copied HTML."""
    from .single_file import _SVG_NS, _SVG_PARSER, _offline_image, _sanitize_svg

    for graph in list(
        node.xpath(
            './/*[contains(concat(" ", normalize-space(@class), " "), " plotly-graph-div ")]'
        )
    ):
        target = next(
            (
                a
                for a in graph.iterancestors()
                if "ga-toggle" in a.get("class", "").split()
            ),
            graph,
        )
        replacement = html.Element("p", {"class": "source-plot-omission"})
        replacement.text = _SOURCE_PLOT_NOTE
        toolbar = target.getprevious()
        if toolbar is not None and "figure-toolbar" in toolbar.get("class", "").split():
            refs = toolbar.xpath(".//*[@data-src]/@data-src")
            ref = refs[0] if refs else ""
            if ref and _safe_reference(ref, local=True) is not None:
                replacement = _static_frame_image(ref, source, output.parent.parent)
        replacement.tail = target.tail
        target.getparent().replace(target, replacement)
    widgets = {}
    static_widgets = []
    for el in node.iter():
        for factory in _WIDGET_ATTRS:
            cfg = _widget_config(el, factory)
            if cfg is not None:
                if factory == "figureSwitch" and (
                    cfg.get("swapExt") == ".html" or el.xpath(".//iframe")
                ):
                    static_widgets.append(el)
                else:
                    widgets[el] = (factory, cfg)
                break
    for el in list(node.iter()):
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.rsplit("}", 1)[-1].lower()
        if tag in _ACTIVE_TAGS:
            if el.getparent() is not None:
                el.drop_tree()
            continue
        scope = next(
            (widgets[a][0] for a in [el, *el.iterancestors()] if a in widgets), None
        )
        in_svg = tag == "svg" or any(a.tag == "svg" for a in el.iterancestors())
        for name, value in list(el.attrib.items()):
            local = name.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
            if (
                local.startswith("on")
                or local in _SHELL_ATTRIBUTES
                or local
                in {
                    "srcdoc",
                    "srcset",
                    "ping",
                    "formaction",
                    "action",
                    "allow",
                    "sandbox",
                    "background",
                    "lowsrc",
                    "dynsrc",
                    "data",
                    "codebase",
                    "archive",
                    "manifest",
                }
                or (name == "data-copy-target" and tag != "button")
            ):
                del el.attrib[name]
            elif name == "x-data":
                if el in widgets and not in_svg:
                    factory, cfg = widgets[el]
                    el.set(name, factory + "(" + json.dumps(cfg, allow_nan=False) + ")")
                else:
                    del el.attrib[name]
                    logger.warning(
                        "Unsupported source widget omitted from combined report"
                    )
            elif name.startswith(("x-", "@", ":")):
                allowed = _WIDGET_ATTRS.get(scope or "", {}).get(name, set())
                if in_svg or " ".join(value.split()) not in allowed:
                    del el.attrib[name]
            elif local == "style" and not in_svg:
                style = report_inline_style(value)
                if style:
                    el.set(name, style)
                else:
                    del el.attrib[name]
            elif local in {"href", "src", "poster"} or name in {
                "data-src",
                "data-base-svg",
            }:
                safe = _safe_reference(
                    value,
                    image=tag in {"img", "image", "iframe"}
                    or name in {"poster", "data-src", "data-base-svg"},
                    local=not (tag in {"a", "area"} and local == "href"),
                )
                if safe is not None and safe.lower().startswith("data:image/"):
                    safe = _offline_image(safe, source.path, output.parent.parent)
                if safe is None:
                    del el.attrib[name]
                else:
                    el.set(name, safe)
        if tag == "iframe":
            frame_refs = [el.get("data-base-svg", "")]
            for previous in el.itersiblings(preceding=True):
                if "figure-toolbar" in previous.get("class", "").split():
                    frame_refs.extend(previous.xpath(".//*[@data-src]/@data-src"))
                    break
            frame_refs.append(el.get("src", ""))
            replacement = html.Element("p", {"class": "source-plot-omission"})
            for reference in frame_refs:
                replacement = _static_frame_image(reference, source, output.parent.parent)
                if replacement.tag == "img":
                    break
            if el.get("id"):
                replacement.set("id", el.get("id"))
            if replacement.tag == "img":
                for name in ("class", "style"):
                    if el.get(name):
                        replacement.set(name, el.get(name))
            if replacement.tag == "img" and el.get("title"):
                replacement.set("alt", el.get("title"))
            replacement.tail = el.tail
            el.getparent().replace(el, replacement)
    from .single_file import _remove_switch_controls

    for widget in static_widgets:
        _remove_switch_controls(widget)
        notice = html.Element("p", {"class": "source-frame-note"})
        notice.text = _EXPORT_MESSAGES["static_frame_controls"]
        widget.append(notice)
        for el in widget.iter():
            for name in list(el.attrib):
                if name.startswith(("x-", "@", ":")):
                    del el.attrib[name]
    for svg in list(node.xpath('.//*[local-name()="svg"]')):
        try:
            clean = etree.fromstring(
                etree.tostring(svg, method="xml"), parser=_SVG_PARSER
            )
            if etree.QName(clean).namespace not in (None, _SVG_NS):
                raise ValueError("Invalid SVG namespace")
            _sanitize_svg(clean)
            if clean.get("stroke-linejoin") is None:
                clean.set("stroke-linejoin", "round")
            if clean.get("stroke-linecap") is None:
                clean.set("stroke-linecap", "butt")
        except (ValueError, etree.XMLSyntaxError):
            clean = html.Element("p", {"class": "source-plot-omission"})
            clean.text = _EXPORT_MESSAGES["unsupported_svg"]
        clean.tail = svg.tail
        svg.getparent().replace(svg, clean)
    return node


def _prepare(element: tp.Any, source: _Source, output: Path, key: str | None) -> tp.Any:
    node = _sanitize_fragment(copy.deepcopy(element), source, output)
    ids = {
        el.get("id"): f"{key}--{el.get('id')}"
        for el in node.iter()
        if key and el.get("id")
    }
    for el in node.iter():
        for attr, value in list(el.attrib.items()):
            local_attr = attr.rsplit("}", 1)[-1].rsplit(":", 1)[-1]
            if attr == "id" and value in ids:
                el.set(attr, ids[value])
            elif attr in (
                "for",
                "data-copy-target",
                "data-target",
                "aria-controls",
                "aria-labelledby",
                "aria-describedby",
            ):
                el.set(attr, " ".join(ids.get(x, x) for x in value.split()))
            elif local_attr in ("src", "href", "poster") or attr in (
                "data-src",
                "data-base-svg",
            ):
                if value.startswith("#") and value[1:] in ids:
                    el.set(attr, "#" + ids[value[1:]])
                else:
                    el.set(attr, _relative_url(value, source.path, output))
            elif attr in {
                "style",
                "clip-path",
                "fill",
                "filter",
                "mask",
                "stroke",
                "marker-start",
                "marker-mid",
                "marker-end",
            }:
                value = re.sub(
                    r"url\(\s*(['\"]?)#([^\s)'\"]+)\1\s*\)",
                    lambda m: "url(#" + ids.get(m[2], m[2]) + ")",
                    value,
                )
                el.set(attr, value)
        for factory in ("eventsBrowser", "figureSwitch"):
            cfg = _widget_config(el, factory)
            if cfg is None:
                continue
            cfg = _map_urls(cfg, source.path, output)
            for field in ("swapTarget", "dlBtn", "copyBtn"):
                if cfg.get(field) in ids:
                    cfg[field] = ids[cfg[field]]
            if factory == "eventsBrowser":
                cfg["scoredType"] = (
                    None  # neutral study-scope view, not first-task ordering
                )
            el.set("x-data", factory + "(" + json.dumps(cfg) + ")")
        if key and el.tag == "img" and (src := el.get("src")):
            if _safe_reference(src, image=True, local=True) is not None:
                el.set("data-task-src", el.attrib.pop("src"))
    return node


def _section(
    element: tp.Any, source: _Source, output: Path, key: str | None = None
) -> Section:
    node = _prepare(element, source, output, key)
    heading = node.find("h2")
    title = heading.text if heading is not None else "Results"
    if heading is not None:
        node.remove(heading)
    content = html_std.escape(node.text or "") + "".join(
        html.tostring(child, encoding="unicode") for child in node
    )
    return {
        "id": node.get("id"),
        "title": title,
        "group": "Results" if key else "Overview",
        "html": content,
    }


def _summary(source: _Source, output: Path) -> tuple[str, str, str]:
    entries = []
    available = 0
    configured = 0
    analyses = source.record.get("analyses", {})
    for direction in ("decoding", "encoding"):
        if direction not in source.config:
            entries.append(
                f"<div><strong>{direction.title()}</strong><span>Not configured</span></div>"
            )
            continue
        configured += 1
        result = analyses.get(direction)
        if not result or not result.get("n_subjects_scored"):
            entries.append(
                f"<div><strong>{direction.title()}</strong><span>Results unavailable — inspect the original run log</span></div>"
            )
            continue
        available += 1
        metric = metric_label(result.get("metric", "score"))
        count = result["n_subjects_scored"]
        peak = result.get("grand_peak_r")
        detail = f"{count} subjects · {metric}"
        if isinstance(peak, (float, int)):
            detail += f" · peak {peak:.3f}"
        entries.append(
            f"<div><strong>{direction.title()}</strong><span>{html_std.escape(detail)}</span></div>"
        )
    state = (
        "complete"
        if configured and available == configured
        else "partial"
        if available
        else "unavailable"
    )
    state_label = {
        "complete": "Scored",
        "partial": "Partial",
        "unavailable": "Unavailable",
    }[state]
    original = _relative_url(source.path.name, source.path, output)
    directions = [
        direction for direction in ("decoding", "encoding") if direction in source.config
    ]
    pill = verdict_pill_html(aggregate_task_verdicts([(source.record, directions)]))
    text = (
        f"<p class='task-description'>{html_std.escape(source.config.get('description', ''))}</p>"
        f"<div class='task-score-summary'>{''.join(entries)}</div>"
        f"<p class='task-provenance'>{pill} <a href='{html_std.escape(original, quote=True)}'>Original task report</a>"
        " · Existing scored snapshot; tab switching never runs analysis.</p>"
    )
    return text, state, state_label


def _panel_digest(panel: tp.Any) -> str:
    return hashlib.sha256(
        etree.tostring(panel, method="c14n", with_comments=True)
    ).hexdigest()


def _write_presentation(
    output: Path, served_root: Path, page: str, record: dict[str, tp.Any]
) -> None:
    """Publish composition through the same pinned writer as offline exports."""
    with open_output_directory(served_root, output.parent) as parent_fd:
        with contextlib.ExitStack() as stack:
            asset_fd = open_child_directory(parent_fd, f"{output.stem}.assets")
            stack.callback(os.close, asset_fd)
            static_fd = open_child_directory(asset_fd, "_static")
            stack.callback(os.close, static_fd)
            for name, text in static_bundle_contents().items():
                write_text_at(static_fd, name, text)
        write_text_at(parent_fd, output.name, page)
        write_text_at(
            parent_fd,
            record_path_for(output).name,
            json.dumps(record, indent=2, sort_keys=True) + "\n",
        )


def combine_reports(
    paths: tp.Sequence[str | Path],
    output: str | Path,
    *,
    served_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Compose same-snapshot task reports; self-contained copies use export."""
    if len(paths) < 2:
        raise ValueError("combine needs at least two existing task reports")
    output = Path(output).expanduser()
    output = output.parent.resolve() / output.name
    source_paths = [Path(p).expanduser().resolve() for p in paths]
    served_root = (
        Path(served_root).expanduser().resolve()
        if served_root
        else source_paths[0].parent.parent
    )
    if any(not p.is_relative_to(served_root) for p in source_paths):
        raise ValueError("Source reports must lie under the served root")
    resource_cache_root = external_cache_root(served_root, cache_dir)
    sources = [_load(path, served_root, resource_cache_root) for path in source_paths]
    source_entries = {
        entry
        for source in sources
        for entry in (source.path, record_path_for(source.path))
    }
    destinations = [output, record_path_for(output)]
    if any(entry in source_entries for entry in destinations):
        raise ValueError("Output must not overwrite a source report or record")
    if any(_scope(s) != _scope(sources[0]) for s in sources[1:]):
        raise ValueError(
            "Task reports must share study, snapshot, tier/query, neuro settings and cache root"
        )
    keys = [re.sub(r"[^a-z0-9]+", "-", s.task.lower()).strip("-") for s in sources]
    if any(not k for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("Task keys must be nonempty and unique")
    cache_root = sources[0].record.get("cache_deps", {}).get("cache_root")
    if not output.is_relative_to(served_root):
        raise ValueError("Place combined report under the existing served/cache root")
    relative_parent = output.parent.relative_to(served_root)
    if (
        not output.name.endswith("_validation.html")
        or len(relative_parent.parts) != 1
        or relative_parent.name.startswith(".")
        or relative_parent.name == "_static"
    ):
        raise ValueError(
            "Combined output must be <served-root>/<study>/*_validation.html "
            "so the index, export and cleanup can discover its record."
        )
    shared: list[Section] = []
    first = sources[0]
    # Source-level facts may be shared; task targets, analysis resampling and
    # preprocessing stay in their task panels. New fMRI metadata remains
    # explicit in the combined overview, not buried in the Modality string.
    meta = first.record.get("index", {})
    projection = _projection(first.config) or {}
    scope_text = (
        f"<p>{html_std.escape(str(meta.get('device', '')))} · "
        f"{html_std.escape(str(meta.get('tier', 'base')))}</p>"
        "<p>One scientific snapshot, with independent task results below. "
        "All scores, figures, exclusions and settings are reused unchanged.</p>"
    )
    shared_fields = {
        "Modality",
        "Participants",
        "fMRI TR",
        "BOLD source space",
        "Projection",
        "Display surface",
    }
    shared_rows = []
    for row in first.tree.xpath("//section[@id='overview']//tr"):
        row = _prepare(row, first, output, None)
        cells = row.xpath("./th|./td")
        if len(cells) == 2 and cells[0].text_content().strip() in shared_fields:
            shared_rows.append(
                (cells[0].text_content().strip(), cells[1].text_content().strip())
            )
    if shared_rows:
        from .report._common import _kv_table

        scope_text += _kv_table(shared_rows)
    elif projection:
        scope_text += f"<p>Projection: {html_std.escape(str(projection.get('atlas') or projection.get('mesh') or 'native'))}</p>"
    shared.append(
        {
            "id": "overview",
            "title": "Study overview",
            "group": "Overview",
            "html": scope_text,
        }
    )
    manifests = []
    for source in sources:
        configs = [
            _widget_config(el, "eventsBrowser")
            for el in source.tree.xpath("//*[@x-data]")
        ]
        manifests.append(
            next((c.get("manifest") for c in configs if c is not None), None)
        )
    if any(m != manifests[0] for m in manifests[1:]):
        raise ValueError("Task reports have different study-scope Events manifests")
    for element in first.sections:
        if element.get("id") in ("references", "study-overview", "events"):
            section = _section(element, first, output)
            if section["id"] == "events":
                section["html"] = (
                    "<p class='task-provenance'>Shared study-scope events (before task-specific transforms).</p>"
                    + section["html"]
                )
            shared.append(section)
    shared.append(
        {
            "id": "results",
            "title": "Results by task",
            "group": "Results",
            "html": '<p class="section-description">'
            + html_std.escape(wording("descriptions", "sections")["Results by task"])
            + "</p>",
        }
    )
    panels = []
    for source, key in zip(sources, keys):
        summary, state, state_label = _summary(source, output)
        sections = []
        for element in source.sections:
            if element.get("id") in ("references", "study-overview", "events"):
                continue
            decoding = source.record.get("analyses", {}).get("decoding", {})
            n_scored = (
                decoding.get("n_subjects_scored") if isinstance(decoding, dict) else None
            )
            if element.get("id") == "decoding" and type(n_scored) is int and n_scored > 0:
                figure = source.record.get("index", {}).get("figures", {}).get("decoding")
                if not figure:
                    raise ValueError(f"{source.task}: missing cached decoding figure")
                if _safe_reference(figure, local=True) is None:
                    raise ValueError(f"{source.task}: unsafe cached decoding figure URL")
                from .single_file import _read_resource, _resolve

                figure_path = _resolve(
                    served_root,
                    source.path,
                    figure,
                    resource_cache_root,
                    source.resource_cache_tops,
                )
                if figure_path is None:
                    raise FileNotFoundError(
                        f"{source.task}: cached decoding figure is missing or outside the served tree"
                    )
                try:
                    _read_resource(
                        figure_path,
                        served_root,
                        resource_cache_root,
                        source.resource_cache_tops,
                    )
                except (OSError, ValueError) as exc:
                    raise FileNotFoundError(
                        f"{source.task}: cached decoding figure is missing or outside the served tree"
                    ) from exc
                # The detached fragment boundary converts cached HTML to inert
                # static image data; source JavaScript is never embedded.
                element = copy.deepcopy(element)
                for child in list(element):
                    if child.tag not in ("h2", "p") and "figure-toolbar" not in child.get(
                        "class", ""
                    ):
                        element.remove(child)
                frame = html.Element(
                    "iframe", src=figure, title=f"{source.task} decoding curve"
                )
                frame.set("class", "cached-decoding-frame")
                frame.set("style", "width:100%;height:auto")
                element.append(frame)
            elif element.get("id") == "decoding":
                element = copy.deepcopy(element)
                for child in list(element):
                    if child.tag != "h2":
                        element.remove(child)
                note = html.Element("p")
                note.text = "No scored decoding subjects."
                element.append(note)
            sections.append(_section(element, source, output, key))
        panels.append(
            {
                "key": key,
                "label": source.task.replace("_", " ").title(),
                "state": state,
                "state_label": state_label,
                "summary_html": summary,
                "sections": sections,
            }
        )
    overall = aggregate_task_verdicts(
        (
            source.record,
            [
                direction
                for direction in ("decoding", "encoding")
                if direction in source.config
            ],
        )
        for source in sources
    )
    shared.insert(
        -1,
        {
            "id": "validation-verdict",
            "title": "Validation Verdict",
            "group": "Overview",
            "html": verdict_pill_html(overall)
            + "<p>Overall verdict across all source tasks. An OK verdict requires every task's verdict and configured results to be available.</p>",
        },
    )
    asset_root = output.parent / f"{output.stem}.assets"
    static_url = cache_urls.cache_relative_url(
        asset_root / "_static", output.parent, served_root
    )
    if static_url is None:
        raise ValueError(
            f"Combined report assets are outside the served root: {asset_root}"
        )
    page = render_report(
        f"{first.config['study_name']}: All task results",
        shared,
        generated=f"Scientific snapshot {first.record.get('generated_at')}",
        verdict=overall,
        static_url=static_url,
        served_root_url=os.path.relpath(served_root, output.parent) + "/",
        task_panels=panels,
    )
    page_tree = html.document_fromstring(page)
    panel_digests = {
        panel.get("data-task-panel"): _panel_digest(panel)
        for panel in page_tree.xpath(
            "//main/section[@id='results']/div/div[@data-task-panel]"
        )
    }
    # A presentation record owns no analysis/cache entries. References union
    # source dependencies so tree-shaking can protect every task's artifacts.
    dependencies = {
        "cache_root": cache_root,
        "complete": all(
            s.record.get("cache_deps", {}).get("complete", True) for s in sources
        ),
        "owned": {},
    }
    for field in ("top_level", "branches"):
        values = [
            x for s in sources for x in s.record.get("cache_deps", {}).get(field, [])
        ]
        dependencies[field] = list(
            {json.dumps(x, sort_keys=True): x for x in values}.values()
        )
    record = {
        "layout": "tabs",
        "presentation_assets": os.path.relpath(asset_root / "_static", served_root),
        "render_only": True,
        "verdict": overall,
        "generated_at": datetime.now(UTC).isoformat(),
        "scientific_generated_at": first.record.get("generated_at"),
        "invocation_id": first.record["invocation_id"],
        "effective_query": first.record["effective_query"],
        "sources": [
            {
                "task": s.task,
                "report": os.path.relpath(s.path, output.parent),
                "panel_sha256": panel_digests[key],
                "verdict": s.record.get("verdict"),
            }
            for s, key in zip(sources, keys)
        ],
        "index": {
            **meta,
            "task": "All tasks",
            "task_name": None,
            "verdict": overall,
            "report": os.path.relpath(output, served_root),
            "snapshot_key": parse_report_stem(output.stem)[0],
            "figures": {},
            "primary": None,
            "primary_kind": None,
        },
        "cache_deps": dependencies,
    }
    _write_presentation(output, served_root, page, record)
    return output
