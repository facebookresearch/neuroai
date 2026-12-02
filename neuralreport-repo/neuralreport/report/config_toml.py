# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validation Configuration section: environment versions + merged-config TOML."""

import html
import importlib.metadata
import re
import typing as tp

from .._utils import toml_clean
from ..config import StudyValidation


def _get_package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _prune_empty(value: tp.Any) -> tp.Any:
    """Recursively drop empty containers so they don't render as noise in the TOML.

    Empty sub-tables come from defaults meaning "inherit the top-level value",
    and empty strings are unset placeholders. Scalars and lists (including
    explicit empty lists) are kept so serialization does not change their meaning.
    """
    if isinstance(value, dict):
        pruned: dict[str, tp.Any] = {}
        for key, val in value.items():
            cleaned = _prune_empty(val)
            if isinstance(cleaned, (dict, str)) and len(cleaned) == 0:
                continue
            pruned[key] = cleaned
        return pruned
    return value


# Rendered as consecutive ``#`` comment lines above the [infra] table (one
# tomlkit.comment per entry) rather than one long semicolon-joined line.
_INFRA_NOTE = (
    "NOTE: [infra] is environment-specific (cluster, partition, resources).",
    "Adjust it to match where this validation is run.",
)


def _config_to_toml(validation: StudyValidation, study_name: str = "") -> str:
    """Serialise the fully-merged validation config to a TOML string.

    The *validation* object already reflects the effective configuration for
    this run (study-level defaults with any per-task overrides merged in), so
    dumping it yields the complete config needed to reproduce the report.
    ``None`` fields (unconfigured steps) are dropped because TOML has no null;
    the optional *study_name* is emitted first to mirror the source ``*.toml``
    files.
    """
    import copy

    import tomlkit

    data = validation.model_dump(mode="json", exclude_none=True)

    # Resolve inherited defaults: an empty ``{}`` in a step means "inherit the
    # top-level value", so fill each analysis step with its *effective*
    # neuro/extractor/model/cv/scoring before serialising.  This makes the
    # decoding/encoding (and TRF) settings explicit in the report instead of
    # rendering as empty tables.
    shared = {k: data.get(k) for k in ("neuro", "extractor", "model", "cv", "scoring")}
    for step, step_config in (
        ("decoding", validation.decoding),
        ("encoding", validation.encoding),
    ):
        cfg = data.get(step)
        if step_config is None or not isinstance(cfg, dict):
            continue
        if (
            step_config.method != "stepwise_ridge"
            and "aggregation" not in step_config.model_fields_set
        ):
            # Do not turn an implicit fallback into a conflicting explicit value.
            cfg.pop("aggregation", None)
        for k in ("extractor", "model", "cv", "scoring"):
            if not cfg.get(k) and shared.get(k):
                cfg[k] = copy.deepcopy(shared[k])

    data = _prune_empty(toml_clean(data))
    doc = tomlkit.document()
    if study_name:
        doc["study_name"] = study_name
    for key, value in data.items():
        if key == "infra" and isinstance(value, dict):
            # Flag [infra] as environment-specific with leading comment lines.
            tbl = tomlkit.table()
            for note_line in _INFRA_NOTE:
                tbl.add(tomlkit.comment(note_line))
            for k, v in value.items():
                tbl[k] = v
            doc["infra"] = tbl
        else:
            doc[key] = value
    return tomlkit.dumps(doc)


_TOML_TABLE_RE = re.compile(r"^(\s*)(\[\[?[^\]]*\]?\])(\s*)$")
_TOML_KEYLINE_RE = re.compile(r"^(\s*)([^=#\s]+)(\s*=\s*)(.*)$")
_TOML_STRING_RE = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'")
_TOML_BOOL_RE = re.compile(r"\b(?:true|false)\b")
_TOML_NUMBER_RE = re.compile(r"[+-]?(?:\d[\d_]*\.\d*|\.\d+|\d[\d_]*)(?:[eE][+-]?\d+)?")


def _highlight_toml_value(text: str) -> str:
    """Highlight the value portion of a TOML line (strings/numbers/bools)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "#":
            out.append(f'<span class="tok-comment">{html.escape(text[i:])}</span>')
            break
        m = _TOML_STRING_RE.match(text, i)
        if m:
            out.append(f'<span class="tok-str">{html.escape(m.group())}</span>')
            i = m.end()
            continue
        m = _TOML_BOOL_RE.match(text, i)
        if m:
            out.append(f'<span class="tok-bool">{html.escape(m.group())}</span>')
            i = m.end()
            continue
        m = _TOML_NUMBER_RE.match(text, i)
        if m:
            out.append(f'<span class="tok-num">{html.escape(m.group())}</span>')
            i = m.end()
            continue
        out.append(html.escape(text[i]))
        i += 1
    return "".join(out)


def _highlight_toml(toml_text: str) -> str:
    """Render TOML source as syntax-highlighted, HTML-escaped markup.

    Produces ``<span>``-wrapped tokens (keys, tables, strings, numbers,
    booleans, comments) styled by the report stylesheet, so highlighting works
    offline with no client-side dependency.
    """
    lines: list[str] = []
    for line in toml_text.splitlines():
        if line.lstrip().startswith("#"):
            lines.append(f'<span class="tok-comment">{html.escape(line)}</span>')
            continue
        m = _TOML_TABLE_RE.match(line)
        if m:
            indent, table, trail = m.groups()
            lines.append(
                f"{html.escape(indent)}"
                f'<span class="tok-table">{html.escape(table)}</span>'
                f"{html.escape(trail)}"
            )
            continue
        m = _TOML_KEYLINE_RE.match(line)
        if m:
            indent, key, eq, value = m.groups()
            lines.append(
                f"{html.escape(indent)}"
                f'<span class="tok-key">{html.escape(key)}</span>'
                f"{html.escape(eq)}"
                f"{_highlight_toml_value(value)}"
            )
            continue
        lines.append(_highlight_toml_value(line))
    return "\n".join(lines)


def _config_toml_block_html(validation: StudyValidation, study_name: str = "") -> str:
    """Build the merged-config TOML block: highlighted code + a copy button."""
    highlighted = _highlight_toml(_config_to_toml(validation, study_name))
    return (
        '<div class="code-block" data-lang="toml">'
        '<div class="code-block-bar">'
        '<span class="code-block-lang">TOML</span>'
        '<button type="button" class="copy-btn" data-copy-target="merged-config-toml">'
        "Copy</button>"
        "</div>"
        '<pre><code id="merged-config-toml" class="language-toml">'
        f"{highlighted}"
        "</code></pre>"
        "</div>"
    )


def _build_validation_config_html(
    validation: StudyValidation, study_name: str = ""
) -> str:
    """Build the replication-level configuration block (rendered last).

    Leads with the **Environment** (package versions), followed by a
    collapsible **Full Configuration (TOML)** block holding the complete
    effective config (defaults merged with overrides, inherited step settings
    resolved) with syntax highlighting and a copy button.

    Parameters
    ----------
    validation : StudyValidation
        Declarative validation config.
    study_name : str
        Study class name, emitted as the leading ``study_name`` TOML key.
    """
    parts: list[str] = []

    # Environment — package versions used for this run (shown first).  Covers the
    # neuralset stack plus the analysis packages whose versions can change results
    # (``scikit-learn`` is the distribution name; the import name is ``sklearn``).
    parts.append("<h3>Environment</h3>")
    parts.append("<ul>")
    for pkg in (
        "neuralreport",
        "neuralset",
        "neuralfetch",
        "mne",
        "mne_bids",
        "numpy",
        "scikit-learn",
        "torch",
    ):
        parts.append(f"<li><strong>{pkg}</strong>: {_get_package_version(pkg)}</li>")
    parts.append("</ul>")

    # Full merged configuration (defaults + overrides) as copy-pasteable TOML,
    # tucked inside a collapsible block so it can be expanded or hidden.
    parts.append('<details class="config-details">')
    parts.append("<summary><strong>Full Configuration (TOML)</strong></summary>")
    parts.append(
        '<p style="color:var(--color-foreground-secondary); margin:0.6em 0;">'
        "The complete effective configuration for this run — study defaults "
        "merged with any per-task overrides. Copy it to reproduce the report.</p>"
    )
    parts.append(_config_toml_block_html(validation, study_name))
    parts.append("</details>")

    return "\n".join(parts)
