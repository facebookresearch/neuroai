# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validation Verdict section (human-readable mirror of ``summary.json``)."""

import html
import typing as tp

from .._wording import wording
from ..template import verdict_pill_html

_VERDICT_DESCRIPTIONS = wording("verdict", "descriptions")
_UNKNOWN_VERDICT_DESCRIPTION = wording("verdict", "fallback")["description"]


def _verdict_num(value: tp.Any, places: int = 3) -> str:
    """Format a possibly-missing numeric verdict field for the report table."""
    if value is None:
        return "&mdash;"
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return html.escape(str(value))


def _build_verdict_html(summary: dict[str, tp.Any]) -> str:
    """Render the machine-readable verdict as the report's top section.

    Shows the overall verdict pill and a brief diagnostic description, a
    per-analysis table (metric, chance, peak r @ t, mean r, p-value, % participants
    above chance, flags, verdict), and the list of verdict reasons -- a
    human-readable mirror of ``summary.json``.
    """
    verdict = str(summary.get("verdict", "no_signal_check"))
    description = _VERDICT_DESCRIPTIONS.get(verdict, _UNKNOWN_VERDICT_DESCRIPTION)
    parts: list[str] = [
        '<p style="margin:0 0 0.8rem; font-size:1.05rem;">Overall verdict: '
        f"{verdict_pill_html(verdict)}</p>",
        '<p class="verdict-description" '
        'style="color:var(--color-foreground-secondary); margin:0 0 1rem;">'
        f"{html.escape(description)}</p>",
    ]

    meta_bits: list[str] = []
    if summary.get("tier"):
        meta_bits.append(f"tier <code>{html.escape(str(summary['tier']))}</code>")
    if summary.get("modality"):
        meta_bits.append(f"modality <code>{html.escape(str(summary['modality']))}</code>")
    window = summary.get("epoch_window")
    if window and all(w is not None for w in window):
        meta_bits.append(
            f"window [{_verdict_num(window[0], 2)}, {_verdict_num(window[1], 2)}] s"
        )
    if meta_bits:
        parts.append(
            '<p style="color:var(--color-foreground-secondary); margin:0 0 1rem;">'
            + " &middot; ".join(meta_bits)
            + "</p>"
        )

    analyses = summary.get("analyses") or {}
    if analyses:
        header = (
            "<tr>"
            + "".join(
                f"<th>{h}</th>"
                for h in (
                    "Analysis",
                    "Verdict",
                    "Metric",
                    "Chance",
                    "Peak (r @ t)",
                    "Mean r",
                    "p",
                    "% part &gt; chance",
                    "Flags",
                )
            )
            + "</tr>"
        )
        body_rows: list[str] = []
        for name, block in analyses.items():
            peak_r = block.get("grand_peak_r")
            peak_t = block.get("grand_peak_time")
            peak_cell = (
                _verdict_num(peak_r)
                if peak_t is None
                else f"{_verdict_num(peak_r)} @ {_verdict_num(peak_t, 2)}s"
            )
            frac = block.get("frac_subjects_above_chance")
            frac_cell = "&mdash;" if frac is None else f"{round(float(frac) * 100)}%"
            flags = block.get("flags") or []
            flags_cell = html.escape(", ".join(flags)) if flags else "&mdash;"
            body_rows.append(
                "<tr>"
                + f"<td>{html.escape(str(name))}</td>"
                + f"<td>{verdict_pill_html(str(block.get('verdict', '')))}</td>"
                + f"<td>{html.escape(str(block.get('metric', '')))}</td>"
                + f"<td>{_verdict_num(block.get('chance'), 2)}</td>"
                + f"<td>{peak_cell}</td>"
                + f"<td>{_verdict_num(block.get('grand_mean_r'))}</td>"
                + f"<td>{_verdict_num(block.get('p_value'))}</td>"
                + f"<td>{frac_cell}</td>"
                + f"<td>{flags_cell}</td>"
                + "</tr>"
            )
        parts.append(
            '<table class="verdict-table"><thead>'
            + header
            + "</thead><tbody>"
            + "".join(body_rows)
            + "</tbody></table>"
        )

    reasons = summary.get("verdict_reasons") or []
    if reasons:
        items = "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons)
        parts.append(
            '<p style="margin:1rem 0 0.3rem; font-weight:600;">Reasons</p>'
            f"<ul>{items}</ul>"
        )
    return "\n".join(parts)
