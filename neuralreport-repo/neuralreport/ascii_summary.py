# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ASCII rendering of a validation verdict for terminals and PR bodies.

The HTML report (``<slug>_validation.html``) is rich but needs a browser; this
module renders the *headline* of a ``summary.json`` verdict as plain text -- a
sparkline of the grand-average score curve plus a one-line stats row per
analysis -- so a reviewer (or an automation loop pasting into a PR body) sees
the verdict and its shape without opening HTML.  See
``docs/internal/proposals/onboard-validate-automation-loop.md`` ("ASCII main
plot").

The renderers consume the plain ``summary.json`` dicts (not live score
arrays), so they work post-hoc on any saved verdict and carry no heavy
dependencies.
"""

import math
import typing as tp

#: Eight-level vertical blocks, lowest -> highest.
_BLOCKS = "▁▂▃▄▅▆▇█"


def _finite(values: tp.Sequence[float | None]) -> list[float]:
    return [v for v in values if v is not None and math.isfinite(v)]


def sparkline(
    values: tp.Sequence[float | None],
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> str:
    """Render *values* as a unicode block sparkline.

    ``lo`` / ``hi`` fix the vertical scale (default: the data min/max).
    Non-finite / missing entries render as a space.  A flat series renders on
    the baseline.
    """
    finite = _finite(values)
    if not finite:
        return ""
    lo = min(finite) if lo is None else lo
    hi = max(finite) if hi is None else hi
    span = hi - lo
    if span <= 0:
        return _BLOCKS[0] * len(values)
    cells: list[str] = []
    last = len(_BLOCKS) - 1
    for v in values:
        if v is None or not math.isfinite(v):
            cells.append(" ")
            continue
        frac = (v - lo) / span
        idx = max(0, min(last, round(frac * last)))
        cells.append(_BLOCKS[idx])
    return "".join(cells)


def _fmt(value: float | None, places: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def _render_analysis(name: str, block: dict[str, tp.Any]) -> list[str]:
    """Lines for one analysis: a sparkline row (when a curve exists) + a stats row."""
    metric = block.get("metric", "?")
    chance = block.get("chance")
    verdict = block.get("verdict", "?")
    flags = block.get("flags") or []
    peak_r = block.get("grand_peak_r")
    peak_t = block.get("grand_peak_time")

    header = f"{name} ({metric}, chance={_fmt(chance, 2)})  {verdict}"
    if flags:
        header += f"  flags={list(flags)}"
    lines = [header]

    curve = block.get("curve")
    if curve and curve.get("values"):
        values = curve["values"]
        times = curve.get("times") or []
        spark = sparkline(values)
        if times:
            stats = (
                f"  {spark}  peak r={_fmt(peak_r)} @ {_fmt(peak_t, 2)}s"
                f"   ({_fmt(times[0], 2)}s … {_fmt(times[-1], 2)}s)"
            )
        else:
            stats = f"  {spark}  peak r={_fmt(peak_r)} @ {_fmt(peak_t, 2)}s"
        lines.append(stats)
    else:
        lines.append(f"  peak r={_fmt(peak_r)} @ {_fmt(peak_t, 2)}s")

    sig = _significance_line(block)
    if sig:
        lines.append(sig)
    return lines


def _significance_line(block: dict[str, tp.Any]) -> str:
    """Optional second stats row with the across-participant significance summary."""
    bits: list[str] = []
    mean_r = block.get("grand_mean_r")
    if mean_r is not None:
        bits.append(f"mean r={_fmt(mean_r)}")
    p_value = block.get("p_value")
    if p_value is not None:
        bits.append(f"p={_fmt(p_value)}")
    frac = block.get("frac_subjects_above_chance")
    if frac is not None:
        bits.append(f"{round(frac * 100)}% part>chance")
    return "  " + "  ".join(bits) if bits else ""


def render_summary(summary: dict[str, tp.Any]) -> str:
    """Render a single (task's) ``summary.json`` verdict as a text block."""
    study = summary.get("study", "?")
    task = summary.get("task")
    tier = summary.get("tier")
    verdict = summary.get("verdict", "?")
    modality = summary.get("modality")
    window = summary.get("epoch_window")

    title = study if task is None else f"{study} [{task}]"
    head = f"{title}  tier={tier}  ->  verdict: {verdict}"
    meta_bits = []
    if modality:
        meta_bits.append(f"modality={modality}")
    if window:
        meta_bits.append(f"window=[{_fmt(window[0], 2)}, {_fmt(window[1], 2)}]s")
    lines = [head]
    if meta_bits:
        lines.append("  ".join(meta_bits))

    analyses = summary.get("analyses") or {}
    for name, block in analyses.items():
        lines.append("")
        lines.extend(_render_analysis(name, block))
    return "\n".join(lines)


def render_ascii_report(
    *,
    study: str,
    tier: str | None,
    verdict: str,
    task_summaries: tp.Sequence[dict[str, tp.Any]],
) -> str:
    """Render the rolled-up verdict across one or more task summaries.

    For multi-task studies this stacks each task's :func:`render_summary` under a
    single header carrying the overall (worst) verdict.
    """
    bar = "=" * 60
    header = f"{study}  tier={tier}  ->  VERDICT: {verdict}"
    chunks = [bar, header, bar]
    for summary in task_summaries:
        chunks.append("")
        chunks.append(render_summary(summary))
    if not task_summaries:
        chunks.append("(no verdicts found)")
    return "\n".join(chunks)
