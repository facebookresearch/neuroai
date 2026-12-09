# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared plot styling: model names and colors, legends, the bar-chart grid
renderers, and figure saving."""

from __future__ import annotations

import typing as tp
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.offsetbox as offsetbox
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.collections import LineCollection
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Circle, Patch, PathPatch, Polygon, Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Transform, blended_transform_factory

if tp.TYPE_CHECKING:
    import pandas as pd

from neuralbench.plots import _constants
from neuralbench.plots._models import lookup_by_name

# ---------------------------------------------------------------------------
# Model-name formatting
# ---------------------------------------------------------------------------


def format_params(n: int, precise_below: int = 1_000) -> str:
    """A compact count: ``"69.2M"``, ``"36K"``, and one decimal on thousands below
    *precise_below* (``1456`` -> ``"1K"`` by default, ``"1.5K"`` with 10_000)."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= precise_below:
        return f"{n / 1_000:.0f}K"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def with_year(name: str) -> str:
    """Append param count and publication year, e.g. ``'REVE (69.2M; 2025)'``.

    A model without backbone parameters shows 0, e.g. ``'Identity (0)'``.
    """
    year = _constants.MODEL_YEAR.get(name)
    params = _constants.MODEL_PARAMS.get(name)
    parts: list[str] = []
    if params is not None:
        parts.append(format_params(params))
    if year:
        parts.append(str(year))
    return f"{name} ({'; '.join(parts)})" if parts else name


def base_name(name: str) -> str:
    """Strip a trailing parenthesised suffix added by :func:`with_year`."""
    if name.endswith(")") and " (" in name:
        base, _, _ = name.rpartition(" (")
        return base
    return name


def _color_of(color_dict: dict[str, str], name: str) -> str:
    """``color_dict[name]``, else the color of a variant with the same base name:
    :func:`build_color_dict` keeps one variant per base name, e.g. one of
    ``"X (AP-FT)"`` and ``"X (LoRA r8 attentive)"``."""
    if name in color_dict:
        return color_dict[name]
    base = base_name(name)
    return next(
        (color for key, color in color_dict.items() if base_name(key) == base),
        "#888888",
    )


def _group_members(
    models: list[str], group: tp.Sequence[str], keep_order: bool
) -> list[str]:
    """Members of *models* in display group *group* (base names).

    In the group's canonical order, or in the order of *models* when
    *keep_order* (e.g. bars sorted by rank).
    """
    if keep_order:
        return [m for m in models if base_name(m) in set(group)]
    base_to_full = {base_name(m): m for m in models}
    return [base_to_full[m] for m in group if m in base_to_full]


def within_category_labels(display_models: list[str]) -> dict[str, str]:
    """A letter per task-specific and per foundation model of *display_models*
    (``A``, ``B``, ... in each family's display order), keyed by base name;
    baselines have none."""
    labels: dict[str, str] = {}
    for group in (_constants.CLASSIC_DISPLAY, _constants.FM_DISPLAY):
        present = [base_name(m) for m in _group_members(display_models, group, False)]
        for idx, name in enumerate(present):
            labels[name] = chr(ord("A") + idx)
    return labels


class _LabeledPatch:
    """Legend handle: a filled swatch carrying an optional within-category label.

    Rendered by :class:`_LabeledPatchHandler`; register the pair via
    ``fig.legend(..., handler_map={_LabeledPatch: _LabeledPatchHandler()})``.
    """

    def __init__(self, color: str, label: str | None = None) -> None:
        self.color = color
        self.label = label


class _LabeledPatchHandler(HandlerBase):
    """Draw a filled rectangle with a small centered label for :class:`_LabeledPatch`."""

    def create_artists(  # noqa: D102  (matplotlib handler protocol)
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        rect = Rectangle(
            (-xdescent, -ydescent),
            width,
            height,
            facecolor=orig_handle.color,
            edgecolor="none",
            transform=trans,
        )
        artists: list[tp.Any] = [rect]
        if orig_handle.label is not None:
            txt = Text(
                -xdescent + width / 2.0,
                -ydescent + height / 2.0,
                orig_handle.label,
                ha="center",
                va="center_baseline",  # "center" counts the descent: capitals sat high
                fontsize=max(fontsize * 0.66, 5.0),
                color=SLOT_LABEL_COLOR,
                fontweight="bold",
                transform=trans,
            )
            artists.append(txt)
        return artists


class _AdaptationIcon:
    """Legend handle: pictogram of an adaptation strategy.

    Rendered by :class:`_AdaptationIconHandler`; *strategy* must be a key of
    :data:`_ICON_DRAWERS`.
    """

    def __init__(self, strategy: str) -> None:
        self.strategy = strategy


_ICON_INK = "#444444"
_FLAME_PATH = mpath.Path(
    [
        (0.50, 0.03),
        (0.18, 0.03),
        (0.10, 0.30),
        (0.22, 0.52),
        (0.30, 0.68),
        (0.44, 0.74),
        (0.46, 0.98),
        (0.64, 0.82),
        (0.84, 0.66),
        (0.82, 0.38),
        (0.80, 0.14),
        (0.68, 0.03),
        (0.50, 0.03),
    ],
    [mpath.Path.MOVETO] + [mpath.Path.CURVE4] * 12,
)
_FLAME_CORE_PATH = mpath.Path(
    [
        (0.50, 0.08),
        (0.36, 0.08),
        (0.31, 0.24),
        (0.38, 0.36),
        (0.43, 0.45),
        (0.50, 0.48),
        (0.52, 0.62),
        (0.61, 0.52),
        (0.69, 0.42),
        (0.66, 0.27),
        (0.64, 0.14),
        (0.58, 0.08),
        (0.50, 0.08),
    ],
    [mpath.Path.MOVETO] + [mpath.Path.CURVE4] * 12,
)


def _snowflake(lw: float, transform: Transform, color: str = "#5b7183") -> list[Artist]:
    center = np.array([0.5, 0.5])
    segments: list[np.ndarray] = []
    for k in range(6):
        arm = np.pi / 2 + k * np.pi / 3
        direction = np.array([np.cos(arm), np.sin(arm)])
        segments.append(np.array([center, center + 0.46 * direction]))
        fork = center + 0.28 * direction
        for side in (-1, 1):
            branch = arm + side * np.pi / 4
            twig = 0.17 * np.array([np.cos(branch), np.sin(branch)])
            segments.append(np.array([fork, fork + twig]))
    return [
        LineCollection(
            segments,
            colors=color,
            linewidths=lw * 1.5,
            capstyle="round",
            transform=transform,
        )
    ]


def _magnifier(lw: float, transform: Transform) -> list[Artist]:
    return [
        LineCollection(
            [[(0.64, 0.36), (0.92, 0.08)]],
            colors=_ICON_INK,
            linewidths=lw * 2.2,
            capstyle="round",
            transform=transform,
        ),
        Circle(
            (0.42, 0.58),
            0.30,
            facecolor="#e3f0fa",
            edgecolor=_ICON_INK,
            linewidth=lw * 1.3,
            transform=transform,
        ),
        *[
            Circle((x, 0.58), 0.045, color=_ICON_INK, transform=transform)
            for x in (0.29, 0.42, 0.55)
        ],
    ]


def _hourglass(lw: float, transform: Transform) -> list[Artist]:
    return [
        *[
            Polygon(
                bulb,
                facecolor=fill,
                edgecolor=_ICON_INK,
                linewidth=lw,
                transform=transform,
            )
            for bulb, fill in [
                ([(0.2, 0.9), (0.8, 0.9), (0.5, 0.5)], "#fdfaf3"),
                ([(0.5, 0.5), (0.2, 0.1), (0.8, 0.1)], "#c8861a"),
            ]
        ],
        LineCollection(
            [[(0.12, 0.93), (0.88, 0.93)], [(0.12, 0.07), (0.88, 0.07)]],
            colors=_ICON_INK,
            linewidths=lw * 2.2,
            capstyle="round",
            transform=transform,
        ),
    ]


def _flame(lw: float, transform: Transform) -> list[Artist]:
    return [
        PathPatch(
            _FLAME_PATH, facecolor="#e8590c", edgecolor="none", transform=transform
        ),
        PathPatch(
            _FLAME_CORE_PATH, facecolor="#ffc94d", edgecolor="none", transform=transform
        ),
    ]


_IconDrawer = tp.Callable[[float, Transform], list[Artist]]


def _probe_first(drawer: _IconDrawer) -> _IconDrawer:
    """*drawer*'s icon with a small snowflake in its top-left corner: the
    frozen probe phase before the adaptation."""

    def draw(lw: float, transform: Transform) -> list[Artist]:
        # the icon shrinks into the bottom right to clear the corner
        base = Affine2D().scale(0.84).translate(0.16, 0.0) + transform
        corner = Affine2D().scale(0.46).translate(0.0, 0.54) + transform
        return [
            *drawer(lw, base),
            *_snowflake(lw * 1.6, corner, color="white"),  # halo
            *_snowflake(lw * 0.7, corner),
        ]

    return draw


# Frozen backbone, token search, low-rank bottleneck, everything trains; the
# probe-first variants of the last two carry a snowflake.
_ICON_DRAWERS: dict[str, _IconDrawer] = {
    "frozen": _snowflake,
    "frozen-attentive": _magnifier,
    "lora": _hourglass,
    "lplora": _probe_first(_hourglass),
    "ft": _flame,
    "lpft": _probe_first(_flame),
}


def _icon_key(mode: _constants.AdaptationMode) -> str:
    """:data:`_ICON_DRAWERS` key: the frozen attentive probe has its own icon."""
    if mode.approach == "frozen" and mode.probe == "attentive":
        return "frozen-attentive"
    return mode.approach


_ICON_SIZE_SCALE = 2.8  # x handle height: spans a two-line title
_ICON_LW_SCALE = 0.09  # x font size


class _AdaptationIconHandler(HandlerBase):
    """Draw the :class:`_AdaptationIcon` pictogram, sized to span a two-line label."""

    def create_artists(  # noqa: D102  (matplotlib handler protocol)
        self,
        legend,
        orig_handle,
        xdescent,
        ydescent,
        width,
        height,
        fontsize,
        trans,
    ):
        size = height * _ICON_SIZE_SCALE
        x0 = -xdescent + width - size
        y0 = -ydescent + (height - size) / 2
        unit = Affine2D().scale(size).translate(x0, y0) + trans
        return _ICON_DRAWERS[orig_handle.strategy](fontsize * _ICON_LW_SCALE, unit)


NUMBERED_LEGEND_HANDLER_MAP: dict[type, HandlerBase] = {
    _LabeledPatch: _LabeledPatchHandler(),
    _AdaptationIcon: _AdaptationIconHandler(),
}

SLOT_LABEL_COLOR = "#ffffff"
EMPTY_SLOT_LABEL_COLOR = "#777777"  # no bar: drawn on the white axes background


# ---------------------------------------------------------------------------
# Color mapping
# ---------------------------------------------------------------------------


def _hex(rgba: tuple) -> str:
    r, g, b = (int(c * 255) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def build_color_dict(models: list[str], keep_order: bool = False) -> dict[str, str]:
    """One color per model: a Blues / Oranges / Greys gradient over the
    task-specific / foundation / baseline models, in canonical order or, with
    *keep_order*, in the order of *models*; the Handcrafted baseline in green."""
    colors: dict[str, str] = {}
    for group, cmap, lo, span in (
        (_constants.CLASSIC_DISPLAY, cm.Blues, 0.35, 0.55),  # type: ignore[attr-defined]
        (_constants.FM_DISPLAY, cm.Oranges, 0.35, 0.55),  # type: ignore[attr-defined]
        (_constants.DUMMY_DISPLAY, cm.Greys, 0.30, 0.25),  # type: ignore[attr-defined]
    ):
        members = _group_members(models, group, keep_order)
        for i, name in enumerate(members):
            colors[name] = _hex(cmap(lo + span * i / max(len(members) - 1, 1)))
    base_to_full = {base_name(m): m for m in models}
    if "Handcrafted" in base_to_full:
        colors[base_to_full["Handcrafted"]] = _constants.FEATURE_BASED_COLOR
    return colors


def ordered_models(display_models: list[str]) -> list[str]:
    """*display_models* in classic / FM / dummy display order; models in no display
    list are dropped, with a warning."""
    groups = (_constants.CLASSIC_DISPLAY, _constants.FM_DISPLAY, _constants.DUMMY_DISPLAY)
    known = {name for group in groups for name in group}
    unknown = sorted({base_name(m) for m in display_models} - known)
    if unknown:
        warnings.warn(
            f"Models not in any display list (will be excluded from plots): "
            f"{unknown}. Add them to CLASSIC_DISPLAY, FM_DISPLAY, or "
            f"DUMMY_DISPLAY in _constants.py.",
            stacklevel=2,
        )
    return [m for group in groups for m in _group_members(display_models, group, False)]


def order_models_with_baselines_first(display_models: list[str]) -> list[str]:
    """:func:`ordered_models` with the baselines first: the bar charts read from
    the cheapest models to the most expensive."""
    model_order = ordered_models(display_models)
    baselines = _group_members(display_models, _constants.DUMMY_DISPLAY, False)
    return baselines + [m for m in model_order if m not in baselines]


def darken(hex_color: str) -> str:
    """A darker shade of *hex_color*, for edges."""
    r, g, b = (int(hex_color[k : k + 2], 16) for k in (1, 3, 5))
    return f"#{int(r * 0.65):02x}{int(g * 0.65):02x}{int(b * 0.65):02x}"


# ---------------------------------------------------------------------------
# Group-label colors (for tick labels on rank plots)
# ---------------------------------------------------------------------------

GROUP_LABEL_COLORS = {
    "classic": cm.Blues(0.8),  # type: ignore[attr-defined]
    "fm": cm.Oranges(0.8),  # type: ignore[attr-defined]
    "dummy": cm.Greys(0.55),  # type: ignore[attr-defined]
}


def group_color(name: str) -> tuple:
    """Return the group-palette color for a display model *name*."""
    entry = lookup_by_name(name)
    if entry is not None:
        if entry.family == "classic":
            return GROUP_LABEL_COLORS["classic"]
        if entry.family == "foundation":
            return GROUP_LABEL_COLORS["fm"]
    return GROUP_LABEL_COLORS["dummy"]


# ---------------------------------------------------------------------------
# Two-tone y-tick labels (rank plots)
# ---------------------------------------------------------------------------


def apply_two_tone_labels(
    fig: plt.Figure,  # type: ignore[name-defined]
    ax: plt.Axes,  # type: ignore[name-defined]
    fontsize: int,
) -> None:
    """Re-render y-tick labels with model name in group color and metadata grayed out.

    Two-part labels are drawn as one packed box anchored at the tick, so the
    parts stay adjacent at any output resolution.
    """
    fig.set_layout_engine("none")
    to_tick = blended_transform_factory(ax.transAxes, ax.transData)
    tick = ax.yaxis.majorTicks[0]
    # the stubs type Tick.get_pad as returning None; it returns the pad in points
    pad: float = tick.get_pad()  # type: ignore[func-returns-value,assignment]
    label_offset = -(tick.get_tick_padding() + pad)
    for label in ax.get_yticklabels():
        full = label.get_text()
        base = base_name(full)
        label.set_fontsize(fontsize)
        if base == full:
            label.set_color(group_color(base))
            continue
        label.set_visible(False)
        parts: list[Artist] = [
            offsetbox.TextArea(
                base, textprops=dict(color=group_color(base), fontsize=fontsize)
            ),
            offsetbox.TextArea(
                full[len(base) :], textprops=dict(color="#bbbbbb", fontsize=fontsize)
            ),
        ]
        ax.add_artist(
            offsetbox.AnnotationBbox(
                offsetbox.HPacker(children=parts, pad=0, sep=0),
                (0, label.get_position()[1]),
                xycoords=to_tick,
                xybox=(label_offset, 0),
                boxcoords="offset points",
                box_alignment=(1.0, 0.5),
                frameon=False,
                annotation_clip=False,
            )
        )


# ---------------------------------------------------------------------------
# Shared legend builder
# ---------------------------------------------------------------------------


_OVERLAP_LABEL = "Dataset used\nin pretraining"

# Marks the group-title rows for :func:`bold_legend_titles` (a zero-width space).
_LEGEND_TITLE_MARK = "\u200b"


def _blank() -> Patch:
    return Patch(facecolor="none", edgecolor="none")


def _plain_swatch(color_dict: dict[str, str]) -> tp.Callable[[str], tp.Any]:
    return lambda name: Patch(facecolor=_color_of(color_dict, name), edgecolor="none")


def _legend_block(
    title: str,
    members: list[str],
    swatch: tp.Callable[[str], tp.Any],
    title_handle: tp.Any = None,
) -> tuple[list, list[str]]:
    """A group's title row, then one ``swatch(member)`` row per member."""
    handles = [_blank() if title_handle is None else title_handle]
    labels = [_LEGEND_TITLE_MARK + title]
    for name in members:
        handles.append(swatch(name))
        labels.append(base_name(name))
    return handles, labels


def _add_overlap_row(block: tuple[list, list[str]]) -> None:
    block[0].append(Patch(facecolor="#dddddd", edgecolor="#666666", hatch="///"))
    block[1].append(_OVERLAP_LABEL)


def _columns(blocks: list[tuple[list, list[str]]]) -> tuple[list, list[str]]:
    """*blocks* padded with blank rows to one height, end to end, so that a legend
    with ``ncol=len(blocks)`` shows one block per column."""
    height = max(len(handles) for handles, _ in blocks)
    out: tuple[list, list[str]] = ([], [])
    for handles, labels in blocks:
        out[0].extend(handles + [_blank()] * (height - len(handles)))
        out[1].extend(labels + [""] * (height - len(labels)))
    return out


def bold_legend_titles(legend: tp.Any) -> None:
    """Bold the group-title rows of *legend*, stripping their mark."""
    for text in legend.get_texts():
        s = text.get_text()
        if s.startswith(_LEGEND_TITLE_MARK):
            text.set_text(s[len(_LEGEND_TITLE_MARK) :])
            text.set_fontweight("bold")


def build_grouped_legend(
    color_dict: dict[str, str], display_models: list[str]
) -> tuple[list, list[str]]:
    """Three columns, kept even when empty: Baselines (with the pretraining-overlap
    hatch), Task-specific models, Foundation models."""
    swatch = _plain_swatch(color_dict)
    blocks = [
        _legend_block(title, _group_members(display_models, group, False), swatch)
        for title, group in (
            ("Baselines", _constants.DUMMY_DISPLAY),
            ("Task-specific models", _constants.CLASSIC_DISPLAY),
            ("Foundation models", _constants.FM_DISPLAY),
        )
    ]
    _add_overlap_row(blocks[0])
    return _columns(blocks)


def build_grouped_legend_two_col(
    color_dict: dict[str, str],
    display_models: list[str],
    *,
    model_labels: dict[str, str],
    fm_eval_mode: str | None = None,
) -> tuple[list, list[str]]:
    """Two columns: Baselines (with the pretraining-overlap hatch) above
    Task-specific models, and Foundation models; a group with no model is left out.

    Swatches carry their model's within-category letter (*model_labels*,
    :func:`within_category_labels`).  *fm_eval_mode*, the strategy shared by
    every foundation model, adds its label and icon to their title.  Both need
    :data:`NUMBERED_LEGEND_HANDLER_MAP` as the legend's ``handler_map``.
    """

    def swatch(name: str) -> _LabeledPatch:
        return _LabeledPatch(
            _color_of(color_dict, name), model_labels.get(base_name(name))
        )

    def members(group: list[str]) -> list[str]:
        return _group_members(display_models, group, False)

    left = _legend_block("Baselines", members(_constants.DUMMY_DISPLAY), swatch)
    _add_overlap_row(left)
    if classic_members := members(_constants.CLASSIC_DISPLAY):  # no empty title
        classic = _legend_block("Task-specific models", classic_members, swatch)
        left[0].extend([_blank(), *classic[0]])
        left[1].extend(["", *classic[1]])
    fm_title, icon = "Foundation models", None
    if fm_eval_mode is not None:
        fm_title += f"\n{_constants.eval_mode_label(fm_eval_mode)}"
        strategy = _icon_key(_constants.AdaptationMode.parse(fm_eval_mode))
        if strategy in _ICON_DRAWERS:
            icon = _AdaptationIcon(strategy)
    fm_members = members(_constants.FM_DISPLAY)
    right = _legend_block(fm_title, fm_members, swatch, icon) if fm_members else ([], [])
    return _columns([left, right])


def build_grouped_legend_stacked(
    color_dict: dict[str, str], display_models: list[str]
) -> tuple[list, list[str]]:
    """One column (``ncol=1``): the Foundation, Task-specific and Baselines groups
    present, members in the order of *display_models*, a blank row between groups."""
    swatch = _plain_swatch(color_dict)
    out: tuple[list, list[str]] = ([], [])
    for title, group in (
        ("Foundation", _constants.FM_DISPLAY),
        ("Task-specific", _constants.CLASSIC_DISPLAY),
        ("Baselines", _constants.DUMMY_DISPLAY),
    ):
        members = _group_members(display_models, group, True)
        if not members:
            continue
        if out[0]:
            out[0].append(_blank())
            out[1].append("")
        handles, labels = _legend_block(title, members, swatch)
        out[0].extend(handles)
        out[1].extend(labels)
    return out


# ---------------------------------------------------------------------------
# Bar-chart grids (core and full bar charts)
# ---------------------------------------------------------------------------


SplitKind = tp.Literal["cross_subject", "within_subject", "random"]

_MUTED_INK = "#888888"


@dataclass(frozen=True)
class BarStyle:
    """Text sizes of a bar grid; *compact* (the per-dataset letter chart) hides the
    metric subtitles, y tick labels and error bars."""

    title_fontsize: float = 14
    title_pad: float = 16
    tick_labelsize: float = 12
    compact: bool = False


@dataclass
class SubplotSpec:
    """One task (or dataset) subplot of :func:`render_bars_grid`.

    ``dataset_name`` is the study class name of the subplot's dataset, matched
    against :data:`PRETRAINING_OVERLAP` to hatch the bars of the models
    pretrained on it (including on its training split only; hatching does not
    establish test leakage).  ``split_kind`` and ``n_examples`` feed the badge
    under the axis (``cross-subject  ·  n=700K``).
    """

    title: str
    agg: pd.DataFrame
    dataset_name: str
    metric_key: str
    title_weight: str = "normal"
    split_kind: SplitKind | None = None
    n_examples: int | None = None


@dataclass
class MarginalRankSpec:
    """The per-row mean-rank subplot of :func:`render_bars_grid`.

    ``rank_stats`` is indexed by display model name with a ``mean`` normalized
    rank column, and optional ``sem`` (error caps) and ``n_cells`` /
    ``n_cells_total`` (partial coverage) columns
    (:func:`~neuralbench.plots.ranking.compute_row_rank_stats`).  ``subtitle``
    names what the row aggregates over.
    """

    rank_stats: pd.DataFrame
    subtitle: str | None = None


GridSpec = SubplotSpec | MarginalRankSpec | None


def _format_info_badge(
    split_kind: SplitKind | None, n_examples: int | None
) -> str | None:
    """``cross-subject  ·  n=700K``, or ``None`` if nothing to show."""
    parts: list[str] = []
    if split_kind is not None:
        parts.append(split_kind.replace("_", "-"))
    if n_examples is not None:
        parts.append(f"n={format_params(int(n_examples), precise_below=10_000)}")
    return "  \u00b7  ".join(parts) or None


def _draw_bars(
    ax: plt.Axes,  # type: ignore[name-defined]
    spec: SubplotSpec,
    model_order: list[str],
    color_dict: dict[str, str],
    *,
    error_bars: bool,
    clip_on: bool,
) -> None:
    """Bar + error-bar artists only, unclipped on a single axis so error bars can
    cross the spine, clipped on the two axes of a broken axis."""
    agg = spec.agg
    for i, model in enumerate(model_order):
        if model not in agg.index or np.isnan(agg.loc[model, "mean"]):  # type: ignore[arg-type]
            continue
        se = agg.loc[model, "sem"]
        bname = model if model in _constants.PRETRAINING_OVERLAP else base_name(model)
        is_overlap = spec.dataset_name in _constants.PRETRAINING_OVERLAP.get(bname, set())
        bar_color = color_dict.get(model, "#888888")
        container = ax.bar(
            i,
            agg.loc[model, "mean"],  # type: ignore[arg-type]
            1.0,
            yerr=(0 if np.isnan(se) else se) if error_bars else None,  # type: ignore[arg-type]
            color=bar_color,
            edgecolor=darken(bar_color) if is_overlap else bar_color,
            hatch="///" if is_overlap else "",
            linewidth=0.6 if is_overlap else 0.4,
            capsize=2.5,
            error_kw={"color": "k", "linewidth": 1.0},
        )
        for patch in container.patches:
            patch.set_clip_on(clip_on)
        if container.errorbar is not None:
            _, caplines, barlinecols = container.errorbar.lines
            for line in caplines:
                line.set_clip_on(clip_on)
            for col in barlinecols:
                col.set_clip_on(clip_on)


def _draw_slot_labels(
    ax: plt.Axes,  # type: ignore[name-defined]
    model_order: list[str],
    model_labels: dict[str, str],
    heights: pd.Series,
    *,
    y_axesfrac: float = 0.015,
) -> None:
    """Each task-specific / foundation slot's within-category letter, just above
    the x-axis, whether or not the model has a bar there (white on a bar, gray on
    an empty slot), so a missing model reads as a labeled empty slot."""
    trans = ax.get_xaxis_transform()  # x in data coords, y in axes fraction
    # 5 pt fits a dozen slots; fewer, wider slots read larger letters
    slot_fontsize = float(np.clip(48 / max(len(model_order), 1), 5.0, 8.0))
    for i, model in enumerate(model_order):
        label = model_labels.get(base_name(model))
        if label is None:
            continue
        has_bar = model in heights.index and not np.isnan(heights[model])
        ax.text(
            i,
            y_axesfrac,
            label,
            transform=trans,
            ha="center",
            va="bottom",
            fontsize=slot_fontsize,
            color=SLOT_LABEL_COLOR if has_bar else EMPTY_SLOT_LABEL_COLOR,
            zorder=6,
            clip_on=False,
        )


def should_break_axis(agg: pd.DataFrame) -> bool:
    """Break the y-axis when the smallest positive bar mean is at least half the
    largest (at least two bars, all positive)."""
    if "mean" not in agg.columns:
        return False
    means = agg["mean"].dropna()
    if len(means) < 2:
        return False
    mn = float(means.min())
    mx = float(means.max())
    if mx <= 0 or mn <= 0:
        return False
    return (mn / mx) >= 0.5


def _clamp_axis_top_to_metric_ceiling(ymax: float, metric_key: str) -> float:
    """*ymax* capped at the metric's perfect score (higher-is-better metrics), so
    auto-padding cannot show a bound bars cannot reach (``101`` for an SSVEP
    balanced accuracy at 99)."""
    perfect = _constants.METRIC_PERFECT_SCORE.get(metric_key)
    if perfect is None:
        return ymax
    if not _constants.METRIC_HIGHER_IS_BETTER.get(metric_key, True):
        return ymax
    return min(ymax, float(perfect))


def _nice_break_low(min_bar: float) -> float:
    """Lower bound of a broken axis's upper panel: a step that scales with the
    magnitude, at least one step below the smallest bar."""
    if min_bar >= 50:
        step = 10.0
    elif min_bar >= 10:
        step = 5.0
    elif min_bar >= 1:
        step = 1.0
    else:
        step = 0.1
    low = (int(min_bar / step)) * step
    if low > min_bar - step:
        low -= step
    return max(0.0, low)


def _title(ax: plt.Axes, spec: SubplotSpec, style: BarStyle) -> None:  # type: ignore[name-defined]
    """The subplot title and, unless compact, the metric name just under it."""
    ax.set_title(
        spec.title,
        fontsize=style.title_fontsize,
        pad=style.title_pad,
        fontweight=spec.title_weight,
    )
    if not style.compact:
        ax.text(
            0.5,
            1.005,
            _constants.METRIC_DISPLAY_NAMES.get(spec.metric_key, spec.metric_key),
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=min(style.title_fontsize - 3, 11),
            color=_MUTED_INK,
        )


def _badge(ax: plt.Axes, spec: SubplotSpec, style: BarStyle) -> None:  # type: ignore[name-defined]
    """The split / example-count badge under the axis, above any bar or error bar
    crossing it."""
    text = _format_info_badge(spec.split_kind, spec.n_examples)
    if text is None:
        return
    ax.annotate(
        text,
        xy=(0.5, 0),
        xycoords=ax.transAxes,
        xytext=(0, -4),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=max(min(style.title_fontsize - 3, 11) - 2, 8),
        color=_MUTED_INK,
        zorder=10,
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.85,
        },
    )


def _corner_value(
    ax: plt.Axes,  # type: ignore[name-defined]
    value: float,
    va: tp.Literal["top", "bottom"],
    style: BarStyle,
) -> None:
    """An axis bound as a small gray number in the panel's top- or bottom-left
    corner, the scale reference of a compact panel (an integer from 10 up, else 2
    significant digits)."""
    ax.text(
        0.08,
        0.98 if va == "top" else 0.02,
        str(int(value)) if abs(value) >= 10 else f"{value:.2g}",
        transform=ax.transAxes,
        ha="left",
        va=va,
        fontsize=max(style.tick_labelsize - 1, 4),
        color=_MUTED_INK,
        zorder=5,
        bbox={
            "boxstyle": "square,pad=0.1",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.7,
        },
    )


def _hide_tick_labels(
    ax: plt.Axes,  # type: ignore[name-defined]
    ticks: list[float],
    style: BarStyle,
) -> None:
    """Tiny unlabelled ticks at *ticks* (compact panels)."""
    ax.set_yticks(ticks)
    ax.set_yticklabels([""] * len(ticks), fontsize=style.tick_labelsize)
    ax.tick_params(axis="y", length=2, pad=1)


def render_bars_on_axis(
    ax: plt.Axes,  # type: ignore[name-defined]
    spec: SubplotSpec,
    model_order: list[str],
    color_dict: dict[str, str],
    style: BarStyle,
    model_labels: dict[str, str] | None = None,
) -> None:
    """Draw one subplot's bars (one slot per model of *model_order*) and style it."""
    _draw_bars(
        ax, spec, model_order, color_dict, error_bars=not style.compact, clip_on=False
    )
    _title(ax, spec, style)
    ax.set_xlim(-0.5, len(model_order) - 0.5)
    ax.set_xticks([])
    if spec.metric_key == "test/pearsonr":
        # Zero anchors a correlation axis, but pinning the floor there draws an
        # all-negative panel's bars outside the frame, over whatever sits below.
        lowest = float(spec.agg["mean"].min())
        ax.set_ylim(bottom=0.0 if np.isnan(lowest) else min(0.0, lowest * 1.15))
    ax.set_ylabel("")
    ymax = ax.get_ylim()[1]
    if (clamped := _clamp_axis_top_to_metric_ceiling(ymax, spec.metric_key)) < ymax:
        ax.set_ylim(top=clamped)
    if style.compact:
        ymax = ax.get_ylim()[1]
        # int() would put the top tick at 0 for metrics below 1 (retrieval AUC, Pearson r)
        top = int(ymax) if ymax >= 10 else ymax
        _hide_tick_labels(ax, [0, top], style)
        _corner_value(ax, top, "top", style)
    else:
        ax.tick_params(axis="y", labelsize=style.tick_labelsize)
    for side, visible in (
        ("top", False),
        ("right", False),
        ("left", True),
        ("bottom", True),
    ):
        ax.spines[side].set_visible(visible)
    ax.grid(False)  # moabb turns axes.grid on at import
    if model_labels is not None:
        _draw_slot_labels(ax, model_order, model_labels, spec.agg["mean"])
    _badge(ax, spec, style)


# the zero-anchoring bottom panel of a broken axis: ~10% of the slot
_BREAK_HEIGHT_RATIOS = (6.0, 0.7)


def render_bars_on_broken_axis(
    fig: plt.Figure,  # type: ignore[name-defined]
    parent_ax: plt.Axes,  # type: ignore[name-defined]
    spec: SubplotSpec,
    model_order: list[str],
    color_dict: dict[str, str],
    style: BarStyle,
    model_labels: dict[str, str] | None = None,
) -> None:
    """:func:`render_bars_on_axis` on a broken y-axis in *parent_ax*'s slot.

    The parent axis is replaced by a top axis over ``[break_low, ymax]``, where
    the bars end, and a sliver near zero below it showing that they start at 0;
    diagonal slashes mark the break.
    """
    parent_ax.set_visible(False)
    parent_subplotspec = parent_ax.get_subplotspec()
    assert parent_subplotspec is not None
    gs = parent_subplotspec.subgridspec(
        2, 1, height_ratios=list(_BREAK_HEIGHT_RATIOS), hspace=0.056
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1])
    for ax in (ax_top, ax_bot):
        _draw_bars(
            ax, spec, model_order, color_dict, error_bars=not style.compact, clip_on=True
        )

    means = spec.agg["mean"].dropna()
    break_low = _nice_break_low(float(means.min()))
    # the auto-computed top: tallest bar + error-bar headroom
    top_ymax = float(ax_top.get_ylim()[1])
    if top_ymax <= break_low:
        top_ymax = float(means.max()) * 1.05
    top_ymax = _clamp_axis_top_to_metric_ceiling(top_ymax, spec.metric_key)
    # the same y-units on both sides of the break
    h_top, h_bot = _BREAK_HEIGHT_RATIOS
    ax_top.set_ylim(break_low, top_ymax)
    ax_bot.set_ylim(0, (top_ymax - break_low) * (h_bot / h_top))

    n_models = len(model_order)
    for ax in (ax_top, ax_bot):
        ax.set_xlim(-0.5, n_models - 0.5)
        ax.set_xticks([])
    # moabb turns the left and bottom spines off, and axes.grid on, at import
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.spines["left"].set_visible(True)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.spines["left"].set_visible(True)
    ax_bot.spines["bottom"].set_visible(True)
    ax_top.grid(False)
    ax_bot.grid(False)

    if model_labels is not None:
        _draw_slot_labels(
            ax_bot, model_order, model_labels, spec.agg["mean"], y_axesfrac=0.08
        )

    ax_top.set_ylabel("")
    ax_bot.set_ylabel("")
    if style.compact:
        # a tick at int(top_ymax) would be 0 below 1 and stretch the top panel to 0
        top_tick = int(top_ymax) if top_ymax >= 10 else top_ymax
        _hide_tick_labels(ax_top, [top_tick], style)
        _hide_tick_labels(ax_bot, [0], style)
        _corner_value(ax_top, top_tick, "top", style)
        _corner_value(ax_top, break_low, "bottom", style)  # where the bars restart
    else:
        ax_top.tick_params(axis="y", labelsize=style.tick_labelsize)
        ax_bot.tick_params(axis="y", labelsize=style.tick_labelsize)
        ax_bot.set_yticks([0])

    # slashes sized with the tick labels, the same physical size on both axes
    d = 0.015 * max(style.tick_labelsize / 12.0, 0.5)
    kw: dict[str, tp.Any] = dict(color="k", clip_on=False, lw=0.8)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kw)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kw)
    d_bot = d * (h_top / h_bot)
    ax_bot.plot((-d, +d), (1 - d_bot, 1 + d_bot), transform=ax_bot.transAxes, **kw)
    ax_bot.plot((1 - d, 1 + d), (1 - d_bot, 1 + d_bot), transform=ax_bot.transAxes, **kw)

    _title(ax_top, spec, style)
    _badge(ax_bot, spec, style)


def render_marginal_rank_bars(
    ax: plt.Axes,  # type: ignore[name-defined]
    spec: MarginalRankSpec,
    model_order: list[str],
    color_dict: dict[str, str],
    style: BarStyle,
    model_labels: dict[str, str] | None = None,
) -> None:
    """A row's mean normalized rank per model, as bars growing up from the worst
    rank (1, bottom) towards the best (0, top).

    A model ranked on fewer cells than the row holds gets a faded bar tagged
    ``n_cells/n_cells_total``: its mean is not comparable to its neighbors'.
    """
    rank_stats = spec.rank_stats
    title = "Mean norm.\nrank \u2191"
    has_sem = "sem" in rank_stats.columns
    coverage_labels: dict[str, str] = {}
    if {"n_cells", "n_cells_total"}.issubset(rank_stats.columns):
        partial = rank_stats[rank_stats["n_cells"] < rank_stats["n_cells_total"]]
        coverage_labels = {
            str(m): f"{row.n_cells:.0f}/{row.n_cells_total:.0f}"
            for m, row in partial.iterrows()
        }
    for i, model in enumerate(model_order):
        if model not in rank_stats.index:
            continue
        r = rank_stats["mean"].get(model)
        if r is None or np.isnan(r):  # type: ignore[arg-type]
            continue
        coverage = coverage_labels.get(model)
        bar_color = color_dict.get(model, "#888888")
        # from the worst rank (1) up to the model's; the y-axis is inverted below
        ax.bar(
            i,
            float(r) - 1.0,
            1.0,
            bottom=1.0,
            color=bar_color,
            edgecolor=bar_color,
            linewidth=0.4,
            alpha=1.0 if coverage is None else 0.35,
        )
        tip = float(r)
        if not style.compact and has_sem:
            se = rank_stats["sem"].get(model)
            if se is not None and not np.isnan(se):  # type: ignore[arg-type]
                ax.errorbar(
                    i,
                    float(r),
                    yerr=float(se),
                    fmt="none",
                    ecolor="k",
                    elinewidth=0.8,
                    capsize=1.5,
                    capthick=0.8,
                    zorder=3,
                )
                tip -= float(se)  # inverted y: upper cap
        if coverage is not None:
            ax.annotate(
                coverage,
                xy=(i, tip),
                xytext=(0, 1.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=max(style.tick_labelsize - 6, 4),
                color="#555555",
                annotation_clip=False,
            )

    ax.set_xlim(-0.5, len(model_order) - 0.5)
    ax.set_xticks([])
    ax.set_ylim(1.0, 0.0)  # best (0) at the top
    ax.set_ylabel("")
    ytick_fs = max(style.tick_labelsize - 2, 4)
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Best\n(0)", "Worst\n(1)"], fontsize=ytick_fs)
    if style.compact:
        ax.tick_params(axis="y", length=2, pad=1)
    else:
        ax.tick_params(axis="y", labelsize=ytick_fs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if model_labels is not None:
        _draw_slot_labels(ax, model_order, model_labels, rank_stats["mean"])

    # the two-line title's top level with the one-line task titles' tops
    title_top_offset_pt = style.title_pad + style.title_fontsize
    ax.annotate(
        title,
        xy=(0.5, 1.0),
        xycoords="axes fraction",
        xytext=(0, title_top_offset_pt),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=style.title_fontsize,
        fontweight="bold",
        annotation_clip=False,
    )
    if spec.subtitle:
        ax.annotate(
            spec.subtitle,
            xy=(0.5, 1.0),
            xycoords="axes fraction",
            xytext=(0, title_top_offset_pt + 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=max(min(style.title_fontsize - 2, 11), 5),
            color=_MUTED_INK,
            fontstyle="italic",
            annotation_clip=False,
        )


def render_bars_grid(
    axes: np.ndarray,
    grid: list[list[GridSpec]],
    model_order: list[str],
    color_dict: dict[str, str],
    style: BarStyle,
    model_labels: dict[str, str] | None = None,
) -> None:
    """Render a 2D grid of bar-chart subplots, *grid* matching the shape of *axes*.

    ``None`` cells are hidden, a :class:`SubplotSpec` whose bars sit in the upper
    half of the range gets a broken axis.  *model_labels* adds each model's
    within-category letter to its slots.
    """
    fig = axes.flat[0].figure
    for row_idx, row in enumerate(grid):
        for col_idx, spec in enumerate(row):
            ax = axes[row_idx, col_idx]
            if spec is None:
                ax.set_visible(False)
            elif isinstance(spec, MarginalRankSpec):
                render_marginal_rank_bars(
                    ax, spec, model_order, color_dict, style, model_labels
                )
            elif should_break_axis(spec.agg):
                render_bars_on_broken_axis(
                    fig, ax, spec, model_order, color_dict, style, model_labels
                )
            else:
                render_bars_on_axis(
                    ax, spec, model_order, color_dict, style, model_labels
                )


def draw_left_margin_label(
    fig: plt.Figure,  # type: ignore[name-defined]
    axes: np.ndarray,
    *,
    label: str,
    first_row: int,
    last_row: int,
    color: str,
    fontsize: float,
    x_offset: float,
) -> None:
    """A vertical bold label left of column 0, centered on rows *first_row* to
    *last_row* (inclusive)."""
    top_pos = axes[first_row, 0].get_position()
    bot_pos = axes[last_row, 0].get_position()
    fig.text(
        top_pos.x0 - x_offset,
        (top_pos.y1 + bot_pos.y0) / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        rotation=90,
    )


# ---------------------------------------------------------------------------
# Figure save / watermark utilities
# ---------------------------------------------------------------------------


def add_watermark(fig: plt.Figure, watermark: str) -> None:  # type: ignore[name-defined]
    """Overlay a translucent diagonal watermark."""
    fig.text(
        0.5,
        0.5,
        watermark,
        fontsize=48,
        color="red",
        alpha=0.25,
        ha="center",
        va="center",
        rotation=30,
        transform=fig.transFigure,
        fontweight="bold",
    )


def save_figure(
    fig: plt.Figure,  # type: ignore[name-defined]
    output_dir: Path,
    stem: str,
) -> Path:
    """Save *fig* as PNG + PDF under *output_dir* and close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fname_png = output_dir / f"{stem}.png"
    fname_pdf = output_dir / f"{stem}.pdf"
    fig.savefig(fname_png, bbox_inches="tight", dpi=150)
    fig.savefig(fname_pdf, bbox_inches="tight")
    plt.close(fig)
    return fname_png
