# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import html
import logging
import typing as tp

from .. import figures, plots
from .._participants import _participant_set
from ..template import Section
from . import _common
from .connectivity import _run_connectivity_section
from .widgets import _comparison_widget

if tp.TYPE_CHECKING:
    from ._assemble import ReportContext

logger = logging.getLogger(__name__)


def _evoked_section(ctx: ReportContext) -> list[Section]:
    """Evoked (ERP/ERF): group grand average vs a selectable participant."""
    if ctx.validation.evoked is None or ctx.events is None or ctx.fmri:
        return []
    ev_dir, ev_base = _common._figure_section_url(
        ctx.report_figures, figures.SECTION_EVOKED, ctx.output_dir, ctx.served_root
    )
    if ev_base is None or ev_dir is None:
        return [
            _common._make_section(
                "Evoked",
                "Results",
                "<p><em>Evoked plots unavailable: no unambiguous, compatible recording and trigger onsets were verified.</em></p>",
            )
        ]
    has_grand_average = (ev_dir / "grand_average.svg").is_file()
    all_ids = sorted(p.stem for p in ev_dir.glob("*.svg") if p.stem != "grand_average")
    ev_short_ids, note = _common._linked_panel_ids(all_ids, ".svg")
    if not ev_short_ids:
        return [
            _common._make_section(
                "Evoked",
                "Results",
                note
                or "<p><em>Evoked plots unavailable: no unambiguous, compatible recording and trigger onsets were verified.</em></p>",
            )
        ]
    ev_entries = [{"short_id": s, "label": f"Participant {s}"} for s in ev_short_ids]
    n_participants = len(all_ids)
    ev_caption = (
        '<p class="section-description" style="color:var(--color-foreground-secondary); '
        'margin:0 0 0.8em;">Trial-averaged sensor responses '
        f"time-locked to <code>{html.escape(ctx.validation.event_type)}"
        "</code> onset. Global field power (GFP) summarizes field strength "
        "across sensors over time.</p>"
    )
    return [
        _common._make_section(
            "Evoked",
            "Results",
            ev_caption
            + note
            + plots._encoding_comparison_html(
                ev_short_ids[0],
                ev_entries,
                base_url=ev_base,
                label="evoked",
                n_participants=n_participants,
                has_grand_average=has_grand_average,
            ),
        )
    ]


def _decoding_section(ctx: ReportContext) -> list[Section]:
    """Interactive decoding group grand average + class balance + peak table."""
    if ctx.decoding_scores is None or ctx.validation.decoding is None:
        return []
    out: list[Section] = []
    # Render + cache the static decoding SVG (used by the index preview and the
    # toolbar below) before building the section, so the toolbar links a real file.
    dec_dir, dec_base = None, None
    try:
        dec_dir, dec_base = _common._figure_section_url(
            ctx.report_figures, figures.SECTION_DECODING, ctx.output_dir, ctx.served_root
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Static decoding figure render failed: %s", exc)
    try:
        toolbar = ""
        if (
            dec_base is not None
            and dec_dir is not None
            and (dec_dir / "decoding.svg").is_file()
        ):
            toolbar = plots._figure_toolbar_html(
                f"{dec_base}/decoding.svg", "decoding.svg"
            )
        out.append(
            _common._make_section(
                "Decoding",
                "Results",
                _common._analysis_caption(
                    "decoding", ctx.modality_label, ctx.validation, ctx.dec_metric
                )
                + toolbar
                + plots._plot_group_grand_average_html(
                    ctx.decoding_scores, ctx.dec_metric, ctx.validation.decoding
                ),
            )
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("Group grand-average (decoding) build failed: %s", exc)

    try:
        balance_html = plots._decoding_class_balance_html(ctx.events, ctx.validation)
        if balance_html is not None:
            out.append(
                _common._make_section("Class Balance (Decoding)", "Summary", balance_html)
            )
    except Exception as exc:  # pragma: no cover
        logger.warning("Class-balance table build failed: %s", exc)

    if ctx.validation.decoding.show_peak_table:
        out.append(
            _common._make_section(
                "Results Summary (Decoding)",
                "Results",
                plots._summary_table_html(
                    plots._scores_summary_table(ctx.decoding_scores)
                ),
            )
        )
    return out


def _drop_grid_section(ctx: ReportContext) -> list[Section]:
    """QC drop grid (participants x channels); skipped for fMRI."""
    if (
        ctx.validation.evoked is None
        or not ctx.validation.evoked.show_qc
        or ctx.events is None
        or ctx.fmri
    ):
        return []
    drop_dir, drop_base = _common._figure_section_url(
        ctx.report_figures, figures.SECTION_DROP_GRID, ctx.output_dir, ctx.served_root
    )
    if (
        drop_base is None
        or drop_dir is None
        or not (drop_dir / "drop_grid.svg").is_file()
    ):
        return []
    return [
        _common._make_section(
            "Participants x Channels: drops",
            "QC",
            plots._figure_toolbar_html(f"{drop_base}/drop_grid.svg", "drop_grid.svg")
            + f'<img src="{html.escape(drop_base)}/drop_grid.svg" '
            'alt="Participants x Channels drop grid (red = bad / excluded)">',
        )
    ]


def _encoding_section(ctx: ReportContext) -> list[Section]:
    """Encoding scores with an optional spatial comparison widget."""
    if ctx.encoding_scores is None:
        return []
    meshless = ctx.fmri and ctx.mesh is None
    enc_html = (
        None
        if meshless
        else _comparison_widget(
            ctx.report_figures,
            figures.SECTION_ENCODING,
            ctx.output_dir,
            ctx.served_root,
            fmri=ctx.fmri,
            section_title="Encoding",
            # The encoding grand average is the mean over the encoding subjects.
            n_participants=len(_participant_set(ctx.encoding_scores)),
        )
    )
    if enc_html is None:
        enc_html = (
            "<p><em>No encoding map is drawn: this fMRI data is atlas parcels or "
            "ROI voxels, which have no brain surface to plot on.</em></p>"
            if meshless
            else "<p><em>Spatial encoding visualization is unavailable; "
            "encoding scores are retained.</em></p>"
        )
        encoding_summary = (
            ctx.summary.get("analyses", {}).get("encoding")
            if ctx.summary is not None
            else None
        )
        if encoding_summary is not None and encoding_summary.get("per_subject"):
            rows = [
                {
                    "subject": row["subject"],
                    "peak_score": row["peak_r"],  # summary field -> table field
                    "peak_time": "—"
                    if row.get("peak_time") is None
                    else row["peak_time"],
                }
                for row in encoding_summary["per_subject"]
            ]
            rows.append(
                {
                    "subject": "Grand Average",
                    "peak_score": encoding_summary["grand_peak_r"],
                    "peak_time": (
                        "—"
                        if encoding_summary.get("grand_peak_time") is None
                        else encoding_summary["grand_peak_time"]
                    ),
                }
            )
            enc_html += plots._summary_table_html(rows)
    sections = [
        _common._make_section(
            "Encoding",
            "Results",
            _common._analysis_caption(
                "encoding", ctx.modality_label, ctx.validation, ctx.enc_metric
            )
            + enc_html,
        )
    ]
    if meshless:
        return sections
    # fMRI only: a functional-network breakdown of the grand-average vertex
    # scores (bar chart + matching-colour hemisphere map), emitted as
    # networks.svg in the same encoding figure cache.  Shown when a parcellation
    # is set via ``fmri_meta.network_atlas`` -- the ``--network-atlas`` flag, or
    # the router's default-on for a Schaefer (atlas) projection whose parcels
    # have no native surface (opt-in / off by default for native-surface fMRI).
    fmri_meta = ctx.validation.fmri_meta
    atlas = fmri_meta.network_atlas if fmri_meta is not None else None
    if ctx.fmri and atlas is not None:
        enc_dir, enc_base = _common._figure_section_url(
            ctx.report_figures, figures.SECTION_ENCODING, ctx.output_dir, ctx.served_root
        )
        atlas_label = "CAB-NP (Ji et al. 2019)" if atlas == "cabnp" else "Yeo-17"
        if (
            enc_dir is not None
            and enc_base is not None
            and (enc_dir / "networks.svg").is_file()
        ):
            sections.append(
                _common._make_section(
                    "Encoding: network breakdown",
                    "Results",
                    f'<p class="section-description">Mean <strong>{html.escape(ctx.enc_metric)}</strong> across '
                    f"<strong>{atlas_label}</strong> network vertices, pooled over "
                    "both hemispheres.</p>"
                    + plots._figure_toolbar_html(
                        f"{enc_base}/networks.svg", "encoding_networks.svg"
                    )
                    + f'<img src="{html.escape(enc_base)}/networks.svg" '
                    f'alt="Encoding score by {atlas_label} network with matching '
                    'network map">',
                )
            )
    return sections


def _connectivity_section(ctx: ReportContext) -> list[Section]:
    """Connectivity / data-quality sections (resting-state / no-event studies)."""
    if ctx.validation.connectivity is None:
        return []
    if ctx.fmri:
        return [
            _common._make_section(
                "Connectivity unavailable",
                "Summary",
                _common._description_html(
                    "fMRI cohort connectivity averages and predictions are withheld "
                    "because node identities cannot be verified across recordings "
                    "and participants."
                ),
            )
        ]
    if ctx.events is None:
        return []
    out: list[Section] = []

    def _add_conn(title: str, group: str, html_fragment: str) -> None:
        out.append(_common._make_section(title, group, html_fragment))

    _run_connectivity_section(
        validation=ctx.validation,
        events=ctx.events,
        add=_add_conn,
        output_dir=ctx.output_dir,
        report_figures=ctx.report_figures,
        fmri=ctx.fmri,
        mesh=ctx.mesh,
        all_scored_participants=ctx.all_scored_participants,
        served_root=ctx.served_root,
    )
    return out
