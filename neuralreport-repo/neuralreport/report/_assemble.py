# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Section assembly for :func:`neuralreport.report.generate_report`.

``generate_report`` is a thin coordinator: it builds a :class:`ReportContext`
(the shared, precomputed state every section needs) and then calls each builder
in :data:`_SECTION_BUILDERS` in render order, concatenating the ``Section``
fragments they return.  Each builder is a pure ``(ReportContext) -> list[Section]``
function that returns ``[]`` when its inputs are absent, so the report renders
whatever data exists (a metadata-only config still yields a valid report).
"""

from __future__ import annotations

import dataclasses
import html
import logging
import typing as tp
from pathlib import Path

from tqdm import tqdm

from .. import figures, plots
from .._participants import (
    _participant_set,
    _participant_sort_key,
    _short_participant_labels,
)
from .._timing import stopwatch
from .._timing_record import parse_timing_block
from ..config import StudyValidation
from ..template import Section
from . import _results
from ._common import (
    _figure_section_url,
    _fmri_mesh,
    _is_fmri,
    _linked_panel_ids,
    _make_section,
    _modality_label,
    _plotly_html,
    _resolve_metric,
    _study_design_html,
)
from .citations import _build_citations_html
from .config_toml import _build_validation_config_html
from .data_volume import _build_data_volume_html
from .overview import _build_overview_html
from .runtime import render_runtime
from .verdict import _build_verdict_html
from .widgets import (
    _participant_timeline_events,
    _timeline_label,
)

if tp.TYPE_CHECKING:
    import pandas as pd
    import xarray

    from neuralset.events import study

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ReportContext:
    """Precomputed, shared state passed to every section builder.

    Built once by :meth:`build` (which resolves the fMRI routing, modality
    label, participant lists / short ids, and decoding/encoding metrics) so the
    individual section builders stay small and side-effect-free.
    """

    study_cls: type[study.Study]
    study_name: str
    validation: StudyValidation
    decoding_scores: xarray.DataArray | None
    encoding_scores: xarray.DataArray | None
    events: pd.DataFrame | None
    study_path: Path | None
    events_url_map: dict[str, str]
    report_figures: tp.Any | None
    summary: dict[str, tp.Any] | None
    output_dir: Path
    served_root: Path
    fmri: bool
    mesh: str | None
    modality_label: str
    all_participants: list[str]
    participant_short_id: dict[str, str]
    all_scored_participants: list[str]
    dec_metric: str
    enc_metric: str
    # Normalized Runtime inputs. Live sections are filled on the render thread
    # and validated only when Runtime consumes them; callers must not mutate
    # section_timings concurrently or read it until rendering returns.
    timings: dict[str, tp.Any]
    section_timings: dict[str, float]
    prior_timings: dict[str, tp.Any] | None
    invocation_timings: dict[str, tp.Any]
    generated_at: str | None
    # Disk-usage caching for the Data Volume section.  ``disk_usage_cache`` is a
    # prior run's persisted breakdown (reused to skip the NFS walk when it is for
    # this same study path); ``disk_usage_out`` is the caller's mutable dict that
    # :func:`build_sections` fills in place with the current breakdown so the
    # runner can persist it in the summary sidecar.
    disk_usage_cache: dict[str, tp.Any] | None
    disk_usage_out: dict[str, tp.Any] | None

    @classmethod
    def build(
        cls,
        *,
        study_cls: type[study.Study],
        validation: StudyValidation,
        decoding_scores: xarray.DataArray | None,
        encoding_scores: xarray.DataArray | None,
        events: pd.DataFrame | None,
        study_path: Path | None,
        events_url_map: dict[str, str],
        report_figures: tp.Any | None,
        summary: dict[str, tp.Any] | None,
        output_dir: Path,
        served_root: Path,
        timings: dict[str, tp.Any] | None = None,
        section_timings: dict[str, float] | None = None,
        prior_timings: dict[str, tp.Any] | None = None,
        generated_at: str | None = None,
        invocation_timings: dict[str, tp.Any] | None = None,
        disk_usage_cache: dict[str, tp.Any] | None = None,
        disk_usage_out: dict[str, tp.Any] | None = None,
    ) -> ReportContext:
        """Resolve section-shared state; timing inputs are already normalized."""
        # fMRI routing: derive mesh from config (None for EEG/MEG studies).  When
        # set, encoding/TRF use nilearn brain surfaces instead of EEG/MEG topomaps.
        fmri = _is_fmri(validation)
        mesh: str | None = _fmri_mesh(validation)

        # Participants only appear in the score sets if they were scored; fall
        # back to the events subjects so a metadata-only report still lists them.
        all_participants: list[str] = sorted(
            _participant_set(decoding_scores) | _participant_set(encoding_scores),
            key=_participant_sort_key,
        )
        if not all_participants and events is not None:
            try:
                all_participants = sorted(
                    [str(s) for s in events["subject"].unique()],
                    key=_participant_sort_key,
                )
            except Exception:
                pass

        # Zero-padded short IDs, computed once; used for filenames and dropdowns.
        short_ids: list[str] = _short_participant_labels(all_participants)
        participant_short_id: dict[str, str] = dict(zip(all_participants, short_ids))

        # Scored-participant list forwarded to the connectivity section.
        all_scored_participants: list[str] = sorted(
            (_participant_set(decoding_scores) or _participant_set(encoding_scores)),
            key=_participant_sort_key,
        )

        return cls(
            study_cls=study_cls,
            study_name=study_cls.__name__,
            validation=validation,
            decoding_scores=decoding_scores,
            encoding_scores=encoding_scores,
            events=events,
            study_path=study_path,
            events_url_map=events_url_map,
            report_figures=report_figures,
            summary=summary,
            output_dir=output_dir,
            served_root=served_root,
            fmri=fmri,
            mesh=mesh,
            modality_label=_modality_label(study_cls, validation),
            all_participants=all_participants,
            participant_short_id=participant_short_id,
            all_scored_participants=all_scored_participants,
            dec_metric=_resolve_metric(validation.decoding, validation),
            enc_metric=_resolve_metric(validation.encoding, validation),
            timings=timings if timings is not None else {},
            # Keep the caller's object identity so writes land in the dict the
            # runner passed in (it reads section render times back for the JSON).
            section_timings=section_timings if section_timings is not None else {},
            prior_timings=prior_timings,
            invocation_timings=invocation_timings
            if invocation_timings is not None
            else {},
            generated_at=generated_at,
            disk_usage_cache=disk_usage_cache,
            # Keep the caller's object identity so the freshly computed breakdown
            # lands in the dict the runner passed in (persisted in the sidecar).
            disk_usage_out=disk_usage_out if disk_usage_out is not None else {},
        )


def _verdict_section(ctx: ReportContext) -> list[Section]:
    """Machine-readable verdict, surfaced at the very top (also a header pill)."""
    if ctx.summary is None:
        return []
    return [
        _make_section("Validation Verdict", "Verdict", _build_verdict_html(ctx.summary))
    ]


def _overview_section(ctx: ReportContext) -> list[Section]:
    """Study type + key facts + participant characteristics, then references."""
    out = [
        _make_section(
            "Overview",
            "Overview",
            _build_overview_html(ctx.study_cls, ctx.validation, ctx.events),
        )
    ]
    citations_html = _build_citations_html(ctx.study_cls)
    if citations_html:
        out.append(_make_section("References", "Overview", citations_html))
    return out


def _data_volume_section(ctx: ReportContext) -> list[Section]:
    """Examples / runs per participant (reflects the active query)."""
    if ctx.events is None:
        return []
    dv_html = _build_data_volume_html(
        ctx.validation,
        ctx.events,
        ctx.study_path,
        disk_cache=ctx.disk_usage_cache,
        disk_out=ctx.disk_usage_out,
    )
    if not dv_html:
        return []
    return [_make_section("Data Volume", "Data", dv_html)]


def _study_overview_section(ctx: ReportContext) -> list[Section]:
    """Subject x timeline treemap (all participants)."""
    if ctx.events is None:
        return []
    try:
        from neuralset.events.viz import plot_study as _plot_study

        fig = _plot_study(ctx.events)
        for trace in fig.data:
            trace.labels = [
                html.escape(str(label), quote=False) for label in trace.labels
            ]
        return [_make_section("Study Overview", "Data", _plotly_html(fig))]
    except Exception as exc:  # pragma: no cover
        logger.warning("Study overview treemap failed: %s", exc)
        return []


def _sensor3d_section(ctx: ReportContext) -> list[Section]:
    """Per-participant 3D sensor / electrode geometry (EEG/MEG/iEEG only)."""
    if ctx.validation.sensor_3d is None or ctx.fmri:
        return []
    s3d_dir, s3d_base = _figure_section_url(
        ctx.report_figures, figures.SECTION_SENSOR_3D, ctx.output_dir, ctx.served_root
    )
    if s3d_dir is None or s3d_base is None:
        return []
    s3d_ids, note = _linked_panel_ids(
        (ctx.participant_short_id[p] for p in ctx.all_participants), ".html"
    )
    s3d_entries = [
        {"short_id": s, "label": f"Participant {s}"}
        for s in s3d_ids
        if (s3d_dir / f"{s}.html").is_file()
    ]
    if not s3d_entries:
        return [_make_section("Sensor Locations (3D)", "Data", note)] if note else []
    return [
        _make_section(
            "Sensor Locations (3D)",
            "Data",
            note
            + plots._sensor3d_widget_html(
                s3d_entries[0]["short_id"],
                s3d_entries,
                base_url=s3d_base,
            ),
        )
    ]


def _events_section(ctx: ReportContext) -> list[Section]:
    """Interactive events browser (per-(participant, timeline) parquet URLs).

    A small manifest (short_id -> [{i, label, url}, ...]) is embedded so the
    timeline dropdown populates without a fetch.  Every timeline in *events*
    must carry a parquet URL; a missing URL is a programming error and raises.
    """
    events_manifest: dict[str, list[dict[str, tp.Any]]] = {}
    if ctx.events is not None:
        for participant_id in tqdm(
            ctx.all_participants,
            desc="Linking per-participant events",
            ncols=100,
            leave=False,
        ):
            short_id = ctx.participant_short_id[participant_id]
            tl_events = _participant_timeline_events(ctx.events, participant_id)
            if not tl_events:
                continue
            entries: list[dict[str, tp.Any]] = []
            for i, (label, _df) in enumerate(tl_events):
                # Every timeline is read client-side from its colocated parquet
                # cache; a missing URL means the cache was not built/colocated,
                # so fail loudly rather than render an empty events browser.
                url = ctx.events_url_map.get(label)
                if url is None:
                    raise ValueError(
                        f"No cached parquet URL for timeline {label!r} "
                        f"(participant {short_id}); the events table cannot be "
                        "rendered without a colocated parquet cache."
                    )
                entries.append(
                    {
                        "i": i,
                        "label": _timeline_label(label, f"timeline {i + 1}"),
                        "url": url,
                    }
                )
            events_manifest[short_id] = entries

    if not events_manifest:
        return []
    # The study declares its neural-recording event types (e.g. {"Meg"});
    # these are pinned to the top rows of the events plot.
    try:
        neural_types = sorted(str(t) for t in ctx.study_cls.neuro_types())
    except Exception:
        neural_types = []
    return [
        _make_section(
            "Events",
            "Data",
            _study_design_html(ctx.validation.design_description)
            + plots._events_browser_html(
                events_manifest,
                scored_type=ctx.validation.event_type,
                neural_types=neural_types,
            ),
        )
    ]


def _config_section(ctx: ReportContext) -> list[Section]:
    """Validation Configuration (effective TOML), appended last."""
    return [
        _make_section(
            "Validation Configuration",
            "Configuration",
            _build_validation_config_html(ctx.validation, ctx.study_name),
        )
    ]


def _runtime_section(ctx: ReportContext) -> list[Section]:
    """Consume live section timings last; earlier inputs are already normalized."""
    current = {
        **ctx.timings,
        **parse_timing_block({"schema": 0, "sections": ctx.section_timings}),
    }
    fragment = render_runtime(
        current,
        ctx.prior_timings,
        generated_at=ctx.generated_at,
        elapsed_snapshot=ctx.invocation_timings,
    )
    return [_make_section("Runtime", "Configuration", fragment)] if fragment else []


#: Section builders in render order (Overview -> Data -> Results -> Configuration).
#: ``_runtime_section`` stays last so all other builders' render times are
#: already recorded when it reads ``ctx.section_timings``.
_SECTION_BUILDERS: list[tp.Callable[[ReportContext], list[Section]]] = [
    _verdict_section,
    _overview_section,
    _data_volume_section,
    _study_overview_section,
    _sensor3d_section,
    _events_section,
    _results._evoked_section,
    _results._decoding_section,
    _results._drop_grid_section,
    _results._encoding_section,
    _results._connectivity_section,
    _config_section,
    _runtime_section,
]


def _section_timing_label(
    builder: tp.Callable[[ReportContext], list[Section]],
) -> str:
    """Human-readable key for a builder's render time (``_decoding_section`` -> ``decoding``)."""
    name = getattr(builder, "__name__", str(builder))
    return name.removeprefix("_").removesuffix("_section")


def build_sections(ctx: ReportContext) -> list[Section]:
    """Run every section builder in order and concatenate their fragments.

    Each builder is wall-clock timed: the elapsed is recorded into
    ``ctx.section_timings`` (keyed by a cleaned builder name, so the caller can
    persist it) and annotated onto every ``Section`` the builder returns as
    ``duration_s`` (rendered as a small badge next to the heading).  A builder
    returning no sections still records its time (it may have done real work,
    e.g. connectivity).
    """
    sections: list[Section] = []
    render_timings: dict[str, float] = {}
    for builder in _SECTION_BUILDERS:
        with stopwatch() as sw:
            built = builder(ctx)
        label = _section_timing_label(builder)
        render_timings[label] = render_timings.get(label, 0.0) + sw.seconds
        ctx.section_timings[label] = render_timings[label]
        for section in built:
            section["duration_s"] = sw.seconds
        sections.extend(built)
    return sections
