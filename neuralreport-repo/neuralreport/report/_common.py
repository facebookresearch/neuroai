# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared helpers used across the report section builders."""

from __future__ import annotations

import html
import logging
import re
import typing as tp
from pathlib import Path
from urllib.parse import urlsplit

from .._utils import metric_label
from .._wording import wording
from ..cache_urls import cache_relative_url, is_figure_filename
from ..config import StudyValidation
from ..connectivity_analysis import _schaefer_rois_from_projection
from ..router.classify import _SUBJECT_LABEL_FIELDS
from ..template import Section, fragment_template

if tp.TYPE_CHECKING:
    import pandas as pd

    from neuralset.events import study

logger = logging.getLogger(__name__)


# Report TOC group aliases
_GROUP_MAP = {"Summary": "Results", "QC": "Results", "Metadata": "Configuration"}


_SECTION_DESCRIPTIONS = wording("descriptions", "sections")


def _make_section(title: str, group: str, html_fragment: str) -> Section:
    """Build one TOC section, adding its fixed description when applicable."""
    description = _SECTION_DESCRIPTIONS.get(title)
    return {
        "id": _slug(title),
        "title": title,
        "group": _GROUP_MAP.get(group, group),
        "html": (_description_html(description) if description else "") + html_fragment,
    }


def _web_link(url: str) -> bool:
    if "\\" in url or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return False
    try:
        parts = urlsplit(url)
        return (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and parts.password is None
            and (parts.port is None or parts.port > 0)
        )
    except ValueError:
        return False


def _is_fmri(validation: StudyValidation) -> bool:
    """Return True when the neuro extractor is ``FmriExtractor``.

    Used to route encoding/TRF grand-average plots to brain surface
    visualisations (via nilearn) instead of EEG/MEG topomaps.
    """
    return validation.neuro.get("name", "") == "FmriExtractor"


def _fmri_mesh(validation: StudyValidation) -> str | None:
    """Derive the display mesh from the declared projection or source space."""
    if not _is_fmri(validation):
        return None
    from ..plots import _FSAVERAGE_HEMI_VERTICES

    projection = validation.neuro.get("projection")
    if _schaefer_rois_from_projection(projection) is not None:
        return "fsaverage5"
    if projection is not None:
        mesh = projection.get("mesh")
        return (
            mesh
            if projection.get("name") == "SurfaceProjector"
            and mesh in _FSAVERAGE_HEMI_VERTICES
            else None
        )
    if validation.fmri_meta is None:
        return None
    if validation.fmri_meta.parcellation is not None:
        return "fsaverage5"
    space = validation.fmri_meta.space
    return space if space in _FSAVERAGE_HEMI_VERTICES else None


def _fmri_projection_slug(validation: StudyValidation) -> str | None:
    """Config-derived projection token, independent of scope and snapshot time."""
    if not _is_fmri(validation):
        return None
    projection = validation.neuro.get("projection")
    if not isinstance(projection, dict):
        return None
    if projection.get("name") == "AtlasProjector":
        atlas = str(projection.get("atlas") or "").lower()
        n_rois = (projection.get("atlas_kwargs") or {}).get("n_rois")
        if atlas.startswith("schaefer") and n_rois:
            yeo_networks = (projection.get("atlas_kwargs") or {}).get("yeo_networks", 7)
            suffix = f"-yeo{yeo_networks}" if yeo_networks != 7 else ""
            return f"schaefer{int(n_rois)}{suffix}"
        return atlas or None
    if projection.get("name") == "SurfaceProjector":
        mesh = str(projection.get("mesh") or "")
        return (
            "fs" + mesh[len("fsaverage") :]
            if mesh.startswith("fsaverage")
            else mesh or None
        )
    return None


def _study_design_html(text: str) -> str:
    """Render the optional a-priori study-design description as a callout.

    Shown beside the events timeline so the observed events can be compared
    against the experimental design reported in the paper / dataset website.
    Returns an empty string when *text* is blank, so the block is omitted.
    Blank-line-separated chunks become paragraphs; single newlines become
    line breaks.
    """
    text = (text or "").strip()
    if not text:
        return ""
    paragraphs = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    body = "".join(
        "<p style='margin:0 0 0.6em;'>"
        + html.escape(chunk).replace("\n", "<br>")
        + "</p>"
        for chunk in paragraphs
    )
    return (
        "<div style='border-left:4px solid #6c8ebf;background:#f5f8fc;"
        "padding:0.75em 1em;margin:0 0 1em;border-radius:4px;'>"
        "<p style='margin:0 0 0.5em;font-weight:600;'>Expected study design "
        "<span style='font-weight:400;color:#555;'>(a priori, from the paper / "
        "dataset)</span></p>"
        f"{body}"
        "</div>"
    )


def _slug(text: str) -> str:
    """Turn a section title into a lowercase, hyphenated anchor id."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "section"


def _resolve_metric(step_cfg: tp.Any, default_cfg: tp.Any) -> str:
    """Prefer an authored display name, then label the configured scorer."""
    step_scoring = step_cfg.scoring if step_cfg is not None else {}
    scoring = step_scoring or default_cfg.scoring or {}
    label = scoring.get("metric_name")
    if isinstance(label, str) and label.strip():
        return label
    name = scoring.get("name")
    return metric_label(name) if isinstance(name, str) and name.strip() else "Score"


def _plotly_html(fig: tp.Any) -> str:
    """Serialise a Plotly figure to an embeddable HTML fragment."""
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": False},
    )


# Map neuralset neuro-type class names to display labels.
_MODALITY_LABELS = {
    "Eeg": "EEG",
    "Meg": "MEG",
    "Ieeg": "iEEG",
    "Emg": "EMG",
    "Fnirs": "fNIRS",
    "Fmri": "fMRI",
}


#: Key-facts table. Autoescaping: ``label`` and ``value`` are escaped by default,
#: so callers pass plain text unescaped; a value that is genuinely trusted HTML
#: (e.g. a ``<code>``/``<a>`` snippet) is passed as ``markupsafe.Markup`` to render
#: verbatim. ``if value`` drops empty-value rows.
_KV_TABLE_TMPL = fragment_template(
    '<table style="border-collapse:collapse; margin:0.4em 0;">'
    "{% for label, value in rows if value %}"
    '<tr><th style="text-align:left; padding:4px 16px 4px 0; '
    'white-space:nowrap; vertical-align:top; font-weight:600;">{{ label }}</th>'
    '<td style="padding:4px 0; vertical-align:top;">{{ value }}</td></tr>'
    "{% endfor %}</table>"
)


def _kv_table(rows: list[tuple[str, str]]) -> str:
    """Render ``(label, value)`` pairs as a compact two-column table.

    Both columns are HTML-escaped by default (the fragment template autoescapes),
    so callers pass plain text as-is; a value that is already trusted HTML is
    passed as :class:`markupsafe.Markup` to render verbatim.  Rows with an empty
    value are dropped.
    """
    return _KV_TABLE_TMPL.render(rows=rows)


def _modality_label(study_cls: type[study.Study], validation: StudyValidation) -> str:
    """Human-readable modality string (e.g. ``"EEG"`` / ``"fMRI"``).

    Prefers ``study_cls.neuro_types()``; falls back to the configured
    extractor name when the study does not expose neuro types.
    """
    labels: list[str] = []
    try:
        # ``neuro_types()`` returns a frozenset of event-type *names* (strings),
        # e.g. {"Eeg"}, {"Meg"}, {"Fmri"}.
        neuro_types = {str(t) for t in study_cls.neuro_types()}
    except Exception:
        logger.debug(
            "study_cls.neuro_types() unavailable; falling back to extractor name",
            exc_info=True,
        )
        neuro_types = set()
    for key, label in _MODALITY_LABELS.items():
        if key in neuro_types:
            labels.append(label)
    if not labels:
        name = (validation.neuro or {}).get("name", "")
        for key, label in _MODALITY_LABELS.items():
            if name.lower().startswith(key.lower()):
                labels.append(label)
                break
    return ", ".join(labels)


def _feature_model_label(
    validation: StudyValidation, extractor: dict[str, tp.Any] | None = None
) -> str:
    """Best-effort name of the stimulus feature model (extractor).

    ``extractor`` (a per-step override, e.g. an encoding step that uses a
    different feature than the top-level decoding default) takes precedence over
    ``validation.extractor`` when non-empty.
    """
    ext = extractor or validation.extractor or {}
    return str(ext.get("model_name") or ext.get("name") or "").strip()


def _model_label(model_cfg: tp.Any) -> str:
    """Best-effort name of the predictive estimator from a ``model`` config.

    Handles both a flat ``{"name": ...}`` mapping and the common nested shape
    ``{"estimator": {"name": "RidgeCV", ...}}`` used in the TOMLs.
    """
    if not isinstance(model_cfg, dict):
        return ""
    name = model_cfg.get("name")
    if name:
        return str(name).strip()
    for val in model_cfg.values():
        if isinstance(val, dict) and val.get("name"):
            return str(val["name"]).strip()
    return ""


def _population_label(events: pd.DataFrame | None) -> str:
    """Summarise the study population from diagnosis/group columns, if present."""
    if events is None:
        return ""
    cols = getattr(events, "columns", [])
    for col in _SUBJECT_LABEL_FIELDS:
        if col in cols:
            try:
                vals = events.groupby("subject")[col].first().dropna().astype(str)
                uniq = sorted({v.strip() for v in vals if v.strip()})
                if uniq:
                    return ", ".join(uniq)
            except Exception:
                logger.debug(
                    "population aggregation failed for column %r", col, exc_info=True
                )
                continue
    return ""


def _description_html(text: str) -> str:
    """Render a concise plain-text section description with HTML escaping."""
    return (
        '<p class="section-description" '
        'style="color:var(--color-foreground-secondary); margin:0 0 0.8em;">'
        f"{html.escape(text)}</p>"
    )


def _analysis_caption(
    kind: str, modality: str, validation: StudyValidation, metric: str
) -> str:
    """Concise, config-derived description rendered under a Results heading."""
    modality = modality or "neural"
    stim = (validation.event_type or "stimulus").strip()
    # Resolve the feature/estimator, preferring a per-step override over the
    # default (e.g. encoding may use a different extractor than decoding).
    step_cfg = getattr(validation, kind, None)
    step_extractor = getattr(step_cfg, "extractor", None) or None
    feat = _feature_model_label(validation, step_extractor)
    feat_part = f"<code>{html.escape(feat)}</code> " if feat else ""
    m = html.escape(metric)
    mod = html.escape(modality)
    stim_e = html.escape(stim)
    model = _model_label(getattr(step_cfg, "model", None) or validation.model)
    using = f" using <code>{html.escape(model)}</code>" if model else ""
    if kind == "decoding":
        extractor = step_extractor or validation.extractor or {}
        if extractor.get("name") == "LabelEncoder":
            target = f"{stim_e} labels"
        else:
            target = f"{feat_part}{stim_e} features"
        text = f"Predict {target} from the {mod} signal ({m}){using}."
        scoring = getattr(step_cfg, "scoring", None) or validation.scoring or {}
        metric_name = str(scoring.get("name", "")).lower()
        if metric_name in ("correlation", "corr") or (
            not metric_name and metric == "Pearson r"
        ):
            text += " Pearson r compares predicted and actual feature values across held-out examples"
            text += (
                ", averaged over feature dimensions."
                if scoring.get("mean", True)
                else ", separately for each feature dimension."
            )
    elif kind == "encoding":
        text = (
            f"Predict the {mod} response from {feat_part}{stim_e} features ({m}){using}."
        )
    elif kind == "connectivity":
        text = f"Per-participant functional connectivity over the {mod} recording ({m})."
    else:
        return ""
    caption = (
        f'<p class="section-description" style="color:var(--color-foreground-secondary); margin:0 0 0.8em;">'
        f"{text}</p>"
    )
    exclude = getattr(step_cfg, "exclude", None)
    if exclude:
        exclude_e = html.escape(exclude)
        caption += (
            '<p style="color:var(--color-foreground-secondary); margin:0 0 0.8em; '
            'font-style:italic;">'
            f"Encoding excludes rows matching <code>{exclude_e}</code>; "
            "decoding and events are unaffected.</p>"
        )
    return caption


def _figure_section_url(
    report_figures: tp.Any | None,
    section: str,
    report_dir: Path,
    served_root: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Render a figure *section* and return ``(cache_dir, base_url)``.

    Renders *section* via the exca-cached
    :class:`~neuralreport.figures.ReportFigures` (a cache hit when the figures
    already exist) and resolves the resulting cache directory to a report-relative
    URL.  Returns ``(None, None)`` when no renderer is configured or the section
    produced no files (so the caller skips the section).  A figure cache outside
    *served_root* is linked to through the virtual ``_cache/`` prefix (see
    :func:`~neuralreport.cache_urls.cache_relative_url`).  Raises ``ValueError``
    when the cached directory is under neither: the report links to it with a
    relative URL and there is no asset fallback.

    Parameters
    ----------
    report_figures : ReportFigures or None
        The figure renderer.  ``None`` disables every figure section.
    section : str
        One of the ``figures.SECTION_*`` names.
    report_dir : Path
        Directory the report HTML lives in (the base for the relative URL); may
        be a per-study ``<slug>/`` subfolder of the served root.
    served_root : Path or None
        Directory served over HTTP (where the ``.cache`` lives).  Defaults to
        *report_dir* (flat layout, back-compat); when the report is nested, this
        is the true output dir so the servability check still passes and the URL
        becomes report-relative (e.g. ``../.cache/...``).

    Returns
    -------
    tuple[Path | None, str | None]
        ``(cache_dir, base_url)`` or ``(None, None)``.
    """
    if report_figures is None:
        return None, None
    if served_root is None:
        served_root = report_dir
    # ``render`` yields nothing for a section whose scores are missing (it
    # refuses to cache a scoreless render), so the iterator may be empty.
    rendered = next(iter(report_figures.render([section])), None)
    if rendered is None:
        return None, None
    dir_path = Path(rendered)
    if not dir_path.is_dir() or not any(dir_path.iterdir()):
        return None, None
    # The figure cache root, so a cache outside the served root links through
    # the virtual ``_cache/`` prefix instead of failing.
    cache_root = getattr(getattr(report_figures, "figures_backend", None), "folder", None)
    base_url = cache_relative_url(dir_path, report_dir, served_root, cache_root)
    if base_url is None:
        raise ValueError(
            f"Cached figures for {section!r} at {dir_path} are neither under the "
            f"served root {served_root} nor the figure cache {cache_root}; cannot "
            "build a relative URL."
        )
    return dir_path, base_url


def _linked_panel_ids(ids: tp.Iterable[str], extension: str) -> tuple[list[str], str]:
    linked = []
    omitted = 0
    for short_id in ids:
        if is_figure_filename(short_id + extension):
            linked.append(short_id)
        else:
            omitted += 1
            logger.warning(
                "Cannot link figure panel with filename %r", short_id + extension
            )
    note = (
        f"<p>Participant panels unavailable due to unsupported filenames: {omitted}.</p>"
        if omitted
        else ""
    )
    return linked, note
