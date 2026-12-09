# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Connectivity analysis section (resting-state / event-free studies)."""

from __future__ import annotations

import html
import logging
import typing as tp
from pathlib import Path

import numpy as np

from ..config import StudyValidation
from ..figures import SECTION_CONNECTIVITY
from ..plots import (
    _figure_toolbar_html,
    _plot_actual_vs_predicted_html,
    _plot_confusion_html,
    _plot_connectivity_html,
)
from ._common import _description_html, _figure_section_url

if tp.TYPE_CHECKING:
    import pandas as pd  # noqa: F401

logger = logging.getLogger(__name__)


def _connectivity_setup_html(
    *,
    projection: tp.Any,
    mesh: str | None,
    n_dim: int,
    matrix_kind: str,
) -> str:
    """One-paragraph summary of the connectivity nodes / space / measure.

    Derives the node description straight from the neuro ``projection`` (the
    authoritative front-end), so the report states whether connectivity is over
    ROIs (which parcellation), surface vertices (which mesh) or sensors.
    """
    proj = projection if isinstance(projection, dict) else {}
    proj_name = proj.get("name")
    if proj_name == "AtlasProjector":
        atlas = str(proj.get("atlas") or "atlas")
        n_rois = (proj.get("atlas_kwargs") or {}).get("n_rois")
        nodes = (
            f"{n_rois or n_dim} regions of the "
            f"<strong>{html.escape(atlas)}</strong> parcellation"
        )
        space = "volumetric MNI space"
    elif proj_name == "SurfaceProjector":
        m = str(proj.get("mesh") or mesh or "fsaverage")
        nodes = f"{n_dim} vertices on the <strong>{html.escape(m)}</strong> surface"
        space = f"{html.escape(m)} surface space"
    else:
        nodes = f"{n_dim} sensors/channels"
        space = "sensor space"

    is_corr = matrix_kind == "correlation"
    measure = "Pearson correlation" if is_corr else f"{html.escape(matrix_kind)}"

    return (
        '<p class="section-description" '
        'style="color:var(--color-foreground-secondary); margin:0 0 0.8em;">'
        f"{measure.capitalize()} between {nodes} in {space}.</p>"
    )


def _prediction_summary_html(
    conn_cfg: tp.Any,
    pred: dict[str, tp.Any],
    n_dim: int,
) -> str:
    """Concise description and numeric result of connectivity prediction."""
    col = str(conn_cfg.target_field)
    sc = pred.get("score")
    n = len(pred["subjects"])
    n_edges = n_dim * (n_dim - 1) // 2
    features = (
        f"the {n_edges} unique edges (upper triangle) of each participant's "
        f"{n_dim}×{n_dim} functional-connectivity matrix"
    )

    if sc is None or not np.isfinite(sc):
        reason = html.escape(pred.get("score_unavailable_reason", ""))
        return (
            _description_html(
                f"Predict {col} from connectivity edges using a cross-validated model."
            )
            + f"<p>Features: {features}.</p>"
            "<p><strong>Result.</strong> The cross-validated score could not be "
            f"computed for the {n} available participants. {reason} "
            "No score is reported.</p>"
        )

    sd = float(pred["score_std"])
    if conn_cfg.target_type == "categorical":
        classes = [str(c) for c in (pred.get("class_names") or [])]
        n_classes = len(classes)
        chance = 1.0 / n_classes if n_classes else 0.0
        cls_txt = ", ".join(html.escape(c) for c in classes)
        return (
            _description_html(
                f"Predict {col} from connectivity edges (balanced accuracy) using logistic regression."
            )
            + f"<p>Classes ({n_classes}): {cls_txt}. Features: {features}.</p>"
            "<p>Balanced accuracy = "
            f"<strong>{sc:.3f} ± {sd:.3f}</strong> across folds "
            f"(n = {n} participants); chance = {chance:.3f}.</p>"
        )

    return (
        _description_html(
            f"Predict {col} from connectivity edges (R²) using ridge regression."
        )
        + f"<p>Features: {features}.</p>"
        f"<p>R² = <strong>{sc:.3f} ± {sd:.3f}</strong> "
        f"across folds (n = {n} participants).</p>"
    )


def _run_connectivity_section(
    validation: StudyValidation,
    events: pd.DataFrame,
    add: tp.Callable[[str, str, str], None],
    output_dir: Path,
    report_figures: tp.Any | None,
    fmri: bool,
    mesh: str | None,
    all_scored_participants: list[str],
    served_root: Path | None = None,
) -> None:
    """Render the connectivity analysis sections via *add*.

    Per-participant connectivity matrices come from the exca-cached
    :meth:`~neuralreport.figures.ReportFigures.load_connectivity_matrices`, so the
    inline interactive heatmap, the numeric network summary, the optional prediction
    and the cached grand-average / weight SVGs all derive from one cached
    computation.  For fMRI a network-based sort order organises the matrix and the
    grand-average / weight SVGs are rendered (and cached) by *report_figures*; the
    report links to them by URL.  For EEG/MEG no standalone matrix plot is
    produced (the matrix is hard to interpret without an a-priori network
    ordering); the matrices are used only as prediction features.

    Parameters
    ----------
    validation : StudyValidation
        Config with a non-``None`` ``connectivity`` field.
    events : pd.DataFrame
        Full events DataFrame.
    add : callable
        ``add(title, group, html)`` section accumulator from
        :func:`generate_report`.
    output_dir : Path
        The served root; cached connectivity SVGs are linked relative to it.
    report_figures : ReportFigures or None
        Provides the cached matrices and SVGs.  The section is skipped when
        ``None``.
    fmri : bool
        Whether this is an fMRI study (enables the atlas-organised standalone
        matrix plot).
    mesh : str or None
        fsaverage mesh name (only relevant when ``fmri=True``).
    all_scored_participants : list of str
        Participant IDs to process.  Falls back to all participants in *events*
        when empty.
    """
    from ..analysis import (
        connectivity_targets,
        resolve_sort_order,
        within_between_network_summary,
    )

    assert validation.connectivity is not None
    conn_cfg = validation.connectivity

    if report_figures is None:
        logger.warning("No figure renderer available — skipping connectivity section.")
        return

    participants: list[str] = all_scored_participants or sorted(
        str(s) for s in events["subject"].unique()
    )

    # Unloadable or oversized time series have no matrix. Incompatible channel
    # identities are different: the loader withholds the entire cohort result.
    conn_matrices = report_figures.load_connectivity_matrices(participants)
    if not conn_matrices:
        reason = report_figures.connectivity_unavailable_reason
        if reason is not None:
            add("Connectivity unavailable", "Summary", _description_html(reason))
        else:
            logger.warning(
                "No connectivity matrices computed — skipping connectivity section."
            )
        return

    n_dim = next(iter(conn_matrices.values())).shape[0]

    # EEG/MEG resting-state prediction uses covariance (preserves channel power);
    # fMRI keeps correlation (bounded, needed by the network matrix plot).  An
    # explicit matrix_kind overrides this modality default.  Label/scale by the
    # actual kind: Pearson uses an explicit [-1, 1] range; an unbounded covariance
    # matrix gets a data-driven symmetric range (vmin/vmax left None).
    matrix_kind = conn_cfg.matrix_kind or ("correlation" if fmri else "covariance")
    is_corr = matrix_kind == "correlation"
    mk_label = "Pearson r" if is_corr else matrix_kind.capitalize()
    mk_vmin, mk_vmax = (-1.0, 1.0) if is_corr else (None, None)

    # State up-front the nodes / space / measure so matrix entries are unambiguous
    # (ROI-vs-ROI, vertex-vs-vertex or sensor-vs-sensor, and in which space).
    projection = (validation.neuro or {}).get("projection")
    add(
        "Connectivity Setup",
        "Summary",
        _connectivity_setup_html(
            projection=projection,
            mesh=mesh,
            n_dim=n_dim,
            matrix_kind=matrix_kind,
        ),
    )

    # Network sort order (fMRI only); EEG/MEG has no a-priori ordering, so its
    # matrix is left unsorted and not rendered as a standalone plot.
    sort_idx: np.ndarray | None = None
    tick_info: list[tuple[int, str]] | None = None
    net_labels: np.ndarray | None = None  # integer per-vertex network labels
    if fmri:
        sort_idx, tick_info, net_labels = resolve_sort_order(
            conn_cfg, mesh, n_dim, projection=projection
        )

    grand_avg_matrix = np.mean(list(conn_matrices.values()), axis=0)

    # Cached connectivity SVGs (grand-average / weights) live in the colocated
    # cache; render once and link by URL.  fMRI-only (needs a network ordering),
    # so the directory is empty for EEG/MEG and these links are skipped.
    conn_dir, conn_base = _figure_section_url(
        report_figures, SECTION_CONNECTIVITY, output_dir, served_root
    )

    if sort_idx is not None and tick_info is not None:
        if (
            conn_base is not None
            and conn_dir is not None
            and (conn_dir / "grand_average.svg").is_file()
        ):
            add(
                "Connectivity Matrix (Grand Average)",
                "Summary",
                _description_html("Connectivity averaged across participants.")
                + _figure_toolbar_html(
                    f"{conn_base}/grand_average.svg", "connectivity_grand_average.svg"
                )
                + f'<img src="{html.escape(conn_base)}/grand_average.svg" '
                'alt="Grand average connectivity matrix">',
            )

        try:
            add(
                "Connectivity Matrix (interactive)",
                "Summary",
                _description_html(
                    "Interactive view of the participant-averaged connectivity matrix."
                )
                + _plot_connectivity_html(
                    grand_avg_matrix,
                    sort_idx,
                    tick_info,
                    title="Grand Average Connectivity (interactive)",
                    metric_name=mk_label,
                    vmin=mk_vmin,
                    vmax=mk_vmax,
                ),
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Interactive connectivity matrix failed: %s", exc)

        # Describe the actual measure and within-/between-network values without
        # inferring data quality from the network pattern.
        caption = _description_html(f"Mean {mk_label} within and between network groups.")
        if net_labels is not None:
            wb = within_between_network_summary(grand_avg_matrix, net_labels)
            if wb is not None:
                caption += (
                    f"<p>Mean within-network {mk_label} = "
                    f"<strong>{wb['within']:.3f}</strong>, "
                    f"between-network {mk_label} = <strong>{wb['between']:.3f}</strong> "
                    f"(within - between = <strong>{wb['difference']:.3f}</strong>, "
                    f"{wb['n_networks']} networks).</p>"
                )
        add("Connectivity: within/between networks", "Summary", caption)

    # ------------------------------------------------------------------
    # Optional: predict participant-level target from connectivity
    # ------------------------------------------------------------------
    if conn_cfg.target_field is not None and conn_cfg.target_type is not None:
        target_values = connectivity_targets(conn_cfg, conn_matrices, events)

        if len(target_values) >= 3:
            try:
                # Reuse the prediction the figure step already ran (shared,
                # memoized on the ReportFigures instance) so it is not run twice.
                pred = report_figures.connectivity_prediction(conn_matrices)
                if pred:
                    col = conn_cfg.target_field
                    add(
                        f"Connectivity Prediction ({col})",
                        "Summary",
                        _prediction_summary_html(conn_cfg, pred, n_dim),
                    )
                    # Confusion matrix (categorical only): cross-validated
                    # counts with balanced accuracy / per-class recall.
                    if pred.get("confusion_matrix") is not None:
                        add(
                            f"Confusion Matrix ({col})",
                            "Summary",
                            _description_html(
                                f"Held-out predictions against observed {col} labels."
                            )
                            + _plot_confusion_html(
                                pred["confusion_matrix"],
                                pred["class_names"],
                                pred["balanced_accuracy"],
                                pred["per_class_accuracy"],
                            ),
                        )
                    # Actual-vs-predicted scatter (continuous only): pooled
                    # out-of-fold predictions against the true target, with a
                    # y = x identity line and the cross-validated R².
                    if pred.get("actual_vs_predicted") is not None:
                        add(
                            f"Actual vs Predicted ({col})",
                            "Summary",
                            _description_html(
                                f"Held-out predictions for {col} against observed values."
                            )
                            + _plot_actual_vs_predicted_html(
                                pred["actual_vs_predicted"],
                                value_name=col,
                            ),
                        )
                    # Classifier weights collapsed to a network×network mean
                    # (fMRI only): the raw ROI×ROI map is too dense to read, so
                    # report_figures caches a compact per-network summary showing
                    # which network pairs drive the prediction.  Skipped for
                    # EEG/MEG (no a-priori network layout); here we just link it.
                    if (
                        fmri
                        and pred.get("feature_importance") is not None
                        and conn_base is not None
                        and conn_dir is not None
                        and (conn_dir / "weights.svg").is_file()
                    ):
                        add(
                            f"Connectivity Weights by Network ({col})",
                            "Summary",
                            _description_html(
                                f"Model weights averaged by network pair for {col} prediction."
                            )
                            + _figure_toolbar_html(
                                f"{conn_base}/weights.svg", "connectivity_weights.svg"
                            )
                            + f'<img src="{html.escape(conn_base)}/weights.svg" '
                            'alt="Connectivity prediction weights by network">',
                        )
            except Exception as exc:  # pragma: no cover
                logger.warning("Connectivity prediction failed: %s", exc)
        else:
            logger.warning(
                "Only %d participant(s) have target %r — need ≥3 for prediction.",
                len(target_values),
                conn_cfg.target_field,
            )
