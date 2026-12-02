# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Plotting helpers for validation reports.

This package groups the report's figure/table renderers by domain; the names
below are re-exported so ``from neuralreport.plots import X`` keeps working.
"""

from .._participants import (
    _short_participant_labels,
)
from ._common import (
    _figure_toolbar_html,
    _reduce_scores,
)
from .connectivity import (
    _plot_connectivity_html,
    _plot_connectivity_matrix,
)
from .decoding import (
    _decoding_class_balance_html,
    _plot_grand_average,
    _plot_group_grand_average_html,
    _scores_summary_table,
    _summary_table_html,
)
from .diagnostics import (
    _plot_actual_vs_predicted,
    _plot_actual_vs_predicted_html,
    _plot_confusion_html,
    _plot_confusion_matrix,
    _plot_drop_grid,
)
from .encoding import (
    _brain_comparison_html,
    _encoding_comparison_html,
    _encoding_head_grid,
    _encoding_topomap_figure,
    _evoked_butterfly_figure,
    _project_encoding_scores,
    _sensor3d_widget_html,
)
from .events import (
    _events_browser_html,
)
from .fmri import (
    _FSAVERAGE_HEMI_VERTICES,
    _SURFACE_THRESHOLD,
    _coarsen_surface,
    _expand_parcels_to_vertices,
    _fmri_surface_stat_html,
    _resolve_surface_scale,
)
from .networks import (
    _fmri_network_bar_brain_svg,
)
from .sensor3d import (
    build_sensor3d_figure,
    build_sensor3d_static_figure,
    build_sensor_layout_figure,
    get_channel_positions,
    get_channel_types,
)

__all__ = [
    "_figure_toolbar_html",
    "_short_participant_labels",
    "_reduce_scores",
    "_plot_grand_average",
    "_plot_group_grand_average_html",
    "_decoding_class_balance_html",
    "_scores_summary_table",
    "_summary_table_html",
    "_project_encoding_scores",
    "_encoding_topomap_figure",
    "_encoding_head_grid",
    "_evoked_butterfly_figure",
    "_encoding_comparison_html",
    "_brain_comparison_html",
    "_sensor3d_widget_html",
    "_SURFACE_THRESHOLD",
    "_FSAVERAGE_HEMI_VERTICES",
    "_coarsen_surface",
    "_resolve_surface_scale",
    "_expand_parcels_to_vertices",
    "_fmri_surface_stat_html",
    "_fmri_network_bar_brain_svg",
    "_plot_connectivity_matrix",
    "_plot_connectivity_html",
    "_events_browser_html",
    "_plot_drop_grid",
    "_plot_confusion_html",
    "_plot_actual_vs_predicted_html",
    "_plot_confusion_matrix",
    "_plot_actual_vs_predicted",
    "get_channel_positions",
    "get_channel_types",
    "build_sensor3d_figure",
    "build_sensor3d_static_figure",
    "build_sensor_layout_figure",
]
