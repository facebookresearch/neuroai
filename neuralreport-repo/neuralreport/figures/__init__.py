# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cache report figures (SVG / standalone HTML) in exca, config-versioned.

Report figures are a deterministic function of the cached analysis results
(encoding / TRF scores, neuro timeseries) plus a small amount of render-only
configuration.  Rather than writing them next to the HTML (an ``assets/``
folder that has to be regenerated and kept in sync by hand), they are produced
by an exca-cached step and stored in the same colocated ``.cache`` the events
parquet lives in.  The report then links to them with cache-relative URLs, just
like the events table.

The package is split by concern; the names below are re-exported so
``from neuralreport.figures import X`` keeps working:

* :mod:`._sections` - the logical ``SECTION_*`` names + ``_SECTION_SCHEMA``.
* :mod:`._filedir` - :class:`FileDir`, the exca serialization handler (registered
  via ``@DumpContext.register``) that stores a ``{filename: text-content}``
  mapping as a directory of files under the cache's ``data/`` folder, plus the
  ``_fig_to_svg`` helper.
* :mod:`._panels` - stateless helpers that render a section's inputs into a
  ``{filename: content}`` mapping.
* :mod:`._steps` - the per-item :class:`exca.steps.Step` subclasses.
* :mod:`.model` - :class:`ReportFigures`, the pydantic model whose cached
  ``render`` turns a section name into such a mapping.

To force a re-render of a single section after a plotting-code change, bump its
``_SECTION_SCHEMA`` entry.
"""

from ._filedir import FileDir, _fig_to_svg
from ._panels import (
    _drop_grid_files,
    _encoding_panel_files,
    _evoked_panel_files,
    _fmri_brain_panel_files,
)
from ._sections import (
    _SECTION_SCHEMA,
    SECTION_CONNECTIVITY,
    SECTION_DECODING,
    SECTION_DROP_GRID,
    SECTION_ENCODING,
    SECTION_EVOKED,
    SECTION_SENSOR_3D,
    SPATIAL_FILE,
)
from ._steps import (
    _ConnectivityMatrixStep,
    _EvokedBuildStep,
    _RenderSectionStep,
)
from .model import ReportFigures

__all__ = [
    "SECTION_DECODING",
    "SECTION_ENCODING",
    "SECTION_EVOKED",
    "SECTION_DROP_GRID",
    "SECTION_CONNECTIVITY",
    "SECTION_SENSOR_3D",
    "SPATIAL_FILE",
    "_SECTION_SCHEMA",
    "FileDir",
    "_fig_to_svg",
    "_encoding_panel_files",
    "_evoked_panel_files",
    "_fmri_brain_panel_files",
    "_drop_grid_files",
    "_EvokedBuildStep",
    "_ConnectivityMatrixStep",
    "_RenderSectionStep",
    "ReportFigures",
]
