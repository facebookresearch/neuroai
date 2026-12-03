# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Logical report-figure section names and their per-section cache schema."""

# Logical section names handled by ReportFigures.render.  These double as the
# manifest figure keys, so they stay stable/human-readable; a section can be
# re-keyed (invalidated) without renaming it by bumping its ``_SECTION_SCHEMA``
# entry, which feeds ``_RenderSectionStep.schema_version`` and thus that step's
# own cache key.
SECTION_DECODING = "decoding"
SECTION_ENCODING = "encoding"
SECTION_EVOKED = "evoked"
SECTION_DROP_GRID = "drop_grid"
SECTION_CONNECTIVITY = "connectivity"
SECTION_SENSOR_3D = "sensor_3d"

# The encoding section's grand-average spatial scores, as data rather than a
# figure: the index averages them across the studies of a matrix cell.
SPATIAL_FILE = "spatial.json"

# Which score arrays a section draws from.  A section listed here renders nothing
# without at least one of its sources, and that emptiness means "the analysis did
# not produce scores", not "there was nothing to draw" -- the two are
# indistinguishable once cached, so ``ReportFigures.render`` refuses to cache the
# former (see :meth:`ReportFigures._section_has_scores`).
#
# ``connectivity`` is deliberately absent: it falls back to the events subjects
# when no participant was scored, so it still renders without scores.
_SECTION_SCORE_SOURCES: dict[str, tuple[str, ...]] = {
    SECTION_DECODING: (SECTION_DECODING,),
    SECTION_ENCODING: (SECTION_ENCODING,),
    # Participant-panel sections keyed off the scored-participant list, which is
    # the union of the two score sets.  ``sensor_3d`` draws sensor geometry
    # rather than scores, but it still emits one panel per *scored* participant,
    # so an unscored run renders it empty just the same.
    SECTION_EVOKED: (SECTION_DECODING, SECTION_ENCODING),
    SECTION_DROP_GRID: (SECTION_DECODING, SECTION_ENCODING),
    SECTION_SENSOR_3D: (SECTION_DECODING, SECTION_ENCODING),
}

# Per-section cache-schema versions.  Each section renders in its own
# :class:`_RenderSectionStep`, whose cache key includes a ``schema_version``
# field fed from this table.  Bumping a section's entry re-keys *only* that
# section's cache (its own Step folder), forcing a one-time regeneration on the
# next validate without touching the sibling connectivity / evoked caches.
# Baseline is 0 (the default ``schema_version``, dropped from the uid), so
# unchanged sections never churn.  Bump an entry when a section gains or drops
# output files (e.g. a static SVG or an interactive HTML) *or* when the contents
# of one change in a way readers must see, since exca otherwise treats an
# already-recorded key as done and returns the stale entry.
_SECTION_SCHEMA: dict[str, int] = {
    SECTION_DECODING: 1,
    SECTION_ENCODING: 3,
    SECTION_EVOKED: 1,
    SECTION_DROP_GRID: 1,
    SECTION_CONNECTIVITY: 3,
    SECTION_SENSOR_3D: 2,
}

# Cache-schema version of the per-participant evoked build.
_EVOKED_BUILD_SCHEMA = 1
