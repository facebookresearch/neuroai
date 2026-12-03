# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interactive events browser widget."""

import html
import json
import typing as tp

from ._common import plotly_cdn_url

if tp.TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Interactive events table linked to the event-time plot
# ---------------------------------------------------------------------------


def _events_browser_html(
    manifest: dict[str, list[dict[str, tp.Any]]],
    default_id: str | None = None,
    scored_type: str | None = None,
    neural_types: list[str] | None = None,
) -> str:
    """Build the embedded events browser: dropdowns + slider + table + plot.

    The widget is embedded directly in the report section (no iframe) and driven
    by the ``eventsBrowser`` Alpine component (``static/events_browser.js``,
    registered via ``Alpine.data()``).  Two ``<select>`` controls choose a
    participant and one of its timelines; the timeline's events are loaded lazily
    and rendered into a jQuery-free DataTables 3 grid (+ Select 4) plus a Plotly
    event-time plot, with a dual-handle time-range slider (noUiSlider) between
    them.  Each manifest entry carries a ``url`` pointing at the timeline's cached
    parquet file; the events are read straight from it (client-side, via
    hyparquet) and shaped by ``buildPayload`` in ``static/events_browser.js``.

    Interaction:

    * On load (and on participant/timeline change) the slider is set to the
      span of the first 100 events; the table and plot show every event whose
      ``start`` falls in that window.  Dragging the handles widens/narrows the
      window across the full timeline extent and updates both views.
    * Type checkboxes (grouped with the dropdowns at the top) toggle event
      types in both the table and the plot.
    * Rows are selectable (DataTables Select, ``multi+shift``).  When one or
      more rows are selected the plot shows exactly the selected rows; when the
      selection is cleared it falls back to the windowed/filtered events.

    Lazy loading uses ``fetch`` / dynamic ``import`` and therefore requires the
    report to be served over HTTP with byte ranges (e.g. ``neuralreport serve``);
    opening the report as a bare ``file://`` URL will not fetch the per-timeline
    parquet or the hyparquet modules.

    Parameters
    ----------
    manifest : dict
        Maps a participant short ID to a list of
        ``{"i": int, "label": str, "url": str}`` entries, one per timeline.
        ``url`` points at the timeline's cached parquet, read client-side via
        hyparquet.
    default_id : str or None
        Participant selected (and loaded) initially. Defaults to the first key.
    scored_type : str or None
        The study's scored stimulus event (``validation.event_type``, e.g.
        ``"Image"``).  When present in a timeline it is pinned just below the
        neural rows.
    neural_types : list of str or None
        The neural-recording event types (``"Meg"``, ``"Eeg"``, ``"Fmri"``,
        ...).  Any that are present in a timeline are pinned to the **top** rows
        of the event-time plot, with ``scored_type`` directly beneath them and
        the remaining event types listed alphabetically below that.  With
        neither given the rows fall back to plain alphabetical order.

    Returns
    -------
    str
        An HTML fragment: an ``x-data="eventsBrowser(...)"`` wrapper containing
        the controls, slider, table, and plot.
    """
    short_ids = list(manifest.keys())
    default_id = default_id or (short_ids[0] if short_ids else "")
    options = "".join(
        f'<option value="{html.escape(s)}"'
        f"{' selected' if s == default_id else ''}>{html.escape(s)}</option>"
        for s in short_ids
    )

    config_json = json.dumps(
        {
            "manifest": manifest,
            "default": default_id,
            "scoredType": scored_type or None,
            "neuralTypes": list(neural_types or []),
            # The browser only loads plotly when the page has none yet; hand it
            # the same build the figures use so it never pulls a second version.
            "plotlyUrl": plotly_cdn_url(),
        }
    )

    # The interactive logic ships as the ``events_browser.js`` ES module (served
    # from ``_static/``).  Its ``eventsBrowser`` factory is registered with Alpine
    # via ``Alpine.data()`` in ``report.js``, so this wrapper mounts one instance
    # with ``x-data="eventsBrowser({config})"`` (mirrors the ``figureSwitch``
    # config-in-attribute pattern).  ``html.escape(..., quote=True)`` makes the
    # JSON safe inside the double-quoted attribute; the browser un-escapes it back
    # to valid JSON before Alpine evaluates the expression.  Alpine drives the
    # controls declaratively (``x-model``/``x-for``/``x-text``) and reaches the
    # table/plot/slider through ``x-ref`` (no per-instance ids needed), so
    # multiple browsers on one page never collide.
    config_attr = html.escape(config_json, quote=True)

    return f"""
<div class="events-browser" x-data="eventsBrowser({config_attr})">
  <div style="display:flex; flex-wrap:wrap; gap:6px 18px; align-items:flex-end;
       margin-bottom:10px; padding:8px 10px; background:#f7f7f7;
       border:1px solid #eee; border-radius:4px;">
    <div>
      <label style="font-weight:600; margin-right:6px;">Participant:
        <select class="form-select form-select-sm"
                style="display:inline-block; width:auto; min-width:120px;"
                x-model="participant" @change="onParticipant()">{options}</select>
      </label>
    </div>
    <div>
      <label style="font-weight:600; margin-right:6px;">Timeline:
        <select class="form-select form-select-sm"
                style="display:inline-block; width:auto; min-width:160px;"
                x-model="timeline" @change="onTimeline()">
          <template x-for="t in timelines" :key="t.i">
            <option :value="t.i" x-text="t.label"></option>
          </template>
        </select>
      </label>
    </div>
    <span style="color:#888; font-size:0.85em;" x-text="loadingMsg"></span>
    <div style="flex-basis:100%; margin-top:4px;" x-show="allTypes.length">
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:4px 14px;">
        <span style="font-weight:600; min-width:48px;">type:</span>
        <template x-for="t in allTypes" :key="t">
          <label style="cursor:pointer; white-space:nowrap; font-size:0.9em;" :title="t">
            <input type="checkbox" style="margin-right:4px; vertical-align:middle;"
                   x-model="types[t]" @change="applyTypeFilter()">
            <span style="display:inline-block; width:9px; height:9px; border-radius:2px;
                  margin-right:4px; vertical-align:middle;"
                  :style="'background:' + (colors[t] || '#888')"></span>
            <span x-text="t.length > 44 ? '\u2026' + t.slice(-44) : t"></span>
          </label>
        </template>
      </div>
    </div>
  </div>
  <div style="width:100%;" x-ref="plot"></div>
  <div style="margin:16px 8px 6px;">
    <div x-ref="slider"></div>
    <div style="font-size:0.8em; color:#666; margin-top:8px;" x-text="windowLabel"></div>
  </div>
  <div style="margin:10px 0 4px;"
       x-effect="if ($refs.selall) $refs.selall.indeterminate =
                 (selCount > 0 && selCount < totalCount)">
    <label style="font-weight:600; cursor:pointer; user-select:none;">
      <input type="checkbox" x-ref="selall" style="vertical-align:middle; margin-right:6px;"
             :checked="totalCount > 0 && selCount === totalCount"
             @change="toggleSelectAll()">Select all
    </label>
    <span style="margin-left:10px; color:#888; font-size:0.85em;">
      (click a row to toggle, shift-click to select a range)
    </span>
  </div>
  <div style="overflow-x:auto;">
    <table class="display compact" style="width:100%;" x-ref="table"></table>
  </div>
</div>
"""
