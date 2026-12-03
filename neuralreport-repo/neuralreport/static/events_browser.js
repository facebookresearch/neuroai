// Interactive events browser, served as an Alpine component. The factory
// `eventsBrowser(cfg)` is registered with Alpine via `Alpine.data()` in the
// report entry module (`report.js`), so each Events section mounts one instance
// with `x-data="eventsBrowser({...})"` on its wrapper `<div>` (emitted by
// `neuralreport.plots.events._events_browser_html`). Alpine owns the reactive
// controls (participant/timeline dropdowns, type checkboxes, slider label,
// select-all tri-state, loading message) via `x-model`/`x-for`/`x-text`; the
// table itself is a jQuery-free DataTables 3 grid (+ Select 4 for multi+shift
// selection) driven imperatively through an `x-ref`, and the event-time view is
// a Plotly plot. All per-instance state lives on the component object, so
// multiple browsers coexist on a page without colliding. CDN libs
// (DataTables/Select/Plotly/noUiSlider, and hyparquet via dynamic `import()`)
// are loaded lazily and are all jQuery-free.

import { isLocalAssetUrl } from "./dom_utils.js";

const HTML_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
// Local copy (this module is the only consumer): escape a value for the Plotly
// hovertext HTML, which is built asynchronously after the parquet loads.
const escapeHtml = (s) =>
  String(s == null ? "" : s).replace(/[&<>"']/g, (c) => HTML_ESCAPES[c]);

const LOAD_ERR_PREFIX = "Could not load events";

// Free-text columns carry whole transcripts on some studies, which stretches the
// grid until the other columns are unreadable. Shorten the rendered cell only:
// DataTables asks for `filter`/`sort` values separately, so search and ordering
// still see the full string, and the untruncated value stays on the `title`.
const MAX_CELL_CHARS = 20;

// Fallback only. The report body embeds its figures with plotly.js by CDN
// reference, so the authoritative version is the one the installed `plotly`
// package pins; Python passes that same URL in as `cfg.plotlyUrl` (see
// `neuralreport.plots._common.plotly_cdn_url`). Asking for a different build
// here would pull a second copy of plotly onto a page that has no figure yet.
const PLOTLY_CDN_FALLBACK = "https://cdn.plot.ly/plotly-3.4.0.min.js";

// True only when the page itself was opened as a bare file:// URL -- the one
// case where lazy loading is fundamentally impossible (browsers refuse
// ranged/CORS fetches against the local filesystem). Never asserted as the
// cause otherwise: an HTTP-served report that fails to load has a real,
// diagnosable server-side or data problem instead.
function isFileProtocol() {
  return typeof location !== "undefined" && location.protocol === "file:";
}

// Diagnostic-only probe run *after* a failed load, purely to produce an
// actionable message -- never used for the real read (hyparquet's own ranged
// fetches inside `loadParquet` do that; this doesn't change or gate them).
// A `Range` GET that comes back `200` instead of `206` means the server
// ignores Range headers, which is exactly the kind of hard-to-guess, corrupt-
// looking failure (the parquet reader gets the file's head where it expected
// an arbitrary offset) that's worth naming outright rather than leaving the
// user to a generic parse error.
async function describeLoadFailure(err, url) {
  console.error("Failed to load events parquet from", url, err);
  let detail = (err && err.message) || String(err);
  let rangeNote = "";
  try {
    const res = await fetch(url, { headers: { Range: "bytes=0-0" } });
    if (!res.ok) {
      detail = `HTTP ${res.status}${res.statusText ? " " + res.statusText : ""}`;
    } else if (res.status === 200) {
      // A ranged request answered 200 (not 206): the server sent the whole
      // file rather than the requested slice, so whatever the reader threw
      // (footer/column-chunk offsets pointing into the wrong bytes) is a
      // downstream symptom of this, not the root cause.
      rangeNote =
        " The server returned the whole file instead of the requested byte " +
        "range (no Range support), which corrupts the incremental read.";
    }
    // res.status === 206: ranges work fine; keep the reader's own error as
    // `detail` above since the failure lies elsewhere.
  } catch (_probeErr) {
    // The diagnostic probe failed too (offline/CORS/etc.); fall back to the
    // reader's own error rather than guessing further.
  }
  let msg = `${LOAD_ERR_PREFIX}: ${detail} (${url}).`;
  if (isFileProtocol()) {
    msg +=
      " The report is open from disk \u2014 serve it over HTTP so the data " +
      "file can be read incrementally.";
  }
  return msg + rangeNote;
}

// Best-effort per-event label: stimulus text, else a human description, else
// the filepath basename; the class code (when present) is appended so
// multiclass paradigms (e.g. SSVEP frequencies) are self-describing in hover.
function eventLabel(r) {
  const nonEmpty = (v) => v !== undefined && v !== null && String(v).trim() !== "";
  let base = "";
  if (nonEmpty(r.text)) {
    base = String(r.text);
  } else if (nonEmpty(r.description)) {
    base = String(r.description);
  } else if (nonEmpty(r.filepath)) {
    const fp = String(r.filepath).replace(/[/]+$/, "");
    const parts = fp.split("/");
    base = parts[parts.length - 1];
  }
  if (nonEmpty(r.code)) {
    const codeStr = `code ${String(r.code)}`;
    base = base ? `${base} (${codeStr})` : codeStr;
  }
  return base;
}

// Reduce-based min/max: avoids Math.min/max.apply's argument-count limit
// (~100K-500K elements depending on the engine) for large event counts.
const arrMin = (arr) => arr.reduce((a, b) => (b < a ? b : a), arr[0]);
const arrMax = (arr) => arr.reduce((a, b) => (b > a ? b : a), arr[0]);

// Extra metadata columns surfaced in the events table (beyond the core
// type/start/duration/text/description/code/filepath) when present and
// non-empty. Entries with '*' are case-insensitive globs (e.g. '*response*'
// matches 'response_time').
const META_PATTERNS = [
  "label",
  "condition",
  "group",
  "diagnosis",
  "sex",
  "age",
  "gender",
  "site",
  "*split*",
  "*response*",
  "*score*",
  "*question*",
  "*item*",
];
// Regex-free glob match (avoids escaping): '*' matches any run of chars.
function globMatch(lc, pat) {
  const parts = pat.split("*");
  if (parts.length === 1) return lc === pat;
  if (parts[0] !== "" && lc.indexOf(parts[0]) !== 0) return false;
  let pos = parts[0].length;
  for (let j = 1; j < parts.length - 1; j++) {
    const seg = parts[j];
    if (seg === "") continue;
    const idx = lc.indexOf(seg, pos);
    if (idx === -1) return false;
    pos = idx + seg.length;
  }
  const last = parts[parts.length - 1];
  if (last !== "") {
    const endIdx = lc.length - last.length;
    if (endIdx < pos || lc.slice(endIdx) !== last) return false;
  }
  return true;
}
function matchesMeta(col) {
  const lc = String(col).toLowerCase();
  for (let i = 0; i < META_PATTERNS.length; i++) {
    if (globMatch(lc, String(META_PATTERNS[i]).toLowerCase())) return true;
  }
  return false;
}

// Build the browser payload from raw parquet rows (read client-side) so the
// cached parquet is the single source of truth for the events table:
// display-column selection, per-type HSL colours, column metadata, row
// coercion, x-range and the initial 100-event slider window.
function buildPayload(rawRows) {
  // ``description`` + ``code`` describe the stimulus / condition (e.g. an SSVEP
  // frequency label and its class code); shown as filterable categorical columns
  // when present so multiclass paradigms are self-describing.  ``code`` is kept
  // categorical (a class label), not numeric, so its filter chip lists classes.
  const preferred = [
    "type",
    "start",
    "duration",
    "text",
    "description",
    "code",
    "filepath",
  ];
  const numericCols = { start: 1, duration: 1 };
  const alwaysCols = { type: 1, start: 1, duration: 1 };
  const rows = rawRows
    .slice()
    .sort((a, b) => (Number(a.start) || 0) - (Number(b.start) || 0));
  const present = (col) => rows.some((r) => r[col] !== undefined);
  const nonempty = (col) => {
    for (const r of rows) {
      const v = r[col];
      if (v === null || v === undefined) continue;
      if (String(v).trim() !== "") return true;
    }
    return false;
  };
  const displayCols = preferred.filter(
    (c) => present(c) && (alwaysCols[c] || nonempty(c))
  );
  // Then any curated metadata/annotation columns (diagnosis, age, group,
  // *response*, ...) present with non-empty values, in parquet column order, so
  // subject-level labels surface in the table beyond the core columns.
  const seen = {};
  const orderedCols = [];
  rows.forEach((r) => {
    Object.keys(r).forEach((k) => {
      if (!seen[k]) {
        seen[k] = 1;
        orderedCols.push(k);
      }
    });
  });
  orderedCols.forEach((c) => {
    if (preferred.indexOf(c) === -1 && matchesMeta(c) && nonempty(c)) {
      displayCols.push(c);
    }
  });
  const typeSet = {};
  rows.forEach((r) => {
    if (r.type !== null && r.type !== undefined) typeSet[String(r.type)] = 1;
  });
  const eventTypes = Object.keys(typeSet).sort();
  const colors = {};
  eventTypes.forEach((et, i) => {
    colors[et] = `hsl(${Math.floor((i * 360) / Math.max(eventTypes.length, 1))}, 65%, 55%)`;
  });
  const colmeta = displayCols.map((c) => {
    const isNum = !!numericCols[c];
    const uniq = {};
    rows.forEach((r) => {
      const v = r[c];
      if (v !== null && v !== undefined) uniq[String(v)] = 1;
    });
    const nUnique = Object.keys(uniq).length;
    return {
      name: c,
      title: c,
      numeric: isNum,
      filter: !isNum && nUnique > 1 && nUnique <= 50,
    };
  });
  const outRows = rows.map((r) => {
    const d = {};
    displayCols.forEach((c) => {
      const val = r[c];
      if (numericCols[c]) {
        const num =
          val === null || val === undefined || val === "" ? NaN : Number(val);
        d[c] = isNaN(num) ? null : num;
      } else {
        d[c] = val === null || val === undefined ? "" : String(val);
      }
    });
    d._label = eventLabel(r);
    return d;
  });
  const starts = rows.map((r) => Number(r.start) || 0);
  const tMin = starts.length ? arrMin(starts) : 0;
  const ends = rows.map((r) => (Number(r.start) || 0) + (Number(r.duration) || 0));
  let tMax = ends.length ? arrMax(ends) : tMin + 1;
  if (!(tMax > tMin)) tMax = tMin + 1;
  const nInit = Math.min(100, rows.length);
  const firstStarts = starts.slice(0, nInit);
  const wLo = firstStarts.length ? arrMin(firstStarts) : tMin;
  let wHi = firstStarts.length ? arrMax(firstStarts) : tMax;
  if (!(wHi > wLo)) wHi = tMax;
  return {
    rows: outRows,
    colmeta,
    colors,
    allTypes: eventTypes,
    xr: [tMin, tMax],
    initWindow: [wLo, wHi],
  };
}

function addCss(href) {
  if (document.querySelector(`link[href="${href}"]`)) return;
  const l = document.createElement("link");
  l.rel = "stylesheet";
  l.href = href;
  document.head.appendChild(l);
}

// Load the CDN libs the browser needs, in order, each only if absent.
function loadScript(src) {
  return new Promise((resolve) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = resolve;
    document.head.appendChild(s);
  });
}

// DataTables 3 core + Select 4 are both jQuery-free (standalone `window.DataTable`
// with `new DataTable(el, opts)`), so jQuery is no longer loaded. Plotly and
// noUiSlider are likewise jQuery-free.
async function ensure(plotlyUrl) {
  const steps = [
    [() => window.DataTable, "https://cdn.datatables.net/3.0.0/js/dataTables.min.js"],
    [
      () => window.DataTable && window.DataTable.select,
      "https://cdn.datatables.net/select/4.0.0/js/dataTables.select.min.js",
    ],
    [() => window.Plotly, plotlyUrl || PLOTLY_CDN_FALLBACK],
    [
      () => window.noUiSlider,
      "https://cdn.jsdelivr.net/npm/nouislider@15.7.1/dist/nouislider.min.js",
    ],
  ];
  for (const [test, src] of steps) {
    if (test()) continue;
    await loadScript(src);
  }
}

function buildTraces(rows, colors) {
  const byType = {};
  rows.forEach((r) => {
    const t = r.type;
    if (!byType[t]) byType[t] = { spanX: [], spanBase: [], spanLabel: [], ptX: [] };
    const st = +r.start || 0;
    const dur = +r.duration || 0;
    if (dur > 0) {
      byType[t].spanX.push(dur);
      byType[t].spanBase.push(st);
      byType[t].spanLabel.push(r._label || "");
    } else {
      byType[t].ptX.push(st);
    }
  });
  const traces = [];
  Object.keys(byType)
    .sort()
    .forEach((t) => {
      const c = colors[t] || "#888888";
      const g = byType[t];
      if (g.spanX.length) {
        traces.push({
          type: "bar",
          orientation: "h",
          x: g.spanX,
          base: g.spanBase,
          y: g.spanX.map(() => t),
          marker: { color: c },
          width: 0.6,
          text: g.spanLabel.map(escapeHtml),
          textposition: "inside",
          insidetextanchor: "middle",
          textfont: { size: 9 },
          hoverinfo: "text",
          hovertext: g.spanX.map(
            (d, i) =>
              `<b>${escapeHtml(t)}</b><br>start: ${g.spanBase[i].toFixed(2)}s` +
              `<br>duration: ${d.toFixed(2)}s` +
              (g.spanLabel[i] ? `<br>${escapeHtml(g.spanLabel[i])}` : "")
          ),
          showlegend: false,
        });
      }
      if (g.ptX.length) {
        traces.push({
          type: "scatter",
          mode: "markers",
          x: g.ptX,
          y: g.ptX.map(() => t),
          marker: { symbol: "line-ns", size: 12, color: c, line: { width: 2 } },
          hoverinfo: "text",
          hovertext: g.ptX.map(
            (s) => `<b>${escapeHtml(t)}</b><br>start: ${s.toFixed(2)}s`
          ),
          showlegend: false,
        });
      }
    });
  return traces;
}

// Type filter checkbox values are embedded in a DataTables column regex; escape
// every non-word char so an event type with regex metacharacters is matched
// literally.
const regexEscape = (v) => String(v).replace(/[^a-zA-Z0-9_]/g, (c) => `\\${c}`);

// Read a parquet file client-side with hyparquet (loaded on demand from a CDN
// as ES modules). hyparquet-compressors covers snappy, the default
// pandas/pyarrow codec, so the cached events parquet decodes directly.
async function loadParquet(url) {
  const [hp, comp] = await Promise.all([
    import("https://cdn.jsdelivr.net/npm/hyparquet/+esm"),
    import("https://cdn.jsdelivr.net/npm/hyparquet-compressors/+esm"),
  ]);
  const file = await hp.asyncBufferFromUrl({ url });
  const rows = await hp.parquetReadObjects({ file, compressors: comp.compressors });
  return buildPayload(rows);
}

// Alpine component factory for one events browser. `cfg` carries the
// per-participant timeline `manifest`, the initial `default` participant, and
// the `scoredType`/`neuralTypes` used to order the plot's y-axis. DOM elements
// are reached through Alpine `x-ref`s (`table`, `plot`, `slider`, `selall`), so
// no per-instance element ids are needed and instances never collide.
export function eventsBrowser(cfg = {}) {
  const CFG = cfg || {};
  const MANIFEST = CFG.manifest || {};
  const DEFAULT = CFG.default || "";
  const SCORED_TYPE = CFG.scoredType || null;
  const NEURAL_TYPES = CFG.neuralTypes || [];

  // raw widget handles outside Alpine proxies for DataTables identity checks
  let tableHost = null;
  let tableEl = null;
  let dataTable = null;
  let slider = null;

  return {
    // Reactive UI state (bound in the template).
    participant: DEFAULT,
    timeline: "",
    timelines: [],
    allTypes: [],
    types: {},
    colors: {},
    win: [0, 1],
    xr: [0, 1],
    windowLabel: "",
    loadingMsg: "",
    selCount: 0,
    totalCount: 0,
    payload: null,

    _searchFn: null,

    async init() {
      addCss("https://cdn.datatables.net/3.0.0/css/dataTables.dataTables.min.css");
      addCss("https://cdn.datatables.net/select/4.0.0/css/select.dataTables.min.css");
      addCss("https://cdn.jsdelivr.net/npm/nouislider@15.7.1/dist/nouislider.min.css");

      await ensure(cfg.plotlyUrl);
      this._registerFilter();

      const start = this.participant || DEFAULT;
      this._fillTimelines(start);
      const first = this.timelines.length ? String(this.timelines[0].i) : "";
      this.timeline = first;
      if (first !== "") this.load(start, first);
    },

    destroy() {
      const arr = window.DataTable && window.DataTable.ext && window.DataTable.ext.search;
      if (arr && this._searchFn) {
        const i = arr.indexOf(this._searchFn);
        if (i >= 0) arr.splice(i, 1);
      }
      if (dataTable) {
        dataTable.destroy();
        dataTable = null;
      }
      if (slider) {
        slider.destroy();
        slider = null;
      }
    },

    // --- control handlers -------------------------------------------------
    onParticipant() {
      this._fillTimelines(this.participant);
      const first = this.timelines.length ? String(this.timelines[0].i) : "";
      this.timeline = first;
      if (first !== "") this.load(this.participant, first);
    },

    onTimeline() {
      if (this.timeline !== "" && this.timeline != null) {
        this.load(this.participant, this.timeline);
      }
    },

    toggleSelectAll() {
      if (!dataTable) return;
      if (this.$refs.selall.checked) dataTable.rows({ search: "applied" }).select();
      else dataTable.rows({ search: "applied" }).deselect();
    },

    // Type checkboxes: OR within the group. All checked => remove the filter;
    // none checked => match nothing; otherwise an anchored alternation.
    applyTypeFilter() {
      if (!dataTable || !this.payload) return;
      const idx = this.payload.colmeta.findIndex((m) => m.name === "type");
      if (idx < 0) return;
      const values = this.allTypes;
      const checked = values.filter((v) => this.types[v]);
      const col = dataTable.column(idx);
      if (checked.length === values.length) {
        col.search("").draw();
      } else if (checked.length === 0) {
        col.search("(?!)", true, false).draw();
      } else {
        col.search(`^(${checked.map(regexEscape).join("|")})$`, true, false).draw();
      }
    },

    // --- data loading -----------------------------------------------------
    _fillTimelines(shortId) {
      this.timelines = (MANIFEST[shortId] || []).map((e) => ({
        i: e.i,
        label: e.label,
        url: e.url,
      }));
      return this.timelines;
    },

    async load(shortId, i) {
      this.loadingMsg = "loading\u2026";
      const entry = (MANIFEST[shortId] || []).find(
        (e) => String(e.i) === String(i)
      );
      const url = entry && entry.url;
      // Events are always read from the colocated parquet cache; every manifest
      // entry carries a .parquet url. A missing url is a manifest gap, not a
      // fetch failure -- report it as its own distinct cause.
      if (!url) {
        console.error(
          "No events parquet listed for participant/timeline",
          shortId,
          i,
          MANIFEST
        );
        this.loadingMsg = `${LOAD_ERR_PREFIX}: no data file listed for this timeline.`;
        return;
      }
      if (!isLocalAssetUrl(url)) {
        this.loadingMsg = `${LOAD_ERR_PREFIX}: invalid local data file URL.`;
        return;
      }
      let payload;
      try {
        payload = await loadParquet(url);
      } catch (e) {
        this.loadingMsg = await describeLoadFailure(e, url);
        return;
      }
      try {
        this.render(payload);
        this.loadingMsg = "";
      } catch (e) {
        console.error("Failed to render events", e);
        this.loadingMsg = "Could not display events.";
      }
    },

    // --- table + plot -----------------------------------------------------
    // Scoped global search filter: keep any event whose [start, start+duration]
    // span overlaps the slider window, not just those starting inside it (so a
    // long full-recording block doesn't vanish when the lower handle passes its
    // start). Registered once; `settings.table` (v3; was `nTable` in 1.x) scopes
    // it to this instance's table so it never affects other browsers.
    _registerFilter() {
      if (this._searchFn) return;
      const self = this;
      this._searchFn = (settings, _searchData, rowIdx) => {
        if (settings.table !== tableEl) return true;
        if (!self.payload) return true;
        const row = self.payload.rows[rowIdx];
        if (!row) return true;
        const st = +row.start || 0;
        const dur = +row.duration || 0;
        const en = st + (dur > 0 ? dur : 0);
        return en >= self.win[0] && st <= self.win[1];
      };
      window.DataTable.ext.search.push(this._searchFn);
    },

    render(p) {
      this.payload = p;
      this.win =
        p.initWindow && p.initWindow.length === 2
          ? p.initWindow.slice()
          : p.xr.slice();
      this.xr = p.xr.slice();

      // Type-filter state; the checkboxes are rendered reactively via `x-for`
      // over `allTypes`, all checked initially.
      this.colors = p.colors || {};
      this.allTypes = (p.allTypes || []).slice();
      const types = {};
      this.allTypes.forEach((t) => {
        types[t] = true;
      });
      this.types = types;

      // capture the host before DataTables moves the original Alpine ref
      tableHost ||= this.$refs.table.parentElement;
      if (dataTable) dataTable.destroy();
      dataTable = null;
      tableEl = document.createElement("table");
      tableEl.className = "display compact";
      tableEl.style.width = "100%";
      tableHost.replaceChildren(tableEl);
      const thead = document.createElement("thead");
      const tr = document.createElement("tr");
      p.colmeta.forEach((m) => {
        const th = document.createElement("th");
        th.textContent = m.title;
        tr.append(th);
      });
      thead.append(tr);
      tableEl.append(thead);

      const columns = p.colmeta.map(({ name, numeric }) => ({
        data: (row) => row[name],
        render: (d, type) => {
          if (type === "sort" || type === "type") {
            if (numeric) return d == null ? null : +d;
            return d == null ? "" : d;
          }
          if (d == null) return "";
          if (numeric) return (+d).toFixed(3);
          const text = String(d);
          if (type !== "display") return text;
          const chars = Array.from(text);
          if (chars.length <= MAX_CELL_CHARS) return escapeHtml(text);
          const head = escapeHtml(chars.slice(0, MAX_CELL_CHARS).join(""));
          return `<span title="${escapeHtml(text)}">${head}\u2026</span>`;
        },
      }));

      dataTable = new window.DataTable(tableEl, {
        data: p.rows,
        columns,
        pageLength: 10,
        order: [],
        deferRender: true,
        autoWidth: false,
        select: { style: "multi+shift" },
      });

      this._buildSlider(p);

      dataTable.on("select deselect", () => {
        this._refreshPlot();
        this._syncSelect();
      });
      dataTable.on("draw", () => {
        this._refreshPlot();
        this._syncSelect();
      });

      dataTable.draw();
      this._syncSelect();
    },

    _buildSlider(p) {
      const el = this.$refs.slider;
      if (el.noUiSlider) el.noUiSlider.destroy();
      const lo = p.xr[0];
      const hi = p.xr[1];
      window.noUiSlider.create(el, {
        start: this.win.slice(),
        connect: true,
        range: { min: lo, max: hi },
        step: Math.max((hi - lo) / 1000, 0.001),
        tooltips: false,
      });
      slider = el.noUiSlider;
      this._updateWindowLabel(lo, hi);
      el.noUiSlider.on("update", (values) => {
        this.win = [parseFloat(values[0]), parseFloat(values[1])];
        this._updateWindowLabel(lo, hi);
        if (dataTable) dataTable.draw(); // re-apply window filter -> refreshPlot via draw
      });
    },

    _updateWindowLabel(lo, hi) {
      const fmt = (v) => `${(+v).toFixed(1)}s`;
      this.windowLabel =
        `Window: ${fmt(this.win[0])} \u2013 ${fmt(this.win[1])}` +
        `  (timeline ${fmt(lo)} \u2013 ${fmt(hi)})`;
    },

    // Plot = selected rows if any, else everything currently passing the table
    // filters (slider window + type checkboxes + search).
    _refreshPlot() {
      if (!dataTable || !this.payload) return;
      const sel = dataTable.rows({ selected: true, search: "applied" }).data().toArray();
      const base = dataTable.rows({ search: "applied" }).data().toArray();
      this._plotRows(sel.length ? sel : base);
    },

    _plotRows(rows) {
      const cfg2 = { displayModeBar: false, responsive: true };
      window.Plotly.react(
        this.$refs.plot,
        buildTraces(rows, this.payload.colors),
        this._layoutFor(this.payload),
        cfg2
      );
    },

    _syncSelect() {
      if (!dataTable) return;
      this.totalCount = dataTable.rows({ search: "applied" }).count();
      this.selCount = dataTable.rows({ search: "applied", selected: true }).count();
    },

    // Y-axis category order. Plotly places categoryarray[0] at the bottom, so the
    // visual top row is the LAST array entry. Desired top-to-bottom order: the
    // neural-recording event(s) first, then the scored stimulus event, then the
    // remaining types alphabetically. With neither present this falls back to
    // plain reversed-alphabetical.
    _categoryOrder(p) {
      const all = p.allTypes.slice(); // sorted ascending
      const pinned = []; // visual top-to-bottom
      NEURAL_TYPES.forEach((t) => {
        if (all.indexOf(t) !== -1 && pinned.indexOf(t) === -1) pinned.push(t);
      });
      if (
        SCORED_TYPE &&
        all.indexOf(SCORED_TYPE) !== -1 &&
        pinned.indexOf(SCORED_TYPE) === -1
      ) {
        pinned.push(SCORED_TYPE);
      }
      const others = all.filter((t) => pinned.indexOf(t) === -1);
      return pinned.concat(others).reverse();
    },

    _layoutFor(p) {
      return {
        xaxis: {
          title: "Time (s)",
          range: this.win.slice(),
          showgrid: true,
          gridcolor: "#eee",
        },
        yaxis: {
          categoryorder: "array",
          categoryarray: this._categoryOrder(p),
          tickmode: "array",
          tickvals: p.allTypes,
          ticktext: p.allTypes.map(escapeHtml),
          showgrid: false,
        },
        barmode: "overlay",
        height: Math.max(250, p.allTypes.length * 50 + 100),
        margin: { l: 110, r: 30, t: 20, b: 50 },
        plot_bgcolor: "white",
      };
    },
  };
}
