// Alpine component factory for the index landing page: the device x task matrix,
// its per-cell verdict tally, the legend + tier filters, the study preview
// modal, and the collapsible all-reports list. Registered with Alpine via
// `Alpine.data()` in the index entry module, so `x-data="indexApp(...)"`
// resolves without a global.
//
// A study validated at several tiers ships as one entry carrying all of them
// (`{study, default_tier, reports: [{tier, report, verdict, primary, ...}]}`),
// so it is counted and tallied once -- at the tier `resolveReport` picks -- and
// its modal card toggles between the tiers instead of repeating the study.
//
// The page ships its data as JSON only (index.py bakes no rendered matrix rows):
// `cells` (per (device, task) study payloads), `meta` (ordered device/task
// scaffold, tiers, legend, title/timestamp, poll interval),
// and `severity` (verdict worst-first ordering). `load()` starts a polling loop
// that re-fetches the same shape from `index.manifest.json` so an open tab picks
// up new reports without a manual reload; reactive assignment re-renders
// everything.

import { isLocalAssetUrl } from "./dom_utils.js";

// --- overview time-course chart -------------------------------------------
// One line per study (its across-participant decoding curve), drawn as an SVG
// string. Alpine's `x-for` cannot template inside <svg>, so the modal binds this
// markup with `x-html`; every label is escaped here. Kept in this module rather
// than its own file: frozen report presentations ship a fixed module set.

const PALETTE = [
  "#4269d0",
  "#efb118",
  "#ff725c",
  "#6cc5b0",
  "#3ca951",
  "#ff8ab7",
  "#a463f2",
  "#97bbf5",
  "#9c6b4e",
  "#9498a0",
];

const lineColor = (i) => PALETTE[i % PALETTE.length];

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escape = (s) => String(s).replace(/[&<>"']/g, (c) => ESCAPES[c]);

const WIDTH = 480;
const HEIGHT = 300;
const MARGIN = { left: 56, right: 14, top: 12, bottom: 42 };

// Round, evenly spaced ticks covering [lo, hi].
function niceTicks(lo, hi, count = 5) {
  const raw = (hi - lo) / (count - 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
    ticks.push(Number(t.toFixed(10)));
  }
  return ticks;
}

const fmt = (v) => String(Number(v.toPrecision(3)));
const finite = (v) => typeof v === "number" && Number.isFinite(v);
const BALANCED_ACCURACY = "Balanced accuracy";
const hasChance = ({ chance }) => finite(chance) && chance > 0 && chance < 1;

function balancedAccuracyDetails(line) {
  const details = [];
  if (hasChance(line)) details.push(`chance ${fmt(line.chance)}`);
  const counts = line.class_counts;
  if (counts?.length) {
    details.push(`${counts.join(" / ")} classes${counts.length > 1 ? " across participants" : ""}`);
  }
  return details.length ? ` (${details.join(", ")})` : "";
}

function extent(values, extra) {
  let lo = extra ?? Infinity;
  let hi = extra ?? -Infinity;
  for (const value of values) {
    if (value < lo) lo = value;
    if (value > hi) hi = value;
  }
  if (lo === hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  return [lo, hi];
}

// `lines`: [{label, color, times, values, chance}]; returns "" with nothing to draw.
function timeCourseSvg(lines, metric = "Score") {
  const times = [];
  const values = [];
  const plotted = lines.filter((line) => {
    const before = values.length;
    line.times.forEach((t, i) => {
      if (finite(t) && finite(line.values[i])) {
        times.push(t);
        values.push(line.values[i]);
      }
    });
    return values.length > before;
  });
  if (!plotted.length) return "";
  const isAccuracy = metric === BALANCED_ACCURACY;
  const chance = plotted[0].chance;
  const sharedChance = finite(chance) && (!isAccuracy || hasChance(plotted[0])) && plotted.every(
    (line) => finite(line.chance) && Math.abs(line.chance - chance) < 1e-12
  );
  const [x0, x1] = extent(times);
  let [y0, y1] = extent(values, sharedChance ? chance : undefined);
  const pad = (y1 - y0) * 0.05;
  y0 -= pad;
  y1 += pad;
  const plotW = WIDTH - MARGIN.left - MARGIN.right;
  const plotH = HEIGHT - MARGIN.top - MARGIN.bottom;
  const sx = (t) => MARGIN.left + ((t - x0) / (x1 - x0)) * plotW;
  const sy = (v) => MARGIN.top + plotH - ((v - y0) / (y1 - y0)) * plotH;
  const bottom = MARGIN.top + plotH;

  const parts = [];
  for (const t of niceTicks(x0, x1)) {
    parts.push(
      `<line class="tc-grid" x1="${sx(t)}" x2="${sx(t)}" y1="${MARGIN.top}" y2="${bottom}"/>`,
      `<text class="tc-tick" x="${sx(t)}" y="${bottom + 14}" text-anchor="middle">${fmt(t)}</text>`,
    );
  }
  for (const v of niceTicks(y0, y1)) {
    parts.push(
      `<line class="tc-grid" x1="${MARGIN.left}" x2="${MARGIN.left + plotW}" y1="${sy(v)}" y2="${sy(v)}"/>`,
      `<text class="tc-tick" x="${MARGIN.left - 6}" y="${sy(v) + 3}" text-anchor="end">${fmt(v)}</text>`,
    );
  }
  if (sharedChance) {
    parts.push(
      `<line class="tc-chance" x1="${MARGIN.left}" x2="${MARGIN.left + plotW}" y1="${sy(chance)}" y2="${sy(chance)}" aria-label="Chance ${fmt(chance)}"/>`,
    );
  }
  for (const line of plotted) {
    const details = isAccuracy ? balancedAccuracyDetails(line) : "";
    let d = "";
    let pen = "M";
    let peak = null;
    line.times.forEach((t, i) => {
      const v = line.values[i];
      if (!finite(t) || !finite(v)) {
        pen = "M";
        return;
      }
      const x = sx(t).toFixed(1);
      const y = sy(v).toFixed(1);
      d += `${pen}${x},${y}`;
      pen = "L";
      if (!peak || v > peak.v) peak = { t, v };
    });
    const tip = `${line.label}: peak ${metric} ${fmt(peak.v)} at ${fmt(peak.t)} s${details}`;
    parts.push(
      `<path class="tc-line" d="${d}" stroke="${line.color}" tabindex="0" role="img" aria-label="${escape(tip)}" data-tooltip="curve" data-tooltip-study="${escape(line.study || line.label)}" data-tooltip-score="${escape(`Peak ${metric}: ${fmt(peak.v)}`)}" data-tooltip-time="Peak time: ${fmt(peak.t)} s"/>`,
    );
  }
  parts.push(
    `<line class="tc-axis" x1="${MARGIN.left}" x2="${MARGIN.left + plotW}" y1="${bottom}" y2="${bottom}"/>`,
    `<line class="tc-axis" x1="${MARGIN.left}" x2="${MARGIN.left}" y1="${MARGIN.top}" y2="${bottom}"/>`,
    `<text class="tc-label" x="${MARGIN.left + plotW / 2}" y="${HEIGHT - 6}" text-anchor="middle">Time (s)</text>`,
    `<text class="tc-label" transform="translate(14 ${MARGIN.top + plotH / 2}) rotate(-90)" text-anchor="middle">${escape(metric)}</text>`,
  );
  return `<svg class="time-course" viewBox="0 0 ${WIDTH} ${HEIGHT}" role="img" aria-label="${escape(`Decoding ${metric} over time, one line per study`)}">${parts.join("")}</svg>`;
}

const DEFAULT_POLL_MS = 5000;
const MAX_BACKOFF_MS = 60000;
const FETCH_TIMEOUT_MS = 10000;

// Cells are keyed by (device, task). NUL joins the two so no device/task string
// containing the separator could collide (a plain "-" or ":" could).
const cellKey = (device, task) => `${device}\u0000${task}`;

// Index the cell payloads by (device, task) for O(1) `cellFor` lookups. The
// matrix calls `cellFor` many times per cell (countFor/isDimmed/tallyFor/
// tallyTitle), so a linear `.find()` over all cells is O(devices*tasks) per call
// and O((devices*tasks)^2) per render -- sluggish for a large matrix. Rebuilt
// whenever `cells` is reassigned (initial + each poll update); reassigning the
// `_cellIndex` reference is what drives Alpine to re-render the dependent cells.
function buildCellIndex(cells) {
  const index = new Map();
  for (const c of cells) index.set(cellKey(c.device, c.task), c);
  return index;
}

// Every manifest URL is relative to the collection directory. Decode each
// segment once, then re-encode path data; never resolve record-supplied dots.
function collectionPath(value) {
  if (!isLocalAssetUrl(value)) return null;
  try {
    const parts = value.split("/").map(decodeURIComponent);
    if (parts.some((part) => !part || part === "." || part === "..")) return null;
    const url = parts.map((part) => encodeURIComponent(part)
      .replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`)
      .replaceAll("%3D", "=")).join("/");
    return { url, parts, name: parts.at(-1) };
  } catch {
    return null;
  }
}

function reportUrl(value) {
  const path = collectionPath(value);
  if (!path || !path.name.endsWith(".html") || ["index.html", "_study_explorer.html"].includes(path.name) ||
      [".cache", "_cache", "_overview", "_static"].includes(path.parts[0])) return null;
  return path.url;
}

function previewAsset(value, overview, sandboxedPreviews) {
  const path = collectionPath(value);
  if (!path) return null;
  if (overview) {
    if (path.parts.length !== 2 || path.parts[0] !== "_overview" ||
        !/^[0-9a-f]{16}\.(html|svg)$/.test(path.name)) return null;
  } else if (["_overview", "_static"].includes(path.parts[0]) ||
      !(path.name.endsWith(".svg") || (path.parts.length > 1 &&
        ["decoding.html", "grand_average.html"].includes(path.name)))) return null;
  const kind = path.name.endsWith(".html") ? "html" : "image";
  return kind === "html" && !sandboxedPreviews ? null : { url: path.url, kind };
}

async function fetchPublished(url, signal, headers) {
  const path = collectionPath(url);
  if (!path || path.url !== url) throw new Error("Invalid published asset URL");
  const response = await fetch(url, {
    cache: "no-store",
    credentials: "same-origin",
    mode: "same-origin",
    redirect: "error",
    signal,
    headers,
  });
  if (response.redirected || (!response.ok && !(headers && response.status === 304))) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response;
}

function normalizeManifest(data, sandboxedPreviews, initial = false) {
  const object = (item) => item && typeof item === "object" && !Array.isArray(item);
  if (!object(data) || !Array.isArray(data.cells) || !object(data.meta) ||
      ["devices", "tasks", "tiers", "tier_order", "legend"].some(
        (key) => key in data.meta && !Array.isArray(data.meta[key]),
      )) throw new Error("Invalid published report index");
  const cells = data.cells.map((cell) => {
    if (!object(cell) || typeof cell.device !== "string" || typeof cell.task !== "string" || !Array.isArray(cell.studies)) {
      throw new Error("Invalid published report cell");
    }
    const studies = cell.studies.flatMap((study) => {
      if (!object(study) || typeof study.study !== "string" || (!Array.isArray(study.reports) && !(initial && study.report))) {
        throw new Error("Invalid published study reports");
      }
      const reports = (study.reports || [study]).flatMap((report) => {
        const url = reportUrl(report?.report);
        if (!url) {
          if (initial) return [];
          throw new Error("Invalid published report URL");
        }
        const primary = previewAsset(report.primary, false, sandboxedPreviews);
        return [{ ...report, report: url, primary: primary?.url ?? null, primary_kind: primary?.kind ?? null }];
      });
      if (!reports.length) return [];
      return [{
        ...study,
        device: cell.device,
        task: cell.task,
        key: JSON.stringify([study.study, cell.device, cell.task, study.task_name ?? null, study.projection ?? null]),
        reports,
      }];
    });
    const spatial = Object.fromEntries(Object.entries(cell.spatial || {}).flatMap(([tier, figure]) => {
      const asset = previewAsset(figure?.url, true, sandboxedPreviews);
      return asset ? [[tier, { ...figure, ...asset }]] : [];
    }));
    return { ...cell, studies, spatial };
  });
  return { ...data, cells };
}

export function studyPreviewApp(sandboxedPreviews = false) {
  return indexApp([], {}, {}, true, false, sandboxedPreviews);
}

export function indexApp(cells, meta, severity, studyMode = false, hasStudies = false, sandboxedPreviews = false) {
  // Stale shells may load a newly deployed JS bundle without sandbox attributes.
  // Those shells get image previews only, until the HTML is rebuilt.
  let initial;
  try {
    initial = normalizeManifest({ cells: cells ?? [], meta: meta ?? {}, severity }, sandboxedPreviews, true);
  } catch {
    initial = { cells: [], meta: {}, severity: {} };
  }
  return {
    get studyMode() { return studyMode || this._studyModal || this.studyFilter !== null; },
    _studyModal: false,
    pageView: hasStudies && new URLSearchParams(globalThis.location?.search || "").get("view") === "studies" ? "studies" : "reports",
    studyReportFilter: "all",
    selectedStudy: null,
    studyFilter: new URLSearchParams(globalThis.location?.search || "").get("study"),
    previewLoaded: false,
    previewLoading: false,
    previewError: "",
    previewCells: [],
    cardPreviews: {},
    chartTooltip: { study: "", score: "", time: "" },
    _tooltipTarget: null,
    _tooltipPoint: null,
    _tooltipWindow: null,
    _tooltipFrame: null,
    _tooltipFocus: false,
    _cardObserver: null,
    _observedCards: new Map(),
    _visibleCardKeys: new Set(),
    _destroyed: false,
    _previewController: null,
    _onPopstate: null,
    cells: initial.cells,
    _cellIndex: buildCellIndex(initial.cells),
    meta: initial.meta,
    severity: initial.severity || {},
    activeVerdict: null,
    activeTier: "",
    // Modal state: which cell is open + the verdict filter active when opened.
    modalOpen: false,
    backdropPress: false,
    // Modal tab: "overview" (cell-level plots) or "studies" (per-study cards).
    modalTab: "overview",
    selectedMetric: null,
    modalCellKey: null,
    modalVerdictFilter: null,
    // Per-card tier selection in the open modal, as `study -> report path`
    // (the path, not the tier, so an untiered or repeated tier still keys
    // uniquely). Cleared whenever the modal opens.
    cardReport: {},

    // --- polling internals (plain fields, not reactive state) ---
    _pollTimer: null,
    _pollController: null,
    _pollLastModified: null,
    _pollEtag: null,
    _pollFailures: 0,
    _onVisibility: null,

    get devices() {
      return this.meta.devices || [];
    },
    get tasks() {
      return this.meta.tasks || [];
    },
    get tiers() {
      return this.meta.tiers || [];
    },
    get tierDescriptions() {
      return this.meta.tier_descriptions || {};
    },
    // Best-first tier ranking, shipped in `meta` so the ordering lives in one
    // place (index.py's _TIER_RANK) rather than being hard-coded here too.
    get tierOrder() {
      return this.meta.tier_order || [];
    },
    // Variant tier -> the tier it narrows under (index.py's _TIER_FAMILY).
    get tierFamilies() {
      return this.meta.tier_families || {};
    },
    get legend() {
      return this.meta.legend || [];
    },
    get title() {
      if (this.studyFilter !== null) return this.pageView === "studies"
        ? this.studyFilter || "Unknown study" : `Reports for ${this.studyFilter || "unknown study"}`;
      return this.pageView === "studies" ? "Study Explorer" : this.meta.title || "NeuralReport Index";
    },
    setPageView(view) {
      this.close();
      this.pageView = hasStudies && view === "studies" ? "studies" : "reports";
      const url = new URL(globalThis.location.href);
      if (this.pageView === "studies") url.searchParams.set("view", "studies");
      else url.searchParams.delete("view");
      globalThis.history.replaceState(globalThis.history.state, "", url);
    },
    tabKeydown(event) {
      const key = event.key;
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(key)) return;
      const tabs = Array.from(event.currentTarget.querySelectorAll(":scope > [role=tab]:not([disabled]):not([hidden])"));
      const index = tabs.indexOf(event.target.closest("[role=tab]"));
      if (index === -1) return;
      event.preventDefault();
      const next = key === "Home" ? 0 : key === "End" ? tabs.length - 1
        : (index + (key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      tabs[next].click();
      tabs[next].focus();
    },
    get fullListUrl() {
      const url = new URL(globalThis.location.href);
      url.searchParams.delete("study");
      return url.href;
    },
    get generated() {
      return this.meta.generated || "";
    },
    get hasCells() {
      return this.cells.length > 0;
    },

    tierLabel(tier) {
      return String(tier || "")
        .replace(/[_-]+/g, " ")
        .replace(/\b\w/g, (c) => c.toUpperCase());
    },

    // --- tiers ---------------------------------------------------------------
    // Canonical lookup form, mirroring index.py's `_tier_key`: the runner
    // records the spelling the caller passed, so "LIGHT" and "light" can both
    // appear and must rank and filter as one tier.
    tierKey(tier) {
      return String(tier || "")
        .trim()
        .toLowerCase();
    },
    // The header-switch category a tier belongs to: itself, unless it is a
    // variant like "controls", which narrows under "light".
    tierFamily(tier) {
      const key = this.tierKey(tier);
      return this.tierFamilies[key] || key;
    },
    tierRank(tier) {
      const key = this.tierKey(tier);
      if (!key) return this.tierOrder.length + 1; // untiered sorts last
      const i = this.tierOrder.indexOf(key);
      return i === -1 ? this.tierOrder.length : i;
    },
    // A study's tier reports. An index.html written before studies carried
    // per-tier reports bakes each report in as the study itself, and generating
    // a single report rewrites the shared `_static` bundle without rebuilding
    // the index -- so this client must read that older payload too, or every
    // cell silently counts zero until someone rebuilds.
    _reportsOf(study) {
      if (!study) return [];
      if (study.reports) return study.reports;
      return study.report ? [study] : [];
    },
    // A study's tier reports, best tier first. Unknown tiers share one rank, so
    // they fall back to tier name before report path -- matching the known ->
    // alphabetic unknown -> untiered order `_tier_sort_key` produces server-side.
    sortedReports(study) {
      return [...this._reportsOf(study)].sort((a, b) => {
        const diff = this.tierRank(a.tier) - this.tierRank(b.tier);
        if (diff) return diff;
        const ka = this.tierKey(a.tier);
        const kb = this.tierKey(b.tier);
        if (ka !== kb) return ka < kb ? -1 : 1;
        return a.report < b.report ? -1 : a.report > b.report ? 1 : 0;
      });
    },
    // The report a study would be represented by with the header switch on
    // `tier` ("" = Any). The switch offers families, so "light" also matches a
    // variant like "controls" -- and since `reports` is best-first, a study
    // with both resolves to the light one. A study with nothing in the family
    // drops out, as it did when each tier was its own entry. On "Any", the
    // study shows at its best tier.
    reportAtTier(study, tier) {
      const reports = this.sortedReports(study);
      if (!reports.length) return null;
      if (tier) {
        return reports.find((r) => this.tierFamily(r.tier) === tier) || null;
      }
      return reports.find((r) => r.tier === study.default_tier) || reports[0];
    },
    // The single report a study is represented by right now, in the matrix and
    // the "All reports" list.
    resolveReport(study) {
      return this.reportAtTier(study, this.activeTier);
    },
    // True when a study's *scored* tiers do not all agree on the verdict -- the
    // card's tier toggle then marks each segment with its own verdict pip, so
    // the disagreement is visible without clicking through. An unscored tier is
    // not a disagreement, so its null verdict is left out of the comparison.
    tiersDisagree(study) {
      const verdicts = this._reportsOf(study)
        .map((r) => r.verdict)
        .filter(Boolean);
      return new Set(verdicts).size > 1;
    },

    // --- matrix cells --------------------------------------------------------
    cellFor(device, task) {
      return this._cellIndex.get(cellKey(device, task));
    },
    // Studies in a cell passing the active verdict (legend) + tier filters,
    // each paired with the tier report it resolved to. One entry per study, so
    // a multi-tier study counts once.
    matchingStudies(cell) {
      const av = this.activeVerdict;
      if (!cell) return [];
      const out = [];
      for (const study of cell.studies || []) {
        const report = this.resolveReport(study);
        if (!report || (av && report.verdict !== av)) continue;
        out.push({ study, report });
      }
      return out;
    },
    countFor(device, task) {
      return this.matchingStudies(this.cellFor(device, task)).length;
    },
    // Empty cells (no reports at all) show an em-dash, not a dimmed button; a
    // populated cell dims only when the filters exclude all of its studies.
    isDimmed(device, task) {
      const cell = this.cellFor(device, task);
      return !!cell && this.matchingStudies(cell).length === 0;
    },
    // Order a {verdict: count} map worst-first, data-driven from `severity`.
    _orderTally(counts, labels) {
      const severity = this.severity;
      return Object.keys(counts)
        .sort((a, b) => {
          const sa = severity[a] || 0;
          const sb = severity[b] || 0;
          if (sa !== sb) return sb - sa;
          return a < b ? -1 : a > b ? 1 : 0;
        })
        .map((v) => ({ verdict: v, count: counts[v], label: labels[v] }));
    },
    // Worst-first per-verdict tally for a cell's currently-matching studies,
    // one mark per study (at its resolved tier).
    tallyFor(device, task) {
      const counts = {};
      const labels = {};
      for (const { report } of this.matchingStudies(this.cellFor(device, task))) {
        if (!report.verdict) continue;
        counts[report.verdict] = (counts[report.verdict] || 0) + 1;
        if (!labels[report.verdict]) {
          labels[report.verdict] = report.verdict_label || report.verdict;
        }
      }
      return this._orderTally(counts, labels);
    },
    // The widest tally a cell can ever show: every verdict it carries at any
    // header tier position, each at its largest count. Rendered as a hidden
    // placeholder behind the live tally so moving the tier switch (or the
    // legend filter) never reflows the cell, and so never resizes its row.
    // Independent of `activeTier`/`activeVerdict` -- that is the whole point.
    fullTallyFor(device, task) {
      const cell = this.cellFor(device, task);
      if (!cell) return [];
      const max = {};
      const labels = {};
      for (const tier of ["", ...this.tiers]) {
        const counts = {};
        for (const study of cell.studies || []) {
          const report = this.reportAtTier(study, tier);
          if (!report || !report.verdict) continue;
          counts[report.verdict] = (counts[report.verdict] || 0) + 1;
          if (!labels[report.verdict]) {
            labels[report.verdict] = report.verdict_label || report.verdict;
          }
        }
        for (const verdict of Object.keys(counts)) {
          max[verdict] = Math.max(max[verdict] || 0, counts[verdict]);
        }
      }
      return this._orderTally(max, labels);
    },
    tallyTitle(device, task) {
      return this.tallyFor(device, task)
        .map((seg) => `${seg.label}: ${seg.count}`)
        .join(", ");
    },

    // --- all-reports collapsible list (derived from the cells) ---------------
    // One row per (study, task): the study name links to its resolved tier, and
    // a multi-tier study lists every tier as a chip linking to that tier's own
    // report HTML. The header tier switch narrows this list the same way it
    // narrows the matrix -- a study with no report at that tier drops out.
    get reportGroups() {
      const byDevice = {};
      for (const c of this.cells) {
        for (const s of c.studies) {
          if (this.studyFilter !== null && s.study !== this.studyFilter) continue;
          const resolved = this.resolveReport(s);
          if (!resolved) continue;
          (byDevice[c.device] = byDevice[c.device] || []).push({
            // Spread first so the resolved report's fields stay readable at the
            // top level: an index.html written before this change binds them
            // there (`item.report`, `item.verdict`) and loads this module by
            // URL, so its links would otherwise resolve to undefined.
            ...resolved,
            key: JSON.stringify([c.task, s.key]),
            study: s.study,
            task_name: s.task_name || null,
            projection: s.projection || null,
            task: c.task,
            resolved,
            reports: this.sortedReports(s),
          });
        }
      }
      const groups = [];
      for (const device of this.devices) {
        const items = byDevice[device];
        if (!items || !items.length) continue;
        items.sort((a, b) => {
          if (a.task !== b.task) return a.task < b.task ? -1 : 1;
          return a.study < b.study ? -1 : a.study > b.study ? 1 : 0;
        });
        groups.push({ device, items });
      }
      return groups;
    },

    // --- filters -------------------------------------------------------------
    clearStudyFilter() {
      const url = new URL(globalThis.location.href);
      url.searchParams.delete("study");
      globalThis.history.replaceState(globalThis.history.state, "", url);
      this.close();
      this.selectedStudy = null;
      this.close();
      this.studyFilter = null;
    },
    toggleVerdict(verdict) {
      this.activeVerdict = this.activeVerdict === verdict ? null : verdict;
    },
    setTier(tier) {
      this.hideChartTooltip();
      this.activeTier = tier || "";
      // The header switch is authoritative: drop any per-card override so an
      // open modal follows it.
      this.cardReport = {};
      if (this.studyMode) return this.syncStudyPreviews();
    },

    // --- modal ---------------------------------------------------------------
    showChartTooltip(event) {
      const target = event.target.closest?.("[data-tooltip]");
      if (this._destroyed || !this.modalOpen || this.modalTab !== "overview" ||
          !target || !event.currentTarget.contains(target)) return this.hideChartTooltip();
      const { tooltipStudy: study, tooltipScore: score, tooltipTime: time } = target.dataset;
      if (!study || !score || !time) return this.hideChartTooltip();
      const tip = this.$refs.chartTooltip;
      if (!this.chartTooltip.study) tip.style.visibility = "hidden";
      if (this.chartTooltip.study !== study || this.chartTooltip.score !== score || this.chartTooltip.time !== time) {
        this.chartTooltip = { study, score, time };
      }
      this._tooltipTarget = target;
      this._tooltipFocus = event.type === "focusin";
      if (finite(event.clientX) && finite(event.clientY)) {
        this._tooltipPoint = { x: event.clientX, y: event.clientY };
      } else {
        const box = target.getBoundingClientRect();
        this._tooltipPoint = { x: box.left + box.width / 2, y: box.top + box.height / 2 };
      }
      const win = event.currentTarget.ownerDocument.defaultView;
      this._tooltipWindow = win;
      if (this._tooltipFrame !== null) return;
      const frame = win.requestAnimationFrame(() => {
        if (this._tooltipFrame !== frame) return;
        this._tooltipFrame = null;
        if (!this._tooltipTarget?.isConnected || !this.modalOpen || this.modalTab !== "overview") {
          return this.hideChartTooltip();
        }
        const viewport = win.visualViewport;
        const left = viewport?.offsetLeft || 0;
        const top = viewport?.offsetTop || 0;
        const width = viewport?.width || win.innerWidth;
        const height = viewport?.height || win.innerHeight;
        tip.style.maxWidth = `${Math.max(0, width - 16)}px`;
        tip.style.maxHeight = `${Math.max(0, height - 16)}px`;
        const box = tip.getBoundingClientRect();
        const point = this._tooltipPoint;
        const x = point.x + 12 + box.width > left + width - 8 ? point.x - box.width - 12 : point.x + 12;
        const y = point.y + 12 + box.height > top + height - 8 ? point.y - box.height - 12 : point.y + 12;
        tip.style.left = `${Math.max(left + 8, Math.min(x, left + width - box.width - 8))}px`;
        tip.style.top = `${Math.max(top + 8, Math.min(y, top + height - box.height - 8))}px`;
        tip.style.visibility = "visible";
      });
      this._tooltipFrame = frame;
    },
    hideChartTooltip(event) {
      if (event?.type === "pointerleave" && this._tooltipFocus) return;
      const tip = this.$refs?.chartTooltip;
      if (tip) tip.style.visibility = "hidden";
      if (this._tooltipFrame !== null) this._tooltipWindow.cancelAnimationFrame(this._tooltipFrame);
      this._tooltipFrame = null;
      this._tooltipTarget = null;
      this._tooltipPoint = null;
      this._tooltipWindow = null;
      this._tooltipFocus = false;
      if (this.chartTooltip.study) this.chartTooltip = { study: "", score: "", time: "" };
    },
    filterStudyPlot(panel) {
      const mode = this.studyReportFilter;
      // The manifest has already been normalized: each retained study has at
      // least one published report. Ignore report-view tier/verdict filters.
      const reported = new Set();
      for (const cell of this.cells) {
        for (const study of cell.studies) reported.add(study.study);
      }
      for (const point of panel.querySelectorAll(".study-point[data-name]")) {
        const hasReport = reported.has(point.dataset.name);
        // Do not overwrite the explorer's own `hidden` state (event/device/package filters).
        point.toggleAttribute("data-report-filtered", mode === "with" && !hasReport || mode === "without" && hasReport);
      }
    },
    get previewStudy() {
      if (!studyMode && this.pageView === "reports" && this.studyFilter !== null) return this.studyFilter;
      return this.selectedStudy;
    },
    get hasStudyReports() {
      const name = this.previewStudy;
      return !!name && this.cells.some((cell) => (cell.studies || []).some((study) =>
        study.study === name && this._reportsOf(study).some((report) =>
          typeof report?.report === "string" && report.report.length > 0,
        ),
      ));
    },
    get studyListUrl() {
      return `index.html?study=${encodeURIComponent(this.selectedStudy || "")}`;
    },
    selectStudy(study) {
      const selected = typeof study === "string" && study ? study : null;
      if (selected === this.selectedStudy) return;
      this.close();
      this.selectedStudy = selected;
      if (studyMode) {
        this.cells = [];
        this._cellIndex = buildCellIndex(this.cells);
      }
      this.previewCells = [];
      this.previewLoaded = false;
      this.previewError = "";
    },
    async openStudy() {
      const study = this.previewStudy;
      if (this._destroyed || !study) return;
      this.selectStudy(study);
      this._studyModal = true;
      this.modalTab = "studies";
      this.modalOpen = true;
      await this.refreshStudy();
    },
    async refreshStudy() {
      if (this._destroyed || !this.selectedStudy) return;
      this._previewController?.abort();
      const controller = new AbortController();
      this._previewController = controller;
      this.previewLoading = true;
      this.previewError = "";
      const timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
      try {
        const response = await fetchPublished("index.manifest.json", controller.signal);
        const data = normalizeManifest(await response.json(), sandboxedPreviews);
        if (this._previewController !== controller) return;
        this.previewCells = data.cells;
        if (studyMode) {
          this.cells = data.cells;
          this._cellIndex = buildCellIndex(this.cells);
          this.meta = data.meta;
          this.severity = data.severity || {};
        }
        this.previewLoaded = true;
      } catch {
        if (this._previewController !== controller) return;
        this.previewError = "Could not load published reports. " +
          (this.previewLoaded ? "Showing the last successfully loaded previews. " : "") +
          "Retry to refresh.";
      } finally {
        clearTimeout(timeout);
        if (this._previewController === controller) {
          this._previewController = null;
          this.previewLoading = false;
        }
      }
      if (this.modalOpen && this.previewLoaded) await this.syncStudyPreviews();
    },
    observeCard(element, key, enabled = true) {
      if (!this.studyMode || this._destroyed || !this.modalOpen || !enabled || !element.isConnected) return;
      if (this._observedCards.get(element) === key) return;
      if (!this._cardObserver) {
        const observer = new IntersectionObserver((entries) => {
          if (this._cardObserver !== observer || this._destroyed || !this.modalOpen) return;
          for (const entry of entries) {
            const observedKey = this._observedCards.get(entry.target);
            if (observedKey === undefined) continue;
            if (entry.isIntersecting && entry.target.isConnected) {
              this._visibleCardKeys.add(observedKey);
            } else {
              this._visibleCardKeys.delete(observedKey);
            }
          }
          if (this.previewLoaded && !this.previewLoading) this.syncStudyPreviews();
        }, { root: element.closest(".modal-card"), rootMargin: "200px 0px" });
        this._cardObserver = observer;
      }
      const previousKey = this._observedCards.get(element);
      if (previousKey !== undefined) {
        this._visibleCardKeys.delete(previousKey);
        this.disposeCardPreview(previousKey);
      }
      this._observedCards.set(element, key);
      this._cardObserver.observe(element);
    },
    clearCardObserver() {
      this._cardObserver?.disconnect();
      this._cardObserver = null;
      this._observedCards.clear();
      this._visibleCardKeys.clear();
    },
    syncStudyPreviews() {
      if (!this.studyMode) return Promise.resolve();
      const cards = this.modalOpen && !this._destroyed ? this.modalStudies : [];
      const keys = new Set(cards.map((card) => card.key));
      for (const [element, key] of this._observedCards) {
        if (!keys.has(key) || !element.isConnected) {
          this._cardObserver?.unobserve(element);
          this._observedCards.delete(element);
          this._visibleCardKeys.delete(key);
        }
      }
      const visible = cards.filter((card) => this._visibleCardKeys.has(card.key));
      const visibleKeys = new Set(visible.map((card) => card.key));
      for (const key of Object.keys(this.cardPreviews)) {
        if (!visibleKeys.has(key)) this.disposeCardPreview(key);
      }
      return Promise.all(visible.map((card) => {
        const { key, active } = card;
        const previous = this.cardPreviews[key];
        if (previous && previous.report === active.report && previous.original === active.primary &&
            previous.kind === active.primary_kind && !previous.error) {
          return previous.promise;
        }
        this.disposeCardPreview(key);
        if (!active.primary) return;
        const state = {
          report: active.report,
          original: active.primary,
          kind: active.primary_kind,
          controller: new AbortController(),
          loading: true,
          error: false,
          image: null,
          html: null,
          timeout: null,
          promise: null,
        };
        this.cardPreviews = { ...this.cardPreviews, [key]: state };
        state.promise = this.loadCardPreview(key, state);
        return state.promise;
      }));
    },
    async loadCardPreview(key, state) {
      const { controller } = state;
      state.timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
      let content;
      try {
        const response = await fetchPublished(state.original, controller.signal);
        const body = state.kind === "html" ? await response.text() : await response.blob();
        if (this.cardPreviews[key]?.controller !== controller) return;
        content = state.kind === "html"
          ? { html: body }
          : { image: URL.createObjectURL(body) };
      } catch {
        if (this.cardPreviews[key]?.controller !== controller) return;
        content = { error: true };
      } finally {
        clearTimeout(state.timeout);
      }
      this.cardPreviews = {
        ...this.cardPreviews,
        [key]: { ...state, ...content, loading: false, controller: null, timeout: null, promise: null },
      };
    },
    previewDocument(preview) {
      // Only this fixed prefix is authored by the index. Parse the fetched
      // document inside the opaque-origin frame, not in the parent document.
      const url = new URL(preview.original, globalThis.location.href);
      return `<!doctype html><base href="${escape(url.href)}" target="_self">${preview.html}`;
    },
    disposeCardPreview(key) {
      const state = this.cardPreviews[key];
      if (!state) return;
      state.controller?.abort();
      clearTimeout(state.timeout);
      if (state.image) URL.revokeObjectURL(state.image);
      const remaining = { ...this.cardPreviews };
      delete remaining[key];
      this.cardPreviews = remaining;
    },
    clearCardPreviews() {
      for (const key of Object.keys(this.cardPreviews)) this.disposeCardPreview(key);
    },
    previewAssetFailed(key, image) {
      const state = this.cardPreviews[key];
      if (!state || state.image !== image) return;
      this.disposeCardPreview(key);
      this.cardPreviews = { ...this.cardPreviews, [key]: { ...state, image: null, error: true } };
    },
    open(device, task) {
      this.hideChartTooltip();
      const key = cellKey(device, task);
      if (!this._cellIndex.has(key)) return;
      this.modalCellKey = key;
      // Carry the active legend filter into the modal so it opens pre-narrowed.
      this.modalVerdictFilter = this.activeVerdict;
      // Every card opens on its resolved tier, not on last time's selection.
      this.cardReport = {};
      this.selectedMetric = null;
      // Open on the plots when the cell has any; otherwise straight on the cards.
      this.modalTab = this.modalCurves.length || this.modalSpatial ? "overview" : "studies";
      this.modalOpen = true;
    },
    close() {
      this.hideChartTooltip();
      this.clearCardObserver();
      this.clearCardPreviews();
      this._previewController?.abort();
      this._previewController = null;
      this.previewLoading = false;
      this.modalOpen = false;
      this._studyModal = false;
      this.modalCellKey = null;
      this.modalVerdictFilter = null;
      this.cardReport = {};
    },
    get modalCell() {
      if (this.studyMode) {
        return {
          studies: this.previewCells.flatMap((cell) => cell.studies.filter(
            (study) => study.study === this.selectedStudy,
          )),
        };
      }
      return this._cellIndex.get(this.modalCellKey) ?? null;
    },
    // One card per study, pre-resolved for the template: `active` is the tier
    // report the card currently shows (its toggle selection, else the resolved
    // tier) and drives the preview, verdict pill and "Open full report" link.
    get modalStudies() {
      const cell = this.modalCell;
      const vf = this.modalVerdictFilter;
      if (!cell) return [];
      const out = [];
      for (const study of cell.studies || []) {
        const resolved = this.studyMode
          ? this.reportAtTier(study, "")
          : this.resolveReport(study);
        if (!resolved || (vf && resolved.verdict !== vf)) continue;
        const reports = this.sortedReports(study);
        const key = study.key;
        const picked = this.cardReport[key];
        const active = reports.find((r) => r.report === picked) || resolved;
        out.push({
          // Spread first, as in `reportGroups`: an older index.html binds the
          // shown report's fields at the top level (`s.report`, `s.verdict`).
          ...active,
          key,
          study: study.study,
          device: study.device || cell.device,
          task: study.task || cell.task,
          task_name: study.task_name || null,
          projection: study.projection || null,
          reports,
          active,
          preview: this.cardPreviews[key],
          disagree: this.tiersDisagree(study),
        });
      }
      return out;
    },
    // Overview: one decoding curve per card, at the tier that card shows, so
    // the lines follow the tier switch, the verdict filter and each card's toggle.
    get modalCurves() {
      if (this.studyMode) return [];
      return this.modalStudies
        .map((s, i) => ({ s, color: lineColor(i) }))
        .filter(({ s }) => s.active.decoding)
        .map(({ s, color }) => ({
          ...s.active.decoding,
          color,
          key: s.key,
          report: s.active.report,
          study: s.study,
          label: [s.study, s.task_name, s.projection].filter(Boolean).join(" \u00b7 "),
        }));
    },
    get modalMetrics() {
      const counts = new Map();
      for (const line of this.modalCurves) {
        counts.set(line.metric, (counts.get(line.metric) || 0) + 1);
      }
      return [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a));
    },
    get modalMetric() {
      const metrics = this.modalMetrics;
      return metrics.includes(this.selectedMetric) ? this.selectedMetric : metrics[0];
    },
    get modalLines() {
      const metric = this.modalMetric;
      return this.modalCurves.filter((line) => line.metric === metric);
    },
    get modalChartSvg() {
      return timeCourseSvg(this.modalLines, this.modalMetric);
    },
    get modalMissingCurves() {
      return this.modalStudies.length - this.modalCurves.length;
    },
    // The cell's spatial map averaged across studies, drawn per header tier
    // option by index.py; the verdict filter does not narrow it.
    get modalSpatial() {
      const cell = this.modalCell;
      return (cell && cell.spatial && cell.spatial[this.activeTier]) || null;
    },
    setCardReport(key, report) {
      this.hideChartTooltip();
      this.cardReport = { ...this.cardReport, [key]: report };
      if (this.studyMode) return this.syncStudyPreviews();
    },
    get modalTitle() {
      if (this.studyMode) return `${this.selectedStudy || ""} · Tiered reports`;
      const cell = this.modalCell;
      if (!cell) return "";
      const suffix = this.activeTier ? `  \u00b7  ${this.tierLabel(this.activeTier)}` : "";
      return `${cell.device}  \u00b7  ${cell.task}${suffix}`;
    },
    // Names the verdict the modal is filtered by. Read from the legend rather
    // than from a card: a card's tier toggle can move it to a report whose
    // verdict differs from the one being filtered on, which would otherwise
    // rename the filter without changing it.
    get modalFilterLabel() {
      const verdict = this.modalVerdictFilter;
      if (!verdict) return "";
      const entry = this.legend.find((item) => item.verdict === verdict);
      return `\u2715 ${(entry && entry.label) || verdict} only`;
    },
    clearModalFilter() {
      this.hideChartTooltip();
      this.modalVerdictFilter = null;
    },

    // --- live refresh (production polling loop) ------------------------------
    // Re-fetch the manifest on an interval and re-render via reactive
    // assignment. Static file servers expose no directory glob, so the poll
    // targets one aggregate file written alongside index.html. The loop uses
    // recursive setTimeout (never overlapping requests), pauses on a hidden tab,
    // sends a conditional request (If-Modified-Since / If-None-Match) so an
    // unchanged manifest is a cheap 304, times out via AbortController, and
    // backs off exponentially on consecutive failures.
    load() {
      if (studyMode) return;
      this._onPopstate = () => {
        this.close();
        this.studyFilter = new URLSearchParams(globalThis.location.search).get("study");
        this.pageView = hasStudies && new URLSearchParams(globalThis.location.search).get("view") === "studies" ? "studies" : "reports";
      };
      window.addEventListener("popstate", this._onPopstate);
      this._onVisibility = () => {
        if (document.hidden) {
          this._clearPoll();
        } else if (!this._pollTimer && !this._pollController) {
          this._poll();
        }
      };
      document.addEventListener("visibilitychange", this._onVisibility);
      if (!document.hidden) this._schedulePoll(this._pollIntervalMs());
    },

    // Alpine lifecycle: called when the component's element is torn down.
    destroy() {
      this._destroyed = true;
      this.hideChartTooltip();
      this.clearCardObserver();
      this.clearCardPreviews();
      this._previewController?.abort();
      this._previewController = null;
      this._clearPoll();
      if (this._onPopstate) {
        window.removeEventListener("popstate", this._onPopstate);
        this._onPopstate = null;
      }
      if (this._onVisibility) {
        document.removeEventListener("visibilitychange", this._onVisibility);
        this._onVisibility = null;
      }
    },

    _pollIntervalMs() {
      const ms = Number(this.meta && this.meta.poll_interval_ms);
      return Number.isFinite(ms) && ms > 0 ? ms : DEFAULT_POLL_MS;
    },

    _clearPoll() {
      if (this._pollTimer) {
        clearTimeout(this._pollTimer);
        this._pollTimer = null;
      }
      if (this._pollController) {
        this._pollController.abort();
        this._pollController = null;
      }
    },

    _schedulePoll(delay) {
      if (this._pollTimer) clearTimeout(this._pollTimer);
      this._pollTimer = setTimeout(() => {
        this._pollTimer = null;
        this._poll();
      }, delay);
    },

    async _poll() {
      if (document.hidden) return; // resumes on visibilitychange
      if (this.studyMode && this.modalOpen) {
        this._schedulePoll(this._pollIntervalMs());
        return;
      }
      const controller = new AbortController();
      this._pollController = controller;
      const timeout = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
      let aborted = false;
      try {
        const headers = {};
        if (this._pollEtag) headers["If-None-Match"] = this._pollEtag;
        if (this._pollLastModified) {
          headers["If-Modified-Since"] = this._pollLastModified;
        }
        const res = await fetchPublished("index.manifest.json", controller.signal, headers);
        if (res.status === 304) {
          this._pollFailures = 0;
        } else if (res.ok) {
          const raw = await res.json();
          // A study modal owns a validated snapshot until it closes, including
          // when this poll started before the modal was opened.
          if (this._pollController === controller && !(this.studyMode && this.modalOpen)) {
            const data = normalizeManifest(raw, sandboxedPreviews);
            const cellIndex = buildCellIndex(data.cells);
            this.hideChartTooltip();
            this.cells = data.cells;
            this._cellIndex = cellIndex;
            if (this.modalCellKey !== null && !this._cellIndex.has(this.modalCellKey)) this.close();
            this.meta = data.meta;
            this.severity = data.severity || {};
            this._pollEtag = res.headers.get("ETag") || this._pollEtag;
            this._pollLastModified =
              res.headers.get("Last-Modified") || this._pollLastModified;
          }
        }
        this._pollFailures = 0;
      } catch (e) {
        // Distinguish the two AbortError sources by whether _pollController
        // still points at this request's controller:
        //   * destroy()/visibilitychange call _clearPoll(), which aborts AND
        //     nulls _pollController -> `!== controller` -> stop quietly (no
        //     reschedule); the loop is being torn down / paused.
        //   * the FETCH_TIMEOUT_MS watchdog calls controller.abort() directly
        //     and leaves _pollController === controller, so it deliberately
        //     falls through to the failure branch: a slow/unresponsive server
        //     counts as a failure and triggers the same exponential backoff as
        //     a network error.
        if (e && e.name === "AbortError" && this._pollController !== controller) {
          aborted = true;
        } else {
          this._pollFailures += 1;
        }
      } finally {
        clearTimeout(timeout);
        if (this._pollController === controller) this._pollController = null;
      }
      if (aborted || document.hidden) return;
      const base = this._pollIntervalMs();
      const delay = this._pollFailures
        ? Math.min(base * 2 ** this._pollFailures, MAX_BACKOFF_MS)
        : base;
      this._schedulePoll(delay);
    },
  };
}
