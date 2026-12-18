/**
 * NeuralBench landing page.
 *
 * One data file (nb-landing-data.json) feeds every
 * widget. A shared filter bar (device, adaptation, model families) drives all of them and
 * is mirrored in the URL hash so a view can be linked.
 */
(function () {
  "use strict";

  // device palette, as in the paper: EEG blue, MEG teal, iEEG violet, fMRI pink, fNIRS orange. DEVINK: text and thin
  // lines on light backgrounds
  const DEVCOL = { eeg: "#3487F4", meg: "#2BB6A3", ieeg: "#6E3ECE", fmri: "#E745A3", fnirs: "#F28135" };
  const DEVINK = { eeg: "#2A74D8", meg: "#22907F", ieeg: "#5E33B5", fmri: "#C93A8C", fnirs: "#C9661F" };
  // model families in grays (blue and orange are devices now); the scaling plot adds a marker per family
  const FAMCOL = { foundation: "#3f4347", classic: "#8d939a", baseline: "#c3c7cc" };
  const FAMSYM = { foundation: "circle", classic: "square", baseline: "diamond" };
  const FAMLBL = { foundation: "Foundation", classic: "Task-specific", baseline: "Baseline" };
  const CATPAL = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b8a000", "#b279a2", "#ff9da6", "#9d755d", "#7f7f7f"];
  const SYMBOL = { eeg: "circle", meg: "square", ieeg: "diamond", fmri: "triangle-up", fnirs: "pentagon" };
  const PLOT_CFG = {
    responsive: true, displaylogo: false, displayModeBar: false,  // no toolbar: the 3D sensor view sets its own
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
    toImageButtonOptions: { format: "png", scale: 2 },
  };

  // fixed color per model across every figure (d3 category20-like, assigned in leaderboard order)
  const MODELPAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173"];
  let D, state, FAMILY, DEVLBL, DEVIDS, CATCOL, MODELCOL;
  // the headline aggregate of one device benchmark: NeuralBench's global score, called "NB-<device> score"
  const nbScore = (d) => `NB-${DEVLBL[d]} score`;
  // the page's one accent (the logo's): what the reader picks, and NeuralBench itself in the comparison
  const ACCENT = () => (T === THEMES.dark ? "#FCC419" : "#9C6F00");

  // ------------------------------------------------------------------ light / dark theme
  // Effective theme: the reader's choice on this page > the host's (furo sets data-theme on <body>,
  // a host page on <html>; "auto" defers) > the OS preference. CSS keys off data-nb-theme.
  const THEMES = {
    light: { fg: "#1f2328", muted: "#656d76", grid: "rgba(0,0,0,0.07)", zero: "rgba(0,0,0,0.25)", bg: "#ffffff", hoverbg: "#ffffff", border: "#d0d7de", sep: "#57606a", heatMid: "#f7f7f7" },
    dark: { fg: "#e6edf3", muted: "#9198a1", grid: "rgba(255,255,255,0.08)", zero: "rgba(255,255,255,0.3)", bg: "#131416", hoverbg: "#1f2226", border: "#3d444d", sep: "#9198a1", heatMid: "#262a2f" },
  };
  let T = THEMES.light;
  const THEME_KEY = "nb-landing-theme";
  let memPref = null;  // an artifact viewer's sandbox has no storage: the reader's choice then lives in memory
  const getPref = () => { if (memPref) return memPref; try { return localStorage.getItem(THEME_KEY) || "auto"; } catch (e) { return "auto"; } };
  const setPref = (v) => { memPref = v; try { localStorage.setItem(THEME_KEY, v); } catch (e) { /* sandboxed */ } };
  const hostTheme = () => document.documentElement.getAttribute("data-theme") || (document.body && document.body.getAttribute("data-theme"));
  function effectiveTheme() {
    const pref = getPref();
    if (pref === "light" || pref === "dark") return pref;
    const host = hostTheme();
    if (host === "light" || host === "dark") return host;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  const THEME_ICON = {
    auto: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 1.5a6.5 6.5 0 010 13z" fill="currentColor"/></svg>',
    light: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="3.2" fill="currentColor"/><g stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M8 .8v1.8M8 13.4v1.8M.8 8h1.8M13.4 8h1.8M2.9 2.9l1.3 1.3M11.8 11.8l1.3 1.3M2.9 13.1l1.3-1.3M11.8 4.2l1.3-1.3"/></g></svg>',
    dark: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13.5 10.2A6 6 0 015.8 2.5a6 6 0 107.7 7.7z" fill="currentColor"/></svg>',
  };
  function renderToggle() {
    const btn = $("theme-toggle");
    if (!btn) return;
    if (embedded()) { btn.hidden = true; return; }  // the docs' theme switch rules the embedded page
    // inside furo (its own toggle) we follow the host and hide ours
    if (document.body && document.body.hasAttribute("data-theme") && document.querySelector(".theme-toggle-container, .theme-toggle")) { btn.hidden = true; return; }
    const t = effectiveTheme(), other = t === "dark" ? "light" : "dark";
    btn.innerHTML = `${THEME_ICON[t]}<span>${t === "dark" ? "Dark" : "Light"}</span>`;
    btn.title = `Theme: ${t}${getPref() === "auto" ? " (your system's)" : ""}; click for ${other}`;
  }
  function applyTheme(rerender) {
    const t = effectiveTheme();
    document.documentElement.setAttribute("data-nb-theme", t);
    T = THEMES[t];
    renderToggle();
    if (rerender && D) { [renderSunburst, renderExplore, renderDevStrip, renderGlance, renderFigParams].forEach((f) => { try { f(); } catch (e) { console.error(f.name, e); } }); renderAll(); }
  }
  function initTheme() {
    applyTheme(false);
    const btn = $("theme-toggle");
    if (btn) btn.onclick = () => { setPref(effectiveTheme() === "dark" ? "light" : "dark"); applyTheme(true); };
    if (window.matchMedia) window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(true));
    const obs = new MutationObserver(() => applyTheme(true));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    if (document.body) obs.observe(document.body, { attributes: true, attributeFilter: ["data-theme"] });
  }

  // ------------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : Number(v).toFixed(d));
  const median = (a) => { const s = a.slice().sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : NaN; };
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN);
  const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
  function rankArr(a) { const idx = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]); const r = new Array(a.length); let i = 0; while (i < idx.length) { let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++; for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1; i = j + 1; } return r; }
  function spearman(x, y) { if (x.length < 3) return NaN; const rx = rankArr(x), ry = rankArr(y); const mx = mean(rx), my = mean(ry); let n = 0, dx = 0, dy = 0; for (let i = 0; i < rx.length; i++) { n += (rx[i] - mx) * (ry[i] - my); dx += (rx[i] - mx) ** 2; dy += (ry[i] - my) ** 2; } return n / Math.sqrt(dx * dy); }
  function layout(extra) {
    const base = {
      font: { family: '"Helvetica Neue",Helvetica,"Nimbus Sans",Arial,sans-serif', size: 14, color: T.fg },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 60, r: 16, t: 28, b: 44 },
      hoverlabel: { align: "left", bgcolor: T.hoverbg, bordercolor: T.border, font: { color: T.fg, size: 14 } },
      modebar: { bgcolor: "rgba(0,0,0,0)", color: T.muted, activecolor: T.fg },
      xaxis: { gridcolor: T.grid, zerolinecolor: T.zero, linecolor: T.border },
      yaxis: { gridcolor: T.grid, zerolinecolor: T.zero, linecolor: T.border },
      legend: { orientation: "h", y: -0.18, x: 0, font: { size: 13 } },
    };
    for (const k of Object.keys(extra || {})) {
      base[k] = (typeof extra[k] === "object" && !Array.isArray(extra[k]) && base[k]) ? Object.assign({}, base[k], extra[k]) : extra[k];
    }
    return base;
  }
  const plot = (el, data, lay, cfg) => {
    const p = window.Plotly.react(el, data, layout(lay), cfg ? { ...PLOT_CFG, ...cfg } : PLOT_CFG);
    if (p && p.then) p.then(() => el.querySelectorAll(".modebar-btn").forEach((b) => { if (!b.getAttribute("aria-label")) b.setAttribute("aria-label", b.getAttribute("data-title") || "chart tool"); }));
    return p;
  };
  // model colors: the darkest palette entries are lifted in dark mode so lines stay readable
  const lum = (hex) => { const n = parseInt(hex.slice(1), 16); return (0.2126 * ((n >> 16) & 255) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255; };
  const mix = (hex, t) => { const n = parseInt(hex.slice(1), 16); return "#" + [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((c) => Math.round(c + (255 - c) * t).toString(16).padStart(2, "0")).join(""); };
  const mixTo = (hex, target, t) => { const a = parseInt(hex.slice(1), 16), b = parseInt(target.slice(1), 16);
    return "#" + [16, 8, 0].map((sh) => Math.round(((a >> sh) & 255) * (1 - t) + ((b >> sh) & 255) * t).toString(16).padStart(2, "0")).join(""); };
  // text and thin lines in a device's color: the paper's darker inks on light backgrounds, the fills on dark ones
  // (dark colors, iEEG, take a lighter tint there)
  const devInkRaw = (d) => (T === THEMES.dark ? (lum(DEVCOL[d]) < 0.35 ? mix(DEVCOL[d], 0.4) : DEVCOL[d]) : DEVINK[d]);
  // darkened (light theme) or lightened (dark theme) until it reads at 4.6:1 on the page's tinted panels (WCAG AA)
  const AA_BG = { light: "#f2f4f6", dark: "#152339" }, aaMemo = {};
  function aaInk(hex) {
    const dark = T === THEMES.dark, key = `${hex}|${dark}`;
    if (aaMemo[key]) return aaMemo[key];
    let c = hex;
    for (let i = 1; i <= 20 && contrast(c, dark ? AA_BG.dark : AA_BG.light) < 4.6; i++) c = mixTo(hex, dark ? "#ffffff" : "#000000", i * 0.04);
    return (aaMemo[key] = c);
  }
  const devInk = (d) => aaInk(devInkRaw(d));
  // label color on a filled chip: dark or white, whichever contrasts more (WCAG)
  const onInk = (col) => (col && col[0] === "#" && textOn(col) !== "#ffffff" ? "color:#1b1b1b" : "color:#ffffff");
  // label color with the higher WCAG contrast against the sector
  const relLum = (hex) => { const n = parseInt(hex.slice(1), 16); const [r, g, b] = [16, 8, 0].map((sh) => { const c = ((n >> sh) & 255) / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const contrast = (a, b) => { const [x, y] = [relLum(a), relLum(b)].sort((u, v) => v - u); return (x + 0.05) / (y + 0.05); };
  const textOn = (hex) => (contrast(hex, "#ffffff") >= contrast(hex, "#1f2328") ? "#ffffff" : "#1f2328");
  // opaque ring shades (no alpha, so Plotly's text contrast and ours see the real color)
  const ringShade = (hex, level) => (level === 0 ? hex : mixTo(hex, T === THEMES.dark ? T.bg : "#ffffff", T === THEMES.dark ? [0, 0.3, 0.5][level] : [0, 0.25, 0.5][level]));
  const mcol = (m) => { const c = MODELCOL[m] || "#999999"; return T === THEMES.dark && lum(c) < 0.4 ? mix(c, 0.45) : c; };
  const famOK = (name) => !!state.fam[FAMILY[name]];
  const famCol = (f) => (T === THEMES.dark && f === "foundation" ? "#d0d4d9" : FAMCOL[f]);
  const activeDevices = () => (state.device === "all" ? DEVIDS : [state.device]);
  const lbRows = () => D.leaderboards[state.adapt] || [];
  const tasksOf = (dev) => D.tasks.filter((t) => t.device === dev);
  const score = (tid, model) => { const s = (D.scores[state.adapt] || {})[tid]; return s && s[model] ? s[model] : null; };
  // task labels as in the NeuralBench plots (TASK_DISPLAY_NAMES, else title case)
  // embedded in the NeuralBench docs (meta.embedded, set by the docs' loader): doc pages open in the same tab and the
  // hero's Docs link (the docs root is this page) is left out; links outside the docs open a new tab either way
  const embedded = () => !!(D && D.meta && D.meta.embedded);
  const docTarget = () => (embedded() ? "" : ' target="_blank" rel="noopener"');
  const openDoc = (url) => (embedded() ? window.location.assign(url) : window.open(url, "_blank", "noopener"));
  const prettyTask = (t) => (D && D.meta.task_display && D.meta.task_display[t]) || t.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  function deviceGrid(container, devs, builder) {
    container.innerHTML = "";
    container.className = devs.length > 1 ? "grid2" : "";
    devs.forEach((dev) => {
      const wrap = document.createElement("div");
      wrap.className = "panel";
      wrap.innerHTML = `<div class="panel-title" style="border-color:${DEVCOL[dev]}">${DEVLBL[dev]}</div>`;
      const div = document.createElement("div");
      wrap.appendChild(div);
      container.appendChild(wrap);
      builder(div, dev);
    });
  }
  // a section's own device tab: that section's device and, when the filter bar shows one device, the filter bar's too
  // (the sections follow the filter bar, so a tab that only set the section's device would do nothing)
  function pickDevice(key, d, render) {
    state[key] = d;
    if (state.device !== "all") { state.device = d; update(); } else render();
  }
  function localDevice(key, el, onPick) {
    // widgets that need a single device: the filter bar's when it shows one, else a local picker; always clickable
    const cur = state.device !== "all" ? state.device : state[key] || "eeg";
    el.innerHTML = "Device: " + DEVIDS.map((d) => `<span class="chip${d === cur ? " on" : ""}" data-d="${d}" style="${d === cur ? `background:${DEVCOL[d]};border-color:${DEVCOL[d]};${onInk(DEVCOL[d])}` : `border-color:${DEVCOL[d]}`}">${DEVLBL[d]}</span>`).join("");
    el.querySelectorAll(".chip").forEach((c) => (c.onclick = () => pickDevice(key, c.dataset.d, onPick || renderAll)));
    return cur;
  }

  // a 'Copy link' at the right of each section's heading: the page's whole view, opening at that section
  const SHARE_SECTIONS = ["blog", "explore", "browse", "results-head", "adaptation-sec", "capability-sec", "scaling-sec", "protocol-sec"];
  function initShare() {
    SHARE_SECTIONS.forEach((id) => {
      const h = document.querySelector(`#${id} > h2`);
      if (!h || h.querySelector(".share-btn")) return;
      h.insertAdjacentHTML("beforeend", `<button type="button" class="linkbtn share-btn" aria-label="Copy a link to this view" title="Copy a link to the page as you see it (every filter, tab and selection), opening at this section">Copy link</button>`);
      const b = h.querySelector(".share-btn");
      b.onclick = () => {
        state.at = id; writeHash(); copyText(location.href, b);
        setTimeout(() => (b.textContent = "Copy link"), 1600);
      };
    });
  }

  // ------------------------------------------------------------------ state / URL
  // every view's state is in the URL (Brain-Score's shareable views): the filter bar and each section's controls,
  // defaults left out, and the section last used (at), so a link reproduces what the reader sees. A plain anchor
  // (#explore, a docs heading) is not view state.
  const VIEW_KEYS = [  // [param, state key, kind]
    ["tv", "tView", "s"], ["tc", "tCols", "list"], ["tf", "tFeatured", "list"], ["to", "tOpen", "open"], ["tad", "tAdapt", "s"],
    ["tmulti", "tMulti", "bool"], ["tsd", "tSd", "bool"], ["tcol", "tColor", "bool"], ["tsort", "tSort", "sort"], ["top", "lbTop", "s"], ["nosem", "lbNoSem", "bool"],
    ["ad", "adView", "s"], ["adr", "adRef", "s"], ["adc", "adCmp", "s"], ["add", "adDevice", "s"], ["sc", "scaleDevice", "s"], ["gx", "gX", "s"],
    ["sb", "sbSize", "s"], ["exc", "exCorpus", "s"], ["sbt", "sbTier", "s"], ["gla", "glAbs", "bool"], ["ex", "exTab", "s"], ["exd", "exDev", "s"], ["exv", "exView", "s"], ["exx", "exX", "s"], ["exy", "exY", "s"], ["exq", "exQ", "s"],
    ["s3", "sDev", "s"], ["s3ds", "sDs", "s"], ["s3c", "sColor", "s"],
    ["cd", "capDev", "s"], ["cm", "capModels", "list"], ["cx", "cExcl", "list"], ["h2a", "hhA", "s"], ["h2b", "hhB", "s"], ["lv", "lbView", "s"],
    ["at", "at", "s"],
  ];
  const VIEW_DEFAULTS = { tView: "all", adView: "summary", adDevice: "eeg", capDevice: "eeg", capDev: "all", scaleDevice: "eeg", lbTop: "10", gX: "pretrain_n_hours",
    exTab: "compare", exDev: "all", exView: "scatter", exX: "n_tasks", exY: "n_datasets", exQ: "n_subjects", sDev: "eeg", sColor: "default" };
  const isViewHash = () => location.hash.includes("=");
  function readHash() {
    const p = new URLSearchParams(isViewHash() ? location.hash.slice(1) : "");
    const s = { device: "all", adapt: D.meta.default_adaptation, fam: { foundation: true, classic: true, baseline: true } };
    if (p.get("device") && (p.get("device") === "all" || DEVIDS.includes(p.get("device")))) s.device = p.get("device");
    if (p.get("adapt") && D.leaderboards[p.get("adapt")]) s.adapt = p.get("adapt");
    if (p.get("fam")) { const f = p.get("fam").split(","); Object.keys(s.fam).forEach((k) => (s.fam[k] = f.includes(k))); }
    VIEW_KEYS.forEach(([k, key, kind]) => {
      const v = p.get(k);
      if (v === null) return;
      if (kind === "s") s[key] = v;
      else if (kind === "bool") s[key] = v === "1";
      else if (kind === "list") s[key] = v ? v.split("|") : [];
      else if (kind === "open") s[key] = Object.fromEntries(v.split(",").filter(Boolean).map((x) => { const [d, o] = x.split(":"); return [d, o === "1"]; }));
      else if (kind === "sort") { const [d, kd, ...rest] = v.split("~"); s[key] = { d, kind: kd, key: rest.join("~") }; }
    });
    if (p.get("task") && D.tasks.some((x) => x.id === p.get("task"))) s.task = p.get("task");
    return s;
  }
  function writeHash() {
    const p = new URLSearchParams();
    if (state.device !== "all") p.set("device", state.device);
    if (state.adapt !== D.meta.default_adaptation) p.set("adapt", state.adapt);
    const fams = Object.keys(state.fam).filter((k) => state.fam[k]);
    if (fams.length !== Object.keys(state.fam).length) p.set("fam", fams.join(","));
    VIEW_KEYS.forEach(([k, key, kind]) => {
      const v = state[key];
      if (v === undefined || v === null || v === "") return;
      if (state.device !== "all" && ["adDevice", "capDevice", "scaleDevice"].includes(key)) return;  // they follow the filter bar
      if (kind === "s") { if (v !== VIEW_DEFAULTS[key]) p.set(k, v); }
      else if (kind === "bool") { if (v) p.set(k, "1"); }
      else if (kind === "list") {
        // the table's columns only when they differ from the view's default selection
        if (key === "tCols") { const S = (D.table.scores[state.tAdapt || D.meta.default_adaptation]) || {}; if (v.join("|") === viewModels(state.tView || "all", S).join("|")) return; }
        if (v.length) p.set(k, v.join("|"));
      } else if (kind === "open") { const e = Object.entries(v); if (e.length) p.set(k, e.map(([d, o]) => `${d}:${o ? 1 : 0}`).join(",")); }
      else if (kind === "sort") p.set(k, [v.d, v.kind, v.key].join("~"));
    });
    if (state.task) p.set("task", state.task);
    const q = p.toString();
    history.replaceState(null, "", q ? "#" + q : location.pathname + location.search);
  }
  // after any click or change (the handlers have updated the state by then): the URL, and the section it happened in
  let hashTimer = null;
  const scheduleHash = () => { clearTimeout(hashTimer); hashTimer = setTimeout(() => { try { writeHash(); } catch (e) { console.error("writeHash", e); } }, 0); };
  function trackView(e) {
    const t = e.target;
    if (!t || !t.closest) return;
    if (embedded() && !t.closest("#nb-landing")) return;  // in the docs: only clicks on the page, not the theme's
    const a = t.closest('a[href^="#"]');
    if (a && !a.getAttribute("href").includes("=")) state.at = a.getAttribute("href").slice(1) || undefined;
    else if (t.closest("#filterbar")) state.at = "results-head";
    else {
      // the page's own sections only (in the docs, the page sits inside a docs section)
      const root = embedded() ? $("nb-landing") : document.body, sec = t.closest("section[id]");
      if (sec && root && root.contains(sec) && !sec.contains(root)) state.at = sec.id;
    }
    scheduleHash();
  }

  // ------------------------------------------------------------------ filter bar
  function renderFilterBar() {
    const devBtns = ["all"].concat(DEVIDS).map((d) => {
      const on = state.device === d, col = d === "all" ? "var(--fg)" : DEVCOL[d];
      return `<button class="seg${on ? " on" : ""}" data-d="${d}" style="${on ? `background:${col};border-color:${col}${d === "all" ? ";color:var(--bg)" : ";" + onInk(col)}` : ""}">${d === "all" ? "All devices" : DEVLBL[d]}</button>`;
    }).join("");
    const adIds = [...D.meta.adaptations].map((a) => a.id).sort((a, b) => ADAPT_ORDER.indexOf(a) - ADAPT_ORDER.indexOf(b));
    const fams = Object.keys(FAMLBL).map((f) => `<span class="chip${state.fam[f] ? " on" : ""}" data-f="${f}" style="border-color:${famCol(f)};${state.fam[f] ? `background:${famCol(f)};${onInk(famCol(f))}` : ""}">${FAMLBL[f]}</span>`).join("");
    $("filterbar").innerHTML = `<div class="segs">${devBtns}</div><div class="fb-adapt"><span class="fb-lbl">Adaptation</span><div class="segs" id="adapt">${adaptSegs(adIds, state.adapt)}</div></div><div>${fams}</div><details class="dl-menu" id="dl-menu"><summary>Download</summary><div class="dl-pop">${downloadButtons("dl-item")}</div></details>`;
    bindDownloads($("filterbar"));
    $("filterbar").querySelectorAll(".seg").forEach((b) => (b.onclick = () => { state.device = b.dataset.d; update(); }));
    $("adapt").querySelectorAll("button").forEach((b) => (b.onclick = () => { state.adapt = b.dataset.a; update(); }));
    $("filterbar").querySelectorAll(".chip").forEach((c) => (c.onclick = () => { state.fam[c.dataset.f] = !state.fam[c.dataset.f]; update(); }));
  }

  // ------------------------------------------------------------------ A. hero
  const ICON = {
    github: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>',
    paper: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 1.5A1.5 1.5 0 014.5 0h5.09a1.5 1.5 0 011.06.44l2.91 2.91c.28.28.44.66.44 1.06V14.5a1.5 1.5 0 01-1.5 1.5h-8A1.5 1.5 0 013 14.5v-13zM4.5 1a.5.5 0 00-.5.5v13a.5.5 0 00.5.5h8a.5.5 0 00.5-.5V5H10.5A1.5 1.5 0 019 3.5V1H4.5zM10 1.2v2.3a.5.5 0 00.5.5h2.3L10 1.2zM5.5 7h5a.5.5 0 010 1h-5a.5.5 0 010-1zm0 2.5h5a.5.5 0 010 1h-5a.5.5 0 010-1zm0 2.5h3a.5.5 0 010 1h-3a.5.5 0 010-1z"/></svg>',
    docs: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M0 1.75A.75.75 0 01.75 1h4.25c1.2 0 2.27.56 2.96 1.44A3.74 3.74 0 0110.92 1h4.33a.75.75 0 01.75.75v10.5a.75.75 0 01-.75.75h-4.33a2.24 2.24 0 00-2.17 1.68.75.75 0 01-1.46 0A2.24 2.24 0 005.13 13H.75a.75.75 0 01-.75-.75V1.75zM7.25 4.5A2 2 0 005.25 2.5H1.5v9h3.63c.8 0 1.55.24 2.12.65V4.5zm1.5 7.65c.57-.41 1.32-.65 2.12-.65h3.63v-9h-3.75a2 2 0 00-2 2v7.65z"/></svg>',
  };
  function copyText(text, btn) {
    const done = () => { btn.textContent = "Copied!"; setTimeout(() => (btn.textContent = "Copy"), 1500); };
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); done(); } catch (e) { btn.textContent = "Select + Ctrl/Cmd-C"; }
      ta.remove();
    };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, fallback);
    else fallback();
  }
  function renderHeroStatic() {
    const m = D.meta;
    const nTasks = m.devices.reduce((s, d) => s + d.n_tasks, 0);
    const k1 = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)}k` : `${x}`);
    const src = "Counted over the recordings the tasks use, from neuralbench_stats.json.";
    // each block links somewhere: the docs (tasks, models) or the matching "What is in the benchmark" tab
    const docs = (path) => ({ href: m.docs_base + path, ext: true });  // a doc page (ext: not a tab of this page)
    const tab = (t) => ({ href: "#explore", tab: t });
    const counters = [
      ["Devices", m.devices.length, `${m.devices.map((d) => `${d.label}: ${d.n_tasks_catalog} tasks (${d.n_tasks} in its score)`).join("; ")}. Opens the at-a-glance figure.`, { href: "#glance", tab: null }],
      ["Tasks", m.bench_n_tasks, `Unique tasks: a task run on several devices counts once, as in the paper (${m.bench_n_task_pairs} task-device pairs; the Signal tasks, outside the score, are not counted). Opens the task directory in the documentation.`, docs("tasks/tasks.html")],
      ["Datasets", m.core_n_datasets, `NeuralBench's datasets, each task's default one: ${m.devices.map((d) => `${d.label} ${d.n_datasets_core}`).join(", ")}. NeuralBench-Extended, every dataset of every task: ${m.bench_n_datasets}. Opens the dataset table.`, tab("datasets")],
      ["Models", m.n_models, `Existing foundation and task-specific models evaluated, as counted in the paper, besides the ${m.main_model}; the handcrafted pipelines and the Dummy and Chance floors are not counted. Models with results per device (all of them): ${m.devices.map((d) => `${d.label} ${d.n_models}`).join(", ")}. Opens the model directory in the documentation.`, docs("models/models.html")],
      ["Participants", k1(m.core_n_participants), `${Math.round(m.core_n_participants).toLocaleString()} participants in NeuralBench's datasets, counted once per dataset: a person in several datasets (e.g. the seven ERP CORE datasets) counts in each. ${src} Opens the data-quantity view.`, tab("quantity")],
      ["Hours of brain data", k1(m.core_n_recording_hours), `${Math.round(m.core_n_recording_hours).toLocaleString()} hours of recordings in NeuralBench's datasets. ${src} Opens the data-quantity view.`, tab("quantity")],
    ];
    const ARROW = { ext: '<svg class="go" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3h8v8M13 3L4 12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
      tab: '<svg class="go" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v10M3.5 8.5L8 13l4.5-4.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>' };
    $("counters").innerHTML = counters.map(([k, v, tip, link]) =>
      `<a class="counter" href="${esc(link.href)}"${link.ext ? docTarget() : ` data-tab="${link.tab}"`} title="${esc(tip)}">` +
      `<div class="num">${v}</div><div class="lab">${k} ${link.ext ? ARROW.ext : ARROW.tab}</div></a>`).join("");
    if ($("counters-ext")) $("counters-ext").innerHTML = `<b>NeuralBench-Extended</b>, every dataset of every task: ${m.bench_n_datasets} datasets, ${k1(m.n_participants_exact)} participants, ${k1(m.n_recording_hours)} hours of brain data.`;
    $("counters").querySelectorAll("a[data-tab]").forEach((a) => (a.onclick = (e) => {
      if (a.dataset.tab === "null") return;  // a plain anchor
      e.preventDefault(); state.exTab = a.dataset.tab;
      try { renderExplore(); } catch (err) { console.error(err); }
      $("explore").scrollIntoView({ behavior: "smooth" });
    }));
    const paper = m.paper_url ? `<a href="${esc(m.paper_url)}" target="_blank" rel="noopener">${ICON.paper}Paper</a>` : `<span class="soon" title="Coming soon: the paper will be linked here once it is on the Meta AI website (then arXiv).">${ICON.paper}Paper</span>`;
    $("hero-links").innerHTML = paper + `<a href="${esc(m.github_url)}" target="_blank" rel="noopener">${ICON.github}GitHub</a>` +
      (embedded() ? "" : `<a href="${esc(m.docs_base)}" target="_blank" rel="noopener">${ICON.docs}Docs</a>`);  // embedded: the docs root is this page
    renderDevStrip();
    $("hero-links").insertAdjacentHTML("afterbegin", `<a class="primary" href="#results-head" id="hero-explore">Explore the results<i class="arr" aria-hidden="true">↓</i></a>`);
    $("hero-explore").onclick = (e) => { e.preventDefault(); $("results-head").scrollIntoView({ behavior: "smooth" }); };
    // the same button follows the reader down the page until the results are in view
    const toRes = $("to-results");
    if (toRes) {
      toRes.onclick = (e) => { e.preventDefault(); $("results-head").scrollIntoView({ behavior: "smooth" }); };
      // the reader's view in page coordinates: the window, or (in an iframe as tall as the page, which never scrolls)
      // the part of the page the outer page shows, from an IntersectionObserver with fine thresholds
      let view = null;
      const follow = () => {
        const top = view ? view[0] : window.scrollY, h = view ? view[1] - view[0] : window.innerHeight;
        const hb = $("hero-explore") ? $("hero-explore").getBoundingClientRect().bottom + window.scrollY : 0;
        const rt = $("results-head").getBoundingClientRect().top + window.scrollY;
        toRes.hidden = !(hb < top && rt > top + h * 0.55);
        if (view) {
          toRes.style.position = "absolute"; toRes.style.bottom = "auto";
          const op = toRes.offsetParent, opTop = op && op !== document.body && op !== document.documentElement ? op.getBoundingClientRect().top + window.scrollY : 0;
          toRes.style.top = `${Math.round(view[1] - opTop - toRes.offsetHeight - 18)}px`;
        }
      };
      window.addEventListener("scroll", follow, { passive: true });
      window.addEventListener("resize", follow);
      if (window.self !== window.top && "IntersectionObserver" in window) {
        // thin sentinels down the page: the ones the outer page shows give the reader's view (an element as tall as
        // the page keeps the same visible share while the outer page scrolls, so it would not report)
        const seen = new Map();
        const io = new IntersectionObserver((ents) => {
          ents.forEach((e) => { if (e.isIntersecting) seen.set(e.target, e.intersectionRect); else seen.delete(e.target); });
          const tall = document.documentElement.scrollHeight <= window.innerHeight + 4;  // the iframe shows the whole page
          const rs = [...seen.values()];
          view = tall && rs.length ? [Math.min(...rs.map((r) => r.top)) + window.scrollY, Math.max(...rs.map((r) => r.bottom)) + window.scrollY] : null;
          if (!view) { toRes.style.position = ""; toRes.style.top = ""; toRes.style.bottom = ""; }
          follow();
        }, { threshold: [0, 0.25, 0.5, 0.75, 1] });
        let box = null;
        const lay = () => {
          if (box) box.style.display = "none";  // measured without the sentinels, which must never lengthen the page
          const H = document.documentElement.scrollHeight, step = 40;
          if (box) box.style.display = "";
          if (box && box._h === H) return;
          if (box) { box.querySelectorAll("i").forEach((x) => io.unobserve(x)); box.remove(); seen.clear(); }
          box = document.createElement("div");
          box.setAttribute("aria-hidden", "true");
          box.style.cssText = `position:absolute;left:0;top:0;width:1px;height:${H}px;pointer-events:none;overflow:hidden;z-index:-1`;
          for (let y = 0; y < H; y += step) { const x = document.createElement("i"); x.style.cssText = `position:absolute;left:0;top:${y}px;width:1px;height:${Math.min(step, H - y)}px;display:block`; box.appendChild(x); }
          box._h = H;
          document.body.appendChild(box);
          box.querySelectorAll("i").forEach((x) => io.observe(x));
        };
        lay();
        if ("ResizeObserver" in window) new ResizeObserver(() => lay()).observe(document.documentElement);
      }
      follow();
    }
    // the highlights' first lines and their link to the explorer
    if ($("blog-lede")) $("blog-lede").innerHTML = "NeuralBench evaluates every brain model the same way on every task of a device: the same data splits, metrics, " +
      "read-out and hyperparameters. Its main results in two figures; click any part of them to open the full results below.";
    if (FEATURED()) $("hero-links").insertAdjacentHTML("beforeend", `<span class="soon" title="Coming soon: Universal Brain Model's weights, released with the paper.">${ICON.paper}Weights</span>`);
    $("hero-links").querySelectorAll(".soon").forEach((x) => {
      x.setAttribute("aria-disabled", "true");
      if (!x.querySelector(".soon-tag")) x.insertAdjacentHTML("beforeend", `<em class="soon-tag">soon</em>`);
    });
    $("pip-copy").onclick = () => copyText($("pip-cmd").textContent, $("pip-copy"));
    // the paper's model, one line under the call to action, linking to its section
    const fm = (D.leaderboards[m.default_adaptation] || []).find((r) => r.name === "Universal Brain Model");
    const firsts = fm ? DEVIDS.filter((d) => fm.device_global[d] && fm.device_global[d].rank === 1) : [];
    const call = $("feat-callout");
    if (call && fm && FEATURED()) {
      call.hidden = false;
      call.innerHTML = `<span class="badge">New</span><span>${nameHtml("Universal Brain Model")}: one foundation model for ${DEVIDS.map((d) => DEVLBL[d]).join(", ").replace(/, ([^,]*)$/, " and $1")}, ` +
        `first on ${firsts.length === DEVIDS.length ? `all ${DEVIDS.length}` : `${firsts.length} of ${DEVIDS.length}`} device scores. <span class="go2">What makes it work ↓</span></span>`;
      call.onclick = (e) => { e.preventDefault(); ($("feat-sec") && !$("feat-sec").hidden ? $("feat-sec") : $("results-table")).scrollIntoView({ behavior: "smooth" }); };
    }
    $("scores-link").href = m.docs_base + "benchmark.html#scores";
    if (embedded()) { $("scores-link").removeAttribute("target"); } else { $("scores-link").target = "_blank"; $("scores-link").rel = "noopener"; }
  }
  function renderDevStrip() {
    const ds = $("devstrip");
    if (!ds) return;
    ds.innerHTML = DEVIDS.map((d) => {
      const dv = D.meta.devices.find((x) => x.id === d) || {};
      return `<a href="#results-head" data-d="${d}" title="${esc(`${DEVLBL[d]}: ${dv.n_tasks} scored tasks on ${dv.n_datasets_core} datasets (NeuralBench-Extended: ${dv.n_datasets}), ${dv.n_models} models. Opens its leaderboard.`)}">` +
        `${bustImg(d, "ds-bust")}<b style="color:${devInk(d)}">${DEVLBL[d]}</b><small>${dv.n_datasets_core} datasets</small></a>`;
    }).join("");
    ds.querySelectorAll("a[data-d]").forEach((a) => (a.onclick = (e) => {
      e.preventDefault(); state.device = a.dataset.d; state.lbView = "rank"; update(); $("results-head").scrollIntoView({ behavior: "smooth" });
    }));
  }
  // ------------------------------------------------------------------ downloads (Epoch-style open data; Brain-Score's
  // citations of the current view)
  const csvCell = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const toCsv = (rows) => rows.map((r) => r.map(csvCell).join(",")).join("\n") + "\n";
  function saveFile(name, text, mime) {
    const url = URL.createObjectURL(new Blob([text], { type: mime }));
    const a = document.createElement("a");
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  const r2 = (x) => (x === null || x === undefined ? null : Math.round(100 * x * 100) / 100);  // 0-1 -> points, 2 decimals
  function scoresPerTaskCsv() {
    const tasks = Object.fromEntries(D.tasks.map((t) => [t.id, t]));
    const rows = [["device", "task", "category", "dataset", "metric", "higher_is_better", "adaptation", "model", "model_type", "score_points", "score_sd_points", "metric_mean", "metric_sd"]];
    Object.entries(D.scores).forEach(([a, byTask]) => Object.entries(byTask).forEach(([tid, byModel]) => {
      const t = tasks[tid];
      Object.entries(byModel).forEach(([m, v]) => rows.push([t.device, t.task, t.category, t.dataset, t.metric, t.higher_is_better, a, m, FAMLBL[FAMILY[m]] || "", r2(v[0]), r2(v[1]), v[2], v[3]]));
    }));
    return toCsv(rows);
  }
  function categoryScoresCsv() {
    const rows = [["adaptation", "device", "model", "model_type", "category", "score_points", "score_sd_points", "n_tasks", "n_tasks_total", "rank", "rank_lo", "rank_hi", "score_lo", "score_hi"]];
    Object.entries(D.table.scores).forEach(([a, byDev]) => Object.entries(byDev).forEach(([d, byModel]) => Object.entries(byModel).forEach(([m, cats]) => {
      const g = (((D.leaderboards[a] || []).find((r) => r.name === m) || {}).device_global || {})[d];
      Object.entries(cats).forEach(([c, v]) => {
        const glob = c === "Global";
        rows.push([a, d, m, FAMLBL[FAMILY[m]] || "", glob ? nbScore(d) : c, v[0], v[1], v[2], v[3],
          glob && g ? g.rank : null, glob && g ? g.rank_lo : null, glob && g ? g.rank_hi : null, glob && g ? r2(g.lo) : null, glob && g ? r2(g.hi) : null]);
      });
    })));
    return toCsv(rows);
  }
  function resultsJson() {
    return JSON.stringify({ about: "NeuralBench results: scores in points (0 = Dummy, 100 = the metric's perfect score), mean of three seeds; NeuralBench suite.",
      results_date: D.meta.results_date, devices: D.meta.devices, adaptations: D.meta.adaptations, tasks: D.tasks, scores_per_task: D.scores,
      category_scores: D.table.scores, leaderboards: D.leaderboards }, null, 1);
  }
  // BibTeX of what the view shows: the datasets of the devices shown and the models shown (filter bar)
  function viewBibtex() {
    const devs = activeDevices();
    const ds = (D.datasets_table || []).filter((r) => r.devices.some((d) => devs.includes(d)));
    const ms = Object.entries(D.models).filter(([m, md]) => famOK(m) && md.devices.some((d) => devs.includes(d)));
    const keyOf = (b) => (b.match(/@\w+\s*\{\s*([^,\s]+)/) || [])[1];
    const seen = new Set(), out = [`% NeuralBench: citations of the ${devs.map((d) => DEVLBL[d]).join(", ")} datasets and models in view (${D.meta.results_date || ""})`];
    const add = (b) => { const k = keyOf(b); if (k && seen.has(k)) return; seen.add(k); out.push(b); };
    out.push("", "% ---- Datasets");
    ds.filter((r) => r.bibtex).forEach((r) => add(r.bibtex));
    const noDs = ds.filter((r) => !r.bibtex).map((r) => r.name);
    out.push("", "% ---- Models");
    ms.filter(([, md]) => md.bibtex).forEach(([, md]) => add(md.bibtex));
    const noMs = ms.filter(([, md]) => !md.bibtex && md.family !== "baseline").map(([m]) => m);
    if (noDs.length || noMs.length) out.push("", `% No BibTeX entry for: ${[...noDs, ...noMs].join(", ")}`);
    return out.join("\n") + "\n";
  }
  const DOWNLOADS = [
    ["Scores per task (CSV)", "neuralbench_scores_per_task.csv", "text/csv", scoresPerTaskCsv, "Every model's score on every task, for every adaptation strategy: points, sd over seeds, raw metric"],
    ["Device and category scores (CSV)", "neuralbench_category_scores.csv", "text/csv", categoryScoresCsv, "NB-<device> and category scores per adaptation, with ranks and 95% intervals"],
    ["All results (JSON)", "neuralbench_results.json", "application/json", resultsJson, "Tasks, per-task scores, category scores and rankings"],
    ["BibTeX of the view", "neuralbench_citations.bib", "application/x-bibtex", viewBibtex, "Citations of the datasets and models of the devices and model types in view (filter bar)"],
  ];
  function downloadButtons(cls) {
    return DOWNLOADS.map(([lbl, , , , tip], i) => `<button type="button" class="${cls}" data-dl="${i}" title="${esc(tip.replace("NB-<device>", "NB-EEG, NB-MEG, …"))}">${lbl}</button>`).join("");
  }
  function bindDownloads(root) {
    root.querySelectorAll("[data-dl]").forEach((b) => (b.onclick = () => { const [, name, mime, make] = DOWNLOADS[+b.dataset.dl]; saveFile(name, make(), mime); }));
  }
  function renderUse() {
    // the docs' start page in the page: the quickstart, the documentation's main pages, the downloads
    const m = D.meta, go = (path) => `href="${esc(m.docs_base + path)}"${docTarget()}`;
    const cards = [
      ["Quickstart", "The command line, the Python API and your own model, one tutorial each.", "auto_examples/quickstart/index.html", "M13 2L3 14h9l-1 8 10-12h-9l1-8z"],
      ["The benchmark", "Devices, the NeuralBench, Extended and Lite suites, scores and adaptation.", "benchmark.html", "M18 20V10M12 20V4M6 20v-6"],
      ["Tasks", "One page per task: dataset, target, metric, split and configuration.", "tasks/tasks.html", "M9 6h11M9 12h11M9 18h11M4 6h.01M4 12h.01M4 18h.01"],
      ["Models", "Foundation and task-specific models by device, with their pretraining data and configuration.", "models/models.html", "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5"],
      ["Running the benchmark", "Every task of a device on SLURM: datasets, models and compute.", "run_benchmark.html", "M3 3h18v7H3zM3 14h18v7H3zM7 6.5h.01M7 17.5h.01"],
      ["Tutorials", "Read the results, add a task or a model, customize training.", "auto_examples/guides/index.html", "M2 4h6a4 4 0 014 4v13a3 3 0 00-3-3H2zM22 4h-6a4 4 0 00-4 4v13a3 3 0 013-3h7z"],
    ];
    const h2 = $("use").querySelector("h2"), logo = document.querySelector("header.hero .nb-logo");
    if (h2 && logo && !h2.querySelector(".nb-logo")) {
      const num = h2.querySelector(".h-num");
      h2.textContent = "Use ";
      if (num) h2.prepend(num);
      const l = logo.cloneNode(true);
      l.removeAttribute("id");
      h2.appendChild(l);
      h2.setAttribute("aria-label", "Use NeuralBench");
    }
    const ic = (d) => `<svg class="use-ic" viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
    $("use-cards").innerHTML = cards.map(([title, d, path, icon]) => `<a class="use-card" ${go(path)}><b>${ic(icon)}${title}</b><span>${d}</span></a>`).join("") +
      `<div class="use-card use-dl"><b>${ic("M12 4v11M7 10l5 5 5-5M5 20h14")}Download the results</b><span>Scores per task and per category, with ranks, for every device and adaptation strategy; and the citations of the datasets and models in view.</span><div class="dl-row">${downloadButtons("dl-btn")}</div></div>`;
    bindDownloads($("use-cards"));
    // the documentation links of the text, and the copy buttons of the code blocks
    const ext = docTarget();
    document.querySelectorAll("#use a[data-doc]").forEach((a) => { a.href = m.docs_base + a.dataset.doc; if (ext) { a.target = "_blank"; a.rel = "noopener"; } });
    document.querySelectorAll(".nb-code button.copy[data-copy]").forEach((b) => (b.onclick = () => copyText($(b.dataset.copy).textContent, b)));
  }
  const SIZE_LABEL = { datasets: "datasets", n_subjects: "subjects", n_recordings: "recordings", hours_est: "recording hours (est.)", tasks: "tasks" };
  function renderSunburst() {
    // rings: device -> category -> task -> dataset, two at a time (device and category from the top);
    // a dataset leaf opens its task's page in the docs
    const m = D.meta, key = $("sb-size").value;
    const dsInfo = Object.fromEntries((D.datasets_table || []).map((r) => [r.name, r]));
    const dsVal = (c, ds) => (key === "tasks" ? 1 / c.datasets.length : key === "datasets" ? 1 : (dsInfo[ds] || {})[key] || 0);
    const known = D.coverage.flatMap((c) => c.datasets.map((ds) => dsVal(c, ds))).filter((v) => v);
    const eps = known.length ? median(known) * 0.03 : 1;
    const ids = [], labels = [], parents = [], values = [], colors = [], hover = [], info = {}, cnt = {};
    // the corpus: Extended (every dataset of every task), NeuralBench (each task's primary dataset) or Lite (the Lite suites)
    const tier = ["full", "core", "lite"].includes(state.sbTier) ? state.sbTier : "core";
    const liteOf = (d) => new Set((((D.corpora || {})[d] || {}).lite || { items: [] }).items.map(([t, ds]) => `${t}|${ds}`));
    const tierDs = (c) => (tier === "full" ? c.datasets : tier === "core" ? c.datasets.filter((ds) => ds === c.core) : c.datasets.filter((ds) => liteOf(c.device).has(`${c.task}|${ds}`)));
    const HRS = (D.structure || {}).hours || {};
    // a whole device or the whole benchmark: NeuralBench's and Extended's counts as the headline (and the paper) count them
    const ST = tier === "lite" ? null : (D.structure || {})[tier];
    const asHeadline = (id, s) => { if (s && cnt[id]) Object.assign(cnt[id], { datasets: s.datasets, hours: s.hours }); };
    // a selection's counts: tasks, distinct datasets and their recording hours (each dataset once)
    const addCnt = (id, label, items) => {
      const keys = new Set(items.flatMap((c) => c.datasets.map((ds) => `${c.device}/${ds}`)));
      cnt[id] = { label, tasks: items.length, datasets: keys.size, hours: [...keys].reduce((a, k) => a + (HRS[k] || 0), 0) };
    };
    const TIER_INFO = { full: "Extended: every dataset of every task.", core: "NeuralBench: each task's primary dataset, the benchmark scored on this page.", lite: "Lite: one dataset per task category, chosen to rank models as Extended does, for quick runs (no fNIRS suite yet)." };
    if ($("sb-tierinfo")) $("sb-tierinfo").textContent = TIER_INFO[tier];
    const segT = $("sb-tier");
    if (segT) {
      segT.innerHTML = [["lite", "Lite"], ["core", "NeuralBench"], ["full", "Extended"]].map(([k, l]) => `<button type="button" class="seg${k === tier ? " on" : ""}" data-k="${k}" title="${{ full: "Every dataset of every task", core: "Each task's primary dataset: the scores on this page", lite: "The Lite suites: one dataset per task category (no fNIRS suite)" }[k]}">${l}</button>`).join("");
      segT.querySelectorAll("button").forEach((b) => (b.onclick = () => { state.sbTier = b.dataset.k === "core" ? undefined : b.dataset.k; scheduleHash(); renderSunburst(); }));
    }
    const fmtv = (v) => (v ? Math.round(v).toLocaleString() : "n/a");
    let missing = 0;
    const allTasks = [], allDs = new Set();
    DEVIDS.forEach((d) => {
      const dv = m.devices.find((x) => x.id === d);
      const devItems = D.coverage.filter((c) => c.device === d).map((c) => ({ ...c, datasets: tierDs(c) })).filter((c) => c.datasets.length);
      if (!devItems.length) return;
      addCnt(d, DEVLBL[d], devItems);
      asHeadline(d, ST && (ST.per_device || {})[d]);
      allTasks.push(...devItems); devItems.forEach((c) => c.datasets.forEach((ds) => allDs.add(ds)));
      const nDs = new Set(devItems.flatMap((c) => c.datasets)).size;
      ids.push(d); labels.push(DEVLBL[d]); parents.push(""); values.push(0); colors.push(ringShade(DEVCOL[d], 0));
      hover.push(`<b>${DEVLBL[d]}</b><br>${devItems.length} tasks, ${nDs} datasets, ${dv.n_models} models with results`);
      info[d] = `<b>${DEVLBL[d]}</b>: <a href="${esc(m.docs_base)}tasks/${d}/index.html"${docTarget()}>its tasks in the docs ↗</a>`;
      [...new Set(devItems.map((c) => c.category))].forEach((cat) => {
        const cid = `${d}/${cat}`;
        const items = devItems.filter((c) => c.category === cat);
        addCnt(cid, `${DEVLBL[d]}, ${cat}`, items);
        ids.push(cid); labels.push(cat); parents.push(d); values.push(0); colors.push(ringShade(DEVCOL[d], 1));
        hover.push(`<b>${esc(cat)}</b> (${DEVLBL[d]})<br>${items.length} tasks: ${items.map((c) => esc(prettyTask(c.task))).join(", ")}`);
        info[cid] = `<b>${esc(cat)}</b> (${DEVLBL[d]}): ${items.map((c) => `<a href="${esc(m.docs_base + c.doc)}"${docTarget()}>${esc(prettyTask(c.task))}</a>`).join(", ")}`;
        items.forEach((c) => {
          const tid = `${cid}/${c.task}`, url = m.docs_base + c.doc, name = prettyTask(c.task);
          addCnt(tid, `${DEVLBL[d]}, ${name}`, [c]);
          ids.push(tid); labels.push(name); parents.push(cid); values.push(0); colors.push(ringShade(DEVCOL[d], 2));
          hover.push(`<b>${esc(name)}</b> (${DEVLBL[d]}, ${esc(cat)})<br>${c.datasets.length} dataset(s)${c.has_results ? "" : "<br><i>No results</i>"}<br><i>Click to see its datasets</i>`);
          const rows = c.datasets.map((ds) => { const r = dsInfo[ds] || {}; return `<tr><td>${ds === c.core ? "<b>" + esc(ds) + "</b> (default)" : esc(ds)}</td><td class="num">${fmtv(r.n_subjects)}</td><td class="num">${fmtv(r.n_recordings)}</td><td class="num">${r.hours_est ? "~" + fmtv(r.hours_est) : "n/a"}</td></tr>`; }).join("");
          info[tid] = `<b>${esc(name)}</b> (${DEVLBL[d]}, ${esc(cat)}), <a href="${esc(url)}"${docTarget()}>${c.has_page ? "task page" : DEVLBL[d] + " task list"} in the docs ↗</a>` +
            (D.tasks.some((x) => x.id === `${d}/${c.task}`) ? `, <button type="button" class="linkbtn" data-task="${d}/${c.task}">scores and brain maps →</button>` : "") +
            `<table class="sb-ds"><thead><tr><th>Dataset</th><th class="num">Subjects</th><th class="num">Recordings</th><th class="num">Hours</th></tr></thead><tbody>${rows}</tbody></table>`;
          c.datasets.forEach((ds) => {
            const v = dsVal(c, ds);
            if (!v) missing++;
            const r = dsInfo[ds] || {};
            ids.push(`${tid}/${ds}`); labels.push(ds); parents.push(tid); values.push(v || eps); colors.push(ringShade(DEVCOL[d], 2));
            hover.push(`<b>${esc(ds)}</b>${ds === c.core ? " (default dataset)" : ""}<br>${esc(name)} (${DEVLBL[d]})<br>${fmtv(r.n_subjects)} subjects, ${fmtv(r.n_recordings)} recordings, ${r.hours_est ? "~" + fmtv(r.hours_est) + " h" : "hours n/a"}<br><i>Click to open the task page</i>`);
            info[`${tid}/${ds}`] = { url };
          });
        });
      });
    });
    const el = $("sunburst");
    plot(el, [{
      type: "sunburst", ids, labels, parents, values, branchvalues: "remainder", maxdepth: 2,
      marker: { colors, line: { color: T.bg, width: 1 } }, hoverinfo: "none",
      insidetextorientation: "auto", textfont: { size: 11, color: colors.map(textOn) },
    }], { margin: { l: 0, r: 0, t: 0, b: 0 }, height: Math.round(Math.max(360, Math.min(540, (el.clientWidth || 800) * 0.8, (window.innerHeight || 900) - 280))) });
    el._nbInfo = info;
    // the side panel's counts: the selection (the whole corpus at first), the hovered slice while hovering
    addCnt("", { full: "NeuralBench Extended", core: "NeuralBench", lite: "NeuralBench Lite" }[tier], allTasks);
    asHeadline("", ST);
    el._nbCnt = cnt;
    el._nbSel = "";
    const showCnt = (id) => {
      const c = el._nbCnt[id] || el._nbCnt[""], box = $("sb-counts");
      if (!box || !c) return;
      const k1 = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)}k` : `${Math.round(x)}`);
      box.innerHTML = [[fmtN(c.tasks), c.tasks === 1 ? "Device-task" : "Device-tasks"], [fmtN(c.datasets), c.datasets === 1 ? "Dataset" : "Datasets"], [k1(c.hours), "Hours"]]
        .map(([v, l]) => `<div class="counter"><div class="num">${v}</div><div class="lab">${l}</div></div>`).join("");
      box.title = c.label;
    };
    el._nbShow = showCnt;
    showCnt("");
    if (!el._nbHoverBound && el.on) {
      el.on("plotly_hover", (ev) => { const pt = ev && ev.points && ev.points[0]; if (pt) el._nbShow(String(pt.id).split("/").slice(0, 3).join("/")); });
      el.on("plotly_unhover", () => el._nbShow(el._nbSel));
      el._nbHoverBound = true;
    }
    if (!el._nbClickBound && el.on) {
      el.on("plotly_sunburstclick", (ev) => {
        const pt = ev && ev.points && ev.points[0];
        const x = pt && el._nbInfo[pt.id];
        if (x && x.url) { openDoc(x.url); return false; }  // dataset leaf: its task's doc page
        // zoom (default) and show the node's links; clicking the center zooms back out
        const back = pt && pt.entry === pt.id && pt.parent;
        $("sb-info").innerHTML = back ? (el._nbInfo[pt.parent] || "") : (x || "");
        el._nbSel = back ? (pt.parent || "") : pt && el._nbCnt[pt.id] ? pt.id : "";
        if (pt && pt.entry === pt.id && !pt.parent) el._nbSel = "";
        el._nbShow(el._nbSel);
        return true;
      });
      el._nbClickBound = true;
    }
    $("sb-info").innerHTML = "";
    $("sb-hint").innerHTML = "Click a device to see its task categories, a category to see its tasks, a task to list its datasets (with a link to its page in the docs), a dataset to open its task's page; click the center to zoom out." +
      (missing && key !== "tasks" && key !== "datasets" ? ` <b>${missing}</b> task-dataset pairs have no ${SIZE_LABEL[key]} and are drawn as thin slices.` : "") +
      (key === "hours_est" ? " Hours are estimated from one recording's length times the number of recordings." : "");
  }

  // ------------------------------------------------------------------ results table (LLM-release style)
  // capability rows: Clean (the sweeps' Lite tasks, undegraded), then one score per sweep, the mean of its
  // normalized scores at two levels (T.capability_levels): the most degraded and a middle one
  const CAP_ROWS = [
    ["clean", "Clean (Lite)", "the tasks of the rows below, undegraded"],
    ["few_shot", "Few-shot", "of the training data"],
    ["snr", "Noise", "SNR"],
    ["spatial", "Sparsity", { eeg: "channels", meg: "sensor sites", ieeg: "contacts", fmri: "of the vertices or parcels", fnirs: "channels" }],
  ];
  const fmtLevel = (key, x) =>
    key === "few_shot" ? `${+(100 * x).toPrecision(3)}%` :
    key === "snr" ? `${x < 0 ? "\u2212" : ""}${Math.abs(x)} dB` :
    x < 1 ? `1/${Math.round(1 / x)}` : `${x}`;
  const capWhat = (d, key, desc) => {
    const what = typeof desc === "string" ? desc : desc[d];
    const lv = ((T_LEVELS()[d] || {})[key]) || [];
    if (key === "clean" || lv.length !== 2) return what;
    const [a, b] = lv.map((x) => fmtLevel(key, x));
    return `mean at ${a} and ${b} ${what}`;
  };
  const T_LEVELS = () => (D.table && D.table.capability_levels) || {};
  // models pretrained on several recording devices: name in their devices' colors
  const pretrainedOn = (m) => DEVIDS.filter((d) => ((D.models[m] || {}).pretrained_on || []).includes(d));
  const evaluatedOn = (m) => DEVIDS.filter((d) => ((D.models[m] || {}).devices || []).includes(d));  // devices with its results
  // several devices: a foundation model pretrained on several devices, wherever it is evaluated (REVE, pretrained on EEG
  // only, is not; EpiNT, pretrained on EEG and iEEG, is)
  const isMulti = (m) => FAMILY[m] === "foundation" && pretrainedOn(m).length >= 2;
  // the same rule in Scaling and the score-against-size figure
  const isMultiPre = isMulti;
  const MULTI_GRAY = () => (T === THEMES.dark ? "#6b7280" : "#a3a8ae");
  // the paper's model-type marks, on every figure: circle, foundation model; star, foundation model evaluated on several
  // devices; square, task-specific model; triangle, handcrafted features (Connectome: fixed fMRI features, as the paper)
  const HANDCRAFTED_PIPELINES = new Set(["Handcrafted", "Connectome"]);
  const typeOf = (m) => (FAMILY[m] === "foundation" ? (isMulti(m) ? "multi" : "foundation")
    : FAMILY[m] === "baseline" || HANDCRAFTED_PIPELINES.has(m) ? "handcrafted" : "task_specific");
  const TYPE_LBL = { foundation: "foundation model", multi: "foundation model pretrained on several devices", task_specific: "task-specific model", handcrafted: "handcrafted features" };
  const TYPE_SYM = { foundation: "circle", multi: "star", task_specific: "square", handcrafted: "triangle-up" };
  function markPath(type, r) {  // an SVG path centered on (0, 0), about r in radius
    const f = (v) => +v.toFixed(2);
    if (type === "foundation") return `M${f(-r)},0a${f(r)},${f(r)} 0 1,0 ${f(2 * r)},0a${f(r)},${f(r)} 0 1,0 ${f(-2 * r)},0Z`;
    if (type === "task_specific") { const a = 0.86 * r; return `M${f(-a)},${f(-a)}h${f(2 * a)}v${f(2 * a)}h${f(-2 * a)}Z`; }
    if (type === "handcrafted") return `M0,${f(-1.12 * r)}L${f(1.02 * r)},${f(0.8 * r)}L${f(-1.02 * r)},${f(0.8 * r)}Z`;
    const pts = [];
    for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + (k * Math.PI) / 5, q = k % 2 ? 0.5 * r : 1.25 * r; pts.push(`${f(q * Math.cos(a))},${f(q * Math.sin(a))}`); }
    return `M${pts.join("L")}Z`;
  }
  const markSvg = (type, col, size = 12) => `<svg class="mk" viewBox="-6.5 -6.5 13 13" width="${size}" height="${size}" aria-hidden="true"><path d="${markPath(type, 5)}" fill="${col}"/></svg>`;
  const typeKey = () => ["foundation", "multi", "task_specific", "handcrafted"].map((t) => `<span class="tkey">${markSvg(t, "var(--muted)")}${TYPE_LBL[t]}</span>`).join("");
  // the paper's artwork (site/media/: tools/paper_media.py): Fig. 1's device heads and the task-category pictograms;
  // a bust that fails to load falls back to the device's dot
  // in the docs the page sits in #nb-landing (its CSS is scoped there, its <main> is div.nb-main): overlays (tooltips,
  // the task card, the lightbox) go inside it so that its styles apply
  const overlayRoot = () => $("nb-landing") || document.body;
  const pageMain = () => document.querySelector("#nb-landing .nb-main") || document.querySelector("main");
  const mediaSrc = (name) => ((window.NB_HERO_MEDIA || {})[`media/${name}`]) || `media/${name}`;
  const bustImg = (d, cls = "") => `<img class="bust ${cls}" src="${mediaSrc(`bust_${d}.webp`)}" alt="" ` +
    `onerror="this.replaceWith(Object.assign(document.createElement('span'),{className:'devdot'}));">`;
  // categories outside the NeuralBench score (Misc, later renamed Signal)
  const UNSCORED = new Set(["Misc", "Signal"]);
  // the paper's pictograms, for the seven task categories and the earlier ones
  const DOMAIN_ICON = { Vision: "cognitive_vision", "Audition & language": "cognitive_language", Motor: "bci", "Executive function": "average_response",
    States: "cognitive_state", Traits: "phenotyping", Signal: "cross_modality",
    "Cognitive (Vision)": "cognitive_vision", "Cognitive (Language)": "cognitive_language", BCI: "bci",
    "Evoked Responses": "average_response", Clinical: "clinical", "Internal State": "cognitive_state", Sleep: "physiological_state",
    Phenotyping: "phenotyping", "Clinical & Phenotyping": "clinical", "Cross-modality": "cross_modality" };
  // absolute URL: a url() in a custom property resolves against the stylesheet that uses it (in the docs, _static/landing/)
  const domIcon = (c) => (DOMAIN_ICON[c] ? `<span class="dom" style="--m:url('${new URL(mediaSrc(`dom_${DOMAIN_ICON[c]}.webp`), document.baseURI).href}')"></span>` : "");
  // the paper's colors for a model: Universal Brain Model in ink, models pretrained on several devices in gray, the others in
  // the device's color
  // the page's profile (build_data.py --profile): "neuralbench" draws every model alike; "featured" features the joint model
  const FEATURED = () => (D && D.meta && D.meta.profile === "featured" ? "Universal Brain Model" : null);
  // the paper's leaderboard: a light tint of the device color; foundation models pretrained on several devices in gray
  const barCol = (name, d) => (name === FEATURED() ? "var(--feat)" : isMulti(name) ? "var(--multi)" : mixTo(DEVCOL[d], T.bg, 0.45));
  // a long name wraps between its words, and a long hyphenated word after its last hyphen when 3+ letters follow
  // ("Universal Brain Model-" / "EEG"); short ones never ("Brain-OF", "Signal-JEPA", "BrainHarmonix-F")
  const wordHtml = (w) => {
    const i = w.lastIndexOf("-");
    return w.length > 12 && i > 0 && w.length - i - 1 >= 3
      ? `<span class="nw">${esc(w.slice(0, i + 1))}</span><wbr><span class="nw">${esc(w.slice(i + 1))}</span>`
      : `<span class="nw">${esc(w)}</span>`;
  };
  const wordsHtml = (m) => m.split(" ").map(wordHtml).join(" ");
  function nameHtml(m) {
    // every name in the same ink: the pretraining devices are the column heads' dots and the tooltips
    return isMulti(m) ? `<span title="${esc(`Pretrained on ${pretrainedOn(m).map((d) => DEVLBL[d]).join(" + ")}`)}">${wordsHtml(m)}</span>` : wordsHtml(m);
  }
  // in the results table, a foundation model pretrained on several devices has its name in their colors
  function gradHtml(m) {
    if (!isMulti(m)) return wordsHtml(m);
    const c = pretrainedOn(m).map(devInk);
    return `<span class="mdname" style="background-image:linear-gradient(90deg, ${c.join(", ")})" title="${esc(`Pretrained on ${pretrainedOn(m).map((d) => DEVLBL[d]).join(" + ")}`)}">${wordsHtml(m)}</span>`;
  }
  // pretraining-data overlap (the registry's pretraining_overlap, NeuralBench's hatching rule): the device's tasks
  // whose dataset the model saw in pretraining; a hatched-square badge where there is any
  const overlapOf = (m, d) => { const o = (D.models[m] || {}).overlap; return o ? o[d] || [] : null; };
  const OV_ICON = '<svg class="ovi" viewBox="0 0 10 10" aria-hidden="true"><rect x="0.6" y="0.6" width="8.8" height="8.8" fill="none" stroke="currentColor" stroke-width="1.1"/><path d="M0.6 6.4 L6.4 0.6 M3.6 9.4 L9.4 3.6" stroke="currentColor" stroke-width="1.1"/></svg>';
  const nTasksOf = (d) => (D.meta.devices.find((x) => x.id === d) || {}).n_tasks;
  function ovBadge(m, devs) {
    const parts = devs.map((d) => [d, overlapOf(m, d)]).filter(([, o]) => o && o.length);
    if (!parts.length) return "";
    const tip = `${m} was pretrained on the datasets of ${parts.map(([d, o]) => `${o.length} of the ${nTasksOf(d)} ${DEVLBL[d]} tasks (${o.map((tid) => prettyTask(tid.split("/")[1])).join(", ")})`).join("; ")}. Dataset exposure, not necessarily test leakage: its scores on those tasks may be inflated.`;
    return `<span class="ovb" title="${esc(tip)}">${OV_ICON}</span>`;
  }
  // a model's docs page (foundation models), opened like the other doc links
  const modelLink = (m, html) => ((D.models[m] || {}).doc ? `<a class="mlink" href="${esc(D.meta.docs_base + "models/" + D.models[m].doc + ".html")}"${docTarget()}>${html}</a>` : html);
  // results-table column heads: a foundation model's pretraining devices as dots (the registry's pretrain_data, else
  // the devices it is scored on: single-device models are scored on their own device only); none for the others
  const headDevs = (m, scored) => (FAMILY[m] !== "foundation" ? [] : scored);  // the devices it is evaluated on
  const headDots = (devs) => (devs.length ? `<div class="mddots">${devs.map((d) => `<i style="background:${DEVCOL[d]}"></i>`).join("")}</div>` : "");
  // shade of the cells (Color toggle): one accent for every device, darker = higher within the row
  const CELL_ACCENT = { light: "#1e2a44", dark: "#c9d4ea" };
  // device pills leave out the floors (scored 0 or at chance by construction)
  const TABLE_FLOORS = new Set(["Chance", "Dummy"]);
  // the results table leaves these models out (not part of the release's comparison)
  const TABLE_EXCLUDE = [];  // model names (none today)
  const inTable = (m) => !TABLE_EXCLUDE.includes(m);
  // a description line under each row name (a category's tasks, what a capability row measures); off, the row's
  // tooltip still says it
  const ROW_NOTES = false;
  // the authors' own models: treated like every other model (no highlight, no special place), tagged in tooltips only
  const MAIN_MODEL = "Universal Brain Model";
  const isOurs = (m) => m.startsWith(MAIN_MODEL);
  const oursTag = (m) => (isOurs(m) ? ", by the NeuralBench authors" : "");
  const hexA = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a.toFixed(3)})`; };
  const TABLE_TOP = 2;  // best models per device in the default columns
  // a model's mean relative rank over the devices where it is ranked (rank / ranked models; partial entries are not
  // ranked)
  function relRank(m, adapt) {
    const r = (D.leaderboards[adapt || D.meta.default_adaptation] || []).find((x) => x.name === m);
    const g = r ? Object.values(r.device_global).filter((x) => x.rank) : [];
    return g.length ? mean(g.map((x) => x.rank / x.n_ranked)) : Infinity;
  }
  // column order: the models with the most filled rows (devices scored) first, then by mean relative rank
  function byCoverage(cols, S) {
    const filled = (m) => DEVIDS.filter((d) => ((S[d] || {})[m] || {}).Global).length;
    return [...cols].sort((a, b) => filled(b) - filled(a) || relRank(a) - relRank(b) || a.localeCompare(b));
  }
  function tableDefaultModels() {
    // the models pretrained on several devices that have results on two devices or more and the TABLE_TOP best models
    // of each device by its device score (complete results; foundation or task-specific), most filled rows first
    const T = D.table, S = T.scores[D.meta.default_adaptation] || {};
    const all = [...new Set(DEVIDS.flatMap((d) => Object.keys(S[d] || {})))].filter(inTable);
    const has = (m, d) => !!((S[d] || {})[m] || {}).Global;
    const complete = (m, d) => { const g = ((S[d] || {})[m] || {}).Global; return !!g && g[2] === g[3]; };
    const cols = [], add = (m) => { if (m && !cols.includes(m)) cols.push(m); };
    all.filter((m) => isMulti(m) && DEVIDS.filter((d) => has(m, d)).length >= 2).sort((a, b) => a.localeCompare(b)).forEach(add);
    DEVIDS.forEach((d) => all.filter((m) => FAMILY[m] !== "baseline" && complete(m, d))
      .sort((a, b) => S[d][b].Global[0] - S[d][a].Global[0]).slice(0, TABLE_TOP).forEach(add));
    return byCoverage(cols, S);
  }
  function viewModels(view, S) {
    // the columns of a device pill: every model of that device (foundation, task-specific, handcrafted; best
    // NB-<device> score first; partial ones keep their † in the table); Multi-device: every model pretrained on several
    // devices; All devices: the default
    const all = [...new Set(DEVIDS.flatMap((d) => Object.keys(S[d] || {})))].filter(inTable);
    if (view === "multi") return byCoverage(all.filter(isMulti), S);
    if (DEVIDS.includes(view)) return Object.keys(S[view] || {}).filter((m) => inTable(m) && !TABLE_FLOORS.has(m) && S[view][m].Global)
      .sort((a, b) => S[view][b].Global[0] - S[view][a].Global[0]);
    return tableDefaultModels();
  }
  // columns sorted by one row of the table (state.tSort = {d, kind: "cat" | "cap", key}): complete scores first, then
  // partial ones (†), then models without a score in that row; null keeps the selection's order. A device pill sorts
  // by that device's NB-<device> score; All devices and Multi-device (several devices, whose scores are not
  // comparable) keep the selection's order.
  function rowValue(S, cap, sort, m) {
    if (sort.kind === "cap") return ((cap[sort.d] || {}).scores || {})[m]?.[sort.key];
    return ((S[sort.d] || {})[m] || {})[sort.key];
  }
  function sortedCols(cols, S, cap, sort) {
    if (!sort) return cols;
    const rank = (m) => { const v = rowValue(S, cap, sort, m); return !v ? [2, 0] : [v[2] < v[3] ? 1 : 0, -v[0]]; };
    return cols.map((m, i) => [m, rank(m), i]).sort((a, b) => a[1][0] - b[1][0] || a[1][1] - b[1][1] || a[2] - b[2]).map((x) => x[0]);
  }
  const sortLabel = (t) => (t.kind !== "cap" && t.key === "Global" ? nbScore(t.d)
    : `${DEVLBL[t.d]} ${t.kind === "cap" ? CAP_ROWS.find((r) => r[0] === t.key)[1] : t.key}`);
  function rerenderTable() {
    // the table's height changes with the selection: keep the controls where the reader clicked
    const top = $("rt-controls").getBoundingClientRect().top;
    renderResultsTable();
    const shift = $("rt-controls").getBoundingClientRect().top - top;
    if (Math.abs(shift) > 1) window.scrollBy(0, shift);
  }
  function filterPicker() {
    const q = (state.tFilter || "").trim().toLowerCase();
    $("rt-controls").querySelectorAll(".rt-pgroup").forEach((g) => {
      let any = false;
      g.querySelectorAll(".rt-pm").forEach((l) => { const ok = !q || l.dataset.name.includes(q); l.style.display = ok ? "" : "none"; any = any || ok; });
      g.style.display = any ? "" : "none";
    });
  }
  function renderResultsTable() {
    const T = D.table;
    if (!T) return;
    const adapt = state.adapt || D.meta.default_adaptation;
    const S = T.scores[adapt] || {};
    // the rows and columns follow the filter bar's device: one device and its models sorted by its score, or every
    // device (and, ticked, only the models pretrained on several devices)
    const want = state.device !== "all" ? state.device : state.tMulti ? "multi" : "all";
    if (state.tView !== want || !state.tCols) {
      const changed = state.tView !== undefined && state.tView !== want;
      state.tView = want;
      if (changed || !state.tCols) { state.tCols = viewModels(want, S); state.tOpen = {}; state.tSort = DEVIDS.includes(want) ? { d: want, kind: "cat", key: "Global" } : null; }
    }
    if (state.tSort === undefined) state.tSort = null;
    if (state.tFeatured === undefined) state.tFeatured = [];  // no model highlighted by default: a click highlights one
    if (!state.tOpen) state.tOpen = {};
    const view = state.tView, one = DEVIDS.includes(view);
    // a device's categories and capability rows show under its score row when opened; one device alone opens
    const isOpen = (d) => (state.tOpen[d] !== undefined ? state.tOpen[d] : one);
    const isFeat = (m) => state.tFeatured.includes(m);
    const tSort = state.tSort || null;
    const cols = sortedCols(state.tCols.filter((m) => inTable(m) && famOK(m)), S, T.capability, tSort);  // the filter bar's families too
    const isSort = (d, kind, key) => !!tSort && tSort.d === d && tSort.kind === kind && tSort.key === key;
    const sortAttr = (d, kind, key) => ` data-sd="${d}" data-skind="${kind}" data-skey="${esc(key)}"`;
    const sortMark = (d, kind, key) => (isSort(d, kind, key) ? ' <span class="rt-sortmark">▼</span>' : "");
    const devs = DEVIDS.filter((d) => (one ? d === view : true) && (T.categories[d] || []).length);
    // controls
    const ad = D.meta.adaptations.map((a) => `<option value="${a.id}"${a.id === adapt ? " selected" : ""}>${esc(a.label)}${a.id === D.meta.default_adaptation ? " (default)" : ""}</option>`).join("");
    const allModels = [...new Set(DEVIDS.flatMap((d) => Object.keys(S[d] || {})))].filter(inTable);
    const groups = [["foundation", "Foundation models"], ["classic", "Task-specific models"], ["baseline", "Baselines"]];
    const devsOf = (m) => DEVIDS.filter((d) => (S[d] || {})[m] && (S[d][m].Global));
    const picker = groups.map(([f, lbl]) => {
      const ms = allModels.filter((m) => FAMILY[m] === f).sort((a, b) => a.localeCompare(b));
      return ms.length ? `<div class="rt-pgroup"><div class="rt-ph">${lbl}</div><div class="rt-pgrid">${ms.map((m) => `<label class="rt-pm" data-name="${esc(m.toLowerCase())}"><input type="checkbox" data-m="${esc(m)}"${cols.includes(m) ? " checked" : ""}> ${gradHtml(m)} <span class="muted">${devsOf(m).map((d) => DEVLBL[d]).join(", ")}</span></label>`).join("")}</div></div>` : "";
    }).join("");
    const tog = (id, on, lbl, tip) => `<label class="rt-tog" title="${esc(tip)}"><input type="checkbox" id="${id}"${on ? " checked" : ""}> ${lbl}</label>`;
    $("rt-controls").innerHTML = `<span id="rt-pills"></span>` +
      `<details class="rt-pick" id="rt-pick"${state.tPickOpen ? " open" : ""}><summary>Models (${cols.length})</summary><div class="rt-panel">` +
      `<div class="rt-pactions"><input type="search" id="rt-filter" class="rt-filter" placeholder="Type to filter models" value="${esc(state.tFilter || "")}"> <button type="button" class="linkbtn" id="rt-reset">Reset to the default selection</button></div>${picker}</div></details>` +
      (state.device === "all" ? tog("rt-multi", state.tMulti, "Only models pretrained on several devices", "Show only the foundation models pretrained on several devices") : "") +
      tog("rt-sd", state.tSd, "± sd", "Show the standard deviation over seeds next to each score") +
      tog("rt-color", state.tColor, "Color", "Shade each cell by its score within the row (darker = higher)") +
      `<span class="rt-expand"><button type="button" class="linkbtn" id="rt-openall">Expand all</button> <button type="button" class="linkbtn" id="rt-closeall">Collapse all</button></span>` +

      (tSort ? `<span class="rt-sortinfo">Columns sorted by <b>${esc(sortLabel(tSort))}</b> <button type="button" class="linkbtn" id="rt-unsort">selection order</button></span>` : "");
    if ($("rt-multi")) $("rt-multi").onchange = (e) => { state.tMulti = e.target.checked || undefined; rerenderTable(); };

    $("rt-sd").onchange = (e) => { state.tSd = e.target.checked; rerenderTable(); };
    $("rt-color").onchange = (e) => { state.tColor = e.target.checked; rerenderTable(); };
    $("rt-openall").onclick = () => { devs.forEach((d) => (state.tOpen[d] = true)); rerenderTable(); };
    $("rt-closeall").onclick = () => { devs.forEach((d) => (state.tOpen[d] = false)); rerenderTable(); };
    $("rt-pick").ontoggle = (e) => { state.tPickOpen = e.target.open; if (e.target.open) $("rt-filter").focus(); };
    if (!document._nbPickClose) {  // the model picker closes on a click outside it or on Esc
      const close = () => { const el = $("rt-pick"); if (el && el.open) { el.open = false; state.tPickOpen = false; } };
      document.addEventListener("click", (e) => { const el = $("rt-pick"); if (el && el.open && !el.contains(e.target)) close(); });
      document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
      document._nbPickClose = true;
    }
    $("rt-filter").oninput = (e) => { state.tFilter = e.target.value; filterPicker(); };
    filterPicker();
    $("rt-reset").onclick = (e) => { e.preventDefault(); state.tView = "all"; state.tCols = null; state.tSort = null; state.tOpen = {}; rerenderTable(); };
    if ($("rt-unsort")) $("rt-unsort").onclick = () => { state.tSort = null; rerenderTable(); };
    $("rt-controls").querySelectorAll("input[data-m]").forEach((c) => (c.onchange = () => {
      const m = c.dataset.m;
      state.tCols = c.checked ? [...state.tCols, m] : state.tCols.filter((x) => x !== m);
      rerenderTable();
    }));
    if (!cols.length) {  // every column's family is off in the filter bar
      $("rt-table").innerHTML = `<tbody><tr><td class="empty">No model to show: the filter bar hides the families of every model in this table. Turn a family back on above, or add models with Models.</td></tr></tbody>`;
      $("rt-take").innerHTML = "";
      return;
    }
    // header
    const headTip = (m) => { const ds = headDevs(m, devsOf(m)); return `${m}${oursTag(m)}: ${FAMILY[m] === "foundation" ? `Foundation model evaluated on ${ds.map((d) => DEVLBL[d]).join(" + ")}` : FAMLBL[FAMILY[m]] === "Task-specific" ? "Task-specific model (trained from scratch on each task)" : "Baseline"}. Click to highlight this column`; };
    let html = `<thead><tr><th class="rt-corner">Benchmark</th>${cols.map((m) => `<th class="rt-model${isFeat(m) ? " rt-feat" : ""}" data-m="${esc(m)}" title="${esc(headTip(m))}"><div class="rt-mhead"><div class="rt-mname">${gradHtml(m)}</div><div class="rt-mmarks">${headDots(headDevs(m, devsOf(m)))}</div></div></th>`).join("")}</tr></thead><tbody>`;
    // cells: optional ± sd (seeds) and a shade within the row (one accent for all devices)
    const shade = (vals, d) => {
      const xs = vals.filter(Boolean).map((v) => v[0]), lo = Math.min(...xs), hi = Math.max(...xs);
      const dark = T === THEMES.dark, acc = dark ? CELL_ACCENT.dark : CELL_ACCENT.light;
      return (v) => (state.tColor && v && xs.length > 1 ? ` style="background-color:${hexA(acc, 0.03 + (dark ? 0.22 : 0.27) * (hi > lo ? (v[0] - lo) / (hi - lo) : 1))}"` : "");
    };
    const cell = (v, ctx, isBest, m, sh) => {
      if (!v) return `<td class="rt-na${isFeat(m) ? " rt-feat" : ""}" title="${esc(`${m}: not evaluated on ${ctx}`)}">—</td>`;
      const [mean, sd, n, nt] = v, partial = n < nt;
      const tip = `${m} on ${ctx}: ${mean.toFixed(1)}${sd !== null ? " ± " + sd.toFixed(1) : ""} (${n}/${nt} tasks)`;
      const sdHtml = state.tSd && sd !== null && sd !== undefined ? `<span class="rt-sd">±${sd.toFixed(1)}</span>` : "";
      return `<td class="rt-v${isBest ? " rt-best" : ""}${isFeat(m) ? " rt-feat" : ""}"${sh(v)} title="${esc(tip)}"><div class="rt-num">${mean.toFixed(1)}${partial ? "<sup>†</sup>" : ""}${sdHtml}</div>${partial ? `<div class="rt-csub">${n}/${nt} tasks</div>` : ""}</td>`;
    };
    const bestOf = (vals) => {
      const ok = vals.map((v, i) => [v, i]).filter(([v]) => v && v[2] === v[3]);
      return ok.length > 1 ? ok.sort((a, b) => b[0][0] - a[0][0])[0][1] : -1;
    };
    const valueRow = (cls, label, vals, ctx, d) => {
      const b = bestOf(vals), sh = shade(vals, d);
      return `<tr class="${cls}">${label}${vals.map((v, i) => cell(v, ctx, i === b, cols[i], sh)).join("")}</tr>`;
    };
    devs.forEach((d) => {
      const cats = T.categories[d];
      const open = isOpen(d);
      const gv = cols.map((m) => ((S[d] || {})[m] || {}).Global);
      const sortBtn = `<button type="button" class="rt-sortbtn${isSort(d, "cat", "Global") ? " on" : ""}"${sortAttr(d, "cat", "Global")} title="Sort the columns by the ${nbScore(d)}">${isSort(d, "cat", "Global") ? "▼" : "⇅"}</button>`;
      html += valueRow(`rt-global${open ? " rt-open" : ""}`,
        `<td class="rt-label rt-toggle" data-dev="${d}" title="${open ? "Hide" : "Show"} the ${DEVLBL[d]} task categories and capability scores"><div class="rt-name"><span class="rt-caret">${open ? "▾" : "▸"}</span>${bustImg(d, "rt-bust")}<span style="color:${devInk(d)}">${nbScore(d)}</span>${sortBtn}</div>${ROW_NOTES ? `<div class="rt-sub">mean over ${cats.length} task categories</div>` : ""}</td>`,
        gv, `the ${nbScore(d)}`, d);
      if (!open) return;
      cats.forEach((c) => {
        const tobjs = D.tasks.filter((t) => t.device === d && t.category === c);
        const tasks = tobjs.map((t) => prettyTask(t.task));
        const tl = `${tasks.length} task${tasks.length > 1 ? "s" : ""}: ${tasks.join(", ")}`;
        const ck = `${d}/${c}`, copen = !!(state.tCatOpen || {})[ck];
        const csort = `<button type="button" class="rt-sortbtn${isSort(d, "cat", c) ? " on" : ""}"${sortAttr(d, "cat", c)} title="Sort the columns by this category">${isSort(d, "cat", c) ? "▼" : "⇅"}</button>`;
        html += valueRow(`rt-cat${copen ? " rt-copen" : ""}`,
          `<td class="rt-label rt-cattoggle${isSort(d, "cat", c) ? " rt-sorted" : ""}" data-ck="${esc(ck)}" title="${esc(`${tl}\nClick to ${copen ? "hide" : "show"} its tasks`)}"><div class="rt-name"><span class="rt-caret">${copen ? "▾" : "▸"}</span>${domIcon(c)}${esc(c)}${csort}</div>${ROW_NOTES ? `<div class="rt-sub">${esc(tl.length > 70 ? tl.slice(0, 68) + "…" : tl)}</div>` : ""}</td>`,
          cols.map((m) => ((S[d] || {})[m] || {})[c]), `${c} (${DEVLBL[d]})`, d);
        if (!copen) return;
        const TS = D.scores[adapt] || {};
        tobjs.forEach((t) => {
          const raw = cols.map((m) => ((TS[t.id] || {})[m]) || null);
          const vals = raw.map((v) => (v && v[0] !== null ? [100 * Math.max(0, v[0]), v[1] !== null && v[1] !== undefined ? 100 * v[1] : null, 1, 1] : null));
          let row = valueRow("rt-task", `<td class="rt-label rt-tasklbl" title="${esc(`${prettyTask(t.task)} (${DEVLBL[d]}): each model's score on the task (0 = Dummy, 100 = perfect; below the Dummy counts as 0)`)}"><div class="rt-name"><button type="button" class="linkbtn" data-task="${esc(t.id)}">${esc(prettyTask(t.task))}</button></div></td>`, vals, `${prettyTask(t.task)} (${DEVLBL[d]})`, d);
          // below the Dummy: 0, as in the score, with the unclipped value in the cell's tooltip
          raw.forEach((v, i) => { if (v && v[0] < 0) row = row.replace(`title="${esc(`${cols[i]} on ${prettyTask(t.task)} (${DEVLBL[d]}): `)}`, `data-below="1" title="${esc(`${cols[i]} on ${prettyTask(t.task)} (${DEVLBL[d]}): below the Dummy (${fmt(100 * v[0], 1)}), counted as 0. `)}`); });
          html += row;
        });
      });
      // capability rows: another protocol (Lite tasks, frozen encoders, degraded inputs), set apart by a header and a hatch
      const cap = (T.capability[d] || {}).scores || {};
      html += `<tr class="rt-caphead"><td class="rt-label"><div class="rt-name">Capability scores</div></td><td colspan="${cols.length}">${DEVLBL[d]} Lite tasks, foundation models frozen: not computed like the rows above</td></tr>`;
      CAP_ROWS.forEach(([key, name, desc]) => {
        const what = capWhat(d, key, desc);
        const vals = cols.map((m) => (cap[m] || {})[key]);
        const anyData = Object.values(cap).some((x) => x[key]);
        const nt = (Object.values(cap).map((x) => x[key]).find(Boolean) || [])[3];
        const note = anyData ? `${what} (${nt} tasks)` : what;
        const label = `<td class="rt-label${anyData ? ` rt-sortable${isSort(d, "cap", key) ? " rt-sorted" : ""}` : ""}"${anyData ? sortAttr(d, "cap", key) : ""} title="${esc(note + (anyData ? "\nClick to sort the columns by this row" : ""))}"><div class="rt-name">${name}${anyData ? sortMark(d, "cap", key) : ""}</div>${ROW_NOTES ? `<div class="rt-sub">${note}</div>` : ""}</td>`;
        if (!anyData) html += `<tr class="rt-cap">${label}<td class="rt-pending" colspan="${cols.length}">no sweep</td></tr>`;
        else html += valueRow("rt-cap", label, vals, `${name} (${DEVLBL[d]})`, d).replace(/not evaluated on/g, "no sweep on");
      });
    });
    $("rt-table").innerHTML = html + "</tbody>";
    const lead = DEVIDS.filter((d) => (T.categories[d] || []).length).map((d) => {
      const ms = Object.keys(S[d] || {}).filter((m) => !TABLE_FLOORS.has(m));
      const leaders = (T.categories[d] || []).map((c) => ms.map((m) => [m, (S[d][m] || {})[c]]).filter(([, v]) => v && v[2] === v[3]).sort((a, b) => b[1][0] - a[1][0])[0]).filter(Boolean).map(([m]) => m);
      const u = [...new Set(leaders)];
      return { d, n: u.length, nc: leaders.length, names: u };
    });
    const nl = lead.map((x) => x.n);
    $("rt-take").innerHTML = `${nl.every((n) => n > 1) ? "No model leads every task category: on" : "On"} each device, <b>${Math.min(...nl)}</b> to <b>${Math.max(...nl)}</b> models share the category leads.`;
    void 0;
    // a shadow on the right edge while columns are hidden there
    const wrap = $("rt-table").parentElement, cue = () => wrap.classList.toggle("more-right", wrap.scrollLeft + wrap.clientWidth < wrap.scrollWidth - 2);
    if (!wrap._nbCue) { wrap.addEventListener("scroll", cue); window.addEventListener("resize", cue); wrap._nbCue = true; }
    cue();
    const sortBy = (el) => {
      const t = { d: el.dataset.sd, kind: el.dataset.skind, key: el.dataset.skey };
      state.tSort = tSort && tSort.d === t.d && tSort.kind === t.kind && tSort.key === t.key ? null : t;
      rerenderTable();
    };
    $("rt-table").querySelectorAll("td.rt-sortable").forEach((td) => (td.onclick = () => sortBy(td)));
    $("rt-table").querySelectorAll("td.rt-cattoggle").forEach((td) => (td.onclick = () => { state.tCatOpen = { ...(state.tCatOpen || {}), [td.dataset.ck]: !(state.tCatOpen || {})[td.dataset.ck] }; rerenderTable(); }));
    $("rt-table").querySelectorAll("td.rt-tasklbl [data-task]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); openTask(b.dataset.task); }));
    // drag a model's column onto another to move it there (the columns then keep that order, unsorted)
    $("rt-table").querySelectorAll("th.rt-model").forEach((th) => {
      th.draggable = true;
      th.ondragstart = (e) => { e.dataTransfer.setData("text/plain", th.dataset.m); e.dataTransfer.effectAllowed = "move"; th.classList.add("rt-dragging"); };
      th.ondragend = () => th.classList.remove("rt-dragging");
      th.ondragover = (e) => { e.preventDefault(); th.classList.add("rt-dropto"); };
      th.ondragleave = () => th.classList.remove("rt-dropto");
      th.ondrop = (e) => {
        e.preventDefault(); th.classList.remove("rt-dropto");
        const from = e.dataTransfer.getData("text/plain"), to = th.dataset.m;
        if (!from || from === to) return;
        const order = cols.filter((x) => x !== from), at = order.indexOf(to);
        order.splice(cols.indexOf(from) < cols.indexOf(to) ? at + 1 : at, 0, from);
        state.tCols = [...order, ...state.tCols.filter((x) => !order.includes(x))];
        state.tSort = null;
        rerenderTable();
      };
    });
    $("rt-table").querySelectorAll(".rt-sortbtn").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); sortBy(b); }));
    $("rt-table").querySelectorAll("td.rt-toggle").forEach((td) => (td.onclick = () => { const d = td.dataset.dev; state.tOpen[d] = !isOpen(d); rerenderTable(); }));
    $("rt-table").querySelectorAll("th.rt-model").forEach((th) => (th.onclick = () => { const m = th.dataset.m; state.tFeatured = isFeat(m) ? state.tFeatured.filter((x) => x !== m) : [...state.tFeatured, m]; rerenderTable(); }));
    $("rt-note").innerHTML = `<p>Each model's score per device (NB-EEG, NB-MEG, … score), task category and, opened, task: 0 = Dummy, 100 = perfect, mean of three seeds; a task below the Dummy counts as 0. Category: mean of its tasks; device score: mean of its categories. Bold: best complete score in the row; \u2020: part of the tasks; \u00b1 sd: over seeds. Capability scores: the device's Lite suite (fMRI: 7 NeuralBench tasks), foundation models frozen with an attentive probe; Few-shot, Noise, Sparsity: mean of two levels of each sweep. Columns follow the filter bar's device and adaptation; dots: the devices a foundation model is evaluated on. Click a device to open its categories, a category to open its tasks (\u21c5 sorts the columns by it), a model to highlight it; drag a model onto another column to move it.</p>`;
    void 0;
    void 0;
  }

  // ------------------------------------------------------------------ B. leaderboard
  function bar(v, lo, hi, max, col, W) {
    // a filled bar to the score (the paper's leaderboard) on a track, with a whisker from lo to hi (+/- s.e.m. over seeds)
    const x = (s) => 2 + (W - 4) * Math.max(0, Math.min(1, s / max));
    return `<svg width="${W}" height="16" aria-hidden="true"><rect x="2" y="3" width="${W - 4}" height="10" rx="3" style="fill:var(--track)"/>` +
      `<rect x="2" y="3" width="${Math.max(1.5, x(v) - 2).toFixed(1)}" height="10" rx="3" style="fill:${col}"/>` +
      `<line x1="${x(lo).toFixed(1)}" x2="${x(hi).toFixed(1)}" y1="8" y2="8" style="stroke:var(--fg)" stroke-opacity=".55" stroke-width="1.3"/></svg>`;
  }
  const LB_ABOUT = {
    h2h: "Two models on every task both ran, with the filter bar's adaptation: one point per task (above the diagonal: the second model is ahead). A task is a tie when the difference is within the two models' seed noise (their standard deviations over seeds, combined); the sign test uses the other tasks. Pick the two models above the plot; hover a point for its task.",
    rank: "One ranking per device by its NeuralBench score (mean over task categories of the mean over their tasks; 0 = Dummy, 100 = perfect), among the models with results on every task; scores are not comparable across devices. As in the paper's leaderboard: the ten best models and the last, whiskers \u00b1 s.e.m. over three fine-tuning seeds, bars in a light tint of the device color and the foundation models pretrained on several devices in gray. Hatched square: pretrained on some of the device's datasets (dataset exposure, as declared in each model's registry entry, not necessarily test leakage). Pick a device or \"every model\" for whole rankings; hover a model for its 95% intervals over resampled task sets.",
    bars: "Per device, every model's NeuralBench score with AP-FT (bar end; whisker: 95% interval over resampled task sets). A pretrained model's bar is solid up to its score with the encoder frozen and an attentive probe, then hatched for what fine-tuning adds; task-specific models and baselines are trained end to end (solid). Markers: model type. The best model of each device is highlighted in its pretraining devices' colors; click a bar to highlight that model on every device instead. Hover a bar for its scores and rank interval. Always frozen + probe and AP-FT, whatever the filter bar's adaptation; its device shows that device's whole ranking.",
    radar: "Left: every task category of every device, each model relative to the domain's best model (100%), for the models pretrained on several devices (best mean rank first). Right: one radar per device, each scored task (or domain) relative to its best model, for the device's three best models by its score; tasks where no model reaches 10 are left out. Add any model above. Lines break where a model has no result. Device and adaptation: the filter bar's.",
  };
  // ------------------------------------------------------------------ custom score (Brain-Score's customizable scoring)
  // the reader leaves out task categories or tasks; each model's score is recomputed in the browser as NeuralBench does
  // (each task's normalized score clipped to 0-1, averaged within its category, then over the categories kept) and the
  // models are ordered among those with results on every task kept; rank intervals need the resampling: not shown
  const cExcl = () => new Set(state.cExcl || []);
  const catKey = (d, c) => `c:${d}:${c}`;
  const keptTasks = (d) => { const x = cExcl(); return tasksOf(d).filter((t) => !x.has(t.id) && !x.has(catKey(d, t.category)) && !UNSCORED.has(t.category)); };
  function customGlobals(adapt) {
    const out = {};
    DEVIDS.forEach((d) => {
      const kept = keptTasks(d);
      if (!kept.length) return;
      const ms = [...new Set(kept.flatMap((t) => Object.keys((D.scores[adapt] || {})[t.id] || {})))].filter((m) => FAMILY[m] !== "baseline" || m === "Handcrafted");
      const per = {};
      ms.forEach((m) => {
        const cats = {};
        let n = 0;
        kept.forEach((t) => { const v = (((D.scores[adapt] || {})[t.id] || {})[m] || [])[0]; if (v === null || v === undefined) return; (cats[t.category] = cats[t.category] || []).push(Math.max(0, Math.min(1, v))); n++; });
        const cm = Object.fromEntries(Object.entries(cats).map(([c, v]) => [c, mean(v)]));
        if (n) per[m] = { score: mean(Object.values(cm)), n_tasks: n, n_tasks_total: kept.length, categories: cm };
      });
      const ranked = Object.entries(per).filter(([, g]) => g.n_tasks === g.n_tasks_total).sort((a, b) => b[1].score - a[1].score);
      ranked.forEach(([m, g], i) => { g.rank = i + 1; });
      Object.entries(per).forEach(([m, g]) => { g.lo = g.hi = g.score; g.n_ranked = ranked.length; (out[m] = out[m] || {})[d] = g; });
    });
    return out;
  }
  function renderCustomPanel() {
    const x = cExcl(), devs = activeDevices();
    const body = devs.map((d) => {
      const cats = [...new Set(tasksOf(d).filter((t) => !UNSCORED.has(t.category)).map((t) => t.category))].sort();
      return `<div class="cust-dev"><div class="cust-h" style="color:${devInk(d)}"><span class="devdot" style="background:${DEVCOL[d]}"></span>${DEVLBL[d]} <small class="muted">${keptTasks(d).length}/${tasksOf(d).filter((t) => !UNSCORED.has(t.category)).length} tasks</small></div>` +
        cats.map((c) => {
          const ts = tasksOf(d).filter((t) => t.category === c), cOff = x.has(catKey(d, c));
          return `<details class="cust-cat"><summary><label><input type="checkbox" data-ck="${esc(catKey(d, c))}"${cOff ? "" : " checked"}> ${esc(c)}</label> <small class="muted">${ts.filter((t) => !x.has(t.id)).length}/${ts.length}</small></summary>` +
            ts.map((t) => `<label class="cust-task"><input type="checkbox" data-ck="${esc(t.id)}"${x.has(t.id) || cOff ? "" : " checked"}${cOff ? " disabled" : ""}> ${esc(prettyTask(t.task))}</label>`).join("") + "</details>";
        }).join("") + "</div>";
    }).join("");
    $("lb-cust-body").innerHTML = `<div class="cust-grid">${body}</div><div class="cust-foot"><button type="button" class="linkbtn" id="cust-reset">Keep every task (the NeuralBench score)</button> <span class="muted">Scores recomputed from the per-task scores; rank intervals are not shown for a custom score.</span></div>`;
    $("lb-cust-body").querySelectorAll("input[data-ck]").forEach((c) => (c.onchange = () => {
      const s = cExcl(); if (c.checked) s.delete(c.dataset.ck); else s.add(c.dataset.ck);
      state.cExcl = [...s]; state.custOpen = true; renderLeaderboard();
    }));
    $("cust-reset").onclick = () => { state.cExcl = []; renderLeaderboard(); };
  }
  // ------------------------------------------------------------------ head-to-head (MTEB-style pinned comparison)
  // two models, task by task: A minus B in points on every task both have results on, per device (the filter bar's
  // device and adaptation); filled where the gap is larger than the seed noise (the two sds combined)
  function renderLeaderboard() {
    // two views: the rankings and head-to-head (the task x model map repeated the results table; renderBars and
    // renderProfiles, the paper's earlier Fig. 3a / 3b, are not on the page)
    const view = ["rank", "h2h"].includes(state.lbView) ? state.lbView : "table";
    $("lb-tabs").querySelectorAll(".tab").forEach((b) => { b.classList.toggle("on", b.dataset.tab === view); b.onclick = () => { state.lbView = b.dataset.tab === "table" ? undefined : b.dataset.tab; scheduleHash(); renderLeaderboard(); }; });
    $("rt-pane").hidden = view !== "table";
    $("leaderboard").hidden = view === "table";
    if (view === "table") { rerenderTable(); return; }
    $("lb-rank").hidden = view !== "rank";
    $("lb-h2h").hidden = view !== "h2h";
    $("lb-about").innerHTML = LB_ABOUT[view];
    if (view === "h2h") { renderH2H(); return; }
    // one ranking per device by its NeuralBench score (NeuralBench's own global score, 95% interval over resampled task
    // sets and rank interval): "All devices" shows the devices' rankings side by side, one device its whole ranking
    const custom = (state.cExcl || []).length > 0;
    const cg = custom ? customGlobals(state.adapt) : null;
    const rows0 = custom ? lbRows().filter((r) => cg[r.name]).map((r) => ({ ...r, device_global: cg[r.name], _default: r.device_global })) : lbRows();
    if ($("lb-cust").open || state.custOpen) { $("lb-cust").open = true; renderCustomPanel(); }
    $("lb-cust").ontoggle = () => { state.custOpen = $("lb-cust").open; if ($("lb-cust").open) renderCustomPanel(); };
    $("lb-cust").querySelector("summary").textContent = custom ? `Customize the score (${(state.cExcl || []).length} left out)` : "Customize the score";
    const one = state.device !== "all";
    const devs = one ? [state.device] : DEVIDS;
    $("lb-top").value = state.lbTop || "10";
    const showSem = !state.lbNoSem && !custom;
    if ($("lb-sem")) { $("lb-sem").checked = !state.lbNoSem; $("lb-sem").disabled = custom; }
    const top = $("lb-top").value === "all" ? Infinity : +$("lb-top").value;
    let nShown = 0, anyPart = false;
    $("lb-grid").classList.toggle("one", one);
    $("lb-grid").innerHTML = devs.map((d) => {
      // the ranked (complete) entries by rank, then the partial ones by score
      const all = rows0.filter((m) => m.device_global[d]).sort((a, b) => {
        const x = a.device_global[d], y = b.device_global[d];
        return (!x.rank) - (!y.rank) || (x.rank || 0) - (y.rank || 0) || y.score - x.score;
      });
      const shown = all.filter((m) => famOK(m.name));
      const ranked = shown.filter((m) => m.device_global[d].rank), partial = shown.filter((m) => !m.device_global[d].rank);
      // as the paper's leaderboard: the ten best models and the last one (one device or "every model": all of them)
      const lim = one || top === Infinity ? [...ranked, ...partial] : ranked.length > top + 1 ? [...ranked.slice(0, top), null, ranked[ranked.length - 1]] : ranked.slice(0, top + 1);
      const nVis = lim.filter(Boolean).length;
      nShown += nVis;
      const sem = (g) => (showSem ? g.sem || 0 : 0);
      const max = Math.max(...all.map((m) => m.device_global[d].score + sem(m.device_global[d])), 0.01);
      let divided = false;
      const body = lim.map((m) => {
        if (!m) return `<tr class="lb-gap"><td></td><td colspan="2">\u2026</td></tr>`;
        const g = m.device_global[d], part = g.n_tasks < g.n_tasks_total, ty = typeOf(m.name);
        anyPart = anyPart || part;
        const cats = Object.entries(g.categories).map(([c, v]) => `${c}: ${fmt(100 * v, 1)}`).join("\n");
        const t = `${m.name} on ${DEVLBL[d]}, ${TYPE_LBL[ty]}\n${nbScore(d)} ${fmt(100 * g.score, 1)}${g.sem ? ` \u00b1 ${fmt(100 * g.sem, 1)} (s.e.m. over the fine-tuning seeds)` : ""}\n` +
          `95% interval over resampled task sets: ${fmt(100 * g.lo, 1)} to ${fmt(100 * g.hi, 1)}\n${g.rank ? `Rank ${g.rank} of ${g.n_ranked} (95% interval ${g.rank_lo} to ${g.rank_hi})` : "Not ranked: results on part of the tasks"}\nTasks: ${g.n_tasks} of ${g.n_tasks_total}\n${cats}`;
        const xm = (m.cross_modal || []).includes(d) ? ` <span class="xm" title="${esc(`Pretrained on ${m.pretrained_on.map((x) => DEVLBL[x]).join(" + ")} only; evaluated on ${DEVLBL[d]} as a cross-modal transfer.`)}">${m.pretrained_on.map((x) => DEVLBL[x]).join("+")}-pretrained</span>` : "";
        const div = !g.rank && !divided ? `<tr class="lb-div"><td colspan="3">Results on part of the tasks (not ranked)</td></tr>` : "";
        divided = divided || !g.rank;
        // a custom score: the rank and its change from the NeuralBench score's rank (no interval)
        const d0 = custom && m._default[d] ? m._default[d].rank : null;
        const rk = !g.rank ? "\u2013" : custom ? `${g.rank}${d0 && d0 !== g.rank ? ` <small class="${d0 > g.rank ? "up" : "down"}" title="NeuralBench score: rank ${d0}">${d0 > g.rank ? "\u25b2" : "\u25bc"}${Math.abs(d0 - g.rank)}</small>` : ""}` : `${g.rank}`;
        return div + `<tr class="${[m.name === FEATURED() ? "feat" : "", g.rank ? "" : "lb-part"].filter(Boolean).join(" ")}" title="${esc(t)}"><td class="rank">${rk}</td>` +
          `<td class="model"><div class="mcell">${markSvg(ty, ty === "multi" ? "var(--muted)" : devInk(d))}<span>${modelLink(m.name, nameHtml(m.name))}${ovBadge(m.name, [d])}${xm}</span></div></td>` +
          `<td><div class="cell">${bar(g.score, g.score - sem(g), g.score + sem(g), max, barCol(m.name, d), one ? 320 : 70)}<span class="lbl">${fmt(100 * g.score, 1)}${showSem && g.sem ? `<small class="sem">\u00b1${fmt(100 * g.sem, 1)}</small>` : ""}${part ? `<sup>\u2020</sup>${one ? ` <small>${g.n_tasks}/${g.n_tasks_total} tasks</small>` : ""}` : ""}</span></div></td></tr>`;
      }).join("");
      const more = !one && shown.length > nVis ? `<div class="lbmore muted">${shown.length - nVis} more: pick ${DEVLBL[d]} in the filter bar, or show every model</div>` : "";
      const dv = D.meta.devices.find((x) => x.id === d) || {};
      return `<div class="lbcard"><div class="lbcard-h" style="color:${devInk(d)}">${bustImg(d, "lb-bust")}<span>${DEVLBL[d]}</span></div>` +
        `<table class="lb"><thead><tr><th>Rank</th><th>Model</th><th>${custom ? `Custom ${nbScore(d)}` : `${nbScore(d)}${showSem ? " <small>\u00b1 s.e.m.</small>" : ""}`}</th></tr></thead><tbody>${body}</tbody></table>${more}</div>`;
    }).join("");
    if (custom) {
      $("lb-legend").innerHTML = typeKey();
      $("lb-take").innerHTML = `<b>Custom score</b>: ${devs.map((d) => `${DEVLBL[d]} ${keptTasks(d).length} of ${tasksOf(d).filter((t) => !UNSCORED.has(t.category)).length} tasks`).join(", ")}, recomputed as NeuralBench does (task scores averaged within each category, then over the categories kept), ranked among the models with results on every task kept; ▲▼: change from the NeuralBench score's rank. Rank intervals are not shown. <button type="button" class="linkbtn" id="cust-reset2">Back to the NeuralBench score</button>`;
      $("cust-reset2").onclick = () => { state.cExcl = []; renderLeaderboard(); };
    } else {
    // the takeaway: the leader's margin over the second model on each device, against the seed noise
    const marg = devs.map((d) => { const r = rows0.filter((m) => m.device_global[d] && m.device_global[d].rank).sort((a, b) => a.device_global[d].rank - b.device_global[d].rank); return r.length > 1 ? { d, g: 100 * (r[0].device_global[d].score - r[1].device_global[d].score), s: 100 * Math.max(r[0].device_global[d].sem || 0, r[1].device_global[d].sem || 0) } : null; }).filter(Boolean);
    $("lb-legend").innerHTML = `${typeKey()}<span class="ovkey">${OV_ICON} pretrained on some of the device's datasets</span>${anyPart ? "<span>\u2020 results on part of the tasks (listed after the ranked models)</span>" : ""}`;
    $("lb-take").innerHTML = `The first model leads the second by ${marg.map((x, i) => `<b>${fmt(x.g, 1)}</b>${i ? "" : " points"} on ${DEVLBL[x.d]}`).join(", ")}; the seed noise (s.e.m.) of the two is at most ${fmt(Math.max(...marg.map((x) => x.s)), 1)} points.`;
    }
    $("lb-count").textContent = `${nShown} rows shown`;
  }

  // ------------------------------------------------------------------ B''. ranked bars (the paper's Fig. 3a)
  // per device, every model's NeuralBench score with AP-FT (bar end, 95% interval); a pretrained model's bar solid up to
  // its score with the encoder frozen + attentive probe, hatched for the gain of fine-tuning; Universal Brain Model in its
  // devices' colors, every other model in one gray (as in the paper's figures); a marker per model type
  const BB_FT = "lpft_no-agg_attentive", BB_FZ = "frozen_no-agg_attentive";
  const BB_TOP = 15;  // models per device by default, as the paper (Universal Brain Model kept wherever it ranks)
  const BB_HANDCRAFTED = new Set(["Identity", "Connectome"]);  // parameter-free features + linear probe, as the paper
  const BB_GRAY = "#8c8c8c";
  const bbType = (m) => (FAMILY[m] === "foundation" ? "foundation" : FAMILY[m] === "baseline" || BB_HANDCRAFTED.has(m) ? "handcrafted" : "task_specific");
  function bbMarker(type, x, y, s, col) {
    if (type === "foundation") {
      const pts = [...Array(8)].map((_, k) => { const a = Math.PI / 2 + k * Math.PI / 4, r = k % 2 ? 0.36 : 1; return `${(x + s * r * Math.cos(a)).toFixed(2)},${(y - s * r * Math.sin(a)).toFixed(2)}`; }).join(" ");
      return `<polygon points="${pts}" fill="${col}"/>`;
    }
    if (type === "task_specific") return `<circle cx="${x}" cy="${y}" r="${(0.8 * s).toFixed(2)}" fill="none" stroke="${col}" stroke-width="${(0.34 * s).toFixed(2)}"/><circle cx="${x}" cy="${y}" r="${(0.3 * s).toFixed(2)}" fill="${col}"/>`;
    return `<g transform="translate(${x},${y}) rotate(35) scale(${s})" fill="${col}"><rect x="-0.8" y="-0.98" width="1.6" height="0.56"/><rect x="-0.14" y="-0.5" width="0.28" height="1.55"/></g>`;
  }
  const BB_TYPE_LBL = { foundation: "foundation model", task_specific: "task-specific model", handcrafted: "handcrafted" };
  // text width in SVG user units (the panel's text is in the page's font, sized in user units)
  let bbCtx = null;
  function bbWidth(text, size, bold) {
    if (bbCtx === null) { try { bbCtx = document.createElement("canvas").getContext("2d") || false; } catch (e) { bbCtx = false; } }
    if (!bbCtx) return 0.53 * size * text.length;
    bbCtx.font = `${bold ? "700 " : ""}${size}px ${getComputedStyle(document.body).fontFamily}`;
    return bbCtx.measureText(text).width;
  }
  function renderBars() {
    const one = state.device !== "all";
    const devs = one ? [state.device] : DEVIDS;
    const showAll = one || state.bbTop === "all";
    const sortBy = state.bbSort || "ft";
    const ft = D.leaderboards[BB_FT] || [];
    const fz = Object.fromEntries((D.leaderboards[BB_FZ] || []).map((r) => [r.name, r]));
    const dark = T === THEMES.dark;
    const ink = dark ? T.fg : "#1f2328", ink2 = dark ? "#b8bec6" : "#4a4f55", gainFill = dark ? T.bg : "#ffffff", hatch = dark ? "#8f969e" : "#8a8a8a";
    const hiCols = (m, d) => (isMulti(m) ? pretrainedOn(m) : [d]).map((x) => DEVCOL[x]);  // the highlighted model's colors
    // controls and legend
    $("bb-controls").innerHTML = (one ? "" : `<label>Show <select id="bb-top"><option value="15"${showAll ? "" : " selected"}>top ${BB_TOP} per device</option><option value="all"${showAll ? " selected" : ""}>every model</option></select></label>`) +
      `<label>Rank by <select id="bb-sort"><option value="ft"${sortBy === "ft" ? " selected" : ""}>fine-tuned score (AP-FT)</option><option value="fz"${sortBy === "fz" ? " selected" : ""}>frozen encoder + attentive probe</option></select></label>` +
      (state.bbHi ? `<span class="muted">Highlighting <b>${esc(state.bbHi)}</b> on every device <button type="button" class="linkbtn" id="bb-clear">back to the best of each device</button></span>` : `<span class="muted">Highlighted: the best model of each device. Click a bar to highlight one model on every device.</span>`);
    if ($("bb-top")) $("bb-top").onchange = (e) => { state.bbTop = e.target.value; renderBars(); };
    $("bb-sort").onchange = (e) => { state.bbSort = e.target.value; renderBars(); };
    if ($("bb-clear")) $("bb-clear").onclick = () => { state.bbHi = null; renderBars(); };
    const mk = (t) => `<svg width="12" height="12" viewBox="-6 -6 12 12">${bbMarker(t, 0, 0, 4.6, ink2)}</svg>`;
    $("bb-legend").innerHTML = `<span><i class="bb-sw" style="background:${BB_GRAY}"></i>score (pretrained models: frozen encoder + attentive probe)</span>` +
      `<span><i class="bb-sw bb-hatch"></i>+ fine-tuning (AP-FT)</span>` +
      ["foundation", "task_specific", "handcrafted"].map((t) => `<span>${mk(t)}${BB_TYPE_LBL[t]}</span>`).join("") +
      `<span><i class="bb-sw" style="background:linear-gradient(90deg, ${(state.bbHi && isMulti(state.bbHi) ? pretrainedOn(state.bbHi) : DEVIDS).map((x) => DEVCOL[x]).join(", ")})"></i>${state.bbHi ? `highlighted: ${esc(state.bbHi)}` : "highlighted: the best model of each device"} (its pretraining devices' colors)</span>`;
    // one panel per device
    const W = one ? 640 : 260, rowH = one ? 18 : 16, barH = one ? 12.5 : 11, x0 = 20, xR = W - 34, fs = one ? 9.6 : 8.4;
    $("bb-grid").classList.toggle("one", one);
    $("bb-grid").innerHTML = devs.map((d) => {
      const rows = ft.filter((r) => r.device_global[d] && famOK(r.name) && !TABLE_FLOORS.has(r.name))
        .map((r) => {
          const g = r.device_global[d];
          const f = FAMILY[r.name] === "foundation" && fz[r.name] && fz[r.name].device_global[d] ? fz[r.name].device_global[d].score : null;
          return { m: r.name, v: g.score, lo: g.lo, hi: g.hi, g, fz: f, partial: g.n_tasks < g.n_tasks_total };
        });
      const key = (x) => (sortBy === "fz" ? (x.fz !== null ? x.fz : x.v) : x.v);
      rows.sort((a, b) => key(b) - key(a));
      rows.forEach((x, i) => { x.rank = i + 1; });
      const hiName = state.bbHi || (rows[0] || {}).m;  // default: the device's best model (by the ranking shown)
      let shown = showAll ? rows : rows.slice(0, BB_TOP);
      const hiRow = rows.find((x) => x.m === hiName);  // the highlighted model stays in view wherever it ranks
      if (hiRow && !shown.includes(hiRow)) shown = [...shown, hiRow];
      const xmax = Math.ceil((100 * Math.max(...shown.map((x) => x.hi)) + 4) / 10) * 10;
      const X = (v) => x0 + (xR - x0) * Math.max(0, Math.min(1, (100 * v) / xmax));
      const tick = xmax <= 40 ? 10 : 20;
      const top = 3, yAx = top + shown.length * rowH + 3, H = yAx + 30;
      let defs = `<pattern id="bbh-${d}" width="3.2" height="3.2" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3.2" height="3.2" fill="${gainFill}"/><line x1="0" y1="0" x2="0" y2="3.2" stroke="${hatch}" stroke-width="0.9"/></pattern>`;
      let body = "";
      shown.forEach((x, i) => {
        const y = top + i * rowH, cy = y + rowH / 2, yb = cy - barH / 2;
        const ours = x.m === hiName;  // the highlighted model: in its devices' colors, bold
        const split = x.fz !== null ? Math.min(x.fz, x.v) : null, solidEnd = split !== null ? split : x.v;
        const xs = X(solidEnd), xv = X(x.v);
        let fill = BB_GRAY;
        if (ours) {
          const cols = hiCols(x.m, d);
          defs += `<linearGradient id="bbg-${d}-${i}" x1="${x0}" x2="${Math.max(xv, x0 + 1)}" y1="0" y2="0" gradientUnits="userSpaceOnUse">${cols.map((c, k) => `<stop offset="${cols.length > 1 ? k / (cols.length - 1) : 0}" stop-color="${c}"/>`).join("")}</linearGradient>`;
          fill = `url(#bbg-${d}-${i})`;
        }
        const g = x.g;
        const tip = `${x.m}${oursTag(x.m)} on ${DEVLBL[d]}\n${nbScore(d)} with AP-FT: ${fmt(100 * x.v, 1)} [${fmt(100 * x.lo, 1)}, ${fmt(100 * x.hi, 1)}]` +
          (x.fz !== null ? `\nFrozen encoder + attentive probe: ${fmt(100 * x.fz, 1)} (fine-tuning ${x.v >= x.fz ? "+" : "−"}${fmt(Math.abs(100 * (x.v - x.fz)), 1)})` : FAMILY[x.m] === "foundation" ? "\nFrozen encoder + attentive probe: not run" : "\nTrained end to end") +
          `\nRank ${g.rank} of ${g.n_models} with AP-FT (95% interval ${g.rank_lo}–${g.rank_hi})\n${g.n_tasks}/${g.n_tasks_total} tasks\nClick to highlight this model on every device`;
        const dim = "";
        let row = `<g class="bb-row" data-m="${esc(x.m)}"${dim}><title>${esc(tip)}</title><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
        row += `<text x="${x0 - 5}" y="${cy}" text-anchor="end" dominant-baseline="central" font-size="${fs - 0.6}" fill="${T.muted}">${x.rank}</text>`;
        row += `<rect x="${x0}" y="${yb}" width="${Math.max(0, xs - x0)}" height="${barH}" fill="${fill}"/>`;
        if (xv > xs + 0.3) row += `<rect x="${xs}" y="${yb}" width="${xv - xs}" height="${barH}" fill="url(#bbh-${d})" stroke="${hatch}" stroke-width="0.6"/>`;
        row += `<line x1="${X(x.lo)}" x2="${X(x.hi)}" y1="${cy}" y2="${cy}" stroke="${ink2}" stroke-width="0.9"/>`;
        let xOut = X(Math.max(x.hi, x.v)) + 3;
        let xIn = x0 + 2;
        const type = bbType(x.m), ms = barH * 0.36;
        if (xv - x0 >= 2 * ms + 4) { row += bbMarker(type, xIn + ms, cy, ms, "#ffffff"); xIn += 2 * ms + 2.5; }
        else { row += bbMarker(type, xOut + ms, cy, ms, ink2); xOut += 2 * ms + 2.5; }
        const score = `${fmt(100 * x.v, 1)}${x.partial ? "†" : ""}`;
        row += `<text x="${xOut}" y="${cy}" dominant-baseline="central" font-size="${fs}" fill="${ours ? ink : ink2}"${ours ? ' font-weight="700"' : ""}>${score}</text>`;
        const name = x.m, wName = bbWidth(name, fs, ours);
        const fw = ours ? ' font-weight="700"' : "";
        if (xv - xIn - 2 >= wName) {
          // inside the bar: white over the model's own part, dark over the hatched gain (the paper's two-tone names)
          defs += `<clipPath id="bbc-${d}-${i}"><rect x="0" y="${y}" width="${xs}" height="${rowH}"/></clipPath><clipPath id="bbd-${d}-${i}"><rect x="${xs}" y="${y}" width="${W}" height="${rowH}"/></clipPath>`;
          row += `<text x="${xIn}" y="${cy}" dominant-baseline="central" font-size="${fs}" fill="#ffffff"${fw} clip-path="url(#bbc-${d}-${i})">${esc(name)}</text>`;
          row += `<text x="${xIn}" y="${cy}" dominant-baseline="central" font-size="${fs}" fill="${ink}"${fw} clip-path="url(#bbd-${d}-${i})">${esc(name)}</text>`;
        } else {
          row += `<text x="${xOut + bbWidth(score, fs, ours) + 3}" y="${cy}" dominant-baseline="central" font-size="${fs}" fill="${ink}"${fw}>${esc(name)}</text>`;
        }
        body += row + "</g>";
      });
      let axis = `<line x1="${x0}" x2="${xR}" y1="${yAx}" y2="${yAx}" stroke="${ink2}" stroke-width="0.8"/>`;
      for (let t = 0; t <= xmax; t += tick) axis += `<line x1="${X(t / 100)}" x2="${X(t / 100)}" y1="${yAx}" y2="${yAx + 3}" stroke="${ink2}" stroke-width="0.8"/><text x="${X(t / 100)}" y="${yAx + 11}" text-anchor="middle" font-size="${fs - 0.4}" fill="${ink2}">${t}</text>`;
      axis += `<text x="${(x0 + xR) / 2}" y="${yAx + 25}" text-anchor="middle" font-size="${fs + 0.6}" fill="${ink}">${nbScore(d)}</text>`;
      const nt = (D.meta.devices.find((x) => x.id === d) || {}).n_tasks;
      const more = rows.length - shown.length;
      return `<div class="bb-panel"><div class="bb-head"><span class="devdot" style="background:${DEVCOL[d]}"></span><b style="color:${devInk(d)}">${DEVLBL[d]}</b><small>${nt} tasks, ${rows.length} models</small></div>` +
        `<svg class="bb-svg" viewBox="0 0 ${W} ${H}" width="100%" preserveAspectRatio="xMinYMin meet" font-family="inherit"><defs>${defs}</defs>${body}${axis}</svg>` +
        (more > 0 ? `<button type="button" class="linkbtn bb-more">+ ${more} more model${more > 1 ? "s" : ""}</button>` : "") + `</div>`;
    }).join("");
    $("bb-grid").querySelectorAll(".bb-row").forEach((g) => (g.onclick = () => { const m = g.dataset.m; state.bbHi = state.bbHi === m ? null : m; renderBars(); }));
    $("bb-grid").querySelectorAll(".bb-more").forEach((b) => (b.onclick = () => { state.bbTop = "all"; renderBars(); }));
  }

  // ------------------------------------------------------------------ B'. domain and task profiles (the paper's Fig. 3b)
  // left: one radar over every device, a spoke per task category, each model relative to the domain's best model; right: one
  // radar per device, a spoke per scored task (or domain), relative to that task's best model. By default the models
  // pretrained on several devices (left, best mean relative rank first) and each device's RD_TOP best models by its
  // score (right), plus the models the reader adds; the first model takes the first (darkest) color and is on top.
  const RD_FLOOR = 0.10;  // tasks where no model reaches 0.10 (normalized) are left out: their relative scores are noise
  const RD_TOP = 3;
  // one qualitative palette for the models (none of the device hues, which mark the radars' sectors)
  const RD_PAL = ["#2b2b2b", "#8c564b", "#b8a200", "#7f7f7f", "#b22222", "#2c7fb8", "#6a3d9a", "#e6550d"];
  const RD_ALIAS = { meg: { REVE: "REVE (MEG sensors)" } };  // REVE's MEG transfer is its own row
  const RD_DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"];
  const RD_SVGDASH = { solid: "", dash: "6 3", dot: "1.5 2.5", dashdot: "6 2 1.5 2", longdash: "10 3", longdashdot: "10 3 1.5 3" };
  const RD_SHORT = { "Audition & language": "audition", "Executive function": "executive", "Cognitive (Vision)": "vision", "Cognitive (Language)": "language", "Evoked Responses": "evoked", "Internal State": "int. state", "Phenotyping": "phenotype", "Cross-modality": "cross-modal", "Clinical & Phenotyping": "clin. + pheno." };
  const rdShort = (c) => RD_SHORT[c] || (c === "BCI" ? c : c.toLowerCase());
  const rdInk = () => (T === THEMES.dark ? "#e6edf3" : "#1F2430");
  const rdName = (m, d) => ((RD_ALIAS[d] || {})[m]) || m;
  const rdCol = (j) => { const c = RD_PAL[j % RD_PAL.length]; return T === THEMES.dark && lum(c) < 0.3 ? mix(c, 0.65) : c; };
  const rdLegend = (items) => items.map(([name, col, dash, w]) =>
    `<span class="rd-lg"><svg width="28" height="8"><line x1="1" y1="4" x2="27" y2="4" stroke="${col}" stroke-width="${w}" stroke-dasharray="${RD_SVGDASH[dash] || ""}" stroke-linecap="round"/></svg>${esc(name)}</span>`).join("");
  function rdPolar(rmax, ticks, rel) {
    return {
      bgcolor: "rgba(0,0,0,0)",
      radialaxis: { range: [0, rmax], tickvals: [25, 50, 75, 100], ticktext: rel ? ["25%", "50%", "75%", "100%"] : ["25", "50", "75", "100"], tickfont: { size: 11, color: T.muted }, showline: false, gridcolor: T.grid, angle: 90, tickangle: 90 },
      angularaxis: { rotation: 90, direction: "clockwise", thetaunit: "degrees", tickmode: "array", tickvals: ticks, showticklabels: false, ticks: "", gridcolor: T.grid, showline: false },
    };
  }
  // one radar: spokes [{th, label, group, col}] (th in degrees), series [{name, vals (per spoke, null = no result), col, dash, w, hover}]
  function rdPlot(el, spokes, series, groups, { rmax, rel, labelR, groupR, height, step }) {
    const traces = [];
    groups.forEach((g) => {
      const sp = spokes.filter((x) => x.group === g.key);
      traces.push({ type: "barpolar", r: sp.map(() => 100), base: 0, theta: sp.map((x) => x.th), width: sp.map(() => step), marker: { color: g.col, opacity: 0.06, line: { width: 0 } }, hoverinfo: "skip", showlegend: false });
      traces.push({ type: "barpolar", r: sp.map(() => 5), base: 103, theta: sp.map((x) => x.th), width: sp.map(() => step * 0.98), marker: { color: g.col, line: { width: 0 } }, hoverinfo: "skip", showlegend: false });
      if (g.label) traces.push({ type: "scatterpolar", mode: "text", r: [groupR], theta: [mean(sp.map((x) => x.th))], text: [`<b>${g.label}</b>`], textfont: { size: 13, color: g.ink }, hoverinfo: "skip", showlegend: false });
    });
    [...series].reverse().forEach((x) => {  // the first series (the best model) drawn last: on top
      const th = spokes.map((sp) => sp.th), r = x.vals;
      const closed = r[0] !== null && r[r.length - 1] !== null;
      traces.push({ type: "scatterpolar", mode: "lines+markers", name: x.name, theta: closed ? [...th, th[0]] : th, r: closed ? [...r, r[0]] : r, connectgaps: false,
        line: { color: x.col, width: x.w, dash: x.dash }, marker: { size: x.w > 2 ? 4 : 3, color: x.col }, text: closed ? [...x.hover, x.hover[0]] : x.hover, hovertemplate: "%{text}<extra></extra>", showlegend: false });
    });
    traces.push({ type: "scatterpolar", mode: "text", r: spokes.filter((x) => x.label).map(() => labelR), theta: spokes.filter((x) => x.label).map((x) => x.th), text: spokes.filter((x) => x.label).map((x) => x.label), textfont: { size: 11, color: T.muted }, hoverinfo: "skip", showlegend: false });
    plot(el, traces, { polar: rdPolar(rmax, spokes.map((x) => x.th), rel), height, margin: { l: 12, r: 12, t: 10, b: 10 }, showlegend: false });
  }
  function renderProfiles() {
    const adapt = state.adapt;
    const TS = (D.table.scores[adapt] || {}), S = D.scores[adapt] || {};
    const rel = (state.rdScale || "rel") === "rel", spokesBy = state.rdSpokes || "tasks";
    if (!state.rdAdd) state.rdAdd = [];
    const allModels = [...new Set(DEVIDS.flatMap((d) => Object.keys(TS[d] || {})))].filter((m) => inTable(m) && !TABLE_FLOORS.has(m)).sort((a, b) => a.localeCompare(b));
    // controls
    $("rd-controls").innerHTML = `<label>Add a model <select id="rd-add"><option value="">choose…</option>${allModels.filter((m) => !state.rdAdd.includes(m)).map((m) => `<option>${esc(m)}</option>`).join("")}</select></label>` +
      (state.rdAdd.length ? `<span class="rd-chips">${state.rdAdd.map((m) => `<span class="rd-chip">${esc(m)}<button type="button" data-m="${esc(m)}" title="Remove">×</button></span>`).join("")}<button type="button" class="linkbtn" id="rd-reset">reset</button></span>` : "") +
      `<label>Scale <select id="rd-scale"><option value="rel"${rel ? " selected" : ""}>relative to the best model</option><option value="abs"${rel ? "" : " selected"}>score (0-100)</option></select></label>` +
      `<label>Device radars: one spoke per <select id="rd-spokes"><option value="tasks"${spokesBy === "tasks" ? " selected" : ""}>scored task</option><option value="domains"${spokesBy === "domains" ? " selected" : ""}>task category</option></select></label>`;
    $("rd-add").onchange = (e) => { if (e.target.value) { state.rdAdd = [...state.rdAdd, e.target.value]; renderProfiles(); } };
    $("rd-scale").onchange = (e) => { state.rdScale = e.target.value; renderProfiles(); };
    $("rd-spokes").onchange = (e) => { state.rdSpokes = e.target.value; renderProfiles(); };
    $("rd-controls").querySelectorAll(".rd-chip button").forEach((b) => (b.onclick = () => { state.rdAdd = state.rdAdd.filter((x) => x !== b.dataset.m); renderProfiles(); }));
    if ($("rd-reset")) $("rd-reset").onclick = () => { state.rdAdd = []; renderProfiles(); };
    const pct = (v, best) => (v === null || v === undefined || !best ? null : rel ? 100 * Math.max(0, v) / best : 100 * Math.max(0, v));
    const hov = (m, where, v, best, bestM) => (v === null || v === undefined ? "" : `<b>${esc(m)}</b>${oursTag(m)}<br>${esc(where)}: ${fmt(100 * v, 1)}${rel && best ? ` (${Math.round(100 * Math.max(0, v) / best)}% of the best, ${esc(bestM)} ${fmt(100 * best, 1)})` : ""}`);
    // left: every device, one spoke per task category (table scores, 0-100 -> 0-1)
    const devs = DEVIDS.filter((d) => (D.table.categories[d] || []).length && TS[d]);
    const nSp = devs.reduce((n, d) => n + D.table.categories[d].length, 0) + devs.length;  // one empty spoke between devices
    const step = 360 / nSp;
    let k = 0.5;  // half a gap before the first device and after the last: the radial axis' labels sit in it
    const spokes = [];
    devs.forEach((d) => {
      D.table.categories[d].forEach((c) => {
        const vals = Object.entries(TS[d]).map(([m, x]) => [m, x[c] ? x[c][0] / 100 : null]).filter(([, v]) => v !== null);
        const [bestM, best] = vals.sort((a, b) => b[1] - a[1])[0] || [null, null];
        spokes.push({ th: k * step, d, c, best, bestM, group: d, label: rdShort(c) });
        k += 1;
      });
      k += 1;
    });
    const valOf = (m, sp) => { const x = ((TS[sp.d] || {})[rdName(m, sp.d)] || {})[sp.c]; return x ? x[0] / 100 : null; };
    const series = [];
    // the models pretrained on several devices with results on two devices or more, best first (mean relative rank by
    // each device's score), then added ones
    const nDev = (m) => devs.filter((d) => ((TS[d] || {})[rdName(m, d)] || {}).Global).length;
    const multi = allModels.filter((m) => isMulti(m) && nDev(m) >= 2).sort((a, b) => relRank(a, adapt) - relRank(b, adapt) || a.localeCompare(b));
    const comps = [...multi, ...state.rdAdd.filter((m) => !multi.includes(m))];
    comps.forEach((m, j) => series.push({ name: m, col: rdCol(j), dash: RD_DASHES[j % RD_DASHES.length], w: 2,
      vals: spokes.map((sp) => pct(valOf(m, sp), sp.best)), hover: spokes.map((sp) => hov(rdName(m, sp.d), `${DEVLBL[sp.d]} ${sp.c}`, valOf(m, sp), sp.best, sp.bestM)) }));
    rdPlot($("rd-all"), spokes, series, devs.map((d) => ({ key: d, col: DEVCOL[d], ink: devInk(d), label: DEVLBL[d] })), { rmax: 142, rel, labelR: 117, groupR: 134, height: 580, step });
    $("rd-all-legend").innerHTML = rdLegend(series.map((x) => [x.name, x.col, x.dash, 2]));
    // right: one radar per device (the filter bar's device alone, larger)
    const one = state.device !== "all";
    const dl = one ? [state.device] : devs;
    $("rd-devs").classList.toggle("one", one);
    $("rd-devs").innerHTML = dl.map((d) => `<div class="rd-card"><div class="rd-head"><span class="devdot" style="background:${DEVCOL[d]}"></span><b style="color:${devInk(d)}">${DEVLBL[d]}</b><small id="rd-note-${d}"></small></div><div id="rd-plot-${d}"></div><div class="rd-legend" id="rd-lg-${d}"></div></div>`).join("");
    dl.forEach((d) => {
      const cats = D.table.categories[d] || [];
      // the device's RD_TOP best models by its NB score (results on at least half of its tasks; † when partial), then
      // the added ones
      const top = Object.entries(TS[d] || {}).filter(([m, x]) => inTable(m) && FAMILY[m] !== "baseline" && x.Global && x.Global[2] >= x.Global[3] / 2)
        .sort((a, b) => b[1].Global[0] - a[1].Global[0]).slice(0, RD_TOP).map(([m]) => m);
      const added = state.rdAdd.map((m) => rdName(m, d)).filter((m) => (TS[d] || {})[m] && !top.includes(m));
      const who = [...top, ...added];
      let sp = [], floorOut = 0, nAll = 0;
      if (spokesBy === "tasks") {
        const tasks = D.tasks.filter((t) => t.device === d && cats.includes(t.category)).sort((a, b) => cats.indexOf(a.category) - cats.indexOf(b.category) || a.task.localeCompare(b.task));
        nAll = tasks.length;
        tasks.forEach((t) => {
          const sc = S[t.id] || {};
          const vals = Object.entries(sc).filter(([m, v]) => v && v[0] !== null).map(([m, v]) => [m, v[0]]);
          const [bestM, best] = vals.sort((a, b) => b[1] - a[1])[0] || [null, null];
          if (best === null || best < RD_FLOOR) { floorOut += 1; return; }
          sp.push({ id: t.id, where: prettyTask(t.task), group: t.category, best, bestM });
        });
      } else {
        cats.forEach((c) => {
          const vals = Object.entries(TS[d] || {}).map(([m, x]) => [m, x[c] ? x[c][0] / 100 : null]).filter(([, v]) => v !== null);
          const [bestM, best] = vals.sort((a, b) => b[1] - a[1])[0] || [null, null];
          sp.push({ c, where: c, group: c, best, bestM, label: rdShort(c) });
        });
      }
      const st = 360 / Math.max(1, sp.length);
      sp.forEach((x, i) => { x.th = (i + 0.5) * st; });  // no spoke at the top, where the radial axis' labels are
      const val = (m, x) => {
        if (spokesBy === "tasks") return ((S[x.id] || {})[m] || [null])[0];
        const y = ((TS[d] || {})[m] || {})[x.c];
        return y ? y[0] / 100 : null;
      };
      const lines = who.map((m, j) => {
        const v = sp.map((x) => { const y = val(m, x); return y === null || Number.isNaN(y) ? null : y; });
        const g = ((TS[d] || {})[m] || {}).Global;
        return { name: g && g[2] < g[3] ? `${m} † (${g[2]}/${g[3]} tasks)` : m, col: rdCol(j), dash: RD_DASHES[j % RD_DASHES.length], w: 2,
          vals: sp.map((x, i) => pct(v[i], x.best)), hover: sp.map((x, i) => hov(m, x.where, v[i], x.best, x.bestM)) };
      });
      // domain arcs and labels (tasks mode: the domain's name at the middle of its spokes)
      const groups = [...new Set(sp.map((x) => x.group))];
      if (spokesBy === "tasks") groups.forEach((g) => { const xs = sp.filter((x) => x.group === g); xs[Math.floor((xs.length - 1) / 2)].label = rdShort(g); });
      const big = one;
      rdPlot($(`rd-plot-${d}`), sp, lines, groups.map((g, gi) => ({ key: g, col: gi % 2 ? mixTo(DEVCOL[d], T.bg, 0.45) : DEVCOL[d] })), { rmax: 122, rel, labelR: 114, groupR: 0, height: big ? 540 : 310, step: st });
      $(`rd-note-${d}`).textContent = spokesBy === "tasks" ? `${sp.length} tasks${floorOut ? `; ${floorOut} of ${nAll} at the floor left out` : ""}` : `${sp.length} domains`;
      $(`rd-lg-${d}`).innerHTML = rdLegend(lines.map((x) => [x.name, x.col, x.dash, 2]));
    });
  }

  // ------------------------------------------------------------------ C. foundation vs task-specific
  // ------------------------------------------------------------------ E. task landscape
  function renderLandscape() {
    const pts = [];
    activeDevices().forEach((dev) => tasksOf(dev).forEach((t) => {
      const s = (D.scores[state.adapt] || {})[t.id] || {};
      const ent = Object.entries(s).filter(([m, v]) => v[0] !== null && FAMILY[m] !== "baseline");
      if (ent.length < 3) return;
      const norms = ent.map(([, v]) => v[0]);
      const bestI = norms.indexOf(Math.max(...norms));
      const noise = median(ent.map(([, v]) => v[1] || 0).filter((x) => x > 0)) || 1e-3;
      pts.push({ t, best: norms[bestI], bestModel: ent[bestI][0], spread: std(norms), disc: std(norms) / noise });
    }));
    const groupKey = state.device === "all" ? (p) => p.t.device : (p) => p.t.category;
    const groups = [...new Set(pts.map(groupKey))];
    const traces = groups.map((g) => {
      const ps = pts.filter((p) => groupKey(p) === g);
      return {
        type: "scatter", mode: "markers", name: state.device === "all" ? DEVLBL[g] : g,
        x: ps.map((p) => p.best), y: ps.map((p) => p.disc),
        marker: { size: 10, opacity: 0.85, color: state.device === "all" ? DEVCOL[g] : CATCOL[g], symbol: ps.map((p) => SYMBOL[p.t.device]), line: { color: T.bg, width: 1 } },
        hovertemplate: ps.map((p) => `<b>${esc(prettyTask(p.t.task))}</b> (${DEVLBL[p.t.device]}, ${esc(p.t.category)})<br>Best: ${esc(p.bestModel)} ${fmt(p.best)}<br>Spread across models: ${fmt(p.spread)}<br>Spread / seed noise: ${fmt(p.disc, 1)}<extra></extra>`),
      };
    });
    plot($("landscape"), traces, {
      height: 470, margin: { l: 64, r: 16, t: 10, b: 80 },
      xaxis: { title: { text: "Best normalized score (0 = Dummy, 1 = perfect)" }, range: [-0.05, 1.02] },
      yaxis: Object.assign({ title: { text: "Spread across models ÷ seed noise" }, type: "log" }, logTicks(traces.flatMap((t) => t.y || []))),
      shapes: [
        { type: "rect", xref: "x", yref: "paper", x0: -0.05, x1: 0.1, y0: 0, y1: 1, fillcolor: "rgba(178,24,43,0.06)", line: { width: 0 } },
        { type: "rect", xref: "x", yref: "paper", x0: 0.8, x1: 1.02, y0: 0, y1: 1, fillcolor: "rgba(26,127,55,0.07)", line: { width: 0 } },
        { type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 2, y1: 2, line: { color: T.muted, dash: "dot", width: 1 } },
      ],
      annotations: [
        { xref: "x", yref: "paper", x: 0.025, y: 1, text: "near floor", showarrow: false, font: { size: 11, color: "#b2182b" } },
        { xref: "x", yref: "paper", x: 0.91, y: 1, text: "near ceiling", showarrow: false, font: { size: 11, color: "#1a7f37" } },
        { xref: "paper", x: 1, xanchor: "right", yref: "y", y: Math.log10(2), text: "spread = 2 × noise", showarrow: false, font: { size: 11, color: T.muted }, yshift: 8 },
      ],
    });
    $("e-take").innerHTML = `${pts.length} tasks: <b>${pts.filter((p) => p.best < 0.1).length}</b> near the floor (best < 0.1), <b>${pts.filter((p) => p.best > 0.8).length}</b> near the ceiling (best > 0.8), <b>${pts.filter((p) => p.disc < 2).length}</b> where models differ by less than twice the seed noise.`;
  }

  // ------------------------------------------------------------------ H. adaptation
  // adaptations from the least to the most adapted encoder: AP-FT last
  const ADAPT_ORDER = ["frozen_mean_linear", "frozen_no-agg_attentive", "lplora-r8_no-agg_attentive", "lpft_no-agg_attentive"];
  // the strategies' names on every picker (segmented buttons, as the filter bar's)
  const ADAPT_BTN = { "frozen_mean_linear": "Frozen linear probe", "frozen_no-agg_attentive": "Frozen attentive probe", "lplora-r8_no-agg_attentive": "AP-LoRA", "lpft_no-agg_attentive": "AP-FT" };
  const adaptSegs = (ids, cur, attr = "a") => ids.map((a) => `<button type="button" class="seg${a === cur ? " on" : ""}" data-${attr}="${a}" aria-pressed="${a === cur}">${ADAPT_BTN[a] || a}</button>`).join("");
  const ADAPT_SHORT = { "frozen_mean_linear": "frozen, linear probe", "frozen_no-agg_attentive": "frozen, attentive probe", "lplora-r8_no-agg_attentive": "AP-LoRA", "lpft_no-agg_attentive": "AP-FT" };
  const AD_ABOUT = {
    summary: "Per device, on the results table's scores. Score: each foundation model's NeuralBench score under each strategy (\u2020: part of the tasks). Gain: the compared strategy's category score minus the reference's, in points (pick both above). Best strategy: the share of the model's tasks each strategy wins (tied: equal best scores). Below: each foundation model's two NeuralBench scores, one panel per device, with Kendall's \u03c4 between the two rankings (1: the same order, 0: unrelated). AP-LoRA: low-rank adapters (rank 8) after the probe phase; AP-FT: the probe phase, then the whole encoder. Hover for values.",
    ranks: "As the paper's rank chart: each foundation model's rank by its NeuralBench score with a frozen encoder read by a linear or an attentive probe, and with AP-FT (the attentive probe first, then the whole encoder), one panel per device, over the foundation models that ran every strategy. In the device's color: the same rank under both frozen probes. Hover a line for its scores.",
    dots: "One row per foundation model: its NeuralBench score under each adaptation strategy (darker = more adapted); dashed: best task-specific model. Every adaptation, whatever the filter bar.",
  };
  // the strategies in grays, darker = more adapted, and a marker shape each (ADAPT_ORDER's order), in every view
  const adCol = (k) => (T === THEMES.dark ? ["#6b7178", "#8f969e", "#c3c8ce", "#ffffff"] : ["#c2c2c2", "#8c8c8c", "#5a5a5a", "#1F2430"])[k];
  const AD_SYM = ["circle-open", "circle", "diamond", "square"];
  const AD_SVG = [(c) => `<circle cx="6" cy="6" r="4" fill="none" stroke="${c}" stroke-width="1.6"/>`, (c) => `<circle cx="6" cy="6" r="4.2" fill="${c}"/>`,
    (c) => `<path d="M6 1.5 L10.5 6 L6 10.5 L1.5 6 Z" fill="${c}"/>`, (c) => `<rect x="2" y="2" width="8" height="8" fill="${c}"/>`];
  const adLegend = (ids) => ids.map((a) => { const k = ADAPT_ORDER.indexOf(a); return `<span><svg width="12" height="12">${AD_SVG[k](adCol(k))}</svg>${esc(ADAPT_SHORT[a])}</span>`; }).join("");
  function renderAdaptSummary(dev) {
    // the results table's scores (D.table: category_scores_perfect.csv per adaptation): NB-<device> score per strategy,
    // category gains over the frozen linear probe; best-strategy share from the per-task scores
    const TS = (a) => ((D.table.scores[a] || {})[dev]) || {};
    const modes = ADAPT_ORDER.filter((a) => Object.entries(TS(a)).some(([m, x]) => FAMILY[m] === "foundation" && x.Global));
    const host = $("h-plots");
    host.className = "";
    $("h-legend").innerHTML = adLegend(modes);
    if (modes.length < 2) { host.innerHTML = `<div class="empty">Only one adaptation strategy has run on ${DEVLBL[dev]}.</div>`; $("h-take").innerHTML = ""; return; }
    // the heatmaps' reference: the frozen linear probe, the least adapted read-out (the take keeps the frozen attentive
    // probe against AP-FT: the same probe, frozen or fine-tuned)
    const { ref, cmp } = adPair(modes);
    const takeRef = modes.includes("frozen_no-agg_attentive") ? "frozen_no-agg_attentive" : ref;
    const glob = (a, m) => (TS(a)[m] || {}).Global || null;  // [mean, sd, n tasks, n tasks of the device]
    const names = [...new Set(modes.flatMap((a) => Object.keys(TS(a))))].filter((m) => FAMILY[m] === "foundation" && inTable(m) && famOK(m) && modes.some((a) => glob(a, m)));
    if (!names.length) { host.innerHTML = `<div class="empty">No foundation model on ${DEVLBL[dev]}.</div>`; return; }
    const best = (m) => Math.max(...modes.map((a) => (glob(a, m) || [-1])[0]));
    const partial = (m) => modes.some((a) => { const g = glob(a, m); return g && g[2] < g[3]; });
    names.sort((a, b) => partial(a) - partial(b) || best(b) - best(a));  // as the rankings: partial entries last
    const ylab = names.map((m) => (partial(m) ? `${m} †` : m));
    const pal = Object.fromEntries(modes.map((a) => [a, adCol(ADAPT_ORDER.indexOf(a))]));
    const TIE = T === THEMES.dark ? "#5a5f66" : "#c8c8c8";
    // B: category gains over the reference strategy (the table's category rows)
    const cats = (D.table.categories[dev] || []).slice();
    const others = ref === cmp ? [] : [cmp];
    const gains = others.map((a) => names.map((m) => cats.map((c) => {
      const x = (TS(a)[m] || {})[c], r = (TS(ref)[m] || {})[c];
      return x && r ? x[0] - r[0] : null;
    })));
    const flat = gains.flat(2).filter((x) => x !== null).map(Math.abs).sort((a, b) => a - b);
    const vmax = Math.max(5, 5 * Math.ceil((flat[Math.floor(0.95 * (flat.length - 1))] || 5) / 5));
    // C: per task, which of the model's strategies wins (per-task scores, clipped to 0-100)
    const sc = (a, t, m) => { const v = ((D.scores[a] || {})[t.id] || {})[m]; return v && v[0] !== null ? 100 * Math.max(0, Math.min(1, v[0])) : null; };
    const share = names.map((m) => {
      const cnt = Object.fromEntries([...modes, "tie"].map((a) => [a, 0]));
      let n = 0;
      tasksOf(dev).forEach((t) => {
        const v = modes.map((a) => sc(a, t, m)), ok = v.filter((x) => x !== null);
        if (ok.length < 2) return;
        const mx = Math.max(...ok), w = modes.filter((_, k) => v[k] !== null && Math.abs(v[k] - mx) < 1e-9);
        cnt[w.length === 1 ? w[0] : "tie"] += 1; n += 1;
      });
      return { n, pct: Object.fromEntries(Object.entries(cnt).map(([a, c]) => [a, n ? (100 * c) / n : 0])) };
    });
    // layout: A | one heatmap per other strategy | color bar | C
    const wA = 1.2, wB = cats.length ? cats.length * 0.11 : 0, wC = 1.0, gap = 0.035;
    const tot = wA + others.length * wB + wC, avail = 1 - gap * (others.length + 1) - 0.06;
    let x = 0;
    const dom = (w) => { const d = [x, x + (avail * w) / tot]; x = d[1] + gap; return d; };
    const dA = dom(wA), dB = others.map(() => dom(wB));
    x += 0.06;
    const dC = dom(wC);
    const traces = [], ann = [];
    const H = Math.max(300, 140 + 24 * names.length);  // a floor: few models (fNIRS) must still leave a plot area
    // A: the NB-<device> score under each strategy, a gray bar from the lowest to the highest
    names.forEach((m, i) => { const v = modes.map((a) => glob(a, m)).filter(Boolean).map((g) => g[0]); traces.push({ type: "scatter", mode: "lines", x: [Math.min(...v), Math.max(...v)], y: [ylab[i], ylab[i]], line: { color: TIE, width: 2.5 }, hoverinfo: "skip", showlegend: false, xaxis: "x", yaxis: "y" }); });
    modes.forEach((a) => {
      const ix = names.map((m, i) => [m, i]).filter(([m]) => glob(a, m));
      traces.push({ type: "scatter", mode: "markers", name: ADAPT_SHORT[a], legendgroup: a, x: ix.map(([m]) => glob(a, m)[0]), y: ix.map(([, i]) => ylab[i]),
        marker: { size: 10, color: pal[a], symbol: AD_SYM[ADAPT_ORDER.indexOf(a)], line: { color: pal[a], width: 1.6 } }, xaxis: "x", yaxis: "y",
        text: ix.map(([m]) => { const g = glob(a, m); return `<b>${esc(m)}</b>${oursTag(m)}<br>${esc(ADAPT_SHORT[a])}: ${nbScore(dev)} ${fmt(g[0], 1)} ± ${fmt(g[1], 1)}${g[2] < g[3] ? `<br>${g[2]}/${g[3]} tasks` : ""}`; }), hovertemplate: "%{text}<extra></extra>" });
    });
    // B: heatmaps of the category gains
    others.forEach((a, j) => {
      const ax = `${j + 2}`;
      traces.push({ type: "heatmap", z: gains[j], x: cats.map(rdShort), y: ylab, zmin: -vmax, zmax: vmax, zmid: 0, xgap: 1, ygap: 1,
        // the device's color for gains, a neutral gray for losses
        colorscale: [[0, T === THEMES.dark ? "#8a8f96" : "#7d7f84"], [0.5, T === THEMES.dark ? "#2a2d31" : "#f7f7f7"], [1, DEVCOL[dev]]],
        showscale: j === others.length - 1, colorbar: { title: { text: "gain<br>(points)", font: { size: 11 } }, thickness: 9, len: 0.75, x: dB[j][1] + 0.01, xanchor: "left", tickfont: { size: 11 } },
        text: gains[j].map((row) => row.map((v) => (v === null ? "" : `${v < 0 ? "\u2212" : ""}${Math.abs(Math.round(v))}`))), texttemplate: "%{text}", textfont: { size: 11 },
        customdata: gains[j].map((row, i) => row.map((v, c) => `<b>${esc(names[i])}</b>, ${esc(cats[c])}<br>${esc(ADAPT_SHORT[a])} vs ${esc(ADAPT_SHORT[ref])}: ${v === null ? "not run" : `${v >= 0 ? "+" : "\u2212"}${fmt(Math.abs(v), 1)} points`}`)),
        hovertemplate: "%{customdata}<extra></extra>", xaxis: `x${ax}`, yaxis: "y" });
      ann.push({ xref: `x${ax} domain`, yref: "paper", x: 0.5, y: 1, yanchor: "bottom", showarrow: false, text: `<b>${esc(ADAPT_BTN[a])}</b><br><span style="font-size:10px">gain over ${esc(ADAPT_BTN[ref])}</span>`, font: { size: 11.5 } });
    });
    // C: stacked best-strategy share
    const cAx = `${others.length + 2}`;
    [...modes, "tie"].forEach((a) => traces.push({ type: "bar", orientation: "h", name: a === "tie" ? "tied" : ADAPT_SHORT[a], legendgroup: a, showlegend: a === "tie",
      x: share.map((sh) => sh.pct[a]), y: ylab, marker: { color: a === "tie" ? TIE : pal[a], line: { color: T.bg, width: 0.8 } },
      text: share.map((sh) => (sh.pct[a] >= 12 ? `${Math.round(sh.pct[a])}` : "")), textposition: "inside", insidetextanchor: "middle", textfont: { size: 11, color: a === "tie" ? T.fg : "#ffffff" },
      customdata: names.map((m, i) => `<b>${esc(m)}</b><br>${a === "tie" ? "tied" : esc(ADAPT_SHORT[a])}: best on ${Math.round(share[i].pct[a])}% of ${share[i].n} tasks`), hovertemplate: "%{customdata}<extra></extra>",
      xaxis: `x${cAx}`, yaxis: "y" }));
    const lay = { height: H, margin: { l: 10, r: 10, t: 66, b: 70 }, barmode: "stack", hovermode: "closest", annotations: [
      { xref: "x domain", yref: "paper", x: 0.5, y: 1, yanchor: "bottom", showarrow: false, text: `<b>${nbScore(dev)}</b><br><span style="font-size:10px">as in the results table</span>`, font: { size: 11.5 } }, ...ann,
      { xref: `x${cAx} domain`, yref: "paper", x: 0.5, y: 1, yanchor: "bottom", showarrow: false, text: "<b>Best strategy</b><br><span style=\"font-size:10px\">share of the tasks</span>", font: { size: 11.5 } }],
      legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom", yref: "container", font: { size: 11 } },
      yaxis: { autorange: "reversed", automargin: true, tickfont: { size: 11 }, categoryorder: "array", categoryarray: ylab },
      xaxis: { domain: dA, title: { text: "points (0 = Dummy, 100 = perfect)", font: { size: 11 } }, rangemode: "tozero", zeroline: false } };
    others.forEach((_, j) => { lay[`xaxis${j + 2}`] = { domain: dB[j], tickangle: -60, tickfont: { size: 11 }, showgrid: false, zeroline: false, anchor: "y" }; });
    lay[`xaxis${cAx}`] = { domain: dC, range: [0, 100], title: { text: "% of the tasks", font: { size: 11 } }, anchor: "y", zeroline: false };
    host.innerHTML = `<div id="h-summary"></div>`;
    plot($("h-summary"), traces, lay);
    // takeaway: the compared strategy's median change over the reference, on the models that ran both
    const both = names.filter((m) => glob(ref, m) && glob(cmp, m));
    const dd = both.map((m) => glob(cmp, m)[0] - glob(ref, m)[0]);
    const sg = (v) => `${v >= 0 ? "+" : "\u2212"}${fmt(Math.abs(v), 1)}`;
    const an = (a) => ({ "frozen_mean_linear": "a frozen linear probe", "frozen_no-agg_attentive": "a frozen attentive probe" }[a] || ADAPT_BTN[a]);
    $("h-take").innerHTML = both.length && ref !== cmp ? `On ${DEVLBL[dev]}, going from ${esc(an(ref))} to ${esc(an(cmp))} changes a foundation model's ${nbScore(dev)} by <b>${sg(median(dd))}</b> points on median (${both.length} models, ${sg(Math.min(...dd))} to ${sg(Math.max(...dd))}).` : "";
  }
  // Kendall's tau-b (ties allowed), as scipy.stats.kendalltau
  function kendallTauB(x, y) {
    let conc = 0, disc = 0, tx = 0, ty = 0;
    for (let i = 0; i < x.length; i++) for (let j = i + 1; j < x.length; j++) {
      const a = Math.sign(x[i] - x[j]), b = Math.sign(y[i] - y[j]);
      if (a && b) { if (a * b > 0) conc++; else disc++; } else if (a) ty++; else if (b) tx++;
    }
    const n0 = conc + disc;
    return n0 ? (conc - disc) / Math.sqrt((n0 + tx) * (n0 + ty)) : NaN;
  }
  function renderAgreement() {
    // per device: each foundation model's NeuralBench score with the reference strategy (x) and the compared one (y),
    // over the models with both; Kendall's tau between the two rankings above each panel (as the paper's Fig. S8)
    const ids = [...D.meta.adaptations].map((a) => a.id);
    const { ref, cmp } = adPair(ids);
    const host = $("h-agree");
    if ($("h-agree-take")) $("h-agree-take").innerHTML = "";
    if (ref === cmp) { window.Plotly && window.Plotly.purge && window.Plotly.purge(host); host.innerHTML = `<div class="empty">Pick two different strategies above.</div>`; return; }
    const panels = DEVIDS.map((d) => {
      const G = (a, m) => (((D.table.scores[a] || {})[d] || {})[m] || {}).Global;
      const fms = Object.keys((D.table.scores[cmp] || {})[d] || {}).filter((m) => FAMILY[m] === "foundation" && G(ref, m) && G(cmp, m));
      return { d, fms, G, tau: fms.length >= 4 ? kendallTauB(fms.map((m) => G(ref, m)[0]), fms.map((m) => G(cmp, m)[0])) : null };
    }).filter((P) => P.fms.length >= 2);
    if (!panels.length) { host.innerHTML = `<div class="empty">No foundation model ran both strategies.</div>`; return; }
    const n = panels.length, G = panelGrid(n, host, 240);
    const traces = [], ann = [], shapes = [], lay = { height: G.height, margin: { l: 50, r: 10, t: 46, b: G.narrow ? 64 : 52 }, showlegend: false, hovermode: "closest", annotations: ann, shapes };
    ann.push(...G.xNote(`${ADAPT_BTN[ref]} (NB score)`));
    panels.forEach((P, k) => {
      const ax = k ? `${k + 1}` : "", xs = P.fms.map((m) => P.G(ref, m)[0]), ys = P.fms.map((m) => P.G(cmp, m)[0]);
      const lo = Math.max(0, Math.floor(Math.min(...xs, ...ys) / 5) * 5 - 2), hi = Math.ceil(Math.max(...xs, ...ys) / 5) * 5 + 2;
      lay[`xaxis${ax}`] = { domain: G.x(k), anchor: `y${ax}`, range: [lo, hi], zeroline: false, tickfont: { size: 10.5 }, title: G.xTitle(k) ? { text: `${ADAPT_BTN[ref]} (NB score)`, font: { size: 11 } } : undefined };
      lay[`yaxis${ax}`] = { domain: G.y(k), anchor: `x${ax}`, range: [lo, hi], zeroline: false, tickfont: { size: 10.5 }, title: G.yTitle(k) ? { text: ADAPT_BTN[cmp], font: { size: 11 } } : undefined };
      shapes.push({ type: "line", xref: `x${ax}`, yref: `y${ax}`, x0: lo, y0: lo, x1: hi, y1: hi, line: { color: T.muted, width: 1, dash: "dash" } });
      traces.push({ type: "scatter", mode: "markers", x: xs, y: ys, xaxis: `x${ax}`, yaxis: `y${ax}`,
        marker: { size: P.fms.map((m) => (isMulti(m) ? 13 : 9)), symbol: P.fms.map((m) => (isMulti(m) ? "star" : "circle")), color: devInk(P.d), opacity: 0.85, line: { color: T.bg, width: 1 } },
        text: P.fms.map((m, i) => `<b>${esc(m)}</b><br>${esc(ADAPT_BTN[ref])}: ${fmt(xs[i], 1)}<br>${esc(ADAPT_BTN[cmp])}: ${fmt(ys[i], 1)}`), hovertemplate: "%{text}<extra></extra>" });
      ann.push({ xref: `x${ax} domain`, yref: `y${ax} domain`, x: 0.5, y: 1, yanchor: "bottom", showarrow: false, font: { size: G.narrow ? 11.5 : 12.5 },
        text: `<b style="color:${devInk(P.d)}">${DEVLBL[P.d]}</b>  ${P.tau === null ? `${P.fms.length} models` : `\u03c4 = ${fmt(P.tau, 2)}${G.narrow ? "<br>" : " "}(${P.fms.length} models)`}` });
    });
    plot(host, traces, lay);
  }
  // the two strategies the section compares (the heatmap and the agreement scatter): a reference and a compared one
  function adPair(avail) {
    const ok = (a) => !avail || avail.includes(a);
    const ref = ok(state.adRef) ? state.adRef : ok("frozen_mean_linear") ? "frozen_mean_linear" : (avail || ADAPT_ORDER)[0];
    let cmp = ok(state.adCmp) ? state.adCmp : ok("frozen_no-agg_attentive") ? "frozen_no-agg_attentive" : (avail || ADAPT_ORDER).find((a) => a !== ref);
    return { ref, cmp: cmp || ref };
  }
  function renderAdPick() {
    const host = $("h-pick");
    if (!host) return;
    const ids = [...D.meta.adaptations].map((a) => a.id).sort((a, b) => ADAPT_ORDER.indexOf(a) - ADAPT_ORDER.indexOf(b));
    const { ref, cmp } = adPair(ids);
    host.innerHTML = `<span class="fb-lbl">Reference</span><div class="segs" id="h-ref">${adaptSegs(ids, ref)}</div>` +
      `<span class="fb-lbl">Compared</span><div class="segs" id="h-cmp">${adaptSegs(ids, cmp)}</div>`;
    host.querySelectorAll("#h-ref button").forEach((b) => (b.onclick = () => { state.adRef = b.dataset.a; scheduleHash(); renderAdaptation(); }));
    host.querySelectorAll("#h-cmp button").forEach((b) => (b.onclick = () => { state.adCmp = b.dataset.a; scheduleHash(); renderAdaptation(); }));
  }
  function renderAdaptation() {
    // the reference / compared pickers and the agreement scatter belong to the summary
    const summary = state.adView !== "ranks";
    $("h-pick").hidden = !summary;
    $("h-agree-wrap").hidden = !summary;
    if (summary) {
      renderAdPick();
      try { renderAgreement(); } catch (e) { console.error("renderAgreement", e); }
    }
    const ad = [...D.meta.adaptations].sort((a, b) => ADAPT_ORDER.indexOf(a.id) - ADAPT_ORDER.indexOf(b.id));
    const view = state.adView === "ranks" ? "ranks" : "summary";
    $("h-tabs").querySelectorAll(".tab").forEach((b) => { b.classList.toggle("on", b.dataset.tab === view); b.onclick = () => { state.adView = b.dataset.tab; renderAdaptation(); }; });
    $("h-about").textContent = AD_ABOUT[view];
    // the summary is per device: tabs (the filter bar's device when one is picked)
    $("h-devtabs").hidden = view !== "summary";
    if (view === "summary") {
      if (state.device !== "all") state.adDevice = state.device;
      const dev = DEVIDS.includes(state.adDevice) ? state.adDevice : DEVIDS[0];
      $("h-devtabs").innerHTML = DEVIDS.map((d) => `<button class="tab${d === dev ? " on" : ""}" data-d="${d}"><span class="devdot" style="background:${DEVCOL[d]}"></span>${DEVLBL[d]}</button>`).join("");
      $("h-devtabs").querySelectorAll(".tab").forEach((b) => (b.onclick = () => pickDevice("adDevice", b.dataset.d, renderAdaptation)));
      renderAdaptSummary(dev);
      return;
    }
    renderAdaptRanks();
  }
  function renderAdaptRanks() {
    // the paper's rank chart (Fig. strategy ranks): each foundation model's rank by its NeuralBench score with a frozen
    // encoder and a linear or an attentive probe, and with AP-FT, one panel per device; the models of the rank agreement
    // table (every strategy run); in the device's color: the same rank with both frozen probes
    const ST = ["frozen_mean_linear", "frozen_no-agg_attentive", "lpft_no-agg_attentive"];
    const host = $("h-plots");
    host.className = "";
    const panels = (state.device !== "all" ? [state.device] : DEVIDS).map((d) => {
      const G = (a, m) => (((D.table.scores[a] || {})[d] || {})[m] || {}).Global;
      const fms = Object.keys((D.table.scores[ST[2]] || {})[d] || {}).filter((m) => FAMILY[m] === "foundation" && famOK(m) && ADAPT_ORDER.every((a) => G(a, m)));
      if (fms.length < 4) return null;
      const R = ST.map((a) => { const o = fms.slice().sort((x, y) => G(a, y)[0] - G(a, x)[0]); return Object.fromEntries(o.map((m, k) => [m, k + 1])); });
      return { d, fms, R, G };
    }).filter(Boolean);
    $("h-legend").innerHTML = panels.length ? `<span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="var(--muted)" stroke-width="1.5"/></svg>one foundation model</span>` +
      `<span><svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="${devInk(panels[0].d)}" stroke-width="2.4"/></svg>same rank with both frozen probes (device color)</span>` : "";
    if (!panels.length) {
      window.Plotly && window.Plotly.purge && window.Plotly.purge(host);
      host.innerHTML = `<div class="empty">Fewer than four foundation models ran every adaptation strategy${state.device !== "all" ? ` on ${DEVLBL[state.device]}` : ""} .</div>`;
      $("h-take").innerHTML = "";
      return;
    }
    // one panel per device, side by side as wide as they fit (the names stay readable)
    const XL = ["Frozen,<br>linear", "Frozen,<br>attentive", "AP-FT"];
    host.innerHTML = `<div class="rk-grid">${panels.map((P) => `<div class="rk-cell" id="h-rk-${P.d}"></div>`).join("")}</div>`;
    panels.forEach((P) => {
      const N = P.fms.length, traces = [], ann = [];
      ann.push({ xref: "paper", yref: "paper", x: 0.5, y: 1, yanchor: "bottom", showarrow: false, text: `<b>${DEVLBL[P.d]}</b>`, font: { size: 14, color: devInk(P.d) } });
      P.fms.forEach((m) => {
        const same = P.R[0][m] === P.R[1][m], col = same ? devInk(P.d) : (T === THEMES.dark ? "#8b9097" : "#9a9ea4");
        traces.push({ type: "scatter", mode: "lines+markers", x: [0, 1, 2], y: P.R.map((r) => r[m]),
          line: { color: col, width: same ? 2.4 : 1.5 }, marker: { size: 7, color: col },
          customdata: ST.map((a) => fmt(P.G(a, m)[0], 1)), text: ST.map((a) => ADAPT_SHORT[a]),
          hovertemplate: `<b>${esc(m)}</b><br>%{text}: rank %{y} of ${N} (score %{customdata})<extra></extra>` });
        ann.push({ x: -0.1, y: P.R[0][m], xanchor: "right", showarrow: false, text: esc(m), font: { size: 11, color: same ? col : T.fg } });
        ann.push({ x: 2.1, y: P.R[2][m], xanchor: "left", showarrow: false, text: esc(m), font: { size: 11, color: same ? col : T.fg } });
      });
      plot($(`h-rk-${P.d}`), traces, { height: 96 + 25 * N, margin: { l: 4, r: 4, t: 30, b: 50 }, showlegend: false, hovermode: "closest", annotations: ann,
        xaxis: { range: [-1.95, 3.95], tickmode: "array", tickvals: [0, 1, 2], ticktext: XL, tickangle: 0, showgrid: false, zeroline: false, tickfont: { size: 11 }, fixedrange: true },
        yaxis: { range: [N + 0.6, 0.4], visible: false, fixedrange: true } });
    });
    const moved = panels.map((P) => `${P.fms.filter((m) => Math.abs(P.R[0][m] - P.R[2][m]) >= 3).length} of ${P.fms.length} on ${DEVLBL[P.d]}`);
    $("h-take").innerHTML = `Rankings depend on the strategy: from a frozen linear probe to AP-FT, foundation models move three ranks or more for ${moved.map((x) => x.replace(/^(\d+)/, "<b>$1</b>")).join(", ")}.`;
  }


  // ------------------------------------------------------------------ I. capability (the sweeps' curves)
  // per device and sweep, each model's mean normalized score over the device's Lite tasks at each level (D.capability,
  // from the renders' perturb_*_curve.csv): foundation models frozen + attentive probe, the others trained on the
  // degraded data
  const CAP_TABS = {
    few_shot: { title: "Training data kept", what: "as the training set shrinks", lbl: (x) => `${+(100 * x).toPrecision(3)}%` },
    noise: { title: "Input SNR", what: "as noise is added to the input", lbl: (x) => `${x < 0 ? "\u2212" : ""}${Math.abs(x)} dB` },
    spatial: { title: "Channels kept", what: "as channels are removed", lbl: (x, xs, axis) => (x === Math.max(...xs) ? "all" : axis === "spatial" ? (x < 1 ? `1/${Math.round(1 / x)}` : `${x}`) : `${Math.round(x)}`) },
  };
  function renderCapability() {
    // the paper's robustness figure (Fig. robustness): rows = sweeps (fewer training data, more noise, fewer channels),
    // columns = devices (one device: its three sweeps side by side); per panel the best model of each type by its clean
    // score on the Lite tasks, or the models the reader picks; chance dotted. The section has its own device and model
    // pickers: the sweeps use a frozen encoder with an attentive probe, whatever the filter bar says.
    const C = D.capability.devices || {};
    const avail = DEVIDS.filter((d) => C[d]);
    const host = $("i-plot"), narrow = ((host.parentElement || host).clientWidth || window.innerWidth) < 760;
    // a phone opens on one device (its sweeps stacked); "All devices" stays a choice, scrolled sideways
    const capDev = avail.includes(state.capDev) ? state.capDev : state.capDev === "all" || !narrow || !avail.length ? "all" : avail[0];
    const devs = capDev === "all" ? avail : [capDev];
    const gray = T === THEMES.dark ? "#9aa0a6" : "#8a8f94";
    const FAMS = [["foundation", "foundation model"], ["task_specific", "task-specific model"], ["handcrafted", "handcrafted features"]];
    const ROWS = [["few_shot", "Fewer training data", "training data kept"], ["noise", "More noise", "SNR of the added noise (dB)"],
      ["spatial", "Fewer channels", "channels kept (fMRI: fraction of the grayordinates)"]];
    const LBL = {
      few_shot: (x) => `${+(100 * x).toPrecision(3)}%`,
      noise: (x) => (x < 0 ? `\u2212${Math.abs(x)}` : `${x}`),
      spatial: (x, xs) => (x === Math.max(...xs) ? "all" : x < 1 ? `1/${Math.round(1 / x)}` : `${Math.round(x)}`),
    };
    const DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"];
    const capFam = (m) => (isOurs(m) ? "foundation" : bbType(m));
    const symOf = (m) => (capFam(m) === "foundation" ? (isMulti(m) ? "star" : "circle") : capFam(m) === "task_specific" ? "square" : "triangle-up");
    const colOf = (f, d) => (f === "foundation" ? devInk(d) : f === "task_specific" ? mixTo(DEVCOL[d], T.bg, 0.45) : gray);
    const shortName = (m) => ({ SimpleConvTimeAgg: "SimpleConv", ShallowFBCSPNet: "ShallowNet", "CortexMAE-ReadyNeuro": "CortexMAE-RN", "Universal Brain Model": "Universal Brain M." }[m] ||
      (m.length > 13 ? `${m.slice(0, 12)}\u2026` : m));
    const modelsOn = (d) => [...new Set(ROWS.flatMap(([k]) => Object.keys((C[d][k] || {}).models || {})))];
    const allModels = [...new Set(devs.flatMap(modelsOn))];
    const picked = (state.capModels || []).filter((m) => allModels.includes(m));
    const custom = picked.length > 0;
    // the pickers: the devices with sweeps, and the models (the best of each type by default)
    const ctl = $("i-ctl"), wasOpen = $("i-pick") && $("i-pick").open;
    const segStyle = (d, on) => (!on ? "" : d === "all" ? "background:var(--fg);border-color:var(--fg);color:var(--bg)" : `background:${DEVCOL[d]};border-color:${DEVCOL[d]};${onInk(DEVCOL[d])}`);
    const devChips = [["all", "All devices"], ...avail.map((d) => [d, DEVLBL[d]])].map(([d, l]) => `<button type="button" class="seg${d === capDev ? " on" : ""}" data-cd="${d}" style="${segStyle(d, d === capDev)}">${l}</button>`).join("");
    const grp = FAMS.map(([f, fl]) => {
      const ms = allModels.filter((m) => capFam(m) === f).sort((a, b) => a.localeCompare(b));
      return ms.length ? `<div class="i-grp"><div class="i-grp-h">${markSvg(f, "var(--muted)")}${fl === "handcrafted features" ? fl : `${fl}s`}</div>` +
        ms.map((m) => `<label><input type="checkbox" value="${esc(m)}"${picked.includes(m) ? " checked" : ""}>${esc(m)}${headDots(avail.filter((d) => modelsOn(d).includes(m)))}</label>`).join("") + "</div>" : "";
    }).join("");
    if (ctl) {
      ctl.innerHTML = `<div class="segs">${devChips}</div>` +
        `<details class="i-pick" id="i-pick"${wasOpen ? " open" : ""}><summary>Models: ${custom ? `${picked.length} picked` : "best of each type"}</summary><div class="i-pop">` +
        `<div class="i-pop-h"><button type="button" class="linkbtn" id="i-best">Best of each type</button><span class="muted">or tick the models to compare</span></div>${grp}</div></details>` +
        (custom || (state.capDev && state.capDev !== (narrow ? avail[0] : "all")) ? `<button type="button" class="linkbtn" id="i-reset" title="All devices, the best model of each type">Reset to the default view</button>` : "") +
        `<span class="i-fixed muted">Frozen encoder, attentive probe</span>`;
      ctl.querySelectorAll("[data-cd]").forEach((b) => (b.onclick = () => { state.capDev = b.dataset.cd; scheduleHash(); renderCapability(); }));
      ctl.querySelectorAll(".i-pick input").forEach((c) => (c.onchange = () => {
        const cur = (state.capModels || []).filter((m) => m !== c.value);
        state.capModels = c.checked ? [...cur, c.value] : cur;
        scheduleHash();
        renderCapability();
      }));
      $("i-best").onclick = () => { state.capModels = []; scheduleHash(); renderCapability(); };
      if ($("i-reset")) $("i-reset").onclick = () => { state.capModels = []; state.capDev = undefined; scheduleHash(); renderCapability(); };
    }
    const glyph = (sym) => markSvg({ circle: "foundation", star: "multi", square: "task_specific", "triangle-up": "handcrafted" }[sym], "var(--muted)", 14);
    $("i-legend").innerHTML = (custom ? [...new Set(picked.map(symOf))].map((sym) => `<span>${glyph(sym)}${{ circle: "foundation model", star: "foundation model pretrained on several devices", square: "task-specific model", "triangle-up": "handcrafted features" }[sym]}</span>`).join("") +
      `<span class="muted">line styles tell the models of one type apart; names at the right end</span>` :
      FAMS.map(([f, fl]) => `<span>${glyph(f === "foundation" ? "circle" : f === "task_specific" ? "square" : "triangle-up")}best ${fl}</span>`).join("") +
      `<span>${glyph("star")}(a star: pretrained on several devices)</span>`) +
      `<span><svg viewBox="0 0 22 14" width="22" height="14"><line x1="1" y1="7" x2="21" y2="7" stroke="${gray}" stroke-width="1.4" stroke-dasharray="1.5 2.5"/></svg>chance</span>`;
    if (!devs.length) {
      window.Plotly && window.Plotly.purge && window.Plotly.purge(host);
      host.innerHTML = `<div class="empty">No robustness sweeps.</div>`;
      $("i-take").innerHTML = "";
      return;
    }
    // the clean score on the Lite tasks (the results table's Clean row), else the mean of the sweeps' clean levels
    const clean = (d, m) => {
      const v = (((D.table.capability[d] || {}).scores || {})[m] || {}).clean;
      if (v && v[2] >= v[3] / 2) return v[0];
      const ys = ROWS.map(([k]) => (C[d][k] && C[d][k].models[m] ? C[d][k].models[m].y : null)).filter(Boolean).map((y) => 100 * y[y.length - 1]);
      return ys.length ? mean(ys) : -1;
    };
    const bestOf = (d) => {
      const all = modelsOn(d), out = {};
      FAMS.forEach(([f]) => { const ms = all.filter((m) => capFam(m) === f).sort((a, b) => clean(d, b) - clean(d, a)); if (ms.length) out[f] = ms[0]; });
      return out;
    };
    const one = devs.length === 1, stack = one && narrow;  // stack: one device on a phone, its sweeps one under the other
    host.style.minWidth = stack ? "0" : "";
    if ($("i-hint")) $("i-hint").hidden = !(narrow && !one);
    const nCol = stack ? 1 : one ? ROWS.length : devs.length;
    const x0 = stack ? 0.06 : 0.045, gapX = nCol > 1 ? (one ? 0.06 : 0.03) : 0, wX = (1 - x0 - gapX * (nCol - 1)) / nCol;
    const top = one && !stack ? 0.9 : 0.955, gapY = stack ? 0.1 : 0.125, hY = one && !stack ? top - 0.04 : (top - 2 * gapY) / 3;
    const traces = [], ann = [], shapes = [];
    const lay = { height: stack ? 3 * 250 + 90 : one ? 400 : 3 * 235 + 120, margin: { l: 28, r: one ? 8 : 44, t: one ? 30 : 34, b: 64 }, showlegend: false, hovermode: "closest", annotations: ann, shapes };
    const lead = { few_shot: [], noise: [], spatial: [] };
    devs.forEach((d, di) => {
      const best = bestOf(d);
      const show = custom ? picked : FAMS.map(([f]) => best[f]).filter(Boolean);
      if (!one) {
        const xd = [x0 + di * (wX + gapX), x0 + di * (wX + gapX) + wX];
        ann.push({ xref: "paper", yref: "paper", x: (xd[0] + xd[1]) / 2, y: 1, yanchor: "bottom", showarrow: false, text: `<b>${DEVLBL[d]}</b>`, font: { size: 15, color: devInk(d) } });
      }
      ROWS.forEach(([k, rowLbl, xLbl], ri) => {
        const ci = stack ? 0 : one ? ri : di, rj = one && !stack ? 0 : ri;
        const n = di * ROWS.length + ri + 1, ax = n === 1 ? "" : `${n}`;
        const xd = [x0 + ci * (wX + gapX), x0 + ci * (wX + gapX) + wX];
        const yd = [top - rj * (hY + gapY) - hY, top - rj * (hY + gapY)];
        if (one) ann.push({ xref: "paper", yref: "paper", x: (xd[0] + xd[1]) / 2, y: stack ? yd[1] : 1, yanchor: "bottom", showarrow: false, text: `<b>${rowLbl}</b>`, font: { size: 13.5 } });
        else if (ci === 0) ann.push({ xref: "paper", yref: "paper", x: -0.005, y: (yd[0] + yd[1]) / 2, xanchor: "right", yanchor: "middle", textangle: -90, showarrow: false, text: `<b>${rowLbl}</b>`, font: { size: 12.5 } });
        const sw = C[d][k];
        lay[`xaxis${ax}`] = { domain: xd, anchor: `y${ax}`, showgrid: false, zeroline: false, tickfont: { size: 10.5 }, showline: true, linecolor: T.border, ticks: "outside", ticklen: 3, tickcolor: T.border };
        lay[`yaxis${ax}`] = { domain: yd, anchor: `x${ax}`, zeroline: false, tickfont: { size: 10.5 }, title: ci === 0 ? { text: "score", font: { size: 11 } } : undefined };
        if (!sw) { lay[`xaxis${ax}`].visible = false; lay[`yaxis${ax}`].visible = false; return; }
        // the degraded levels evenly spaced, the clean level last; on the noise and channel axes past a break, as in the paper
        const nx = sw.x.length, brk = k !== "few_shot";
        const pos = sw.x.map((_, i) => (i < nx - 1 || !brk ? i : nx));
        const lbl = sw.x.map((x) => LBL[k](x, sw.x));
        const xa = lay[`xaxis${ax}`];
        Object.assign(xa, { tickmode: "array", tickvals: pos, ticktext: lbl, range: [-0.45, pos[nx - 1] + 2.7] });
        // every panel names its axis; fMRI's spatial sweep keeps a fraction of each model's input units
        const FMRI_SP = "fraction kept of the grayordinates, flat-map<br>pixels, vertices or parcels of each model's input";
        xa.title = { text: k === "spatial" ? (d === "fmri" ? FMRI_SP : "channels kept") : k === "noise" ? "SNR (dB)" : "training data kept", font: { size: one ? 11 : 10 }, standoff: 2 };
        if (brk) {
          const xb = (pos[nx - 2] + pos[nx - 1]) / 2;
          [-0.09, 0.09].forEach((o) => shapes.push({ type: "line", xref: `x${ax}`, yref: `y${ax} domain`, x0: xb + o - 0.08, x1: xb + o + 0.08, y0: -0.035, y1: 0.035, line: { color: T.muted, width: 1 } }));
        }
        let ymax = 1;
        if (sw.chance) {
          const c0 = 100 * mean(sw.chance), yc = pos.map(() => c0);  // chance: one level, its mean over the sweep's levels
          ymax = Math.max(ymax, ...yc);
          traces.push({ type: "scatter", mode: "lines", x: pos, y: yc, line: { color: gray, width: 1, dash: "dot" }, hoverinfo: "skip", xaxis: `x${ax}`, yaxis: `y${ax}` });
        }
        const ends = [], nOfFam = {};
        let hard = null;
        show.forEach((m) => {
          const c = sw.models[m];
          if (!c) return;
          const f = capFam(m), fl = FAMS.find(([x]) => x === f)[1];
          const kf = (nOfFam[f] = (nOfFam[f] === undefined ? -1 : nOfFam[f]) + 1);
          const y = c.y.map((v) => 100 * v), col = colOf(f, d), part = c.n_tasks < sw.n_tasks_total;
          ymax = Math.max(ymax, ...y);
          if (!hard || y[0] > hard.y) hard = { f, y: y[0] };
          const hov = `<b>${esc(m)}</b>, ${custom ? fl : `best ${fl}`} on ${DEVLBL[d]}<br>${rowLbl}: %{text}<br>Score: %{y:.1f}${part ? `<br>${c.n_tasks} of ${sw.n_tasks_total} tasks` : ""}<extra></extra>`;
          const sym = symOf(m), mk = { symbol: sym, size: sym === "star" ? 10 : 7.5, color: col, line: { color: T.bg, width: 1 } };
          const lineDash = custom ? DASHES[kf % DASHES.length] : f === "handcrafted" ? "dash" : "solid", w = f === "foundation" ? 2.2 : 1.8;
          const cut = brk ? nx - 1 : nx;
          traces.push({ type: "scatter", mode: "lines+markers", x: pos.slice(0, cut), y: y.slice(0, cut), text: lbl.slice(0, cut), line: { color: col, width: w, dash: lineDash }, marker: mk, hovertemplate: hov, xaxis: `x${ax}`, yaxis: `y${ax}` });
          if (brk) traces.push({ type: "scatter", mode: "lines+markers", x: pos.slice(nx - 2), y: y.slice(nx - 2), text: lbl.slice(nx - 2),
            line: { color: col, width: w, dash: lineDash }, marker: { ...mk, size: [0, mk.size] }, hovertemplate: hov, xaxis: `x${ax}`, yaxis: `y${ax}` });
          ends.push({ y: y[nx - 1], text: shortName(m), col, m });
        });
        if (hard) lead[k].push(hard.f);
        const yr = [0, Math.max(ymax * 1.12, 5)];
        lay[`yaxis${ax}`].range = yr;
        // the names at the clean end, spread apart
        ends.sort((a, b) => b.y - a.y);
        const gap = 0.11 * (yr[1] - yr[0]);
        ends.forEach((e, i) => { e.ty = i ? Math.min(e.y, ends[i - 1].ty - gap) : e.y; });
        const lift = Math.max(0, yr[0] + gap / 2 - (ends.length ? ends[ends.length - 1].ty : 0));
        ends.forEach((e) => ann.push({ xref: `x${ax}`, yref: `y${ax}`, x: pos[nx - 1] + 0.3, y: e.ty + lift, xanchor: "left", yanchor: "middle", showarrow: false,
          text: esc(e.text), hovertext: esc(e.m), font: { size: 10.5, color: e.col } }));
      });
    });
    plot(host, traces, lay);
    const nF = (k) => lead[k].filter((f) => f === "foundation").length, nDev = devs.length;
    $("i-take").innerHTML = custom ? "The models picked, on each sweep they ran (a model missing from a panel has no sweep there)." :
      nDev > 1 ? `At the hardest level, a foundation model is the best on <b>${nF("few_shot")}</b> of ${nDev} devices with 1% of the training data, <b>${nF("noise")}</b> at \u221218 dB and <b>${nF("spatial")}</b> with 2 channels (fMRI: 1/256 of the input units).` :

      `The best model of each type on each sweep of ${DEVLBL[devs[0]]}, by its clean score on the Lite tasks.`;
    // the main model's sweeps come from its current checkpoint; a device without them yet has none
    const main = D.meta.main_model, noMain = main ? avail.filter((d) => !modelsOn(d).includes(main)) : [];
    if ($("i-note")) $("i-note").textContent = main && noMain.length && noMain.length < avail.length ? `${main}: no sweeps of its current checkpoint yet on ${noMain.map((d) => DEVLBL[d]).join(" and ")}.` : "";
  }


  // ------------------------------------------------------------------ K. evaluation protocol (the paper's Fig. S8)
  // small multiples: one row of panels on a wide screen, two columns on a phone (titles above each panel)
  function panelGrid(n, host, rowH) {
    const narrow = (host.clientWidth || window.innerWidth) < 760, cols = narrow ? Math.min(2, n) : n, rows = Math.ceil(n / cols);
    const gx = narrow ? 0.14 : 0.04, gy = rows > 1 ? 0.22 / rows * 1.6 : 0, w = (1 - gx * (cols - 1)) / cols, h = (1 - gy * (rows - 1)) / rows;
    return {
      narrow, height: narrow ? rows * rowH + 40 : 330,
      x: (k) => { const c = k % cols; return [c * (w + gx), c * (w + gx) + w]; },
      y: (k) => { const top = 1 - Math.floor(k / cols) * (h + gy); return [top - h, top]; },
      yTitle: (k) => k % cols === 0,
      xTitle: (k) => !narrow && k === Math.floor(n / 2),
      // on a phone the x title is one line under the grid
      xNote: (text) => (narrow ? [{ xref: "paper", yref: "paper", x: 0.5, y: 0, yshift: -38, yanchor: "top", showarrow: false, text, font: { size: 11 } }] : []),
    };
  }
  function renderProtocol() {
    const P = D.protocol, host = $("p-lite");
    if (!host) return;
    if (!P) { $("protocol-sec").hidden = true; return; }
    // a: each reference model's Lite score against its Extended score, per device with a Lite suite
    const devs = DEVIDS.filter((d) => P.lite[d] && Object.keys(P.lite[d].models || {}).length);
    const n = devs.length, G = panelGrid(n, host, 260);
    const traces = [], ann = [], shapes = [], lay = { height: G.height, margin: { l: 50, r: 10, t: 58, b: G.narrow ? 64 : 52 }, showlegend: false, hovermode: "closest", annotations: ann, shapes };
    ann.push(...G.xNote("Extended score"));
    devs.forEach((d, k) => {
      const L = P.lite[d], ms = Object.keys(L.models), xs = ms.map((m) => L.models[m][0]), ys = ms.map((m) => L.models[m][1]);
      const lo = Math.max(0, Math.floor(Math.min(...xs, ...ys) / 5) * 5 - 2), hi = Math.ceil(Math.max(...xs, ...ys) / 5) * 5 + 2, ax = k ? `${k + 1}` : "";
      lay[`xaxis${ax}`] = { domain: G.x(k), anchor: `y${ax}`, range: [lo, hi], zeroline: false, tickfont: { size: 10.5 }, title: G.xTitle(k) ? { text: "Extended score", font: { size: 11 } } : undefined };
      lay[`yaxis${ax}`] = { domain: G.y(k), anchor: `x${ax}`, range: [lo, hi], zeroline: false, tickfont: { size: 10.5 }, title: G.yTitle(k) ? { text: "Lite score", font: { size: 11 } } : undefined };
      shapes.push({ type: "line", xref: `x${ax}`, yref: `y${ax}`, x0: lo, y0: lo, x1: hi, y1: hi, line: { color: T.muted, width: 1, dash: "dash" } });
      traces.push({ type: "scatter", mode: "markers", x: xs, y: ys, xaxis: `x${ax}`, yaxis: `y${ax}`,
        marker: { size: ms.map((m) => (isMulti(m) ? 13 : 9)), symbol: ms.map((m) => TYPE_SYM[typeOf(m)] || "circle"), color: devInk(d), opacity: 0.85, line: { color: T.bg, width: 1 } },
        text: ms.map((m, i) => `<b>${esc(m)}</b><br>Extended ${fmt(xs[i], 1)}, Lite ${fmt(ys[i], 1)}`), hovertemplate: "%{text}<extra></extra>" });
      ann.push({ xref: `x${ax} domain`, yref: `y${ax} domain`, x: 0.5, y: 1, yanchor: "bottom", showarrow: false, font: { size: G.narrow ? 11.5 : 12 },
        text: `<b style="color:${devInk(d)}">${DEVLBL[d]}</b>  \u03c1 = ${fmt(L.spearman, 2)}<br><span style="font-size:${G.narrow ? 9.5 : 10}px">held-out ${fmt(L.held_out, 2)} (random ${fmt(L.random, 2)}),${G.narrow ? "<br>" : " "}${fmt(L.cost, 0)}% of ${d === "fmri" ? "NeuralBench" : "Extended"}'s time</span>` });
    });
    plot(host, traces, lay);
    $("p-take").innerHTML = `The Lite suites rank the reference models as Extended does (Spearman \u03c1 ${devs.map((d) => `<b>${fmt(P.lite[d].spearman, 2)}</b> on ${DEVLBL[d]}`).join(", ")}) for a few percent of its training time.`;
    $("p-about").innerHTML = "As in the paper's appendix on the robustness of the evaluation protocol. Top: each reference model's NeuralBench score on its device's Lite suite (seven default datasets, one per task category; NB-fNIRS has none) against its Extended score, with Spearman's \u03c1; held-out: the suite selection rerun on half of the reference models and scored on the other half (mean over 200 halves), against suites of one random default dataset per category; and the suite's training time as a share of Extended's. " +
      "NB-fMRI has no Extended variant: its suite's time is a share of NeuralBench's.";
  }

  // ------------------------------------------------------------------ G/J. scaling & cost
  function renderScaling() {
    // NeuralBench score of one device (the filter bar's, else the chips here) against the chosen x
    if (state.gX) $("g-x").value = state.gX;
    const xk = $("g-x").value;
    const dev = localDevice("scaleDevice", $("g-dev"), renderScaling);
    const xLab = { n_params: "Parameters", gpu_hours: "GPU-hours to run NeuralBench (training)", year: "Release", pretrain_n_hours: "Pretraining data (hours)" }[xk];
    const pts = [];
    Object.entries(D.models).forEach(([m, md]) => {
      if (!famOK(m) || FAMILY[m] === "baseline" || !md.devices.includes(dev) || md.device_global[dev] === undefined) return;
      // release: the month when known (YYYY-MM), else the middle of the year
      const x = xk === "gpu_hours" ? (md.gpu_hours || {})[dev] || null : xk === "year" ? (md.release ? `${md.release}-15` : md.year ? `${md.year}-07-01` : null) : md[xk];
      if (x === null || x === undefined) return;
      pts.push({ m, x, y: 100 * md.device_global[dev], fam: FAMILY[m], md });
    });
    // foundation models pretrained on several devices in gray; every foundation model a circle
    const scType = (m) => (FAMILY[m] === "foundation" ? (isMultiPre(m) ? "multi" : "foundation") : typeOf(m));
    const xv = (x) => (xk === "year" ? new Date(x).getTime() : Math.log10(x));
    const xsAll = pts.map((p) => xv(p.x)).filter(Number.isFinite), xLo = Math.min(...xsAll), xHi = Math.max(...xsAll);
    const edgeOf = (x) => (xHi > xLo ? (xv(x) - xLo) / (xHi - xLo) : 0.5);  // labels at the plot's edges point inwards
    const SC_LBL = { ...TYPE_LBL, multi: "foundation model pretrained on several devices" };
    const traces = ["foundation", "multi", "task_specific", "handcrafted"].map((ty) => {
      const ps = pts.filter((p) => scType(p.m) === ty), f = ty === "task_specific" ? "classic" : ty === "handcrafted" ? "baseline" : "foundation";
      return { type: "scatter", mode: "markers+text", name: SC_LBL[ty], x: ps.map((p) => p.x), y: ps.map((p) => p.y), text: ps.map((p) => p.m), textposition: ps.map((p) => (edgeOf(p.x) < 0.08 ? "top right" : edgeOf(p.x) > 0.92 ? "top left" : "top center")), textfont: { size: 11, color: T.muted },
        marker: { size: 11, color: ty === "multi" ? MULTI_GRAY() : ty === "foundation" ? devInk(dev) : ty === "task_specific" ? mixTo(DEVCOL[dev], T.bg, 0.45) : (T === THEMES.dark ? "#9aa0a6" : "#8a8f94"), symbol: ty === "multi" ? "circle" : TYPE_SYM[ty], line: { color: T.bg, width: 1 } },
        hovertemplate: ps.map((p) => `<b>${esc(p.m)}</b><br>${xLab}: ${xk === "year" ? (p.md.release || `${p.md.year} (month unknown)`) : typeof p.x === "number" && p.x > 1e4 ? p.x.toExponential(2) : fmt(p.x, 1)}<br>${nbScore(dev)}: ${fmt(p.y, 1)}<extra></extra>`) };
    });
    const logX = xk !== "year", dateX = xk === "year";
    const hl = state.scaleHighlight && pts.find((p) => p.m === state.scaleHighlight);
    if (hl) traces.push({ type: "scatter", mode: "markers", name: hl.m, x: [hl.x], y: [hl.y], showlegend: false, hoverinfo: "skip",
      marker: { size: 26, symbol: "circle-open", color: T.fg, line: { width: 2.5, color: T.fg } } });
    // least-squares line of y on x (on log10 x for the log axes) over every plotted model, with Pearson's r
    const toNum = (x) => (dateX ? new Date(x).getTime() / (365.25 * 864e5) + 1970 : x);  // dates as fractional years for the fit
    const fx = pts.map((p) => (logX ? Math.log10(p.x) : toNum(p.x))), fy = pts.map((p) => p.y);
    let fit = null;
    if (pts.length >= 3) {
      const mx = mean(fx), my = mean(fy);
      let sxy = 0, sxx = 0, syy = 0;
      fx.forEach((v, i) => { sxy += (v - mx) * (fy[i] - my); sxx += (v - mx) ** 2; syy += (fy[i] - my) ** 2; });
      if (sxx > 0 && syy > 0) {
        const b = sxy / sxx, a = my - b * mx, ends = [Math.min(...fx), Math.max(...fx)];
        fit = { r: sxy / Math.sqrt(sxx * syy), b };
        traces.push({ type: "scatter", mode: "lines", name: `Linear fit${logX ? " (log x)" : ""}: r = ${fit.r.toFixed(2)}`,
          x: ends.map((v) => (logX ? 10 ** v : dateX ? new Date((v - 1970) * 365.25 * 864e5).toISOString().slice(0, 10) : v)), y: ends.map((v) => a + b * v), line: { color: T.fg, width: 1.6, dash: "dash" }, hoverinfo: "skip" });
      }
    }
    // the figure's container is #g-plot, not #scaling: a host that gives headings slug ids (the h2 "Scaling") would
    // make getElementById find the heading and draw the plot inside it
    plot($("g-plot"), traces, { height: 470, margin: { l: 64, r: 16, t: 10, b: 80 },
      xaxis: Object.assign({ title: { text: xLab }, type: logX ? "log" : dateX ? "date" : "linear" }, logX ? logTicks(pts.map((p) => p.x)) : {}),
      yaxis: { title: { text: nbScore(dev) } } });
    const rho = spearman(pts.map((p) => toNum(p.x)), pts.map((p) => p.y));
    const noCost = xk === "gpu_hours" && !Object.values(D.models).some((md) => (md.gpu_hours || {})[dev]);
    const per = { n_params: "per 10\u00d7 parameters", gpu_hours: "per 10\u00d7 GPU-hours", pretrain_n_hours: "per 10\u00d7 pretraining hours", year: "per year" }[xk];
    $("g-take").innerHTML = noCost ? `No compute statistics for ${DEVLBL[dev]}.` : !fit ? `Too few models on ${DEVLBL[dev]} with a value for this axis.` :
      `On ${DEVLBL[dev]}, the score ${fit.b >= 0 ? "rises" : "falls"} by <b>${fmt(Math.abs(fit.b), 1)}</b> points ${per} (Pearson r = ${fit.r.toFixed(2)}, Spearman \u03c1 = ${fmt(rho, 2)}; ${pts.length} models).`;
  }

  // ------------------------------------------------------------------ Explore the benchmark
  // grays for the other entries, the page's accent for NeuralBench (device colors stay for devices)
  const KINDCOL_L = { benchmark: "#5f656c", model: "#a9afb6", "benchmark + model": "#9C6F00" };
  const KINDCOL_D = { benchmark: "#c3c8ce", model: "#7c838b", "benchmark + model": "#FCC419" };
  const KINDCOL = new Proxy({}, { get: (_, k) => (T === THEMES.dark ? KINDCOL_D : KINDCOL_L)[k], ownKeys: () => Object.keys(KINDCOL_L), getOwnPropertyDescriptor: () => ({ enumerable: true, configurable: true }) });
  const KINDLBL = { benchmark: "Benchmark", model: "Model paper", "benchmark + model": "NeuralBench (this work)" };
  const METRIC_LBL = { n_tasks: "Downstream tasks", n_datasets: "Downstream datasets", n_subjects: "Subjects", n_hours: "Hours of recordings" };
  const LABELED = new Set(["NeuralBench", "NeuralBench-Extended", "NeuralBench-EEG v1.0", "MOABB v1.5", "OmniEEG-Bench", "EEG-Arena", "NeuroAtlas", "NeuroSTORM",
    "Brain4FMs", "BrainOmni", "Brain-OF", "iMINDBench", "Neuroprobe", "BrainWave", "AdaBrain"]);
  const fmtN = (v) => (v === null || v === undefined ? "n/a" : v >= 10000 ? `${(v / 1000).toFixed(1)}k` : v < 10 && v % 1 ? v.toFixed(1) : Math.round(v).toLocaleString());
  const siFmt = (t) => (t >= 1e9 ? `${+(t / 1e9).toPrecision(3)}G` : t >= 1e6 ? `${+(t / 1e6).toPrecision(3)}M` : t >= 1e3 ? `${+(t / 1e3).toPrecision(3)}k` : `${+t.toPrecision(3)}`);
  function logTicks(values) {
    const v = values.filter((x) => x > 0);
    if (!v.length) return {};
    const lo = Math.min(...v), hi = Math.max(...v), decades = Math.log10(hi / lo) > 2.5, ticks = [];
    for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)) + 1; e++) {
      (decades ? [1] : [1, 2, 5]).forEach((m) => { const t = m * 10 ** e; if (t >= lo / (decades ? 10 : 2.2) && t <= hi * (decades ? 10 : 2.2)) ticks.push(t); });
    }
    return { tickvals: ticks, ticktext: ticks.map(siFmt) };
  }
  function logAxis(title, values) {
    const v = values.filter((x) => x > 0), lo = Math.min(...v), hi = Math.max(...v), ticks = [];
    for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)) + 1; e++) [1, 2, 5].forEach((m) => { const t = m * 10 ** e; if (t >= lo / 2.2 && t <= hi * 2.2 && t >= 1) ticks.push(t); });
    return { type: "log", title: { text: title }, tickvals: ticks, ticktext: ticks.map((t) => (t >= 1000 ? `${t / 1000}k` : String(t))) };
  }
  const chipRow = (key, opts, cur, onPick) => {
    const span = document.createElement("span");
    span.innerHTML = opts.map(([id, lbl, col]) => `<span class="chip${id === cur ? " on" : ""}" data-v="${id}" style="border-color:${col};${id === cur ? `background:${col};${col === "var(--fg)" ? "color:var(--bg)" : onInk(col)}` : ""}">${lbl}</span>`).join("");
    span.querySelectorAll(".chip").forEach((c) => (c.onclick = () => onPick(c.dataset.v)));
    return span;
  };
  const devOpts = () => [["all", "All devices", "var(--fg)"]].concat(DEVIDS.map((d) => [d, DEVLBL[d], DEVCOL[d]]));

  function cmpValue(e, metric, dev) {
    // value of one comparison entry on one device ("all" = whole benchmark); flag = value covers several devices
    if (dev === "all") return { v: e[metric], flag: false };
    if (!e.devices.includes(dev)) return null;
    if (e.per_device && e.per_device[dev]) return { v: e.per_device[dev][metric] ?? null, flag: false };
    if (metric === "n_tasks") return { v: e.tasks_per_device ? e.tasks_per_device[dev] ?? null : null, flag: false };
    return { v: e[metric], flag: e.devices.length > 1 };
  }
  function renderCompare(ctl, body, body2) {
    const dev = state.exDev || "all", view = state.exView || "scatter";
    const xk = state.exX || "n_tasks", yk = state.exY || "n_datasets";
    ctl.appendChild(chipRow("exDev", devOpts(), dev, (v) => { state.exDev = v; renderExplore(); }));
    const sel = (id, cur, opts) => `<select id="${id}">${opts.map(([v, l]) => `<option value="${v}"${v === cur ? " selected" : ""}>${l}</option>`).join("")}</select>`;
    const mopts = Object.entries(METRIC_LBL);
    const extra = document.createElement("span");
    extra.className = "controls";
    extra.innerHTML = `<label>View ${sel("ex-view", view, [["scatter", "scatter"], ["bars", "ranking"]])}</label>` +
      (view === "scatter" ? `<label>x ${sel("ex-x", xk, mopts)}</label><label>y ${sel("ex-y", yk, mopts)}</label>` : `<label>Rank by ${sel("ex-x", xk, mopts)}</label>`);
    ctl.appendChild(extra);
    extra.querySelector("#ex-view").onchange = (e) => { state.exView = e.target.value; renderExplore(); };
    extra.querySelector("#ex-x").onchange = (e) => { state.exX = e.target.value; renderExplore(); };
    if (extra.querySelector("#ex-y")) extra.querySelector("#ex-y").onchange = (e) => { state.exY = e.target.value; renderExplore(); };

    const rows = D.comparison.map((e) => ({ e, x: cmpValue(e, xk, dev), y: cmpValue(e, yk, dev) })).filter((r) => r.x !== null);
    const hoverOf = (e) => {
      const per = e.tasks_per_device && e.devices.length > 1 ? ` (${e.n_task_pairs ? `${e.n_task_pairs} task-device pairs: ` : ""}${Object.entries(e.tasks_per_device).map(([d, n]) => `${DEVLBL[d]} ${n}`).join(", ")})` : "";
      return `<b>${esc(e.ours ? "NeuralBench (this work)" : e.ext ? "NeuralBench-Extended (this work)" : e.name)}</b> (${KINDLBL[e.kind] || e.kind}${e.date ? `, ${e.date.slice(0, 7)}` : ""})<br>Devices: ${e.devices.map((d) => DEVLBL[d]).join(", ")}<br>` +
        `Tasks: ${fmtN(e.n_tasks)}${per}<br>Datasets: ${fmtN(e.n_datasets)}<br>Subjects: ${fmtN(e.n_subjects)}, Hours: ${fmtN(e.n_hours)}` +
        (e.note ? `<br><i>${esc(e.note.length > 160 ? e.note.slice(0, 157) + "…" : e.note)}</i>` : "") + (e.url ? "<br><i>Click to open the paper</i>" : "");
    };
    let shown = [];
    if (view === "scatter") {
      shown = rows.filter((r) => r.y !== null && r.x.v && r.y.v);
      // color: the entry's device (gray for several devices), NeuralBench a star in the text color; shape: benchmark or model paper
      const grp = (e) => (e.ours ? "ours" : e.ext ? "ext" : e.devices.length === 1 ? e.devices[0] : "multi");
      const GCOL = (g) => (g === "ours" || g === "ext" ? T.fg : g === "multi" ? (T === THEMES.dark ? "#9aa0a6" : "#8a8f94") : DEVCOL[g]);
      const GLBL = { ours: "NeuralBench (this work)", ext: "NeuralBench-Extended", multi: "several devices", ...DEVLBL };
      const narrowC = (body.clientWidth || window.innerWidth) < 760;
      const traces = [...DEVIDS, "multi", "ext", "ours"].map((k) => {
        const rs = shown.filter((r) => grp(r.e) === k);
        return {
          type: "scatter", mode: "markers+text", name: GLBL[k], x: rs.map((r) => r.x.v), y: rs.map((r) => r.y.v),
          text: rs.map((r) => (LABELED.has(r.e.name) && (!narrowC || r.e.ours) ? (r.e.ours ? "NeuralBench (this work)" : r.e.name) + (r.x.flag || r.y.flag ? "*" : "") : "")),
          textposition: rs.map((r) => (r.e.ours || r.e.ext ? "middle left" : r.e.name === "NeuralBench-EEG v1.0" ? "middle left" : "top center")), textfont: { size: rs.map((r) => (r.e.ours ? 13 : 11)), color: rs.map((r) => (r.e.ours ? T.fg : T.muted)) },
          marker: { size: rs.map((r) => (r.e.ours ? 26 : r.e.ext ? 22 : 8 + 4 * (r.e.devices.length - 1))), color: GCOL(k), opacity: rs.map((r) => (r.e.ext ? 0.45 : r.e.ours || LABELED.has(r.e.name) ? 0.95 : 0.6)),
            symbol: rs.map((r) => (r.e.ours ? "star" : r.e.ext ? "star-open" : r.e.kind === "model" ? "diamond" : "circle")), line: { color: rs.map((r) => (r.e.ext ? T.fg : T.bg)), width: rs.map((r) => (r.e.ext ? 2 : 1)) } },
          customdata: rs.map((r) => r.e.url || ""), hovertext: rs.map((r) => hoverOf(r.e)), hoverinfo: "text", cliponaxis: false,
          showlegend: k !== "ext",
        };
      });
      plot(body, traces, { height: narrowC ? 560 : 470, margin: { l: 64, r: 20, t: 10, b: narrowC ? 150 : 60 }, xaxis: logAxis(METRIC_LBL[xk], shown.map((r) => r.x.v)),
        yaxis: logAxis(METRIC_LBL[yk], shown.map((r) => r.y.v)), legend: { orientation: "h", y: narrowC ? -0.24 : -0.16, yanchor: "top" } });
    } else {
      shown = rows.filter((r) => r.x.v).sort((a, b) => a.x.v - b.x.v);
      plot(body, [{
        type: "bar", orientation: "h", x: shown.map((r) => r.x.v), y: shown.map((r) => r.e.name + (r.x.flag ? "*" : "")),
        marker: { color: shown.map((r) => (r.e.ours || r.e.ext ? T.fg : r.e.devices.length === 1 ? DEVCOL[r.e.devices[0]] : (T === THEMES.dark ? "#9aa0a6" : "#8a8f94"))), opacity: shown.map((r) => (r.e.ours ? 1 : 0.75)), line: { color: shown.map((r) => (r.e.ours ? T.fg : "rgba(0,0,0,0)")), width: 1.5 } },
        customdata: shown.map((r) => r.e.url || ""), hovertext: shown.map((r) => hoverOf(r.e)), hoverinfo: "text",
        text: shown.map((r) => fmtN(r.x.v)), textposition: "outside", textfont: { size: 11, color: T.muted }, cliponaxis: false,
      }], { height: 80 + 19 * shown.length, margin: { l: 150, r: 40, t: 6, b: 40 }, xaxis: logAxis(METRIC_LBL[xk], shown.map((r) => r.x.v)), yaxis: { tickfont: { size: 11 } }, showlegend: false });
    }
    if (!body._nbClick && body.on) {
      body.on("plotly_click", (ev) => { const u = ev.points && ev.points[0] && ev.points[0].customdata; if (u) window.open(u, "_blank", "noopener"); });
      body._nbClick = true;
    }
    body2.innerHTML = "";
    const ours = rows.find((r) => r.e.ours), others = rows.filter((r) => !r.e.ours && !r.e.ext && r.x.v && !r.x.flag);
    const best = others.sort((a, b) => b.x.v - a.x.v)[0];
    const where = dev === "all" ? "" : ` on ${DEVLBL[dev]}`;
    $("ex-take").innerHTML = ours && best ? `${METRIC_LBL[xk]}${where}: NeuralBench has <b>${fmtN(ours.x.v)}</b>, ${ours.x.v >= best.x.v ? `${(ours.x.v / best.x.v).toFixed(1)}× the next largest` : "behind"} (${esc(best.e.name)}, ${fmtN(best.x.v)}).` : "";
    const hidden = rows.length - shown.length;
    $("ex-note").innerHTML = `Each benchmark or model paper by its downstream tasks, datasets, subjects or hours (log axes), as in the paper's comparison with related work. Tasks count distinct prediction objectives, which can differ from the papers' own counts; NeuralBench's tasks on several devices count once (${D.meta.bench_n_tasks} unique, ${D.meta.bench_n_task_pairs} task-device pairs). NeuralBench (filled star): each task's default dataset; NeuralBench-Extended (hollow star): every dataset of the same tasks. Color: the entry's device (gray: several devices); circle: benchmark, diamond: model paper. ` +
      (dev !== "all" ? "* Value covers all the devices of a multi-device paper (not split by device). " : "") +
      (hidden ? `${hidden} entries without a value on these axes are hidden. ` : "") +
      `Sources: each entry's paper (how its tasks are counted: the note of its entry); NeuralBench: its task catalog and neuralbench_stats.json (participants counted once per dataset: a person in several datasets counts in each). Hover an entry for its counts; click it to open its paper.`;
  }

  function renderCoverage(ctl, body, body2) {
    const catOf = (r) => (!r.category || r.category === "?" ? "Uncategorized" : r.category);
    const bench = D.catalog.filter((r) => r.status === "benchmark").map((r) => ({ ...r, category: catOf(r) }));
    const order = (a, b) => (a === "Uncategorized") - (b === "Uncategorized") || UNSCORED.has(a) - UNSCORED.has(b) || a.localeCompare(b);
    const benchCats = [...new Set(bench.map((r) => r.category))].sort(order);
    const cats = benchCats;
    const z = [], text = [], hover = [];
    cats.forEach((c) => {
      const zr = [], tr = [], hr = [];
      DEVIDS.forEach((d) => {
        const b = bench.filter((r) => r.device === d && r.category === c);
        zr.push(b.length || null);
        tr.push(b.length ? `${b.length}` : "");
        hr.push(`<b>${esc(c)}</b>, ${DEVLBL[d]}<br>${b.length} task(s)${b.length ? ": " + b.map((r) => prettyTask(r.task)).join(", ") : ""}`);
      });
      z.push(zr); text.push(tr); hover.push(hr);
    });
    const dark = T === THEMES.dark;
    plot(body, [{
      type: "heatmap", z, x: DEVIDS.map((d) => DEVLBL[d]), y: cats, text, texttemplate: "%{text}", textfont: { size: 12 },
      hovertext: hover, hoverinfo: "text", xgap: 3, ygap: 3, showscale: false,
      colorscale: dark ? [[0, "#1d2a3d"], [1, "#4f8fe6"]] : [[0, "#e3eefc"], [1, "#2f6fd0"]],
    }], { height: 90 + 34 * cats.length, margin: { l: 150, r: 20, t: 30, b: 20 }, xaxis: { side: "top", tickfont: { size: 13 } }, yaxis: { autorange: "reversed", tickfont: { size: 12 } } });

    // tasks shared across devices (same name)
    const byTask = {};
    bench.forEach((r) => { (byTask[r.task] = byTask[r.task] || {})[r.device] = r.status; });
    const shared = Object.entries(byTask).filter(([, v]) => Object.values(v).filter((s) => s === "benchmark").length >= 2)
      .sort((a, b) => Object.keys(b[1]).length - Object.keys(a[1]).length || a[0].localeCompare(b[0]));
    const div2 = document.createElement("div");
    body2.innerHTML = `<h3 class="sub-h">Tasks available on several devices</h3>`;
    body2.appendChild(div2);
    const traces = DEVIDS.map((d) => {
      const pts = shared.filter(([, v]) => v[d]);
      return { type: "scatter", mode: "markers", name: DEVLBL[d], x: pts.map(() => DEVLBL[d]), y: pts.map(([t]) => prettyTask(t)),
        marker: { size: 13, color: DEVCOL[d], line: { color: DEVCOL[d], width: 2 } },
        hovertext: pts.map(([t]) => `<b>${esc(prettyTask(t))}</b> on ${DEVLBL[d]}`), hoverinfo: "text", showlegend: false };
    });
    plot(div2, traces, { height: 60 + 21 * shared.length, margin: { l: 170, r: 20, t: 30, b: 10 }, xaxis: { side: "top", type: "category", categoryorder: "array", categoryarray: DEVIDS.map((d) => DEVLBL[d]), tickfont: { size: 13 } },
      yaxis: { type: "category", autorange: "reversed", tickfont: { size: 11 } } });
    $("ex-take").innerHTML = `<b>${bench.length}</b> tasks in <b>${benchCats.length}</b> categories (${DEVIDS.map((d) => `${DEVLBL[d]} ${bench.filter((r) => r.device === d).length}`).join(", ")}). <b>${shared.length}</b> task names appear on two or more devices.`;
    $("ex-note").innerHTML = "A task with the same name on two devices can still differ in datasets, splits or metric, so compare across devices with care.";
  }

  // NeuralBench's datasets (each task's default one) or NeuralBench-Extended's (every dataset of every task)
  function corpusPicker(ctl) {
    const cur = state.exCorpus === "full" ? "full" : "core";
    const box = document.createElement("span");
    box.className = "segs ex-corpus";
    box.innerHTML = [["core", `NeuralBench (${D.meta.core_n_datasets})`], ["full", `NeuralBench-Extended (${D.meta.bench_n_datasets})`]]
      .map(([k, l]) => `<button type="button" class="seg${k === cur ? " on" : ""}" data-k="${k}">${l}</button>`).join("");
    box.querySelectorAll("button").forEach((b) => (b.onclick = () => { state.exCorpus = b.dataset.k === "core" ? undefined : b.dataset.k; scheduleHash(); renderExplore(); }));
    ctl.appendChild(box);
    return cur;
  }
  const inCorpus = (r, cur) => cur === "full" || (r.core_for || []).length > 0;
  function renderQuantity(ctl, body, body2) {
    const mk = state.exQ || "n_subjects";
    const sel = document.createElement("span");
    sel.innerHTML = `<label>x <select id="ex-q"><option value="n_subjects">subjects</option><option value="hours_est">recording hours (estimated)</option><option value="n_recordings">recordings</option></select></label>`;
    ctl.appendChild(sel);
    sel.querySelector("select").value = mk;
    sel.querySelector("select").onchange = (e) => { state.exQ = e.target.value; renderExplore(); };
    const corpus = corpusPicker(ctl), cName = corpus === "full" ? "NeuralBench-Extended" : "NeuralBench";
    const rows = D.datasets_table.filter((r) => inCorpus(r, corpus));
    let rng = 7;
    const jit = () => { rng = (rng * 16807) % 2147483647; return (rng / 2147483647 - 0.5) * 0.6; };
    const traces = DEVIDS.map((d, di) => {
      const ds = rows.filter((r) => r.devices.includes(d) && r[mk]);
      return { type: "scatter", mode: "markers", name: DEVLBL[d], x: ds.map((r) => r[mk]), y: ds.map(() => di + jit()),
        marker: { color: DEVCOL[d], opacity: 0.75, line: { color: T.bg, width: 0.8 }, size: ds.map((r) => 6 + 3.2 * Math.log10(1 + (r.hours_est || 1))) },
        hovertext: ds.map((r) => `<b>${esc(r.name)}</b> (${r.devices.map((x) => DEVLBL[x]).join(", ")})<br>${fmtN(r.n_subjects)} subjects, ${fmtN(r.n_recordings)} recordings, ~${fmtN(r.hours_est)} h<br>Tasks: ${r.tasks.slice(0, 6).map((t) => prettyTask(t.split("/")[1])).join(", ")}${r.tasks.length > 6 ? "…" : ""}`),
        hoverinfo: "text", showlegend: false };
    });
    plot(body, traces, { height: 380, margin: { l: 60, r: 20, t: 10, b: 50 },
      xaxis: logAxis({ n_subjects: "Subjects per dataset", hours_est: "Recording hours per dataset (estimated)", n_recordings: "Recordings per dataset" }[mk], rows.map((r) => r[mk]).filter(Boolean)),
      yaxis: { tickvals: DEVIDS.map((_, i) => i), ticktext: DEVIDS.map((d) => DEVLBL[d]), range: [DEVIDS.length - 0.4, -0.6], zeroline: false, tickfont: { size: 13 } } });
    const miss = DEVIDS.map((d) => [d, rows.filter((r) => r.devices.includes(d)).length, rows.filter((r) => r.devices.includes(d) && r[mk]).length]);
    const med = (d) => { const v = rows.filter((r) => r.devices.includes(d) && r[mk]).map((r) => r[mk]); return v.length ? median(v) : null; };
    const qLbl = { n_subjects: "subjects", hours_est: "recording hours", n_recordings: "recordings" }[mk];
    $("ex-take").innerHTML = `Median ${qLbl} per dataset of ${cName}: ${DEVIDS.map((d) => `<b>${fmtN(med(d))}</b> on ${DEVLBL[d]}`).join(", ")}.`;
    $("ex-note").innerHTML = `One dot per dataset (size: its recording hours), by its number of subjects, recordings or hours. Subjects: exact counts from neuralbench_stats.json; recordings and hours: from each dataset's definition in the code (hours estimated as one recording's length times the number of recordings; fNIRS: the recordings its tasks use). The headline participant count adds each dataset's participants: a person in several datasets (e.g. the seven ERP CORE datasets) counts in each. Datasets with a value: ${miss.map(([d, n, k]) => `${DEVLBL[d]} ${k} of ${n}`).join(", ")}. Hover a dot for its dataset.`;
  }

  // Lite / NeuralBench / Extended: how much of the benchmark each evaluation tier runs, per device
  const TIERS = [["lite", "Lite", 0.4], ["core", "NeuralBench", 0.7], ["full", "Extended", 1.0]];
  const TIER_METRICS = { items: "Task × dataset items", datasets: "Datasets", n_subjects: "Subjects", hours_est: "Recording hours (estimated)" };
  function tierStats(items) {
    const byName = Object.fromEntries(D.datasets_table.map((r) => [r.name, r]));
    const names = [...new Set(items.map((x) => x[1]))];
    const sum = (k) => names.reduce((acc, n) => acc + ((byName[n] || {})[k] || 0), 0);
    const missing = (k) => names.filter((n) => !(byName[n] || {})[k]).length;
    return { items: items.length, datasets: names.length, n_subjects: sum("n_subjects"), hours_est: sum("hours_est"),
      missing: { n_subjects: missing("n_subjects"), hours_est: missing("hours_est") } };
  }
  function renderCorpora(host) {
    const Cp = D.corpora;
    if (!Cp) return;
    const mk = TIER_METRICS[state.exTier] ? state.exTier : "items";
    host.innerHTML = `<h3 class="sub">Lite, NeuralBench and Extended</h3>
      <p class="what"><b>Extended</b>: every dataset of every benchmark task. <b>NeuralBench</b>: each task's primary dataset, the headline benchmark (scores on this page).
      <b>Lite</b>: a handful of task × dataset items per device, picked so that their score tracks the Extended score, for quick runs while developing a model.</p>
      <div class="controls" id="tier-ctl"></div>
      <div class="tier-key">${TIERS.map(([, lbl, op]) => `<span><i style="opacity:${op}"></i>${lbl}</span>`).join("")}<span class="muted">bar color: device; shade: tier</span></div>
      <div id="tier-plot"></div>`;
    const ctl = host.querySelector("#tier-ctl");
    ctl.appendChild(chipRow("exTier", Object.entries(TIER_METRICS).map(([k, l]) => [k, l, "var(--fg)"]), mk, (v) => { state.exTier = v; renderCorpora(host); }));
    const stats = Object.fromEntries(DEVIDS.map((d) => [d, Object.fromEntries(TIERS.map(([t]) => [t, Cp[d] && (t !== "lite" || Cp[d].lite) ? tierStats(t === "lite" ? Cp[d].lite.items : Cp[d][t]) : null]))]));
    const xlab = (d) => (Cp[d] && Cp[d].lite ? DEVLBL[d] : `${DEVLBL[d]}<br><span style="font-size:10.5px">no Lite suite yet</span>`);
    const traces = TIERS.map(([t, lbl, op]) => ({
      type: "bar", name: lbl, showlegend: false, x: DEVIDS.map(xlab),
      y: DEVIDS.map((d) => (stats[d][t] ? stats[d][t][mk] : null)),
      text: DEVIDS.map((d) => (stats[d][t] ? fmtN(stats[d][t][mk]) : "")), textposition: "outside", cliponaxis: false,
      textfont: { size: 11, color: T.muted },
      marker: { color: DEVIDS.map((d) => DEVCOL[d]), opacity: op, line: { color: DEVIDS.map((d) => DEVCOL[d]), width: 1.5 } },
      hovertext: DEVIDS.map((d) => {
        const st = stats[d][t];
        if (!st) return `<b>${DEVLBL[d]} ${lbl}</b>: no suite yet`;
        const head = `<b>${DEVLBL[d]} ${lbl}</b>${t === "lite" ? ` (${esc(Cp[d].lite.name)} v${esc(Cp[d].lite.version)})` : ""}<br>${st.items} items, ${st.datasets} datasets, ${fmtN(st.n_subjects)} subjects, ~${fmtN(st.hours_est)} h`;
        const miss = st.missing[mk] ? `<br>${st.missing[mk]} dataset(s) without this count` : "";
        const list = t === "lite" ? `<br>${Cp[d].lite.items.map(([task, ds]) => `${esc(prettyTask(task))}: ${esc(ds)}`).join("<br>")}` : "";
        return head + miss + list;
      }),
      hoverinfo: "text",
    }));
    const logY = mk === "n_subjects" || mk === "hours_est";
    plot(host.querySelector("#tier-plot"), traces, { barmode: "group", bargap: 0.25, bargroupgap: 0.06, height: 380, margin: { l: 64, r: 16, t: 30, b: 56 },
      xaxis: { tickfont: { size: 13 } }, yaxis: { title: { text: TIER_METRICS[mk] }, type: logY ? "log" : "linear", rangemode: "tozero" },
      showlegend: false });
  }

  function renderStructure(ctl, body) {
    // the paper's Fig. data (b, c): Extended, NeuralBench and Lite; the scored tasks per task category and device; the models
    // evaluated on each device (the paper's count: foundation and task-specific models, without the handcrafted pipelines)
    if (body._fullLayout && window.Plotly.purge) window.Plotly.purge(body);
    const S = D.structure || {}, k1 = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)}k` : `${x}`);
    const tiers = [["full", "Extended", "every dataset of every task"], ["core", "NeuralBench", "one dataset per task: the scores on this page"],
      ["lite", "Lite", "one dataset per task category, chosen to rank models as Extended does (no fNIRS suite yet)"]];
    const tierRow = ([t, lbl, what]) => {
      const x = S[t];
      if (!x) return "";
      const per = DEVIDS.filter((d) => x.per_device[d]).map((d) => `${DEVLBL[d]}: ${x.per_device[d].tasks} tasks, ${x.per_device[d].datasets} datasets, ${k1(x.per_device[d].hours)} h`).join("\n");
      return `<tr title="${esc(per)}"><td><b>${lbl}</b><div class="muted">${what}</div></td><td class="num">${x.tasks}</td><td class="num">${x.datasets}</td><td class="num">${k1(x.hours)}</td></tr>`;
    };
    const cats = [];
    Object.values(D.table.categories || {}).forEach((cs) => cs.forEach((c) => { if (!cats.includes(c) && !UNSCORED.has(c)) cats.push(c); }));
    const nT = (d, c) => D.tasks.filter((t) => t.device === d && t.category === c).length;
    const nDev = (d) => D.tasks.filter((t) => t.device === d && !UNSCORED.has(t.category)).length;
    const main = D.meta.main_model || null;
    const ofType = (d, f) => Object.entries(D.models).filter(([m, md]) => m !== main && (md.devices || []).includes(d) && md.device_global && md.device_global[d] !== undefined &&
      (f === "foundation" ? FAMILY[m] === "foundation" : typeOf(m) === "task_specific")).map(([m]) => m);
    const tot = (f) => new Set(DEVIDS.flatMap((d) => ofType(d, f))).size;
    body.innerHTML = `<div class="struct">
      <div class="struct-card"><h3 class="sub">Extended, NeuralBench and Lite</h3>
        <table class="st"><thead><tr><th></th><th class="num">Tasks</th><th class="num">Datasets</th><th class="num">Hours</th></tr></thead><tbody>${tiers.map(tierRow).join("")}</tbody></table>
      </div>
      <div class="struct-card"><h3 class="sub">Tasks and models per device</h3>
        <table class="st"><thead><tr><th>Task category</th>${DEVIDS.map((d) => `<th class="num" style="color:${devInk(d)}">${DEVLBL[d]}<div class="muted">${nDev(d)}</div></th>`).join("")}<th class="num">All</th></tr></thead><tbody>
        ${cats.map((c) => `<tr><td>${domIcon(c)}${esc(c)}</td>${DEVIDS.map((d) => { const k = nT(d, c), r = k ? 0.8 * (5.5 + 5.4 * Math.sqrt(k)) : 0; return `<td class="num st-dcell">${k ? `<span class="st-disc" style="width:${(2 * r).toFixed(0)}px;height:${(2 * r).toFixed(0)}px;background:${DEVCOL[d]};color:${textOn(DEVCOL[d])}">${k}</span>` : "\u2013"}</td>`; }).join("")}<td class="num"><b>${DEVIDS.reduce((a, d) => a + nT(d, c), 0)}</b></td></tr>`).join("")}
        <tr class="st-h"><td colspan="${DEVIDS.length + 2}">Models</td></tr>
        ${[["foundation", "Foundation models"], ["task_specific", "Task-specific models"]].map(([f, l]) => `<tr><td>${markSvg(f, "var(--muted)")} ${l}</td>${DEVIDS.map((d) => `<td class="num">${ofType(d, f).length}</td>`).join("")}<td class="num"><b>${tot(f)}</b></td></tr>`).join("")}
        </tbody></table>
      </div>
    </div>`;
    $("ex-take").innerHTML = S.core && S.full ? `NeuralBench: <b>${S.core.tasks}</b> tasks on <b>${S.core.datasets}</b> datasets (${k1(S.core.hours)} h); Extended adds the other datasets of each task (${S.full.datasets} datasets, ${k1(S.full.hours)} h)` +
      (S.lite ? `; Lite keeps <b>${S.lite.tasks}</b> tasks for quick runs.` : ".") : "";
    $("ex-note").innerHTML = `As the paper's Fig. data (b, c). Left: Extended (every dataset of every task), NeuralBench (each task's primary dataset, the scores on this page) and Lite (one dataset per task category; NB-fNIRS has none): task-device pairs, datasets and recording hours (each dataset once, as neuralbench_stats.json counts them). Right: scored tasks per task category and device (disc area: number of tasks), and the models evaluated on each device as counted in the paper (foundation and task-specific models, without the handcrafted pipelines${main ? ` and the ${esc(main)}` : ""}); All counts each model once. Hover a row of the left table for its devices.`;
  }

  function renderCompute(ctl, body) {
    // per device and suite: disk (raw data and cache), GPU-hours of every training run, the largest run's GPU memory,
    // and the forward GFLOPs per window of the trained models (the paper's Fig. S7)
    if (body._fullLayout && window.Plotly.purge) window.Plotly.purge(body);
    const C = (D.compute || {}).devices || {};
    const tb = (x) => (x === null || x === undefined ? "n/a" : x >= 10 ? `${Math.round(x)} TB` : `${(+x.toPrecision(2)).toString()} TB`);
    const gh = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)}k` : x >= 10 ? Math.round(x).toString() : (+x.toPrecision(2)).toString());
    const gf = (x) => (x >= 100 ? Math.round(x).toLocaleString() : (+x.toPrecision(2)).toString());
    const suiteCells = (x, none = "not run") => (x ? `<td class="num">${tb(x.raw_tb)} + ${tb(x.cache_tb)}</td><td class="num"${x.partial ? ' title="measured on 5 of the 7 Lite items"' : ""}>${gh(x.gpu_hours)}${x.partial ? "<sup>\u2020</sup>" : ""}</td><td class="num">${Math.round(x.peak_gib)} GiB <span class="muted">(${esc(x.peak_model)})</span>${x.partial ? "<sup>\u2020</sup>" : ""}</td>`
      : `<td class="muted" colspan="3">${none}</td>`);
    const rows = DEVIDS.filter((d) => C[d]).map((d) => {
      const x = C[d], fl = x.gflops || [], lo = fl.length ? fl.reduce((a, r) => (r[1] < a[1] ? r : a)) : null, hi = fl.length ? fl.reduce((a, r) => (r[1] > a[1] ? r : a)) : null;
      return `<tr><td rowspan="3"><span class="devdot" style="background:${DEVCOL[d]}"></span><b style="color:${devInk(d)}">${DEVLBL[d]}</b></td><td>Lite</td>${suiteCells(x.lite, "no Lite suite")}` +
        `<td rowspan="3" class="num">${lo ? `${gf(lo[1])} <span class="muted">(${esc(lo[0])})</span> to ${gf(hi[1])} <span class="muted">(${esc(hi[0])})</span>` : "n/a"}</td></tr>` +
        `<tr><td>NeuralBench</td>${suiteCells(x.core)}</tr><tr><td>Extended</td>${suiteCells(x.full)}</tr>`;
    }).join("");
    body.innerHTML = `<div class="struct-card"><table class="st st-compute"><thead><tr><th>Device</th><th>Suite</th><th class="num">Disk: raw data + cache</th><th class="num">GPU-hours</th><th class="num">Largest run</th><th class="num">Forward GFLOPs per window</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    const core = DEVIDS.filter((d) => C[d] && C[d].core);
    const big = core.filter((d) => C[d].core.gpu_hours >= 100).map((d) => C[d].core.gpu_hours), lite = DEVIDS.filter((d) => C[d] && C[d].lite && !C[d].lite.partial).map((d) => C[d].lite.gpu_hours);
    $("ex-take").innerHTML = core.length ? `Running every model with every strategy takes <b>${gh(Math.min(...big))}</b> to <b>${gh(Math.max(...big))}</b> GPU-hours per device on NeuralBench (fNIRS: ${gh(C.fnirs ? C.fnirs.core.gpu_hours : 0)})` +
      (lite.length ? ` and <b>${gh(Math.min(...lite))}</b> to <b>${gh(Math.max(...lite))}</b> on Lite.` : ".") : "";
    const partial = DEVIDS.filter((d) => C[d] && C[d].lite && C[d].lite.partial);
    $("ex-note").innerHTML = "As the paper's computational requirements (Fig. S7), per device and suite: disk for the downloaded datasets (derivatives included) and the preprocessing cache; GPU-hours of every training run (three seeds; foundation models with the four adaptation strategies); the largest run's peak GPU memory and its model; forward GFLOPs per window of each task-specific and foundation model on one NeuralBench task per device. Lite: the same measures over the runs of its items. NB-fMRI: its NeuralBench run of 24 November 2026 (two adaptation strategies), without an Extended run" + (partial.length ? `; \u2020 ${partial.map((d) => DEVLBL[d]).join(", ")} Lite: over 5 of its 7 items (the other two have no runs in that run).` : ".");
  }

  function renderDatasets(ctl, body) {
    const q = (state.exSearch || "").toLowerCase(), sk = state.exSort || "name", dir = state.exSortDir || 1;
    const inp = document.createElement("span");
    inp.innerHTML = `<input class="search" id="ex-search" placeholder="Search datasets or tasks…" value="${esc(state.exSearch || "")}">`;
    ctl.appendChild(inp);
    ctl.appendChild(chipRow("exDev", devOpts(), state.exDev || "all", (v) => { state.exDev = v; renderExplore(); }));
    const s = inp.querySelector("input");
    s.oninput = (e) => { state.exSearch = e.target.value; const pos = e.target.selectionStart; renderExplore(); const n = $("ex-search"); if (n) { n.focus(); n.setSelectionRange(pos, pos); } };
    const dev = state.exDev || "all";
    const docOf = Object.fromEntries(D.coverage.map((c) => [`${c.device}/${c.task}`, c.doc]));
    const corpus = corpusPicker(ctl), nAll = D.datasets_table.filter((r) => inCorpus(r, corpus)).length;
    let rows = D.datasets_table.filter((r) => inCorpus(r, corpus) && (dev === "all" || r.devices.includes(dev)) && (!q || r.name.toLowerCase().includes(q) || r.tasks.some((t) => t.includes(q.replace(/ /g, "_")))));
    const key = (r) => (sk === "name" ? r.name.toLowerCase() : sk === "tasks" ? r.tasks.length : r[sk] ?? -1);
    rows = rows.slice().sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * dir);
    const th = (k, l, num) => `<th data-k="${k}" class="${num ? "num" : ""}">${l}${sk === k ? (dir > 0 ? " ▲" : " ▼") : ""}</th>`;
    body.innerHTML = `<div class="dtable-wrap"><table class="dt"><thead><tr>${th("name", "Dataset")}<th>Device</th>${th("tasks", "Tasks")}${th("n_subjects", "Subjects", 1)}${th("n_recordings", "Recordings", 1)}${th("hours_est", "Hours (est.)", 1)}</tr></thead><tbody>` +
      rows.map((r) => `<tr><td><b>${esc(r.name)}</b></td><td>${r.devices.map((d) => `<span class="devdot" style="background:${DEVCOL[d]}"></span>${DEVLBL[d]}`).join(" ")}</td>` +
        `<td>${r.tasks.map((t) => `<a class="tchip" href="${esc(D.meta.docs_base + (docOf[t] || `tasks/${t.split("/")[0]}/index.html`))}"${docTarget()} title="${esc(DEVLBL[t.split("/")[0]] + ", " + prettyTask(t.split("/")[1]))}${r.core_for.includes(t) ? " (default dataset)" : ""}: open the task page">${r.core_for.includes(t) ? "<b>" : ""}${esc(prettyTask(t.split("/")[1]))}${r.core_for.includes(t) ? "</b>" : ""}</a>`).join("")}</td>` +
        `<td class="num">${fmtN(r.n_subjects)}</td><td class="num">${fmtN(r.n_recordings)}</td><td class="num">${r.hours_est ? fmtN(r.hours_est) : "n/a"}</td></tr>`).join("") + `</tbody></table></div>`;
    body.querySelectorAll("th[data-k]").forEach((h) => (h.onclick = () => { const k = h.dataset.k; state.exSortDir = state.exSort === k ? -(state.exSortDir || 1) : (k === "name" ? 1 : -1); state.exSort = k; renderExplore(); }));
    const big = rows.filter((r) => r.n_subjects).sort((a, b) => b.n_subjects - a.n_subjects)[0];
    const cLbl = corpus === "full" ? "NeuralBench-Extended" : "NeuralBench";
    $("ex-take").innerHTML = `${rows.length === nAll ? `<b>${rows.length}</b> datasets in ${cLbl}` : `<b>${rows.length}</b> of ${cLbl}'s ${nAll} datasets`}${big ? `; the largest by subjects: ${esc(big.name)} (<b>${fmtN(big.n_subjects)}</b>)` : ""}.`;
    $("ex-note").innerHTML = "Every dataset of the benchmark with its devices, its tasks (bold: the task's default dataset), subjects, recordings and hours. Subjects: exact counts from neuralbench_stats.json; recordings and hours: from each dataset's definition in the code (hours estimated as one recording's length times the number of recordings; fNIRS: the recordings its tasks use); n/a: not listed yet. Search or pick a device above; click a column to sort it, a task to open its page in the docs.";
  }

  // ---- Sensor coverage (3D): where the EEG electrodes, MEG sensors and fNIRS channels of the datasets sit, and how densely iEEG contacts cover the cortex
  function decodeSensors(S) {
    // fNIRS channels are base64 int8 (x, y, z in mm) / uint8 (dataset) arrays; iEEG comes as a density only
    const dec = (b, Typed) => { const bin = atob(b); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Typed(u.buffer); };
    const F = S.fnirs;
    if (F && typeof F.x === "string") ["x", "y", "z"].forEach((k) => (F[k] = Array.from(dec(F[k], Int8Array)))), (F.d = Array.from(dec(F.d, Uint8Array)));
    return S;
  }
  function renderSensors(ctl, body, body2) {
    if (!D.sensors && window.NB_LANDING_SENSORS) D.sensors = decodeSensors(window.NB_LANDING_SENSORS);
    // a message replaces the plot: purge it first, or the next Plotly.react on this div finds a stale layout
    // without its DOM (no .gl-container: the 3D scene cannot attach)
    const message = (html) => { if (body._fullLayout && window.Plotly.purge) window.Plotly.purge(body); body.innerHTML = html; };
    if (!D.sensors && D.meta.sensors_file && !D._sensorsLoading) {
      D._sensorsLoading = true;
      message(`<div class="empty">Loading sensor positions…</div>`);
      fetch(D.meta.sensors_file).then((r) => r.json()).then((S) => { D.sensors = decodeSensors(S); if ((state.exTab || "compare") === "sensors") renderExplore(); })
        .catch((e) => message(`<div class="empty">Could not load ${esc(D.meta.sensors_file)}: ${esc(e)}</div>`));
      return;
    }
    const S = D.sensors;
    if (!S) { if (!D._sensorsLoading) message(`<div class="empty">No sensor data in this build.</div>`); $("ex-take").innerHTML = ""; return; }
    if (body.querySelector(".empty")) body.innerHTML = "";
    const dark = T === THEMES.dark;
    const dev = state.sDev || "eeg", ds = state.sDs || "", colorBy = state.sColor || "default";  // one device by default: "all" overlays four
    const showScalp = state.sScalp ?? (dev !== "ieeg");
    const showBrain = state.sBrain ?? true;
    const F = S.fnirs;
    const opts = [["all", "All", "var(--fg)"], ["eeg", "EEG", DEVCOL.eeg], ["meg", "MEG", DEVCOL.meg], ["ieeg", "iEEG", DEVCOL.ieeg]].concat(F ? [["fnirs", "fNIRS", DEVCOL.fnirs]] : []);
    ctl.appendChild(chipRow("sDev", opts, dev, (v) => { state.sDev = v; state.sDs = ""; state.sColor = "default"; state.sScalp = undefined; renderExplore(); }));
    const dsList = dev === "eeg" ? S.eeg.datasets : dev === "meg" ? [...new Set(S.meg.systems.flatMap((s) => s.datasets))].sort() : dev === "fnirs" ? F.datasets : [];
    const colorOpts = { eeg: [["default", "number of datasets"], ["device", "single color"]], ieeg: [["default", "contacts nearby"]], meg: [["default", "system"]], fnirs: [["default", "single color"], ["dataset", "dataset"]], all: [["default", "device"]] }[dev];
    const extra = document.createElement("span");
    extra.className = "controls";
    extra.innerHTML = (dsList.length ? `<label>Dataset <select id="s-ds"><option value="">all ${dsList.length} datasets</option>${dsList.map((n) => `<option${n === ds ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></label>` : "") +
      (colorOpts.length > 1 ? `<label>Color <select id="s-color">${colorOpts.map(([v, l]) => `<option value="${v}"${v === colorBy ? " selected" : ""}>${l}</option>`).join("")}</select></label>` : "") +
      `<label><input type="checkbox" id="s-scalp"${showScalp ? " checked" : ""}> scalp</label><label><input type="checkbox" id="s-brain"${showBrain ? " checked" : ""}> brain</label>` +
      `<span class="iv-steps">${[["Top", "top"], ["Left", "left"], ["Front", "front"], ["Right", "right"], ["3/4", "oblique"]].map(([l, v]) => `<button class="iv-opt" data-view="${v}">${l}</button>`).join("")}</span>`;
    ctl.appendChild(extra);
    if (extra.querySelector("#s-ds")) extra.querySelector("#s-ds").onchange = (e) => { state.sDs = e.target.value; renderExplore(); };
    if (extra.querySelector("#s-color")) extra.querySelector("#s-color").onchange = (e) => { state.sColor = e.target.value; renderExplore(); };
    extra.querySelector("#s-scalp").onchange = (e) => { state.sScalp = e.target.checked; renderExplore(); };
    extra.querySelector("#s-brain").onchange = (e) => { state.sBrain = e.target.checked; renderExplore(); };
    const CAM = { top: { eye: { x: 0, y: 0, z: 1.45 }, up: { x: 0, y: 1, z: 0 } }, left: { eye: { x: -1.45, y: 0, z: 0.15 }, up: { x: 0, y: 0, z: 1 } },
      front: { eye: { x: 0, y: 1.45, z: 0.15 }, up: { x: 0, y: 0, z: 1 } }, right: { eye: { x: 1.45, y: 0, z: 0.15 }, up: { x: 0, y: 0, z: 1 } },
      oblique: { eye: { x: -1.0, y: 0.9, z: 0.6 }, up: { x: 0, y: 0, z: 1 } } };
    extra.querySelectorAll("button[data-view]").forEach((b) => (b.onclick = () => window.Plotly.relayout(body, { "scene.camera": CAM[b.dataset.view] })));

    const traces = [];
    const mesh = (m, color, opacity, name) => ({ type: "mesh3d", x: m.x, y: m.y, z: m.z, i: m.i, j: m.j, k: m.k, color, opacity, name, hoverinfo: "skip", showscale: false,
      flatshading: false, lighting: { ambient: 0.65, diffuse: 0.55, specular: 0.05, roughness: 0.9 }, lightposition: { x: 100, y: 200, z: 300 } });
    // iEEG: the cortex colored by the contacts within radius_mm of each vertex, pooled over every dataset (log scale);
    // gray where fewer than min_patients patients contribute
    const densityMeshes = (Dn, opacity) => {
      const vals = Dn.lh.concat(Dn.rh).filter((v) => v).sort((a, b) => a - b);
      // the color range starts at the 5th percentile (lower values take its color), for contrast
      const lo = Math.log10(vals[Math.floor(0.05 * (vals.length - 1))]), top = Math.log10(vals[vals.length - 1]), floor = lo - 0.06 * (top - lo || 1);
      const gray = dark ? "#5b6067" : "#d4d0cb";
      const ramp = dark ? ["#1f1638", "#3b2580", "#6E3ECE", "#9d7ff0", "#d9ccff", "#f7f3ff"] : ["#f4f0fd", "#d3c3f5", "#a98ae6", "#7a4fd6", "#4b22a3", "#24104f"];
      const f0 = (lo - floor) / (top - floor);
      const colorscale = [[0, gray], [f0 * 0.999, gray], ...ramp.map((c, i) => [f0 + (1 - f0) * (i / (ramp.length - 1)), c])];
      const ticks = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000].filter((t) => Math.log10(t) >= lo - 1e-9 && Math.log10(t) <= top + 1e-9);
      const cm = `${Dn.radius_mm / 10} cm`;
      return ["lh", "rh"].map((h) => {
        const m = S.meshes[`pial_${h}`], v = Dn[h];
        return { type: "mesh3d", name: "iEEG coverage", x: m.x, y: m.y, z: m.z, i: m.i, j: m.j, k: m.k, intensity: v.map((x) => (x ? Math.max(Math.log10(x), lo) : floor)), intensitymode: "vertex",
          colorscale, cmin: floor, cmax: top, showscale: h === "lh", opacity,
          colorbar: { title: { text: `contacts within ${cm}`, side: "top" }, tickvals: ticks.map((t) => Math.log10(t)), ticktext: ticks.map((t) => t.toLocaleString()), thickness: 10, len: 0.5, x: 0.98 },
          text: v.map((x) => (x ? `about ${x.toLocaleString()} iEEG contacts within ${cm}` : `fewer than ${Dn.min_patients} patients: not shown`)), hoverinfo: "text",
          flatshading: false, lighting: { ambient: 0.75, diffuse: 0.45, specular: 0.05, roughness: 0.9 }, lightposition: { x: 100, y: 200, z: 300 } };
      });
    };
    const dens = S.ieeg.density && (dev === "ieeg" || dev === "all");
    if (showBrain && dens) traces.push(...densityMeshes(S.ieeg.density, dev === "ieeg" ? 1 : 0.5));
    else if (showBrain) ["pial_lh", "pial_rh"].forEach((k) => traces.push(mesh(S.meshes[k], dark ? "#7d828a" : "#c9c4be", 0.3, "brain")));
    if (showScalp) traces.push(mesh(S.meshes.scalp, dark ? "#9b8b7c" : "#d8c3ad", dev === "all" ? 0.07 : 0.1, "scalp"));
    const take = [];
    const listDs = (names, max = 6) => names.slice(0, max).map(esc).join(", ") + (names.length > max ? `, … (+${names.length - max})` : "");

    if (dev === "eeg" || dev === "all") {
      const E = S.eeg, di = ds ? E.datasets.indexOf(ds) : -1;
      const idx = E.x.map((_, i) => i).filter((i) => di < 0 || E.ds[i].includes(di));
      const n = idx.map((i) => E.ds[i].length);
      const byCount = dev === "eeg" && colorBy === "default" && di < 0;
      traces.push({
        type: "scatter3d", mode: "markers", name: "EEG electrodes", x: idx.map((i) => E.x[i]), y: idx.map((i) => E.y[i]), z: idx.map((i) => E.z[i]),
        marker: { size: idx.map((i, k) => (dev === "all" ? 3 : 2.5 + 7 * Math.sqrt(n[k] / E.datasets.length))), color: byCount ? n : DEVCOL.eeg, colorscale: "Viridis", cmin: 1, cmax: E.datasets.length,
          showscale: byCount, colorbar: { title: { text: "datasets", side: "top" }, thickness: 10, len: 0.5, x: 0.98 }, line: { width: 0 }, opacity: 0.95 },
        hovertext: idx.map((i, k) => `<b>${esc(E.label[i])}</b>, EEG<br>${n[k]} of ${E.datasets.length} datasets<br>${listDs(E.ds[i].map((j) => E.datasets[j]), 4)}`), hoverinfo: "text",
      });
      const core = n.filter((v) => v >= E.datasets.length / 2).length;
      take.push(di >= 0 ? `<b>${esc(ds)}</b>: ${E.n_sites[di]} EEG electrode sites.`
        : `<b>EEG</b>: ${idx.length} electrode sites across ${E.datasets.length} datasets; ${core} sites are used by at least half of them.`);
    }
    if (dev === "meg" || dev === "all") {
      const SYS_COL = ["#2ca02c", "#17becf", "#bcbd22", "#9467bd", "#8c564b", "#e377c2"];
      S.meg.systems.forEach((s, si) => {
        if (ds && !s.datasets.includes(ds)) return;
        traces.push({
          type: "scatter3d", mode: "markers", name: s.label, x: s.x, y: s.y, z: s.z,
          marker: { size: dev === "all" ? 2.5 : 3.5, color: dev === "all" ? DEVCOL.meg : SYS_COL[si % SYS_COL.length], opacity: 0.9, line: { width: 0 } },
          hovertext: s.names.map((nm) => `<b>${esc(nm)}</b>, ${esc(s.label)}<br>${s.datasets.length} dataset(s): ${listDs(s.datasets, 4)}`), hoverinfo: "text", showlegend: dev === "meg",
        });
      });
      if (dev === "meg") take.push(`<b>MEG</b>: ${S.meg.systems.map((s) => `${esc(s.label)} in ${s.datasets.length} dataset${s.datasets.length > 1 ? "s" : ""}`).join(", ")}. Sensors drawn in the head frame of one recording per system.`);
      else take.push(`<b>MEG</b>: ${S.meg.systems.length} sensor arrays (${S.meg.systems.map((s) => esc(s.label.replace(/ \(.*/, ""))).join(", ")}).`);
    }
    if (dev === "ieeg" || dev === "all") {
      const I = S.ieeg, Dn = I.density;
      const nC = I.n_contacts.reduce((x, y) => x + y, 0), nP = I.n_patients.reduce((x, y) => x + y, 0);
      const shares = I.types.map((tn, ti) => `${tn} ${Math.round(100 * I.type_share[ti])}%`).filter((x) => !x.endsWith(" 0%")).join(", ");
      take.push(`<b>iEEG</b>: ${nC.toLocaleString()} contacts from ${nP.toLocaleString()} patients in ${I.datasets.length} datasets (${shares}), pooled into one map: ` +
        `the number of contacts within ${Dn.radius_mm / 10} cm of each point of the cortex, shown where they come from at least ${Dn.min_patients} patients` +
        (dev === "ieeg" ? `; ${Math.round(100 * Dn.near_share)}% of the contacts are that close to the drawn cortex.` : "."));
    }
    const fByDs = dev === "fnirs" && colorBy === "dataset";
    if ((dev === "fnirs" || dev === "all") && F) {
      const di = ds ? F.datasets.indexOf(ds) : -1;
      const idx = []; for (let i = 0; i < F.n; i++) if (di < 0 || F.d[i] === di) idx.push(i);
      const hover = "<b>%{customdata}</b><br>fNIRS channel (%{x:.0f}, %{y:.0f}, %{z:.0f}) mm<extra></extra>";
      // a pale device color (e.g. yellow) gets a darker ink and outline on the light scalp
      const pale = !dark && lum(DEVCOL.fnirs) > 0.6;
      const ink = pale ? mixTo(DEVCOL.fnirs, "#000000", 0.35) : DEVCOL.fnirs;
      const edge = { color: mixTo(DEVCOL.fnirs, "#000000", 0.6), width: pale ? 0.6 : 0 };
      const fTrace = (k, name, color, extra = {}) => ({ type: "scatter3d", mode: "markers", name, x: k.map((i) => F.x[i]), y: k.map((i) => F.y[i]), z: k.map((i) => F.z[i]),
        marker: { size: dev === "all" ? 1.9 : di >= 0 ? 4.5 : 2.6, symbol: "diamond", color, opacity: dev === "all" ? 0.6 : 0.95, line: color === ink ? edge : { width: 0 } },
        customdata: k.map((i) => F.datasets[F.d[i]]), hovertemplate: hover, showlegend: false, ...extra });
      if (fByDs && di < 0) {
        F.datasets.forEach((nm, j) => { const k = idx.filter((i) => F.d[i] === j); if (k.length) traces.push(fTrace(k, nm, MODELPAL[j % MODELPAL.length], { showlegend: true })); });
      } else {
        traces.push(fTrace(idx, "fNIRS channels", fByDs ? MODELPAL[di % MODELPAL.length] : ink));
      }
      const hd = F.datasets.filter((_, j) => F.subsampled[j]);
      if (di >= 0) {
        const sub = F.subsampled[di] ? `; ${F.subsampled[di]} pairs per recording, spread over the montage, are drawn` : "";
        const frame = { head: "head frame", MNI: "MNI coordinates", colin27: "colin27 template positions" }[F.frames[di]] || F.frames[di];
        take.push(`<b>${esc(ds)}</b>: ${F.n_points[di].toLocaleString()} fNIRS channel positions from ${F.n_recordings[di]} recording${F.n_recordings[di] > 1 ? "s" : ""} (${F.n_pairs[di].toLocaleString()} source-detector pairs in a recording${sub}; stored in ${frame}).`);
      } else if (dev === "fnirs") {
        take.push(`<b>fNIRS</b>: ${idx.length.toLocaleString()} channel positions (source-detector midpoints) from ${F.datasets.length} datasets, up to 3 recordings each` +
          (hd.length ? `; the high-density montages (${listDs(hd, 4)}) show ${F.subsampled.find((v) => v)} pairs per recording, spread over the montage.` : "."));
      } else take.push(`<b>fNIRS</b>: ${idx.length.toLocaleString()} channel positions from ${F.datasets.length} datasets.`);
    }
    const ax = { visible: false, showgrid: false, zeroline: false, showbackground: false };
    plot(body, traces, {
      height: 640, margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: dev === "meg" || (fByDs && !ds),
      // fNIRS datasets: one column on the right, clear of the head
      legend: fByDs ? { orientation: "v", x: 0.84, y: 0.98, itemsizing: "constant", font: { size: 11 } } : { orientation: "h", x: 0, y: 1.02, font: { size: 11 } },
      scene: { xaxis: ax, yaxis: ax, zaxis: ax, aspectmode: "data", bgcolor: "rgba(0,0,0,0)", camera: CAM.oblique, uirevision: dev, dragmode: "orbit" },
      uirevision: dev,
    }, { displayModeBar: true });  // the 3D view keeps the toolbar (reset camera, zoom)
    $("ex-take").innerHTML = take.join("<br>");
    const miss = [];
    if (dev === "eeg" || dev === "all") miss.push(`EEG ${S.eeg.datasets.length} of ${S.bench_counts.eeg} datasets (channels with a standard 10-05 name are drawn at their standard site)`);
    if (dev === "meg" || dev === "all") miss.push(`MEG ${S.bench_counts.meg - S.meg.missing.length} of ${S.bench_counts.meg}`);
    if (dev === "ieeg" || dev === "all") miss.push(`iEEG ${S.ieeg.datasets.length} of ${S.bench_counts.ieeg}${S.ieeg.non_mni.length ? ` (${S.ieeg.non_mni.length} more store patient-space coordinates, not comparable across patients)` : ""}`);
    if ((dev === "fnirs" || dev === "all") && F) {
      const why = {};
      F.missing.forEach(([nm, r]) => (why[r] = why[r] || []).push(nm));
      const left = Object.entries(why).map(([r, names]) => `${r}: ${names.map(esc).join(", ")}`).join("; ");
      miss.push(`fNIRS ${F.datasets.length} of ${S.bench_counts.fnirs}${left ? ` (not drawn: ${left})` : ""}`);
    }
    const fnote = F ? " fNIRS channels are moved to the head frame per study (the recording's landmarks, MNI or colin27 template coordinates, as in Universal Brain Model's pretraining) and projected onto the scalp." : "";
    $("ex-note").innerHTML = `Positions come from the channel headers cached when the datasets were prepared (one recording per montage, system or patient). ` +
      `EEG and MEG are in MNE's head frame. iEEG coverage is a density pooled over every dataset, from the MNI coordinates the studies ship: no contact is drawn individually.${fnote} All are drawn on the fsaverage template, so the alignment is approximate. Datasets shown: ${miss.join("; ")}. Drag to rotate, scroll to zoom, hover a point for its dataset.`;
  }

  function renderExplore() {
    const tab = state.exTab || "compare";
    $("ex-tabs").querySelectorAll(".tab").forEach((b) => { b.classList.toggle("on", b.dataset.tab === tab); b.onclick = () => { state.exTab = b.dataset.tab; renderExplore(); }; });
    const ctl = $("ex-controls"), body = $("ex-body"), body2 = $("ex-body2");
    ctl.innerHTML = ""; body2.innerHTML = ""; $("ex-note").innerHTML = "";
    if (body._fullLayout && window.Plotly.purge && tab === "datasets") { window.Plotly.purge(body); body._nbClick = false; }
    if (tab !== "datasets" && !body._fullLayout) body.innerHTML = "";
    ({ structure: renderStructure, compare: renderCompare, quantity: renderQuantity, sensors: renderSensors, datasets: renderDatasets, compute: renderCompute })[tab](ctl, body, body2);
  }

  // ------------------------------------------------------------------ NeuralBench at a glance (drawn live from the data)
  // the benchmark half of the paper's Fig. 1a, in the page: the recording devices (busts), the task categories (one disc per
  // device and domain, area = tasks) and every model's NB-<device> score as one dot (no model singled out). It plays
  // once when it scrolls into view (Replay to see it again), then stays explorable: hover for details, a disc opens
  // its category in the benchmark browser, a device or a dot opens the device's leaderboard.
  const reducedMotion = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // the task categories in the benchmark's own order (the results table's categories), the unscored ones last
  const glDomains = () => {
    const out = [];
    Object.values((D.table && D.table.categories) || {}).forEach((cs) => cs.forEach((c) => { if (!out.includes(c)) out.push(c); }));
    D.catalog.forEach((c) => { if (!out.includes(c.category)) out.push(c.category); });
    return out.filter((c) => !UNSCORED.has(c)).concat(out.filter((c) => UNSCORED.has(c)));
  };
  const SVGNS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs, text) {
    const e = document.createElementNS(SVGNS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => { if (v !== null && v !== undefined) e.setAttribute(k, v); });
    if (text !== undefined) e.textContent = text;
    return e;
  }
  let glTip = null, glAnims = [], glPlayed = false;
  function glTipShow(ev, html) {
    if (!glTip) { glTip = document.createElement("div"); glTip.className = "gl-tip"; overlayRoot().appendChild(glTip); }
    glTip.innerHTML = html;
    glTip.style.opacity = "1";
    const r = glTip.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - 14;
    glTip.style.left = `${x}px`;
    glTip.style.top = `${y}px`;
  }
  const glTipHide = () => { if (glTip) glTip.style.opacity = "0"; };
  let glArmed = null;
  function glBind(el, html, action, focusable) {
    const at = () => { const r = el.getBoundingClientRect(); return { clientX: r.left + r.width / 2, clientY: r.bottom }; };
    el.setAttribute("aria-label", html.replace(/<br>/g, ". ").replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim());
    if (focusable) {
      el.setAttribute("tabindex", "0");
      el.setAttribute("role", "button");
      el.addEventListener("focus", () => glTipShow(at(), html));
      el.addEventListener("blur", glTipHide);
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); glTipHide(); action(); } });
    }
    el.addEventListener("mousemove", (ev) => glTipShow(ev, html));
    el.addEventListener("mouseleave", glTipHide);
    el.addEventListener("pointerup", (e) => {
      if (e.pointerType !== "touch" || glArmed === el) return;
      glArmed = el;
      el._skipClick = true;
      glTipShow(at(), html.replace(/Click to/g, "Tap again to"));
    });
    el.addEventListener("click", () => { if (el._skipClick) { el._skipClick = false; return; } glArmed = null; glTipHide(); action(); });
  }
  const openLeaderboard = (d) => { state.device = d; state.lbView = "rank"; update(); $("results-head").scrollIntoView({ behavior: "smooth" }); };
  function openSunburstAt(id) {
    const el = $("sunburst");
    $("browse").scrollIntoView({ behavior: "smooth" });
    if (el && el.data && window.Plotly) {
      window.Plotly.restyle(el, { level: id });
      if (el._nbInfo && el._nbInfo[id]) $("sb-info").innerHTML = el._nbInfo[id];
    }
  }
  function renderGlance() {
    const host = $("glance-svg");
    if (!host) return;
    host.innerHTML = "";
    const m = D.meta, cat = D.catalog.filter((c) => c.status === "benchmark");
    const doms = glDomains().filter((g) => cat.some((c) => c.category === g));
    const k1 = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)}k` : `${x}`);
    const W = 1200, rowH = 92, top = 206, nRow = DEVIDS.length, H = top + nRow * rowH + 48;
    const devX = 18, domX0 = 292, domW = 45, cardX = domX0 + doms.length * domW + 34, cardW = W - cardX - 8;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "gl", role: "group", "aria-label": "NeuralBench at a glance: devices, task categories and every model's score" });
    const anim = [];
    // column heads: devices, task categories (pictograms of the paper), the NeuralBench card
    svg.appendChild(sv("text", { x: devX, y: 44, class: "gl-h" }, "Recording devices"));
    svg.appendChild(sv("text", { x: domX0, y: 44, class: "gl-h" }, "Task categories"));
    svg.appendChild(sv("text", { x: domX0, y: 64, class: "gl-sub" }, "tasks per device (disc area)"));
    doms.forEach((g, j) => {
      const cx = domX0 + j * domW + domW / 2;
      svg.appendChild(sv("text", { x: 0, y: 0, class: "gl-dom", transform: `translate(${cx + 3},${top - 44}) rotate(-40)` }, g));
      if (DOMAIN_ICON[g]) svg.appendChild(sv("image", { href: mediaSrc(`dom_${DOMAIN_ICON[g]}.webp`), x: cx - 8, y: top - 36, width: 16, height: 16, class: "gl-icon" }));
      else svg.appendChild(sv("text", { x: cx, y: top - 23, class: "gl-dom", "text-anchor": "middle" }, "\u2013"));
    });
    svg.appendChild(sv("line", { x1: devX, x2: cardX - 22, y1: top - 10, y2: top - 10, class: "gl-rule" }));
    const card = sv("g");
    card.appendChild(sv("rect", { x: cardX, y: 14, width: cardW, height: H - 22, rx: 16, class: "gl-card" }));
    card.appendChild(sv("text", { x: cardX + 22, y: 52, class: "gl-title" }, "NeuralBench"));
    card.appendChild(sv("text", { x: cardX + 22, y: 80, class: "gl-sub" }, "every model evaluated the same way on every task of a device"));
    card.appendChild(sv("text", { x: cardX + 22, y: 102, class: "gl-sub" }, "one mark per model, fine-tuned (AP-FT)"));
    const rel = !state.glAbs;  // the paper's Fig. 1: each model's mean score relative to each task's best model
    card.appendChild(sv("text", { x: cardX + 22, y: top - 24, class: "gl-h" }, "Score"));
    card.appendChild(sv("text", { x: cardX + 78, y: top - 24, class: "gl-sub" }, rel ? "% of each task's best model, mean over tasks" : "NeuralBench score (0 = Dummy, 100 = perfect)"));
    const gm = $("glance-mode");
    if (gm) {
      gm.innerHTML = [["rel", "Relative to the best"], ["abs", "NeuralBench score"]].map(([k, l]) => `<button type="button" class="seg${(k === "abs") === !rel ? " on" : ""}" data-k="${k}">${l}</button>`).join("");
      gm.querySelectorAll("button").forEach((b) => (b.onclick = () => { state.glAbs = b.dataset.k === "abs" || undefined; scheduleHash(); glPlayed = true; renderGlance(); playGlance(); }));
    }
    card.appendChild(sv("line", { x1: cardX, x2: cardX + cardW, y1: top - 10, y2: top - 10, class: "gl-rule" }));
    svg.appendChild(card);
    // every model's score per device (the default adaptation's leaderboard), on one axis
    const lbAll = D.leaderboards[m.default_adaptation] || [];
    const S0 = D.scores[m.default_adaptation] || {};
    const relOf = (d) => {
      // per scored task of the device, its best model's score (floors out, clipped at 0); a model's relative score: the
      // mean over its tasks of its score over the best one, in %
      const tasks = D.tasks.filter((t) => t.device === d && !UNSCORED.has(t.category) && S0[t.id]).map((t) => t.id);
      const best = Object.fromEntries(tasks.map((t) => [t, Math.max(0, ...Object.entries(S0[t]).filter(([mm]) => !FLOORS.includes(mm)).map(([, v]) => Math.max(0, v[0] || 0)))]));
      return (name) => { const xs = tasks.filter((t) => S0[t][name] && best[t] > 0).map((t) => (100 * Math.max(0, S0[t][name][0])) / best[t]); return xs.length ? mean(xs) : null; };
    };
    const scores = Object.fromEntries(DEVIDS.map((d) => {
      const r0 = rel ? relOf(d) : null;
      return [d, lbAll.filter((r) => r.device_global[d] && !FLOORS.includes(r.name))
        .map((r) => ({ n: r.name, s: rel ? r0(r.name) : 100 * r.device_global[d].score, nb: 100 * r.device_global[d].score, rk: r.device_global[d].rank }))
        .filter((x) => x.s !== null).sort((a, b) => a.s - b.s)];
    }));
    const smax = rel ? 100 : Math.max(60, Math.ceil(Math.max(...DEVIDS.flatMap((d) => scores[d].map((x) => x.s))) / 10) * 10);
    const sx0 = cardX + 26, sx1 = cardX + cardW - 64, sx = (v) => sx0 + (sx1 - sx0) * Math.max(0, Math.min(1, v / smax));
    for (let v = 0; v <= smax; v += 20) {
      card.appendChild(sv("line", { x1: sx(v), x2: sx(v), y1: top, y2: top + nRow * rowH, class: "gl-grid" }));
      card.appendChild(sv("text", { x: sx(v), y: top + nRow * rowH + 22, class: "gl-tick", "text-anchor": "middle" }, rel ? `${v}%` : v));
    }
    DEVIDS.forEach((d, i) => {
      const y = top + i * rowH, cy = y + rowH / 2, dv = m.devices.find((x) => x.id === d) || {};
      const nTasks = cat.filter((c) => c.device === d).length, delay = 200 + i * 420;
      if (i) svg.appendChild(sv("line", { x1: devX, x2: cardX - 22, y1: y, y2: y, class: "gl-rule soft" }));
      // the device: bust, name, datasets and tasks
      const gd = sv("g", { class: "gl-devrow" });
      gd.appendChild(sv("image", { href: mediaSrc(`bust_${d}.webp`), x: devX, y: cy - 34, width: 60, height: 68 }));
      const nm = sv("text", { x: devX + 74, y: cy - 3, class: "gl-dev" }, DEVLBL[d]);
      nm.style.fill = devInk(d);
      gd.appendChild(nm);
      glBind(gd, `<b>${DEVLBL[d]}</b>: ${nTasks} tasks on ${dv.n_datasets_core} datasets (NeuralBench-Extended: ${dv.n_datasets}), ${scores[d].length} models<br><span class="k">Click to open its leaderboard</span>`, () => openLeaderboard(d), true);
      svg.appendChild(gd);
      anim.push([gd, [{ opacity: 0, transform: "translateX(-16px)" }, { opacity: 1, transform: "none" }], { duration: 450, delay }]);
      // one disc per task category, area = tasks; the unscored domain (Signal) in gray; no task: a dot
      doms.forEach((g, j) => {
        const ts = cat.filter((c) => c.device === d && c.category === g), n = ts.length, cx = domX0 + j * domW + domW / 2;
        const col = UNSCORED.has(g) ? (T === THEMES.dark ? "#8b939c" : "#5f6368") : DEVCOL[d];
        const gg = sv("g", { class: n ? "gl-disc" : "gl-empty" });
        gg.appendChild(sv("circle", { cx, cy, r: n ? 5.5 + 5.4 * Math.sqrt(n) : 2.2, fill: n ? col : "var(--na)" }));
        if (n >= 3) {
          const t = sv("text", { x: cx, y: cy + 4.5, class: "gl-n", "text-anchor": "middle" }, n);
          t.style.fill = textOn(col);
          gg.appendChild(t);
        }
        if (n) {
          glBind(gg, `<b>${DEVLBL[d]}, ${esc(g)}</b>: ${n} task${n > 1 ? "s" : ""}<br>${ts.map((c) => esc(prettyTask(c.task))).join(", ")}<br><span class="k">Click to open it in the browser below</span>`, () => openSunburstAt(`${d}/${g}`), true);
        }
        gg.style.transformBox = "fill-box";
        gg.style.transformOrigin = "center";
        svg.appendChild(gg);
        anim.push([gg, [{ opacity: 0, transform: "scale(0)" }, { opacity: 1, transform: "scale(1)" }], { duration: 420, delay: delay + 140 + j * 45, easing: "cubic-bezier(.3,1.5,.5,1)" }]);
      });
      // every model's score: the dots slide in from 0; the best score is labeled, no model named
      const ms = scores[d], best = ms.length ? ms[ms.length - 1].s : 0;
      card.appendChild(sv("line", { x1: sx0, x2: sx1, y1: cy, y2: cy, class: "gl-base" }));
      ms.forEach((x, k) => {
        const top1 = k === ms.length - 1;
        const at = sv("g", { transform: `translate(${sx(x.s).toFixed(1)},${cy})` });
        const c = sv("path", { d: markPath(typeOf(x.n), top1 ? 7 : 5), fill: DEVCOL[d], "fill-opacity": top1 ? 1 : 0.5, class: "gl-dot" });
        at.appendChild(c);
        glBind(c, `<b>${esc(x.n)}</b>, ${DEVLBL[d]}<br>${rel ? `${fmt(x.s, 0)}% of each task's best model on average, ` : ""}${nbScore(d)} ${fmt(x.nb, 1)}${x.rk ? `, rank ${x.rk}` : ""}<br><span class="k">Click to open the rankings</span>`, () => openLeaderboard(d), false);
        card.appendChild(at);
        anim.push([c, [{ opacity: 0, transform: `translateX(${(sx(0) - sx(x.s)).toFixed(1)}px)` }, { opacity: 1, transform: "none" }], { duration: 950, delay: delay + 280 + k * 16 }]);
      });
      const lab = sv("text", { x: sx(best), y: cy - 15, class: "gl-best", "text-anchor": "middle" }, rel ? `best ${fmt(best, 0)}%` : `best ${fmt(best, 1)}`);
      lab.style.fill = devInk(d);
      card.appendChild(lab);
      anim.push([lab, [{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 320, delay: delay + 1250 }]);
    });
    // the takeaway: how close each device's best model comes, and how many models share the best task scores
    const gt = $("glance-take");
    if (gt) {
      const bests = DEVIDS.filter((d) => scores[d].length).map((d) => scores[d][scores[d].length - 1].s);
      const winners = DEVIDS.map((d) => new Set(D.tasks.filter((t) => t.device === d && !UNSCORED.has(t.category) && S0[t.id])
        .map((t) => Object.entries(S0[t.id]).filter(([mm]) => !FLOORS.includes(mm)).sort((a, b) => (b[1][0] || 0) - (a[1][0] || 0))[0]).filter(Boolean).map(([mm]) => mm)).size);
      gt.innerHTML = rel ? `The best model of each device reaches <b>${fmt(Math.min(...bests), 0)}</b> to <b>${fmt(Math.max(...bests), 0)}%</b> of each task's best score on average, and the best task scores come from <b>${Math.min(...winners)}</b> to <b>${Math.max(...winners)}</b> different models per device.`
        : `The best NeuralBench score is ${DEVIDS.filter((d) => scores[d].length).map((d) => `<b>${fmt(scores[d][scores[d].length - 1].s, 1)}</b> on ${DEVLBL[d]}`).join(", ")}; scores are not comparable across devices.`;
    }
    if (!glPlayed && !reducedMotion()) svg.style.opacity = "0";
    host.appendChild(svg);
    host._anim = anim;
  }
  function playGlance() {
    const host = $("glance-svg");
    glAnims.forEach((a) => a.cancel());
    glAnims = [];
    if (host && host.firstChild) host.firstChild.style.opacity = "1";
    if (!host || !host._anim || reducedMotion() || !Element.prototype.animate) return;
    host._anim.forEach(([el, kf, opt]) => glAnims.push(el.animate(kf, Object.assign({ fill: "backwards", easing: "cubic-bezier(.2,.8,.2,1)" }, opt))));
  }
  function initGlance() {
    renderGlance();
    if ($("glance-replay")) $("glance-replay").onclick = playGlance;
    if (!("IntersectionObserver" in window)) { playGlance(); return; }
    const obs = new IntersectionObserver((ents) => ents.forEach((e) => {
      if (e.isIntersecting && !glPlayed) { glPlayed = true; playGlance(); obs.disconnect(); }
    }), { threshold: 0.3 });
    obs.observe($("glance"));
  }

  // ------------------------------------------------------------------ Fig. 1 (highlights): score against parameters
  // The paper's "scaling against the other models" panel (figs/journal/scaling_models.py) with every model drawn alike: one
  // panel per device, NB-<device> score against parameters (log axis; handcrafted features, without a trained backbone,
  // at 0 as in the paper), device color, shape by family, each device's best foundation and task-specific models named.
  // Fine-tuned or frozen (one y range per device for both, so a toggle moves the points); hover for a model; a click opens
  // it in the scaling section (that device, parameters on x), a device name opens its leaderboard.
  const FIG_HANDCRAFTED = new Set(["Handcrafted", "Connectome"]);  // the paper's handcrafted features (Identity: task-specific)
  const FP = { W: 240, H: 226, L: 32, R: 8, T: 12, B: 40, X0: 1e3, X1: 1e9, GAP: 22 };
  const FAMNAME = { foundation: "foundation model", multi: "foundation model pretrained on several devices", task: "task-specific model", handcrafted: "handcrafted features" };
  let fpMode = null, fpPlayed = false, fpPrev = {};
  const fpModes = () => [D.meta.default_adaptation, "frozen_no-agg_attentive"].filter((a, i, arr) => D.leaderboards[a] && arr.indexOf(a) === i);
  function figParamsPoints(ad, d) {
    return (D.leaderboards[ad] || []).filter((r) => r.device_global[d] && !FLOORS.includes(r.name)).map((r) => {
      const g = r.device_global[d], hc = FIG_HANDCRAFTED.has(r.name) || r.family === "baseline";
      return { n: r.name, fam: hc ? "handcrafted" : r.family === "foundation" ? (isMultiPre(r.name) ? "multi" : "foundation") : "task",
        p: hc ? 0 : (D.models[r.name] || {}).n_params || null, s: 100 * g.score, lo: 100 * g.lo, hi: 100 * g.hi,
        rk: g.rank, nm: g.n_models, part: g.n_tasks < g.n_tasks_total, nt: g.n_tasks, ntt: g.n_tasks_total };
    });
  }
  function fpRho(ad, d) {
    const ps = figParamsPoints(ad, d).filter((x) => x.p > 0);
    return spearman(ps.map((x) => Math.log10(x.p)), ps.map((x) => x.s));
  }
  function openScalingFor(d, m) {
    state.scaleHighlight = m;
    state.gX = "n_params";
    if ($("g-x")) $("g-x").value = "n_params";
    if (state.device !== "all" && state.device !== d) { state.device = d; update(); }
    else { state.scaleDevice = d; runStep(renderScaling); }
    $("scaling-sec").scrollIntoView({ behavior: "smooth" });
  }
  function renderFigParams() {
    const host = $("fig-params-panels");
    if (!host) return;
    const modes = fpModes();
    if (!fpMode || !modes.includes(fpMode)) fpMode = modes[0];
    const seg = $("fig-params-mode");
    if (seg) {
      seg.innerHTML = adaptSegs(modes, fpMode);
      seg.querySelectorAll("button").forEach((b) => (b.onclick = () => { if (b.dataset.a !== fpMode) { fpMode = b.dataset.a; renderFigParams(); } }));
    }
    const lx0 = FP.L + FP.GAP, lx1 = FP.W - FP.R;
    const lx = (p) => lx0 + ((lx1 - lx0) * (Math.log10(p) - Math.log10(FP.X0))) / (Math.log10(FP.X1) - Math.log10(FP.X0));
    const x0 = FP.L + 7, yb = FP.H - FP.B;
    const animate = !reducedMotion();
    const prev = fpPrev;
    fpPrev = {};
    const missing = [];
    host.style.minHeight = `${host.offsetHeight}px`;  // no collapse while redrawing (the page would jump)
    host.innerHTML = "";
    DEVIDS.forEach((d) => {
      const pts = figParamsPoints(fpMode, d);
      pts.filter((x) => x.p === null).forEach((x) => missing.push(`${x.n} (${DEVLBL[d]})`));
      const shown = pts.filter((x) => x.p !== null);
      const all = modes.flatMap((a) => figParamsPoints(a, d).filter((x) => x.p !== null).map((x) => x.s));
      const y0 = Math.max(0, Math.floor((Math.min(...all) - 2) / 5) * 5), y1 = Math.ceil((Math.max(...all) + 3) / 5) * 5;
      const Y = (v) => FP.T + ((yb - FP.T) * (1 - (v - y0) / (y1 - y0)));
      const X = (x) => (x.p > 0 ? lx(Math.min(FP.X1, Math.max(FP.X0, x.p))) : x0);
      const dv = D.meta.devices.find((x) => x.id === d) || {};
      const cell = document.createElement("div");
      cell.className = "fp-cell";
      cell.innerHTML = `<button type="button" class="fp-dev" title="Open the ${DEVLBL[d]} leaderboard">${bustImg(d, "fp-bust")}` +
        `<span><b style="color:${devInk(d)}">${DEVLBL[d]}</b></span></button>`;
      cell.querySelector(".fp-dev").onclick = () => openLeaderboard(d);
      const svg = sv("svg", { viewBox: `0 0 ${FP.W} ${FP.H}`, class: "fp", role: "group", "aria-label": `${DEVLBL[d]}: NeuralBench score against parameters` });
      const step = y1 - y0 > 30 ? 10 : 5;
      for (let v = Math.ceil(y0 / step) * step; v <= y1 + 1e-9; v += step) {
        svg.appendChild(sv("line", { x1: FP.L, x2: lx1, y1: Y(v), y2: Y(v), class: "fp-grid" }));
        svg.appendChild(sv("text", { x: FP.L - 5, y: Y(v) + 4, class: "fp-tick", "text-anchor": "end" }, v));
      }
      svg.appendChild(sv("line", { x1: FP.L, x2: lx1, y1: yb, y2: yb, class: "fp-axis" }));
      svg.appendChild(sv("text", { x: x0, y: yb + 15, class: "fp-tick", "text-anchor": "middle" }, "0"));
      [0, 4].forEach((dx) => svg.appendChild(sv("line", { x1: x0 + 8 + dx, x2: x0 + 11 + dx, y1: yb + 3.5, y2: yb - 3.5, class: "fp-break" })));
      for (let k = 3; k <= 9; k++) {
        const xx = lx(10 ** k);
        svg.appendChild(sv("line", { x1: xx, x2: xx, y1: yb, y2: yb + 3, class: "fp-axis" }));
        if (k % 2 === 1) svg.appendChild(sv("text", { x: xx, y: yb + 15, class: "fp-tick", "text-anchor": "middle" }, { 3: "1k", 5: "100k", 7: "10M", 9: "1B" }[k]));
      }
      svg.appendChild(sv("text", { x: (FP.L + lx1) / 2, y: FP.H - 6, class: "fp-lab", "text-anchor": "middle" }, "parameters"));
      const order = { handcrafted: 0, task: 1, foundation: 2, multi: 3 };
      shown.slice().sort((a, b) => order[a.fam] - order[b.fam] || a.s - b.s).forEach((x) => {
        const key = `${d}|${x.n}`, px = X(x), py = Y(x.s);
        fpPrev[key] = [px, py];
        const g = sv("g", { class: `fp-pt fam-${x.fam}` });
        const shape = sv("path", { d: markPath(x.fam === "multi" ? "foundation" : { task: "task_specific" }[x.fam] || x.fam, 5) });
        shape.setAttribute("fill", x.fam === "multi" ? MULTI_GRAY() : DEVCOL[d]);
        g.appendChild(shape);
        const from = prev[key] || (!fpPlayed && animate ? [px, yb] : [px, py]);
        g.style.transform = `translate(${from[0]}px, ${from[1]}px)`;
        if (!prev[key] && !fpPlayed && animate) g.style.opacity = "0";
        g.dataset.to = `${px},${py}`;
        glBind(g, `<b>${esc(x.n)}</b>, ${DEVLBL[d]}, ${FAMNAME[x.fam]}<br>` +
          `${x.p > 0 ? `${siFmt(x.p)} parameters` : "no trained backbone"}, ${nbScore(d)} <b>${fmt(x.s, 1)}</b> [${fmt(x.lo, 1)}, ${fmt(x.hi, 1)}]` +
          `${x.part ? ` † ${x.nt}/${x.ntt} tasks` : ""}<br>rank ${x.rk} of ${x.nm}<br><span class="k">Click to explore it</span>`, () => openScalingFor(d, x.n), false);
        svg.appendChild(g);
      });
      const labels = [];
      [["foundation", "multi"], ["task"]].forEach((fs) => {
        const c = shown.filter((x) => fs.includes(x.fam));
        if (c.length) { const b = c.reduce((a, x) => (x.s > a.s ? x : a)); labels.push({ x: X(b), y: Y(b.s), t: b.n, multi: b.fam === "multi" }); }
      });
      labels.sort((a, b) => a.y - b.y).forEach((l, i) => {
        const right = l.x < lx1 - 96;
        let ly = Math.max(FP.T + 4, l.y + 4);
        if (i && Math.abs(ly - labels[i - 1].ly) < 13) ly = labels[i - 1].ly + 13;
        l.ly = ly;
        const t = sv("text", { x: l.x + (right ? 8 : -8), y: ly, class: "fp-name", "text-anchor": right ? "start" : "end" }, l.t);
        t.style.fill = l.multi ? "var(--muted)" : devInk(d);
        svg.appendChild(t);
      });
      cell.appendChild(svg);
      host.appendChild(cell);
    });
    host._go = (stagger) => host.querySelectorAll(".fp-pt").forEach((g, i) => {
      const [x, y] = g.dataset.to.split(",");
      g.style.transitionDelay = stagger ? `${Math.min(1100, i * 11)}ms` : "0ms";
      g.style.transform = `translate(${x}px, ${y}px)`;
      g.style.opacity = "1";
    });
    host.style.minHeight = "";
    if (fpPlayed || !animate) requestAnimationFrame(() => requestAnimationFrame(() => host._go(false)));
    if ($("fig-params-miss")) $("fig-params-miss").textContent = missing.length ? ` Without a parameter count, not drawn: ${missing.join(", ")}.` : "";
    // the takeaway, from the data: sizes of the two families, the score-size correlation per device in both modes
    const take = $("fig-params-take");
    if (!take) return;
    const pF = [], pT = [];
    DEVIDS.forEach((d) => figParamsPoints(modes[0], d).forEach((x) => { if (x.p > 0) (x.fam === "foundation" || x.fam === "multi" ? pF : pT).push(x.p); }));
    const ratio = median(pF) / median(pT);
    const r = ratio >= 100 ? Math.round(ratio / 100) * 100 : ratio >= 10 ? Math.round(ratio / 10) * 10 : Math.round(ratio);
    const ft = DEVIDS.map((d) => [d, fpRho(modes[0], d)]), fz = modes[1] ? DEVIDS.map((d) => [d, fpRho(modes[1], d)]) : null;
    const nPos = ft.filter(([, v]) => v > 0).length, every = nPos === DEVIDS.length ? "on every device" : `on ${nPos} of ${DEVIDS.length} devices`;
    const weaker = fz ? fz.filter(([d, v]) => v < ft.find((x) => x[0] === d)[1]).length : 0;
    const rng = (xs) => `${fmt(Math.min(...xs.map((x) => x[1])), 2)} to ${fmt(Math.max(...xs.map((x) => x[1])), 2)}`;
    take.innerHTML = `Foundation models are about <b>${r}\u00d7 larger</b> than task-specific models; fine-tuned, larger models score higher ${every} (Spearman \u03c1 ${rng(ft)})` +
      (fz ? `, ${weaker >= DEVIDS.length - 1 ? "less so" : "differently"} with a frozen encoder (\u03c1 ${rng(fz)}).` : ".");
  }
  function initFigParams() {
    renderFigParams();
    const fig = $("fig-params");
    if (!fig || fpPlayed || reducedMotion() || !("IntersectionObserver" in window)) { fpPlayed = true; return; }
    const obs = new IntersectionObserver((ents) => ents.forEach((e) => {
      if (e.isIntersecting && !fpPlayed) { fpPlayed = true; const h = $("fig-params-panels"); if (h && h._go) h._go(true); obs.disconnect(); }
    }), { threshold: 0.25 });
    obs.observe(fig);
  }

  // ------------------------------------------------------------------ task card
  // One task in a side panel: every model's score (the filter bar's adaptation) and, from Universal Brain Model's space-time
  // gallery (site/nb-landing-gallery.json: tools/gallery_media.py), where its information is (Universal Brain Model's map next
  // to the raw recordings', same scale) and when (decoding over time). Opened from the task x model map, the
  // head-to-head plot, the benchmark browser and the "Find a task" box; its task id is kept in the URL hash.
  let galleryP = null;
  function galleryData() {
    if (window.NB_LANDING_GALLERY !== undefined) return Promise.resolve(window.NB_LANDING_GALLERY);
    if (!FEATURED()) return Promise.resolve(null);  // the brain maps belong to the Universal Brain Model profile
    if (!galleryP) {
      galleryP = fetch("nb-landing-gallery.json").then((r) => (r.ok ? r.json() : null)).catch(() => null)
        .then((g) => { window.NB_LANDING_GALLERY = g; return g; });
    }
    return galleryP;
  }
  function taskCardShell() {
    if ($("taskcard")) return $("taskcard");
    overlayRoot().insertAdjacentHTML("beforeend", `<div id="tc-back" class="tc-back" hidden></div>` +
      `<aside id="taskcard" class="taskcard" hidden role="dialog" aria-modal="true" aria-labelledby="tc-title"><button type="button" class="tc-close" id="tc-close" title="Close (Esc)">✕</button><div id="tc-body"></div></aside>`);
    $("tc-close").onclick = closeTask;
    $("tc-back").onclick = closeTask;
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeTask(); });
    return $("taskcard");
  }
  let tcReturn = null;
  const setInert = (on) => [pageMain(), $("pagenav")].forEach((x) => { if (x) x.inert = on; });
  function closeTask() {
    const el = $("taskcard");
    if (!el || el.hidden) return;
    el.hidden = true;
    $("tc-back").hidden = true;
    setInert(false);
    delete state.task;
    writeHash();
    if (tcReturn && document.contains(tcReturn) && tcReturn.focus) tcReturn.focus();
    tcReturn = null;
  }
  function curveSvg(c, d) {
    // decoding r over time, Universal Brain Model (device color) and raw (gray) with their 95% bands; shaded: NeuralBench's window
    const W = 580, H = 220, L = 46, R = 14, TP = 14, B = 36, xs = c.t;
    const ks = ["raw", "featured"].filter((k) => c[k] && c[k].r);
    const vals = ks.flatMap((k) => [].concat(c[k].lo || c[k].r, c[k].hi || c[k].r)).filter((v) => v !== null && v !== undefined);
    if (!vals.length || xs.length < 2) return "";
    const y0 = Math.min(0, ...vals), y1 = Math.max(...vals) * 1.1 || 1;
    const X = (t) => L + ((W - L - R) * (t - xs[0])) / (xs[xs.length - 1] - xs[0]);
    const Y = (v) => TP + (H - TP - B) * (1 - (v - y0) / (y1 - y0));
    const line = (a) => a.map((v, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("");
    const col = { featured: DEVCOL[d], raw: T === THEMES.dark ? "#9aa0a6" : "#5a5a5a" };
    let s = `<svg viewBox="0 0 ${W} ${H}" class="tc-curve" role="img" aria-label="Decoding over time">`;
    if (c.nb) s += `<rect x="${X(Math.max(xs[0], c.nb[0])).toFixed(1)}" y="${TP}" width="${Math.max(0, X(Math.min(xs[xs.length - 1], c.nb[1])) - X(Math.max(xs[0], c.nb[0]))).toFixed(1)}" height="${H - TP - B}" class="tc-nb"/>`;
    const step = (y1 - y0) / 4, mag = 10 ** Math.floor(Math.log10(step)), tick = Math.ceil(step / mag) * mag;
    for (let v = Math.ceil(y0 / tick) * tick; v <= y1 + 1e-9; v += tick) {
      s += `<line x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" class="tc-grid${Math.abs(v) < 1e-9 ? " zero" : ""}"/><text x="${L - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${+v.toFixed(3)}</text>`;
    }
    for (let t = Math.ceil(xs[0]); t <= xs[xs.length - 1]; t += xs[xs.length - 1] - xs[0] > 12 ? 4 : 1) {
      s += `<text x="${X(t).toFixed(1)}" y="${H - B + 16}" text-anchor="middle">${t}</text>`;
    }
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">time from the event (s)${c.nb ? ", shaded: NeuralBench's window" : ""}</text>`;
    ks.forEach((k) => {
      const v = c[k];
      if (v.lo && v.hi) s += `<path d="${line(v.lo)}${v.hi.slice().reverse().map((h, i) => `L${X(xs[v.hi.length - 1 - i]).toFixed(1)},${Y(h).toFixed(1)}`).join("")}Z" fill="${col[k]}" fill-opacity="0.16"/>`;
      s += `<path d="${line(v.r)}" fill="none" stroke="${col[k]}" stroke-width="${k === "featured" ? 2.4 : 1.8}"/>`;
    });
    s += `<g class="tc-leg"><rect x="${L + 8}" y="${TP + 4}" width="14" height="3" fill="${col.featured}"/><text x="${L + 26}" y="${TP + 9}" style="fill:var(--fg)">Universal Brain Model</text>` +
      `<rect x="${L + 128}" y="${TP + 4}" width="14" height="3" fill="${col.raw}"/><text x="${L + 146}" y="${TP + 9}" style="fill:var(--fg)">raw recordings</text></g></svg>`;
    return s;
  }
  function openTask(tid) {
    const t = D.tasks.find((x) => x.id === tid);
    if (!t) return;
    const el = taskCardShell();
    if (el.hidden) tcReturn = document.activeElement;
    el.hidden = false;
    $("tc-back").hidden = false;
    setInert(true);
    setTimeout(() => $("tc-close").focus(), 0);
    el.scrollTop = 0;
    state.task = tid;
    writeHash();
    const d = t.device, gid = tid.replace("/", "--");
    const cov = (D.coverage || []).find((c) => `${c.device}/${c.task}` === tid);
    const doc = cov ? D.meta.docs_base + cov.doc : null;
    const s = (D.scores[state.adapt] || {})[tid] || {};
    const ms = Object.keys(s).filter((m) => famOK(m) && !FLOORS.includes(m)).sort((a, b) => s[b][0] - s[a][0]);
    const adaptLbl = (D.meta.adaptations.find((a) => a.id === state.adapt) || {}).label || state.adapt;
    const max = Math.max(1e-9, ...ms.map((m) => Math.max(0, s[m][0]) + (s[m][1] || 0)));
    const row = (m, i) => {
      const v = s[m], w = (100 * Math.max(0, v[0])) / max, e = (100 * (Math.max(0, v[0]) + (v[1] || 0))) / max;
      return `<div class="tc-bar${m === FEATURED() ? " feat" : ""}" title="${esc(`${m}: ${fmt(100 * v[0], 1)} ± ${fmt(100 * v[1], 1)} (${t.metric} ${fmt(v[2], 2)})`)}">` +
        `<span class="tc-rk">${i + 1}</span><span class="tc-m">${nameHtml(m)}</span>` +
        `<span class="tc-track"><i style="width:${w.toFixed(1)}%;background:${barCol(m, d)}"></i><b style="left:${Math.min(100, e).toFixed(1)}%"></b></span>` +
        `<span class="tc-v"${v[0] < 0 ? ` title="below the Dummy (${fmt(100 * v[0], 1)}), counted as 0"` : ""}>${fmt(100 * Math.max(0, v[0]), 1)}</span></div>`;
    };
    $("tc-body").innerHTML =
      `<div class="tc-kicker">${bustImg(d, "tc-bust")}<span style="color:${devInk(d)};font-weight:700">${DEVLBL[d]}</span>${domIcon(t.category)}<span>${esc(t.category)}</span></div>` +
      `<h3 id="tc-title">${esc(prettyTask(t.task))}</h3>` +
      `<div class="tc-sub">Default dataset <b>${esc(t.dataset)}</b>, ${esc(t.metric)}, ${ms.length} models, ${esc(adaptLbl)}${doc ? `, <a href="${esc(doc)}"${docTarget()}>task page ↗</a>` : ""}</div>` +
      `<div class="tc-sec"><div class="tc-h">Scores <span class="muted">0 = Dummy, 100 = perfect, bar end: + 1 sd over seeds</span></div>` +
      `<div class="tc-bars" id="tc-bars">${ms.slice(0, 12).map(row).join("")}</div>` +
      (ms.length > 12 ? `<button type="button" class="linkbtn" id="tc-more">Show all ${ms.length} models</button>` : "") + `</div>` +
      `<div class="tc-sec" id="tc-gal"><div class="tc-h">Where and when</div><p class="muted">Loading…</p></div>`;
    if ($("tc-more")) $("tc-more").onclick = () => { $("tc-bars").innerHTML = ms.map(row).join(""); $("tc-more").remove(); };
    if (!FEATURED()) { if ($("tc-gal")) $("tc-gal").remove(); return; }
    galleryData().then((G) => {
      const box = $("tc-gal");
      if (!box || state.task !== tid) return;
      const g = G && G.tasks && G.tasks[tid];
      if (!g) { box.innerHTML = `<div class="tc-h">Where and when</div><p class="muted">Not in Universal Brain Model's space-time gallery.</p>`; return; }
      const st = g.st || {}, unit = g.unit || "unit";
      const ci = (x) => (x ? `${fmt(x.r, 3)} <small>[${fmt(x.lo, 3)}, ${fmt(x.hi, 3)}]</small>` : "–");
      const flags = (g.flags || []).map((f) => { const fl = (G.meta.flags || {})[f]; return fl ? `<span title="${esc(fl[1] || "")}">${esc(fl[0])}</span>` : ""; }).join("");
      const img = (k, cap) => { const src = mediaSrc(`gallery/${gid}__${k}.webp`); return `<figure><img src="${src}" alt="${esc(cap)}" data-src="${src}"><figcaption>${cap}</figcaption></figure>`; };
      box.innerHTML = `<div class="tc-h">Where and when <span class="muted">Universal Brain Model, frozen tokens, ridge readout${g.split ? ` on ${esc(g.split)}` : ""}</span></div>` +
        `<div class="tc-st"><div><span class="lab">Universal Brain Model</span><b style="color:${devInk(d)}">${ci(st.featured)}</b></div><div><span class="lab">Raw recordings</span><b>${ci(st.raw)}</b></div>` +
        (st.featured && st.featured.p_vs_raw !== undefined && st.featured.p_vs_raw !== null ? `<div><span class="lab">p, vs raw</span><b>${pFmt(st.featured.p_vs_raw)}</b></div>` : "") + `</div>` +
        (g.maps ? `<div class="tc-maps${g.kind === "topo" ? " two" : ""}">${img("featured", "Universal Brain Model")}${img("raw", "Raw recordings")}</div>` +
          `<div class="tc-note">Decoding r per ${esc(unit)}${g.n_units ? ` (${g.n_units})` : ""}, same color scale${g.region ? `; task region: ${esc(g.region)}` : ""}.` +
          (g.top ? ` Best ${esc(unit)}s: Universal Brain Model ${esc(g.top.full || "–")}; raw ${esc(g.top.raw || "–")}.` : "") + `</div>`
          : `<p class="muted">No map for this task${g.tnote ? `: ${esc(g.tnote)}` : g.notes ? `: ${esc(g.notes)}` : ""}.</p>`) +
        (g.curve ? `<div class="tc-h2">Decoding over time</div>${curveSvg(g.curve, d)}` : "") +
        (flags ? `<div class="tc-flags">${flags}</div>` : "") +
        `<div class="tc-foot">Scores: the leaderboard's results. Where and when: Universal Brain Model in its space-time gallery (${esc(G.meta.built || "")}), on the default dataset.</div>`;
      box.querySelectorAll(".tc-maps img").forEach((im) => (im.onclick = () => lightbox(im.dataset.src)));
    });
  }

  // ------------------------------------------------------------------ section navigation
  // a slim bar above the filter bar: one link per section, the current one highlighted (scroll-spy); links scroll
  // without touching the URL hash (the hash holds the filter state)
  const NAV = [["blog", "Highlights"], ["explore", "Benchmark"], ["browse", "Browse"], ["results-head", "Results"], ["feat-sec", "Universal Brain Model"],
    ["adaptation-sec", "Adaptation"], ["capability-sec", "Robustness"], ["scaling-sec", "Scaling"], ["protocol-sec", "Protocol"], ["use", "Use"], ["cite", "Cite"]];
  function initNav() {
    const nav = $("pagenav"), box = $("pagenav-links");
    if (!nav || !box) return;
    const items = NAV.filter(([id]) => $(id) && !$(id).hidden && (id !== "feat-sec" || (D.featured && D.featured.scaling)));
    box.innerHTML = `<div class="pn-links"><a class="brand" href="#" aria-label="Back to the top"></a>` + items.map(([id, lab]) => `<a href="#${id}" data-id="${id}">${lab}</a>`).join("") +
      `</div><div class="pn-tools" id="pn-tools"></div>`;
    const logo = document.querySelector("header.hero .nb-logo");
    if (logo) box.querySelector(".brand").appendChild(logo.cloneNode(true));
    const setH = () => document.documentElement.style.setProperty("--nav-h", `${nav.offsetHeight}px`);
    setH();
    window.addEventListener("resize", setH);
    items.forEach(([id, lab], i) => {
      const h2 = $(id).querySelector("h2");
      if (h2 && !h2.querySelector(".h-num")) h2.insertAdjacentHTML("afterbegin", `<span class="h-num" aria-hidden="true">${String(i + 1).padStart(2, "0")}</span>`);
    });
    // "Find a task": every scored task by name and device; picking one opens its card
    const opts = D.tasks.map((t) => [`${prettyTask(t.task)}, ${DEVLBL[t.device]}`, t.id]).sort((x, y) => x[0].localeCompare(y[0]));
    $("pn-tools").insertAdjacentHTML("beforeend", `<input type="search" class="task-find" id="task-find" list="task-dl" placeholder="Find a task…" aria-label="Find a task (name, then Enter)">` +
      `<datalist id="task-dl">${opts.map(([l]) => `<option value="${esc(l)}"></option>`).join("")}</datalist>`);
    const tb = $("theme-toggle");
    if (tb) $("pn-tools").appendChild(tb);
    const byLabel = Object.fromEntries(opts);
    const find = (q) => byLabel[q] || (opts.find(([l]) => l.toLowerCase().includes(q.trim().toLowerCase())) || [])[1];
    $("task-find").addEventListener("change", (e) => { const tid = byLabel[e.target.value]; if (tid) { openTask(tid); e.target.value = ""; } });
    $("task-find").addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || !e.target.value.trim()) return;
      const tid = find(e.target.value);
      if (tid) { openTask(tid); e.target.value = ""; return; }
      e.target.classList.add("nomatch");
      e.target.setAttribute("aria-invalid", "true");
      setTimeout(() => { e.target.classList.remove("nomatch"); e.target.removeAttribute("aria-invalid"); }, 1400);
    });
    setH();
    box.querySelectorAll("a[data-id]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); $(a.dataset.id).scrollIntoView({ behavior: "smooth" }); }));
    box.querySelector(".brand").onclick = (e) => { e.preventDefault(); window.scrollTo({ top: 0, behavior: "smooth" }); };
    const spy = () => {
      const y = nav.offsetHeight + 90;
      let cur = null;
      items.forEach(([id]) => { if ($(id).getBoundingClientRect().top <= y) cur = id; });
      box.querySelectorAll("a[data-id]").forEach((a) => a.classList.toggle("on", a.dataset.id === cur));
      nav.classList.toggle("scrolled", window.scrollY > 40);
    };
    window.addEventListener("scroll", spy, { passive: true });
    spy();
  }

  // ------------------------------------------------------------------ B'''. task × model map
  // every scored task (rows) against the models (columns): one device = its whole ranking; all devices = the models
  // pretrained on several devices and, per task, the best model evaluated on that device only
  const BEST_FM = "Best other foundation model", BEST_TS = "Best task-specific model";
  const FLOORS = ["Dummy", "Chance"];
  function taskRanks(tid) {
    const s = (D.scores[state.adapt] || {})[tid] || {};
    const ms = Object.keys(s).filter((m) => famOK(m) && !FLOORS.includes(m)).sort((a, b) => s[b][0] - s[a][0]);
    return { s, n: ms.length, best: ms[0], order: Object.fromEntries(ms.map((m, i) => [m, i + 1])) };
  }
  const nDevs = (name) => { const r = lbRows().find((x) => x.name === name); return r ? Object.keys(r.device_global).length : 0; };
  function catOrder(d) { return (D.table && D.table.categories && D.table.categories[d]) || []; }
  function sortedTasks(devs) {
    return devs.flatMap((d) => tasksOf(d).slice().sort((a, b) => (catOrder(d).indexOf(a.category) - catOrder(d).indexOf(b.category)) ||
      prettyTask(a.task).localeCompare(prettyTask(b.task))));
  }
  // ------------------------------------------------------------------ B''''. head-to-head
  function signP(w, l) {  // two-sided exact sign test
    const n = w + l;
    if (!n) return 1;
    let p = 0, c = 1;
    for (let i = 0; i <= Math.min(w, l); i++) { if (i > 0) c = (c * (n - i + 1)) / i; p += c; }
    return Math.min(1, (2 * p) / 2 ** n);
  }
  const pFmt = (p) => (p < 0.001 ? "< 0.001" : fmt(p, 3));
  function renderH2H() {
    const devs = activeDevices();
    const cand = lbRows().filter((m) => famOK(m.name) && m.family !== "baseline" && devs.some((d) => m.device_global[d])).map((m) => m.name);
    if (cand.length < 2) { $("hh-take").textContent = "Pick at least two model families in the filter bar."; return; }
    const tasks = sortedTasks(devs);
    const common = (a, b) => tasks.filter((t) => score(t.id, a) && score(t.id, b));
    // default: the featured model (Universal Brain Model page), else the best model by mean rank over the selected devices
    const meanPct = (n) => { const r = lbRows().find((x) => x.name === n); const gs = devs.map((d) => r && r.device_global[d]).filter(Boolean); return gs.length ? mean(gs.map((g) => g.rank / g.n_models)) : 9; };
    const a = cand.includes(state.hhA) ? state.hhA : (FEATURED() && cand.includes(FEATURED()) ? FEATURED() : cand.slice().sort((x, y) => meanPct(x) - meanPct(y))[0]);
    let b = cand.includes(state.hhB) && state.hhB !== a ? state.hhB : null;
    if (!b) {  // default opponent: one device = its best other model; all devices = the best foundation model pretrained on several devices
      const others = lbRows().filter((m) => cand.includes(m.name) && m.name !== a);
      const pct = (m) => mean(devs.filter((d) => m.device_global[d]).map((d) => m.device_global[d].rank / m.device_global[d].n_models));
      const multi = others.filter((m) => m.family === "foundation" && devs.filter((d) => m.device_global[d]).length >= 2);
      b = (devs.length === 1 ? others.sort((x, y) => x.device_global[devs[0]].rank - y.device_global[devs[0]].rank)[0]
        : (multi.length ? multi : others).sort((x, y) => pct(x) - pct(y))[0]).name;
    }
    const sel = (id, v) => `<select id="${id}">${cand.slice().sort((x, y) => x.localeCompare(y)).map((m) => `<option${m === v ? " selected" : ""}>${esc(m)}</option>`).join("")}</select>`;
    $("hh-controls").innerHTML = `<label>Compare ${sel("hh-a", a)}</label><button class="seg" id="hh-swap" style="border-radius:8px" title="Swap">⇄</button><label>against ${sel("hh-b", b)}</label>` +
      `<span class="muted">One point per task both models ran; ties: within the combined seed noise.</span>`;
    $("hh-a").onchange = (e) => { state.hhA = e.target.value; renderH2H(); };
    $("hh-b").onchange = (e) => { state.hhB = e.target.value; renderH2H(); };
    $("hh-swap").onclick = () => { state.hhA = b; state.hhB = a; renderH2H(); };
    const ts = common(a, b), per = {}, diffs = [];
    ts.forEach((t) => {
      const x = score(t.id, a), y = score(t.id, b), dlt = 100 * (x[0] - y[0]), noise = 100 * Math.hypot(x[1], y[1]);
      const k = per[t.device] || (per[t.device] = { w: 0, t: 0, l: 0 });
      if (Math.abs(dlt) <= noise) k.t++; else if (dlt > 0) k.w++; else k.l++;
      diffs.push({ t, dlt });
    });
    const traces = devs.filter((d) => per[d]).map((d) => {
      const pts = ts.filter((t) => t.device === d);
      return { type: "scatter", mode: "markers", name: DEVLBL[d], x: pts.map((t) => 100 * score(t.id, a)[0]), y: pts.map((t) => 100 * score(t.id, b)[0]),
        marker: { size: 14, color: DEVCOL[d], symbol: SYMBOL[d], opacity: 0.85, line: { color: T.bg, width: 1.2 } },
        customdata: pts.map((t) => t.id),
        hovertemplate: pts.map((t) => { const x = score(t.id, a)[0], y = score(t.id, b)[0];
          return `<b>${esc(prettyTask(t.task))}</b>, ${DEVLBL[d]}<br>${esc(t.dataset)}<br>${esc(a)} ${fmt(100 * x, 1)}, ${esc(b)} ${fmt(100 * y, 1)}<br>difference ${100 * (x - y) >= 0 ? "+" : ""}${fmt(100 * (x - y), 1)}<extra></extra>`; }) };
    });
    const vals = traces.flatMap((tr) => tr.x.concat(tr.y)), lo = Math.min(0, Math.floor(Math.min(...vals) / 10) * 10);
    plot($("hh-plot"), traces, { height: 470, margin: { l: 60, r: 16, t: 10, b: 90 },
      xaxis: { title: { text: `${a} (task score)` }, range: [lo, 100] }, yaxis: { title: { text: `${b} (task score)` }, range: [lo, 100] },
      shapes: [{ type: "line", x0: lo, y0: lo, x1: 100, y1: 100, line: { color: T.muted, width: 1, dash: "dot" } }],
      annotations: [{ x: lo + 3, y: 97, text: `${esc(b)} ahead ↑`, showarrow: false, xanchor: "left", font: { color: T.muted, size: 11 } },
        { x: 97, y: lo + 3, text: `${esc(a)} ahead →`, showarrow: false, xanchor: "right", font: { color: T.muted, size: 11 } }] });
    const hp = $("hh-plot");
    if (hp.removeAllListeners) hp.removeAllListeners("plotly_click");
    hp.on && hp.on("plotly_click", (ev) => { const u = ev.points && ev.points[0] && ev.points[0].customdata; if (u) openTask(u); });
    const tot = Object.values(per).reduce((s, k) => ({ w: s.w + k.w, t: s.t + k.t, l: s.l + k.l }), { w: 0, t: 0, l: 0 });
    const p = signP(tot.w, tot.l);
    const row = (lab, k, col) => `<tr><td style="color:${col};font-weight:600">${lab}</td><td class="num">${k.w}</td><td class="num">${k.t}</td><td class="num">${k.l}</td><td class="num">${pFmt(signP(k.w, k.l))}</td></tr>`;
    diffs.sort((x, y) => y.dlt - x.dlt);
    const li = (r) => `<li><span style="color:${devInk(r.t.device)}">${DEVLBL[r.t.device]}</span> ${esc(prettyTask(r.t.task))} <b>${r.dlt >= 0 ? "+" : ""}${fmt(r.dlt, 1)}</b></li>`;
    $("hh-side").innerHTML = `<table class="hh-table"><thead><tr><th>Device</th><th>${esc(a)} ahead</th><th>within noise</th><th>${esc(b)} ahead</th><th>sign test p</th></tr></thead><tbody>` +
      devs.filter((d) => per[d]).map((d) => row(DEVLBL[d], per[d], devInk(d))).join("") + row("All", tot, "var(--fg)") + `</tbody></table>` +
      `<div class="hh-lists"><div><div class="hh-h">Largest leads of ${esc(a)}</div><ol>${diffs.slice(0, 5).filter((r) => r.dlt > 0).map(li).join("")}</ol></div>` +
      `<div><div class="hh-h">Largest leads of ${esc(b)}</div><ol>${diffs.slice(-5).reverse().filter((r) => r.dlt < 0).map(li).join("")}</ol></div></div>`;
    $("hh-take").innerHTML = `${nameHtml(a)} against ${nameHtml(b)} on the <b>${ts.length}</b> tasks both ran: ahead on <b>${tot.w}</b>, behind on <b>${tot.l}</b>, ` +
      `within seed noise on ${tot.t} (sign test p ${p < 0.001 ? "< 0.001" : `= ${fmt(p, 3)}`}).`;
  }

  // ------------------------------------------------------------------ K. Universal Brain Model (the paper's scaling and ablation runs, examples)
  const FEAT_COMP = [["pretraining_vs_scratch", "Pretraining", "the same architecture trained from scratch"], ["stimulus_vs_none", "Stimulus targets", "pretrained without the stimulus targets"],
    ["finetuned_vs_frozen", "Fine-tuning", "the frozen encoder with the attentive probe"], ["multidevice_vs_single", "One model for all devices", "one model pretrained per device"]];
  const FEAT_ABOUT = {
    size: "The paper's scaling runs (Fig. scaling + ablations): Universal Brain Model at five sizes, xtiny to large, pretrained with the same recipe and data, fine-tuned (AP-FT) on each device's NeuralBench tasks and scored with NeuralBench's score on the tasks every size ran (so values differ slightly from the leaderboard's).",
    ablations: "The paper's ablation runs: the Base model against the same model without one ingredient, on the tasks both ran. Bars: the ingredient's gain in NeuralBench points; whiskers: 95% bootstrap interval over tasks of the paired difference.",
    examples: "From the paper (Fig. concrete examples): for one dataset per device, a seen image, Universal Brain Model's reconstruction and the best baseline's. Click to enlarge.",
    maps: "From the paper (Fig. interpretability): ridge regressions on Universal Brain Model's frozen tokens and on the raw recordings, per sensor or area (space), per time patch (time) and on every unit and time. Click to enlarge.",
  };
  function lightbox(src) {
    const ov = document.createElement("div");
    ov.className = "lightbox";
    ov.innerHTML = `<img src="${src}" alt="">`;
    ov.onclick = () => ov.remove();
    overlayRoot().appendChild(ov);
  }
  function renderFeat() {
    const sec = $("feat-sec"), S = D.featured && D.featured.scaling;
    if (!sec) return;
    if (!S) { sec.hidden = true; return; }
    sec.hidden = false;
    const view = state.featView || "size";
    $("feat-tabs").querySelectorAll(".tab").forEach((b) => { b.classList.toggle("on", b.dataset.tab === view); b.onclick = () => { state.featView = b.dataset.tab; renderFeat(); }; });
    $("feat-about").textContent = FEAT_ABOUT[view];
    const body = $("feat-body");
    body.innerHTML = "";
    const devs = DEVIDS.filter((d) => S.devices[d]);
    const gain = (k, d) => { const a = (S.devices[d].ablations || {})[k]; return a && a.delta !== null && a.delta !== undefined ? { g: -a.delta, lo: -a.hi, hi: -a.lo, a } : null; };
    const meanGain = (k) => mean(devs.map((d) => gain(k, d)).filter(Boolean).map((x) => x.g));
    if (view === "size") {
      const div = document.createElement("div");
      body.appendChild(div);
      const traces = devs.filter((d) => S.devices[d].sizes).map((d) => {
        const ps = S.devices[d].sizes;
        return { type: "scatter", mode: "lines+markers", name: DEVLBL[d], x: ps.map((p) => p.params), y: ps.map((p) => p.score),
          line: { color: DEVCOL[d], width: 2.4 }, marker: { size: 8, color: DEVCOL[d], symbol: SYMBOL[d] },
          hovertemplate: ps.map((p) => `<b>${DEVLBL[d]}</b>, ${p.size} (${(p.params / 1e6).toFixed(1)}M parameters)<br>score ${fmt(p.score, 1)} ± ${fmt(p.sd, 1)} over seeds<br>on the ${S.devices[d].sizes_n_tasks} tasks every size ran<extra></extra>`) };
      });
      const sizes = (Object.values(S.devices).find((x) => x.sizes) || {}).sizes || [];
      plot(div, traces, { height: 430, margin: { l: 60, r: 16, t: 10, b: 90 },
        xaxis: { type: "log", title: { text: "Encoder parameters" }, tickvals: sizes.map((p) => p.params), ticktext: sizes.map((p) => `${p.size}<br>${(p.params / 1e6).toFixed(p.params < 1e7 ? 1 : 0)}M`) },
        yaxis: { title: { text: "NeuralBench score (AP-FT)" } } });
      $("feat-take").innerHTML = "From xtiny to large, Universal Brain Model's score rises on every device: " + devs.filter((d) => S.devices[d].sizes).map((d) => {
        const ps = S.devices[d].sizes; return `<b style="color:${devInk(d)}">${DEVLBL[d]}</b> +${fmt(ps[ps.length - 1].score - ps[0].score, 1)}`; }).join(", ") + " points.";
    } else if (view === "ablations") {
      const grid = document.createElement("div");
      grid.className = "grid2";
      body.appendChild(grid);
      FEAT_COMP.forEach(([k, title, against]) => {
        const wrap = document.createElement("div");
        wrap.className = "panel";
        wrap.innerHTML = `<div class="panel-title" style="border-color:${T.fg}">${title} <span class="muted" style="font-weight:400">vs ${against}</span></div>`;
        const div = document.createElement("div");
        wrap.appendChild(div);
        grid.appendChild(wrap);
        const ds = devs.filter((d) => gain(k, d));
        const xl = ds.map((d) => `${DEVLBL[d]}<br><b>${gain(k, d).g >= 0 ? "+" : ""}${fmt(gain(k, d).g, 1)}</b>`);
        plot(div, [{ type: "bar", x: xl, y: ds.map((d) => gain(k, d).g), marker: { color: ds.map((d) => DEVCOL[d]) },
          error_y: { type: "data", symmetric: false, array: ds.map((d) => gain(k, d).hi - gain(k, d).g), arrayminus: ds.map((d) => gain(k, d).g - gain(k, d).lo), color: T.muted, thickness: 1.4, width: 5 },
          hovertemplate: ds.map((d) => { const x = gain(k, d); return `<b>${DEVLBL[d]}</b><br>${title}: ${fmt(x.a.base, 1)} vs ${fmt(x.a.variant, 1)} on ${x.a.n_tasks} tasks<br>gain ${fmt(x.g, 1)} [${fmt(x.lo, 1)}, ${fmt(x.hi, 1)}]<extra></extra>`; }) }],
        { height: 270, margin: { l: 50, r: 10, t: 16, b: 48 }, showlegend: false, yaxis: { title: { text: "gain (points)" }, zeroline: true }, xaxis: { type: "category" } });
      });
      $("feat-take").innerHTML = `Mean over the devices: pretraining adds <b>+${fmt(meanGain("pretraining_vs_scratch"), 1)}</b> points over the same architecture from scratch, ` +
        `the stimulus targets <b>+${fmt(meanGain("stimulus_vs_none"), 1)}</b>, fine-tuning <b>+${fmt(meanGain("finetuned_vs_frozen"), 1)}</b> over the frozen encoder; ` +
        `one model for all devices does as well as one model per device (<b>${meanGain("multidevice_vs_single") >= 0 ? "+" : ""}${fmt(meanGain("multidevice_vs_single"), 1)}</b>).`;
    } else {
      const src = mediaSrc(view === "examples" ? "featured_reconstructions.jpg" : "featured_maps.jpg");
      body.innerHTML = `<figure class="feat-fig"><img src="${src}" alt="${view === "examples" ? "Image reconstructions" : "Decoding over space and time"}"></figure>`;
      body.querySelector("img").onclick = () => lightbox(src);
      $("feat-take").innerHTML = view === "examples" ? "Universal Brain Model reconstructs the images participants saw from EEG, MEG, iEEG and fMRI recordings (seen image, Universal Brain Model, best baseline)."
        : "Its frozen tokens carry task information where and when expected: e.g. motor execution over motor cortex, image retrieval over visual areas, above the raw recordings.";
    }
  }

  // ------------------------------------------------------------------ ARIA state of tabs and segmented buttons
  let ariaQueued = false;
  function syncAria() {
    ariaQueued = false;
    document.querySelectorAll(".tabs").forEach((t) => t.setAttribute("role", "tablist"));
    document.querySelectorAll(".tabs .tab").forEach((b) => { b.setAttribute("role", "tab"); b.setAttribute("aria-selected", b.classList.contains("on") ? "true" : "false"); });
    document.querySelectorAll("#filterbar .seg, #filterbar .chip, .iv-opt").forEach((b) => b.setAttribute("aria-pressed", b.classList.contains("on") ? "true" : "false"));
  }
  function watchAria() {
    const q = () => { if (!ariaQueued) { ariaQueued = true; requestAnimationFrame(syncAria); } };
    new MutationObserver(q).observe(pageMain(), { subtree: true, childList: true, attributes: true, attributeFilter: ["class"] });
    q();
  }

  // ------------------------------------------------------------------ orchestration
  const runStep = (f) => { try { f(); } catch (e) { console.error(f.name, e); } };
  const STEPS = () => [renderFilterBar, renderLeaderboard, renderFeat, renderAdaptation, renderCapability, renderScaling, renderProtocol];
  let renderGen = 0;
  function renderAll() { renderGen++; STEPS().forEach(runStep); }
  function renderAllDeferred(extra) {
    const gen = ++renderGen, steps = STEPS(), keep = new Set(extra || []);
    steps.slice(0, 2).forEach(runStep);
    const queue = steps.slice(2).concat(extra || []);
    const idle = window.requestIdleCallback || ((cb) => setTimeout(cb, 30));
    const next = () => {
      if (gen !== renderGen) for (let i = queue.length - 1; i >= 0; i--) if (!keep.has(queue[i])) queue.splice(i, 1);  // a full render ran meanwhile
      if (!queue.length) return;
      runStep(queue.shift());
      idle(next, { timeout: 500 });
    };
    idle(next, { timeout: 500 });
  }
  function update() { writeHash(); renderAll(); }

  function init(data) {
    D = data;
    DEVIDS = D.meta.devices.map((d) => d.id);
    DEVLBL = Object.fromEntries(D.meta.devices.map((d) => [d.id, d.label]));
    FAMILY = {};
    Object.values(D.leaderboards).forEach((rows) => rows.forEach((r) => (FAMILY[r.name] = r.family)));
    MODELCOL = {};
    D.leaderboards[D.meta.default_adaptation].filter((r) => r.family !== "baseline").forEach((r, i) => (MODELCOL[r.name] = MODELPAL[i % MODELPAL.length]));
    Object.keys(FAMILY).forEach((m) => { if (!MODELCOL[m]) MODELCOL[m] = "#999999"; });
    const cats = [...new Set(D.tasks.map((t) => t.category))].sort();
    CATCOL = Object.fromEntries(cats.map((c, i) => [c, CATPAL[i % CATPAL.length]]));
    state = readHash();
    initTheme();
    $("stamp").textContent = D.meta.results_date ? `Results of ${D.meta.results_date}, ${D.meta.suite} suite.` : "";
    $("lb-top").onchange = (e) => { state.lbTop = e.target.value === "10" ? undefined : e.target.value; renderLeaderboard(); };
    if ($("lb-sem")) $("lb-sem").onchange = (e) => { state.lbNoSem = !e.target.checked || undefined; scheduleHash(); renderLeaderboard(); };
    $("g-x").onchange = (e) => { state.gX = e.target.value === "pretrain_n_hours" ? undefined : e.target.value; renderScaling(); };
    // a pasted view link: the whole state (a plain anchor only scrolls)
    window.addEventListener("hashchange", () => { if (!isViewHash()) return; state = readHash(); [renderResultsTable, renderExplore].forEach((f) => { try { f(); } catch (e) { console.error(f.name, e); } }); renderAll(); });
    document.addEventListener("click", trackView, true);
    // the download menu closes on a click outside it, an item click or Esc
    document.addEventListener("click", (e) => { const m = $("dl-menu"); if (m && m.open && (!m.contains(e.target) || e.target.closest("[data-dl]"))) m.open = false; });
    document.addEventListener("keydown", (e) => { const m = $("dl-menu"); if (e.key === "Escape" && m) m.open = false; });
    document.addEventListener("change", trackView, true);
    try { renderHeroStatic(); renderSunburst(); } catch (e) { console.error("renderHero", e); }
    [initFigParams, initGlance, renderResultsTable, renderUse].forEach(runStep);
    // a view link scrolls to the section it was made in, once the plots have their height
    if (state.at && $(state.at)) setTimeout(() => { try { $(state.at).scrollIntoView(); } catch (e) {} }, 400);
    if (state.sbSize && [...$("sb-size").options].some((o) => o.value === state.sbSize)) $("sb-size").value = state.sbSize;
    $("sb-size").onchange = () => { state.sbSize = $("sb-size").value === "tasks" ? undefined : $("sb-size").value; try { renderSunburst(); } catch (e) { console.error("renderSunburst", e); } };
    try { initShare(); } catch (e) { console.error("initShare", e); }
    renderAllDeferred([renderExplore]);
    try { initNav(); } catch (e) { console.error("initNav", e); }
    try { watchAria(); } catch (e) { console.error("watchAria", e); }
    $("sb-info").addEventListener("click", (e) => { const b = e.target.closest("[data-task]"); if (b) openTask(b.dataset.task); });
    if (state.task) openTask(state.task);
  }

  window.NBLanding = { init };
  document.addEventListener("DOMContentLoaded", () => {
    if (window.NB_LANDING_DATA) init(window.NB_LANDING_DATA);
    else fetch("nb-landing-data.json").then((r) => r.json()).then(init);
  });
})();
