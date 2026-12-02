// "Export" button in the report header: rebuild the page as one self-contained
// HTML file and hand it to the browser as a download.
//
// The live report depends on its colocated `.cache` tree. Its interactive
// figures and behaviour use ES modules in `_static/` plus CDN libraries. The
// export trades all of that for the static SVG twin every figure already has
// cached: each `.figure-toolbar` carries the twin's URL in the `data-src` its
// download button uses, and a participant dropdown's `figureSwitch` config
// enumerates the rest, so no figure has to be re-rendered.
//
// The export replaces source CSS and scripts with package assets and a
// verified copy of Alpine fetched at export time. Cached figures are resources,
// not code sources. The Events browser and its runtime dependencies are omitted.
//
// `neuralreport.single_file` performs the same transform server-side for
// `neuralreport export --single-file`; the two are kept in step by
// `tests/test_single_file.py`, which asserts the same invariants over both.

import { figureAssetUrl, onReady } from "./dom_utils.js";
import { fetchExportAlpine } from "./export_alpine.js";
import { messages } from "./export_messages.js";

// Figures with no cached SVG twin (no toolbar) cannot survive a script-free
// page, so they are replaced by this note rather than silently vanishing.
const NO_TWIN_NOTE = messages.no_twin;
const EVENTS_NOTE = messages.events;

// Static SVG vocabulary used by matplotlib and Plotly. This is deliberately
// an allowlist: after XML parsing the figure is inserted into HTML, where SVG
// integration points can reinterpret an unknown child as active HTML.
const SVG_ALLOWED_TAGS = new Set([
  "a",
  "circle",
  "clippath",
  "defs",
  "desc",
  "ellipse",
  "feblend",
  "fecolormatrix",
  "fecomponenttransfer",
  "fecomposite",
  "feconvolvematrix",
  "fediffuselighting",
  "fedisplacementmap",
  "fedistantlight",
  "fedropshadow",
  "feflood",
  "fefunca",
  "fefuncb",
  "fefuncg",
  "fefuncr",
  "fegaussianblur",
  "feimage",
  "femerge",
  "femergenode",
  "femorphology",
  "feoffset",
  "fepointlight",
  "fespecularlighting",
  "fespotlight",
  "fetile",
  "feturbulence",
  "filter",
  "g",
  "image",
  "line",
  "lineargradient",
  "marker",
  "mask",
  "path",
  "pattern",
  "polygon",
  "polyline",
  "radialgradient",
  "rect",
  "stop",
  "svg",
  "switch",
  "symbol",
  "text",
  "textpath",
  "title",
  "tspan",
  "use",
  "view",
]);
const SVG_NS = "http://www.w3.org/2000/svg";
const SVG_REF_ATTRS = ["href", "src"];
const SVG_FETCH_ATTRS = ["base", "data", "ping", "poster", "srcset"];
const CSS_COMMENT = /\/\*[\s\S]*?\*\//g;
const CSS_LINE_ESCAPE = /\\(?:\r\n|[\n\r\f])/g;
const CSS_ESCAPE = /\\([0-9a-f]{1,6}[ \t\r\n\f]?|[^\n\r\f])/gi;
const CSS_IMPORT = /@import\b/i;
const CSS_EXTERNAL_URL = /url\((?!\s*['"]?#[^\s)'"]+['"]?\s*\))/i;
const CSS_RESOURCE_FUNCTION = /\b(?:image-set|image|src)\s*\(/i;

const canonicalCss = (text) =>
  text
    .replace(CSS_COMMENT, "")
    .replace(CSS_LINE_ESCAPE, "")
    .replace(CSS_ESCAPE, (_match, value) => {
      const digits = value.replace(/[ \t\r\n\f]+$/, "");
      if (/^[0-9a-f]+$/i.test(digits)) {
        const codepoint = Number.parseInt(digits, 16);
        const invalid =
          !codepoint ||
          codepoint > 0x10ffff ||
          (codepoint >= 0xd800 && codepoint <= 0xdfff) ||
          (codepoint < 0x20 && ![0x09, 0x0a, 0x0d].includes(codepoint)) ||
          codepoint === 0xfffe ||
          codepoint === 0xffff;
        return invalid ? "\ufffd" : String.fromCodePoint(codepoint);
      }
      return value;
    });

const stripCssFetches = (text) => {
  const canonical = canonicalCss(text);
  // Inspection only: preserve accepted presentation attributes byte-for-byte.
  return CSS_RESOURCE_FUNCTION.test(canonical) || CSS_IMPORT.test(canonical) ||
    CSS_EXTERNAL_URL.test(canonical) ? "none" : text;
};

const isInlineRef = (tag, value) => {
  const v = value.trim();
  return v.startsWith("#") || (["image", "feimage"].includes(tag) &&
    /^data:image\/(?:png|jpeg|gif|webp|avif);base64,/i.test(v));
};

// Strip everything active or off-origin from a parsed SVG, in place.
//
// Matplotlib writes none of this, so nothing here fires in practice. It is
// enforcement, not repair: the export promises a file that runs no scripts and
// touches no network, and SVG lives in its own namespace, so the document-level
// script and stylesheet cleanup later on steps straight past it.
function sanitizeSvg(root) {
  const walk = (el) => {
    const tag = (el.localName || "").toLowerCase();
    // SVG title/desc are HTML integration points. Preserve their accessible
    // text, but no child markup that the final HTML parser could reinterpret.
    if ((tag === "title" || tag === "desc") && el.children.length) {
      el.replaceChildren(el.ownerDocument.createTextNode(el.textContent || ""));
    }
    for (const attr of Array.from(el.attributes || [])) {
      const local = (attr.localName || attr.name).toLowerCase();
      // Alpine starts after the figures are inlined. Its x-* directives are
      // executable even though the same SVG was inert behind <img>.
      if (local.startsWith("on") || local.startsWith("x-") || attr.name.startsWith("@") || attr.name.startsWith(":")) {
        el.removeAttributeNode(attr);
      } else if (SVG_REF_ATTRS.includes(local) && !isInlineRef(tag, attr.value)) {
        el.removeAttributeNode(attr);
      } else if (SVG_FETCH_ATTRS.includes(local)) {
        el.removeAttributeNode(attr);
      } else {
        // Every presentation attribute -- `fill`, `filter`, `mask`,
        // `clip-path`, `marker-*`, `cursor` -- also takes a `url(...)`, so what
        // decides this is the shape of the value, not the attribute's name.
        attr.value = stripCssFetches(attr.value);
      }
    }
    for (const child of Array.from(el.children)) {
      if (!SVG_ALLOWED_TAGS.has((child.localName || "").toLowerCase()) ||
          (child.namespaceURI !== null && child.namespaceURI !== SVG_NS)) {
        child.remove();
      } else {
        walk(child);
      }
    }
  };
  walk(root);
}

// Parse fetched SVG text into a node belonging to `doc`. Returns null on
// anything unparsable or on a root that is not an `<svg>`, so one bad figure
// degrades to a note instead of aborting the whole export.
function svgNode(doc, text) {
  const parsed = new DOMParser().parseFromString(text, "image/svg+xml");
  const root = parsed.documentElement;
  if (!root || root.getElementsByTagName("parsererror").length) return null;
  if (root.nodeName.toLowerCase() === "parsererror") return null;
  // `sanitizeSvg` reaches every element but the root, which has no parent to
  // be removed from, so a figure rooted at `<iframe srcdoc=...>` would pass
  // through whole and come back active once the export is parsed as HTML.
  if (
    (root.localName || "").toLowerCase() !== "svg" ||
    (root.namespaceURI !== null && root.namespaceURI !== SVG_NS)
  ) {
    return null;
  }
  sanitizeSvg(root);
  // Matplotlib's only SVG stylesheet supplies these inherited defaults. A
  // <style> in inline SVG participates in the entire page's cascade, so the
  // allowlist drops it and the defaults live safely on this root instead.
  if (!root.hasAttribute("stroke-linejoin")) {
    root.setAttribute("stroke-linejoin", "round");
  }
  if (!root.hasAttribute("stroke-linecap")) {
    root.setAttribute("stroke-linecap", "butt");
  }
  const node = doc.importNode(root, true);
  // Drop the intrinsic size so the figure scales to the content column; the
  // viewBox keeps the aspect ratio.
  node.removeAttribute("width");
  node.removeAttribute("height");
  node.classList.add("exported-figure");
  return node;
}

function noteNode(doc, text) {
  const p = doc.createElement("p");
  p.className = "export-note";
  p.textContent = text;
  return p;
}

// Whether a `figureSwitch` config drives this toolbar's buttons. The dropdown
// repoints one toolbar by element id, recorded as `dlBtn` / `copyBtn`; a config
// naming neither drives no toolbar.
function controlsToolbar(cfg, toolbar) {
  const wanted = new Set([cfg.dlBtn, cfg.copyBtn].filter(Boolean));
  if (!wanted.size) return false;
  if (wanted.has(toolbar.id)) return true;
  return Array.from(toolbar.querySelectorAll("[id]")).some((el) =>
    wanted.has(el.id),
  );
}

// The `figureSwitch` config drives the participant dropdown, so it is the only
// place the full panel list and their URLs are written down.
//
// A section can hold more than one toolbar against a single dropdown: the
// encoding comparison pairs a *fixed* grand average with a selectable
// participant. Matching by section alone would hand the grand-average toolbar
// the participant panel list, replacing the group figure with a copy of every
// participant, so the dropdown is matched to the one toolbar it drives.
function switchConfigFor(section, toolbar) {
  if (!section) return null;
  for (const sel of Array.from(
    section.querySelectorAll("select.figure-switch[x-data]"),
  )) {
    const raw = sel.getAttribute("x-data") || "";
    const open = raw.indexOf("(");
    const close = raw.lastIndexOf(")");
    if (open < 0 || close <= open) continue;
    let cfg;
    try {
      cfg = JSON.parse(raw.slice(open + 1, close));
    } catch (err) {
      console.warn("Export: unreadable figureSwitch config", err);
      continue;
    }
    if (!controlsToolbar(cfg, toolbar)) continue;
    const values = Array.from(sel.options || []).map((o) => o.value);
    if (values.length) return { cfg, values, selected: sel.value };
  }
  return null;
}

// Every panel of one figure, as [{ label, url }]. A figure without a dropdown
// has exactly one panel: the twin its toolbar already points at.
function panelsFor(toolbar, section) {
  const sw = switchConfigFor(section, toolbar);
  if (sw) {
    const ext = sw.cfg.toolbarExt || ".svg";
    return sw.values.map((v) => ({
      label: v,
      url: figureAssetUrl(sw.cfg.base, `${v}${ext}`),
      selected: v === sw.selected,
    })).filter((panel) => panel.url !== null);
  }
  const btn = toolbar.querySelector("[data-src]");
  const url = btn && btn.getAttribute("data-src");
  return url ? [{ label: "", url, selected: true }] : [];
}

// Wrap a multi-panel figure so all participants ship in the file while only the
// selected one is expanded. <details> is native, so this survives with no JS.
function panelDetails(doc, label, svg, open) {
  const details = doc.createElement("details");
  details.className = "exported-panel";
  if (open) details.setAttribute("open", "");
  const summary = doc.createElement("summary");
  summary.textContent = label;
  details.appendChild(summary);
  details.appendChild(svg);
  return details;
}

// Replace one figure (the toolbar's next sibling) with its inline SVG panels,
// then drop the toolbar, whose download/copy buttons point at files the
// exported document no longer sits next to.
async function inlineFigure(doc, toolbar, servedRoot) {
  const target = toolbar.nextElementSibling;
  if (!target) return;
  const section = toolbar.closest("section");
  const panels = panelsFor(toolbar, section);
  const nodes = [];
  for (const panel of panels) {
    let svg = null;
    try {
      svg = svgNode(doc, await fetchTextInside(panel.url, servedRoot));
    } catch (err) {
      console.warn("Export: could not inline figure", panel.url, err);
    }
    if (!svg) {
      nodes.push(noteNode(doc, NO_TWIN_NOTE));
    } else if (panels.length > 1) {
      nodes.push(panelDetails(doc, panel.label, svg, panel.selected));
    } else {
      nodes.push(svg);
    }
  }
  if (!nodes.length) return;
  target.replaceWith(...nodes);
  toolbar.remove();
}

// Replace every participant dropdown and its label with a static title. With
// every figure inlined or replaced by a note the dropdown selects nothing, and
// its caption is a *sibling* <label for=...> rather than an ancestor -- so
// removing only the <select> would strand a bare "Select:" above the figure.
// The row stays, titled like the fixed "Grand Average" panel beside it:
// dropping it would raise the participant figure by the row's height.
//
// Swept over the whole document at the end rather than per figure: a dropdown
// is the panel list for every toolbar it drives, so it has to outlive the
// inlining pass, and the fMRI brain comparison has no toolbar at all (it
// switches <iframe> panels) yet still carries a dropdown to clear.
function switchTitle(select) {
  const options = select.querySelectorAll("option");
  return options.length === 1 ? options[0].textContent.trim() : messages.participants;
}

function removeSwitchControls(root) {
  for (const select of Array.from(
    root.querySelectorAll("select.figure-switch, select[x-data]"),
  )) {
    const title = switchTitle(select);
    const wrapper = select.closest("label");
    const doomed = wrapper || select;
    const parent = doomed.parentElement;
    if (select.id) {
      for (const label of Array.from(root.querySelectorAll("label[for]"))) {
        if (label.getAttribute("for") === select.id) label.remove();
      }
    }
    doomed.remove();
    if (parent && !parent.children.length && !parent.textContent.trim()) {
      parent.textContent = title;
      parent.style.justifyContent = "center";
      parent.style.fontWeight = "600";
    }
  }
  // The component is not always on the dropdown: the fMRI brain comparison
  // puts it on the wrapping <div> so the select and both iframes share one
  // Alpine scope. Removing the select therefore leaves the config behind --
  // and its `base` is a `.cache` URL carrying the exca uid, which this file
  // promises not to ship. Alpine is still inlined for the theme toggle, so it
  // would also initialise a component with nothing left to switch.
  for (const el of Array.from(root.querySelectorAll("[x-data]"))) {
    if ((el.getAttribute("x-data") || "").includes("figureSwitch")) {
      el.removeAttribute("x-data");
    }
  }
}

// `importNode` copies attributes, not state. `figureSwitch` switches
// participant by assigning `select.value`, which never touches an option's
// `selected` attribute, so the clone reports whichever option the markup
// nominated and the export expands a panel the reader did not choose. Carry
// the selection over as both the property `switchConfigFor` reads and the
// attribute that would be serialised.
function copyLiveSelections(doc) {
  const live = document.querySelectorAll("select");
  const cloned = doc.querySelectorAll("select");
  if (live.length !== cloned.length) return;
  for (let i = 0; i < live.length; i++) {
    const chosen = live[i].selectedIndex;
    cloned[i].selectedIndex = chosen;
    Array.from(cloned[i].options).forEach((option, j) => {
      option.toggleAttribute("selected", j === chosen);
    });
  }
}

function canonicalResourceUrl(url) {
  // Follow every encoding layer before resolving dot segments. Servers differ
  // in how many layers they decode, so `%252e%252e` must be treated like `..`.
  // A malformed escape rejects the path: lenient servers may leave it alone
  // while still decoding a traversal sequence elsewhere in the same URL.
  let path = url.pathname;
  const seen = new Set();
  while (!seen.has(path)) {
    seen.add(path);
    let decoded;
    try {
      decoded = decodeURIComponent(path);
    } catch (_err) {
      return null;
    }
    if (decoded === path) break;
    path = decoded;
  }
  // Backslashes are path separators on some servers even though URL parsing
  // leaves them encoded or literal.
  return new URL(path.replace(/\\/g, "/"), url);
}

async function fetchResourceInside(rawUrl, servedRoot) {
  const target = new URL(rawUrl, location.href);
  const canonicalTarget = canonicalResourceUrl(target);
  const canonicalRoot = canonicalResourceUrl(servedRoot);
  if (!canonicalTarget || !canonicalRoot) {
    throw new Error(`resource has an invalid encoded path: ${rawUrl}`);
  }
  const rootPath = canonicalRoot.pathname.endsWith("/")
    ? canonicalRoot.pathname
    : `${canonicalRoot.pathname}/`;
  if (
    /^[a-z][a-z0-9+.-]*:/i.test(String(rawUrl).replace(/[\x00-\x1f\x7f]/g, "").trim()) ||
    canonicalTarget.origin !== canonicalRoot.origin ||
    target.username ||
    target.password ||
    !canonicalTarget.pathname.startsWith(rootPath)
  ) {
    throw new Error(`resource lies outside the served root: ${rawUrl}`);
  }
  const res = await fetch(target.href, { redirect: "error" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${rawUrl}`);
  return res;
}

async function fetchTextInside(rawUrl, servedRoot) {
  return (await fetchResourceInside(rawUrl, servedRoot)).text();
}

const IMAGE_MIMES = {
  avif: "image/avif", gif: "image/gif", ico: "image/x-icon",
  jpeg: "image/jpeg", jpg: "image/jpeg", png: "image/png",
  svg: "image/svg+xml", webp: "image/webp",
};

function blobDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function inlineImageUrl(doc, raw, servedRoot) {
  raw = String(raw || "").replace(/[\x00-\x1f\x7f]/g, "").trim();
  const inline = raw.match(/^data:(image\/(?:png|jpeg|gif|webp|avif|svg\+xml|x-icon|vnd\.microsoft\.icon))([;,])/i);
  if (inline) {
    if (inline[1].toLowerCase() !== "image/svg+xml") return raw;
    const comma = raw.indexOf(",");
    const encoded = raw.slice(comma + 1);
    const text = /;base64/i.test(raw.slice(0, comma))
      ? new TextDecoder().decode(Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0)))
      : decodeURIComponent(encoded);
    const svg = svgNode(doc, text);
    if (!svg) return null;
    return blobDataUrl(new Blob([new XMLSerializer().serializeToString(svg)], { type: "image/svg+xml" }));
  }
  // A URI scheme, network-path reference or encoded equivalent is not a local
  // resource, even when its host happens to match the served collection.
  let probe = raw;
  for (let i = 0; i < 8; i++) {
    if (/^[a-z][a-z0-9+.-]*:/i.test(probe) || probe.replace(/\\/g, "/").startsWith("//")) return null;
    const decoded = decodeURIComponent(probe);
    if (decoded === probe) break;
    probe = decoded;
  }
  const extension = new URL(raw, location.href).pathname.split(".").pop().toLowerCase();
  const mime = IMAGE_MIMES[extension];
  if (!mime) return null;
  const res = await fetchResourceInside(raw, servedRoot);
  if (mime === "image/svg+xml") {
    const svg = svgNode(doc, await res.text());
    if (!svg) return null;
    return blobDataUrl(new Blob([new XMLSerializer().serializeToString(svg)], { type: mime }));
  }
  return blobDataUrl(new Blob([await res.arrayBuffer()], { type: mime }));
}

function navigationUrl(raw) {
  const value = String(raw || "").replace(/[\x00-\x1f\x7f]/g, "").trim();
  let probe = value;
  for (let i = 0; i < 8; i++) {
    const scheme = probe.match(/^([a-z][a-z0-9+.-]*):/i);
    if (scheme && !["http", "https"].includes(scheme[1].toLowerCase())) return null;
    const decoded = decodeURIComponent(probe);
    if (decoded === probe) return value;
    probe = decoded;
  }
  return null;
}

const styleProperties = new Set(exportAssets.styleProperties);
const styleValue = new RegExp(`^(?:${exportAssets.styleValuePattern})$`);

function reportInlineStyle(text) {
  const declarations = [];
  for (const declaration of text.split(";")) {
    const colon = declaration.indexOf(":");
    if (colon < 0) continue;
    const name = declaration.slice(0, colon).trim().toLowerCase();
    const value = declaration.slice(colon + 1).trim();
    if (styleProperties.has(name) && styleValue.test(value)) declarations.push(`${name}:${value}`);
  }
  return declarations.join("; ");
}

async function cleanOfflineResources(doc, servedRoot) {
  doc.querySelectorAll("svg").forEach(sanitizeSvg);
  for (const el of Array.from(doc.querySelectorAll("*"))) {
    const tag = el.localName.toLowerCase();
    if (["audio", "video", "source", "track", "object", "embed", "applet", "base", "iframe", "script", "style", "template", "frame", "frameset"].includes(tag)) {
      if (["audio", "video", "object", "embed"].includes(tag)) el.replaceWith(noteNode(doc, messages.media));
      else el.remove();
      continue;
    }
    if (tag === "meta") {
      const charset = el.getAttribute("charset");
      const name = el.getAttribute("name");
      const content = el.getAttribute("content");
      if (charset?.toLowerCase() === "utf-8" || name?.toLowerCase() === "viewport") {
        Array.from(el.attributes).forEach((attr) => el.removeAttributeNode(attr));
        if (charset) el.setAttribute("charset", "utf-8");
        else { el.setAttribute("name", "viewport"); el.setAttribute("content", content || ""); }
      } else el.remove();
      continue;
    }
    if (tag === "img" || tag === "link") {
      const attr = tag === "img" ? "src" : "href";
      const icon = (el.getAttribute("rel") || "").toLowerCase().split(/\s+/).find((r) => ["icon", "apple-touch-icon"].includes(r));
      let image = null;
      try {
        if (tag === "img" || icon) image = await inlineImageUrl(doc, tag === "img" ? taskResource(el) : el.getAttribute(attr), servedRoot);
      } catch (err) { console.warn("Export: could not inline ordinary image", err); }
      if (!image) {
        if (tag === "img") el.replaceWith(noteNode(doc, NO_TWIN_NOTE));
        else el.remove();
        continue;
      }
      if (tag === "link") el.setAttribute("rel", icon);
      el.setAttribute(attr, image);
    }
    for (const attr of Array.from(el.attributes)) {
      const name = attr.name.toLowerCase();
      const local = attr.localName.toLowerCase();
      if (local.startsWith("on") || name.startsWith("x-") || name.startsWith("@") || name.startsWith(":") || ["srcdoc", "srcset", "poster", "ping", "action", "formaction", "background", "lowsrc", "dynsrc", "data", "codebase", "archive", "manifest", "data-src", "data-base-svg", "data-task-src", "data-static-url", "data-served-root"].includes(name)) {
        el.removeAttributeNode(attr);
      } else if (local === "src" && tag !== "img") el.removeAttributeNode(attr);
      else if (local === "href" && !["link", "use", "image", "textpath"].includes(tag)) {
        let safe = null;
        try { if (["a", "area"].includes(tag)) safe = navigationUrl(attr.value); } catch (_err) { /* malformed URL */ }
        if (safe == null) el.removeAttributeNode(attr);
        else attr.value = safe;
      } else if (local === "style" && !el.closest("svg")) {
        const style = reportInlineStyle(attr.value);
        if (style) attr.value = style;
        else el.removeAttributeNode(attr);
      }
    }
  }
}

// Export every task, not only the active one. This operates on the detached
// clone: it neither switches live tabs nor fetches any unvisited iframe pages.
function flattenTaskPanels(doc) {
  for (const root of Array.from(doc.querySelectorAll("[data-task-tabs]"))) {
    const labels = new Map();
    root.querySelectorAll('[role="tab"][data-task]').forEach((tab) => {
      labels.set(tab.getAttribute("data-task"), tab.textContent.trim());
    });
    for (const panel of Array.from(root.querySelectorAll("[data-task-panel]"))) {
      const key = panel.getAttribute("data-task-panel");
      const section = doc.createElement("section");
      section.id = panel.id;
      section.className = "task-export-section";
      const label = labels.get(key) || key || messages.task_results;
      section.setAttribute("aria-label", label);
      // The combined report normally supplies a task heading. Keep that label
      // intact, and add one only for an older/minimal panel without a heading.
      if (!Array.from(panel.children).some((el) => /^H[1-6]$/.test(el.tagName))) {
        const heading = doc.createElement("h3");
        heading.textContent = label;
        section.appendChild(heading);
      }
      while (panel.firstChild) section.appendChild(panel.firstChild);
      panel.replaceWith(section);
    }
    root.querySelectorAll('[role="tablist"]').forEach((list) => list.remove());
    root.removeAttribute("data-task-tabs");
    root.classList.remove("task-tabs", "task-tabs-ready");
  }
  doc.querySelectorAll("[data-task-toc]").forEach((list) => {
    list.hidden = false;
    list.removeAttribute("aria-hidden");
    list.removeAttribute("data-task-toc");
  });
  doc.querySelectorAll("[data-owner-task]").forEach((link) => {
    link.removeAttribute("data-owner-task");
  });
}

function taskResource(el) {
  return el.getAttribute("src") ??
    (el.closest(".task-panel, .task-export-section") ? el.getAttribute("data-task-src") : null);
}

async function inlineTaskFrame(doc, frame, servedRoot) {
  if (!frame.closest(".task-panel, .task-export-section")) return false;
  try {
    const source = taskResource(frame);
    if (!source) return false;
    const text = await fetchTextInside(source, servedRoot);
    // Extract only the SVG: parsing the full cached HTML could initiate requests
    // from unrelated image/iframe elements before sanitization.
    const match = text.match(/<svg\b[\s\S]*?<\/svg>/i);
    const svg = match && svgNode(doc, match[0]);
    if (!svg) return false;
    frame.replaceWith(svg);
    return true;
  } catch (err) {
    console.warn("Export: could not inline cached task figure", err);
    return false;
  }
}

function plotlyWrapper(plot) {
  const parent = plot.parentElement;
  if (
    parent?.tagName === "DIV" &&
    parent.attributes.length === 1 && parent.hasAttribute("style") &&
    Array.from(parent.childNodes).every((node) =>
      node === plot || node.nodeName === "SCRIPT" || node.nodeType === Node.COMMENT_NODE ||
      (node.nodeType === Node.TEXT_NODE && !node.textContent.trim())
    )
  ) return parent;
  return plot;
}

async function buildDocument(layout = "tabs") {
  if (!["tabs", "flat"].includes(layout)) throw new Error(`Unknown single-file layout: ${layout}`);
  const rootHint = document.getElementById("export-single-file")?.dataset.servedRoot;
  const servedRoot = rootHint ? new URL(rootHint, location.href) : new URL("../", import.meta.url);
  if (servedRoot.origin !== location.origin) throw new Error("Export resources must share the report origin");
  // Clone the live DOM rather than re-fetching the file: this captures the
  // reader's current theme and dropdown selection, which is what they expect
  // "export" to hand them.
  const doc = document.implementation.createHTMLDocument(document.title);
  doc.replaceChild(doc.importNode(document.documentElement, true), doc.documentElement);
  doc.querySelector(".toc-details")?.removeAttribute("open");
  copyLiveSelections(doc);
  doc.querySelectorAll("template").forEach((el) => el.remove());
  const preserveTabs = layout === "tabs" && doc.querySelectorAll("[data-task-panel]").length > 1;
  if (!preserveTabs) flattenTaskPanels(doc);

  doc.querySelectorAll("#export-single-file, #export-layout, #back-to-index").forEach((control) => control.remove());

  // Figures first, so anything left over afterwards is genuinely twin-less.
  for (const toolbar of Array.from(doc.querySelectorAll(".figure-toolbar"))) {
    await inlineFigure(doc, toolbar, servedRoot);
  }

  for (const events of Array.from(doc.querySelectorAll(".events-browser"))) {
    events.replaceWith(noteNode(doc, EVENTS_NOTE));
  }

  for (const el of Array.from(doc.querySelectorAll("iframe, .plotly-graph-div"))) {
    if (el.tagName === "IFRAME" && await inlineTaskFrame(doc, el, servedRoot)) continue;
    // A toolbar-less grand average leaves its toggle button around the Plotly
    // div. Replace the whole component: once Plotly is gone the button is dead.
    // Reports rendered now mark that wrapper with a `ga-toggle` class; the
    // `x-data` fallback catches the Alpine component older reports use, so
    // exporting one does not strand its button. Drop it once those are gone.
    let target = el.tagName === "IFRAME" ? el : plotlyWrapper(el);
    for (let parent = el.parentElement; parent; parent = parent.parentElement) {
      if (
        parent.classList.contains("ga-toggle") ||
        (parent.getAttribute("x-data") || "").includes("gaToggle")
      ) {
        target = parent;
        break;
      }
    }
    if (target.parentNode) {
      target.replaceWith(noteNode(doc, NO_TWIN_NOTE));
    }
  }

  // Last, so a dropdown survives every figure it feeds panels to.
  removeSwitchControls(doc);

  for (const link of Array.from(doc.querySelectorAll(".task-provenance a"))) {
    link.removeAttribute("href");
    link.textContent = messages.source_provenance;
  }
  await cleanOfflineResources(doc, servedRoot);
  const style = doc.createElement("style");
  style.id = "report-style";
  style.textContent = exportAssets.stylesheet;
  doc.head.appendChild(style);
  const [chrome, tabs] = exportAssets.scripts;
  const scripts = [chrome, await fetchExportAlpine(exportAssets.alpine)];
  if (preserveTabs) scripts.push(tabs);
  for (const src of scripts) {
    const tag = doc.createElement("script");
    tag.textContent = src;
    doc.body.appendChild(tag);
  }
  return `<!DOCTYPE html>\n${doc.documentElement.outerHTML}\n`;
}

function exportFilename() {
  const base = (location.pathname.split("/").pop() || "report.html").replace(
    /\.html?$/i,
    ""
  );
  return `${base || "report"}.single.html`;
}

function download(text, filename) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/html" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Revoking immediately can cancel the download in some browsers.
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

onReady(() => {
  const btn = document.getElementById("export-single-file");
  if (!btn) return;
  const layout = document.getElementById("export-layout");
  btn.addEventListener("click", async () => {
    const label = btn.textContent;
    btn.disabled = true;
    if (layout) layout.disabled = true;
    btn.textContent = messages.exporting;
    try {
      const html = await buildDocument(layout?.value || "tabs");
      download(html, exportFilename());
      btn.textContent = messages.exported;
    } catch (err) {
      console.error("Single-file export failed", err);
      btn.textContent = messages.export_failed;
      if (err instanceof Error) btn.title = err.message;
    } finally {
      setTimeout(() => {
        btn.disabled = false;
        if (layout) layout.disabled = false;
        btn.textContent = label;
      }, 2000);
    }
  });
});
