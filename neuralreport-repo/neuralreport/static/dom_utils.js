// Shared DOM helpers for the report/index ES modules.

// Run `fn` once the DOM is ready. Report/index entry modules load in <head>
// (before the deferred Alpine bundle) so their `alpine:init` listener attaches
// first; page-chrome setup that touches the DOM is gated through here so it runs
// after the body is parsed regardless of where the module tag sits.
export function onReady(fn) {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", fn, { once: true });
  } else {
    fn();
  }
}

// Relative paths may climb from a study page to its neighboring cache assets.
export function isLocalAssetUrl(url) {
  if (typeof url !== "string" || !url || url !== url.trim() || url.startsWith("/") || /^[^/]*:/.test(url)
      || /[?#]|%(?:2f|5c)/i.test(url)) return false;
  try {
    return !/[\\\x00-\x1f\x7f]|%[a-f0-9]{2}/i.test(decodeURIComponent(url));
  } catch {
    return false;
  }
}

export function figureAssetUrl(base, filename) {
  if (!isLocalAssetUrl(base) || !filename || /[/\\\x00-\x1f\x7f]|%[a-f0-9]{2}/i.test(filename)
      || filename === "." || filename === "..") return null;
  return `${base}/${encodeURIComponent(filename)}`;
}

const figureObservers = new WeakMap();
const frameSizes = new WeakMap();
const plotSizes = new WeakMap();

export function visible(el) {
  const frame = el.ownerDocument.defaultView.frameElement;
  return !el.closest('[hidden], [aria-hidden="true"]') && el.getClientRects().length > 0
    && (!frame || visible(frame));
}

function containingWidth(el) {
  const win = el.ownerDocument.defaultView;
  let width = el.ownerDocument.documentElement.clientWidth;
  for (let parent = el.parentElement; parent; parent = parent.parentElement) {
    const style = win.getComputedStyle(parent);
    const available = parent.clientWidth - parseFloat(style.paddingLeft || 0)
      - parseFloat(style.paddingRight || 0);
    if (available > 0) width = Math.min(width, available);
  }
  return Math.floor(width);
}

function resizePlot(el, plotly) {
  if (!visible(el)) {
    const state = plotSizes.get(el);
    if (state) state.width = 0;
    return;
  }
  if (!plotly || !el.layout) return;
  let state = plotSizes.get(el);
  if (!state) {
    state = { fixedWidth: el.layout.width || null, width: 0, pending: null };
    plotSizes.set(el, state);
    el.style.minWidth = "0";
    el.style.maxWidth = "100%";
    // Fixed viewport-relative height breaks iframe fitting feedback.
    if (!el.layout.height && /%|vh/.test(el.style.height) && el.clientHeight > 0) {
      el.style.height = `${el.clientHeight}px`;
    }
  }
  if (state.pending) return state.pending.then(() => resizePlot(el, plotly));
  const width = Math.min(containingWidth(el), state.fixedWidth || Infinity);
  if (width <= 0 || width === state.width) return;
  el.style.width = `${width}px`;
  state.width = width;
  state.pending = Promise.resolve().then(() => {
    if (state.fixedWidth || el.layout.autosize === false) {
      return plotly.relayout(el, { width });
    }
    return plotly.Plots.resize(el);
  }).catch((err) => {
    state.width = 0;
    if (visible(el)) console.error("Could not resize report figure", err);
  }).finally(() => { state.pending = null; });
  return state.pending;
}

export function resizeFigures(root = document) {
  const doc = root.ownerDocument || root;
  if (doc.defaultView.frameElement) {
    if (!doc.getElementById("report-frame-style")) {
      const style = doc.createElement("style");
      style.id = "report-frame-style";
      style.textContent = "@media (max-width:600px){button,select{min-height:44px;min-width:44px;}}";
      doc.head.append(style);
    }
    root.querySelectorAll("img, svg").forEach((el) => {
      if (el.ownerSVGElement || el.closest(".plotly-graph-div")) return;
      el.style.maxWidth = "100%";
      el.style.height = "auto";
    });
  }
  const plots = Array.from(root.querySelectorAll(".plotly-graph-div"),
    (el) => resizePlot(el, doc.defaultView.Plotly));
  const frames = Array.from(root.querySelectorAll("iframe"), (frame) => fitIframe(frame));
  return Promise.all([...plots, ...frames]);
}

function fitFrameHeight(frame, state) {
  if (!visible(frame) || frame.contentDocument !== state.doc) return;
  const doc = state.doc;
  const body = doc.body;
  const height = Math.max(body.scrollHeight, body.offsetHeight);
  const viewport = doc.documentElement.clientHeight;
  // Viewport-height bodies have no intrinsic height; exclude repeated padding.
  if (!height || Math.abs(height - viewport) <= 1) return;
  const style = doc.defaultView.getComputedStyle(body);
  const fitted = Math.ceil(height + parseFloat(style.marginTop || 0)
    + parseFloat(style.marginBottom || 0) + state.pad);
  if (Math.abs(frame.clientHeight - fitted) > 1) frame.style.height = `${fitted}px`;
}

export function fitIframe(frame, pad) {
  if (!visible(frame)) {
    const state = frameSizes.get(frame);
    if (state && state.doc) {
      state.doc.querySelectorAll(".plotly-graph-div").forEach((el) => {
        const plot = plotSizes.get(el);
        if (plot) plot.width = 0;
      });
    }
    return;
  }
  let doc;
  try {
    doc = frame.contentDocument || frame.contentWindow.document;
  } catch (err) {
    return; // Cross-origin frames retain their declared height.
  }
  if (!doc || !doc.body || doc.readyState !== "complete") return;
  let state = frameSizes.get(frame);
  if (!state) {
    state = { doc: null, observer: null, pad: 0 };
    frameSizes.set(frame, state);
  }
  if (pad !== undefined) state.pad = pad;
  if (state.doc !== doc) {
    if (state.observer) state.observer.disconnect();
    state.doc = doc;
    state.observer = observeFigures(doc, () => fitFrameHeight(frame, state));
  }
  return resizeFigures(doc).then(() => fitFrameHeight(frame, state));
}

export function observeFigures(doc = document, onResize = null) {
  if (figureObservers.has(doc)) return figureObservers.get(doc);
  const win = doc.defaultView;
  const targets = new Map();
  let animationFrame = 0;
  const schedule = () => {
    if (!animationFrame) animationFrame = win.requestAnimationFrame(fit);
  };
  const observer = win.ResizeObserver && new win.ResizeObserver((entries) => {
    for (const entry of entries) {
      const previous = targets.get(entry.target);
      const { width, height } = entry.contentRect;
      if (!previous || previous.width !== width
          || (onResize && entry.target === doc.body && previous.height !== height)) {
        targets.set(entry.target, { width, height });
        schedule();
      }
    }
  });
  const watch = (el) => {
    if (observer && el && !targets.has(el)) {
      targets.set(el, null);
      observer.observe(el);
    }
  };
  const fit = () => {
    animationFrame = 0;
    for (const target of targets.keys()) {
      if (!doc.contains(target)) {
        observer.unobserve(target);
        targets.delete(target);
        const state = frameSizes.get(target);
        if (state && state.observer) {
          state.observer.disconnect();
          state.doc = null;
          state.observer = null;
        }
      }
    }
    watch(doc.body);
    doc.querySelectorAll(".plotly-graph-div, iframe").forEach((el) => {
      watch(el.parentElement);
      watch(el);
    });
    resizeFigures(doc).then(() => { if (onResize) onResize(); });
  };
  const mutations = new win.MutationObserver((records) => {
    if (records.some((record) => {
      if (record.type === "attributes") return true;
      if (record.target.closest?.(".plotly-graph-div")) return false;
      return [...record.addedNodes, ...record.removedNodes].some((node) =>
        node.nodeType === 1 && (node.matches(".plotly-graph-div, iframe")
          || node.querySelector(".plotly-graph-div, iframe")));
    })) schedule();
  });
  mutations.observe(doc.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["hidden", "aria-hidden"],
  });
  doc.addEventListener("load", schedule, true);
  win.addEventListener("resize", schedule);
  const controller = {
    disconnect() {
      if (animationFrame) win.cancelAnimationFrame(animationFrame);
      if (observer) observer.disconnect();
      mutations.disconnect();
      doc.removeEventListener("load", schedule, true);
      win.removeEventListener("resize", schedule);
      figureObservers.delete(doc);
    },
  };
  figureObservers.set(doc, controller);
  schedule();
  return controller;
}
