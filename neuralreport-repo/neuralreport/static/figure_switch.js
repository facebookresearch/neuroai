// Alpine component factory for the figure-switch dropdowns (encoding / brain /
// 3D-sensor comparison panels). Registered with Alpine via `Alpine.data()` in
// the report entry module, so `x-data="figureSwitch({...})"` resolves without a
// global. One instance per widget; the config object travels as a
// JSON-serialized, HTML-escaped attribute value (never concatenated into a JS
// code context), so a hostile base_url/label stays confined to data.
//
// cfg keys:
//   base        base URL of the cached figure dir (no trailing slash)
//   swapTarget  id of the <img>/<iframe> whose src is swapped
//   swapExt     extension appended to the swap target src (e.g. ".svg"/".html")
//   toolbarExt  extension for the toolbar buttons' data-src (default ".svg")
//   dlBtn       id of the download button to repoint (optional)
//   copyBtn     id of the copy-image button to repoint (optional)
//   filePrefix  download filename prefix (optional)
//   fileSuffix  download filename suffix (default ".svg")
//
// The selected option value is passed straight to `swap()` from the DOM
// (`@change="swap($event.target.value)"`), so there is no ordering dependency on
// an `x-model` binding updating first.

import { figureAssetUrl, fitIframe } from "./dom_utils.js";

export function figureSwitch(cfg = {}) {
  return {
    swap(v) {
      const target = cfg.swapTarget && document.getElementById(cfg.swapTarget);
      const targetUrl = figureAssetUrl(cfg.base, `${v}${cfg.swapExt || ""}`);
      if (target && targetUrl) target.src = targetUrl;
      const src = figureAssetUrl(cfg.base, `${v}${cfg.toolbarExt || ".svg"}`);
      if (!src) return;
      const fn = `${cfg.filePrefix || ""}${v}${cfg.fileSuffix || ".svg"}`;
      for (const id of [cfg.dlBtn, cfg.copyBtn]) {
        if (!id) continue;
        const btn = document.getElementById(id);
        if (!btn) continue;
        btn.setAttribute("data-src", src);
        btn.setAttribute("data-filename", fn);
      }
    },

    // Grow a stacked-hemisphere surface iframe to fit its content so the right
    // hemisphere is visible without scrolling inside the frame. Retries a couple
    // of times to catch late layout (fonts/plots settling). Used by the fMRI
    // brain-comparison widget via `x-init`/`@load` on each iframe.
    fit(el) {
      const refit = () => fitIframe(el, 4);
      refit();
      setTimeout(refit, 400);
      setTimeout(refit, 1200);
    },
  };
}
