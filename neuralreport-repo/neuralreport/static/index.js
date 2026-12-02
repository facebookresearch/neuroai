// Index entry module (loaded as `<script type="module" src="_static/index.js">`
// in <head>, ahead of the deferred Alpine bundle). Pulls in the shared page
// chrome and registers the `indexApp` component with Alpine via `Alpine.data()`
// on `alpine:init`, so the page's `x-data="indexApp(...)"` resolves without a
// global.

import "./ui.js";
import { observeFigures, onReady } from "./dom_utils.js";
import { indexApp } from "./index_app.js";

onReady(() => observeFigures());

document.addEventListener("alpine:init", () => {
  window.Alpine.data("indexApp", indexApp);
});
