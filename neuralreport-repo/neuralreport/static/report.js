// Report entry module (loaded as `<script type="module" src="_static/report.js">`
// in <head>, ahead of the deferred Alpine bundle). Pulls in the shared page
// chrome and registers the interactive widget components with Alpine via
// `Alpine.data()` on `alpine:init`, so the templates' `x-data="figureSwitch(...)"`
// / `x-data="eventsBrowser(...)"` resolve without any global functions.
// `single_file_export.js` is imported for its side effect: it binds the
// header's "Export" button.
//
// Newly rendered grand-average figures are deliberately not registered here:
// that figure is also served standalone (a report iframe panel, the index modal
// preview), where this module never loads, so it now ships its own script
// inside the figure. `gaToggle` stays registered only for already-generated
// reports, which load this module by URL -- see `grand_average_toggle.js`.

import "./ui.js";
import "./task_tabs.js";
import "./single_file_export.js";
import { observeFigures, onReady } from "./dom_utils.js";
import { figureSwitch } from "./figure_switch.js";
import { gaToggle } from "./grand_average_toggle.js";
import { eventsBrowser } from "./events_browser.js";

onReady(() => observeFigures());

document.addEventListener("alpine:init", () => {
  window.Alpine.data("figureSwitch", figureSwitch);
  window.Alpine.data("gaToggle", gaToggle); // legacy reports only
  window.Alpine.data("eventsBrowser", eventsBrowser);
});
