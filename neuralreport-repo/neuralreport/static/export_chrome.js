// Entry module for the single-file export's inlined chrome: the same page
// chrome `report.js` sets up, minus the events browser. The export drops that
// section entirely (it needs six CDN libraries plus the cached parquet), so
// leaving its registration out here keeps the exclusion structural rather than
// something the bundler has to strip out of `report.js`.
//
// `neuralreport._assets.bundle_export_chrome` concatenates this file and its
// dependencies into one classic script, so it must keep the shape the bundler
// assumes: single-line `import` statements and no `export`ed bindings.

import "./ui.js";
import { figureSwitch } from "./figure_switch.js";
import { gaToggle } from "./grand_average_toggle.js";

document.addEventListener("alpine:init", () => {
  window.Alpine.data("figureSwitch", figureSwitch);
  window.Alpine.data("gaToggle", gaToggle); // legacy reports only
});
