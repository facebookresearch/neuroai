// LEGACY -- kept only for reports generated before the grand-average toggle
// became self-contained. Those reports bake in `x-data="gaToggle(...)"` and load
// this shared module by URL, so dropping it would break their participant
// toggle until every study happens to be re-validated. Reports rendered now
// carry their own script inside the figure (see `plots/decoding.py`), which also
// works where the figure is served standalone and Alpine never loads. Delete
// this module, its `Alpine.data("gaToggle", ...)` registrations and the legacy
// branch in the single-file exporters once no `x-data="gaToggle"` reports remain.
//
// Alpine component factory for the grand-average encoding/decoding figure:
// hover-highlights a single participant trace and toggles all participant traces
// on/off. Alpine owns only the `allShown` state (which drives the button label);
// the Plotly hover/restyle calls stay imperative, since Plotly is not a
// reactive-framework-native widget. Called once per figure with that figure's
// Plotly div id, the participant-trace count, and the default (dimmed)
// participant opacity.

export function gaToggle(divId, nPart, defaultOpacity) {
  return {
    allShown: true,

    init() {
      const el = document.getElementById(divId);
      // Plotly renders via a blocking <script>, so the div and its `.on` hook
      // exist by the time Alpine initializes (post-DOMContentLoaded); guard
      // anyway so a missing/late div never throws during setup.
      if (!el || typeof el.on !== "function") return;

      // --- hover highlight ---
      el.on("plotly_hover", (eventData) => {
        const d = document.getElementById(divId);
        if (!d || !d.data) return;
        const hovered = eventData.points[0].curveNumber;
        const opacities = d.data.map((trace, i) => {
          if (i >= nPart) return trace.opacity; // grand avg / baseline / ref: unchanged
          return i === hovered ? 1.0 : 0.05;
        });
        Plotly.restyle(d, { opacity: opacities });
      });

      el.on("plotly_unhover", () => {
        const d = document.getElementById(divId);
        if (!d || !d.data) return;
        const opacities = d.data.map((trace, i) =>
          i < nPart ? defaultOpacity : trace.opacity
        );
        Plotly.restyle(d, { opacity: opacities });
      });
    },

    // --- toggle button ---
    toggle() {
      const el = document.getElementById(divId);
      if (!el || !el.data) return;
      this.allShown = !this.allShown;
      const indices = Array.from({ length: nPart }, (_, i) => i);
      const visibility = this.allShown ? true : "legendonly";
      Plotly.restyle(el, { visible: visibility }, indices);
    },
  };
}
