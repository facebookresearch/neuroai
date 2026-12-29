// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

// Run with Node.js 22+: node --test tests/test_index_metrics.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { indexApp } from "../neuralreport/static/index_app.js";

const study = (key, metric, chance, values, class_counts) => ({
  key,
  study: key,
  reports: [{
    report: `${key}.html`,
    decoding: { metric, chance, values, class_counts, times: [0, 0.1, 0.2] },
  }],
});
const pearson = "Pearson r";
const accuracy = "Balanced accuracy";

test("a mixed cell keeps raw balanced accuracy separate from Pearson r", () => {
  const studies = [
    study("Pearson", pearson, 0, [-0.1, 0.4, 0.3]),
    study("Binary<&>", accuracy, 0.5, [0.4, 0.5, 0.6], [2]),
    study("Multiclass", accuracy, 0.25, [0.25, 0.6, 1], [4]),
    study("Unknown", accuracy, null, [0.2, 0.6, 0.8]),
    study("Mixed counts", accuracy, 0.375, [0.375, null, 0.5]),
    study("Legacy", accuracy, 1 / 3, [0.2, 1 / 3, 0.715]),
  ];
  const app = indexApp([
    { device: "EEG", task: "Stimulus", studies },
    { device: "MEG", task: "Word", studies: [studies[0]] },
  ]);
  app.open("EEG", "Stimulus");
  assert.deepEqual(app.modalMetrics, [accuracy, pearson]);
  assert.equal(app.modalMetric, accuracy);
  assert.deepEqual(app.modalLines.map((line) => line.values), studies.slice(1).map(
    (s) => s.reports[0].decoding.values,
  ));
  assert.equal(app.modalMissingCurves, 0);
  const svg = app.modalChartSvg;
  assert.equal(svg.match(/class="tc-line"/g).length, 5);
  assert.doesNotMatch(svg, /class="tc-chance"|Chance-adjusted|Pearson/);
  assert.match(svg, /aria-label="Binary&lt;&amp;&gt;: peak Balanced accuracy 0\.6 at 0\.2 s \(chance 0\.5, 2 classes\)"/);
  assert.match(svg, /data-tooltip-study="Binary&lt;&amp;&gt;" data-tooltip-score="Peak Balanced accuracy: 0\.6" data-tooltip-time="Peak time: 0\.2 s"/);
  assert.match(svg, /Unknown: peak Balanced accuracy 0\.8 at 0\.2 s"/);
  assert.match(svg, /Mixed counts: peak Balanced accuracy 0\.5 at 0\.2 s \(chance 0\.375\)/);
  assert.match(svg, /Legacy: peak Balanced accuracy 0\.715 at 0\.2 s \(chance 0\.333\)/);
  assert.doesNotMatch(svg, /<title>/);

  app.selectedMetric = pearson;
  assert.deepEqual(app.modalLines.map((line) => line.values), [[-0.1, 0.4, 0.3]]);
  assert.match(app.modalChartSvg, /Pearson r/);
  assert.doesNotMatch(app.modalChartSvg, /Binary|Multiclass/);
  assert.match(app.modalChartSvg, /aria-label="Chance 0"/);
  assert.match(app.modalChartSvg, /data-tooltip-score="Peak Pearson r: 0\.4" data-tooltip-time="Peak time: 0\.1 s"/);

  app.open("MEG", "Word");
  assert.deepEqual(app.modalMetrics, [pearson]);
  assert.equal(app.modalMetric, pearson);
  app.open("EEG", "Stimulus");
  assert.equal(app.modalMetric, accuracy);
});

test("raw balanced accuracy draws one chance line only when every curve shares it", () => {
  const scores = [0.45, 0.55, 0.65];
  const first = study("A", accuracy, 0.5, scores);
  const second = study("B", accuracy, 0.5, scores);
  const unknown = study("C", accuracy, null, scores);
  const app = indexApp([
    { device: "EEG", task: "Stimulus", studies: [first, second] },
    { device: "EEG", task: "Action", studies: [first, second, unknown] },
  ]);

  app.open("EEG", "Stimulus");
  assert.deepEqual(app.modalMetrics, [accuracy]);
  assert.equal(app.modalChartSvg.match(/class="tc-chance"/g).length, 1);
  assert.match(app.modalChartSvg, /aria-label="Chance 0\.5"/);

  app.open("EEG", "Action");
  assert.doesNotMatch(app.modalChartSvg, /class="tc-chance"/);
  assert.equal(app.modalChartSvg.match(/class="tc-line"/g).length, 3);
});

test("overview renders thousands of balanced-accuracy curves with one tooltip each", () => {
  const times = Array.from({ length: 64 }, (_, i) => i / 100);
  const values = times.map((t) => 0.1 + t / 2);
  const studies = Array.from({ length: 3000 }, (_, i) => {
    const entry = study(`Study ${i}`, accuracy, 0.5, values);
    entry.reports[0].decoding.times = times;
    return entry;
  });
  const app = indexApp([{ device: "EEG", task: "Stimulus", studies }]);
  app.open("EEG", "Stimulus");
  const svg = app.modalChartSvg;
  assert.equal(svg.match(/class="tc-line"/g).length, studies.length);
  assert.equal(svg.match(/data-tooltip="curve"/g).length, studies.length);
  assert.match(svg, /aria-label="Chance 0\.5"/);
  assert.doesNotMatch(svg, /<title>|<circle|NaN|Infinity/);
});

test("chart tooltip is immediate text, viewport-clamped, and cleared on focus/close/destroy", () => {
  const name = "Study <b>literal</b>";
  const app = indexApp([{ device: "EEG", task: "Stimulus", studies: [study(name, accuracy, 0.5, [0.45, 0.55, 0.65], [2])] }]);
  app.open("EEG", "Stimulus");
  assert.match(app.modalChartSvg, /data-tooltip-study="Study &lt;b&gt;literal&lt;\/b&gt;"/);
  const frames = new Map();
  let frame = 0;
  const win = {
    innerWidth: 1000, innerHeight: 1000,
    visualViewport: { offsetLeft: 0, offsetTop: 0, width: 320, height: 200 },
    requestAnimationFrame(fn) { frames.set(++frame, fn); return frame; },
    cancelAnimationFrame(id) { frames.delete(id); },
  };
  const target = {
    isConnected: true,
    dataset: { tooltipStudy: name, tooltipScore: "Peak Balanced accuracy: 0.65", tooltipTime: "Peak time: 0.2 s" },
    closest: () => target,
    getBoundingClientRect: () => ({ left: 40, top: 20, width: 80, height: 60 }),
  };
  const tip = { style: { visibility: "hidden" }, getBoundingClientRect: () => ({ width: 140, height: 66 }) };
  app.$refs = { chartTooltip: tip };
  const event = { type: "pointermove", target, currentTarget: { contains: (el) => el === target, ownerDocument: { defaultView: win } }, clientX: 318, clientY: 195 };
  app.showChartTooltip(event);
  assert.deepEqual(app.chartTooltip, { study: name, score: "Peak Balanced accuracy: 0.65", time: "Peak time: 0.2 s" });
  app.showChartTooltip({ ...event, clientX: 310, clientY: 180 });
  assert.equal(frames.size, 1, "pointer moves coalesce; no hover-delay timer");
  assert.equal(tip.style.visibility, "hidden");
  frames.values().next().value();
  frames.clear();
  assert.equal(tip.style.visibility, "visible");
  assert.ok(parseFloat(tip.style.left) >= 8 && parseFloat(tip.style.left) + 140 <= 312);
  assert.ok(parseFloat(tip.style.top) >= 8 && parseFloat(tip.style.top) + 66 <= 192);
  app.hideChartTooltip({ type: "pointerleave" });
  assert.equal(tip.style.visibility, "hidden");
  target.getBoundingClientRect = () => ({ left: 308, top: 190, width: 8, height: 8 });
  app.showChartTooltip({ ...event, type: "focusin", clientX: undefined, clientY: undefined });
  assert.equal(tip.style.visibility, "hidden");
  frames.values().next().value();
  frames.clear();
  assert.equal(tip.style.visibility, "visible");
  assert.ok(parseFloat(tip.style.left) + 140 <= 312 && parseFloat(tip.style.top) + 66 <= 192);
  app.hideChartTooltip({ type: "pointerleave" });
  assert.equal(app.chartTooltip.study, name);
  app.hideChartTooltip({ type: "focusout" });
  assert.equal(tip.style.visibility, "hidden");
  assert.equal(app.chartTooltip.study, "");
  assert.equal(frames.size, 0);
  app.showChartTooltip(event);
  const stale = frames.values().next().value;
  app.close();
  stale();
  assert.equal(app.chartTooltip.study, "");
  app.open("EEG", "Stimulus");
  app.showChartTooltip(event);
  stale();
  assert.equal(frames.size, 1);
  app.destroy();
  assert.equal(app.chartTooltip.study, "");
  assert.equal(frames.size, 0);
  app.showChartTooltip(event);
  assert.equal(frames.size, 0);
});
