// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

import assert from "node:assert/strict";
import { test } from "node:test";
import { indexApp, studyPreviewApp } from "../neuralreport/static/index_app.js";

const name = "Study & + α";
const meta = { devices: ["EEG", "MEG"], tier_order: ["full", "light"] };
const card = (path, study = name, extra = {}) => ({
  key: "same-cell-local-key",
  study,
  default_tier: "full",
  reports: ["full", "light"].map((tier) => ({
    tier, report: `${path}/${tier}.html`, primary: `_cache/name=${path}/plot%20one.svg`,
  })),
  ...extra,
});
const payload = () => ({ meta, cells: [
  { device: "EEG", task: "Image", studies: [card("eeg"), card("other", `${name}Extra`)] },
  { device: "MEG", task: "Image", studies: [card("meg"), card("projection", name, { projection: "surface" })] },
  { device: "EEG", task: "Word", studies: [card("word", name, { task_name: "read" })] },
] });

function site(t, query = "") {
  const location = globalThis.location;
  const history = globalThis.history;
  const intersectionObserver = globalThis.IntersectionObserver;
  const observers = [];
  globalThis.IntersectionObserver = function (callback, options) {
    const observer = {
      callback, options, targets: new Set(),
      observe(element) { this.targets.add(element); },
      unobserve(element) { this.targets.delete(element); },
      disconnect() { this.targets.clear(); },
    };
    observers.push(observer);
    return observer;
  };
  globalThis.location = new URL(`https://reports.example/explore.html${query}`);
  globalThis.history = { replaceState: (_state, _title, url) => { globalThis.location = new URL(url); } };
  t.after(() => {
    if (location === undefined) delete globalThis.location;
    else globalThis.location = location;
    if (history === undefined) delete globalThis.history;
    else globalThis.history = history;
    if (intersectionObserver === undefined) delete globalThis.IntersectionObserver;
    else globalThis.IntersectionObserver = intersectionObserver;
  });
  return observers;
}

function watchCards(app) {
  const root = {};
  const elements = app.modalStudies.map(() => ({ isConnected: true, closest: () => root }));
  elements.forEach((element, i) => app.observeCard(element, app.modalStudies[i].key));
  return elements;
}

async function showCards(app) {
  const elements = watchCards(app);
  app._cardObserver.callback(elements.map((target) => ({ target, isIntersecting: true })));
  await app.syncStudyPreviews();
}

const publishedResponse = (data, url) => url === "index.manifest.json"
  ? new Response(JSON.stringify(data))
  : new Response('<svg xmlns="http://www.w3.org/2000/svg"><text>cached preview</text></svg>', { headers: { "Content-Type": "image/svg+xml" } });
const publish = (t, data) => t.mock.method(globalThis, "fetch", async (url) => publishedResponse(data, url));

test("a live manifest refresh retains the open cell by identity and closes it on removal", async (t) => {
  site(t);
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify({ meta, cells })));
  const document = globalThis.document;
  globalThis.document = { hidden: false };
  t.after(() => { globalThis.document = document; });
  const [eeg, meg] = payload().cells;
  let cells = [eeg];
  const app = indexApp(cells, meta, {});
  t.after(() => app.destroy());
  app.open("EEG", "Image");
  cells = [meg, eeg];
  await app._poll();
  assert.equal(app.modalTitle, "EEG  ·  Image");
  assert.equal(app.modalStudies[0].active.report, "eeg/full.html");
  cells = [meg];
  await app._poll();
  assert.equal(app.modalOpen, false);
  assert.equal(app.modalCell, null);
});

test("the plot filter uses published report names independently of other filters", async (t) => {
  site(t);
  const originalDocument = globalThis.document;
  globalThis.document = { hidden: false };
  t.after(() => { globalThis.document = originalDocument; });
  const without = "Unreported study";
  const [eeg, meg] = payload().cells;
  eeg.studies.push(card("missing", without, { reports: [] }));
  const app = indexApp([eeg, meg], meta, {}, false, true);
  t.after(() => app.destroy());
  const points = [name, without].map((study, i) => ({
    dataset: { name: study }, hidden: i === 0,
    toggleAttribute(attribute, value) {
      assert.equal(attribute, "data-report-filtered");
      this.reportFiltered = value;
    },
  }));
  const panel = { querySelectorAll: () => points };
  const filtered = () => {
    app.filterStudyPlot(panel);
    return points.map((point) => point.reportFiltered);
  };
  assert.deepEqual(filtered(), [false, false]);
  app.activeTier = "unavailable";
  app.activeVerdict = "unavailable";
  app.studyReportFilter = "with";
  assert.deepEqual(filtered(), [false, true]);
  app.studyReportFilter = "without";
  assert.deepEqual(filtered(), [true, false]);
  publish(t, { meta, cells: [{ ...eeg, studies: [card("new", without)] }] });
  await app._poll();
  assert.deepEqual(filtered(), [false, true]);
  assert.deepEqual(points.map((point) => point.hidden), [true, false]);
});

test("tab keys activate and focus only tabs in the current group", () => {
  const calls = [];
  const tabs = ["reports", "studies"].map((id) => ({
    click: () => calls.push(`activate:${id}`),
    focus: () => calls.push(`focus:${id}`),
  }));
  const event = {
    currentTarget: { querySelectorAll: () => tabs },
    target: { closest: () => tabs[0] },
    preventDefault: () => calls.push("prevent"),
  };
  const app = indexApp([], {}, {});
  app.tabKeydown({ ...event, key: "ArrowLeft" });
  app.tabKeydown({ ...event, key: "Home" });
  app.tabKeydown({ ...event, key: "Tab" });
  assert.deepEqual(calls, ["prevent", "activate:studies", "focus:studies", "prevent", "activate:reports", "focus:reports"]);
});

test("study query is exact, decoded once, reset without disturbing other navigation", async (t) => {
  site(t, `?study=${encodeURIComponent(name)}&keep=1#details`);
  const data = payload();
  const invalid = payload();
  invalid.cells[0].studies[0].reports[0].report = "eeg/summary.json";
  const app = indexApp(invalid.cells, meta, {}, false, true, true);
  t.after(() => app.destroy());
  assert.equal(app.studyFilter, name);
  assert.equal(app.title, `Reports for ${name}`);
  assert.equal(app.fullListUrl, "https://reports.example/explore.html?keep=1#details");
  assert.equal(app.studyMode, true);
  const originalDocument = globalThis.document;
  globalThis.document = { hidden: false };
  t.after(() => { globalThis.document = originalDocument; });
  const pollResponse = t.mock.method(globalThis, "fetch", async (url) => publishedResponse(invalid, url));
  app._schedulePoll = () => {};
  assert.equal(app.reportGroups.flatMap((group) => group.items).length, 4);
  assert.equal(app.reportGroups[0].items[0].resolved.report, "eeg/light.html");
  assert.deepEqual(app.modalStudies, []);
  app.setTier("not-published");
  assert.deepEqual(app.reportGroups, []);
  assert.equal(app.hasStudyReports, true);
  assert.equal(app.selectedStudy, null);
  await app.openStudy();
  assert.equal(app.previewLoaded, false);
  assert.deepEqual(app.modalStudies, []);
  app.close();
  pollResponse.mock.mockImplementation(async (url) => publishedResponse(data, url));
  await app.openStudy();
  const validated = app.previewCells;
  const frozenCells = app.cells;
  const callCount = pollResponse.mock.calls.length;
  await app._poll();
  assert.equal(pollResponse.mock.calls.length, callCount);
  assert.equal(app.cells, frozenCells);
  assert.equal(app.modalOpen, true);
  assert.equal(app.modalTab, "studies");
  assert.equal(app.activeTier, "not-published");
  assert.equal(app.modalStudies.length, 4);
  assert.ok(app.modalStudies.every((study) => study.study === name));
  app.close();
  await app._poll();
  const lastGood = app.cells;
  pollResponse.mock.mockImplementation(async (url) => publishedResponse(invalid, url));
  await app._poll();
  assert.equal(app.cells, lastGood);
  await app.openStudy();
  assert.equal(app.previewCells, validated);
  assert.equal(app.modalStudies[0].active.report, "eeg/full.html");
  assert.match(app.previewError, /last successfully loaded/);
  app.close();
  let completePoll;
  pollResponse.mock.mockImplementation(() => new Promise(resolve => { completePoll = resolve; }));
  const pendingPoll = app._poll();
  pollResponse.mock.mockImplementation(async (url) => publishedResponse(data, url));
  await app.openStudy();
  const etag = app._pollEtag;
  const cells = app.cells;
  completePoll(new Response(JSON.stringify(invalid), { headers: { ETag: "discarded" } }));
  await pendingPoll;
  assert.equal(app.cells, cells);
  assert.equal(app._pollEtag, etag);
  app.close();
  assert.equal(app.modalOpen, false);
  assert.equal(app.studyFilter, name);
  app.studyFilter = "study";
  assert.equal(app.hasStudyReports, false);
  assert.deepEqual(app.reportGroups, []);
  app.clearStudyFilter();
  app.setTier("");
  assert.equal(globalThis.location.search, "?keep=1");
  assert.equal(globalThis.location.hash, "#details");
  assert.equal(app.studyFilter, null);
  assert.equal(app.reportGroups.flatMap((group) => group.items).length, 5);
  assert.equal(app.countFor("EEG", "Image"), 2);
  app.selectStudy("Unpublished study");
  assert.equal(app.hasStudyReports, false);
  app.selectStudy(name);
  assert.equal(app.hasStudyReports, true);
  app.setTier("not-published");
  assert.equal(app.hasStudyReports, true);
  app.setPageView("studies");
  assert.equal(app.title, "Study Explorer");
  assert.equal(globalThis.location.search, "?keep=1&view=studies");
  await app.openStudy();
  assert.equal(app.modalStudies.length, 4);
  app.close();
  app.setPageView("reports");
  assert.equal(globalThis.location.search, "?keep=1");
  assert.equal(app.selectedStudy, name);
  app.open("EEG", "Image");
  assert.equal(app.studyMode, false);
  assert.deepEqual(app.modalStudies, []);
  globalThis.location.search = "?view=studies";
  app.setPageView("studies");
  const originalWindow = globalThis.window;
  globalThis.window = { addEventListener() {}, removeEventListener() {} };
  globalThis.document.addEventListener = () => {};
  globalThis.document.removeEventListener = () => {};
  t.after(() => { globalThis.window = originalWindow; });
  app.load();
  globalThis.location.hash = "#another-section";
  app._onPopstate();
  assert.equal(app.selectedStudy, name);
  assert.equal(app.pageView, "studies");
  const reportsOnly = indexApp(data.cells, meta);
  assert.equal(reportsOnly.pageView, "reports");
  reportsOnly.setPageView("studies");
  assert.equal(reportsOnly.pageView, "reports");
});

test("only near-viewport study cards fetch, and stale observer callbacks cannot restart them", async (t) => {
  const observers = site(t);
  const missing = card("missing", name, { task_name: "missing", reports: [{ tier: "full", report: "missing/full.html", primary: null }] });
  const data = { meta, cells: [{ device: "EEG", task: "Image", studies: [card("first", name, { task_name: "first" }), card("unseen", name, { task_name: "unseen" }), missing] }] };
  let complete;
  let defer = false;
  const fetch = t.mock.method(globalThis, "fetch", (url) => {
    if (defer && url === data.cells[0].studies[1].reports[0].primary) {
      return new Promise((resolve) => { complete = resolve; });
    }
    return Promise.resolve(publishedResponse(data, url));
  });
  const created = t.mock.method(URL, "createObjectURL");
  const revoked = t.mock.method(URL, "revokeObjectURL");
  const app = studyPreviewApp();
  t.after(() => app.destroy());
  app.selectStudy(name);
  app.observeCard({ isConnected: true }, "unopened");
  assert.equal(observers.length, 0);
  assert.equal(fetch.mock.calls.length, 0);
  await app.openStudy();
  const cards = app.modalStudies;
  assert.equal(new Set(cards.map((s) => s.key)).size, 3, "each synthetic card has a distinct full report identity");
  const elements = watchCards(app);
  const observer = observers[0];
  assert.equal(observer.options.rootMargin, "200px 0px");
  assert.equal(observer.options.root, elements[0].closest(".modal-card"));
  assert.equal(fetch.mock.calls.length, 1);
  assert.ok(app.modalStudies.every((s) => s.preview === undefined));
  const first = [{ target: elements[0], isIntersecting: true }];
  observer.callback(first);
  observer.callback(first);
  await app.syncStudyPreviews();
  assert.equal(fetch.mock.calls.length, 2, "one manifest and one visible asset, not all cards");
  await app.setCardReport(cards[1].key, "unseen/light.html");
  observer.callback([{ target: elements[2], isIntersecting: true }]);
  await app.syncStudyPreviews();
  assert.equal(fetch.mock.calls.length, 2, "offscreen tier changes and missing previews do not fetch");
  assert.equal(app.modalStudies[2].active.report, "missing/full.html");
  defer = true;
  observer.callback([{ target: elements[1], isIntersecting: true }]);
  const pending = app.cardPreviews[cards[1].key].promise;
  const signal = fetch.mock.calls.at(-1).arguments[1].signal;
  observer.callback([{ target: elements[1], isIntersecting: false }]);
  assert.equal(signal.aborted, true);
  assert.equal(app.cardPreviews[cards[1].key], undefined);
  complete(publishedResponse(data, "_cache/name=unseen/plot%20one.svg"));
  await pending;
  assert.equal(created.mock.calls.length, 1, "exiting the viewport discards late responses");
  data.cells[0].studies.shift();
  await app.refreshStudy();
  assert.equal(observer.targets.has(elements[0]), false);
  assert.equal(app.cardPreviews[cards[0].key], undefined);
  assert.equal(revoked.mock.calls.length, 1);
  app.close();
  const closedCount = fetch.mock.calls.length;
  observer.callback([{ target: elements[1], isIntersecting: true }]);
  assert.equal(fetch.mock.calls.length, closedCount);
  assert.equal(app.modalOpen, false);
  assert.equal(app.selectedStudy, name);
  assert.equal(observer.targets.size, 0);
  defer = false;
  await app.openStudy();
  const reopened = watchCards(app);
  const reopenedCount = fetch.mock.calls.length;
  observer.callback([{ target: elements[1], isIntersecting: true }]);
  assert.equal(fetch.mock.calls.length, reopenedCount);
  observers[1].callback([{ target: reopened[0], isIntersecting: true }]);
  await app.syncStudyPreviews();
  assert.equal(fetch.mock.calls.length, reopenedCount + 1);
  app.destroy();
  observers[1].callback([{ target: reopened[0], isIntersecting: true }]);
  assert.deepEqual(app.cardPreviews, {});
  assert.equal(fetch.mock.calls.length, reopenedCount + 1);
});

test("study previews retain full card identity and independent tiers across cells", async (t) => {
  site(t);
  const fetch = publish(t, payload());
  const created = t.mock.method(URL, "createObjectURL");
  const revoked = t.mock.method(URL, "revokeObjectURL");
  const app = studyPreviewApp();
  t.after(() => app.destroy());
  app.selectStudy(name);
  await app.openStudy();
  assert.equal(fetch.mock.calls.length, 1);
  assert.equal(created.mock.calls.length, 0);
  await showCards(app);
  assert.equal(fetch.mock.calls[0].arguments[0], "index.manifest.json");
  assert.equal(fetch.mock.calls[0].arguments[1].mode, "same-origin");
  assert.equal(fetch.mock.calls[0].arguments[1].redirect, "error");
  assert.equal(app.modalTab, "studies");
  assert.equal(app.modalStudies.length, 4);
  assert.equal(new Set(app.modalStudies.map((s) => s.key)).size, 4);
  assert.ok(app.modalStudies.every((s) => s.active.tier === "full"));
  const first = app.modalStudies[0];
  assert.match(await created.mock.calls[0].arguments[0].text(), /cached preview/);
  assert.equal(fetch.mock.calls.length, 5, "one manifest GET and one GET per displayed asset");
  assert.ok(fetch.mock.calls.every((call) => call.arguments[1].redirect === "error" && call.arguments[1].mode === "same-origin"));
  fetch.mock.mockImplementation(async (url) => url === first.active.primary
    ? new Response("missing", { status: 404 }) : publishedResponse(payload(), url));
  await app.setCardReport(first.key, "eeg/light.html");
  assert.deepEqual(app.modalStudies.map((s) => s.active.tier), ["light", "full", "full", "full"]);
  assert.equal(app.modalStudies[0].preview.error, true);
  assert.equal(app.modalStudies[0].preview.image, null);
  assert.equal(app.modalStudies[0].active.report, "eeg/light.html");
  assert.equal(revoked.mock.calls[0].arguments[0], first.preview.image);
  assert.equal(app.studyListUrl, `index.html?study=${encodeURIComponent(name)}`);
  app.close();
  assert.equal(revoked.mock.calls.length, 4);
  assert.deepEqual(app.cardPreviews, {});
  assert.equal(app.selectedStudy, name);
  assert.equal(app.modalOpen, false);
  app.selectStudy(null);
  assert.equal(app.modalStudies.length, 0);
});

test("loading failure is not empty; refresh keeps last good content and selects new published URLs", async (t) => {
  site(t);
  const fetch = t.mock.method(globalThis, "fetch", async () => { throw new Error("offline"); });
  const app = studyPreviewApp();
  app.selectStudy(name);
  await app.openStudy();
  assert.equal(app.previewLoading, false);
  assert.equal(app.previewLoaded, false);
  assert.match(app.previewError, /Could not load/);
  fetch.mock.mockImplementation(async (url) => publishedResponse(payload(), url));
  await app.refreshStudy();
  assert.equal(app.previewLoaded, true);
  await showCards(app);
  const report = app.modalStudies[0].active.report;
  fetch.mock.mockImplementation(async () => new Response("denied", { status: 403 }));
  await app.refreshStudy();
  assert.match(app.previewError, /last successfully loaded/);
  assert.equal(app.modalStudies[0].active.report, report);
  const latest = payload();
  latest.cells[0].studies[0].reports[0].report = "eeg/new-published.html";
  latest.cells[0].studies[0].reports[0].primary = null;
  fetch.mock.mockImplementation(async (url) => publishedResponse(latest, url));
  await app.refreshStudy();
  assert.equal(app.modalStudies[0].active.report, "eeg/new-published.html");
  assert.equal(app.modalStudies[0].active.primary, null);
  fetch.mock.mockImplementation(async () => new Response(JSON.stringify({ meta, cells: [] })));
  await app.refreshStudy();
  assert.equal(app.previewError, "");
  assert.equal(app.previewLoaded, true);
  assert.deepEqual(app.modalStudies, []);
});

test("preview URLs preserve encoded cache names and refuse decoded unsafe paths", async (t) => {
  site(t);
  const data = { meta, cells: [{ device: "EEG", task: "Image", studies: [card("eeg")] }] };
  const fetch = publish(t, data);
  const app = studyPreviewApp();
  app.selectStudy(name);
  await app.openStudy();
  await showCards(app);
  assert.equal(app.modalStudies[0].active.primary, "_cache/name=eeg/plot%20one.svg");
  const bad = [
    "https://other.example/plot.svg", "../plot.svg", "a/../plot.svg",
    "_cache/plot.json", "_cache/plot.svg?size=full", "_cache/plot.svg#detail",
    "_cache/notes.html", "_cache/a%20b/plot%broken.svg",
    "_cache/name=cohort%2Fgroup/plot.svg", "_cache/name=a%2520b/plot.svg",
  ];
  for (const primary of bad) {
    data.cells[0].studies[0].reports[0].primary = primary;
    await app.refreshStudy();
    assert.equal(app.previewError, "", primary);
    assert.equal(app.modalStudies[0].active.primary, null, primary);
    assert.equal(app.modalStudies[0].active.report, "eeg/full.html", primary);
  }
  data.cells[0].studies[0].reports[0].report = "a/%2fsecret.html";
  await app.refreshStudy();
  assert.match(app.previewError, /Could not load/);
  assert.equal(app.modalStudies[0].active.report, "eeg/full.html");
  fetch.mock.mockImplementation(async () => new Response("{}"));
  await app.refreshStudy();
  assert.match(app.previewError, /Could not load/);
});

test("embedded and polled previews apply the same collection policy", async (t) => {
  site(t);
  const originalDocument = globalThis.document;
  globalThis.document = { hidden: false };
  t.after(() => { globalThis.document = originalDocument; });
  const data = payload();
  const cell = data.cells[0];
  const report = cell.studies[0].reports[0];
  report.report = "north wing/Study%20%23%20%CE%B1.html";
  report.primary = "figures/name=a%20%26%20b/decoding.html";
  report.primary_kind = "image";
  cell.spatial = {
    "": { url: "_overview/0123456789abcdef.svg", kind: "html" },
    full: { url: "other/0123456789abcdef.html", kind: "html" },
  };
  const app = indexApp(data.cells, meta, {}, false, false, true);
  app._schedulePoll = () => {};
  t.after(() => app.destroy());
  assert.deepEqual(app.cells[0].studies[0].reports[0], {
    ...report, report: "north%20wing/Study%20%23%20%CE%B1.html", primary_kind: "html",
  });
  assert.deepEqual(app.cells[0].spatial, {
    "": { url: "_overview/0123456789abcdef.svg", kind: "image" },
  });
  const olderShell = indexApp(data.cells, meta, {});
  assert.equal(olderShell.cells[0].studies[0].reports[0].primary, null);
  const embedded = app.cells;
  const fetch = t.mock.method(globalThis, "fetch", async () =>
    new Response(JSON.stringify(data), { headers: { ETag: '"good"' } }));
  await app._poll();
  assert.deepEqual(app.cells, embedded);
  assert.equal(fetch.mock.calls[0].arguments[1].redirect, "error");
  assert.equal(fetch.mock.calls[0].arguments[1].mode, "same-origin");
  const lastGood = app.cells;
  fetch.mock.mockImplementation(async () => new Response(null, { status: 304 }));
  await app._poll();
  assert.equal(fetch.mock.calls[1].arguments[1].headers["If-None-Match"], '"good"');
  assert.equal(app.cells, lastGood);
  fetch.mock.mockImplementation(async () => new Response(JSON.stringify({ cells: false, meta }), {
    headers: { ETag: '"bad"' },
  }));
  await app._poll();
  assert.equal(app.cells, lastGood);
  assert.equal(app._pollEtag, '"good"');
  assert.equal(app._pollFailures, 1);
});

test("HTML preview fetch handles 404/redirects and tier cancellation without a second navigation", async (t) => {
  site(t);
  const html = '<!doctype html><html><head><link rel="stylesheet" href="style.css"><script type="module" src="./plot.js"></script><script src="https://cdn.example/runtime.js"></script></head><body>cached HTML</body></html>';
  const reports = [
    { tier: "full", report: "cached/full.html", primary: "_cache/cached%20%26%20lab/decoding.html", primary_kind: "image" },
    { tier: "light", report: "cached/light.html", primary: "_cache/cached/light.svg" },
  ];
  const data = { meta, cells: [{ device: "EEG", task: "Image", studies: [card("cached", name, { reports })] }] };
  let htmlStatus = 404;
  let complete;
  let deferImage = true;
  const fetch = t.mock.method(globalThis, "fetch", async (url) => {
    if (url === "index.manifest.json") return publishedResponse(data, url);
    if (url === reports[0].primary) return new Response(html, { status: htmlStatus });
    if (deferImage) return new Promise((resolve) => { complete = resolve; });
    return publishedResponse(data, url);
  });
  const created = t.mock.method(URL, "createObjectURL");
  const revoked = t.mock.method(URL, "revokeObjectURL");
  const app = studyPreviewApp(true);
  t.after(() => app.destroy());
  app.selectStudy(name);
  await app.openStudy();
  assert.equal(app.modalStudies[0].preview, undefined);
  await showCards(app);
  const key = app.modalStudies[0].key;
  assert.equal(app.modalStudies[0].preview.error, true);
  assert.equal(app.modalStudies[0].preview.html, null);
  assert.equal(app.modalStudies[0].active.report, reports[0].report);
  assert.deepEqual(fetch.mock.calls.map((call) => call.arguments[0]), ["index.manifest.json", reports[0].primary]);
  htmlStatus = 302;
  await app.syncStudyPreviews();
  assert.equal(app.modalStudies[0].preview.error, true);
  assert.ok(fetch.mock.calls.every((call) => call.arguments[1].redirect === "error" && call.arguments[1].mode === "same-origin"));
  htmlStatus = 200;
  await app.syncStudyPreviews();
  assert.equal(app.modalStudies[0].preview.html, html);
  assert.equal(app.modalStudies[0].preview.original, reports[0].primary);
  assert.equal(app.modalStudies[0].preview.image, null);
  assert.ok(app.previewDocument(app.modalStudies[0].preview).startsWith(
    '<!doctype html><base href="https://reports.example/_cache/cached%20%26%20lab/decoding.html" target="_self">',
  ));
  const switching = app.setCardReport(key, reports[1].report);
  const signal = fetch.mock.calls.at(-1).arguments[1].signal;
  await app.setCardReport(key, reports[0].report);
  assert.equal(signal.aborted, true);
  complete(publishedResponse(data, reports[1].primary));
  await switching;
  assert.equal(app.modalStudies[0].preview.html, html);
  assert.equal(created.mock.calls.length, 0, "late canceled responses cannot allocate blob URLs");
  deferImage = false;
  await app.setCardReport(key, reports[1].report);
  const image = app.modalStudies[0].preview.image;
  assert.match(image, /^blob:/);
  app.destroy();
  assert.deepEqual(app.cardPreviews, {});
  assert.equal(revoked.mock.calls[0].arguments[0], image);
  assert.equal(app.selectedStudy, name);
});

test("closing or changing study cancels an in-flight request without reopening the modal", async (t) => {
  site(t);
  let complete;
  const fetch = t.mock.method(globalThis, "fetch", () => new Promise((resolve) => { complete = resolve; }));
  const app = studyPreviewApp();
  app.selectStudy(name);
  const loading = app.openStudy();
  assert.equal(app.previewLoading, true);
  const signal = fetch.mock.calls[0].arguments[1].signal;
  app.selectStudy("Different");
  assert.equal(signal.aborted, true);
  assert.equal(app.previewLoading, false);
  complete(new Response(JSON.stringify(payload())));
  await loading;
  assert.equal(app.modalOpen, false);
  assert.equal(app.previewLoaded, false);
  assert.deepEqual(app.modalStudies, []);
  assert.equal(app.previewError, "");

  fetch.mock.mockImplementation((_url, { signal }) => new Promise((_resolve, reject) => {
    signal.addEventListener("abort", () => reject(new Error("timeout")));
  }));
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const timedOut = app.openStudy();
  t.mock.timers.tick(10000);
  await timedOut;
  assert.equal(app.previewLoading, false);
  assert.match(app.previewError, /Could not load/);
});
