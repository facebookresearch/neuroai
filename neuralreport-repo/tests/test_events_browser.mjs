// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

import assert from "node:assert/strict";
import { test } from "node:test";
import { eventsBrowser } from "../neuralreport/static/events_browser.js";
import { figureSwitch } from "../neuralreport/static/figure_switch.js";

const element = () => ({
  children: [],
  style: {},
  append(child) { this.children.push(child); child.parentElement = this; },
  replaceChildren(...children) {
    this.children = [];
    for (const child of children) this.append(child);
  },
});

test("Events displays plain text while keeping literal field access and search", (t) => {
  let options;
  let plot;
  globalThis.document = { createElement: element };
  globalThis.window = {
    Plotly: { react: (_target, traces, layout) => { plot = { traces, layout }; } },
    DataTable: function (_table, config) {
      options = config;
      return { on() {}, draw() {} };
    },
  };
  t.after(() => {
    delete globalThis.document;
    delete globalThis.window;
  });
  const originalTable = element();
  const host = element();
  host.append(originalTable);
  const browser = eventsBrowser();
  browser.$refs = { table: originalTable };
  browser._buildSlider = browser._syncSelect = () => {};
  const text = "A & Né < B";
  browser.render({
    xr: [0, 1],
    colors: {},
    colmeta: [{ name: "label.raw", title: "Label & notes" }, { name: "start", title: "Start", numeric: true }],
    rows: [{ "label.raw": text, start: 0.5 }],
  });
  const [label, start] = options.columns;
  assert.equal(label.data(options.data[0]), text);
  assert.equal(host.children[0].children[0].children[0].children[0].textContent, "Label & notes");
  assert.equal(label.title, undefined);
  assert.equal(label.render(text, "display"), "A &amp; Né &lt; B");
  assert.equal(label.render(text, "filter"), text);
  assert.equal(label.render(text, "sort"), text);
  const long = `${"é".repeat(19)}& rest`;
  assert.equal(label.render(long, "display"), `<span title="${"é".repeat(19)}&amp; rest">${"é".repeat(19)}&amp;…</span>`);
  assert.equal(start.render(0.5, "sort"), 0.5);
  assert.equal(start.render(0.5, "display"), "0.500");
  browser.payload.allTypes = [text];
  browser._plotRows([{ type: text, start: 0.5, duration: 1, _label: text }]);
  assert.deepEqual(plot.traces[0].y, [text]);
  assert.deepEqual(plot.traces[0].text, ["A &amp; Né &lt; B"]);
  assert.deepEqual(plot.layout.yaxis.ticktext, ["A &amp; Né &lt; B"]);
});

test("Events rebuilds the table across A → B → A after the original ref is lost", (t) => {
  const original = element();
  const host = element();
  host.append(original);
  const widget = eventsBrowser();
  widget.$refs = { table: original };
  widget._buildSlider = widget._syncSelect = () => {};
  const tables = new Set();
  let active;
  globalThis.document = { createElement: element };
  globalThis.window = {
    DataTable: function (table, config) {
      assert.equal(active, undefined, "destroy the previous table before initializing");
      assert.equal(table.parentElement, host);
      assert.equal(tables.has(table), false);
      tables.add(table);
      const api = {
        on() {},
        draw() {},
        destroy() {
          assert.equal(this, api, "DataTables needs the original API object");
          active = undefined;
          delete widget.$refs.table;
        },
      };
      active = { api, table, config };
      return api;
    },
  };
  t.after(() => {
    delete globalThis.document;
    delete globalThis.window;
  });
  // Mimic Alpine wrapping a third-party object stored on reactive state.
  const browser = new Proxy(widget, {
    set(target, name, value) {
      target[name] = name === "_dt" && value ? new Proxy(value, {}) : value;
      return true;
    },
  });
  for (const [name, start] of [["A", 0.25], ["B", 0.75], ["A", 0.25]]) {
    browser.render({ xr: [0, 1], colmeta: [{ name: "start" }], rows: [{ name, start }] });
    assert.deepEqual(active.config.data, [{ name, start }]);
    assert.deepEqual(host.children, [active.table]);
  }
  assert.equal(tables.size, 3);
  browser.destroy();
  assert.equal(active, undefined);
});

test("figure switches encode filenames and keep sources local", async (t) => {
  const target = {};
  const toolbar = new Map();
  globalThis.document = {
    getElementById: (id) => id === "frame" ? target : { setAttribute: (k, v) => toolbar.set(k, v) },
  };
  t.after(() => { delete globalThis.document; });
  const cfg = { base: "../_cache/map%20set", swapTarget: "frame", swapExt: ".html", dlBtn: "dl" };
  figureSwitch(cfg).swap("Pôle #1");
  assert.equal(target.src, "../_cache/map%20set/P%C3%B4le%20%231.html");
  assert.equal(toolbar.get("data-src"), "../_cache/map%20set/P%C3%B4le%20%231.svg");
  assert.equal(toolbar.get("data-filename"), "Pôle #1.svg");
  figureSwitch(cfg).swap("Raw%20label");
  assert.equal(target.src, "../_cache/map%20set/P%C3%B4le%20%231.html");
  assert.equal(toolbar.get("data-filename"), "Pôle #1.svg");
  const browser = eventsBrowser({ manifest: { P1: [{ i: 0, url: "https://example.org/events.parquet" }] } });
  await browser.load("P1", 0);
  assert.match(browser.loadingMsg, /invalid local data file URL/);
});

test("task tabs activate local deferred images only", async (t) => {
  const asset = (src) => {
    const attrs = new Map([["data-task-src", src]]);
    return {
      attrs,
      getAttribute: (name) => attrs.get(name),
      setAttribute: (name, value) => attrs.set(name, value),
      removeAttribute: (name) => attrs.delete(name),
    };
  };
  const local = asset("../_cache/Brain%20Map.svg");
  const remote = asset("https://example.org/map.svg");
  const panel = {
    getAttribute: () => "task",
    setAttribute() {},
    querySelectorAll: (selector) => selector === "img[data-task-src]" ? [local, remote] : [],
  };
  const tab = {
    getAttribute: (name) => name === "data-task" ? "task" : null,
    setAttribute() {},
    addEventListener() {},
  };
  const root = {
    querySelector: () => ({ querySelectorAll: () => [tab] }),
    querySelectorAll: () => [panel],
    classList: { add() {} },
    dispatchEvent() {},
  };
  globalThis.document = { querySelectorAll: () => [], addEventListener() {} };
  globalThis.window = { addEventListener() {}, dispatchEvent() {} };
  globalThis.location = { hash: "" };
  globalThis.requestAnimationFrame = () => {};
  t.after(() => {
    for (const key of ["document", "window", "location", "requestAnimationFrame"]) delete globalThis[key];
  });
  const { initTaskTabs } = await import("../neuralreport/static/task_tabs.js");
  initTaskTabs(root);
  assert.deepEqual([...local.attrs], [["src", "../_cache/Brain%20Map.svg"]]);
  assert.deepEqual([...remote.attrs], []);
});
