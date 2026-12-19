const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");
const source = path.join(__dirname, "../../assets/model-benchmark.js");
const { flatten, selectRows, speedupFor, threadSpeedupFor, datasets, latestRows } = require(source);

function run(id, date, machine = "CPU A", hash = "abc12345") {
  return {
    run_id: id, date, machine,
    versions: { onnx: "1.2", "onnx-light": "0.3" },
    protocol: { repeats: 3, warmup: 1 },
    models: { small: fixture(4, hash) },
    results: [
      { operation: "shape-inference", backend: "onnx", status: "ok", median: 0.02, avg: 0.03, min: 0.01, max: 0.04, samples: [0.01, 0.02, 0.04] },
      { operation: "shape-inference", backend: "onnx-light", status: "ok", median: 0.005, avg: 0.006, min: 0.004, max: 0.008, samples: [0.004, 0.005, 0.008] },
      { operation: "optimize", backend: "onnx", status: "unsupported", reason: "No equivalent native ONNX API" },
      { operation: "optimize", backend: "onnx-light", status: "ok", median: 0.01, avg: 0.01, min: 0.01, max: 0.01, samples: [0.01] },
    ].map(row => ({ scenario: "small", files: 0, threads: 1, ...row })),
  };
}

function fixture(weight_mib, sha256) {
  const inputs = Object.fromEntries(["inline.onnx", "external.onnx", "external.onnx.data"]
    .map(name => [name, { sha256 }]));
  return { weight_mib, inputs };
}

const history = runs => ({ schema_version: 2, runs });
const filters = { scenario: "small", operation: "shape-inference", machine: "" };

test("speedups use the same run, scenario, operation and selected statistic", () => {
  const first = run("first", "2026-01-01");
  const second = run("second", "2026-01-02");
  second.results[0].median = 0.1;
  const rows = selectRows(flatten(history([second, first])), filters);
  assert.equal(speedupFor(rows, rows[1], "median"), 4);
  assert.equal(speedupFor(rows, rows[3], "median"), 20);
  assert.equal(speedupFor(rows, rows[1], "avg"), 5);
  assert.equal(speedupFor(rows.filter(row => row.backend !== "onnx"), rows[1], "median"), null);
  const changedScenario = { ...rows[1], scenario: "other" };
  assert.equal(speedupFor(rows, changedScenario, "median"), null);
});

test("unsupported cases are visible in tables but never zero timings or speedups", () => {
  const rows = selectRows(flatten(history([run("first", "2026-01-01")])), { ...filters, operation: "optimize" });
  assert.equal(rows.length, 2);
  assert.equal(latestRows(rows).length, 2);
  assert.equal(datasets(rows, "median", null).length, 1);
  assert.equal(datasets(rows, "median", speedupFor).length, 0);
  assert.equal(speedupFor(rows, rows[0], "median"), null);
});

test("speedups never borrow a baseline from a different thread count or file layout", () => {
  const shot = run("file-modes", "2026-01-01");
  const [onnx, light] = shot.results;
  shot.results = [
    { ...onnx, operation: "read-model", files: 1 },
    { ...light, operation: "read-model", files: 1, threads: 4 },
    { ...light, operation: "read-model", files: 2 },
    { ...light, operation: "read-model", files: 1 },
  ];
  const rows = flatten(history([shot]));
  assert.equal(speedupFor(rows, rows[1], "median"), null);
  assert.equal(speedupFor(rows, rows[2], "median"), null);
  assert.equal(speedupFor(rows, rows[3], "median"), 4);
});

test("thread speedup requires a successful matching onnx-light one-thread baseline", () => {
  const [base] = flatten(history([run("first", "2026-01-01")])).filter(row => row.backend === "onnx-light");
  const single = { ...base, operation: "read-model", files: 1, median: 0.02, avg: 0.03 };
  const parallel = { ...single, threads: 4, median: 0.005, avg: 0.01 };
  assert.equal(threadSpeedupFor([single, parallel], parallel, "median"), 4);
  assert.equal(threadSpeedupFor([single, parallel], parallel, "avg"), 3);
  for (const mismatch of [
    { run: { ...single.run } }, { files: 2 }, { scenario: "large" }, { operation: "write-model" },
    { backend: "onnx" }, { status: "unsupported" },
  ]) {
    assert.equal(threadSpeedupFor([{ ...single, ...mismatch }, parallel], parallel, "median"), null);
  }
  assert.equal(threadSpeedupFor([single, parallel], single, "median"), null);
  assert.equal(threadSpeedupFor([single], { ...parallel, status: "unsupported" }, "median"), null);
});

test("history is sorted, converted to milliseconds and split by machine/input revision", () => {
  const rows = selectRows(flatten(history([
    run("late", "2026-01-04"),
    run("other-machine", "2026-01-02", "CPU B"),
    run("early", "2026-01-01"),
    run("changed-model", "2026-01-03", "CPU A", "def67890"),
  ])), filters);
  const series = datasets(rows, "median", null);
  assert.equal(series.length, 6);
  assert.equal(series[0].data[0].y, 20);
  assert.equal(series[0].data[1].runId, "late");
  assert.deepEqual(series[0].borderDash, [2, 3]);
  assert.deepEqual(series[1].borderDash, []);
  assert.equal(latestRows(rows).length, 4);
  const selected = selectRows(rows, { ...filters, machine: "CPU B" });
  assert.equal(selected.length, 2);
  assert.equal(latestRows(selected)[0].run.run_id, "other-machine");
});

test("malformed history and invalid timings fail explicitly", () => {
  assert.throws(() => flatten({ schema_version: 1, runs: [] }), /format/);
  assert.deepEqual(flatten(history([])), []);
  for (const value of [0, -1, null, NaN, Infinity, "0.1"]) {
    const snapshot = run("bad", "2026-01-01");
    snapshot.results[0].median = value;
    assert.throws(() => flatten(history([snapshot])), /timing/);
  }
  const snapshot = run("bad", "not a date");
  assert.throws(() => flatten(history([snapshot])), /run/);
});

class Element {
  constructor(tag = "", value = "") {
    this.tagName = tag;
    this.value = value;
    this.children = [];
    this.textContent = "";
    this.className = "";
    this.hidden = false;
    this.listeners = {};
    this.attributes = {};
  }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren() { this.children = []; }
  addEventListener(event, callback) { this.listeners[event] = callback; }
  setAttribute(name, value) { this.attributes[name] = value; }
  findAll(predicate) {
    return this.children.flatMap(child => [...(predicate(child) ? [child] : []), ...child.findAll(predicate)]);
  }
}

async function browser(response, bySize = false) {
  const ids = [bySize ? "version" : "scenario", "machine", "metric", "message", "results", "operations", "scenario-info"];
  const elements = Object.fromEntries(ids.map(id => [id, new Element()]));
  elements.metric.value = "median";
  const charts = [];
  class Chart {
    constructor(canvas, options) { this.canvas = canvas; this.options = options; charts.push(this); }
    destroy() { this.destroyed = true; }
    resetZoom() { this.reset = true; }
  }
  vm.runInNewContext(fs.readFileSync(source, "utf8"), {
    document: {
      getElementById: id => elements[id],
      createElement: tag => new Element(tag),
    },
    fetch: async () => response,
    loadChartJs: async () => {},
    Chart,
    console: { error() {} },
  });
  await new Promise(resolve => setImmediate(resolve));
  return { elements, charts };
}

const section = (elements, operation) =>
  elements.operations.children.find(child => child.id === `operation-${operation}`);
const tableRows = node => node.findAll(child => child.className === "latest")[0].children;

test("page renders every operation on one page, changes filters and resets zoom", async () => {
  const { elements, charts } = await browser({
    ok: true, json: async () => history([run("first", "2026-01-01")]),
  });
  assert.equal(elements.message.textContent, "");
  assert.equal(elements.results.hidden, false);
  assert.deepEqual(elements.operations.children.map(child => child.id),
    ["operation-shape-inference", "operation-optimize"]);
  assert.equal(charts.length, 4);
  const shape = tableRows(section(elements, "shape-inference"));
  assert.equal(shape.length, 2);
  assert.equal(shape[0].children[2].textContent, "20.000");
  assert.equal(shape[1].children[3].textContent, "4.00\u00d7");
  const optimize = section(elements, "optimize");
  assert.match(tableRows(optimize)[0].children[2].textContent, /Unsupported/);
  assert.match(optimize.findAll(child => child.className === "hint speedup-note")[0].textContent,
    /No native ONNX equivalent/);
  assert.equal(charts[3].options.data.datasets.length, 0);
  charts[0].canvas.listeners.dblclick();
  assert.equal(charts[0].reset, true);
  elements.metric.value = "avg";
  elements.metric.listeners.change();
  assert.equal(charts.length, 8);
  assert.ok(charts.slice(0, 4).every(chart => chart.destroyed));
  assert.equal(tableRows(section(elements, "shape-inference"))[1].children[3].textContent, "5.00\u00d7");
  elements.machine.value = "missing";
  elements.machine.listeners.change();
  assert.equal(elements.results.hidden, true);
  assert.match(elements.message.textContent, /No measurements/);
});

test("history defaults to the largest case and can display all sizes", async () => {
  const first = run("first", "2026-01-01");
  const second = run("second", "2026-01-02");
  function addBuild(snapshot, scenario, mib, lightMedian) {
    snapshot.models[scenario] = fixture(mib, scenario);
    snapshot.results.push(...snapshot.results.slice(0, 2).map(row => ({
      ...row, scenario, operation: "build-model",
      median: row.backend === "onnx-light" ? lightMedian : row.median,
    })));
  }
  addBuild(first, "medium", 64, 0.003);
  addBuild(first, "large", 640, 0.007);
  addBuild(second, "large", 640, 0.008);
  const { elements, charts } = await browser({
    ok: true, json: async () => history([first, second]),
  });
  assert.equal(elements.scenario.value, "large");
  assert.equal(tableRows(section(elements, "build-model")).length, 2);
  elements.scenario.value = "";
  elements.scenario.listeners.change();
  const build = section(elements, "build-model");
  const [canvas] = build.findAll(child => child.tagName === "canvas");
  const { datasets: timings } = charts.find(chart => chart.canvas === canvas).options.data;
  assert.deepEqual(Array.from(timings, series => [series.label.split(" / ")[0], series.data.length]), [
    ["64 MiB", 1], ["64 MiB", 1], ["640 MiB", 2], ["640 MiB", 2],
  ]);
  const measured = tableRows(build).map(row => row.children.slice(0, 4).map(cell => cell.textContent));
  assert.deepEqual(measured.filter(row => row[1] === "onnx-light"), [
    ["64 MiB", "onnx-light", "3.0000", "6.67\u00d7"],
    ["640 MiB", "onnx-light", "8.0000", "2.50\u00d7"],
  ]);

  elements.scenario.value = "small";
  elements.scenario.listeners.change();
  assert.equal(section(elements, "build-model"), undefined);
  assert.ok(section(elements, "shape-inference"));
  assert.match(elements["scenario-info"].textContent, /4 MiB/);
});

test("scaling uses one complete run per selected release and sorts by real weight size", async () => {
  const old = run("old", "2026-01-01");
  const otherMachine = run("same-release-old-run", "2026-01-02", "CPU B");
  const latest = run("latest", "2026-01-03");
  old.versions["onnx-light"] = "0.2";
  latest.models.large = fixture(640, "large");
  latest.results.unshift(...latest.results.slice(0, 2).map(row => ({ ...row, scenario: "large" })));
  const { elements, charts } = await browser({
    ok: true, json: async () => history([latest, otherMachine, old]),
  }, true);
  assert.equal(elements.version.value, "0.3");
  assert.equal(charts[0].options.options.scales.x.type, "logarithmic");
  assert.deepEqual(Array.from(charts[0].options.data.datasets[0].data, p => [p.x, p.runId]),
    [[4, "latest"], [640, "latest"]]);
  elements.version.value = "0.2";
  elements.version.listeners.change();
  const current = charts.find(chart => !chart.destroyed);
  assert.deepEqual(Array.from(current.options.data.datasets[0].data, p => [p.x, p.runId]), [[4, "old"]]);
});

test("both pages chart thread speedups and show them beside the four-thread timings", async () => {
  const old = run("old", "2026-01-01");
  const latest = run("latest", "2026-01-02");
  const mode = { ...latest.results[1], operation: "read-model", files: 1 };
  old.results.push({ ...mode, median: 0.1 });
  latest.results.push(
    { ...mode, median: 0.02, avg: 0.03 },
    { ...mode, threads: 4, median: 0.005, avg: 0.01 },
    { ...mode, files: 2, median: 0.01 },
    { ...mode, files: 2, threads: 4, median: 0.02 },
  );
  for (const bySize of [false, true]) {
    const { elements, charts } = await browser({
      ok: true, json: async () => history([latest, old]),
    }, bySize);
    const read = section(elements, "read-model");
    const threadChart = charts.find(chart =>
      chart.canvas.attributes["aria-label"] === "Read ModelProto from file onnx-light speedup from one to four threads");
    assert.match(threadChart.options.options.scales.y.title.text, /1-thread time \/ 4-thread time/);
    const series = threadChart.options.data.datasets;
    assert.deepEqual(Array.from(series, s => s.label.match(/\d files?/)[0]), ["1 file", "2 files"]);
    assert.deepEqual(Array.from(series, s => Array.from(s.data, p => [p.x, p.y, p.runId])), [
      [[bySize ? 4 : Date.parse(latest.date), 4, "latest"]],
      [[bySize ? 4 : Date.parse(latest.date), 0.5, "latest"]],
    ]);
    assert.deepEqual(tableRows(read).map(row => row.children[4].textContent),
      ["\u2014", "4.00\u00d7", "\u2014", "0.50\u00d7"]);
    elements.metric.value = "avg";
    elements.metric.listeners.change();
    assert.equal(tableRows(section(elements, "read-model"))[1].children[4].textContent, "3.00\u00d7");
  }
});

test("empty, malformed and unavailable data show an error instead of charts", async () => {
  for (const response of [
    { ok: false, status: 404 },
    { ok: true, json: async () => history([]) },
    { ok: true, json: async () => ({}) },
    { ok: true, json: async () => { throw new Error("Invalid JSON"); } },
  ]) {
    const { elements, charts } = await browser(response);
    assert.equal(elements.results.hidden, true);
    assert.ok(elements.message.textContent);
    assert.equal(charts.length, 0);
  }
});
