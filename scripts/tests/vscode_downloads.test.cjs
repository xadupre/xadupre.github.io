const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {test} = require("node:test");

const source = fs.readFileSync(
  path.join(__dirname, "../../assets/vscode-downloads.js"), "utf8");

function browser(response) {
  function element() {
    return {
      children: [], textContent: "", hidden: true, dataset: {}, listeners: {},
      appendChild(child) { this.children.push(child); },
      setAttribute() {},
      addEventListener(name, listener) { this.listeners[name] = listener; },
    };
  }
  const elements = Object.fromEntries(
    ["message", "updated", "projects", "content", "filter"].map(id => [id, element()]));
  const charts = [];
  const context = vm.createContext({
    document: {
      getElementById: id => elements[id],
      createElement: element,
    },
    fetch: async url => {
      assert.equal(url, "https://raw.githubusercontent.com/xadupre/_public_data/main/vscode-downloads.json");
      return response;
    },
    Chart: function (canvas, config) { charts.push(config); },
  });
  vm.runInContext(source, context);
  context.window = {loadChartJs: async () => {}};
  return {context, elements, charts};
}

test("period changes require exact baselines and preserve zeros, decreases and gaps", () => {
  const {context} = browser({});
  const history = [
    {date: "2025-12-02", installs: {id: 5}},
    {date: "2025-12-25", installs: {id: 10}},
    {date: "2025-12-31", installs: {id: 12}},
    {date: "2026-01-01", installs: {id: 10}},
    {date: "2026-01-03", installs: {id: 0}},
    {date: "2026-01-04", installs: {id: 0}},
    {date: "2026-01-05", installs: {id: "3"}},
    {date: "2026-01-06", installs: {}},
  ];
  const series = context.installSeries(history, "id");
  function change(date, days) {
    return context.installChanges(series, days).find(p => p.x === date).y;
  }
  assert.equal(change("2025-12-02", 1), null);
  assert.equal(change("2026-01-01", 1), -2);
  assert.equal(change("2026-01-01", 7), 0);
  assert.equal(change("2026-01-01", 30), 5);
  assert.equal(change("2026-01-02", 1), null);
  assert.equal(change("2026-01-03", 1), null);
  assert.equal(change("2026-01-04", 1), 0);
  assert.equal(change("2026-01-05", 1), null);
  assert.equal(change("2026-01-06", 1), null);
  assert.equal(context.installSeries([], "id").length, 0);
  assert.equal(context.formatInstalls(null), "n/a");
  assert.equal(context.formatInstalls(0), "0");
});

test("each extension renders three curves, totals, Marketplace link and filter", async () => {
  const extensions = [
    {id: "Owner.first", name: "First", category: "ONNX"},
    {id: "other.second", name: "Second", category: "LLM"},
  ];
  const history = Array.from({length: 31}, (_, index) => ({
    date: new Date(Date.UTC(2026, 0, index + 1)).toISOString().slice(0, 10),
    installs: {"Owner.first": 10 + index, "other.second": 0},
  }));
  const {context, elements, charts} = browser({
    ok: true, json: async () => ({extensions, history, updated_at: "2026-01-31T07:00:00Z"}),
  });
  await context.loadExtensionDownloads();
  assert.equal(elements.message.textContent, "");
  assert.equal(elements.content.hidden, false);
  assert.equal(elements.projects.children.length, 2);
  const first = elements.projects.children[0];
  assert.equal(first.children[0].children[0].href,
    "https://marketplace.visualstudio.com/items?itemName=Owner.first");
  assert.match(first.children[2].textContent, /Total installs: 40/);
  assert.match(first.children[2].textContent, /Daily \(1 day\): 1/);
  assert.match(first.children[2].textContent, /Weekly \(7 days\): 7/);
  assert.match(first.children[2].textContent, /Monthly \(30 days\): 30/);
  assert.equal(charts.length, 2);
  assert.equal(charts[0].data.datasets.length, 3);
  assert.deepEqual(Array.from(charts[0].data.datasets, d => d.data[30].y), [1, 7, 30]);
  assert.ok(charts[0].data.datasets.every(d => d.spanGaps === false));
  elements.filter.listeners.input({target: {value: "  owner  "}});
  assert.equal(elements.projects.children[0].hidden, false);
  assert.equal(elements.projects.children[1].hidden, true);
  elements.filter.listeners.input({target: {value: ""}});
  assert.ok(elements.projects.children.every(section => !section.hidden));
});

test("first collection shows real totals, unknown periods and a baseline hint", async () => {
  const {context, elements, charts} = browser({
    ok: true, json: async () => ({
      extensions: [{id: "a.b", name: "New", category: "ONNX"}],
      history: [{date: "2026-11-16", installs: {"a.b": 0}}],
    }),
  });
  await context.loadExtensionDownloads();
  const project = elements.projects.children[0];
  assert.match(project.children[2].textContent, /Total installs: 0/);
  assert.match(project.children[2].textContent, /Monthly \(30 days\): n\/a/);
  assert.match(project.children[3].textContent, /Waiting for a baseline/);
  assert.ok(charts[0].data.datasets.every(d => d.data[0].y === null));
});

test("missing and failed data are explicit errors, not empty successful charts", async () => {
  for (const response of [
    {status: 404},
    {status: 503, ok: false},
    {ok: true, json: async () => ({history: [], extensions: []})},
    {ok: true, json: async () => { throw new Error("Invalid JSON"); }},
  ]) {
    const {context, elements, charts} = browser(response);
    await context.loadExtensionDownloads();
    assert.equal(elements.message.className, "error");
    assert.ok(elements.message.textContent.length);
    if (response.status === 404) assert.match(elements.message.textContent, /first collection/);
    assert.equal(elements.content.hidden, true);
    assert.equal(charts.length, 0);
  }
});

test("unpublished Marketplace counters remain unknown with an explanation", async () => {
  const {context, elements, charts} = browser({
    ok: true, json: async () => ({
      extensions: [{id: "a.b", name: "New", category: "ONNX"}],
      history: [{date: "2026-11-16", installs: {"a.b": null}}],
    }),
  });
  await context.loadExtensionDownloads();
  const project = elements.projects.children[0];
  assert.match(project.children[2].textContent, /Total installs: n\/a/);
  assert.match(project.children[3].textContent, /not published an install counter/);
  assert.ok(charts[0].data.datasets.every(d => d.data[0].y === null));
});
