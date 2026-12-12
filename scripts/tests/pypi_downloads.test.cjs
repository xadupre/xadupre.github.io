const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {test} = require("node:test");

const page = fs.readFileSync(
  path.join(__dirname, "../../dashboard/pypi-downloads.html"), "utf8");
const script = page.match(/<script>([\s\S]*?)<\/script[^>]*>/i)[1].split("\nloadChartJs()")[0];
const root = "https://raw.githubusercontent.com/xadupre/_public_data/main/";

function dashboard(response) {
  class Element {
    constructor() { this.children = []; this.style = {}; this.textContent = ""; }
    appendChild(child) { this.children.push(child); return child; }
    getContext() { return this; }
  }
  const charts = [];
  const requests = [];
  const container = new Element();
  const context = vm.createContext({
    document: {
      getElementById: () => container,
      createElement: () => new Element(),
    },
    fetch: async url => { requests.push(url); return response; },
    Chart: class { constructor(canvas, config) { charts.push(config); } },
  });
  vm.runInContext(script, context);
  return {context, requests, charts, container};
}

test("vLLM and SGLang charts load their own CSV from _public_data", async () => {
  const data = dashboard({
    ok: true, status: 200,
    text: async () => "date,last_day,last_week,last_month\n2026-12-03,1,7,30\n",
  });
  const packages = vm.runInContext("PACKAGES", data.context)
    .filter(name => name === "vllm" || name === "sglang");
  await Promise.all(packages.map(name => data.context.renderPackage(name)));
  assert.deepEqual(data.requests.sort(), [
    root + "sglang/downloads.csv", root + "vllm/downloads.csv",
  ]);
  assert.equal(data.charts.length, 2);
  for (const chart of data.charts) {
    assert.equal(chart.data.datasets[0].data[0].y, 1);
  }
  for (const wrap of data.container.children) {
    assert.match(wrap.children[1].textContent, /1 observation/);
  }
});

test("missing and failed package data stay visible", async () => {
  for (const [status, message] of [
    [404, /no data recorded yet/],
    [503, /failed to load: HTTP 503/],
  ]) {
    const data = dashboard({ok: false, status});
    await data.context.renderPackage("onnx");
    assert.deepEqual(data.requests, [root + "onnx/downloads.csv"]);
    assert.equal(data.charts.length, 0);
    assert.match(data.container.children[0].children[1].textContent, message);
  }
});
