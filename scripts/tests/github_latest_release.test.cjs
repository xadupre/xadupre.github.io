const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../assets/github-latest-release.js"), "utf8");
const URL = "https://api.github.com/repos/xadupre/onnx-light/releases/latest";

class MemoryStorage {
  constructor() { this.items = new Map(); }
  getItem(key) { return this.items.has(key) ? this.items.get(key) : null; }
  setItem(key, value) { this.items.set(key, String(value)); }
}

function helper(storage, responses) {
  const requests = [];
  const context = vm.createContext({
    AbortSignal,
    JSON,
    Date: {now: () => context.now},
    localStorage: storage,
    fetch: async url => {
      requests.push(url);
      assert.equal(url, URL);
      const response = responses.shift();
      assert.ok(response, `Unexpected request: ${url}`);
      return response;
    },
    now: 0,
  });
  vm.runInContext(source, context);
  return {context, requests};
}

function release(tag) {
  return Response.json({
    tag_name: tag,
    published_at: "2026-12-20T10:00:00Z",
    body: "long release notes",
    assets: [{name: "a.whl", browser_download_url: "https://e.test/a.whl", size: 10}],
  });
}

test("reuses the cached release for a day and keeps only the needed fields", async () => {
  const storage = new MemoryStorage();
  const {context, requests} = helper(storage, [release("0.2.16"), release("0.2.17")]);
  const first = await context.fetchLatestRelease("xadupre/onnx-light");
  context.now = 23 * 60 * 60 * 1000;
  const second = await context.fetchLatestRelease("xadupre/onnx-light");
  assert.equal(requests.length, 1);
  assert.equal(second.release.tag_name, "0.2.16");
  assert.deepEqual(JSON.parse(storage.getItem("github-latest-release:xadupre/onnx-light")).release, {
    tag_name: "0.2.16",
    published_at: "2026-12-20T10:00:00Z",
    assets: [{name: "a.whl", browser_download_url: "https://e.test/a.whl"}],
  });
  assert.equal(first.status, 200);
  context.now = 25 * 60 * 60 * 1000;
  assert.equal((await context.fetchLatestRelease("xadupre/onnx-light")).release.tag_name, "0.2.17");
  assert.equal(requests.length, 2);
});

test("caches missing releases and falls back to stale entries when rate limited", async () => {
  const storage = new MemoryStorage();
  const {context} = helper(storage, [
    new Response(null, {status: 404}),
    new Response(null, {status: 403}),
    new Response(null, {status: 403}),
  ]);
  assert.equal((await context.fetchLatestRelease("xadupre/onnx-light")).status, 404);
  context.now = 48 * 60 * 60 * 1000;
  assert.equal((await context.fetchLatestRelease("xadupre/onnx-light")).status, 404);
  storage.items.clear();
  await assert.rejects(context.fetchLatestRelease("xadupre/onnx-light"), /HTTP 403/);
});
