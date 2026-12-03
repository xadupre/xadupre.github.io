const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {test} = require("node:test");

const source = fs.readFileSync(
  path.join(__dirname, "../../assets/last-updated.js"), "utf8");
const root = "https://raw.githubusercontent.com/xadupre/_public_data/main/";
const api = "https://api.github.com/repos/xadupre/_public_data/commits?sha=main&path=";

function response(date, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {get: name => name === "Last-Modified" ? date : null},
  };
}

async function render(sources, responses, loading = false) {
  const requests = [];
  const warnings = [];
  const footer = {
    textContent: "",
    style: {display: "none"},
    getAttribute: name => name === "data-source" ? sources : null,
  };
  let onReady;
  const document = {
    readyState: loading ? "loading" : "complete",
    querySelectorAll: () => [footer],
    addEventListener: (event, listener) => {
      assert.equal(event, "DOMContentLoaded");
      onReady = listener;
    },
  };
  vm.runInNewContext(source, {
    document,
    console: {warn: (...args) => warnings.push(args)},
    fetch: (url, options) => {
      requests.push([url, options.method, options.cache]);
      const result = responses[url];
      if (result instanceof Error) return Promise.reject(result);
      assert.ok(result, `Unexpected request: ${url}`);
      return Promise.resolve(result);
    },
  });
  if (onReady) onReady();
  await new Promise(resolve => setImmediate(resolve));
  return {footer, requests, warnings};
}

test("public data footers use the latest commit for each file", async () => {
  const first = api + "onnx%2Fstats.csv&per_page=1";
  const second = api + "onnx-light%2Fa%20file.json&per_page=1";
  const result = await render(
    root + "onnx/stats.csv," + root + "onnx-light/a file.json",
    {
      [first]: response("Thu, 03 Dec 2026 11:05:55 GMT"),
      [second]: response("Fri, 04 Dec 2026 12:00:00 GMT"),
    },
    true,
  );
  assert.deepEqual(result.requests, [
    [first, "HEAD", "default"],
    [second, "HEAD", "default"],
  ]);
  assert.equal(result.footer.textContent, "Data last updated: 2026-12-04 12:00:00 UTC");
  assert.equal(result.footer.style.display, "");
  assert.equal(result.warnings.length, 0);
});

test("partial metadata failures are visible and other URLs retain HEAD behavior", async () => {
  const remote = api + "onnx%2Fstats.csv&per_page=1";
  const result = await render(root + "onnx/stats.csv,/local.csv", {
    [remote]: response(null, 403),
    "/local.csv": response("Thu, 03 Dec 2026 11:05:55 GMT"),
  });
  assert.deepEqual(result.requests, [
    [remote, "HEAD", "default"],
    ["/local.csv", "HEAD", "no-store"],
  ]);
  assert.equal(
    result.footer.textContent,
    "Data last updated: 2026-12-03 11:05:55 UTC (some sources unavailable)",
  );
  assert.equal(result.warnings.length, 1);
});

test("missing modification dates and network errors are reported", async () => {
  const first = api + "missing.json&per_page=1";
  const second = api + "offline.json&per_page=1";
  const result = await render(root + "missing.json," + root + "offline.json", {
    [first]: response(null),
    [second]: new Error("offline"),
  });
  assert.equal(result.footer.textContent, "Data update time unavailable.");
  assert.equal(result.footer.style.display, "");
  assert.equal(result.warnings.length, 2);
});
