const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../assets/project-releases.js"), "utf8");
const helper = fs.readFileSync(path.join(__dirname, "../../assets/github-latest-release.js"), "utf8");

function dashboard(responses = new Map(), rows = []) {
  const errors = [];
  const context = vm.createContext({
    AbortSignal,
    document: {
      querySelectorAll: () => rows,
      createElement: tag => ({tag}),
    },
    fetch: async url => {
      assert.ok(responses.has(url), `Unexpected request: ${url}`);
      return responses.get(url);
    },
    console: {error: (...args) => errors.push(args)},
  });
  vm.runInContext(helper, context);
  vm.runInContext(source, context);
  return {context, errors};
}

function cell() {
  return {
    children: [],
    replaceChildren(...children) { this.children = children; },
  };
}

test("reads the package declaration, not a tooling or dependency version", () => {
  const {context} = dashboard();
  const toml = "[tool.formatter]\r\nversion = \"99.0\"\r\n[project] # metadata\r\n" +
    "version = '0.2.14.dev1' # development\r\n[tool.scikit-build]\r\ncmake.version = \">=4\"\r\n";
  assert.equal(context.branchVersion("pyproject.toml", toml), "0.2.14.dev1");
  assert.throws(() => context.branchVersion("pyproject.toml",
    '[project]\ndynamic = ["version"]\n[tool.formatter]\nversion = "99.0"'), /No version found/);
  assert.equal(context.branchVersion("package.json",
    '{"dependencies":{"version":"99.0"},"version":"0.4.2"}'), "0.4.2");
  assert.equal(context.branchVersion("onnx_proto/cmake/onnx_light_version.h",
    '#define ONNX_LIGHT_VERSION_MAJOR 0\n#define ONNX_LIGHT_VERSION "0.2.15"\n'), "0.2.15");
});

test("reads external branch versions without confusing them with other declarations", () => {
  const {context} = dashboard();
  for (const [file, text, version] of [
    ["VERSION_INFO", "0.20.0-dev\r\n", "0.20.0-dev"],
    ["imblearn/VERSION.txt", "0.15.dev0\n", "0.15.dev0"],
    ["py-polars/pyproject.toml", "[project]\nversion = '2.2.0'\n", "2.2.0"],
    ["pyproject.toml", "[tool.linter]\nversion = '99.0'\n[tool.poetry]\nversion = '2.13.0'\n", "2.13.0"],
    ["CMakeLists.txt", "cmake_minimum_required(VERSION 3.18)\nproject(xgboost LANGUAGES CXX\n VERSION 3.5.0)", "3.5.0"],
    ["CMakeLists.txt", "set(LLAMA_VERSION_MAJOR 1)\nset(LLAMA_VERSION_MINOR 2)\nset(LLAMA_VERSION_PATCH 0)", "1.2.0"],
    ["sklearn/__init__.py", 'dependency_version = "99.0"\n__version__ = "1.11.dev0"\n', "1.11.dev0"],
    ["jax/version.py", '_version = "0.12.2"\n', "0.12.2"],
    ["tensorflow/tf_version.bzl", 'VERSION_SUFFIX = "-dev"\nTF_VERSION = "2.23.0"\n', "2.23.0"],
    ["litert/version.bzl", 'LITERT_FULL_VERSION = "1.5.0"\nLITERT_EXPERIMENTAL_VERSION = "2.6.0"\n', "2.6.0"],
  ]) {
    assert.equal(context.branchVersion(file, text), version, file);
  }
  assert.throws(() => context.branchVersion("VERSION_NUMBER", "not a version"), /No version found/);
  assert.throws(() => context.branchVersion("CMakeLists.txt",
    "cmake_minimum_required(VERSION 3.18)\nset(LLAMA_VERSION_MAJOR 1)"), /No version found/);
});

test("loads releases for build-derived projects without fetching a branch version", async () => {
  const release = cell();
  const date = cell();
  const branch = {textContent: "Build-derived"};
  const {errors} = dashboard(new Map([
    ["https://api.github.com/repos/vllm-project/vllm/releases/latest", Response.json({
      tag_name: "v0.35.0",
      published_at: "2026-12-08T23:30:00Z",
    })],
  ]), [
    {querySelector: () => null},
    {
      querySelector: () => ({pathname: "/vllm-project/vllm"}),
      cells: [null, release, date, branch],
      dataset: {},
    },
  ]);
  await new Promise(setImmediate);
  assert.deepEqual(errors, []);
  assert.equal(release.children[0].textContent, "v0.35.0");
  assert.equal(date.children[0].textContent, "2026-12-08");
  assert.equal(branch.textContent, "Build-derived");
});

test("links the release tag and default-branch version and displays the publication date in UTC", async () => {
  const repo = "xadupre/onnx-light-viewer";
  const {context, errors} = dashboard(new Map([
    [`https://api.github.com/repos/${repo}/releases/latest`, Response.json({
      tag_name: "releases/0.4.1",
      created_at: "2026-12-01T10:00:00Z",
      published_at: "2026-12-08T23:30:00-03:00",
    })],
    [`https://raw.githubusercontent.com/${repo}/HEAD/package.json`, Response.json({version: "0.4.2"})],
  ]));
  const release = cell();
  const date = cell();
  const branch = cell();
  await Promise.all([
    context.loadProjectRelease(repo, release, date),
    context.loadProjectBranchVersion(repo, "package.json", branch),
  ]);
  assert.deepEqual(errors, []);
  assert.deepEqual(release.children, [{
    tag: "a", href: `https://github.com/${repo}/releases/tag/releases%2F0.4.1`, textContent: "releases/0.4.1",
  }]);
  assert.deepEqual(date.children, [{tag: "time", dateTime: "2026-12-09", textContent: "2026-12-09"}]);
  assert.deepEqual(branch.children, [{
    tag: "a", href: `https://github.com/${repo}/blob/HEAD/package.json`, textContent: "0.4.2",
  }]);
});

test("distinguishes no stable release from an API error without hiding the branch version", async () => {
  for (const [status, message] of [[404, "No stable release"], [403, "Release unavailable"]]) {
    const repo = "xadupre/onnx-light-cuda";
    const {context, errors} = dashboard(new Map([
      [`https://api.github.com/repos/${repo}/releases/latest`, new Response(null, {status})],
      [`https://raw.githubusercontent.com/${repo}/HEAD/pyproject.toml`,
        new Response('[project]\nversion = "0.1.0"\n')],
    ]));
    const release = cell();
    const date = cell();
    const branch = cell();
    await Promise.all([
      context.loadProjectRelease(repo, release, date),
      context.loadProjectBranchVersion(repo, "pyproject.toml", branch),
    ]);
    assert.deepEqual(release.children, [{
      tag: "a", href: `https://github.com/${repo}/releases`, textContent: message,
    }]);
    assert.deepEqual(date.children, []);
    assert.equal(branch.children[0].textContent, "0.1.0");
    assert.equal(errors.length, status === 404 ? 0 : 1);
  }
});

test("sorts each table group from the most recent release to the oldest", async () => {
  const group = {
    rows: [],
    appendChild(row) {
      this.rows = this.rows.filter(other => other !== row);
      this.rows.push(row);
    },
  };
  const responses = new Map();
  const project = (repo, release) => {
    const url = `https://api.github.com/repos/${repo}/releases/latest`;
    responses.set(url, release ? Response.json(release) : new Response(null, {status: 404}));
    const row = {
      repo,
      parentElement: group,
      querySelector: () => ({pathname: `/${repo}`}),
      cells: [null, cell(), cell(), {}],
      dataset: {},
    };
    group.rows.push(row);
    return row;
  };
  const rows = [
    project("owner/none"),
    project("owner/old", {tag_name: "v1", published_at: "2025-01-01T00:00:00Z"}),
    project("owner/new", {tag_name: "v3", published_at: "2026-12-01T00:00:00Z"}),
    project("owner/mid", {tag_name: "v2", published_at: "2026-06-01T00:00:00Z"}),
  ];
  dashboard(responses, rows);
  await new Promise(setImmediate);
  await new Promise(setImmediate);
  assert.deepEqual(group.rows.map(row => row.repo),
    ["owner/new", "owner/mid", "owner/old", "owner/none"]);
});
