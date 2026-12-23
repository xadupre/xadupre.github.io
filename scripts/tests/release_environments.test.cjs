const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../assets/release-environments.js"), "utf8");
const helper = fs.readFileSync(path.join(__dirname, "../../assets/github-latest-release.js"), "utf8");

function dashboard(groups = [], responses = new Map()) {
  const errors = [];
  const context = vm.createContext({
    AbortSignal,
    document: {
      querySelectorAll: () => groups,
      createElement: tag => element(tag),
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

function element(tag) {
  return {
    tag,
    children: [],
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
  };
}

function text(node) {
  return typeof node === "string" ? node : node.textContent ?? node.children.map(text).join("");
}

test("reads OS, architecture, glibc/musl/macOS minimum and Python version from wheel tags", () => {
  const {context} = dashboard();
  const wheel = name => {
    const {kind, variant, os, arch, requirement, python} = context.parseAsset(name);
    return {kind, variant, os, arch, requirement, python};
  };
  assert.deepEqual(wheel("onnx_light-0.2.16-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"),
    {kind: "Wheel", variant: "", os: "Linux", arch: "x86_64", requirement: "glibc ≥ 2.27", python: "3.12"});
  assert.deepEqual(wheel("onnx_light-0.2.16-0reduced-cp313-cp313-musllinux_1_2_x86_64.whl"),
    {kind: "Wheel", variant: "reduced", os: "Linux", arch: "x86_64", requirement: "musl ≥ 1.2", python: "3.13"});
  assert.deepEqual(wheel("x-1.0-cp314-cp314t-manylinux2014_aarch64.whl"),
    {kind: "Wheel", variant: "", os: "Linux", arch: "arm64", requirement: "glibc ≥ 2.17", python: "3.14"});
  assert.deepEqual(wheel("x-1.0-cp313t-cp313t-macosx_13_0_universal2.whl"),
    {kind: "Wheel", variant: "", os: "macOS", arch: "universal2", requirement: "macOS ≥ 13.0", python: "3.13t"});
  assert.deepEqual(wheel("x-1.0-cp312-abi3-win_arm64.whl"),
    {kind: "Wheel", variant: "", os: "Windows", arch: "arm64", requirement: "", python: "3.12+ (abi3)"});
  assert.deepEqual(wheel("x-1.0-py3-none-any.whl"),
    {kind: "Wheel", variant: "", os: "Any", arch: "any", requirement: "", python: "3.x"});
});

test("reads OS and architecture from binary archives and VS Code extensions", () => {
  const {context} = dashboard();
  const asset = name => {
    const {kind, os, arch} = context.parseAsset(name);
    return {kind, os, arch};
  };
  assert.deepEqual(asset("onnx-light-cpp-linux-x86_64.tar.gz"), {kind: "Binary archive", os: "Linux", arch: "x86_64"});
  assert.deepEqual(asset("onnx-light-cpp-windows-ARM64.zip"), {kind: "Binary archive", os: "Windows", arch: "arm64"});
  assert.deepEqual(asset("onnx-light-cpp-macos-universal2.tar.gz"),
    {kind: "Binary archive", os: "macOS", arch: "universal2"});
  assert.deepEqual(asset("onnx-light-viewer-darwin-x64.vsix"), {kind: "VS Code extension", os: "macOS", arch: "x86_64"});
  assert.deepEqual(asset("code-review-sankey-0.1.0.vsix"), {kind: "VS Code extension", os: "Any", arch: "any"});
  assert.equal(context.parseAsset("checksums.txt"), null);
});

test("groups wheels by environment and lists their Python versions in order", () => {
  const {context} = dashboard();
  const asset = name => ({name, browser_download_url: `https://example.test/${name}`});
  const rows = context.environmentRows([
    asset("p-1-cp314-cp314-win_amd64.whl"),
    asset("p-cpp-linux-x86_64.tar.gz"),
    asset("p-1-cp313-cp313-manylinux_2_28_x86_64.whl"),
    asset("p-1-cp312-cp312-win_amd64.whl"),
    asset("p-1-cp312-cp312-manylinux_2_28_x86_64.whl"),
    asset("notes.txt"),
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(
    rows.map(row => [row.kind, row.os, row.python.join(", "), row.files.map(f => f.label).join(" ")]))), [
    ["Wheel", "Linux", "3.12, 3.13", "cp312 cp313"],
    ["Wheel", "Windows", "3.12, 3.14", "cp312 cp314"],
    ["Binary archive", "Linux", "", "tar.gz"],
  ]);
});

test("renders one row per environment under the project group with the release tag", async () => {
  const status = element("span");
  const group = {
    ...element("tbody"),
    dataset: {repository: "xadupre/onnx-light"},
    querySelector: () => status,
  };
  const {errors} = dashboard([group], new Map([
    ["https://api.github.com/repos/xadupre/onnx-light/releases/latest", Response.json({
      tag_name: "0.2.16",
      published_at: "2026-12-08T10:00:00Z",
      assets: [
        {name: "onnx_light-0.2.16-cp312-cp312-manylinux_2_28_aarch64.whl", browser_download_url: "https://e.test/w"},
        {name: "onnx-light-cpp-linux-aarch64.tar.gz", browser_download_url: "https://e.test/b"},
      ],
    })],
  ]));
  await new Promise(setImmediate);
  assert.deepEqual(errors, []);
  assert.equal(status.children[0].href, "https://github.com/xadupre/onnx-light/releases/tag/0.2.16");
  assert.equal(text(status), "0.2.16 (2026-12-08)");
  assert.deepEqual(group.children.map(row => row.children.map(text)), [
    ["Wheel", "Linux", "arm64", "glibc ≥ 2.28", "3.12", "cp312"],
    ["Binary archive", "Linux", "arm64", "—", "—", "tar.gz"],
  ]);
});

test("reports releases without assets and API failures in the table", async () => {
  for (const [response, message, errorCount] of [
    [Response.json({tag_name: "0.1.0", published_at: "2026-01-01T00:00:00Z", assets: []}),
      "No wheels or binaries attached to this release.", 0],
    [new Response(null, {status: 404}), "No stable release.", 0],
    [new Response(null, {status: 403}), "Release assets unavailable.", 1],
  ]) {
    const status = element("span");
    const group = {...element("tbody"), dataset: {repository: "xadupre/data-cube"}, querySelector: () => status};
    const {errors} = dashboard([group], new Map([
      ["https://api.github.com/repos/xadupre/data-cube/releases/latest", response],
    ]));
    await new Promise(setImmediate);
    assert.equal(text(group.children[0]), message);
    assert.equal(errors.length, errorCount);
  }
});
