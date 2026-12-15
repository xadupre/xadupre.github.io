const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../assets/project-releases.js"), "utf8");

function dashboard(responses = new Map()) {
  const errors = [];
  const context = vm.createContext({
    AbortSignal,
    document: {
      querySelectorAll: () => [],
      createElement: tag => ({tag}),
    },
    fetch: async url => {
      assert.ok(responses.has(url), `Unexpected request: ${url}`);
      return responses.get(url);
    },
    console: {error: (...args) => errors.push(args)},
  });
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
