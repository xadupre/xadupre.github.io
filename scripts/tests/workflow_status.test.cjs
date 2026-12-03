const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {test} = require("node:test");

const source = fs.readFileSync(
  path.join(__dirname, "../../assets/workflow-status.js"), "utf8");

test("an empty manifest reports no workflows without requesting run history", async () => {
  const requests = [];
  const body = {textContent: "Loading workflow status..."};
  const message = {textContent: ""};
  const document = {
    readyState: "complete",
    getElementById: id => ({
      "workflow-status-body": body,
      "workflow-status-message": message,
    })[id],
  };
  vm.runInNewContext(source, {
    document,
    fetch: url => {
      requests.push(url);
      return Promise.resolve({ok: true, json: () => Promise.resolve([])});
    },
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(requests, ["assets/workflow-manifest.json"]);
  assert.equal(body.textContent, "");
  assert.equal(message.textContent, "No workflows configured.");
});
