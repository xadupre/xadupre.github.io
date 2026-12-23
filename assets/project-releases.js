"use strict";

function branchVersion(file, source) {
  const name = file.split("/").pop();
  let version;
  if (name === "package.json") {
    version = JSON.parse(source)?.version;
  } else if (name === "pyproject.toml") {
    const sections = source.split(/^[ \t]*\[/m).slice(1);
    const project = sections.find(section => /^project\][ \t]*(?:#.*)?\r?\n/.test(section)) ??
      sections.find(section => /^tool\.poetry\][ \t]*(?:#.*)?\r?\n/.test(section));
    version = project?.match(/^[ \t]*version[ \t]*=[ \t]*(["'])([^"'\r\n]+)\1/m)?.[2];
  } else if (file === "onnx_proto/cmake/onnx_light_version.h") {
    version = source.match(/^#define[ \t]+ONNX_LIGHT_VERSION[ \t]+"([^"\r\n]+)"/m)?.[1];
  } else if (/^(?:version\.txt|VERSION_NUMBER|VERSION_INFO)$/i.test(name)) {
    version = source.trim().match(/^\d+(?:\.\d+)+[0-9a-z.+-]*$/i)?.[0];
  } else if (name === "CMakeLists.txt") {
    version = source.match(/^[ \t]*project\([^)]*?\sVERSION\s+(\d+(?:\.\d+)+)(?=\s|\))/mi)?.[1];
    if (!version) {
      const parts = ["MAJOR", "MINOR", "PATCH"].map(part =>
        source.match(new RegExp(`^[ \\t]*set\\(LLAMA_VERSION_${part}[ \\t]+(\\d+)[ \\t]*\\)`, "m"))?.[1]);
      if (parts.every(part => part !== undefined)) version = parts.join(".");
    }
  } else if (name === "__init__.py") {
    version = source.match(/^__version__[ \t]*=[ \t]*(["'])([^"'\r\n]+)\1/m)?.[2];
  } else if (file === "jax/version.py") {
    version = source.match(/^_version[ \t]*=[ \t]*(["'])([^"'\r\n]+)\1/m)?.[2];
  } else if (file === "tensorflow/tf_version.bzl") {
    version = source.match(/^TF_VERSION[ \t]*=[ \t]*"([^"\r\n]+)"/m)?.[1];
  } else if (file === "litert/version.bzl") {
    version = source.match(/^LITERT_EXPERIMENTAL_VERSION[ \t]*=[ \t]*"([^"\r\n]+)"/m)?.[1];
  }
  if (typeof version !== "string" || !version.trim()) {
    throw new Error(`No version found in ${file}`);
  }
  return version;
}

function setProjectLink(cell, url, text) {
  const link = document.createElement("a");
  link.href = url;
  link.textContent = text;
  cell.replaceChildren(link);
}

async function loadProjectRelease(repository, versionCell, dateCell) {
  const releases = `https://github.com/${repository}/releases`;
  try {
    const response = await fetch(`https://api.github.com/repos/${repository}/releases/latest`,
      {signal: AbortSignal.timeout(12000)});
    if (response.status === 404) {
      setProjectLink(versionCell, releases, "No stable release");
      return -Infinity;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const {tag_name: tag, published_at: publishedAt} = await response.json();
    const published = new Date(publishedAt ?? NaN);
    if (typeof tag !== "string" || !tag.trim() ||
        typeof publishedAt !== "string" || !Number.isFinite(published.getTime())) {
      throw new Error("Missing release tag or publication date");
    }
    setProjectLink(versionCell, `${releases}/tag/${encodeURIComponent(tag)}`, tag);
    const time = document.createElement("time");
    time.dateTime = published.toISOString().slice(0, 10);
    time.textContent = time.dateTime;
    dateCell.replaceChildren(time);
    return published.getTime();
  } catch (error) {
    console.error(`Could not load the latest release for ${repository}:`, error);
    setProjectLink(versionCell, releases, "Release unavailable");
    return -Infinity;
  }
}

function sortRowsByRelease(group, rows) {
  rows
    .sort((a, b) => b.published - a.published || a.index - b.index)
    .forEach(({row}) => group.appendChild(row));
}

async function loadProjectBranchVersion(repository, file, cell) {
  const source = `https://github.com/${repository}/blob/HEAD/${file}`;
  try {
    const response = await fetch(`https://raw.githubusercontent.com/${repository}/HEAD/${file}`,
      {signal: AbortSignal.timeout(12000)});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    setProjectLink(cell, source, branchVersion(file, await response.text()));
  } catch (error) {
    console.error(`Could not load the default branch version for ${repository}:`, error);
    setProjectLink(cell, source, "Version unavailable");
  }
}

const releaseGroups = new Map();
for (const [index, row] of [...document.querySelectorAll("tbody tr")].entries()) {
  const project = row.querySelector('th[scope="row"] a');
  if (!project) continue;
  const [, releaseCell, dateCell, branchCell] = row.cells;
  const repository = project.pathname.slice(1);
  const release = loadProjectRelease(repository, releaseCell, dateCell)
    .then(published => ({row, index, published}));
  if (row.parentElement) {
    if (!releaseGroups.has(row.parentElement)) releaseGroups.set(row.parentElement, []);
    releaseGroups.get(row.parentElement).push(release);
  }
  if (row.dataset.versionFile) {
    loadProjectBranchVersion(repository, row.dataset.versionFile, branchCell);
  }
}
for (const [group, releases] of releaseGroups) {
  Promise.all(releases).then(rows => sortRowsByRelease(group, rows));
}
