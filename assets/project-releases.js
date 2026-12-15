"use strict";

function branchVersion(file, source) {
  let version;
  if (file === "package.json") {
    version = JSON.parse(source)?.version;
  } else if (file === "pyproject.toml") {
    const project = source.split(/^[ \t]*\[/m)
      .find(section => /^project\][ \t]*(?:#.*)?\r?\n/.test(section));
    version = project?.match(/^[ \t]*version[ \t]*=[ \t]*(["'])([^"'\r\n]+)\1/m)?.[2];
  } else if (file === "onnx_proto/cmake/onnx_light_version.h") {
    version = source.match(/^#define[ \t]+ONNX_LIGHT_VERSION[ \t]+"([^"\r\n]+)"/m)?.[1];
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
      return;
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
  } catch (error) {
    console.error(`Could not load the latest release for ${repository}:`, error);
    setProjectLink(versionCell, releases, "Release unavailable");
  }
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

for (const row of document.querySelectorAll("tr[data-version-file]")) {
  const [project, releaseCell, dateCell, branchCell] = row.cells;
  const repository = project.querySelector("a").pathname.slice(1);
  loadProjectRelease(repository, releaseCell, dateCell);
  loadProjectBranchVersion(repository, row.dataset.versionFile, branchCell);
}
