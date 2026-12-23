"use strict";

const LEGACY_MANYLINUX = {manylinux1: "2.5", manylinux2010: "2.12", manylinux2014: "2.17"};
const OS_ORDER = ["Linux", "macOS", "Windows", "Any"];
const KIND_ORDER = ["Wheel", "Binary archive", "VS Code extension"];

function normalizeArch(arch) {
  const value = arch.toLowerCase();
  if (["x86_64", "amd64", "x64"].includes(value)) return "x86_64";
  if (["aarch64", "arm64"].includes(value)) return "arm64";
  if (["win32", "i686", "x86"].includes(value)) return "x86";
  return value;
}

function compareVersions(a, b) {
  const pa = a.split(".").map(Number);
  const pb = b.split(".").map(Number);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const diff = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (diff) return diff;
  }
  return 0;
}

function wheelPlatform(tag) {
  let match;
  if (tag === "any") return {os: "Any", arch: "any", requirement: ""};
  if ((match = tag.match(/^(manylinux|musllinux)_(\d+)_(\d+)_(.+)$/))) {
    return {
      os: "Linux",
      arch: normalizeArch(match[4]),
      requirement: `${match[1] === "manylinux" ? "glibc" : "musl"} ≥ ${match[2]}.${match[3]}`,
    };
  }
  if ((match = tag.match(/^(manylinux1|manylinux2010|manylinux2014)_(.+)$/))) {
    return {os: "Linux", arch: normalizeArch(match[2]), requirement: `glibc ≥ ${LEGACY_MANYLINUX[match[1]]}`};
  }
  if ((match = tag.match(/^macosx_(\d+)_(\d+)_(.+)$/))) {
    return {os: "macOS", arch: normalizeArch(match[3]), requirement: `macOS ≥ ${match[1]}.${match[2]}`};
  }
  if ((match = tag.match(/^win_(.+)$/))) return {os: "Windows", arch: normalizeArch(match[1]), requirement: ""};
  if (tag === "win32") return {os: "Windows", arch: "x86", requirement: ""};
  return {os: tag, arch: "", requirement: ""};
}

function pythonVersion(tag) {
  const match = tag.match(/^(?:cp|py)(\d)(\d*)(t?)$/);
  if (!match) return tag;
  return match[2] ? `${match[1]}.${match[2]}${match[3]}` : `${match[1]}.x`;
}

function parseWheel(name) {
  const parts = name.slice(0, -".whl".length).split("-");
  if (parts.length !== 5 && parts.length !== 6) return null;
  const [pyTags, abiTag, platformTags] = parts.slice(-3);
  const build = parts.length === 6 ? parts[2].replace(/^\d+/, "") : "";
  const platforms = platformTags.split(".").map(wheelPlatform);
  const requirement = platforms
    .filter(platform => platform.requirement)
    .sort((a, b) => compareVersions(a.requirement.split(" ").pop(), b.requirement.split(" ").pop()))[0]
    ?.requirement ?? "";
  let python = pyTags.split(".").map(pythonVersion).join(", ");
  if (abiTag === "abi3") python += "+ (abi3)";
  return {
    kind: "Wheel",
    variant: build,
    os: platforms[0].os,
    arch: platforms[0].arch,
    requirement,
    python,
    label: pyTags.split(".")[0],
  };
}

function parseArchive(name) {
  const match = name.match(/\.(tar\.gz|tgz|zip|vsix)$/i);
  if (!match) return null;
  const tokens = name.slice(0, -match[0].length).toLowerCase().split(/[-.]/);
  let os = "Any";
  if (tokens.includes("linux")) os = "Linux";
  else if (tokens.some(token => ["macos", "darwin", "osx"].includes(token))) os = "macOS";
  else if (tokens.some(token => ["windows", "win32", "win"].includes(token))) os = "Windows";
  const archToken = [...tokens].reverse().find(token =>
    ["x86_64", "amd64", "x64", "aarch64", "arm64", "universal2", "x86", "i686"].includes(token));
  return {
    kind: match[1].toLowerCase() === "vsix" ? "VS Code extension" : "Binary archive",
    variant: "",
    os,
    arch: archToken ? normalizeArch(archToken) : "any",
    requirement: "",
    python: "",
    label: match[1].toLowerCase(),
  };
}

function parseAsset(name) {
  return name.endsWith(".whl") ? parseWheel(name) : parseArchive(name);
}

function environmentRows(assets) {
  const rows = new Map();
  for (const asset of assets) {
    const parsed = parseAsset(asset.name);
    if (!parsed) continue;
    const key = [parsed.kind, parsed.variant, parsed.os, parsed.arch, parsed.requirement].join("|");
    if (!rows.has(key)) {
      const {python, label, ...environment} = parsed;
      rows.set(key, {...environment, python: [], files: []});
    }
    const row = rows.get(key);
    if (parsed.python && !row.python.includes(parsed.python)) row.python.push(parsed.python);
    row.files.push({name: asset.name, url: asset.browser_download_url, label: parsed.label, python: parsed.python});
  }
  const rank = (order, value) => (order.indexOf(value) + order.length + 1) % (order.length + 1);
  return [...rows.values()]
    .map(row => ({
      ...row,
      python: row.python.sort(compareVersions),
      files: row.files.sort((a, b) => compareVersions(a.python, b.python) || a.name.localeCompare(b.name)),
    }))
    .sort((a, b) =>
      rank(KIND_ORDER, a.kind) - rank(KIND_ORDER, b.kind) ||
      a.variant.localeCompare(b.variant) ||
      rank(OS_ORDER, a.os) - rank(OS_ORDER, b.os) ||
      a.arch.localeCompare(b.arch) ||
      a.requirement.localeCompare(b.requirement));
}

function textCell(text) {
  const cell = document.createElement("td");
  cell.textContent = text || "—";
  return cell;
}

function renderEnvironment(row) {
  const tr = document.createElement("tr");
  tr.append(
    textCell(row.variant ? `${row.kind} (${row.variant})` : row.kind),
    textCell(row.os),
    textCell(row.arch),
    textCell(row.requirement),
    textCell(row.python.join(", ")),
  );
  const files = document.createElement("td");
  row.files.forEach((file, index) => {
    const link = document.createElement("a");
    link.href = file.url;
    link.title = file.name;
    link.textContent = file.label;
    if (index) files.append(" ");
    files.append(link);
  });
  tr.append(files);
  return tr;
}

function messageRow(text) {
  const tr = document.createElement("tr");
  const cell = document.createElement("td");
  cell.colSpan = 6;
  cell.textContent = text;
  tr.append(cell);
  return tr;
}

async function loadEnvironments(group) {
  const repository = group.dataset.repository;
  const status = group.querySelector(".release-status");
  const releases = `https://github.com/${repository}/releases`;
  const setStatus = (url, text) => {
    const link = document.createElement("a");
    link.href = url;
    link.textContent = text;
    status.replaceChildren(link);
  };
  try {
    const response = await fetch(`https://api.github.com/repos/${repository}/releases/latest`,
      {signal: AbortSignal.timeout(12000)});
    if (response.status === 404) {
      setStatus(releases, "No stable release");
      group.append(messageRow("No stable release."));
      return;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const {tag_name: tag, published_at: publishedAt, assets} = await response.json();
    if (typeof tag !== "string" || !Array.isArray(assets)) throw new Error("Missing release tag or assets");
    const date = typeof publishedAt === "string" ? ` (${publishedAt.slice(0, 10)})` : "";
    setStatus(`${releases}/tag/${encodeURIComponent(tag)}`, `${tag}${date}`);
    const rows = environmentRows(assets);
    group.append(...(rows.length ? rows.map(renderEnvironment) :
      [messageRow("No wheels or binaries attached to this release.")]));
  } catch (error) {
    console.error(`Could not load the latest release assets for ${repository}:`, error);
    setStatus(releases, "Release unavailable");
    group.append(messageRow("Release assets unavailable."));
  }
}

for (const group of document.querySelectorAll("tbody[data-repository]")) {
  loadEnvironments(group);
}
