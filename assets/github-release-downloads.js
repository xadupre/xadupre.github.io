"use strict";

function netChange(history, repository, day, days) {
  const date = new Date(day + "T00:00:00Z");
  date.setUTCDate(date.getUTCDate() - days);
  const baselineDay = date.toISOString().slice(0, 10);
  const baseline = history instanceof Map ? history.get(baselineDay) :
    history.find(row => row.date === baselineDay);
  const current = history instanceof Map ? history.get(day) :
    history.find(row => row.date === day);
  if (!baseline || !current ||
      !Object.hasOwn(baseline.totals ?? {}, repository) ||
      !Object.hasOwn(current.totals ?? {}, repository)) return null;
  return current.totals[repository] - baseline.totals[repository];
}

function releaseLink(repository, tag) {
  return "https://github.com/" + repository.split("/").map(encodeURIComponent).join("/") +
    "/releases/tag/" + encodeURIComponent(tag);
}

function cell(row, text) {
  const element = document.createElement("td");
  element.textContent = text;
  row.appendChild(element);
  return element;
}

function formatCount(value) {
  return value === null ? "\u2014" : value.toLocaleString("en-US");
}

function isTrackedProject(repository) {
  if (!repository.startsWith("xadupre/")) return true;
  const name = repository.slice("xadupre/".length);
  if (["onnx-light-com-microsoft", "devdash-agents",
    "yet-another-onnxruntime-extensions"].includes(name)) return false;
  return ["onnx-light", "code-review-sankey", "repro-data-viewer"].includes(name) ||
    name.startsWith("onnx-light-") || name.startsWith("yet-another-");
}

function assetHistory(data, repository, asset) {
  if (data.format === "daily-delta-v1") {
    let count = 0;
    let present = false;
    const id = String(asset.id);
    return data.history.map(row => {
      if (row.removed_assets.includes(id)) {
        present = false;
        count = 0;
      }
      if (Object.hasOwn(row.assets, id)) {
        count += row.assets[id].downloads ?? 0;
        present = true;
      }
      return row.observed && present ? count : null;
    });
  }
  return data.history.map(row => {
    const counts = row.assets?.[repository];
    if (counts && Object.hasOwn(counts, String(asset.id))) return counts[asset.id];
    // The latest snapshot also supplies a real observation for legacy caches.
    if (row.date === data.updated_at.slice(0, 10)) return asset.download_count;
    return null;
  });
}

function renderBatches(details, items, renderItem) {
  const more = document.createElement("button");
  more.type = "button";
  more.textContent = "Show more";
  more.hidden = true;
  details.appendChild(more);
  let iterator;
  let next;
  function appendBatch() {
    if (!iterator) {
      iterator = items();
      next = iterator.next();
    }
    for (let count = 0; count < 100 && !next.done; count++) {
      renderItem(next.value);
      next = iterator.next();
    }
    more.hidden = next.done;
  }
  details.addEventListener("toggle", () => {
    if (details.open && !iterator) appendBatch();
  });
  more.addEventListener("click", appendBatch);
  if (details.open) appendBatch();
}

function renderProjectFiles(data, item, project) {
  const chartWrap = document.createElement("div");
  chartWrap.className = "chart-wrap";
  chartWrap.hidden = true;
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-label", item.repository + " per-file cumulative release downloads");
  chartWrap.appendChild(canvas);
  project.appendChild(chartWrap);
  const chart = new Chart(canvas, {
    type: "line",
    data: {
      labels: data.history.map(row => row.date),
      datasets: [],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { beginAtZero: true, title: { display: true, text: "Downloads" } } },
    },
  });
  const files = document.createElement("details");
  files.open = true;
  const fileSummary = document.createElement("summary");
  fileSummary.textContent = "Files: check to add individual curves";
  files.appendChild(fileSummary);
  const fileList = document.createElement("div");
  fileList.className = "files";
  files.appendChild(fileList);
  project.appendChild(files);
  let fileIndex = 0;
  renderBatches(files, function* () {
    for (const release of [...item.releases].reverse()) {
      for (const asset of release.assets) yield {release, asset};
    }
  }, ({release, asset}) => {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    label.appendChild(checkbox);
    const name = document.createElement("span");
    const caption = asset.name + " (" + release.tag + ")";
    name.textContent = " " + caption + ": " + formatCount(asset.download_count);
    label.appendChild(name);
    fileList.appendChild(label);
    const color = "hsl(" + (fileIndex++ * 137.5 % 360) + ", 75%, 65%)";
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        chart.data.datasets.push({
          assetId: asset.id,
          label: caption,
          data: assetHistory(data, item.repository, asset),
          borderColor: color,
          backgroundColor: color,
          spanGaps: false,
        });
      } else {
        chart.data.datasets = chart.data.datasets.filter(series => series.assetId !== asset.id);
      }
      chartWrap.hidden = chart.data.datasets.length === 0;
      if (!chartWrap.hidden) chart.resize();
      chart.update();
    });
  });
  if (!item.releases.some(release => release.assets.length)) {
    fileList.textContent = "No uploaded files.";
  }
  const container = document.createElement("details");
  const releaseSummary = document.createElement("summary");
  releaseSummary.textContent = "Releases and download counts";
  container.appendChild(releaseSummary);
  project.appendChild(container);
  if (!item.releases.length) {
    const empty = document.createElement("p");
    empty.textContent = "No published releases.";
    container.appendChild(empty);
  }
  renderBatches(container, function* () {
    yield* [...item.releases].reverse();
  }, release => {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = release.tag + (release.prerelease ? " (prerelease)" : "");
    details.appendChild(summary);
    const link = document.createElement("a");
    link.href = releaseLink(item.repository, release.tag);
    link.textContent = "View release on GitHub";
    details.appendChild(link);
    if (!release.assets.length) {
      const empty = document.createElement("p");
      empty.textContent = "No uploaded files.";
      details.appendChild(empty);
    } else {
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const table = document.createElement("table");
      const head = document.createElement("thead");
      const header = document.createElement("tr");
      for (const title of ["File", "Downloads"]) {
        const th = document.createElement("th");
        th.textContent = title;
        header.appendChild(th);
      }
      head.appendChild(header);
      table.appendChild(head);
      const body = document.createElement("tbody");
      renderBatches(details, function* () {
        yield* release.assets;
      }, asset => {
        const row = document.createElement("tr");
        cell(row, asset.name);
        cell(row, formatCount(asset.download_count));
        body.appendChild(row);
      });
      table.appendChild(body);
      wrap.appendChild(table);
      details.appendChild(wrap);
    }
    container.appendChild(details);
  });
}

function renderReleaseDownloads(data) {
  if (!Array.isArray(data.repositories) || !data.repositories.length ||
      !Array.isArray(data.history) || !data.history.length) {
    throw new Error("Release download data are empty or invalid.");
  }
  const day = data.updated_at.slice(0, 10);
  document.getElementById("updated").textContent = "Collected: " + data.updated_at;
  const totals = document.getElementById("totals");
  const projects = document.getElementById("projects");
  const repositories = data.repositories.filter(item => isTrackedProject(item.repository))
    .sort((a, b) => b.total - a.total);
  const historyByDate = new Map(data.history.map(row => [row.date, row]));
  document.getElementById("content").hidden = false;
  for (const item of repositories) {
    const row = document.createElement("tr");
    const link = document.createElement("a");
    link.href = "https://github.com/" +
      item.repository.split("/").map(encodeURIComponent).join("/");
    link.textContent = item.repository;
    cell(row, "").appendChild(link);
    cell(row, formatCount(netChange(historyByDate, item.repository, day, 1)));
    cell(row, formatCount(netChange(historyByDate, item.repository, day, 7)));
    cell(row, formatCount(netChange(historyByDate, item.repository, day, 30)));
    totals.appendChild(row);
    const project = document.createElement("section");
    project.className = "project";
    const title = document.createElement("h2");
    title.textContent = item.repository;
    project.appendChild(title);
    projects.appendChild(project);
    if (item.directory) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Files and releases (load on demand)";
      details.appendChild(summary);
      const status = document.createElement("p");
      details.appendChild(status);
      project.appendChild(details);
      let loading = false;
      let loaded = false;
      details.addEventListener("toggle", async () => {
        if (!details.open || loading || loaded) return;
        loading = true;
        status.className = "hint";
        status.textContent = "Loading file history...";
        try {
          const projectData = await loadProjectHistory(item, data.updated_at);
          const snapshot = projectData.repositories?.[0];
          if (snapshot?.repository !== item.repository ||
              !Array.isArray(snapshot.releases) || !Array.isArray(projectData.history)) {
            throw new Error("Invalid project history.");
          }
          renderProjectFiles(projectData, snapshot, details);
          status.textContent = "";
          loaded = true;
        } catch (error) {
          status.className = "error";
          status.textContent = "Unable to display file history: " + error.message +
            ". Close and reopen to retry.";
        } finally {
          loading = false;
        }
      });
    } else {
      renderProjectFiles(data, item, project);
    }
    const periodWrap = document.createElement("div");
    periodWrap.className = "chart-wrap";
    const periodCanvas = document.createElement("canvas");
    periodCanvas.setAttribute("aria-label", item.repository + " daily, weekly and monthly release downloads");
    periodWrap.appendChild(periodCanvas);
    project.appendChild(periodWrap);
    const periodConfig = {
      type: "line",
      data: {
        labels: data.history.map(row => row.date),
        datasets: [
          {days: 1, label: "Daily (1 day)", color: "#58a6ff", yAxisID: "y1"},
          {days: 7, label: "Weekly (7 days)", color: "#f78166", yAxisID: "y"},
          {days: 30, label: "Monthly (30 days)", color: "#3fb950", yAxisID: "y"},
        ].map(metric => ({
          label: metric.label,
          data: data.history.map(row =>
            netChange(historyByDate, item.repository, row.date, metric.days)),
          borderColor: metric.color,
          backgroundColor: metric.color,
          yAxisID: metric.yAxisID,
          spanGaps: false,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, title: { display: true, text: "Week / month net downloads" } },
          y1: {
            position: "right",
            beginAtZero: true,
            title: { display: true, text: "Daily net downloads" },
            grid: { drawOnChartArea: false },
          },
        },
      },
    };
    if (periodConfig.data.datasets.some(series => series.data.some(value => value !== null))) {
      new Chart(periodCanvas, periodConfig);
    } else {
      periodWrap.className = "hint";
      periodCanvas.hidden = true;
      const hint = document.createElement("p");
      hint.textContent = "Not enough daily history yet to calculate net changes. " +
        "Runs on the same UTC day update one snapshot, not multiple daily observations. " +
        "Collected per-file download counts are shown above.";
      periodWrap.appendChild(hint);
    }
  }
  document.getElementById("message").textContent = "";
}

async function fetchReleaseData(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("HTTP " + response.status + " for " + url);
  return response.json();
}

async function loadProjectHistory(item, updatedAt) {
  if (!Array.isArray(item.dates) ||
      item.dates.some(date => !/^\d{4}-\d{2}-\d{2}$/.test(date))) {
    throw new Error("Invalid project observation dates.");
  }
  const base = "https://raw.githubusercontent.com/xadupre/_public_data/main/github-release-downloads/" + item.directory + "/";
  const names = await fetchReleaseData(base + "assets.json");
  const history = [];
  for (let offset = 0; offset < item.dates.length; offset += 8) {
    const dates = item.dates.slice(offset, offset + 8);
    const observations = await Promise.all(dates.map(async date => {
      const observation = await fetchReleaseData(base + date + ".json");
      if (observation.date !== date || observation.repository !== item.repository) {
        throw new Error("Invalid daily observation.");
      }
      return observation;
    }));
    history.push(...observations);
  }
  const releases = new Map();
  const assets = new Map();
  for (const row of history) {
    for (const id of row.removed_assets) assets.delete(id);
    for (const id of row.removed_releases) releases.delete(id);
    for (const [id, metadata] of Object.entries(row.releases)) releases.set(id, metadata);
    for (const [id, change] of Object.entries(row.assets)) {
      const {downloads = 0, ...metadata} = change;
      const previous = assets.get(id) ?? {download_count: 0};
      const count = previous.download_count + downloads;
      if (!Number.isSafeInteger(downloads) || !Number.isSafeInteger(count) || count < 0) {
        throw new Error("Invalid asset download delta.");
      }
      assets.set(id, {...previous, ...metadata, download_count: count});
    }
  }
  const snapshot = new Map(Array.from(releases, ([id, metadata]) =>
    [id, {id: Number(id), ...metadata, assets: []}]));
  for (const [id, asset] of assets) {
    const release = snapshot.get(asset.release_id);
    if (!release || typeof names[id] !== "string") {
      throw new Error("Missing metadata for asset " + id);
    }
    release.assets.push({id: Number(id), name: names[id], download_count: asset.download_count});
  }
  for (const release of snapshot.values()) release.assets.sort((a, b) => a.id - b.id);
  return {
    format: "daily-delta-v1",
    updated_at: updatedAt,
    repositories: [{
      repository: item.repository,
      total: item.total,
      releases: Array.from(snapshot.values())
        .sort((a, b) => a.published_at.localeCompare(b.published_at) || a.id - b.id),
    }],
    history,
  };
}

async function loadReleaseDownloads() {
  try {
    const data = await fetchReleaseData("https://raw.githubusercontent.com/xadupre/_public_data/main/github-release-downloads/index.json");
    if (data.format !== "daily-delta-v1") {
      throw new Error("Daily delta files have not been published. Run DATA GitHub release downloads.");
    }
    await loadChartJs();
    renderReleaseDownloads(data);
  } catch (error) {
    const message = document.getElementById("message");
    message.textContent = "Unable to display release downloads: " + error.message;
    message.className = "error";
  }
}

if (typeof document !== "undefined") loadReleaseDownloads();
