function installSeries(history, identifier) {
  if (!history.length) return [];
  var observations = new Map(history.map(function (row) {
    return [row.date, row.installs || {}];
  }));
  var series = [];
  var end = Date.parse(history[history.length - 1].date + "T00:00:00Z");
  for (var day = Date.parse(history[0].date + "T00:00:00Z"); day <= end; day += 86400000) {
    var date = new Date(day).toISOString().slice(0, 10);
    var count = (observations.get(date) || {})[identifier];
    series.push({
      x: date,
      y: Number.isInteger(count) && count >= 0 ? count : null,
    });
  }
  return series;
}

function installChanges(series, days) {
  return series.map(function (point, index) {
    var baseline = index >= days ? series[index - days].y : null;
    return {x: point.x, y: point.y === null || baseline === null ? null : point.y - baseline};
  });
}

function formatInstalls(count) {
  return count === null ? "n/a" : count.toLocaleString();
}

function renderExtension(extension, history, projects) {
  var series = installSeries(history, extension.id);
  var metrics = [
    {label: "Daily (1 day)", days: 1, color: "#58a6ff", axis: "y1"},
    {label: "Weekly (7 days)", days: 7, color: "#f78166", axis: "y"},
    {label: "Monthly (30 days)", days: 30, color: "#3fb950", axis: "y"},
  ];
  var datasets = metrics.map(function (metric) {
    return {
      label: metric.label, data: installChanges(series, metric.days),
      borderColor: metric.color, backgroundColor: metric.color,
      yAxisID: metric.axis, pointRadius: 2, borderWidth: 1.5, spanGaps: false,
    };
  });
  var section = document.createElement("section");
  section.className = "project";
  section.dataset.search = (extension.name + " " + extension.id + " " + extension.category).toLowerCase();
  var heading = document.createElement("h2");
  var link = document.createElement("a");
  link.href = "https://marketplace.visualstudio.com/items?itemName=" + encodeURIComponent(extension.id);
  link.textContent = extension.name;
  heading.appendChild(link);
  section.appendChild(heading);
  var category = document.createElement("p");
  category.className = "hint";
  category.textContent = extension.category + " | " + extension.id;
  section.appendChild(category);
  var summary = document.createElement("p");
  summary.textContent = "Total installs: " + formatInstalls(series[series.length - 1].y) +
    " | " + datasets.map(function (dataset) {
      return dataset.label + ": " + formatInstalls(dataset.data[dataset.data.length - 1].y);
    }).join(" | ");
  section.appendChild(summary);
  if (!datasets.some(function (dataset) {
    return dataset.data.some(function (point) { return point.y !== null; });
  })) {
    var hint = document.createElement("p");
    hint.className = "hint";
    hint.textContent = series[series.length - 1].y === null
      ? "The Marketplace has not published an install counter for this observation."
      : "Waiting for a baseline observation to calculate period changes.";
    section.appendChild(hint);
  }
  var wrap = document.createElement("div");
  wrap.className = "chart-wrap";
  var canvas = document.createElement("canvas");
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", extension.name + " daily, weekly and monthly install changes");
  wrap.appendChild(canvas);
  section.appendChild(wrap);
  projects.appendChild(section);
  new Chart(canvas, {
    type: "line",
    data: {datasets},
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: {mode: "index", intersect: false},
      scales: {
        x: {type: "time", time: {unit: "day"}, ticks: {color: "#c9d1d9"}},
        y: {
          title: {display: true, text: "Weekly / monthly installs", color: "#c9d1d9"},
          ticks: {color: "#c9d1d9", precision: 0},
        },
        y1: {
          position: "right",
          title: {display: true, text: "Daily installs", color: "#58a6ff"},
          ticks: {color: "#58a6ff", precision: 0},
          grid: {drawOnChartArea: false},
        },
      },
      plugins: {legend: {labels: {color: "#c9d1d9"}}},
    },
  });
}

async function loadExtensionDownloads() {
  var message = document.getElementById("message");
  try {
    var response = await fetch("https://raw.githubusercontent.com/xadupre/_public_data/main/vscode-downloads.json");
    if (response.status === 404) {
      throw new Error("Extension data are not yet available. Run the DATA VS Code extension downloads workflow for the first collection.");
    }
    if (!response.ok) throw new Error("Unable to load extension installs: HTTP " + response.status);
    var data = await response.json();
    if (!data.history || !data.history.length || !data.extensions || !data.extensions.length) {
      throw new Error("No extension observations available.");
    }
    await window.loadChartJs();
    document.getElementById("updated").textContent = "Last collected: " + data.updated_at;
    document.getElementById("content").hidden = false;
    var projects = document.getElementById("projects");
    data.extensions.forEach(function (extension) {
      renderExtension(extension, data.history, projects);
    });
    document.getElementById("filter").addEventListener("input", function (event) {
      var query = event.target.value.trim().toLowerCase();
      Array.from(projects.children).forEach(function (section) {
        section.hidden = !section.dataset.search.includes(query);
      });
    });
    message.textContent = "";
  } catch (error) {
    message.textContent = error.message;
    message.className = "error";
  }
}

if (typeof window !== "undefined") loadExtensionDownloads();
