(function () {
  "use strict";

  const DATA_URL = "https://raw.githubusercontent.com/xadupre/_public_data/main/onnx-light/model_benchmark.json";
  const OPERATIONS = {
    "metadata-read": "Metadata: read / traverse",
    "metadata-write": "Metadata: write",
    "graph-annotations": "Graph annotations (tags, inplace, memory)",
    "shape-inference": "Shape inference",
    "read-model": "Read ModelProto from file",
    "write-model": "Write ModelProto to file",
    "serialize": "Serialize to bytes",
    "deserialize": "Parse from bytes",
    "build-model": "Build: GraphBuilder vs onnx.helper",
    "optimize": "Optimize (standard patterns + export)",
  };
  const COLORS = ["#58a6ff", "#ffa657", "#3fb950", "#d2a8ff", "#f85149", "#39c5cf"];
  const METRICS = ["median", "avg", "min", "max"];

  function flatten(history) {
    if (!history || history.schema_version !== 1 || !Array.isArray(history.runs)) {
      throw new Error("Unsupported model benchmark data format.");
    }
    return history.runs.flatMap(run => {
      if (!Number.isFinite(Date.parse(run.date)) || !Array.isArray(run.results)) {
        throw new Error("Invalid benchmark run.");
      }
      return run.results.map(row => {
        if (!OPERATIONS[row.operation] || !run.models[row.scenario] ||
            !["onnx", "onnx-light"].includes(row.backend) ||
            !["ok", "unsupported"].includes(row.status)) {
          throw new Error("Invalid model benchmark result.");
        }
        if (row.status === "ok" && METRICS.some(metric =>
          typeof row[metric] !== "number" || !Number.isFinite(row[metric]) || row[metric] <= 0)) {
          throw new Error("Invalid timing measurement.");
        }
        return { ...row, run, timestamp: Date.parse(run.date) };
      });
    }).sort((a, b) => a.timestamp - b.timestamp);
  }

  function selectRows(rows, filters) {
    return rows.filter(row => (!filters.scenario || row.scenario === filters.scenario) &&
      (!filters.operation || row.operation === filters.operation) &&
      (!filters.machine || row.run.machine === filters.machine));
  }

  function speedupFor(rows, row, metric) {
    if (row.status !== "ok") return null;
    const baseline = rows.find(candidate =>
      candidate.run === row.run && candidate.scenario === row.scenario &&
      candidate.operation === row.operation && candidate.backend === "onnx" &&
      candidate.status === "ok");
    return baseline ? baseline[metric] / row[metric] : null;
  }

  function datasets(rows, metric, speedup, showScenario = false) {
    const groups = new Map();
    for (const row of rows) {
      if (row.status !== "ok" || (speedup && row.backend === "onnx")) continue;
      const value = speedup ? speedupFor(rows, row, metric) : row[metric] * 1000;
      if (value === null) continue;
      const { sha256 } = row.run.models[row.scenario];
      // Separate scenarios, input revisions and machines rather than joining unrelated runs.
      const key = JSON.stringify([row.scenario, row.backend, row.run.machine, sha256]);
      if (!groups.has(key)) {
        const index = groups.size;
        groups.set(key, {
          label: `${showScenario ? `${row.scenario} / ` : ""}${row.backend} / ${row.run.machine} / ${sha256.slice(0, 8)}`,
          data: [],
          borderColor: COLORS[index % COLORS.length],
          backgroundColor: COLORS[index % COLORS.length],
          borderDash: row.backend === "onnx" ? [2, 3] : [],
          tension: 0.1,
        });
      }
      groups.get(key).data.push({
        x: row.timestamp, y: value, version: row.run.versions[row.backend],
        machine: row.run.machine, runId: row.run.run_id,
      });
    }
    return [...groups.values()];
  }

  function latestRows(rows) {
    const latest = new Map();
    const key = row => JSON.stringify([row.scenario, row.run.machine]);
    for (const row of rows) {
      const group = key(row);
      const previous = latest.get(group);
      if (!previous || row.timestamp >= previous.timestamp) latest.set(group, row);
    }
    return rows.filter(row => row.run === latest.get(key(row)).run);
  }

  async function init() {
    const element = id => document.getElementById(id);
    const charts = [];
    let rows;

    function create(tag, className, text) {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    }

    function chart(canvas, data, unit) {
      const instance = new Chart(canvas, {
        type: "line",
        data: { datasets: data },
        options: {
          responsive: true, maintainAspectRatio: false, parsing: false,
          scales: {
            x: { type: "time", time: { unit: "day" }, ticks: { color: "#8b949e" } },
            y: { type: "logarithmic", title: { display: true, text: unit, color: "#8b949e" }, ticks: { color: "#8b949e" } },
          },
          plugins: {
            legend: { labels: { color: "#c9d1d9" } },
            tooltip: { callbacks: { afterLabel: item => [
              `Version: ${item.raw.version}`, `Machine: ${item.raw.machine}`, `Run: ${item.raw.runId}`,
            ] } },
            zoom: { pan: { enabled: true, mode: "xy" }, zoom: { wheel: { enabled: true }, pinch: { enabled: true }, mode: "xy" } },
          },
        },
      });
      canvas.addEventListener("dblclick", () => instance.resetZoom());
      charts.push(instance);
    }

    function chartPanel(parent, title, label, data, unit, note) {
      const panel = parent.appendChild(create("section", "panel"));
      panel.appendChild(create("h3", "", title));
      if (note !== undefined) panel.appendChild(create("p", "hint speedup-note", note));
      const wrap = panel.appendChild(create("div", "chart"));
      const canvas = wrap.appendChild(create("canvas"));
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", label);
      chart(canvas, data, unit);
    }

    function latestTable(selected, metric) {
      const wrap = create("div", "table-wrap");
      const table = wrap.appendChild(create("table"));
      table.appendChild(create("caption", "hint", "Latest measurements per scenario and machine"));
      const head = table.appendChild(create("thead")).appendChild(create("tr"));
      for (const name of ["Scenario", "Library", "Time (ms)", "Speedup", "Samples", "Version", "Date (UTC)", "Machine"]) {
        head.appendChild(create("th", "", name));
      }
      const body = table.appendChild(create("tbody", "latest"));
      for (const row of latestRows(selected)) {
        const tr = create("tr");
        const speedup = speedupFor(selected, row, metric);
        const values = [
          row.scenario,
          row.backend,
          row.status === "ok" ? (row[metric] * 1000).toPrecision(5) : `Unsupported: ${row.reason}`,
          speedup === null ? "\u2014" : `${speedup.toFixed(2)}\u00d7`,
          row.samples ? row.samples.length : "\u2014",
          row.run.versions[row.backend],
          new Date(row.timestamp).toISOString(),
          row.run.machine,
        ];
        for (const value of values) tr.appendChild(create("td", "", value));
        body.appendChild(tr);
      }
      return wrap;
    }

    function render() {
      const scenario = element("scenario").value;
      const machine = element("machine").value;
      const metric = element("metric").value;
      const selected = selectRows(rows, { scenario, machine });
      const latest = selected[selected.length - 1];
      const operations = element("operations");
      while (charts.length) charts.pop().destroy();
      operations.replaceChildren();
      element("message").textContent = latest ? "" : "No measurements for this selection.";
      element("results").hidden = !latest;
      if (!latest) return;

      for (const [operation, label] of Object.entries(OPERATIONS)) {
        const operationRows = selected.filter(row => row.operation === operation);
        if (!operationRows.length) continue;
        const speedups = datasets(operationRows, metric, true, !scenario);
        const section = operations.appendChild(create("section", "operation"));
        section.id = `operation-${operation}`;
        section.appendChild(create("h2", "", label));
        const pair = section.appendChild(create("div", "pair"));
        chartPanel(pair, "Timing history (lower is better)", `${label} timing history`,
          datasets(operationRows, metric, false, !scenario), "milliseconds");
        chartPanel(pair, "Speedup over ONNX (higher is better)", `${label} same-run speedup over ONNX`,
          speedups, "ONNX time / onnx-light time",
          speedups.length ? "" : "No native ONNX equivalent or no same-run baseline.");
        section.appendChild(latestTable(operationRows, metric));
      }
      if (scenario) {
        const model = latest.run.models[scenario];
        const protocol = latest.run.protocol;
        element("scenario-info").textContent =
          `Latest input: ${model.nodes} nodes, ${model.bytes.toLocaleString()} bytes, ${model.weights} weights. ` +
          `${protocol.warmup} warmup / ${protocol.repeats} measured iterations; setup excluded.`;
      } else {
        element("scenario-info").textContent = "Select a scenario for its input size and iteration counts.";
      }
    }

    try {
      const [history] = await Promise.all([
        fetch(DATA_URL).then(response => {
          if (!response.ok) throw new Error(`Benchmark history unavailable (HTTP ${response.status}).`);
          return response.json();
        }),
        loadChartJs(),
      ]);
      rows = flatten(history);
      if (!rows.length) throw new Error("No model benchmarks have been recorded yet.");
      for (const id of ["scenario", "machine"]) {
        const values = [...new Set(rows.map(row => id === "machine" ? row.run.machine : row[id]))].sort();
        for (const value of values) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = value;
          element(id).appendChild(option);
        }
      }
      for (const id of ["scenario", "machine", "metric"]) {
        element(id).addEventListener("change", render);
      }
      render();
    } catch (error) {
      element("results").hidden = true;
      element("message").textContent = error.message;
      console.error("Unable to display model benchmarks:", error);
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { flatten, selectRows, speedupFor, datasets, latestRows };
  }
  if (typeof document !== "undefined") init();
})();
