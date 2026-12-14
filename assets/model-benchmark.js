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
    return rows.filter(row => row.scenario === filters.scenario &&
      row.operation === filters.operation &&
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

  function datasets(rows, metric, speedup) {
    const groups = new Map();
    for (const row of rows) {
      if (row.status !== "ok" || (speedup && row.backend === "onnx")) continue;
      const value = speedup ? speedupFor(rows, row, metric) : row[metric] * 1000;
      if (value === null) continue;
      // Separate input revisions and machines rather than joining unrelated runs.
      const key = JSON.stringify([row.backend, row.run.machine, row.run.models[row.scenario].sha256]);
      if (!groups.has(key)) {
        const index = groups.size;
        groups.set(key, {
          label: `${row.backend} / ${row.run.machine} / ${row.run.models[row.scenario].sha256.slice(0, 8)}`,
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
    for (const row of rows) {
      const previous = latest.get(row.run.machine);
      if (!previous || row.timestamp >= previous.timestamp) latest.set(row.run.machine, row);
    }
    return rows.filter(row => row.run === latest.get(row.run.machine).run);
  }

  async function init() {
    const element = id => document.getElementById(id);
    const charts = {};
    let rows;

    function chart(id, data, unit) {
      if (charts[id]) charts[id].destroy();
      charts[id] = new Chart(element(id), {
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
    }

    function render() {
      const filters = Object.fromEntries(["scenario", "operation", "machine"].map(id => [id, element(id).value]));
      const metric = element("metric").value;
      const selected = selectRows(rows, filters);
      const timings = datasets(selected, metric, false);
      const speedups = datasets(selected, metric, true);
      element("message").textContent = timings.length ? "" : "No measurements for this selection.";
      element("results").hidden = !selected.length;
      chart("timing-chart", timings, "milliseconds");
      chart("speedup-chart", speedups, "ONNX time / onnx-light time");
      element("speedup-note").textContent = speedups.length ? "" : "No native ONNX equivalent or no same-run baseline.";
      element("latest").replaceChildren();
      for (const row of latestRows(selected)) {
        const tr = document.createElement("tr");
        const speedup = speedupFor(selected, row, metric);
        const values = [
          row.backend,
          row.status === "ok" ? (row[metric] * 1000).toPrecision(5) : `Unsupported: ${row.reason}`,
          speedup === null ? "\u2014" : `${speedup.toFixed(2)}\u00d7`,
          row.samples ? row.samples.length : "\u2014",
          row.run.versions[row.backend],
          new Date(row.timestamp).toISOString(),
          row.run.machine,
        ];
        for (const value of values) {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        }
        element("latest").appendChild(tr);
      }
      const latest = selected[selected.length - 1];
      if (latest) {
        const model = latest.run.models[latest.scenario];
        const protocol = latest.run.protocol;
        element("scenario-info").textContent =
          `Latest input: ${model.nodes} nodes, ${model.bytes.toLocaleString()} bytes, ${model.weights} weights. ` +
          `${protocol.warmup} warmup / ${protocol.repeats} measured iterations; setup excluded.`;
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
      for (const id of ["scenario", "operation", "machine"]) {
        const values = [...new Set(rows.map(row => id === "machine" ? row.run.machine : row[id]))].sort();
        for (const value of values) {
          const option = document.createElement("option");
          option.value = value;
          option.textContent = id === "operation" ? OPERATIONS[value] : value;
          element(id).appendChild(option);
        }
      }
      const qwen = rows.find(row => row.scenario.startsWith("qwen3"));
      element("scenario").value = qwen ? qwen.scenario : rows[0].scenario;
      element("operation").value = "shape-inference";
      for (const id of ["scenario", "operation", "machine", "metric"]) {
        element(id).addEventListener("change", render);
      }
      for (const id of ["timing-chart", "speedup-chart"]) {
        element(id).addEventListener("dblclick", () => charts[id].resetZoom());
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
