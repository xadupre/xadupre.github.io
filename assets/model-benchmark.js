(function () {
  "use strict";

  const DATA_URL = "https://raw.githubusercontent.com/xadupre/_public_data/main/onnx-light/model_benchmark_cpp.json";
  const OPERATIONS = {
    "metadata-read": "Metadata: read / traverse",
    "metadata-write": "Metadata: write",
    "graph-annotations": "Graph annotations (shapes, tags, in-place reuse, memory)",
    "shape-inference": "Shape inference",
    "read-model": "Read ModelProto from file",
    "write-model": "Write ModelProto to file",
    "serialize": "Serialize to bytes",
    "deserialize": "Parse from bytes",
    "build-model": "Build: native GraphBuilder vs ONNX ModelProto",
    "optimize": "Optimize (standard patterns + export)",
  };
  const COLORS = ["#58a6ff", "#ffa657", "#3fb950", "#d2a8ff", "#f85149", "#39c5cf"];
  const METRICS = ["median", "avg", "min", "max"];

  function flatten(history) {
    if (!history || history.schema_version !== 2 || !Array.isArray(history.runs)) {
      throw new Error("Unsupported model benchmark data format.");
    }
    return history.runs.flatMap(run => {
      if (!Number.isFinite(Date.parse(run.date)) || !Array.isArray(run.results) ||
          !run.versions?.onnx || !run.versions["onnx-light"]) {
        throw new Error("Invalid benchmark run.");
      }
      return run.results.map(row => {
        const model = run.models?.[row.scenario];
        const fileOperation = row.operation === "read-model" || row.operation === "write-model";
        const validMode = fileOperation ?
          [1, 2].includes(row.files) && [1, 4].includes(row.threads) :
          row.files === 0 && row.threads === 1;
        if (!Object.hasOwn(OPERATIONS, row.operation) || !validMode ||
            !Number.isInteger(model?.weight_mib) || model.weight_mib <= 0 ||
            !["inline.onnx", "external.onnx", "external.onnx.data"].every(
              name => typeof model.inputs?.[name]?.sha256 === "string") ||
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
      (!filters.machine || row.run.machine === filters.machine) &&
      (!filters.version || row.run.versions["onnx-light"] === filters.version));
  }

  function baselineSpeedup(rows, row, metric, backend, threads) {
    if (row.status !== "ok") return null;
    const baseline = rows.find(candidate =>
      candidate.run === row.run && candidate.scenario === row.scenario &&
      candidate.operation === row.operation && candidate.backend === backend &&
      candidate.files === row.files && candidate.threads === threads &&
      candidate.status === "ok");
    return baseline ? baseline[metric] / row[metric] : null;
  }

  function speedupFor(rows, row, metric) {
    return baselineSpeedup(rows, row, metric, "onnx", row.threads);
  }

  function threadSpeedupFor(rows, row, metric) {
    if (row.backend !== "onnx-light" || row.threads !== 4) return null;
    return baselineSpeedup(rows, row, metric, "onnx-light", 1);
  }

  function modeLabel(row) {
    if (!row.files) return "In memory";
    return `${row.files} ${row.files === 1 ? "file" : "files"} / ${row.threads} thread${row.threads === 1 ? "" : "s"}`;
  }

  function inputHash(row) {
    const { inputs } = row.run.models[row.scenario];
    return row.files === 2 ? `${inputs["external.onnx"].sha256}:${inputs["external.onnx.data"].sha256}` :
      inputs["inline.onnx"].sha256;
  }

  function datasets(rows, metric, speedup, { showScenario = false, bySize = false } = {}) {
    const groups = new Map();
    for (const row of rows) {
      if (row.status !== "ok" || (speedup && row.backend === "onnx")) continue;
      const value = speedup ? speedup(rows, row, metric) : row[metric] * 1000;
      if (value === null) continue;
      const { weight_mib: size } = row.run.models[row.scenario];
      const mode = modeLabel(row);
      const key = JSON.stringify([row.backend, mode, ...(bySize ? [row.run.run_id] :
        [row.scenario, row.run.machine, inputHash(row), row.run.versions.onnx])]);
      if (!groups.has(key)) {
        const index = row.files ? (row.files - 1) * 2 + (row.threads === 4 ? 1 : 0) : 0;
        const label = bySize ? [row.backend, mode] :
          [...(showScenario ? [`${size} MiB`] : []), row.backend, mode, row.run.machine, inputHash(row).slice(0, 8)];
        groups.set(key, {
          label: label.join(" / "),
          data: [],
          borderColor: COLORS[index % COLORS.length],
          backgroundColor: COLORS[index % COLORS.length],
          borderDash: row.backend === "onnx" ? [2, 3] : [],
          tension: 0.1,
        });
      }
      groups.get(key).data.push({
        x: bySize ? size : row.timestamp, y: value, version: row.run.versions[row.backend],
        machine: row.run.machine, runId: row.run.run_id,
      });
    }
    const series = [...groups.values()];
    if (bySize) for (const group of series) group.data.sort((a, b) => a.x - b.x);
    return series;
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
    const bySize = Boolean(element("version"));
    const charts = [];
    let rows;

    function create(tag, className, text) {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (text !== undefined) node.textContent = text;
      return node;
    }

    const referenceLine = {
      id: "referenceLine",
      afterDatasetsDraw(instance, args, options) {
        const { ctx, chartArea, scales: { y } } = instance;
        const position = y.getPixelForValue(options.value);
        if (position < chartArea.top || position > chartArea.bottom) return;
        ctx.save();
        ctx.strokeStyle = "#8b949e";
        ctx.lineWidth = 1;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, position);
        ctx.lineTo(chartArea.right, position);
        ctx.stroke();
        ctx.restore();
      },
    };

    function chart(canvas, data, unit, reference) {
      const includeReference = scale => {
        if (reference === undefined || !data.length || scale.options.min !== undefined) return;
        const { min, max } = scale.getMinMax(false);
        if (!Number.isFinite(min) || !Number.isFinite(max)) return;
        scale.min = Math.min(min, reference) / 1.1;
        scale.max = Math.max(max, reference) * 1.1;
      };
      const instance = new Chart(canvas, {
        type: "line",
        data: { datasets: data },
        plugins: reference === undefined ? [] : [referenceLine],
        options: {
          responsive: true, maintainAspectRatio: false, parsing: false,
          scales: {
            x: bySize ? {
              type: "logarithmic",
              title: { display: true, text: "Tensor weights (MiB)", color: "#8b949e" },
              ticks: { color: "#8b949e" },
            } : { type: "time", time: { unit: "day" }, ticks: { color: "#8b949e" } },
            y: {
              type: "logarithmic", title: { display: true, text: unit, color: "#8b949e" }, ticks: { color: "#8b949e" },
              afterDataLimits: includeReference,
            },
          },
          plugins: {
            referenceLine: { value: reference },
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

    function chartPanel(parent, title, label, data, unit, note, reference) {
      const panel = parent.appendChild(create("section", "panel"));
      panel.appendChild(create("h3", "", title));
      if (note !== undefined) panel.appendChild(create("p", "hint speedup-note", note));
      const wrap = panel.appendChild(create("div", "chart"));
      const canvas = wrap.appendChild(create("canvas"));
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", label);
      chart(canvas, data, unit, reference);
    }

    function latestTable(selected, metric) {
      const wrap = create("div", "table-wrap");
      const table = wrap.appendChild(create("table"));
      table.appendChild(create("caption", "hint", bySize ? "Selected run" : "Latest measurements per size and machine"));
      const head = table.appendChild(create("thead")).appendChild(create("tr"));
      for (const name of ["Weights", "Library", "Time (ms)", "Speedup over ONNX", "Thread speedup (1 vs 4)",
        "Mode", "Samples", "Version", "Date (UTC)", "Machine"]) {
        head.appendChild(create("th", "", name));
      }
      const body = table.appendChild(create("tbody", "latest"));
      for (const row of latestRows(selected)) {
        const tr = create("tr");
        const speedup = speedupFor(selected, row, metric);
        const threadSpeedup = threadSpeedupFor(selected, row, metric);
        const values = [
          `${row.run.models[row.scenario].weight_mib} MiB`,
          row.backend,
          row.status === "ok" ? (row[metric] * 1000).toPrecision(5) : `Unsupported: ${row.reason}`,
          speedup === null ? "\u2014" : `${speedup.toFixed(2)}\u00d7`,
          threadSpeedup === null ? "\u2014" : `${threadSpeedup.toFixed(2)}\u00d7`,
          modeLabel(row),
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
      const scenario = element("scenario")?.value;
      const machine = element("machine").value;
      const metric = element("metric").value;
      const version = element("version")?.value;
      let selected = selectRows(rows, { scenario, machine, version });
      const latest = selected.at(-1);
      // Do not stitch measurements across machines or runs in a size sweep.
      if (bySize && latest) selected = selected.filter(row => row.run === latest.run);
      const operations = element("operations");
      while (charts.length) charts.pop().destroy();
      operations.replaceChildren();
      element("message").textContent = latest ? "" : "No measurements for this selection.";
      element("results").hidden = !latest;
      if (!latest) return;

      for (const [operation, label] of Object.entries(OPERATIONS)) {
        const operationRows = selected.filter(row => row.operation === operation);
        if (!operationRows.length) continue;
        const options = { bySize, showScenario: !scenario };
        const speedups = datasets(operationRows, metric, speedupFor, options);
        const threadSpeedups = datasets(operationRows, metric, threadSpeedupFor, options);
        const section = operations.appendChild(create("section", "operation"));
        section.id = `operation-${operation}`;
        section.appendChild(create("h2", "", label));
        const pair = section.appendChild(create("div", threadSpeedups.length ? "pair with-thread-speedup" : "pair"));
        chartPanel(pair, bySize ? "Time by weight size (lower is better)" : "Timing history (lower is better)",
          `${label} timing`, datasets(operationRows, metric, null, options), "milliseconds");
        chartPanel(pair, "Speedup over ONNX (higher is better)", `${label} same-run speedup over ONNX`,
          speedups, "ONNX time / onnx-light time",
          speedups.length ? "" : "No native ONNX equivalent or no same-run baseline.", 1);
        if (threadSpeedups.length) {
          chartPanel(pair, "onnx-light thread speedup (higher is better)",
            `${label} onnx-light speedup from one to four threads`,
            threadSpeedups, "1-thread time / 4-thread time", undefined, 1);
        }
        section.appendChild(latestTable(operationRows, metric));
      }
      if (scenario || bySize) {
        const sizes = [...new Set(selected.map(row => row.run.models[row.scenario].weight_mib))].sort((a, b) => a - b);
        const protocol = latest.run.protocol;
        element("scenario-info").textContent =
          `${sizes.join(", ")} MiB of real tensor weights. Latest run: onnx-light ${latest.run.versions["onnx-light"]}, ` +
          `ONNX ${latest.run.versions.onnx}, ${latest.run.machine}, ${latest.run.date.slice(0, 10)} UTC. ` +
          `${protocol.warmup} warm-up / ${protocol.repeats} measured iterations; setup excluded.`;
      } else {
        element("scenario-info").textContent = "Select a weight size for the latest run details.";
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
      if (!rows.length) throw new Error("No native C++ measurements yet. The collector has not published a run.");
      function populate(id, entries) {
        for (const [value, label] of entries) {
          const option = create("option", "", label);
          option.value = value;
          element(id).appendChild(option);
        }
      }
      const machines = [...new Set(rows.map(row => row.run.machine))].sort();
      populate("machine", machines.map(machine => [machine, machine]));
      if (bySize) {
        const versions = [...new Set(rows.slice().reverse().map(row => row.run.versions["onnx-light"]))];
        populate("version", versions.map(version => [version, version]));
        element("version").value = versions[0];
      } else {
        const sizes = [...new Map(rows.map(row => [row.scenario, row.run.models[row.scenario].weight_mib]))]
          .sort((a, b) => a[1] - b[1]);
        populate("scenario", sizes.map(([scenario, mib]) => [scenario, `${mib} MiB`]));
        element("scenario").value = sizes.at(-1)[0];
      }
      for (const id of [bySize ? "version" : "scenario", "machine", "metric"]) {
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
    module.exports = { flatten, selectRows, speedupFor, threadSpeedupFor, datasets, latestRows };
  }
  if (typeof document !== "undefined") init();
})();
