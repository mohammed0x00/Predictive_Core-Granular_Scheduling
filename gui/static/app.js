const state = {
  defaults: null,
  result: null,
  metric: "p99_latency_mean",
};

const colors = {
  round_robin: "#2f6f9f",
  least_loaded: "#c77d28",
  reactive_autoscaling: "#4d8b57",
  static_warm_pool: "#7b5ea7",
  pcg_s: "#ba4a3b",
};

const metricLabels = {
  p99_latency_mean: "P99 latency (s)",
  p95_latency_mean: "P95 latency (s)",
  cold_start_ratio_mean: "Cold-start ratio",
  sla_violation_rate_mean: "SLA violation rate",
  idle_warm_container_cost_mean: "Idle warm cost",
  avg_utilization_mean: "Average utilization",
};

function $(id) {
  return document.getElementById(id);
}

function setStatus(message, mode = "idle") {
  const node = $("status");
  node.textContent = message;
  node.className = `status ${mode}`;
}

function formatName(name) {
  return String(name).replaceAll("_", " ");
}

function numberValue(id) {
  const value = Number($(id).value);
  return Number.isFinite(value) ? value : 0;
}

function checkedValues(containerId) {
  return [...document.querySelectorAll(`#${containerId} input:checked`)].map((input) => input.value);
}

function createCheckboxList(containerId, values, selected) {
  const container = $(containerId);
  container.innerHTML = "";
  for (const value of values) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = value;
    input.checked = selected.includes(value);
    label.append(input, document.createTextNode(formatName(value)));
    container.append(label);
  }
}

async function loadDefaults() {
  const response = await fetch("/api/defaults");
  state.defaults = await response.json();
  const scenarioDefault = ["sudden_burst", "sustained_burst", "diurnal_spike", "multi_tenant_contention"];
  createCheckboxList("scenarioList", state.defaults.scenarios, scenarioDefault);
  createCheckboxList("schedulerList", state.defaults.schedulers, state.defaults.schedulers);
}

function collectPayload() {
  return {
    label: $("label").value,
    repetitions: numberValue("repetitions"),
    base_seed: numberValue("base_seed"),
    scenarios: checkedValues("scenarioList"),
    schedulers: checkedValues("schedulerList"),
    simulation: {
      num_nodes: numberValue("num_nodes"),
      cores_per_node: numberValue("cores_per_node"),
      duration: numberValue("duration"),
      sla_latency_threshold: numberValue("sla_latency_threshold"),
      idle_cost_per_container_second: numberValue("idle_cost_per_container_second"),
      node_memory_mb: numberValue("node_memory_mb"),
    },
    scheduler: {
      alpha: numberValue("alpha"),
      kappa: numberValue("kappa"),
      prediction_window: numberValue("prediction_window"),
      control_interval: numberValue("control_interval"),
      max_warm_containers: numberValue("max_warm_containers"),
      cold_start_target: numberValue("cold_start_target"),
      initial_warm_per_function_per_node: numberValue("initial_warm_per_function_per_node"),
      static_warm_per_function_per_node: numberValue("static_warm_per_function_per_node"),
      reactive_threshold_seconds: numberValue("reactive_threshold_seconds"),
      reactive_scale_step: numberValue("reactive_scale_step"),
    },
  };
}

async function runExperiment() {
  const payload = collectPayload();
  if (!payload.scenarios.length || !payload.schedulers.length) {
    setStatus("Select at least one scenario and one scheduler.", "error");
    return;
  }
  $("runButton").disabled = true;
  setStatus("Running simulation. This may take a moment for larger parameter sets.", "running");
  const started = performance.now();
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok || result.error) {
      throw new Error(result.error || "Experiment failed");
    }
    state.result = result;
    renderAll();
    const elapsed = ((performance.now() - started) / 1000).toFixed(2);
    setStatus(`Completed ${result.manifest.run_id} in ${elapsed}s.`, "ok");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    $("runButton").disabled = false;
  }
}

function groupBy(items, key) {
  return items.reduce((acc, item) => {
    const value = item[key];
    acc[value] = acc[value] || [];
    acc[value].push(item);
    return acc;
  }, {});
}

function numeric(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function svgText(text, x, y, size = 12, anchor = "middle", weight = "normal") {
  return `<text x="${x}" y="${y}" font-family="Arial, sans-serif" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" fill="#1f2933">${escapeHtml(text)}</text>`;
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderBarChart() {
  const rows = state.result?.aggregated || [];
  const scenarios = [...new Set(rows.map((row) => row.scenario))];
  const schedulers = [...new Set(rows.map((row) => row.scheduler))];
  const metric = state.metric;
  const width = Math.max(820, scenarios.length * 140);
  const height = 390;
  const left = 64;
  const top = 36;
  const chartW = width - 110;
  const chartH = 260;
  const maxValue = Math.max(...rows.map((row) => numeric(row[metric])), 0.001);
  const groupW = chartW / Math.max(1, scenarios.length);
  const barW = groupW / (schedulers.length + 1.5);
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">`;
  svg += `<rect width="${width}" height="${height}" fill="white"/>`;
  svg += svgText(metricLabels[metric] || metric, width / 2, 20, 16, "middle", "700");
  svg += `<line x1="${left}" y1="${top + chartH}" x2="${left + chartW}" y2="${top + chartH}" stroke="#333"/>`;
  svg += `<line x1="${left}" y1="${top}" x2="${left}" y2="${top + chartH}" stroke="#333"/>`;
  for (let tick = 0; tick <= 5; tick++) {
    const value = (maxValue * tick) / 5;
    const y = top + chartH - (value / maxValue) * chartH;
    svg += `<line x1="${left}" y1="${y}" x2="${left + chartW}" y2="${y}" stroke="#edf1f4"/>`;
    svg += svgText(value.toFixed(value < 10 ? 2 : 1), left - 8, y + 4, 10, "end");
  }
  scenarios.forEach((scenario, scenarioIndex) => {
    const groupX = left + scenarioIndex * groupW;
    svg += svgText(formatName(scenario), groupX + groupW / 2, top + chartH + 30, 10);
    schedulers.forEach((scheduler, schedulerIndex) => {
      const row = rows.find((item) => item.scenario === scenario && item.scheduler === scheduler);
      const value = row ? numeric(row[metric]) : 0;
      const barH = (value / maxValue) * chartH;
      const x = groupX + barW * (schedulerIndex + 0.4);
      const y = top + chartH - barH;
      svg += `<rect x="${x}" y="${y}" width="${barW * 0.82}" height="${barH}" rx="2" fill="${colors[scheduler] || "#52616f"}"/>`;
    });
  });
  schedulers.forEach((scheduler, index) => {
    const x = left + index * 145;
    const y = height - 26;
    svg += `<rect x="${x}" y="${y - 10}" width="12" height="12" fill="${colors[scheduler] || "#52616f"}"/>`;
    svg += svgText(scheduler, x + 18, y, 11, "start");
  });
  svg += "</svg>";
  $("barChart").innerHTML = svg;
}

function renderTradeoffChart() {
  const rows = state.result?.aggregated || [];
  const byScheduler = groupBy(rows, "scheduler");
  const points = Object.entries(byScheduler).map(([scheduler, items]) => ({
    scheduler,
    cost: items.reduce((sum, row) => sum + numeric(row.idle_warm_container_cost_mean), 0) / items.length,
    p99: items.reduce((sum, row) => sum + numeric(row.p99_latency_mean), 0) / items.length,
  }));
  const width = 520;
  const height = 300;
  const left = 58;
  const top = 24;
  const chartW = 390;
  const chartH = 210;
  const maxX = Math.max(...points.map((point) => point.cost), 0.001);
  const maxY = Math.max(...points.map((point) => point.p99), 0.001);
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">`;
  svg += `<rect width="${width}" height="${height}" fill="white"/>`;
  svg += `<line x1="${left}" y1="${top + chartH}" x2="${left + chartW}" y2="${top + chartH}" stroke="#333"/>`;
  svg += `<line x1="${left}" y1="${top}" x2="${left}" y2="${top + chartH}" stroke="#333"/>`;
  svg += svgText("idle cost", left + chartW / 2, height - 16, 11);
  svg += svgText("P99", 22, top + chartH / 2, 11);
  points.forEach((point) => {
    const x = left + (point.cost / maxX) * chartW;
    const y = top + chartH - (point.p99 / maxY) * chartH;
    svg += `<circle cx="${x}" cy="${y}" r="6" fill="${colors[point.scheduler] || "#52616f"}"/>`;
    svg += svgText(point.scheduler, Math.min(x + 10, width - 80), y - 8, 10, "start");
  });
  svg += "</svg>";
  $("tradeoffChart").innerHTML = svg;
}

function renderTimelineChart() {
  const warm = (state.result?.warm_trace || []).filter((row) => row.scenario_name === "sudden_burst");
  const arrivals = (state.result?.arrival_trace || []).filter((row) => row.scenario_name === "sudden_burst");
  if (!warm.length && !arrivals.length) {
    $("timelineChart").innerHTML = `<p>No sudden-burst PCG-S trace in this run.</p>`;
    return;
  }
  const warmRows = warm.filter((row) => row.function_id === "image-resize");
  const arrivalRows = arrivals.filter((row) => row.function_id === "image-resize");
  const width = 520;
  const height = 300;
  const left = 54;
  const top = 24;
  const chartW = 400;
  const chartH = 210;
  const maxTime = Math.max(...warmRows.map((row) => numeric(row.time)), ...arrivalRows.map((row) => numeric(row.time)), 1);
  const maxRate = Math.max(...arrivalRows.map((row) => numeric(row.safe_rate)), 1);
  const maxWarm = Math.max(...warmRows.map((row) => numeric(row.target)), 1);
  function mapRate(row) {
    const x = left + (numeric(row.time) / maxTime) * chartW;
    const y = top + chartH - (numeric(row.safe_rate) / maxRate) * chartH;
    return `${x},${y}`;
  }
  function mapWarm(row) {
    const x = left + (numeric(row.time) / maxTime) * chartW;
    const y = top + chartH - (numeric(row.target) / maxWarm) * chartH;
    return `${x},${y}`;
  }
  let svg = `<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">`;
  svg += `<rect width="${width}" height="${height}" fill="white"/>`;
  svg += `<rect x="${left}" y="${top}" width="${chartW}" height="${chartH}" fill="#fafafa" stroke="#d9e0e7"/>`;
  svg += `<polyline points="${arrivalRows.map(mapRate).join(" ")}" fill="none" stroke="#4d8b57" stroke-width="2"/>`;
  svg += `<polyline points="${warmRows.map(mapWarm).join(" ")}" fill="none" stroke="#c77d28" stroke-width="2"/>`;
  svg += svgText("safe rate", left + 60, height - 20, 11, "start");
  svg += `<line x1="${left + 35}" y1="${height - 24}" x2="${left + 55}" y2="${height - 24}" stroke="#4d8b57" stroke-width="2"/>`;
  svg += svgText("warm target", left + 165, height - 20, 11, "start");
  svg += `<line x1="${left + 140}" y1="${height - 24}" x2="${left + 160}" y2="${height - 24}" stroke="#c77d28" stroke-width="2"/>`;
  svg += "</svg>";
  $("timelineChart").innerHTML = svg;
}

function makeTable(rows, columns, formatter = {}) {
  if (!rows.length) return "<p>No data yet.</p>";
  const head = `<thead><tr>${columns.map((column) => `<th>${escapeHtml(column.label)}</th>`).join("")}</tr></thead>`;
  const body = rows
    .map((row) => {
      const cells = columns.map((column) => {
        const value = row[column.key];
        const formatted = formatter[column.key] ? formatter[column.key](value, row) : value;
        return `<td>${escapeHtml(formatted)}</td>`;
      });
      return `<tr>${cells.join("")}</tr>`;
    })
    .join("");
  return `<table>${head}<tbody>${body}</tbody></table>`;
}

function renderTables() {
  const aggregated = state.result?.aggregated || [];
  const improvements = state.result?.improvements || [];
  $("improvementTable").innerHTML = makeTable(
    improvements,
    [
      { key: "scenario", label: "Scenario" },
      { key: "best_baseline", label: "Best baseline" },
      { key: "best_baseline_p99", label: "Baseline P99" },
      { key: "pcgs_p99", label: "PCG-S P99" },
      { key: "p99_improvement_percent", label: "P99 gain %" },
      { key: "pcgs_cold_start_ratio", label: "PCG-S cold ratio" },
      { key: "pcgs_idle_cost", label: "PCG-S idle cost" },
    ],
    {
      best_baseline_p99: (v) => numeric(v).toFixed(4),
      pcgs_p99: (v) => numeric(v).toFixed(4),
      p99_improvement_percent: (v) => numeric(v).toFixed(2),
      pcgs_cold_start_ratio: (v) => numeric(v).toFixed(4),
      pcgs_idle_cost: (v) => numeric(v).toFixed(4),
    },
  );
  $("resultsTable").innerHTML = makeTable(
    aggregated,
    [
      { key: "scenario", label: "Scenario" },
      { key: "scheduler", label: "Scheduler" },
      { key: "p99_latency_mean", label: "P99 mean" },
      { key: "p95_latency_mean", label: "P95 mean" },
      { key: "cold_start_ratio_mean", label: "Cold ratio" },
      { key: "idle_warm_container_cost_mean", label: "Idle cost" },
      { key: "sla_violation_rate_mean", label: "SLA violations" },
      { key: "avg_utilization_mean", label: "Utilization" },
    ],
    {
      p99_latency_mean: (v) => numeric(v).toFixed(4),
      p95_latency_mean: (v) => numeric(v).toFixed(4),
      cold_start_ratio_mean: (v) => numeric(v).toFixed(4),
      idle_warm_container_cost_mean: (v) => numeric(v).toFixed(4),
      sla_violation_rate_mean: (v) => numeric(v).toFixed(4),
      avg_utilization_mean: (v) => numeric(v).toFixed(4),
    },
  );
}

function renderDownloads() {
  const result = state.result;
  if (!result) {
    $("downloads").innerHTML = "";
    return;
  }
  const files = ["aggregated_results.csv", "raw_results.csv", "pcgs_improvements.csv", "pcgs_warm_pool_trace.csv", "pcgs_arrival_rate_trace.csv"];
  $("downloads").innerHTML = files
    .map((file) => `<a href="${result.download_base}${file}" target="_blank">${file}</a>`)
    .join("");
}

function renderSummary() {
  const result = state.result;
  $("runId").textContent = result.manifest.run_id;
  $("elapsed").textContent = `${Number(result.manifest.elapsed_seconds).toFixed(2)}s`;
  $("rowCount").textContent = `${result.aggregated.length} aggregate`;
  const gains = result.improvements.map((row) => numeric(row.p99_improvement_percent));
  const best = gains.length ? Math.max(...gains) : 0;
  $("bestGain").textContent = `${best.toFixed(2)}%`;
}

function renderAll() {
  renderSummary();
  renderBarChart();
  renderTradeoffChart();
  renderTimelineChart();
  renderTables();
  renderDownloads();
}

function applyBurstPreset() {
  document.querySelectorAll("#scenarioList input").forEach((input) => {
    input.checked = ["sudden_burst", "sustained_burst", "diurnal_spike", "multi_tenant_contention"].includes(input.value);
  });
  $("repetitions").value = 1;
  $("duration").value = 80;
}

document.addEventListener("DOMContentLoaded", async () => {
  await loadDefaults();
  $("runButton").addEventListener("click", runExperiment);
  $("metricSelect").addEventListener("change", (event) => {
    state.metric = event.target.value;
    renderBarChart();
  });
  document.querySelector("[data-preset='burst']").addEventListener("click", applyBurstPreset);
});
