"""Figure generation for the PCG-S paper. Reads the CSVs written by
run_all_experiments.py and writes PNGs to --plots-dir. Kept separate from
run_all_experiments.py so figures can be regenerated without re-running the
simulations (`python3 experiments/generate_plots.py`).

FIGURE MANIFEST -- every figure in the paper, its generating function, its
input CSV(s), and its output filename. This is the authoritative map from
"a graph in the paper" to "the code and data that produced it" (every
figure below is produced by a function in *this* file; none are hand-drawn
or edited after generation):

  Figure (paper)                          Function                      Input CSV(s)                                          Output PNG
  ------------------------------------    ---------------------------   ---------------------------------------------------  --------------------------------------------
  P99 latency comparison                  plot_p99_latency               results/aggregated_results.csv                       plots/p99_latency_comparison.png
  Cold-start ratio comparison             plot_cold_start_ratio          results/aggregated_results.csv                       plots/cold_start_ratio_comparison.png
  SLA violation rate comparison           plot_sla_violation_rate        results/aggregated_results.csv                       plots/sla_violation_rate_comparison.png
  Idle warm-container cost comparison     plot_idle_cost                 results/aggregated_results.csv                       plots/idle_cost_comparison.png
  Latency vs. cost trade-off              plot_latency_cost_tradeoff     results/aggregated_results.csv                       plots/latency_cost_tradeoff.png
  Predictive baselines: P99               plot_p99_latency                results/aggregated_results.csv                       plots/predictive_baselines_p99_comparison.png
  Predictive baselines: cold-start        plot_cold_start_ratio           results/aggregated_results.csv                       plots/predictive_baselines_cold_start_comparison.png
  Burst timeline (offered load/forecast)  plot_burst_timeline            results/workload_rate_trace.csv,                     plots/burst_timeline_pcgs.png
                                                                          results/pcgs_arrival_rate_trace.csv,
                                                                          results/pcgs_warm_pool_trace.csv
  Parameter sensitivity (1D, 6 panels)    plot_sensitivity               results/pcgs_sensitivity_results.csv                 plots/pcgs_sensitivity.png
  2D sweep: alpha x kappa                 plot_2d_sweep_heatmap          results/pcgs_2d_sensitivity_results.csv              plots/sensitivity_2d_alpha_kappa.png
  2D sweep: epsilon x control_interval    plot_2d_sweep_heatmap          results/pcgs_2d_sensitivity_results.csv              plots/sensitivity_2d_epsilon_control_interval.png
  Component ablation (4 panels)           plot_ablation                  results/ablation_aggregated_results.csv              plots/ablation_comparison.png
  Realism impact (idealized vs realistic) plot_realism_impact            results/realism_aggregated_results.csv               plots/realism_impact.png
  Realism decomposition (individual)      plot_realism_decomposition     results/realism_decomposition_aggregated_results.csv plots/realism_decomposition.png
  Azure trace: P99                        plot_p99_latency                results/azure_trace_aggregated_results.csv           plots/azure_trace_p99_comparison.png
  Azure trace: cold-start                 plot_cold_start_ratio           results/azure_trace_aggregated_results.csv           plots/azure_trace_cold_start_comparison.png
  Azure trace: all four metrics            plot_azure_trace_comparison     results/azure_trace_aggregated_results.csv           plots/azure_trace_comparison.png
  Synthetic vs Azure generalization        plot_generalization             results/synthetic_azure_generalization.csv           plots/synthetic_azure_generalization.png
  Actual scheduler overhead/scalability    plot_scheduler_overhead          results/scheduler_overhead_results.csv               plots/scheduler_overhead_scalability.png
  Prototype vs. simulator                 plot_prototype_validation      results/prototype_validation_results.csv             plots/prototype_validation.png

Every *_aggregated_results.csv above is itself produced from the matching
*_raw_results.csv by src/metrics.py::aggregate_metrics -- see README.md for
the exact commands that produce each CSV from scratch.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Okabe-Ito colorblind-safe palette.
COLORS = {
    "round_robin": "#999999",
    "least_loaded": "#0072B2",
    "reactive_autoscaling": "#E69F00",
    "static_warm_pool": "#009E73",
    "hint_prewarming": "#CC79A7",
    "mpc_scheduler": "#56B4E9",
    "pcg_s": "#D55E00",
    "pcgs_no_ewma": "#CC79A7",
    "pcgs_no_quantile": "#56B4E9",
    "pcgs_no_safety_margin": "#E69F00",
    "pcgs_queue_only": "#999999",
}
LABELS = {
    "round_robin": "RR",
    "least_loaded": "LL",
    "reactive_autoscaling": "RA",
    "static_warm_pool": "SWP",
    "hint_prewarming": "HHP",
    "mpc_scheduler": "MPC",
    "pcg_s": "PCG-S",
    "pcgs_no_ewma": "PCG-S \u2212 EWMA",
    "pcgs_no_quantile": "PCG-S \u2212 quantile",
    "pcgs_no_safety_margin": "PCG-S \u2212 safety margin",
    "pcgs_queue_only": "queue-only dispatch",
}
SCENARIO_LABELS = {
    "light_load": "light",
    "moderate_load": "moderate",
    "high_load": "high",
    "sudden_burst": "sudden burst",
    "sustained_burst": "sustained burst",
    "diurnal_spike": "diurnal spike",
    "multi_tenant_contention": "multi-tenant",
    "core_constrained": "core constrained",
    "flash_crowd": "flash crowd",
    "mixed_sla": "mixed SLA",
    "azure_trace_low": "Azure low/moderate",
    "azure_trace_bursty": "Azure bursty",
    "azure_trace_high": "Azure sustained high",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#222222",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    }
)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def plot_2d_sweep_heatmap(rows: List[Dict[str, str]], sweep_name: str, path: Path, metric: str = "p99_latency_mean") -> None:
    subset = [r for r in rows if r["sweep"] == sweep_name]
    if not subset:
        return
    x_param = subset[0]["x_param"]
    y_param = subset[0]["y_param"]
    x_values = sorted({_f(r, "x_value") for r in subset})
    y_values = sorted({_f(r, "y_value") for r in subset})
    grid = np.full((len(y_values), len(x_values)), np.nan)
    default_cell = None
    for r in subset:
        xi = x_values.index(_f(r, "x_value"))
        yi = y_values.index(_f(r, "y_value"))
        grid[yi, xi] = _f(r, metric)
        if str(r.get("is_default")).lower() == "true":
            default_cell = (xi, yi)

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(x_values)))
    ax.set_xticklabels([f"{v:g}" for v in x_values])
    ax.set_yticks(range(len(y_values)))
    ax.set_yticklabels([f"{v:g}" for v in y_values])
    ax.set_xlabel(x_param)
    ax.set_ylabel(y_param)
    for yi in range(len(y_values)):
        for xi in range(len(x_values)):
            val = grid[yi, xi]
            if not np.isnan(val):
                ax.text(xi, yi, f"{val:.2g}", ha="center", va="center", fontsize=6.5,
                        color="white" if val > np.nanmean(grid) else "black")
    if default_cell is not None:
        xi, yi = default_cell
        ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, edgecolor="#D55E00", linewidth=2.2))
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("P99 latency (s)" if metric == "p99_latency_mean" else metric)
    ax.set_title(f"{x_param} x {y_param}\n(red box = paper default)", fontsize=9)
    _save(fig, path)


def plot_realism_decomposition(rows: List[Dict[str, str]], scenarios: List[str], path: Path) -> None:
    regimes = ["idealized", "provisioning_delay", "telemetry_noise", "image_pull_caching",
               "network_contention", "memory_pressure", "scheduler_overhead", "all_enabled"]
    regime_labels = ["Idealized", "+delay", "+noise", "+image", "+network", "+memory", "+overhead", "All\nenabled"]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(3.1 * len(scenarios), 3.4), sharey=False)
    if len(scenarios) == 1:
        axes = [axes]
    x = np.arange(len(regimes))
    for ax, scenario in zip(axes, scenarios):
        for sched, color in [("round_robin", "#999999"), ("pcg_s", "#D55E00")]:
            values, errs = [], []
            for regime in regimes:
                match = next((r for r in rows if r["scenario"] == f"{scenario}__{regime}" and r["scheduler"] == sched), None)
                values.append(_f(match, "p99_latency_mean") if match else 0.0)
                errs.append(_f(match, "p99_latency_sem") if match else 0.0)
            ax.errorbar(x, values, yerr=errs, marker="o", markersize=3.5, linewidth=1.3, capsize=2,
                        color=color, label=LABELS.get(sched, sched))
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels, rotation=45, ha="right", fontsize=6.5)
        ax.set_title(SCENARIO_LABELS.get(scenario, scenario), fontsize=9)
        ax.set_ylabel("P99 latency (s)", fontsize=8)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Realism extensions added individually vs. all together", y=1.04, fontsize=10)
    _save(fig, path)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _grouped_bar(
    ax,
    rows: List[Dict[str, str]],
    scenarios: List[str],
    schedulers: List[str],
    metric: str,
    scale: float = 1.0,
    err_metric: str | None = None,
):
    x = np.arange(len(scenarios))
    n = len(schedulers)
    width = 0.8 / n
    for i, scheduler in enumerate(schedulers):
        values, errs = [], []
        for scenario in scenarios:
            match = next((r for r in rows if r["scenario"] == scenario and r["scheduler"] == scheduler), None)
            values.append(_f(match, metric) * scale if match else 0.0)
            errs.append(_f(match, err_metric) * scale if (match and err_metric) else 0.0)
        offset = (i - (n - 1) / 2.0) * width
        ax.bar(
            x + offset, values, width=width * 0.92, label=LABELS.get(scheduler, scheduler),
            color=COLORS.get(scheduler, f"C{i}"), yerr=errs if err_metric else None, capsize=1.5,
            error_kw={"linewidth": 0.6, "ecolor": "#333333"},
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS.get(s, s) for s in scenarios], rotation=30, ha="right")
    return ax


def plot_p99_latency(rows, scenarios, schedulers, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    _grouped_bar(ax, rows, scenarios, schedulers, "p99_latency_mean", err_metric="p99_latency_sem")
    ax.set_ylabel("P99 latency (s)")
    ax.set_title("P99 end-to-end latency by scenario and scheduler")
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.32))
    _save(fig, path)


def plot_cold_start_ratio(rows, scenarios, schedulers, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    _grouped_bar(ax, rows, scenarios, schedulers, "cold_start_ratio_mean", scale=100.0)
    ax.set_ylabel("Cold-start ratio (%)")
    ax.set_title("Cold-start ratio by scenario and scheduler")
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.32))
    _save(fig, path)


def plot_sla_violation_rate(rows, scenarios, schedulers, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    _grouped_bar(ax, rows, scenarios, schedulers, "sla_violation_rate_mean", scale=100.0)
    ax.set_ylabel("SLA violation rate (%)")
    ax.set_title("SLA violation rate by scenario and scheduler")
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.32))
    _save(fig, path)


def plot_idle_cost(rows, scenarios, schedulers, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    _grouped_bar(ax, rows, scenarios, schedulers, "idle_warm_container_cost_mean")
    ax.set_ylabel("Idle warm-container cost ($, per run)")
    ax.set_title("Idle warm-pool holding cost by scenario and scheduler")
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.32))
    _save(fig, path)


def plot_latency_cost_tradeoff(rows, scenarios, schedulers, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    markers = ["o", "s", "^", "D", "P", "X", "v"]
    for i, scheduler in enumerate(schedulers):
        xs, ys = [], []
        for scenario in scenarios:
            match = next((r for r in rows if r["scenario"] == scenario and r["scheduler"] == scheduler), None)
            if match:
                xs.append(_f(match, "idle_warm_container_cost_mean"))
                ys.append(_f(match, "p99_latency_mean"))
        ax.scatter(xs, ys, label=LABELS.get(scheduler, scheduler), color=COLORS.get(scheduler, f"C{i}"),
                   marker=markers[i % len(markers)], s=34, alpha=0.85, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("Idle warm-container cost ($, per run)")
    ax.set_ylabel("P99 latency (s)")
    ax.set_title("Latency vs. idle-cost trade-off\n(one point per scenario)")
    ax.legend(fontsize=7.5, loc="upper right")
    _save(fig, path)


def plot_burst_timeline(workload_trace, arrival_trace, warm_trace, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.4), sharex=True, height_ratios=[1, 1.1])

    if workload_trace:
        t = [_f(r, "time") for r in workload_trace]
        rate = [_f(r, "rate") for r in workload_trace]
        axes[0].plot(t, rate, color="#444444", linewidth=1.1, label="offered load (req/s)")
    if arrival_trace:
        by_fn: Dict[str, List[Dict[str, str]]] = {}
        for r in arrival_trace:
            by_fn.setdefault(r["function_id"], []).append(r)
        fn = next(iter(by_fn))
        rows = sorted(by_fn[fn], key=lambda r: _f(r, "time"))
        t = [_f(r, "time") for r in rows]
        axes[0].plot(t, [_f(r, "predicted_rate") for r in rows], color="#0072B2", linewidth=1.3, label="PCG-S EWMA prediction")
        axes[0].plot(t, [_f(r, "safe_rate") for r in rows], color="#D55E00", linewidth=1.3, linestyle="--", label="safety-margin target")
    axes[0].set_ylabel("Rate (req/s)")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].set_title("Offered load vs. PCG-S forecast, and realized warm pool (sudden burst)")

    if warm_trace:
        by_fn = {}
        for r in warm_trace:
            by_fn.setdefault(r["function_id"], []).append(r)
        fn = next(iter(by_fn))
        rows = sorted(by_fn[fn], key=lambda r: _f(r, "time"))
        t = [_f(r, "time") for r in rows]
        axes[1].plot(t, [_f(r, "target") for r in rows], color="#009E73", linewidth=1.3, label="warm-pool target (realized)")
        axes[1].plot(t, [_f(r, "active") for r in rows], color="#CC79A7", linewidth=1.0, alpha=0.85, label="warm-active (in use)")
        axes[1].fill_between(t, 0, [_f(r, "idle") for r in rows], color="#009E73", alpha=0.15, label="idle warm (held, unused)")
    axes[1].set_ylabel("Warm containers")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(fontsize=7.5, loc="upper right")
    _save(fig, path)


def plot_sensitivity(sensitivity_rows, path: Path) -> None:
    parameters = sorted({r["parameter"] for r in sensitivity_rows})
    scenarios = sorted({r["scenario"] for r in sensitivity_rows})
    n = len(parameters)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.2, 2.5 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for ax, parameter in zip(axes, parameters):
        for j, scenario in enumerate(scenarios):
            subset = [r for r in sensitivity_rows if r["parameter"] == parameter and r["scenario"] == scenario]
            subset.sort(key=lambda r: _f(r, "value"))
            xs = [_f(r, "value") for r in subset]
            ys = [_f(r, "p99_latency_mean") for r in subset]
            es = [_f(r, "p99_latency_sem") for r in subset]
            color = ["#D55E00", "#0072B2"][j % 2]
            ax.errorbar(xs, ys, yerr=es, marker="o", markersize=3.5, linewidth=1.2, capsize=2,
                        color=color, label=SCENARIO_LABELS.get(scenario, scenario))
            defaults = [x for x, r in zip(xs, subset) if str(r.get("is_default")).lower() == "true"]
            if defaults:
                ax.axvline(defaults[0], color=color, linestyle=":", linewidth=1.0, alpha=0.6)
        ax.set_title(parameter, fontsize=9)
        ax.set_ylabel("P99 latency (s)", fontsize=8)
        ax.tick_params(labelsize=7.5)

    for ax in axes[len(parameters):]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("PCG-S parameter sensitivity (dotted line = paper default)", y=1.09, fontsize=10)
    _save(fig, path)


def plot_ablation(ablation_rows, scenarios, path: Path) -> None:
    from src.schedulers import ablation_scheduler_names

    schedulers = ablation_scheduler_names()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2))
    panels = [
        (axes[0][0], "p99_latency_mean", "p99_latency_sem", 1.0, "P99 latency (s)", "(a) P99 latency"),
        (axes[0][1], "cold_start_ratio_mean", None, 100.0, "Cold-start ratio (%)", "(b) Cold-start ratio"),
        (axes[1][0], "idle_warm_container_cost_mean", "idle_warm_container_cost_sem", 1.0, "Idle warm-container cost ($)", "(c) Idle cost"),
        (axes[1][1], "sla_violation_rate_mean", "sla_violation_rate_sem", 100.0, "SLA violation rate (%)", "(d) SLA violation rate"),
    ]
    for ax, metric, err_metric, scale, ylabel, title in panels:
        _grouped_bar(ax, ablation_rows, scenarios, schedulers, metric, scale=scale, err_metric=err_metric)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Component contribution: PCG-S vs. single-component ablations", y=1.09, fontsize=10)
    _save(fig, path)


def plot_azure_trace_comparison(rows, scenarios, schedulers, path: Path) -> None:
    """Four required metrics over all representative Azure windows."""

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.3))
    panels = [
        (axes[0][0], "p99_latency_mean", "p99_latency_sem", 1.0, "P99 latency (s)", "(a) P99 latency"),
        (axes[0][1], "cold_start_ratio_mean", None, 100.0, "Cold-start ratio (%)", "(b) Cold starts"),
        (axes[1][0], "sla_violation_rate_mean", None, 100.0, "SLA violation rate (%)", "(c) SLA violations"),
        (axes[1][1], "idle_warm_container_cost_mean", None, 1.0, "Idle warm cost ($)", "(d) Idle/warm cost"),
    ]
    for ax, metric, error, scale, ylabel, title in panels:
        _grouped_bar(ax, rows, scenarios, schedulers, metric, scale=scale, err_metric=error)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, fontsize=7.2, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Microsoft Azure Functions trace: three representative windows", y=1.075, fontsize=10)
    _save(fig, path)


def plot_generalization(rows: List[Dict[str, str]], path: Path) -> None:
    subset = [row for row in rows if row["metric"] == "p99_latency"]
    domains = ["synthetic_all", "azure_trace_low", "azure_trace_bursty", "azure_trace_high"]
    groups = ["best_conventional", "best_predictive"]
    labels = ["Synthetic\n(all 10)", "Azure\nlow", "Azure\nbursty", "Azure\nhigh"]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    x = np.arange(len(domains))
    width = 0.36
    for index, (group, label, color) in enumerate(
        [(groups[0], "vs. best conventional", "#0072B2"), (groups[1], "vs. best predictive", "#D55E00")]
    ):
        values = []
        for domain in domains:
            match = next(row for row in subset if row["domain"] == domain and row["comparator_group"] == group)
            values.append(_f(match, "pcgs_percent_change"))
        ax.bar(x + (index - 0.5) * width, values, width=width * 0.92, label=label, color=color)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("PCG-S P99 change vs. group best (%)")
    ax.set_title("Synthetic-to-Azure generalization (negative favors PCG-S)")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_scheduler_overhead(rows: List[Dict[str, str]], path: Path) -> None:
    schedulers = ["round_robin", "least_loaded", "hint_prewarming", "mpc_scheduler", "pcg_s"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.3), sharey=False)

    def panel(ax, dimension: str, fixed_key: str, fixed_value: int, metric: str, title: str) -> None:
        subset = [row for row in rows if int(float(row[fixed_key])) == fixed_value]
        for scheduler in schedulers:
            items = sorted(
                [row for row in subset if row["scheduler"] == scheduler],
                key=lambda row: _f(row, dimension),
            )
            ax.plot(
                [_f(row, dimension) for row in items],
                [_f(row, metric) for row in items],
                marker="o", markersize=3.2, linewidth=1.2,
                color=COLORS.get(scheduler), label=LABELS.get(scheduler, scheduler),
            )
        ax.set_yscale("log")
        ax.set_xlabel("Total cores" if dimension == "total_cores" else "Serverless functions")
        ax.set_ylabel("Decision time (us, log scale)")
        ax.set_title(title, fontsize=9)

    panel(axes[0][0], "total_cores", "num_functions", 32, "mean_decision_us", "(a) Mean vs. cores (32 functions)")
    panel(axes[0][1], "total_cores", "num_functions", 32, "p99_decision_us", "(b) P99 vs. cores (32 functions)")
    panel(axes[1][0], "num_functions", "total_cores", 64, "mean_decision_us", "(c) Mean vs. functions (64 cores)")
    panel(axes[1][1], "num_functions", "total_cores", 64, "p99_decision_us", "(d) P99 vs. functions (64 cores)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Actual Python scheduler-hook overhead and scalability", y=1.065, fontsize=10)
    _save(fig, path)


def plot_realism_impact(realism_rows, scenarios, schedulers, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=False)
    for ax, regime, title in [(axes[0], "idealized", "(a) Idealized simulator"), (axes[1], "realistic", "(b) Realistic simulator")]:
        rows = [dict(r, scenario=r["scenario"].replace(f"__{regime}", "")) for r in realism_rows if r["scenario"].endswith(f"__{regime}")]
        _grouped_bar(ax, rows, scenarios, schedulers, "p99_latency_mean", err_metric="p99_latency_sem")
        ax.set_title(title)
        ax.set_ylabel("P99 latency (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.14))
    fig.suptitle("Impact of the realism extensions on P99 latency", y=1.2, fontsize=10)
    _save(fig, path)


def plot_prototype_validation(prototype_rows: List[Dict[str, str]], path: Path) -> None:
    policies = sorted({r["policy"] for r in prototype_rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    x = np.arange(len(policies))
    width = 0.35
    for i, (source, label, color) in enumerate([("simulator", "Discrete-event simulator", "#0072B2"), ("prototype", "Real-process prototype", "#D55E00")]):
        p99s = [_f(next(r for r in prototype_rows if r["policy"] == p and r["source"] == source), "p99_latency_ms") for p in policies]
        colds = [_f(next(r for r in prototype_rows if r["policy"] == p and r["source"] == source), "cold_start_ratio") * 100 for p in policies]
        axes[0].bar(x + (i - 0.5) * width, p99s, width=width * 0.92, label=label, color=color)
        axes[1].bar(x + (i - 0.5) * width, colds, width=width * 0.92, label=label, color=color)
    # P99 latency spans ~3 orders of magnitude between the two sources (the
    # prototype's OS-process-spawn cost is far below a realistic FaaS cold
    # start -- see the scale-down note in prototype_validation.py); a log
    # axis is what makes both series legible on one panel, and is itself
    # an honest depiction of that gap rather than a way to hide it.
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(policies)
    axes[0].set_ylabel("P99 latency (ms, log scale)")
    axes[0].set_title("(a) P99 latency")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(policies)
    axes[1].set_ylabel("Cold-start ratio (%)")
    axes[1].set_title("(b) Cold-start ratio")
    axes[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.34))
    fig.suptitle("Simulator vs. real-process prototype (same trace shape)", y=1.12, fontsize=10)
    _save(fig, path)


def generate_all(results_dir: Path, plots_dir: Path) -> None:
    results_dir = Path(results_dir)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    from run_all_experiments import DEFAULT_SCENARIOS

    scenarios = DEFAULT_SCENARIOS
    main_schedulers = ["round_robin", "least_loaded", "reactive_autoscaling", "static_warm_pool", "pcg_s"]
    predictive_schedulers = ["hint_prewarming", "mpc_scheduler", "pcg_s"]

    agg_path = results_dir / "aggregated_results.csv"
    if agg_path.exists():
        rows = read_csv(agg_path)
        plot_p99_latency(rows, scenarios, main_schedulers, plots_dir / "p99_latency_comparison.png")
        plot_cold_start_ratio(rows, scenarios, main_schedulers, plots_dir / "cold_start_ratio_comparison.png")
        plot_sla_violation_rate(rows, scenarios, main_schedulers, plots_dir / "sla_violation_rate_comparison.png")
        plot_idle_cost(rows, scenarios, main_schedulers, plots_dir / "idle_cost_comparison.png")
        plot_latency_cost_tradeoff(rows, scenarios, main_schedulers, plots_dir / "latency_cost_tradeoff.png")
        plot_p99_latency(rows, scenarios, predictive_schedulers, plots_dir / "predictive_baselines_p99_comparison.png")
        plot_cold_start_ratio(rows, scenarios, predictive_schedulers, plots_dir / "predictive_baselines_cold_start_comparison.png")
        print(f"  wrote comparison plots from {agg_path}")

    workload_trace_path = results_dir / "workload_rate_trace.csv"
    arrival_trace_path = results_dir / "pcgs_arrival_rate_trace.csv"
    warm_trace_path = results_dir / "pcgs_warm_pool_trace.csv"
    if workload_trace_path.exists() and arrival_trace_path.exists() and warm_trace_path.exists():
        plot_burst_timeline(
            read_csv(workload_trace_path), read_csv(arrival_trace_path), read_csv(warm_trace_path),
            plots_dir / "burst_timeline_pcgs.png",
        )
        print("  wrote burst_timeline_pcgs.png")

    sensitivity_path = results_dir / "pcgs_sensitivity_results.csv"
    if sensitivity_path.exists():
        plot_sensitivity(read_csv(sensitivity_path), plots_dir / "pcgs_sensitivity.png")
        print("  wrote pcgs_sensitivity.png")

    ablation_path = results_dir / "ablation_aggregated_results.csv"
    if ablation_path.exists():
        plot_ablation(read_csv(ablation_path), scenarios, plots_dir / "ablation_comparison.png")
        print("  wrote ablation_comparison.png")

    realism_path = results_dir / "realism_aggregated_results.csv"
    if realism_path.exists():
        plot_realism_impact(read_csv(realism_path), scenarios, main_schedulers, plots_dir / "realism_impact.png")
        print("  wrote realism_impact.png")

    decomp_path = results_dir / "realism_decomposition_aggregated_results.csv"
    if decomp_path.exists():
        from run_all_experiments import REALISM_DECOMPOSITION_SCENARIOS

        plot_realism_decomposition(read_csv(decomp_path), REALISM_DECOMPOSITION_SCENARIOS, plots_dir / "realism_decomposition.png")
        print("  wrote realism_decomposition.png")

    twod_path = results_dir / "pcgs_2d_sensitivity_results.csv"
    if twod_path.exists():
        rows_2d = read_csv(twod_path)
        plot_2d_sweep_heatmap(rows_2d, "alpha_kappa", plots_dir / "sensitivity_2d_alpha_kappa.png")
        plot_2d_sweep_heatmap(rows_2d, "epsilon_control_interval", plots_dir / "sensitivity_2d_epsilon_control_interval.png")
        print("  wrote sensitivity_2d_alpha_kappa.png, sensitivity_2d_epsilon_control_interval.png")

    azure_path = results_dir / "azure_trace_aggregated_results.csv"
    if azure_path.exists():
        from run_all_experiments import AZURE_TRACE_SCENARIOS

        rows_azure = read_csv(azure_path)
        all_schedulers = [
            "round_robin", "least_loaded", "reactive_autoscaling", "static_warm_pool",
            "hint_prewarming", "mpc_scheduler", "pcg_s",
        ]
        plot_p99_latency(rows_azure, AZURE_TRACE_SCENARIOS, all_schedulers, plots_dir / "azure_trace_p99_comparison.png")
        plot_cold_start_ratio(rows_azure, AZURE_TRACE_SCENARIOS, all_schedulers, plots_dir / "azure_trace_cold_start_comparison.png")
        plot_azure_trace_comparison(rows_azure, AZURE_TRACE_SCENARIOS, all_schedulers, plots_dir / "azure_trace_comparison.png")
        print("  wrote Azure trace comparison plots")

    generalization_path = results_dir / "synthetic_azure_generalization.csv"
    if generalization_path.exists():
        plot_generalization(read_csv(generalization_path), plots_dir / "synthetic_azure_generalization.png")
        print("  wrote synthetic_azure_generalization.png")

    overhead_path = results_dir / "scheduler_overhead_results.csv"
    if overhead_path.exists():
        plot_scheduler_overhead(read_csv(overhead_path), plots_dir / "scheduler_overhead_scalability.png")
        print("  wrote scheduler_overhead_scalability.png")

    prototype_path = results_dir / "prototype_validation_results.csv"
    if prototype_path.exists():
        plot_prototype_validation(read_csv(prototype_path), plots_dir / "prototype_validation.png")
        print("  wrote prototype_validation.png")


if __name__ == "__main__":
    generate_all(Path("results"), Path("plots"))
