from __future__ import annotations

import argparse
import csv
import html
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SchedulerConfig, SimulationConfig
from src.metrics import (
    aggregate_metrics,
    compute_metrics,
    export_aggregated_rows,
    export_arrival_rate_trace,
    export_metric_rows,
    export_warm_pool_trace,
)
from src.schedulers import create_scheduler, default_scheduler_names
from src.simulator import ServerlessSimulator
from src.utils import ensure_dir, read_csv, stable_hash_int, write_csv
from src.workloads import build_named_workload


DEFAULT_SCENARIOS = [
    "light_load",
    "moderate_load",
    "high_load",
    "sudden_burst",
    "sustained_burst",
    "diurnal_spike",
    "multi_tenant_contention",
    "core_constrained",
]


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def simulation_config_from_dict(raw: dict, seed: int, duration_override: float | None = None) -> SimulationConfig:
    simulation = raw.get("simulation", {})
    if duration_override is not None:
        simulation = {**simulation, "duration": duration_override}
    return SimulationConfig(**simulation, random_seed=seed)


def scheduler_config_from_dict(raw: dict) -> SchedulerConfig:
    return SchedulerConfig(**raw.get("scheduler", {}))


def scenario_simulation_config(base: SimulationConfig, scenario: str) -> SimulationConfig:
    if scenario == "core_constrained":
        return replace(base, num_nodes=2, cores_per_node=3)
    return base


def write_workload_rate_trace(path: Path, scenario: str, trace: Iterable[tuple[float, float]]) -> None:
    rows = [{"scenario": scenario, "time": time, "arrival_rate": rate} for time, rate in trace]
    write_csv(path, rows, ["scenario", "time", "arrival_rate"])


def run_suite(config_path: Path, quick: bool = False, skip_plots: bool = False) -> None:
    raw_config = load_config(config_path)
    repetitions = int(raw_config.get("repetitions", 5))
    scenarios = list(raw_config.get("scenarios", DEFAULT_SCENARIOS))
    schedulers = list(raw_config.get("schedulers", default_scheduler_names()))
    base_seed = int(raw_config.get("base_seed", 252))
    duration_override = None

    if quick:
        repetitions = 1
        scenarios = ["sudden_burst"]
        duration_override = 35.0

    results_dir = ensure_dir(ROOT / "results")
    plots_dir = ensure_dir(ROOT / "plots")
    metric_rows: List[dict] = []
    pcgs_warm_trace = []
    pcgs_arrival_trace = []

    scheduler_config = scheduler_config_from_dict(raw_config)

    for run_id in range(repetitions):
        for scenario in scenarios:
            seed = base_seed + run_id * 1000 + stable_hash_int(scenario) % 997
            base_sim_config = simulation_config_from_dict(raw_config, seed, duration_override)
            sim_config = scenario_simulation_config(base_sim_config, scenario)
            workload = build_named_workload(scenario, sim_config.duration, seed)
            if run_id == 0 and scenario == "sudden_burst" and workload.rate_trace:
                write_workload_rate_trace(results_dir / "workload_rate_trace.csv", scenario, workload.rate_trace)

            for scheduler_name in schedulers:
                scheduler = create_scheduler(scheduler_name, scheduler_config)
                simulator = ServerlessSimulator(sim_config)
                output = simulator.run(workload, scheduler, scenario_name=scenario)
                metric_rows.append(
                    compute_metrics(
                        output,
                        sla_latency_threshold=sim_config.sla_latency_threshold,
                        run_id=run_id,
                        seed=seed,
                    )
                )

                if scheduler.name == "pcg_s" and run_id == 0:
                    pcgs_warm_trace.extend(output.warm_pool_trace)
                    pcgs_arrival_trace.extend(output.arrival_rate_trace)

                print(
                    f"[run {run_id + 1}/{repetitions}] {scenario:24s} "
                    f"{scheduler.name:22s} completed={len(output.results)} "
                    f"p99={metric_rows[-1]['p99_latency']:.4f}s"
                )

    raw_path = results_dir / "raw_results.csv"
    aggregate_path = results_dir / "aggregated_results.csv"
    warm_trace_path = results_dir / "pcgs_warm_pool_trace.csv"
    arrival_trace_path = results_dir / "pcgs_arrival_rate_trace.csv"

    export_metric_rows(raw_path, metric_rows)
    aggregated = aggregate_metrics(metric_rows)
    export_aggregated_rows(aggregate_path, aggregated)
    export_warm_pool_trace(warm_trace_path, pcgs_warm_trace)
    export_arrival_rate_trace(arrival_trace_path, pcgs_arrival_trace)
    run_pcgs_sensitivity(raw_config, results_dir, quick=quick)

    if not skip_plots:
        generate_plots(results_dir, plots_dir)

    print(f"\nSaved raw metrics to {raw_path}")
    print(f"Saved aggregated metrics to {aggregate_path}")
    print(f"Saved PCG-S traces to {warm_trace_path} and {arrival_trace_path}")
    if not skip_plots:
        print(f"Saved plots to {plots_dir}")


def run_pcgs_sensitivity(raw_config: dict, results_dir: Path, quick: bool = False) -> None:
    base_seed = int(raw_config.get("base_seed", 252)) + 404
    base_scheduler_config = scheduler_config_from_dict(raw_config)
    base_sim_config = simulation_config_from_dict(raw_config, base_seed, 35.0 if quick else None)
    scenario = "sudden_burst"
    workload = build_named_workload(scenario, base_sim_config.duration, base_seed)
    rows = []
    parameter_sets = [
        {"alpha": 0.30, "kappa": base_scheduler_config.kappa},
        {"alpha": 0.55, "kappa": base_scheduler_config.kappa},
        {"alpha": 0.80, "kappa": base_scheduler_config.kappa},
        {"alpha": base_scheduler_config.alpha, "kappa": 0.75},
        {"alpha": base_scheduler_config.alpha, "kappa": 1.50},
        {"alpha": base_scheduler_config.alpha, "kappa": 2.50},
    ]
    for index, parameters in enumerate(parameter_sets):
        scheduler_config = replace(base_scheduler_config, **parameters)
        scheduler = create_scheduler("pcg_s", scheduler_config)
        output = ServerlessSimulator(base_sim_config).run(workload, scheduler, scenario_name=f"{scenario}_sensitivity")
        metrics = compute_metrics(output, base_sim_config.sla_latency_threshold, run_id=index, seed=base_seed)
        rows.append(
            {
                "alpha": parameters["alpha"],
                "kappa": parameters["kappa"],
                "p99_latency": metrics["p99_latency"],
                "idle_warm_container_cost": metrics["idle_warm_container_cost"],
                "cold_start_ratio": metrics["cold_start_ratio"],
                "sla_violation_rate": metrics["sla_violation_rate"],
            }
        )
    write_csv(
        results_dir / "pcgs_sensitivity_results.csv",
        rows,
        [
            "alpha",
            "kappa",
            "p99_latency",
            "idle_warm_container_cost",
            "cold_start_ratio",
            "sla_violation_rate",
        ],
    )


def _float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, 0.0) or 0.0)


def generate_plots(results_dir: Path, plots_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; writing SVG fallback plots instead.")
        generate_svg_fallback_plots(results_dir, plots_dir)
        return

    aggregated = read_csv(results_dir / "aggregated_results.csv")
    if not aggregated:
        return

    scheduler_order = default_scheduler_names()
    scenario_order = DEFAULT_SCENARIOS

    def grouped_bar(metric: str, ylabel: str, title: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(14, 5.8))
        scenarios = [scenario for scenario in scenario_order if any(row["scenario"] == scenario for row in aggregated)]
        x = np.arange(len(scenarios))
        width = 0.15
        for index, scheduler in enumerate(scheduler_order):
            values = []
            for scenario in scenarios:
                row = next(
                    (
                        item
                        for item in aggregated
                        if item["scenario"] == scenario and item["scheduler"] == scheduler
                    ),
                    None,
                )
                values.append(_float(row, metric) if row else 0.0)
            ax.bar(x + (index - 2) * width, values, width=width, label=scheduler)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncols=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / filename, dpi=180)
        plt.close(fig)

    grouped_bar("p99_latency_mean", "P99 latency (s)", "P99 latency comparison", "p99_latency_comparison.png")
    grouped_bar("cold_start_ratio_mean", "Cold-start ratio", "Cold-start ratio comparison", "cold_start_ratio_comparison.png")
    grouped_bar("idle_warm_container_cost_mean", "Idle warm-container cost", "Idle cost comparison", "idle_cost_comparison.png")
    grouped_bar("sla_violation_rate_mean", "SLA violation rate", "SLA violation rate comparison", "sla_violation_rate_comparison.png")

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for scheduler in scheduler_order:
        rows = [row for row in aggregated if row["scheduler"] == scheduler]
        if not rows:
            continue
        avg_cost = float(np.mean([_float(row, "idle_warm_container_cost_mean") for row in rows]))
        avg_p99 = float(np.mean([_float(row, "p99_latency_mean") for row in rows]))
        ax.scatter(avg_cost, avg_p99, s=70, label=scheduler)
        ax.annotate(scheduler, (avg_cost, avg_p99), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Mean idle warm-container cost")
    ax.set_ylabel("Mean P99 latency (s)")
    ax.set_title("Latency-cost tradeoff")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "latency_cost_tradeoff.png", dpi=180)
    plt.close(fig)

    plot_burst_timeline(results_dir, plots_dir, plt)
    plot_sensitivity(results_dir, plots_dir, plt)


def plot_burst_timeline(results_dir: Path, plots_dir: Path, plt) -> None:
    rate_path = results_dir / "workload_rate_trace.csv"
    warm_path = results_dir / "pcgs_warm_pool_trace.csv"
    arrival_path = results_dir / "pcgs_arrival_rate_trace.csv"
    if not (rate_path.exists() and warm_path.exists() and arrival_path.exists()):
        return
    rate_rows = [row for row in read_csv(rate_path) if row["scenario"] == "sudden_burst"]
    warm_rows = [
        row
        for row in read_csv(warm_path)
        if row["scenario_name"] == "sudden_burst" and row["function_id"] == "image-resize"
    ]
    arrival_rows = [
        row
        for row in read_csv(arrival_path)
        if row["scenario_name"] == "sudden_burst" and row["function_id"] == "image-resize"
    ]
    if not rate_rows or not warm_rows:
        return

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot([_float(row, "time") for row in rate_rows], [_float(row, "arrival_rate") for row in rate_rows], label="arrival rate", color="#2f6f9f")
    if arrival_rows:
        ax1.step([_float(row, "time") for row in arrival_rows], [_float(row, "safe_rate") for row in arrival_rows], where="post", label="PCG-S safe rate", color="#5b8c5a", alpha=0.85)
    ax1.set_xlabel("Simulation time (s)")
    ax1.set_ylabel("Arrival rate (invocations/s)")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.step([_float(row, "time") for row in warm_rows], [_float(row, "target") for row in warm_rows], where="post", label="warm target", color="#c77d28")
    ax2.set_ylabel("Warm containers")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    ax1.set_title("PCG-S burst response timeline")
    fig.tight_layout()
    fig.savefig(plots_dir / "burst_timeline_pcgs.png", dpi=180)
    plt.close(fig)


def plot_sensitivity(results_dir: Path, plots_dir: Path, plt) -> None:
    path = results_dir / "pcgs_sensitivity_results.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    costs = [_float(row, "idle_warm_container_cost") for row in rows]
    p99s = [_float(row, "p99_latency") for row in rows]
    colors = [_float(row, "alpha") for row in rows]
    scatter = ax.scatter(costs, p99s, c=colors, cmap="viridis", s=85)
    for row, cost, p99 in zip(rows, costs, p99s):
        ax.annotate(f"a={float(row['alpha']):.2f}, k={float(row['kappa']):.2f}", (cost, p99), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Idle warm-container cost")
    ax.set_ylabel("P99 latency (s)")
    ax.set_title("PCG-S sensitivity: alpha and kappa")
    ax.grid(alpha=0.25)
    fig.colorbar(scatter, ax=ax, label="alpha")
    fig.tight_layout()
    fig.savefig(plots_dir / "pcgs_sensitivity.png", dpi=180)
    plt.close(fig)


SVG_COLORS = ["#2f6f9f", "#c77d28", "#5b8c5a", "#8d5a97", "#c44536"]


def _svg(path: Path, width: int, height: int, body: str) -> None:
    path.write_text(
        "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                body,
                "</svg>",
            ]
        ),
        encoding="utf-8",
    )


def _label(text: str, x: float, y: float, size: int = 12, anchor: str = "middle", weight: str = "normal") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" '
        f'font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="#222">'
        f"{html.escape(text)}</text>"
    )


def _line(points: list[tuple[float, float]], color: str, width: float = 2.0) -> str:
    if not points:
        return ""
    data = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{data}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'


def generate_svg_fallback_plots(results_dir: Path, plots_dir: Path) -> None:
    aggregated = read_csv(results_dir / "aggregated_results.csv")
    if not aggregated:
        return

    def grouped_bar_svg(metric: str, title: str, ylabel: str, filename: str) -> None:
        width, height = 1180, 560
        left, top, chart_w, chart_h = 75, 55, 980, 360
        scenarios = [scenario for scenario in DEFAULT_SCENARIOS if any(row["scenario"] == scenario for row in aggregated)]
        schedulers = default_scheduler_names()
        max_value = max((_float(row, metric) for row in aggregated), default=1.0) or 1.0
        group_w = chart_w / max(1, len(scenarios))
        bar_w = group_w / (len(schedulers) + 1.5)
        parts = [
            _label(title, width / 2, 28, 18, weight="bold"),
            _label(ylabel, 20, top + chart_h / 2, 12, anchor="middle"),
            f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#333"/>',
        ]
        for tick in range(6):
            value = max_value * tick / 5
            y = top + chart_h - (value / max_value) * chart_h
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#eee"/>')
            parts.append(_label(f"{value:.2g}", left - 8, y + 4, 10, anchor="end"))
        for scenario_index, scenario in enumerate(scenarios):
            group_x = left + scenario_index * group_w
            parts.append(_label(scenario.replace("_", " "), group_x + group_w / 2, top + chart_h + 35, 10))
            for scheduler_index, scheduler in enumerate(schedulers):
                row = next((item for item in aggregated if item["scenario"] == scenario and item["scheduler"] == scheduler), None)
                value = _float(row, metric) if row else 0.0
                bar_h = (value / max_value) * chart_h if max_value else 0.0
                x = group_x + 0.5 * bar_w + scheduler_index * bar_w
                y = top + chart_h - bar_h
                color = SVG_COLORS[scheduler_index % len(SVG_COLORS)]
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.85:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        legend_x = left + chart_w + 20
        for index, scheduler in enumerate(schedulers):
            y = top + 20 + index * 24
            parts.append(f'<rect x="{legend_x}" y="{y - 11}" width="14" height="14" fill="{SVG_COLORS[index % len(SVG_COLORS)]}"/>')
            parts.append(_label(scheduler, legend_x + 20, y, 11, anchor="start"))
        _svg(plots_dir / filename, width, height, "\n".join(parts))

    grouped_bar_svg("p99_latency_mean", "P99 latency comparison", "P99 latency (s)", "p99_latency_comparison.svg")
    grouped_bar_svg("cold_start_ratio_mean", "Cold-start ratio comparison", "Cold-start ratio", "cold_start_ratio_comparison.svg")
    grouped_bar_svg("idle_warm_container_cost_mean", "Idle cost comparison", "Idle warm-container cost", "idle_cost_comparison.svg")
    grouped_bar_svg("sla_violation_rate_mean", "SLA violation rate comparison", "SLA violation rate", "sla_violation_rate_comparison.svg")
    latency_cost_svg(results_dir, plots_dir, aggregated)
    burst_timeline_svg(results_dir, plots_dir)
    sensitivity_svg(results_dir, plots_dir)


def latency_cost_svg(results_dir: Path, plots_dir: Path, aggregated: list[dict[str, str]]) -> None:
    width, height = 760, 520
    left, top, chart_w, chart_h = 70, 55, 560, 360
    points = []
    for scheduler in default_scheduler_names():
        rows = [row for row in aggregated if row["scheduler"] == scheduler]
        if rows:
            cost = float(np.mean([_float(row, "idle_warm_container_cost_mean") for row in rows]))
            p99 = float(np.mean([_float(row, "p99_latency_mean") for row in rows]))
            points.append((scheduler, cost, p99))
    max_x = max((point[1] for point in points), default=1.0) or 1.0
    max_y = max((point[2] for point in points), default=1.0) or 1.0
    parts = [
        _label("Latency-cost tradeoff", width / 2, 28, 18, weight="bold"),
        f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#333"/>',
        _label("Idle warm-container cost", left + chart_w / 2, top + chart_h + 48, 12),
        _label("P99 latency", 22, top + chart_h / 2, 12),
    ]
    for index, (scheduler, cost, p99) in enumerate(points):
        x = left + (cost / max_x) * chart_w
        y = top + chart_h - (p99 / max_y) * chart_h
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{SVG_COLORS[index % len(SVG_COLORS)]}"/>')
        parts.append(_label(scheduler, x + 10, y - 8, 10, anchor="start"))
    _svg(plots_dir / "latency_cost_tradeoff.svg", width, height, "\n".join(parts))


def burst_timeline_svg(results_dir: Path, plots_dir: Path) -> None:
    rate_path = results_dir / "workload_rate_trace.csv"
    warm_path = results_dir / "pcgs_warm_pool_trace.csv"
    arrival_path = results_dir / "pcgs_arrival_rate_trace.csv"
    if not (rate_path.exists() and warm_path.exists() and arrival_path.exists()):
        return
    rate_rows = [row for row in read_csv(rate_path) if row["scenario"] == "sudden_burst"]
    warm_rows = [row for row in read_csv(warm_path) if row["scenario_name"] == "sudden_burst" and row["function_id"] == "image-resize"]
    arrival_rows = [row for row in read_csv(arrival_path) if row["scenario_name"] == "sudden_burst" and row["function_id"] == "image-resize"]
    if not rate_rows or not warm_rows:
        return
    width, height = 900, 540
    left, top, chart_w, chart_h = 70, 55, 720, 350
    max_time = max(_float(row, "time") for row in rate_rows + warm_rows)
    max_rate = max([_float(row, "arrival_rate") for row in rate_rows] + [_float(row, "safe_rate") for row in arrival_rows] + [1.0])
    max_warm = max([_float(row, "target") for row in warm_rows] + [1.0])

    def map_rate(row: dict[str, str], key: str) -> tuple[float, float]:
        return (left + (_float(row, "time") / max_time) * chart_w, top + chart_h - (_float(row, key) / max_rate) * chart_h)

    def map_warm(row: dict[str, str]) -> tuple[float, float]:
        return (left + (_float(row, "time") / max_time) * chart_w, top + chart_h - (_float(row, "target") / max_warm) * chart_h)

    parts = [
        _label("PCG-S burst response timeline", width / 2, 28, 18, weight="bold"),
        f'<rect x="{left}" y="{top}" width="{chart_w}" height="{chart_h}" fill="#fafafa" stroke="#ddd"/>',
        _line([map_rate(row, "arrival_rate") for row in rate_rows], "#2f6f9f", 2.2),
        _line([map_rate(row, "safe_rate") for row in arrival_rows], "#5b8c5a", 2.0),
        _line([map_warm(row) for row in warm_rows], "#c77d28", 2.0),
        _label("arrival rate / safe rate / warm target (scaled)", left + chart_w / 2, top + chart_h + 42, 12),
    ]
    _svg(plots_dir / "burst_timeline_pcgs.svg", width, height, "\n".join(parts))


def sensitivity_svg(results_dir: Path, plots_dir: Path) -> None:
    path = results_dir / "pcgs_sensitivity_results.csv"
    if not path.exists():
        return
    rows = read_csv(path)
    if not rows:
        return
    width, height = 760, 520
    left, top, chart_w, chart_h = 70, 55, 560, 360
    max_x = max(_float(row, "idle_warm_container_cost") for row in rows) or 1.0
    max_y = max(_float(row, "p99_latency") for row in rows) or 1.0
    parts = [
        _label("PCG-S sensitivity: alpha and kappa", width / 2, 28, 18, weight="bold"),
        f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#333"/>',
        _label("Idle warm-container cost", left + chart_w / 2, top + chart_h + 48, 12),
        _label("P99 latency", 24, top + chart_h / 2, 12),
    ]
    for index, row in enumerate(rows):
        x = left + (_float(row, "idle_warm_container_cost") / max_x) * chart_w
        y = top + chart_h - (_float(row, "p99_latency") / max_y) * chart_h
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{SVG_COLORS[index % len(SVG_COLORS)]}"/>')
        parts.append(_label(f"a={float(row['alpha']):.2f}, k={float(row['kappa']):.2f}", x + 9, y - 7, 10, anchor="start"))
    _svg(plots_dir / "pcgs_sensitivity.svg", width, height, "\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PCG-S serverless scheduling experiments.")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "experiment_config.yaml")
    parser.add_argument("--quick", action="store_true", help="Run a short smoke-test experiment.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib plot generation.")
    parser.add_argument("--plots-only", action="store_true", help="Generate plots from existing CSVs without rerunning experiments.")
    args = parser.parse_args()
    if args.plots_only:
        generate_plots(ROOT / "results", ensure_dir(ROOT / "plots"))
    else:
        run_suite(args.config, quick=args.quick, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()
