"""Experiment orchestration for the PCG-S evaluation.

Produces (under --output-dir, default 'results/' and 'plots/'):
  results/raw_results.csv                 per-run metrics, main battery (7 schedulers)
  results/aggregated_results.csv          mean/std/sem/ci95 per scenario x scheduler
  results/ablation_raw_results.csv        per-run metrics, PCG-S + 4 single-component ablations
  results/ablation_aggregated_results.csv aggregated ablation results
  results/realism_raw_results.csv         per-run metrics, idealized vs realistic x scenario x scheduler
  results/realism_aggregated_results.csv  aggregated realism-impact results
  results/pcgs_sensitivity_results.csv    one-at-a-time parameter sensitivity sweep
  results/workload_rate_trace.csv         one illustrative run's offered-load trace
  results/pcgs_arrival_rate_trace.csv     one illustrative PCG-S run's forecast trace
  results/pcgs_warm_pool_trace.csv        one illustrative PCG-S run's warm-pool trace
  results/azure_trace_window_manifest.csv exact provenance/mapping for three Azure windows
  results/paired_comparisons.csv          paired CIs, effect sizes, and focused tests
  results/ablation_relative_changes.csv   four-metric percent change vs full PCG-S
  results/scheduler_overhead_*.csv         actual wall-clock scalability benchmark
  plots/*.png                             all figures used in the paper

Run `python3 experiments/run_all_experiments.py --help` for options; `--quick`
runs a fast, low-repetition pass useful while iterating.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, SchedulerConfig, SimulationConfig, idealized_simulation_config
from src.metrics import (
    aggregate_metrics,
    compute_metrics,
    export_aggregated_rows,
    export_arrival_rate_trace,
    export_metric_rows,
    export_warm_pool_trace,
)
from src.schedulers import ablation_scheduler_names, create_scheduler, default_scheduler_names
from src.simulator import ServerlessSimulator
from src.utils import ensure_dir, stable_hash_int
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
    "flash_crowd",
    "mixed_sla",
]

# core_constrained is deliberately run on a smaller cluster (2 nodes x 3
# cores = 6 cores, vs. the 4x4=16-core default) -- that reduced capacity is
# the entire point of the scenario. See workloads.build_named_workload's
# core_constrained branch for the offered-load reasoning.
SCENARIO_SIM_OVERRIDES: Dict[str, Dict[str, int]] = {
    "core_constrained": {"num_nodes": 2, "cores_per_node": 3},
    # Azure replays use 8 real, co-located functions on a capacity-matched
    # 35-core cluster. Duration is taken from each Workload (three 20-minute
    # representative windows), rather than repeated here.
    "azure_trace": {"num_nodes": 7, "cores_per_node": 5, "node_memory_mb": 16384},
    "azure_trace_low": {"num_nodes": 7, "cores_per_node": 5, "node_memory_mb": 16384},
    "azure_trace_bursty": {"num_nodes": 7, "cores_per_node": 5, "node_memory_mb": 16384},
    "azure_trace_high": {"num_nodes": 7, "cores_per_node": 5, "node_memory_mb": 16384},
}

AZURE_TRACE_SCENARIOS = ["azure_trace_low", "azure_trace_bursty", "azure_trace_high"]


def _seed_for(base_seed: int, scenario: str, run_id: int, salt: int = 0) -> int:
    return base_seed + run_id * 1000 + stable_hash_int(scenario) % 997 + salt


def _sim_config_for(
    scenario: str, template: SimulationConfig, seed: int, workload_duration: float | None = None
) -> SimulationConfig:
    overrides = SCENARIO_SIM_OVERRIDES.get(scenario, {})
    if workload_duration is not None:
        overrides = {**overrides, "duration": workload_duration}
    return replace(template, random_seed=seed, **overrides)


def _progress(done: int, total: int, label: str, t_start: float) -> None:
    if total <= 0:
        return
    step = max(1, total // 20)
    if done % step == 0 or done == total:
        elapsed = time.perf_counter() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        print(f"[{label}] {done}/{total} ({100.0 * done / total:5.1f}%)  elapsed={elapsed:6.1f}s  eta={eta:6.1f}s", flush=True)


def run_battery(
    scenarios: Sequence[str],
    scheduler_names: Sequence[str],
    repetitions: int,
    base_seed: int,
    sim_template: SimulationConfig,
    sched_config: SchedulerConfig,
    label: str = "battery",
) -> List[dict]:
    rows: List[dict] = []
    total = len(scenarios) * repetitions
    done = 0
    t_start = time.perf_counter()
    for scenario in scenarios:
        for run_id in range(repetitions):
            seed = _seed_for(base_seed, scenario, run_id)
            workload = build_named_workload(scenario, sim_template.duration, seed)
            sim_config = _sim_config_for(scenario, sim_template, seed, workload.duration)
            for scheduler_name in scheduler_names:
                scheduler = create_scheduler(scheduler_name, sched_config)
                output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                rows.append(
                    compute_metrics(
                        output,
                        sla_latency_threshold=sim_config.sla_latency_threshold,
                        run_id=run_id,
                        seed=seed,
                    )
                )
            done += 1
            _progress(done, total, label, t_start)
    return rows


def run_realism_impact_battery(
    scenarios: Sequence[str],
    scheduler_names: Sequence[str],
    repetitions: int,
    base_seed: int,
    sim_template: SimulationConfig,
    sched_config: SchedulerConfig,
) -> List[dict]:
    """For every (scenario, scheduler), run both the idealized simulator
    (every realism extension disabled -- the original optimistic model) and
    the realistic one, so the paper can report the delta directly rather
    than asserting it (Reviewer comment 3)."""

    rows: List[dict] = []
    total = len(scenarios) * repetitions * 2
    done = 0
    t_start = time.perf_counter()
    for scenario in scenarios:
        for run_id in range(repetitions):
            seed = _seed_for(base_seed, scenario, run_id, salt=5_000_000)
            workload = build_named_workload(scenario, sim_template.duration, seed)
            overrides = SCENARIO_SIM_OVERRIDES.get(scenario, {})
            for regime, sim_config in (
                ("idealized", idealized_simulation_config(random_seed=seed, duration=sim_template.duration, **overrides)),
                ("realistic", replace(sim_template, random_seed=seed, **overrides)),
            ):
                for scheduler_name in scheduler_names:
                    scheduler = create_scheduler(scheduler_name, sched_config)
                    output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                    row = compute_metrics(
                        output, sla_latency_threshold=sim_config.sla_latency_threshold, run_id=run_id, seed=seed
                    )
                    row["scenario"] = f"{scenario}__{regime}"
                    rows.append(row)
                done += 1
                _progress(done, total, "realism", t_start)
    return rows


SENSITIVITY_SCENARIOS = ["sudden_burst", "multi_tenant_contention"]

# One-at-a-time sweeps around the paper's chosen defaults (Reviewer comment
# 5): every *other* parameter is held at its default value from
# SchedulerConfig while the named one is varied across this grid.
SENSITIVITY_GRID: Dict[str, List[float]] = {
    "alpha": [0.15, 0.35, 0.55, 0.75, 0.95],
    "kappa": [0.0, 0.75, 1.5, 2.25, 3.0],
    "cold_start_target": [0.001, 0.005, 0.01, 0.05, 0.10],
    "control_interval": [1.0, 2.5, 5.0, 10.0, 20.0],
    "prediction_window": [2.0, 3.5, 5.0, 7.5, 10.0],
    "slack_delta": [0.0, 1.0, 2.0, 3.5, 5.0],
}

# 2D parameter sweeps (user request point 6): full grids over pairs of
# parameters, evaluated on one scenario each, to check whether the chosen
# defaults sit in a robust region or a knife-edge.
TWOD_SWEEPS: Dict[str, Dict[str, object]] = {
    "alpha_kappa": {
        "scenario": "multi_tenant_contention",
        "x_param": "alpha",
        "x_values": [0.15, 0.35, 0.55, 0.75, 0.95],
        "y_param": "kappa",
        "y_values": [0.0, 0.75, 1.5, 2.25, 3.0],
    },
    "epsilon_control_interval": {
        "scenario": "sudden_burst",
        "x_param": "cold_start_target",
        "x_values": [0.001, 0.005, 0.01, 0.05, 0.10],
        "y_param": "control_interval",
        "y_values": [1.0, 2.5, 5.0, 10.0, 20.0],
    },
}

# Individual realism-extension decomposition (user request point 4): every
# extension re-enabled ONE AT A TIME against an otherwise-idealized
# baseline, plus all-enabled, so each mechanism's own contribution to the
# idealized-vs-realistic gap (Section on realism impact) can be isolated
# rather than only observed in aggregate.
REALISM_KNOBS: Dict[str, Dict[str, object]] = {
    "provisioning_delay": {"warm_pool_provision_delay": 1.5},
    "telemetry_noise": {"telemetry_noise_std": 0.08},
    "image_pull_caching": {"image_pull_penalty_s": 0.9},
    "network_contention": {"network_base_latency_s": 0.0015, "network_contention_coeff_s": 0.02},
    "memory_pressure": {"memory_pressure_enabled": True},
    "scheduler_overhead": {"per_core_eval_overhead_s": 2.0e-6, "per_function_state_overhead_s": 5.0e-6},
}
REALISM_DECOMPOSITION_SCENARIOS = ["light_load", "sudden_burst", "multi_tenant_contention"]
REALISM_DECOMPOSITION_SCHEDULERS = ["round_robin", "pcg_s"]


def run_sensitivity_study(
    repetitions: int,
    base_seed: int,
    sim_template: SimulationConfig,
) -> List[dict]:
    rows: List[dict] = []
    default_config = SchedulerConfig()
    total = sum(len(values) for values in SENSITIVITY_GRID.values()) * len(SENSITIVITY_SCENARIOS) * repetitions
    done = 0
    t_start = time.perf_counter()
    for parameter, values in SENSITIVITY_GRID.items():
        for value in values:
            sched_config = replace(default_config, **{parameter: value})
            for scenario in SENSITIVITY_SCENARIOS:
                for run_id in range(repetitions):
                    seed = _seed_for(base_seed, f"{scenario}:{parameter}:{value}", run_id, salt=9_000_000)
                    workload = build_named_workload(scenario, sim_template.duration, seed)
                    sim_config = _sim_config_for(scenario, sim_template, seed, workload.duration)
                    scheduler = create_scheduler("pcg_s", sched_config)
                    output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                    row = compute_metrics(
                        output, sla_latency_threshold=sim_config.sla_latency_threshold, run_id=run_id, seed=seed
                    )
                    row["parameter"] = parameter
                    row["value"] = value
                    row["is_default"] = value == getattr(default_config, parameter)
                    rows.append(row)
                    done += 1
                _progress(done, total, "sensitivity", t_start)
    return rows


def export_sensitivity_rows(path: Path, rows: List[dict]) -> None:
    grouped: Dict[tuple, List[dict]] = {}
    for row in rows:
        key = (row["parameter"], row["value"], row["scenario"])
        grouped.setdefault(key, []).append(row)

    metric_names = ["p99_latency", "mean_latency", "cold_start_ratio", "sla_violation_rate", "idle_warm_container_cost"]
    out_rows = []
    for (parameter, value, scenario), items in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        out = {
            "parameter": parameter,
            "value": value,
            "scenario": scenario,
            "is_default": items[0]["is_default"],
            "runs": len(items),
        }
        for metric in metric_names:
            values = [float(item[metric]) for item in items]
            n = len(values)
            mean_value = statistics.fmean(values) if values else 0.0
            std_value = statistics.stdev(values) if n > 1 else 0.0
            out[f"{metric}_mean"] = mean_value
            out[f"{metric}_std"] = std_value
            out[f"{metric}_sem"] = std_value / (n ** 0.5) if n > 1 else 0.0
        out_rows.append(out)

    fieldnames = list(out_rows[0].keys()) if out_rows else ["parameter", "value", "scenario"]
    from src.utils import write_csv

    write_csv(path, out_rows, fieldnames)


def run_2d_sweep(sweep_name: str, repetitions: int, base_seed: int, sim_template: SimulationConfig) -> List[dict]:
    """Full grid over a pair of PCG-S parameters (user request point 6),
    holding every other parameter at its SchedulerConfig default."""

    spec = TWOD_SWEEPS[sweep_name]
    scenario = spec["scenario"]
    default_config = SchedulerConfig()
    rows: List[dict] = []
    total = len(spec["x_values"]) * len(spec["y_values"]) * repetitions
    done = 0
    t_start = time.perf_counter()
    for x_value in spec["x_values"]:
        for y_value in spec["y_values"]:
            sched_config = replace(default_config, **{spec["x_param"]: x_value, spec["y_param"]: y_value})
            for run_id in range(repetitions):
                seed = _seed_for(base_seed, f"{sweep_name}:{x_value}:{y_value}", run_id, salt=13_000_000)
                workload = build_named_workload(scenario, sim_template.duration, seed)
                sim_config = _sim_config_for(scenario, sim_template, seed, workload.duration)
                scheduler = create_scheduler("pcg_s", sched_config)
                output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                row = compute_metrics(
                    output, sla_latency_threshold=sim_config.sla_latency_threshold, run_id=run_id, seed=seed
                )
                row["sweep"] = sweep_name
                row["x_param"], row["x_value"] = spec["x_param"], x_value
                row["y_param"], row["y_value"] = spec["y_param"], y_value
                row["is_default"] = (x_value == getattr(default_config, spec["x_param"])) and (
                    y_value == getattr(default_config, spec["y_param"])
                )
                rows.append(row)
                done += 1
            _progress(done, total, f"2dsweep-{sweep_name}", t_start)
    return rows


def export_2d_sweep_rows(path: Path, rows: List[dict]) -> None:
    grouped: Dict[tuple, List[dict]] = {}
    for row in rows:
        key = (row["sweep"], row["x_value"], row["y_value"])
        grouped.setdefault(key, []).append(row)

    metric_names = ["p99_latency", "cold_start_ratio", "sla_violation_rate"]
    out_rows = []
    for (sweep, x_value, y_value), items in sorted(grouped.items()):
        out = {
            "sweep": sweep,
            "x_param": items[0]["x_param"],
            "x_value": x_value,
            "y_param": items[0]["y_param"],
            "y_value": y_value,
            "is_default": items[0]["is_default"],
            "runs": len(items),
        }
        for metric in metric_names:
            values = [float(item[metric]) for item in items]
            n = len(values)
            mean_value = statistics.fmean(values) if values else 0.0
            std_value = statistics.stdev(values) if n > 1 else 0.0
            out[f"{metric}_mean"] = mean_value
            out[f"{metric}_sem"] = std_value / (n ** 0.5) if n > 1 else 0.0
        out_rows.append(out)

    from src.utils import write_csv

    write_csv(path, out_rows, list(out_rows[0].keys()) if out_rows else ["sweep"])


def run_realism_decomposition(
    repetitions: int, base_seed: int, sim_template: SimulationConfig, sched_config: SchedulerConfig
) -> List[dict]:
    """Idealized baseline, each of the six realism extensions individually,
    and all-enabled -- 8 regimes total (user request point 4), isolating
    each mechanism's own contribution rather than only the aggregate
    idealized-vs-realistic gap."""

    regimes: Dict[str, Dict[str, object]] = {"idealized": {}}
    regimes.update(REALISM_KNOBS)
    regimes["all_enabled"] = {key: value for knob in REALISM_KNOBS.values() for key, value in knob.items()}

    rows: List[dict] = []
    total = len(regimes) * len(REALISM_DECOMPOSITION_SCENARIOS) * len(REALISM_DECOMPOSITION_SCHEDULERS) * repetitions
    done = 0
    t_start = time.perf_counter()
    for regime_name, overrides in regimes.items():
        for scenario in REALISM_DECOMPOSITION_SCENARIOS:
            scenario_overrides = SCENARIO_SIM_OVERRIDES.get(scenario, {})
            for run_id in range(repetitions):
                seed = _seed_for(base_seed, f"{regime_name}:{scenario}", run_id, salt=17_000_000)
                workload = build_named_workload(scenario, sim_template.duration, seed)
                sim_config = idealized_simulation_config(
                    random_seed=seed, duration=sim_template.duration, **{**scenario_overrides, **overrides}
                )
                for scheduler_name in REALISM_DECOMPOSITION_SCHEDULERS:
                    scheduler = create_scheduler(scheduler_name, sched_config)
                    output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                    row = compute_metrics(
                        output, sla_latency_threshold=sim_config.sla_latency_threshold, run_id=run_id, seed=seed
                    )
                    row["scenario"] = f"{scenario}__{regime_name}"
                    rows.append(row)
                done += 1
            _progress(done, total, "realism-decomp", t_start)
    return rows


def export_illustrative_traces(output_dir: Path, sim_template: SimulationConfig, sched_config: SchedulerConfig, base_seed: int) -> None:
    """A single sudden_burst run under PCG-S, used for the offered-load /
    forecast / warm-pool timeline figures."""

    scenario = "sudden_burst"
    seed = _seed_for(base_seed, scenario, run_id=0, salt=1)
    workload = build_named_workload(scenario, sim_template.duration, seed)
    sim_config = _sim_config_for(scenario, sim_template, seed, workload.duration)
    scheduler = create_scheduler("pcg_s", sched_config)
    output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)

    from src.utils import write_csv

    if workload.rate_trace:
        write_csv(
            output_dir / "workload_rate_trace.csv",
            [{"time": t, "rate": r} for t, r in workload.rate_trace],
            ["time", "rate"],
        )
    export_arrival_rate_trace(output_dir / "pcgs_arrival_rate_trace.csv", output.arrival_rate_trace)
    export_warm_pool_trace(output_dir / "pcgs_warm_pool_trace.csv", output.warm_pool_trace)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--repetitions", type=int, default=40, help="Repetitions for the main + ablation battery.")
    parser.add_argument("--realism-repetitions", type=int, default=15)
    parser.add_argument("--sensitivity-repetitions", type=int, default=12)
    parser.add_argument("--twod-repetitions", type=int, default=10)
    parser.add_argument("--realism-decomp-repetitions", type=int, default=10)
    parser.add_argument("--azure-trace-repetitions", type=int, default=5)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--base-seed", type=int, default=252)
    parser.add_argument("--quick", action="store_true", help="Fast low-repetition pass for iteration/debugging.")
    parser.add_argument("--skip-main", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-realism", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-2d-sweeps", action="store_true")
    parser.add_argument("--skip-realism-decomp", action="store_true")
    parser.add_argument("--skip-azure-trace", action="store_true", help="Azure trace battery is skipped by default (slow: real-time-scale, ~4min/repetition); pass --run-azure-trace to include it.")
    parser.add_argument("--run-azure-trace", action="store_true")
    parser.add_argument("--skip-prototype", action="store_true", help="Prototype validation is skipped by default (real-time-paced, ~2min); pass --run-prototype to include it.")
    parser.add_argument("--run-prototype", action="store_true")
    parser.add_argument("--run-overhead", action="store_true", help="Run the actual scheduler-overhead/scalability benchmark.")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip paired statistics and derived summaries.")
    parser.add_argument("--skip-traces", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--scenarios", nargs="*", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.quick:
        args.repetitions = min(args.repetitions, 3)
        args.realism_repetitions = min(args.realism_repetitions, 3)
        args.sensitivity_repetitions = min(args.sensitivity_repetitions, 3)
        args.twod_repetitions = min(args.twod_repetitions, 2)
        args.realism_decomp_repetitions = min(args.realism_decomp_repetitions, 2)
        args.duration = min(args.duration, 60.0)

    output_dir = ensure_dir(args.output_dir)
    plots_dir = ensure_dir(args.plots_dir)
    scenarios = args.scenarios or DEFAULT_SCENARIOS
    sim_template = SimulationConfig(duration=args.duration, random_seed=args.base_seed)
    sched_config = SchedulerConfig()

    if not args.skip_main:
        print("=== Main battery (default_scheduler_names x scenarios) ===", flush=True)
        raw_rows = run_battery(
            scenarios, default_scheduler_names(), args.repetitions, args.base_seed, sim_template, sched_config,
            label="main",
        )
        export_metric_rows(output_dir / "raw_results.csv", raw_rows)
        export_aggregated_rows(output_dir / "aggregated_results.csv", aggregate_metrics(raw_rows))
        print(f"  wrote {len(raw_rows)} raw rows")

    if not args.skip_ablation:
        print("=== Ablation battery (PCG-S + 4 single-component ablations) ===", flush=True)
        ablation_rows = run_battery(
            scenarios, ablation_scheduler_names(), args.repetitions, args.base_seed, sim_template, sched_config,
            label="ablation",
        )
        export_metric_rows(output_dir / "ablation_raw_results.csv", ablation_rows)
        export_aggregated_rows(output_dir / "ablation_aggregated_results.csv", aggregate_metrics(ablation_rows))
        print(f"  wrote {len(ablation_rows)} raw rows")

    if not args.skip_realism:
        print("=== Realism-impact battery (idealized vs realistic, all-vs-all) ===", flush=True)
        realism_rows = run_realism_impact_battery(
            scenarios, default_scheduler_names(), args.realism_repetitions, args.base_seed, sim_template, sched_config,
        )
        export_metric_rows(output_dir / "realism_raw_results.csv", realism_rows)
        export_aggregated_rows(output_dir / "realism_aggregated_results.csv", aggregate_metrics(realism_rows))
        print(f"  wrote {len(realism_rows)} raw rows")

    if not args.skip_realism_decomp:
        print("=== Realism decomposition (each extension individually + all) ===", flush=True)
        decomp_rows = run_realism_decomposition(
            args.realism_decomp_repetitions, args.base_seed, sim_template, sched_config
        )
        export_metric_rows(output_dir / "realism_decomposition_raw_results.csv", decomp_rows)
        export_aggregated_rows(output_dir / "realism_decomposition_aggregated_results.csv", aggregate_metrics(decomp_rows))
        print(f"  wrote {len(decomp_rows)} raw rows")

    if not args.skip_sensitivity:
        print("=== Parameter sensitivity sweep (1D) ===", flush=True)
        sensitivity_rows = run_sensitivity_study(args.sensitivity_repetitions, args.base_seed, sim_template)
        export_sensitivity_rows(output_dir / "pcgs_sensitivity_results.csv", sensitivity_rows)
        print(f"  wrote {len(sensitivity_rows)} raw rows")

    if not args.skip_2d_sweeps:
        print("=== Parameter sensitivity sweeps (2D) ===", flush=True)
        all_2d_rows = []
        for sweep_name in TWOD_SWEEPS:
            print(f"  -- {sweep_name} --", flush=True)
            all_2d_rows.extend(run_2d_sweep(sweep_name, args.twod_repetitions, args.base_seed, sim_template))
        export_2d_sweep_rows(output_dir / "pcgs_2d_sensitivity_results.csv", all_2d_rows)
        print(f"  wrote {len(all_2d_rows)} raw rows")

    if args.run_azure_trace and not args.skip_azure_trace:
        print("=== Azure Functions real-trace battery ===", flush=True)
        azure_rows = run_battery(
            AZURE_TRACE_SCENARIOS, default_scheduler_names(), args.azure_trace_repetitions, args.base_seed,
            sim_template, sched_config, label="azure-trace",
        )
        export_metric_rows(output_dir / "azure_trace_raw_results.csv", azure_rows)
        export_aggregated_rows(output_dir / "azure_trace_aggregated_results.csv", aggregate_metrics(azure_rows))
        from src.azure_trace import azure_trace_window_manifest
        from src.utils import write_csv

        manifest = azure_trace_window_manifest()
        write_csv(output_dir / "azure_trace_window_manifest.csv", manifest, list(manifest[0]))
        print(f"  wrote {len(azure_rows)} raw rows")

    if not args.skip_traces:
        print("=== Illustrative traces ===", flush=True)
        export_illustrative_traces(output_dir, sim_template, sched_config, args.base_seed)

    if args.run_prototype and not args.skip_prototype:
        print("=== Real-process prototype validation ===", flush=True)
        import prototype_validation

        prototype_validation.run_validation(output_dir)

    if args.run_overhead:
        print("=== Actual scheduler overhead and scalability ===", flush=True)
        import scheduler_overhead

        overhead_args = ["--output-dir", str(output_dir)]
        if args.quick:
            overhead_args.append("--quick")
        scheduler_overhead.main(overhead_args)

    required_analysis_inputs = [
        output_dir / "raw_results.csv",
        output_dir / "aggregated_results.csv",
        output_dir / "ablation_raw_results.csv",
        output_dir / "azure_trace_raw_results.csv",
        output_dir / "azure_trace_aggregated_results.csv",
    ]
    if not args.skip_analysis and all(path.exists() for path in required_analysis_inputs):
        print("=== Paired statistics and derived summaries ===", flush=True)
        import statistical_analysis

        statistical_analysis.main(["--results-dir", str(output_dir)])

    if not args.skip_plots:
        print("=== Plots ===", flush=True)
        import generate_plots

        generate_plots.generate_all(output_dir, plots_dir)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
