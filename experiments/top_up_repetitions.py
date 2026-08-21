#!/usr/bin/env python3
"""Reproduce the targeted high-variance-cell repetition top-ups.

Run after the default 40-repetition main/ablation batteries or the 5-repetition
Azure battery. Existing rows are preserved, only missing run IDs are simulated,
and the matching aggregate CSV is regenerated. Re-running is idempotent.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_all_experiments import _seed_for, _sim_config_for
from src.config import SchedulerConfig, SimulationConfig
from src.metrics import aggregate_metrics, compute_metrics, export_aggregated_rows, export_metric_rows
from src.schedulers import create_scheduler
from src.simulator import ServerlessSimulator
from src.workloads import build_named_workload

TARGETS = {
    "main": {
        ("multi_tenant_contention", "mpc_scheduler"): 100,
        ("multi_tenant_contention", "pcg_s"): 100,
        ("flash_crowd", "mpc_scheduler"): 170,
    },
    "ablation": {
        ("multi_tenant_contention", "pcg_s"): 200,
        ("multi_tenant_contention", "pcgs_no_quantile"): 200,
        ("multi_tenant_contention", "pcgs_no_safety_margin"): 200,
        ("multi_tenant_contention", "pcgs_queue_only"): 200,
    },
    "azure": {
        ("azure_trace_high", "round_robin"): 12,
        ("azure_trace_high", "least_loaded"): 12,
        ("azure_trace_high", "reactive_autoscaling"): 12,
        ("azure_trace_high", "static_warm_pool"): 12,
        ("azure_trace_high", "hint_prewarming"): 12,
        ("azure_trace_high", "mpc_scheduler"): 12,
        ("azure_trace_high", "pcg_s"): 12,
    },
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def top_up(battery: str, results_dir: Path, base_seed: int = 252, duration: float = 120.0) -> int:
    file_names = {
        "main": ("raw_results.csv", "aggregated_results.csv"),
        "ablation": ("ablation_raw_results.csv", "ablation_aggregated_results.csv"),
        "azure": ("azure_trace_raw_results.csv", "azure_trace_aggregated_results.csv"),
    }
    raw_name, aggregate_name = file_names[battery]
    raw_path = results_dir / raw_name
    if not raw_path.exists():
        raise FileNotFoundError(f"Run the base {battery} battery first: missing {raw_path}")

    rows = read_rows(raw_path)
    existing = {
        (row["scenario"], row["scheduler"], int(row["run_id"]))
        for row in rows
    }
    sim_template = SimulationConfig(duration=duration, random_seed=base_seed)
    sched_config = SchedulerConfig()
    added = 0

    for (scenario, scheduler_name), target in TARGETS[battery].items():
        for run_id in range(target):
            key = (scenario, scheduler_name, run_id)
            if key in existing:
                continue
            seed = _seed_for(base_seed, scenario, run_id)
            workload = build_named_workload(scenario, sim_template.duration, seed)
            sim_config = _sim_config_for(scenario, sim_template, seed, workload.duration)
            output = ServerlessSimulator(sim_config).run(
                workload, create_scheduler(scheduler_name, sched_config), scenario_name=scenario
            )
            rows.append(
                compute_metrics(
                    output,
                    sla_latency_threshold=sim_config.sla_latency_threshold,
                    run_id=run_id,
                    seed=seed,
                )
            )
            existing.add(key)
            added += 1
            print(f"[{battery}-topup] {scenario}/{scheduler_name}: added run {run_id + 1}/{target}", flush=True)

    export_metric_rows(raw_path, rows)
    export_aggregated_rows(results_dir / aggregate_name, aggregate_metrics(rows))
    return added


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery", choices=sorted(TARGETS), required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--base-seed", type=int, default=252)
    parser.add_argument("--duration", type=float, default=120.0)
    args = parser.parse_args(argv)
    added = top_up(args.battery, args.results_dir, args.base_seed, args.duration)
    print(f"Top-up complete: {added} rows added ({args.battery}).")


if __name__ == "__main__":
    main()
