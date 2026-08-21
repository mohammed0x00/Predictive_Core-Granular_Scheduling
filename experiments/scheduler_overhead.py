#!/usr/bin/env python3
"""Measure actual PCG-S scheduler-hook overhead and scalability.

This is a wall-clock microbenchmark, not the simulator's deterministic
``scheduler_overhead_seconds`` model.  One measured decision is the scheduler
work on an arrival: ``advance_control(arrival_time, state)`` followed by
``select_core(invocation, state)``.  Consequently HHP, MPC, and PCG-S samples
include their forecasting/provisioning control loop whenever a control epoch is
crossed; that work is naturally reflected in the upper tail and is not hidden
behind a separate synthetic cost term.

Outputs
-------
results/scheduler_overhead_raw_results.csv
    One row per repetition/configuration with mean, p95, and p99 decision time.
results/scheduler_overhead_results.csv
    Across-repetition mean, SD, SEM, and 95% CI for each reported statistic.
results/scheduler_overhead_environment.txt
    Interpreter, platform, timer, benchmark dimensions, and methodology.
"""

from __future__ import annotations

import argparse
import gc
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SchedulerConfig, SimulationConfig
from src.models import Core, FunctionProfile, Invocation, WorkerNode
from src.schedulers import SchedulerState, create_scheduler
from src.utils import ensure_dir, write_csv

BENCHMARK_SCHEDULERS = [
    "round_robin",
    "least_loaded",
    "hint_prewarming",
    "mpc_scheduler",
    "pcg_s",
]
DEFAULT_CORE_COUNTS = [8, 16, 32, 64, 128]
DEFAULT_FUNCTION_COUNTS = [1, 8, 32, 64]


def _profiles(function_count: int) -> dict[str, FunctionProfile]:
    return {
        f"function-{index:03d}": FunctionProfile(
            function_id=f"function-{index:03d}",
            tenant_id=f"tenant-{index % 8}",
            mean_execution_time=0.05 + 0.01 * (index % 5),
            mean_cold_start_time=0.30 + 0.04 * (index % 4),
            execution_cv=0.5,
            cold_start_cv=0.4,
            memory_mb=128 + 64 * (index % 4),
        )
        for index in range(function_count)
    }


def _state(total_cores: int, function_count: int, scheduler_name: str, repetition: int) -> SchedulerState:
    cores_per_node = 8
    num_nodes = total_cores // cores_per_node
    if num_nodes * cores_per_node != total_cores:
        raise ValueError("core counts must be positive multiples of 8")
    sim_config = SimulationConfig(
        num_nodes=num_nodes,
        cores_per_node=cores_per_node,
        duration=10_000.0,
        random_seed=252 + repetition,
        telemetry_noise_std=0.0,
    )
    nodes = [
        WorkerNode(
            node_id=node_id,
            memory_capacity_mb=65_536,
            cores=[Core(node_id=node_id, core_id=core_id) for core_id in range(cores_per_node)],
        )
        for node_id in range(num_nodes)
    ]
    return SchedulerState(
        sim_config=sim_config,
        scheduler_name=scheduler_name,
        scenario_name="scheduler_overhead_microbenchmark",
        function_profiles=_profiles(function_count),
        nodes=nodes,
    )


def _invocation(index: int, arrival_time: float, function_ids: list[str]) -> Invocation:
    function_id = function_ids[index % len(function_ids)]
    return Invocation(
        invocation_id=index,
        arrival_time=arrival_time,
        function_id=function_id,
        execution_time=0.08,
        cold_start_time=0.35,
        tenant_id=f"tenant-{index % 8}",
        workload_class="scheduler-overhead-microbenchmark",
    )


def measure_configuration(
    scheduler_name: str,
    total_cores: int,
    function_count: int,
    repetition: int,
    warmup_decisions: int,
    measured_decisions: int,
) -> dict:
    scheduler = create_scheduler(scheduler_name, SchedulerConfig())
    state = _state(total_cores, function_count, scheduler_name, repetition)
    scheduler.initialize(state)
    function_ids = list(state.function_profiles)
    decision_spacing_s = 0.05

    def one_decision(index: int, measured: bool) -> int:
        arrival_time = (index + 1) * decision_spacing_s
        invocation = _invocation(index, arrival_time, function_ids)
        if measured:
            started = time.perf_counter_ns()
            scheduler.advance_control(arrival_time, state)
            scheduler.select_core(invocation, state)
            elapsed = time.perf_counter_ns() - started
        else:
            scheduler.advance_control(arrival_time, state)
            scheduler.select_core(invocation, state)
            elapsed = 0
        # Match the simulator's information order: the current arrival becomes
        # visible to the next control epoch, not retroactively to this one.
        state.record_arrival(invocation)
        return elapsed

    for index in range(warmup_decisions):
        one_decision(index, measured=False)

    timings_ns = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for offset in range(measured_decisions):
            timings_ns.append(one_decision(warmup_decisions + offset, measured=True))
    finally:
        if gc_was_enabled:
            gc.enable()

    timings_us = np.asarray(timings_ns, dtype=float) / 1_000.0
    return {
        "scheduler": scheduler_name,
        "total_cores": total_cores,
        "num_functions": function_count,
        "repetition": repetition,
        "warmup_decisions": warmup_decisions,
        "measured_decisions": measured_decisions,
        "control_interval_s": scheduler.config.control_interval,
        "decision_spacing_s": decision_spacing_s,
        "mean_decision_us": float(np.mean(timings_us)),
        "p95_decision_us": float(np.percentile(timings_us, 95)),
        "p99_decision_us": float(np.percentile(timings_us, 99)),
    }


def aggregate_rows(rows: Iterable[dict]) -> list[dict]:
    groups: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        key = (str(row["scheduler"]), int(row["total_cores"]), int(row["num_functions"]))
        groups.setdefault(key, []).append(row)

    output = []
    for (scheduler, cores, functions), items in sorted(groups.items()):
        row = {
            "scheduler": scheduler,
            "total_cores": cores,
            "num_functions": functions,
            "repetitions": len(items),
            "measured_decisions_per_repetition": int(items[0]["measured_decisions"]),
        }
        for metric in ("mean_decision_us", "p95_decision_us", "p99_decision_us"):
            values = [float(item[metric]) for item in items]
            mean_value = statistics.fmean(values)
            std_value = statistics.stdev(values) if len(values) > 1 else 0.0
            sem_value = std_value / math.sqrt(len(values)) if len(values) > 1 else 0.0
            row[metric] = mean_value
            row[f"{metric}_std"] = std_value
            row[f"{metric}_sem"] = sem_value
            row[f"{metric}_ci95"] = 1.959964 * sem_value
        output.append(row)
    return output


def _write_environment(path: Path, args: argparse.Namespace) -> None:
    lines = [
        f"python={sys.version.replace(chr(10), ' ')}",
        f"platform={platform.platform()}",
        f"processor={platform.processor() or 'not reported'}",
        f"perf_counter={time.get_clock_info('perf_counter')}",
        f"schedulers={','.join(BENCHMARK_SCHEDULERS)}",
        f"core_counts={','.join(map(str, args.core_counts))}",
        f"function_counts={','.join(map(str, args.function_counts))}",
        f"repetitions={args.repetitions}",
        f"warmup_decisions={args.warmup_decisions}",
        f"measured_decisions={args.measured_decisions}",
        "measurement=perf_counter_ns around advance_control plus select_core; GC disabled only during measured samples",
        "interpretation=actual Python implementation overhead on this host; not a production FaaS control-plane latency",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--warmup-decisions", type=int, default=200)
    parser.add_argument("--measured-decisions", type=int, default=500)
    parser.add_argument("--core-counts", type=int, nargs="+", default=DEFAULT_CORE_COUNTS)
    parser.add_argument("--function-counts", type=int, nargs="+", default=DEFAULT_FUNCTION_COUNTS)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.quick:
        args.repetitions = min(args.repetitions, 2)
        args.warmup_decisions = min(args.warmup_decisions, 50)
        args.measured_decisions = min(args.measured_decisions, 100)
        args.core_counts = [8, 32]
        args.function_counts = [1, 8]

    output_dir = ensure_dir(args.output_dir)
    rows = []
    total = (
        len(BENCHMARK_SCHEDULERS)
        * len(args.core_counts)
        * len(args.function_counts)
        * args.repetitions
    )
    completed = 0
    for scheduler_name in BENCHMARK_SCHEDULERS:
        for cores in args.core_counts:
            for function_count in args.function_counts:
                for repetition in range(args.repetitions):
                    rows.append(
                        measure_configuration(
                            scheduler_name,
                            cores,
                            function_count,
                            repetition,
                            args.warmup_decisions,
                            args.measured_decisions,
                        )
                    )
                    completed += 1
                    if completed % max(1, total // 20) == 0 or completed == total:
                        print(f"[overhead] {completed}/{total}", flush=True)

    raw_fields = list(rows[0])
    write_csv(output_dir / "scheduler_overhead_raw_results.csv", rows, raw_fields)
    aggregated = aggregate_rows(rows)
    write_csv(output_dir / "scheduler_overhead_results.csv", aggregated, list(aggregated[0]))
    _write_environment(output_dir / "scheduler_overhead_environment.txt", args)
    print(f"Wrote {len(rows)} raw rows and {len(aggregated)} aggregate rows to {output_dir}")


if __name__ == "__main__":
    main()
