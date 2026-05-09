from __future__ import annotations

import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

from .models import ArrivalRateSnapshot, InvocationResult, SimulationOutput, WarmPoolSnapshot
from .utils import percentile, write_csv


METRIC_FIELDS = [
    "scenario",
    "scheduler",
    "run_id",
    "seed",
    "mean_latency",
    "median_latency",
    "p95_latency",
    "p99_latency",
    "p999_latency",
    "max_latency",
    "cold_start_ratio",
    "avg_queue_waiting_time",
    "avg_execution_time",
    "avg_utilization",
    "idle_warm_container_cost",
    "sla_violation_rate",
    "total_completed_invocations",
    "scheduler_overhead_us",
]


def compute_metrics(
    output: SimulationOutput,
    sla_latency_threshold: float,
    run_id: int = 0,
    seed: int = 0,
) -> Dict[str, float | int | str]:
    results = output.results
    latencies = [item.latency for item in results]
    waits = [item.waiting_time for item in results]
    executions = [item.execution_time for item in results]
    overheads = [item.scheduler_overhead_seconds for item in results]
    completed = len(results)

    def mean(values: List[float]) -> float:
        return float(statistics.fmean(values)) if values else 0.0

    return {
        "scenario": output.scenario_name,
        "scheduler": output.scheduler_name,
        "run_id": run_id,
        "seed": seed,
        "mean_latency": mean(latencies),
        "median_latency": percentile(latencies, 50),
        "p95_latency": percentile(latencies, 95),
        "p99_latency": percentile(latencies, 99),
        "p999_latency": percentile(latencies, 99.9),
        "max_latency": max(latencies) if latencies else 0.0,
        "cold_start_ratio": (
            sum(1 for item in results if item.cold_start) / completed if completed else 0.0
        ),
        "avg_queue_waiting_time": mean(waits),
        "avg_execution_time": mean(executions),
        "avg_utilization": output.utilization,
        "idle_warm_container_cost": output.idle_warm_cost,
        "sla_violation_rate": (
            sum(1 for item in results if item.latency > sla_latency_threshold) / completed
            if completed
            else 0.0
        ),
        "total_completed_invocations": completed,
        "scheduler_overhead_us": mean(overheads) * 1_000_000.0,
    }


def aggregate_metrics(rows: Iterable[Mapping[str, float | int | str]]) -> List[Dict[str, float | str | int]]:
    grouped: Dict[tuple[str, str], List[Mapping[str, float | int | str]]] = {}
    for row in rows:
        grouped.setdefault((str(row["scenario"]), str(row["scheduler"])), []).append(row)

    metric_names = [name for name in METRIC_FIELDS if name not in {"scenario", "scheduler", "run_id", "seed"}]
    aggregated: List[Dict[str, float | str | int]] = []
    for (scenario, scheduler), items in sorted(grouped.items()):
        output: Dict[str, float | str | int] = {
            "scenario": scenario,
            "scheduler": scheduler,
            "runs": len(items),
        }
        for metric in metric_names:
            values = [float(item[metric]) for item in items]
            output[f"{metric}_mean"] = float(statistics.fmean(values)) if values else 0.0
            output[f"{metric}_std"] = float(statistics.stdev(values)) if len(values) > 1 else 0.0
        aggregated.append(output)
    return aggregated


def export_metric_rows(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    write_csv(path, rows, METRIC_FIELDS)


def export_aggregated_rows(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        write_csv(path, [], ["scenario", "scheduler", "runs"])
        return
    fieldnames = list(rows[0].keys())
    write_csv(path, rows, fieldnames)


def export_invocation_results(path: str | Path, results: Iterable[InvocationResult]) -> None:
    rows = [asdict(result) for result in results]
    fieldnames = list(rows[0].keys()) if rows else [
        "invocation_id",
        "scheduler_name",
        "scenario_name",
        "function_id",
        "tenant_id",
        "arrival_time",
        "start_time",
        "finish_time",
        "waiting_time",
        "execution_time",
        "cold_start_time",
        "cold_start",
        "latency",
        "node_id",
        "core_id",
        "scheduler_overhead_seconds",
    ]
    write_csv(path, rows, fieldnames)


def export_warm_pool_trace(path: str | Path, trace: Iterable[WarmPoolSnapshot]) -> None:
    rows = [asdict(item) for item in trace]
    fieldnames = ["time", "scheduler_name", "scenario_name", "function_id", "target", "active", "idle"]
    write_csv(path, rows, fieldnames)


def export_arrival_rate_trace(path: str | Path, trace: Iterable[ArrivalRateSnapshot]) -> None:
    rows = [asdict(item) for item in trace]
    fieldnames = [
        "time",
        "scheduler_name",
        "scenario_name",
        "function_id",
        "observed_rate",
        "predicted_rate",
        "safe_rate",
        "warm_target",
    ]
    write_csv(path, rows, fieldnames)
