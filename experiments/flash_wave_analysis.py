"""Reproduce the flash-crowd per-wave latency table used in the paper.

For each seeded repetition, this script runs the five schedulers shown in the
paper's flash-crowd table and partitions completed invocations by *arrival*
time into the three configured burst waves or the remaining baseline periods.
It writes both per-run P99 values and their across-run mean/std/SEM/95% CI.

Input:  the ``flash_crowd`` workload and the default simulator configuration
Output: ``results/flash_wave_raw_results.csv`` and
        ``results/flash_wave_aggregated_results.csv``
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SchedulerConfig, SimulationConfig
from src.schedulers import create_scheduler
from src.simulator import ServerlessSimulator
from src.utils import ensure_dir, percentile, stable_hash_int, write_csv
from src.workloads import build_named_workload


SCHEDULERS = [
    "round_robin",
    "least_loaded",
    "reactive_autoscaling",
    "static_warm_pool",
    "pcg_s",
]
REGIONS = ["wave_1", "wave_2", "wave_3", "inter_wave"]


def seed_for(base_seed: int, run_id: int) -> int:
    """Match the main battery's seed for ``flash_crowd``."""

    return base_seed + run_id * 1000 + stable_hash_int("flash_crowd") % 997


def region_for_arrival(arrival_time: float, duration: float) -> str | None:
    wave_width = duration / 12.0
    wave_starts = [0.167 * duration, 0.458 * duration, 0.75 * duration]
    for index, start in enumerate(wave_starts, start=1):
        if start <= arrival_time < start + wave_width:
            return f"wave_{index}"
    if (
        wave_starts[0] + wave_width <= arrival_time < wave_starts[1]
        or wave_starts[1] + wave_width <= arrival_time < wave_starts[2]
    ):
        return "inter_wave"
    # The pre-wave warm-up and post-wave tail are not part of the table.
    return None


def run_analysis(repetitions: int, base_seed: int, duration: float) -> list[dict[str, object]]:
    sim_template = SimulationConfig(duration=duration, random_seed=base_seed)
    sched_config = SchedulerConfig()
    rows: list[dict[str, object]] = []

    for run_id in range(repetitions):
        seed = seed_for(base_seed, run_id)
        workload = build_named_workload("flash_crowd", duration, seed)
        sim_config = SimulationConfig(duration=workload.duration, random_seed=seed)
        for scheduler_name in SCHEDULERS:
            scheduler = create_scheduler(scheduler_name, sched_config)
            output = ServerlessSimulator(sim_config).run(
                workload, scheduler, scenario_name="flash_crowd"
            )
            by_region: dict[str, list[float]] = {region: [] for region in REGIONS}
            for result in output.results:
                region = region_for_arrival(result.arrival_time, duration)
                if region is not None:
                    by_region[region].append(result.latency)
            for region in REGIONS:
                values = by_region[region]
                rows.append(
                    {
                        "scheduler": scheduler_name,
                        "run_id": run_id,
                        "seed": seed,
                        "region": region,
                        "invocations": len(values),
                        "p99_latency": percentile(values, 99),
                    }
                )
        print(f"[flash-wave] {run_id + 1}/{repetitions}", flush=True)
    return rows


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        key = (str(row["scheduler"]), str(row["region"]))
        grouped.setdefault(key, []).append(float(row["p99_latency"]))

    output: list[dict[str, object]] = []
    for scheduler in SCHEDULERS:
        for region in REGIONS:
            values = grouped[(scheduler, region)]
            n = len(values)
            std = statistics.stdev(values) if n > 1 else 0.0
            sem = std / math.sqrt(n) if n > 1 else 0.0
            output.append(
                {
                    "scheduler": scheduler,
                    "region": region,
                    "runs": n,
                    "p99_latency_mean": statistics.fmean(values),
                    "p99_latency_std": std,
                    "p99_latency_sem": sem,
                    "p99_latency_ci95": 1.959964 * sem,
                }
            )
    return output


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--base-seed", type=int, default=252)
    parser.add_argument("--duration", type=float, default=120.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = ensure_dir(args.output_dir)
    rows = run_analysis(args.repetitions, args.base_seed, args.duration)
    summary = aggregate(rows)
    write_csv(
        output_dir / "flash_wave_raw_results.csv",
        rows,
        ["scheduler", "run_id", "seed", "region", "invocations", "p99_latency"],
    )
    write_csv(
        output_dir / "flash_wave_aggregated_results.csv",
        summary,
        [
            "scheduler",
            "region",
            "runs",
            "p99_latency_mean",
            "p99_latency_std",
            "p99_latency_sem",
            "p99_latency_ci95",
        ],
    )
    print(f"wrote {len(rows)} raw rows and {len(summary)} aggregate rows", flush=True)


if __name__ == "__main__":
    main()
