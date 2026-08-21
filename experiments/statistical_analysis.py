#!/usr/bin/env python3
"""Generate paired statistics, ablation deltas, and generalization summaries.

All calculations consume experiment CSVs; no paper value is embedded here.
The paired design uses (scenario, run_id, seed), which is valid because the
experiment runner supplies all schedulers with the same workload seed within a
repetition (common random numbers).

Output mapping
--------------
results/raw_results.csv -> results/paired_comparisons.csv
results/azure_trace_raw_results.csv -> results/azure_paired_comparisons.csv
results/ablation_raw_results.csv -> results/ablation_relative_changes.csv
results/aggregated_results.csv + results/azure_trace_aggregated_results.csv
    -> results/synthetic_azure_generalization.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Iterable

from scipy import stats

METRICS = ["p99_latency", "cold_start_ratio", "idle_warm_container_cost", "sla_violation_rate"]
PRIMARY_COMPARATORS = [
    "round_robin",
    "least_loaded",
    "reactive_autoscaling",
    "static_warm_pool",
    "hint_prewarming",
    "mpc_scheduler",
]
ABLATIONS = ["pcgs_no_ewma", "pcgs_no_quantile", "pcgs_no_safety_margin", "pcgs_queue_only"]
CONVENTIONAL = ["round_robin", "least_loaded", "reactive_autoscaling", "static_warm_pool"]
PREDICTIVE = ["hint_prewarming", "mpc_scheduler"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _paired_values(rows: list[dict[str, str]], scenario: str, comparator: str, metric: str) -> tuple[list[float], list[float]]:
    subset = rows if scenario == "all_scenarios" else [row for row in rows if row["scenario"] == scenario]
    by_scheduler: dict[str, dict[tuple[str, str, str], float]] = {}
    for row in subset:
        key = (row["scenario"], row["run_id"], row["seed"])
        by_scheduler.setdefault(row["scheduler"], {})[key] = float(row[metric])
    pcgs = by_scheduler.get("pcg_s", {})
    baseline = by_scheduler.get(comparator, {})
    common = sorted(pcgs.keys() & baseline.keys())
    if scenario == "all_scenarios" and common:
        # Targeted SEM top-ups create unequal N across a few cells. An overall
        # comparison must not silently overweight those scenarios, so retain
        # the same number of paired observations per scenario/window: the
        # minimum common N available across them (40 for synthetic, 5 for the
        # current Azure battery). Per-scenario rows still use every repetition.
        by_scenario: dict[str, list[tuple[str, str, str]]] = {}
        for key in common:
            by_scenario.setdefault(key[0], []).append(key)
        balanced_n = min(len(keys) for keys in by_scenario.values())
        common = [key for item in sorted(by_scenario) for key in sorted(by_scenario[item])[:balanced_n]]
    return [pcgs[key] for key in common], [baseline[key] for key in common]


def paired_comparisons(rows: list[dict[str, str]]) -> list[dict]:
    scenarios = sorted({row["scenario"] for row in rows})
    output = []
    for scenario in scenarios + ["all_scenarios"]:
        for comparator in PRIMARY_COMPARATORS:
            for metric in METRICS:
                pcgs, baseline = _paired_values(rows, scenario, comparator, metric)
                differences = [a - b for a, b in zip(pcgs, baseline)]
                n = len(differences)
                if not differences:
                    continue
                mean_difference = statistics.fmean(differences)
                std_difference = statistics.stdev(differences) if n > 1 else 0.0
                sem_difference = std_difference / math.sqrt(n) if n > 1 else 0.0
                critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
                ci_half_width = critical * sem_difference
                if std_difference > 0.0:
                    cohen_dz = mean_difference / std_difference
                elif mean_difference == 0.0:
                    cohen_dz = 0.0
                else:
                    cohen_dz = math.copysign(math.inf, mean_difference)
                t_statistic, p_value = stats.ttest_rel(pcgs, baseline) if n > 1 else (math.nan, math.nan)
                baseline_mean = statistics.fmean(baseline)
                percent_change = 100.0 * mean_difference / baseline_mean if baseline_mean != 0.0 else math.nan
                output.append(
                    {
                        "scenario": scenario,
                        "metric": metric,
                        "comparison": f"pcg_s_minus_{comparator}",
                        "pairs": n,
                        "pcgs_mean": statistics.fmean(pcgs),
                        "baseline_mean": baseline_mean,
                        "mean_paired_difference": mean_difference,
                        "paired_difference_std": std_difference,
                        "paired_difference_sem": sem_difference,
                        "paired_ci95_low": mean_difference - ci_half_width,
                        "paired_ci95_high": mean_difference + ci_half_width,
                        "percent_change_vs_baseline": percent_change,
                        "cohen_dz": cohen_dz,
                        "paired_t_statistic": float(t_statistic),
                        "paired_t_p_value_two_sided": float(p_value),
                        "difference_direction": "negative favors PCG-S",
                        "pairing_scope": (
                            "equal-N balanced across scenarios/windows" if scenario == "all_scenarios"
                            else "all common run_id/seed pairs within scenario"
                        ),
                    }
                )
    return output


def _means_by_scenario_scheduler(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        for metric in METRICS:
            grouped.setdefault((row["scenario"], row["scheduler"], metric), []).append(float(row[metric]))
    return {key: statistics.fmean(values) for key, values in grouped.items()}


def ablation_relative_changes(rows: list[dict[str, str]]) -> list[dict]:
    means = _means_by_scenario_scheduler(rows)
    scenarios = sorted({row["scenario"] for row in rows})
    output = []
    for scenario in scenarios + ["all_scenarios"]:
        for ablation in ABLATIONS:
            row: dict[str, object] = {"scenario": scenario, "variant": ablation}
            for metric in METRICS:
                if scenario == "all_scenarios":
                    full = statistics.fmean(means[(item, "pcg_s", metric)] for item in scenarios)
                    variant = statistics.fmean(means[(item, ablation, metric)] for item in scenarios)
                else:
                    full = means[(scenario, "pcg_s", metric)]
                    variant = means[(scenario, ablation, metric)]
                row[f"full_{metric}"] = full
                row[f"variant_{metric}"] = variant
                row[f"{metric}_percent_change_vs_full"] = (
                    100.0 * (variant - full) / full if full != 0.0 else math.nan
                )
            output.append(row)
    return output


def _aggregate_lookup(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    lookup = {}
    for row in rows:
        for metric in METRICS:
            lookup[(row["scenario"], row["scheduler"], metric)] = float(row[f"{metric}_mean"])
    return lookup


def generalization_summary(synthetic_rows: list[dict[str, str]], azure_rows: list[dict[str, str]]) -> list[dict]:
    synthetic_lookup = _aggregate_lookup(synthetic_rows)
    azure_lookup = _aggregate_lookup(azure_rows)
    synthetic_scenarios = sorted({row["scenario"] for row in synthetic_rows})
    azure_scenarios = sorted({row["scenario"] for row in azure_rows})
    output = []

    domains: list[tuple[str, list[str], dict[tuple[str, str, str], float]]] = [
        ("synthetic_all", synthetic_scenarios, synthetic_lookup),
    ]
    domains.extend((scenario, [scenario], azure_lookup) for scenario in azure_scenarios)

    for domain, scenarios, lookup in domains:
        for group_name, candidates in (("best_conventional", CONVENTIONAL), ("best_predictive", PREDICTIVE)):
            for metric in METRICS:
                pcgs_mean = statistics.fmean(lookup[(scenario, "pcg_s", metric)] for scenario in scenarios)
                candidate_means = {
                    scheduler: statistics.fmean(lookup[(scenario, scheduler, metric)] for scenario in scenarios)
                    for scheduler in candidates
                }
                comparator, comparator_mean = min(candidate_means.items(), key=lambda item: item[1])
                output.append(
                    {
                        "domain": domain,
                        "metric": metric,
                        "comparator_group": group_name,
                        "selected_comparator": comparator,
                        "pcgs_mean": pcgs_mean,
                        "comparator_mean": comparator_mean,
                        "pcgs_percent_change": (
                            100.0 * (pcgs_mean - comparator_mean) / comparator_mean
                            if comparator_mean != 0.0
                            else math.nan
                        ),
                        "selection_note": "lowest mean metric in comparator group; synthetic_all equally weights scenarios",
                    }
                )
    return output


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    results_dir = args.results_dir
    main_raw = read_csv(results_dir / "raw_results.csv")
    azure_raw = read_csv(results_dir / "azure_trace_raw_results.csv")
    ablation_raw = read_csv(results_dir / "ablation_raw_results.csv")
    main_aggregated = read_csv(results_dir / "aggregated_results.csv")
    azure_aggregated = read_csv(results_dir / "azure_trace_aggregated_results.csv")

    outputs = {
        "paired_comparisons.csv": paired_comparisons(main_raw),
        "azure_paired_comparisons.csv": paired_comparisons(azure_raw),
        "ablation_relative_changes.csv": ablation_relative_changes(ablation_raw),
        "synthetic_azure_generalization.csv": generalization_summary(main_aggregated, azure_aggregated),
    }
    for filename, rows in outputs.items():
        write_csv(results_dir / filename, rows)
        print(f"Wrote {len(rows)} rows to {results_dir / filename}")


if __name__ == "__main__":
    main()
