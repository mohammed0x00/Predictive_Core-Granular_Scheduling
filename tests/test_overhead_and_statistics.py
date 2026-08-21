import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from scheduler_overhead import aggregate_rows, measure_configuration  # noqa: E402
from statistical_analysis import ablation_relative_changes, paired_comparisons  # noqa: E402


class SchedulerOverheadTests(unittest.TestCase):
    def test_microbenchmark_reports_positive_percentiles(self):
        row = measure_configuration(
            "pcg_s", total_cores=8, function_count=4, repetition=0,
            warmup_decisions=20, measured_decisions=50,
        )
        self.assertGreater(row["mean_decision_us"], 0.0)
        self.assertGreaterEqual(row["p95_decision_us"], row["mean_decision_us"] * 0.5)
        self.assertGreaterEqual(row["p99_decision_us"], row["p95_decision_us"])

    def test_overhead_aggregation_includes_uncertainty(self):
        rows = []
        for repetition, value in enumerate((10.0, 12.0, 14.0)):
            rows.append({
                "scheduler": "round_robin", "total_cores": 8, "num_functions": 1,
                "repetition": repetition, "measured_decisions": 100,
                "mean_decision_us": value, "p95_decision_us": value + 1,
                "p99_decision_us": value + 2,
            })
        aggregated = aggregate_rows(rows)[0]
        self.assertEqual(aggregated["repetitions"], 3)
        self.assertAlmostEqual(aggregated["mean_decision_us"], 12.0)
        self.assertGreater(aggregated["mean_decision_us_ci95"], 0.0)


class StatisticalAnalysisTests(unittest.TestCase):
    @staticmethod
    def _metric_row(scheduler, run_id, p99, cold=0.1, cost=1.0, sla=0.2):
        return {
            "scenario": "unit", "scheduler": scheduler, "run_id": str(run_id),
            "seed": str(100 + run_id), "p99_latency": str(p99),
            "cold_start_ratio": str(cold), "idle_warm_container_cost": str(cost),
            "sla_violation_rate": str(sla),
        }

    def test_paired_comparison_uses_matching_seed_pairs(self):
        rows = []
        for run_id in range(4):
            rows.append(self._metric_row("pcg_s", run_id, 1.0 + run_id * 0.1))
            rows.append(self._metric_row("round_robin", run_id, 2.0 + run_id * 0.1))
        result = next(
            row for row in paired_comparisons(rows)
            if row["scenario"] == "unit" and row["metric"] == "p99_latency"
            and row["comparison"] == "pcg_s_minus_round_robin"
        )
        self.assertEqual(result["pairs"], 4)
        self.assertAlmostEqual(result["mean_paired_difference"], -1.0)
        self.assertLess(result["paired_ci95_high"], 0.0)

    def test_ablation_relative_change_is_computed_from_results(self):
        rows = [self._metric_row("pcg_s", 0, 2.0)]
        for name, p99 in (
            ("pcgs_no_ewma", 3.0),
            ("pcgs_no_quantile", 2.5),
            ("pcgs_no_safety_margin", 2.0),
            ("pcgs_queue_only", 4.0),
        ):
            rows.append(self._metric_row(name, 0, p99))
        summary = next(
            row for row in ablation_relative_changes(rows)
            if row["scenario"] == "unit" and row["variant"] == "pcgs_no_ewma"
        )
        self.assertAlmostEqual(summary["p99_latency_percent_change_vs_full"], 50.0)
        self.assertFalse(math.isnan(summary["cold_start_ratio_percent_change_vs_full"]))


if __name__ == "__main__":
    unittest.main()
