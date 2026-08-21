import unittest

from src.azure_trace import (
    azure_trace_window_manifest,
    azure_trace_workload,
    representative_trace_windows,
)
from src.workloads import build_named_workload


class AzureTraceTests(unittest.TestCase):
    def test_azure_trace_workload_builds_from_bundled_sample(self):
        workload = azure_trace_workload(seed=1)
        self.assertGreater(len(workload.invocations), 1000)
        self.assertGreaterEqual(len(workload.function_profiles), 5)
        arrivals = [item.arrival_time for item in workload.invocations]
        self.assertEqual(arrivals, sorted(arrivals))
        for invocation in workload.invocations:
            self.assertIn(invocation.function_id, workload.function_profiles)
            self.assertGreaterEqual(invocation.arrival_time, 0.0)
            self.assertLess(invocation.arrival_time, workload.duration)
            self.assertGreater(invocation.execution_time, 0.0)
            self.assertGreater(invocation.cold_start_time, 0.0)

    def test_azure_trace_is_reproducible_for_same_seed(self):
        first = azure_trace_workload(seed=5)
        second = azure_trace_workload(seed=5)
        self.assertEqual(len(first.invocations), len(second.invocations))
        self.assertEqual(
            [item.arrival_time for item in first.invocations],
            [item.arrival_time for item in second.invocations],
        )

    def test_azure_trace_reachable_via_build_named_workload(self):
        workload = build_named_workload("azure_trace", duration=120.0, seed=3)
        self.assertEqual(workload.name, "azure_trace")
        self.assertGreater(len(workload.invocations), 0)

    def test_representative_windows_cover_three_load_regimes(self):
        windows = representative_trace_windows()
        self.assertEqual(set(windows), {"low", "bursty", "high"})
        self.assertLess(windows["low"].mean_rate_per_second, windows["high"].mean_rate_per_second)
        self.assertGreater(
            windows["bursty"].coefficient_of_variation,
            windows["low"].coefficient_of_variation,
        )
        for label, expected in windows.items():
            workload = build_named_workload(f"azure_trace_{label}", duration=120.0, seed=9)
            self.assertEqual(workload.duration, expected.length_minutes * 60.0)
            self.assertEqual(len(workload.invocations), expected.invocation_count)

    def test_window_manifest_matches_trace_workloads(self):
        manifest = azure_trace_window_manifest()
        self.assertEqual(len(manifest), 3)
        for row in manifest:
            workload = build_named_workload(row["scenario"], duration=120.0, seed=11)
            self.assertEqual(row["invocations"], len(workload.invocations))
            self.assertEqual(row["selected_functions"], len(workload.function_profiles))
            self.assertIn("none", row["preprocessing_downsampling"])


if __name__ == "__main__":
    unittest.main()
