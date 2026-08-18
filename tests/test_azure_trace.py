import unittest

from src.azure_trace import azure_trace_workload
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


if __name__ == "__main__":
    unittest.main()
