import unittest

from src.workloads import build_named_workload, multi_tenant_workload, poisson_workload


class WorkloadGenerationTests(unittest.TestCase):
    def test_poisson_workload_generates_valid_sorted_invocations(self):
        workload = poisson_workload(duration=10.0, rate=8.0, seed=123, name="unit_poisson")
        self.assertGreater(len(workload.invocations), 0)
        arrivals = [item.arrival_time for item in workload.invocations]
        self.assertEqual(arrivals, sorted(arrivals))
        for invocation in workload.invocations:
            self.assertGreaterEqual(invocation.arrival_time, 0.0)
            self.assertLess(invocation.arrival_time, workload.duration)
            self.assertGreater(invocation.execution_time, 0.0)
            self.assertGreater(invocation.cold_start_time, 0.0)
            self.assertIn(invocation.function_id, workload.function_profiles)

    def test_multi_tenant_workload_contains_multiple_functions(self):
        workload = multi_tenant_workload(duration=20.0, seed=321)
        function_ids = {item.function_id for item in workload.invocations}
        tenants = {item.tenant_id for item in workload.invocations}
        self.assertGreaterEqual(len(function_ids), 3)
        self.assertGreaterEqual(len(tenants), 2)

    def test_required_named_scenarios_build(self):
        for name in ["light_load", "sudden_burst", "diurnal_spike", "core_constrained"]:
            workload = build_named_workload(name, duration=15.0, seed=42)
            self.assertEqual(workload.name, name)
            self.assertGreater(len(workload.invocations), 0)


if __name__ == "__main__":
    unittest.main()
