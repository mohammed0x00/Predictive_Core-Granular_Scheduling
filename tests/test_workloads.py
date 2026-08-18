import unittest

from src.workloads import (
    build_named_workload,
    flash_crowd_workload,
    mixed_sla_workload,
    multi_tenant_workload,
    poisson_workload,
)

ALL_SCENARIOS = [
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
        for name in ALL_SCENARIOS:
            workload = build_named_workload(name, duration=60.0, seed=42)
            self.assertEqual(workload.name, name)
            self.assertGreater(len(workload.invocations), 0)
            arrivals = [item.arrival_time for item in workload.invocations]
            self.assertEqual(arrivals, sorted(arrivals))
            invocation_ids = [item.invocation_id for item in workload.invocations]
            self.assertEqual(invocation_ids, list(range(len(workload.invocations))))

    def test_flash_crowd_amplifies_arrival_rate_during_waves(self):
        workload = flash_crowd_workload(
            duration=120.0, base_rate=20.0, peak_rate=200.0,
            wave_starts=[20.0], wave_width=10.0, seed=7,
        )
        in_wave = sum(1 for item in workload.invocations if 20.0 <= item.arrival_time < 30.0)
        baseline_window = sum(1 for item in workload.invocations if 60.0 <= item.arrival_time < 70.0)
        self.assertGreater(in_wave, baseline_window * 3)

    def test_mixed_sla_workload_carries_two_distinct_sla_tiers(self):
        workload = mixed_sla_workload(
            duration=120.0, total_rate=50.0, critical_fraction=0.6,
            critical_sla=0.5, batch_sla=5.0, seed=11,
        )
        thresholds = {item.sla_threshold for item in workload.invocations}
        self.assertEqual(thresholds, {0.5, 5.0})
        critical_count = sum(1 for item in workload.invocations if item.sla_threshold == 0.5)
        batch_count = sum(1 for item in workload.invocations if item.sla_threshold == 5.0)
        self.assertGreater(critical_count, 0)
        self.assertGreater(batch_count, 0)
        # Roughly a 60/40 split; loose bound to tolerate Poisson variance.
        ratio = critical_count / (critical_count + batch_count)
        self.assertTrue(0.45 < ratio < 0.75)

    def test_default_scenarios_have_sla_threshold_unset(self):
        # Only mixed_sla assigns an explicit per-invocation SLA; every other
        # scenario should fall back to the simulation-wide default.
        workload = build_named_workload("light_load", duration=20.0, seed=1)
        self.assertTrue(all(item.sla_threshold is None for item in workload.invocations))


if __name__ == "__main__":
    unittest.main()
