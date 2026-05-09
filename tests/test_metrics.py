import unittest

from src.config import SchedulerConfig, SimulationConfig
from src.metrics import compute_metrics
from src.models import FunctionProfile, Invocation, SimulationOutput, Workload
from src.schedulers import RoundRobinScheduler
from src.simulator import ServerlessSimulator


class MetricAndSimulatorTests(unittest.TestCase):
    def test_latency_calculation_matches_model(self):
        profile = FunctionProfile("f", mean_execution_time=1.0, mean_cold_start_time=0.5)
        workload = Workload(
            name="latency_unit",
            duration=5.0,
            function_profiles={"f": profile},
            invocations=[
                Invocation(0, 0.0, "f", execution_time=1.0, cold_start_time=0.5),
                Invocation(1, 0.0, "f", execution_time=1.0, cold_start_time=0.5),
            ],
        )
        simulator = ServerlessSimulator(SimulationConfig(num_nodes=1, cores_per_node=1, duration=5.0))
        scheduler = RoundRobinScheduler(SchedulerConfig(initial_warm_per_function_per_node=0))
        output = simulator.run(workload, scheduler)

        first, second = output.results
        self.assertAlmostEqual(first.waiting_time, 0.0)
        self.assertAlmostEqual(first.latency, 1.5)
        self.assertTrue(first.cold_start)
        self.assertAlmostEqual(second.waiting_time, 1.5)
        self.assertAlmostEqual(second.latency, 3.0)

    def test_percentile_metrics(self):
        results = []
        profile = FunctionProfile("f", mean_execution_time=1.0, mean_cold_start_time=0.0)
        workload = Workload(name="metrics_unit", duration=100.0, function_profiles={"f": profile}, invocations=[])
        output = SimulationOutput(
            scheduler_name="unit",
            scenario_name=workload.name,
            results=results,
            utilization=0.5,
            idle_warm_cost=2.0,
        )
        for index in range(1, 101):
            output.results.append(
                type(
                    "Result",
                    (),
                    {
                        "latency": float(index),
                        "waiting_time": 0.0,
                        "execution_time": 1.0,
                        "cold_start": False,
                        "scheduler_overhead_seconds": 0.0,
                    },
                )()
            )

        metrics = compute_metrics(output, sla_latency_threshold=50.0)
        self.assertAlmostEqual(metrics["median_latency"], 50.5)
        self.assertAlmostEqual(metrics["p95_latency"], 95.05)
        self.assertAlmostEqual(metrics["p99_latency"], 99.01)
        self.assertAlmostEqual(metrics["sla_violation_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
