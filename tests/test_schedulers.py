import unittest

from src.config import SchedulerConfig, SimulationConfig
from src.models import Core, FunctionProfile, Invocation, WorkerNode
from src.schedulers import (
    PredictiveCoreGranularScheduler,
    SchedulerState,
    create_scheduler,
    default_scheduler_names,
)


def make_state(scheduler_name="unit"):
    profile = FunctionProfile("f", mean_execution_time=0.2, mean_cold_start_time=0.5)
    nodes = [
        WorkerNode(node_id=0, cores=[Core(node_id=0, core_id=0), Core(node_id=0, core_id=1)]),
        WorkerNode(node_id=1, cores=[Core(node_id=1, core_id=0), Core(node_id=1, core_id=1)]),
    ]
    return SchedulerState(
        sim_config=SimulationConfig(num_nodes=2, cores_per_node=2, duration=10.0),
        scheduler_name=scheduler_name,
        scenario_name="unit",
        function_profiles={"f": profile},
        nodes=nodes,
    )


class SchedulerTests(unittest.TestCase):
    def test_all_schedulers_return_valid_core_assignment(self):
        invocation = Invocation(
            invocation_id=1,
            arrival_time=0.0,
            function_id="f",
            execution_time=0.1,
            cold_start_time=0.2,
        )
        for name in default_scheduler_names():
            scheduler = create_scheduler(name)
            state = make_state(name)
            scheduler.initialize(state)
            decision = scheduler.select_core(invocation, state)
            self.assertIn(decision.node_id, [0, 1])
            self.assertIn(decision.core_id, [0, 1])

    def test_pcgs_ewma_prediction_update(self):
        config = SchedulerConfig(alpha=0.5)
        scheduler = PredictiveCoreGranularScheduler(config)
        scheduler.lambda_hat["f"] = 10.0
        updated = scheduler.update_ewma("f", observed_rate=20.0)
        self.assertAlmostEqual(updated, 15.0)

    def test_pcgs_warm_pool_target_is_bounded_and_demand_aware(self):
        config = SchedulerConfig(prediction_window=5.0, max_warm_containers=20, cold_start_target=0.01)
        scheduler = PredictiveCoreGranularScheduler(config)
        target = scheduler.calculate_warm_target(safe_rate=2.0)
        self.assertGreaterEqual(target, 10)
        self.assertLessEqual(target, 20)


if __name__ == "__main__":
    unittest.main()
