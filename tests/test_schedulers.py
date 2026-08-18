import unittest

from src.config import SchedulerConfig, SimulationConfig
from src.models import Core, FunctionProfile, Invocation, WorkerNode
from src.schedulers import (
    ModelPredictiveScheduler,
    HistoricalHintScheduler,
    PredictiveCoreGranularScheduler,
    SchedulerState,
    ablation_scheduler_names,
    create_scheduler,
    default_scheduler_names,
)


def make_state(scheduler_name="unit", num_functions=1):
    profiles = {
        f"f{i}": FunctionProfile(f"f{i}", mean_execution_time=0.2, mean_cold_start_time=0.5)
        for i in range(num_functions)
    }
    nodes = [
        WorkerNode(node_id=0, cores=[Core(node_id=0, core_id=0), Core(node_id=0, core_id=1)]),
        WorkerNode(node_id=1, cores=[Core(node_id=1, core_id=0), Core(node_id=1, core_id=1)]),
    ]
    return SchedulerState(
        sim_config=SimulationConfig(num_nodes=2, cores_per_node=2, duration=10.0),
        scheduler_name=scheduler_name,
        scenario_name="unit",
        function_profiles=profiles,
        nodes=nodes,
    )


class SchedulerTests(unittest.TestCase):
    def test_all_schedulers_return_valid_core_assignment(self):
        invocation = Invocation(
            invocation_id=1,
            arrival_time=0.0,
            function_id="f0",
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
            self.assertGreaterEqual(decision.cores_evaluated, 1)

    def test_ablation_schedulers_return_valid_core_assignment_and_flip_one_flag(self):
        invocation = Invocation(
            invocation_id=1, arrival_time=0.0, function_id="f0", execution_time=0.1, cold_start_time=0.2,
        )
        base = PredictiveCoreGranularScheduler(SchedulerConfig())
        for name in ablation_scheduler_names():
            scheduler = create_scheduler(name)
            state = make_state(name)
            scheduler.initialize(state)
            decision = scheduler.select_core(invocation, state)
            self.assertIn(decision.node_id, [0, 1])
            self.assertIn(decision.core_id, [0, 1])
            if name != "pcg_s":
                # Exactly one PCG-S flag differs from the full model.
                flips = sum(
                    [
                        scheduler.config.pcgs_use_ewma != base.config.pcgs_use_ewma,
                        scheduler.config.pcgs_use_quantile != base.config.pcgs_use_quantile,
                        scheduler.config.pcgs_use_safety_margin != base.config.pcgs_use_safety_margin,
                        scheduler.config.pcgs_dispatch_mode != base.config.pcgs_dispatch_mode,
                    ]
                )
                self.assertEqual(flips, 1, msg=f"{name} should flip exactly one component")

    def test_related_work_baselines_are_node_granular_not_core_scoring(self):
        # HHP and MPC dispatch is least-loaded (core-availability only); they
        # should not carry PCG-S's per-function dispatch-state flag.
        self.assertFalse(HistoricalHintScheduler.uses_predictive_state)
        self.assertFalse(ModelPredictiveScheduler.uses_predictive_state)
        self.assertTrue(PredictiveCoreGranularScheduler.uses_predictive_state)

    def test_pcgs_ewma_prediction_update(self):
        config = SchedulerConfig(alpha=0.5)
        scheduler = PredictiveCoreGranularScheduler(config)
        scheduler.lambda_hat["f"] = 10.0
        updated = scheduler.update_ewma("f", observed_rate=20.0)
        self.assertAlmostEqual(updated, 15.0)

    def test_pcgs_without_ewma_uses_raw_observation(self):
        scheduler = create_scheduler("pcgs_no_ewma")
        scheduler.lambda_hat["f"] = 10.0
        updated = scheduler.update_ewma("f", observed_rate=20.0)
        self.assertAlmostEqual(updated, 20.0)

    def test_pcgs_warm_pool_target_is_bounded_and_demand_aware(self):
        config = SchedulerConfig(prediction_window=5.0, max_warm_containers=20, cold_start_target=0.01)
        scheduler = PredictiveCoreGranularScheduler(config)
        target = scheduler.calculate_warm_target(safe_rate=2.0)
        self.assertGreaterEqual(target, 10)
        self.assertLessEqual(target, 20)

    def test_pcgs_without_quantile_uses_plain_mean_ceiling(self):
        config = SchedulerConfig(prediction_window=5.0, max_warm_containers=200, cold_start_target=0.01)
        scheduler = create_scheduler("pcgs_no_quantile", config)
        target = scheduler.calculate_warm_target(safe_rate=2.0)
        self.assertEqual(target, 10)  # ceil(2.0 * 5.0), no probabilistic safety stock


if __name__ == "__main__":
    unittest.main()
