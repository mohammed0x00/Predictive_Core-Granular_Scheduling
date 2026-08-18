import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from prototype_validation import run_real_prototype  # noqa: E402
from run_all_experiments import (  # noqa: E402
    REALISM_KNOBS,
    TWOD_SWEEPS,
    export_2d_sweep_rows,
    export_sensitivity_rows,
    run_2d_sweep,
    run_realism_decomposition,
)
from src.config import SchedulerConfig, SimulationConfig  # noqa: E402


class PrototypeHarnessTests(unittest.TestCase):
    def test_prototype_completes_full_paced_trace_both_policies(self):
        # Small synthetic trace (not the full 2440-invocation paper trace,
        # to keep unit tests fast); exercises the same paced/bounded-
        # concurrency code path as the full run in prototype_validation.py.
        arrivals = [(i, i * 0.02) for i in range(30)]
        for policy in ["reactive", "predictive"]:
            results = run_real_prototype(arrivals, policy=policy, n_slots=4, control_interval=0.2)
            self.assertEqual(len(results), len(arrivals))
            self.assertEqual({r.invocation_id for r in results}, {i for i, _ in arrivals})

    def test_reactive_policy_is_always_cold(self):
        arrivals = [(i, i * 0.02) for i in range(10)]
        results = run_real_prototype(arrivals, policy="reactive", n_slots=4, control_interval=0.2)
        self.assertTrue(all(r.cold_start for r in results))

    def test_predictive_policy_produces_warm_hits_on_a_steady_trace(self):
        arrivals = [(i, i * 0.02) for i in range(30)]
        results = run_real_prototype(arrivals, policy="predictive", n_slots=4, control_interval=0.1)
        self.assertTrue(any(not r.cold_start for r in results))


class SweepAndDecompositionTests(unittest.TestCase):
    def test_2d_sweep_grid_has_expected_cell_count(self):
        sim_template = SimulationConfig(duration=20.0, random_seed=1)
        for sweep_name, spec in TWOD_SWEEPS.items():
            rows = run_2d_sweep(sweep_name, repetitions=1, base_seed=1, sim_template=sim_template)
            expected = len(spec["x_values"]) * len(spec["y_values"])
            self.assertEqual(len(rows), expected)
            export_2d_sweep_rows(Path("/tmp") / f"_test_{sweep_name}.csv", rows)

    def test_realism_decomposition_covers_every_knob_and_all_enabled(self):
        sim_template = SimulationConfig(duration=20.0, random_seed=1)
        sched_config = SchedulerConfig()
        rows = run_realism_decomposition(
            repetitions=1, base_seed=1, sim_template=sim_template, sched_config=sched_config
        )
        regimes = {r["scenario"].rsplit("__", 1)[1] for r in rows}
        self.assertEqual(regimes, set(REALISM_KNOBS.keys()) | {"idealized", "all_enabled"})


if __name__ == "__main__":
    unittest.main()
