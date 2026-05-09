from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class SimulationConfig:
    num_nodes: int = 4
    cores_per_node: int = 4
    duration: float = 120.0
    idle_cost_per_container_second: float = 0.002
    sla_latency_threshold: float = 1.0
    random_seed: int = 252
    node_memory_mb: int = 4096

    @property
    def total_cores(self) -> int:
        return self.num_nodes * self.cores_per_node


@dataclass(frozen=True)
class SchedulerConfig:
    initial_warm_per_function_per_node: int = 1
    static_warm_per_function_per_node: int = 2
    reactive_threshold_seconds: float = 0.4
    reactive_utilization_threshold: float = 0.75
    reactive_scale_step: int = 2
    reactive_max_warm_per_function: int = 64
    control_interval: float = 5.0
    alpha: float = 0.55
    prediction_window: float = 5.0
    kappa: float = 1.5
    max_warm_containers: int = 96
    cold_start_target: float = 0.01
    slack_delta: float = 2.0
    gamma_utilization: float = 1.0
    gamma_predicted_load: float = 0.05
    gamma_cold_start: float = 0.75


@dataclass(frozen=True)
class ExperimentConfig:
    repetitions: int = 5
    base_seed: int = 252
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    scenario_overrides: Dict[str, Dict[str, float | int | str]] = field(default_factory=dict)
