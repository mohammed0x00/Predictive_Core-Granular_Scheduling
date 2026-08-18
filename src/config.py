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

    # -- Realism extensions (Reviewer comment 3) -----------------------------
    # Each flag/knob defaults to an "on" (realistic) setting. Setting the
    # numeric knobs to 0 (or the bool flags to False) recovers the original
    # idealized simulator, which we use as the "idealized" arm of the
    # realism-impact ablation in Section (Realism Extensions).
    warm_pool_provision_delay: float = 1.5
    """Seconds between a scheduler requesting an *increase* in a function's
    warm-pool target and that capacity actually becoming available (models
    non-instantaneous container/VM provisioning). Decreases are applied
    immediately, matching real platforms where ceasing to keep a container
    warm is cheap but spinning a new one up is not. 0.0 = instantaneous."""

    telemetry_noise_std: float = 0.08
    """Std-dev (in log-space) of multiplicative noise applied to the arrival
    counts schedulers observe when estimating rates, modeling monitoring/
    metrics-pipeline imprecision rather than perfect ground-truth telemetry.
    0.0 = perfect telemetry."""

    image_pull_penalty_s: float = 0.9
    """Extra one-time cold-start latency incurred the *first* time a given
    (node, function) pair cold-starts, representing an uncached container
    image layer needing to be pulled. Subsequent cold starts for the same
    (node, function) pair reuse the local image cache and do not pay this
    penalty. Scaled per-function by memory footprint. 0.0 disables."""

    network_base_latency_s: float = 0.0015
    network_contention_coeff_s: float = 0.02
    """Dispatch latency added on top of queueing/cold-start delay, modeling
    control-plane-to-node network communication: a fixed base plus a term
    that grows with cluster-wide concurrent in-flight invocations (fan-out
    contention). Both 0.0 disables network modeling."""

    memory_pressure_enabled: bool = True
    """If True, a node's warm-pool target for a function is capped by the
    memory actually available on that node (node_memory_mb minus memory
    already committed to warm/active containers of other functions), so
    warm-pool requests can be only partially satisfied under contention."""

    per_core_eval_overhead_s: float = 2.0e-6
    per_function_state_overhead_s: float = 5.0e-6
    """Deterministic, reproducible per-decision scheduling overhead: added
    to an invocation's start time as per_core_eval_overhead_s times the
    number of cores a scheduler's dispatch rule evaluates, plus (for
    schedulers that track per-function predictive state) an additional
    per-function-state term. This makes overhead scale with cluster and
    workload size instead of being measured-but-unused wall-clock. Both
    0.0 disables scheduler-overhead modeling."""

    @property
    def total_cores(self) -> int:
        return self.num_nodes * self.cores_per_node

    @property
    def realism_enabled(self) -> bool:
        return (
            self.warm_pool_provision_delay > 0.0
            or self.telemetry_noise_std > 0.0
            or self.image_pull_penalty_s > 0.0
            or self.network_base_latency_s > 0.0
            or self.network_contention_coeff_s > 0.0
            or self.memory_pressure_enabled
            or self.per_core_eval_overhead_s > 0.0
            or self.per_function_state_overhead_s > 0.0
        )


def idealized_simulation_config(**overrides) -> SimulationConfig:
    """A SimulationConfig with every realism extension switched off, i.e.
    the original optimistic simulator (instantaneous warm-pool resizing,
    perfect telemetry, no image variability, no network contention, no
    memory pressure, no scheduler-overhead scaling). Used only to quantify
    the *impact* of the realism extensions (see run_realism_impact_study)."""

    base = dict(
        warm_pool_provision_delay=0.0,
        telemetry_noise_std=0.0,
        image_pull_penalty_s=0.0,
        network_base_latency_s=0.0,
        network_contention_coeff_s=0.0,
        memory_pressure_enabled=False,
        per_core_eval_overhead_s=0.0,
        per_function_state_overhead_s=0.0,
    )
    base.update(overrides)
    return SimulationConfig(**base)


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

    # -- Related-work baselines (Reviewer comment 1) -------------------------
    hint_history_window: float = 20.0
    """HHP (Bermbach-et-al.-inspired historical-hint prewarming): length of
    the trailing window (s) used to compute the flat/unweighted historical
    invocation-rate hint (no exponential smoothing, unlike PCG-S's EWMA)."""
    hint_keepalive_horizon: float = 8.0
    """HHP: fixed keep-alive horizon (s) the historical rate hint is
    projected over to size the warm pool (mean-based, no safety stock)."""

    mpc_horizon_steps: int = 3
    """MPC (Nguyen-et-al.-inspired receding-horizon scheduler): number of
    future control intervals the trend forecast looks ahead."""
    mpc_trend_beta: float = 0.5
    mpc_trend_gamma: float = 0.4
    mpc_trend_damping: float = 0.8
    """MPC: damped Holt's-linear-trend smoothing constants (Gardner &
    McKenzie 1985) -- level smoothing (beta), trend smoothing (gamma), and
    the trend damping factor (damping, phi in [0, 1)). Damping keeps
    multi-step-ahead extrapolation bounded (a geometric series instead of
    a linear one), which matters for a *worst-case-over-horizon* forecast:
    an undamped trend swings sharply negative right after a burst ends,
    which for a worst-case rule can crash the warm-pool target to its
    floor just before the next burst in a repeated-burst pattern."""

    # -- PCG-S ablation switches (Reviewer comment 7) ------------------------
    pcgs_use_ewma: bool = True
    pcgs_use_quantile: bool = True
    pcgs_use_safety_margin: bool = True
    pcgs_dispatch_mode: str = "full"  # "full" | "queue_only"


@dataclass(frozen=True)
class ExperimentConfig:
    repetitions: int = 5
    base_seed: int = 252
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    scenario_overrides: Dict[str, Dict[str, float | int | str]] = field(default_factory=dict)
