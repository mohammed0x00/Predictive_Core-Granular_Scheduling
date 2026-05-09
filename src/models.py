from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class FunctionProfile:
    """Execution and cold-start behavior for one serverless function."""

    function_id: str
    mean_execution_time: float
    mean_cold_start_time: float
    execution_cv: float = 0.5
    cold_start_cv: float = 0.4
    tenant_id: str = "tenant-a"
    memory_mb: int = 128


@dataclass(frozen=True)
class Invocation:
    """A generated function invocation arrival."""

    invocation_id: int
    arrival_time: float
    function_id: str
    execution_time: float
    cold_start_time: float
    tenant_id: str = "tenant-a"
    workload_class: str = "default"


@dataclass
class Core:
    """Single CPU core timeline in the discrete-event model."""

    node_id: int
    core_id: int
    available_at: float = 0.0
    busy_time: float = 0.0
    completed_invocations: int = 0

    @property
    def key(self) -> Tuple[int, int]:
        return (self.node_id, self.core_id)


@dataclass
class WorkerNode:
    """A worker node with CPU cores and a simple memory capacity."""

    node_id: int
    cores: List[Core]
    memory_capacity_mb: int = 4096


@dataclass(frozen=True)
class SchedulingDecision:
    node_id: int
    core_id: int
    score: float = 0.0


@dataclass
class InvocationResult:
    """Completed invocation trace used for metrics."""

    invocation_id: int
    scheduler_name: str
    scenario_name: str
    function_id: str
    tenant_id: str
    arrival_time: float
    start_time: float
    finish_time: float
    waiting_time: float
    execution_time: float
    cold_start_time: float
    cold_start: bool
    latency: float
    node_id: int
    core_id: int
    scheduler_overhead_seconds: float


@dataclass(frozen=True)
class WarmPoolSnapshot:
    time: float
    scheduler_name: str
    scenario_name: str
    function_id: str
    target: int
    active: int
    idle: int


@dataclass(frozen=True)
class ArrivalRateSnapshot:
    time: float
    scheduler_name: str
    scenario_name: str
    function_id: str
    observed_rate: float
    predicted_rate: float
    safe_rate: float
    warm_target: int


@dataclass
class SimulationOutput:
    scheduler_name: str
    scenario_name: str
    results: List[InvocationResult]
    utilization: float
    idle_warm_cost: float
    warm_pool_trace: List[WarmPoolSnapshot] = field(default_factory=list)
    arrival_rate_trace: List[ArrivalRateSnapshot] = field(default_factory=list)
    metadata: Dict[str, float | int | str] = field(default_factory=dict)


@dataclass(frozen=True)
class Workload:
    name: str
    invocations: List[Invocation]
    function_profiles: Dict[str, FunctionProfile]
    duration: float
    description: str = ""
    rate_trace: Optional[List[Tuple[float, float]]] = None
