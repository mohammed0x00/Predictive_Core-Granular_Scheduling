from __future__ import annotations

import time
from typing import List

from .config import SimulationConfig
from .models import Core, InvocationResult, SimulationOutput, WorkerNode, Workload
from .schedulers import BaseScheduler, SchedulerState


class ServerlessSimulator:
    """Discrete-event simulator for the serverless scheduling model.

    Arrivals are processed chronologically. Each CPU core owns an availability
    timestamp, so assigning an invocation to a busy core naturally creates
    queueing delay on that core. Cold-start delay is added to the occupied
    interval when the selected node has no idle warm container for the function.
    """

    def __init__(self, config: SimulationConfig):
        self.config = config

    def _create_nodes(self) -> List[WorkerNode]:
        return [
            WorkerNode(
                node_id=node_id,
                memory_capacity_mb=self.config.node_memory_mb,
                cores=[Core(node_id=node_id, core_id=core_id) for core_id in range(self.config.cores_per_node)],
            )
            for node_id in range(self.config.num_nodes)
        ]

    def run(self, workload: Workload, scheduler: BaseScheduler, scenario_name: str | None = None) -> SimulationOutput:
        scenario = scenario_name or workload.name
        nodes = self._create_nodes()
        state = SchedulerState(
            sim_config=self.config,
            scheduler_name=scheduler.name,
            scenario_name=scenario,
            function_profiles=workload.function_profiles,
            nodes=nodes,
        )
        scheduler.initialize(state)

        invocation_results: List[InvocationResult] = []
        for invocation in workload.invocations:
            if invocation.arrival_time > self.config.duration:
                continue

            scheduler.advance_control(invocation.arrival_time, state)
            state.advance_time(invocation.arrival_time)
            state.record_arrival(invocation)

            overhead_started = time.perf_counter()
            decision = scheduler.select_core(invocation, state)
            overhead_seconds = time.perf_counter() - overhead_started

            core = state.get_core(decision.node_id, decision.core_id)
            start_time = max(invocation.arrival_time, core.available_at)
            waiting_time = start_time - invocation.arrival_time

            warm_used = state.warm_available_at(decision.node_id, invocation.function_id, start_time) > 0
            cold_start = not warm_used
            realized_cold_start = invocation.cold_start_time if cold_start else 0.0
            finish_time = start_time + realized_cold_start + invocation.execution_time
            latency = waiting_time + realized_cold_start + invocation.execution_time

            core.available_at = finish_time
            core.completed_invocations += 1
            if start_time < self.config.duration:
                core.busy_time += max(0.0, min(finish_time, self.config.duration) - start_time)

            state.reserve_invocation(
                start_time=start_time,
                finish_time=finish_time,
                node_id=decision.node_id,
                function_id=invocation.function_id,
                warm_used=warm_used,
            )

            invocation_results.append(
                InvocationResult(
                    invocation_id=invocation.invocation_id,
                    scheduler_name=scheduler.name,
                    scenario_name=scenario,
                    function_id=invocation.function_id,
                    tenant_id=invocation.tenant_id,
                    arrival_time=invocation.arrival_time,
                    start_time=start_time,
                    finish_time=finish_time,
                    waiting_time=waiting_time,
                    execution_time=invocation.execution_time,
                    cold_start_time=realized_cold_start,
                    cold_start=cold_start,
                    latency=latency,
                    node_id=decision.node_id,
                    core_id=decision.core_id,
                    scheduler_overhead_seconds=overhead_seconds,
                )
            )

        scheduler.advance_control(self.config.duration, state)
        state.advance_time(self.config.duration)

        total_capacity_time = max(1e-9, self.config.duration * self.config.total_cores)
        busy_time = sum(core.busy_time for node in nodes for core in node.cores)
        utilization = min(1.0, busy_time / total_capacity_time)

        return SimulationOutput(
            scheduler_name=scheduler.name,
            scenario_name=scenario,
            results=invocation_results,
            utilization=utilization,
            idle_warm_cost=state.idle_warm_cost,
            warm_pool_trace=state.warm_pool_trace,
            arrival_rate_trace=state.arrival_rate_trace,
            metadata={
                "duration": self.config.duration,
                "num_nodes": self.config.num_nodes,
                "cores_per_node": self.config.cores_per_node,
                "total_cores": self.config.total_cores,
            },
        )
