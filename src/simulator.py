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
    interval when the selected node has no idle warm container for the
    function. On top of the core queueing model, three further latency
    contributors are layered in (each independently toggle-able via
    SimulationConfig, see idealized_simulation_config): a deterministic,
    complexity-scaled scheduling-decision overhead; a network/control-plane
    dispatch delay that grows with cluster-wide concurrency; and a one-time
    image-pull penalty the first time a given (node, function) pair cold
    starts.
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
        num_functions = max(1, len(workload.function_profiles))

        invocation_results: List[InvocationResult] = []
        for invocation in workload.invocations:
            if invocation.arrival_time > self.config.duration:
                continue

            scheduler.advance_control(invocation.arrival_time, state)
            state.advance_time(invocation.arrival_time)
            state.record_arrival(invocation)

            overhead_started = time.perf_counter()
            decision = scheduler.select_core(invocation, state)
            _wall_clock_overhead = time.perf_counter() - overhead_started  # diagnostic only; see modeled_overhead

            core = state.get_core(decision.node_id, decision.core_id)

            # Cold/warm classification happens at the pre-dispatch-delay
            # ready time, so the (small) modeled overhead/network terms
            # below cannot themselves flip a request from warm to cold --
            # they only add latency on top, matching how real schedulers
            # cannot know their own dispatch cost before deciding.
            core_ready_time = max(invocation.arrival_time, core.available_at)
            warm_used = state.warm_available_at(decision.node_id, invocation.function_id, core_ready_time) > 0
            cold_start = not warm_used

            function_term = (
                self.config.per_function_state_overhead_s * num_functions
                if getattr(scheduler, "uses_predictive_state", False)
                else 0.0
            )
            modeled_overhead = self.config.per_core_eval_overhead_s * decision.cores_evaluated + function_term
            concurrency_fraction = state.busy_core_fraction(invocation.arrival_time)
            network_delay = self.config.network_base_latency_s + self.config.network_contention_coeff_s * concurrency_fraction
            dispatch_delay = modeled_overhead + network_delay

            start_time = core_ready_time + dispatch_delay
            waiting_time = start_time - invocation.arrival_time

            profile = workload.function_profiles[invocation.function_id]
            image_penalty = (
                state.image_pull_penalty(decision.node_id, invocation.function_id, profile, self.config.image_pull_penalty_s)
                if cold_start
                else 0.0
            )
            realized_cold_start = (invocation.cold_start_time + image_penalty) if cold_start else 0.0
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

            sla_threshold = (
                invocation.sla_threshold if invocation.sla_threshold is not None else self.config.sla_latency_threshold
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
                    scheduler_overhead_seconds=modeled_overhead,
                    network_delay_seconds=network_delay,
                    image_pull_penalty_seconds=image_penalty,
                    sla_threshold=sla_threshold,
                    sla_violation=latency > sla_threshold,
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
