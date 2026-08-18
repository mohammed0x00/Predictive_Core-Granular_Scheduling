from __future__ import annotations

import heapq
import math
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config import SchedulerConfig, SimulationConfig
from .models import (
    ArrivalRateSnapshot,
    Core,
    FunctionProfile,
    Invocation,
    SchedulingDecision,
    WarmPoolSnapshot,
    WorkerNode,
)
from .utils import multiplicative_lognormal_noise, poisson_quantile

WarmKey = Tuple[int, str]


@dataclass
class SchedulerState:
    """Mutable simulation state visible to schedulers."""

    sim_config: SimulationConfig
    scheduler_name: str
    scenario_name: str
    function_profiles: Dict[str, FunctionProfile]
    nodes: List[WorkerNode]
    warm_targets: Dict[WarmKey, int] = field(default_factory=lambda: defaultdict(int))
    warm_active: Dict[WarmKey, int] = field(default_factory=lambda: defaultdict(int))
    active_invocations: Dict[WarmKey, int] = field(default_factory=lambda: defaultdict(int))
    arrival_times_by_function: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    warm_pool_trace: List[WarmPoolSnapshot] = field(default_factory=list)
    arrival_rate_trace: List[ArrivalRateSnapshot] = field(default_factory=list)
    idle_warm_cost: float = 0.0
    current_time: float = 0.0
    image_cached: set = field(default_factory=set)
    _last_cost_time: float = 0.0
    # (time, serial, event_type, node_id, function_id, payload). payload is
    # only meaningful for "resize" events (the new effective warm target);
    # other event types carry 0. serial is globally unique and monotonic, so
    # heapq never needs to compare beyond (time, serial) and mixing event
    # "shapes" is always safe.
    _event_heap: List[Tuple[float, int, str, int, str, int]] = field(default_factory=list)
    _event_serial: int = 0
    _rng: Optional[np.random.Generator] = field(default=None, repr=False, compare=False)

    # -- basic accessors ------------------------------------------------
    def all_cores(self) -> Iterable[Core]:
        for node in self.nodes:
            yield from node.cores

    def get_core(self, node_id: int, core_id: int) -> Core:
        return self.nodes[node_id].cores[core_id]

    def record_arrival(self, invocation: Invocation) -> None:
        self.arrival_times_by_function[invocation.function_id].append(invocation.arrival_time)

    def count_arrivals(self, function_id: str, start: float, end: float) -> int:
        arrivals = self.arrival_times_by_function.get(function_id, [])
        return sum(1 for time in arrivals if start <= time < end)

    def node_ids(self) -> List[int]:
        return [node.node_id for node in self.nodes]

    # -- telemetry (Reviewer comment 3: "perfect telemetry") -------------
    @property
    def rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(self.sim_config.random_seed * 7919 + 104729)
        return self._rng

    def observed_rate(self, function_id: str, start: float, end: float) -> float:
        """Arrival rate over [start, end) as a controller would *measure*
        it: subject to configured telemetry noise, not the ground truth the
        simulator itself knows. Every predictive/reactive control loop
        should read rates through this method rather than count_arrivals
        directly, so its forecast is built on the same imperfect signal a
        real monitoring pipeline would provide."""

        window = max(end - start, 1e-9)
        true_rate = self.count_arrivals(function_id, start, end) / window
        return multiplicative_lognormal_noise(self.rng, true_rate, self.sim_config.telemetry_noise_std)

    # -- warm-pool bookkeeping -------------------------------------------
    def warm_available(self, node_id: int, function_id: str) -> int:
        key = (node_id, function_id)
        return max(0, self.warm_targets[key] - self.warm_active[key])

    def warm_active_at(self, node_id: int, function_id: str, time: float) -> int:
        """Approximate occupied warm slots at a possible start time.

        For an invocation that starts immediately, the current warm-active count
        is exact. For a queued invocation, the model assumes warm slots can be
        reused before the selected core becomes free, which avoids charging cold
        starts simply because a request waited in a core queue.
        """

        if time <= self.current_time + 1e-9:
            return max(0, self.warm_active[(node_id, function_id)])
        return 0

    def warm_available_at(self, node_id: int, function_id: str, time: float) -> int:
        key = (node_id, function_id)
        return max(0, self.warm_targets[key] - self.warm_active_at(node_id, function_id, time))

    def total_warm_target(self, function_id: str) -> int:
        return sum(self.warm_targets[(node.node_id, function_id)] for node in self.nodes)

    def total_warm_active(self, function_id: str) -> int:
        return sum(self.warm_active[(node.node_id, function_id)] for node in self.nodes)

    def total_active_for_function(self, function_id: str) -> int:
        return sum(self.active_invocations[(node.node_id, function_id)] for node in self.nodes)

    def total_idle_warm(self) -> int:
        idle = 0
        for node in self.nodes:
            for function_id in self.function_profiles:
                key = (node.node_id, function_id)
                idle += max(0, self.warm_targets[key] - self.warm_active[key])
        return idle

    def backlog_work_seconds(self, time: float) -> float:
        return sum(max(0.0, core.available_at - time) for core in self.all_cores())

    def busy_core_fraction(self, time: float) -> float:
        total = self.sim_config.total_cores
        if total == 0:
            return 0.0
        busy = sum(1 for core in self.all_cores() if core.available_at > time)
        return busy / total

    # -- memory pressure (Reviewer comment 3: "no memory pressure") ------
    def memory_capped_target(self, node_id: int, function_id: str, desired: int) -> int:
        """Clip a per-node warm-pool request to what the node's configured
        memory actually allows, given memory already committed to *other*
        functions' warm/active containers on that node."""

        desired = max(0, int(desired))
        if not self.sim_config.memory_pressure_enabled:
            return desired
        node = self.nodes[node_id]
        profile = self.function_profiles.get(function_id)
        if profile is None or profile.memory_mb <= 0:
            return desired
        # active_invocations counts everything *dispatched but not yet
        # finished*, including invocations still queued behind a busy core
        # with a future start time -- under a queueing backlog this can
        # balloon far past what could ever be simultaneously resident on
        # the node. A node cannot truly run more concurrent instances of a
        # function than it has cores, so that many-cores bound (not the
        # raw backlog count) is what should compete for memory alongside
        # the explicit warm target; without this cap, one function's
        # backlog starves every other function's warm pool of memory,
        # which starves it into more cold starts, which grows its own
        # backlog -- a runaway feedback loop rather than real contention.
        node_cores = len(node.cores)
        other_mb = 0
        for other_id, other_profile in self.function_profiles.items():
            if other_id == function_id:
                continue
            key = (node_id, other_id)
            committed = max(self.warm_targets[key], min(self.active_invocations[key], node_cores))
            other_mb += committed * other_profile.memory_mb
        available_mb = max(0, node.memory_capacity_mb - other_mb)
        max_slots = int(available_mb // profile.memory_mb)
        return max(0, min(desired, max_slots))

    # -- image cache (Reviewer comment 3: "no container image variability")
    def image_pull_penalty(self, node_id: int, function_id: str, profile: FunctionProfile, base_penalty: float) -> float:
        """One-time extra cold-start latency the first time (node, function)
        cold-starts (an uncached image layer must be pulled); free on
        subsequent cold starts of the same pair (local layer cache hit)."""

        if base_penalty <= 0.0:
            return 0.0
        key = (node_id, function_id)
        if key in self.image_cached:
            return 0.0
        self.image_cached.add(key)
        size_factor = max(0.25, profile.memory_mb / 256.0)
        return base_penalty * size_factor

    # -- warm-pool sizing / provisioning delay ----------------------------
    def set_global_warm_target(self, function_id: str, total_target: int) -> None:
        """Evenly spread a function's warm pool across nodes, taking effect
        immediately. Used only for one-time t=0 initialization (a freshly
        booted fleet is assumed to start with its initial pool already
        warm); scheduler control loops that re-provision mid-simulation
        should use request_global_warm_target instead."""

        total_target = max(0, int(total_target))
        node_count = max(1, len(self.nodes))
        base = total_target // node_count
        remainder = total_target % node_count
        for index, node in enumerate(self.nodes):
            self.warm_targets[(node.node_id, function_id)] = base + (1 if index < remainder else 0)

    def set_per_node_warm_target(self, function_id: str, per_node_target: int) -> None:
        for node in self.nodes:
            self.warm_targets[(node.node_id, function_id)] = max(0, int(per_node_target))

    def request_scale(self, node_id: int, function_id: str, new_target: int, delay: float) -> None:
        """Request a warm-pool target change for (node, function). Increases
        take `delay` seconds to become effective (non-instantaneous
        provisioning, Reviewer comment 3); decreases apply immediately
        (ceasing to keep a container warm is not provisioning-bound)."""

        key = (node_id, function_id)
        new_target = max(0, int(new_target))
        current = self.warm_targets[key]
        if new_target <= current or delay <= 1e-9:
            self.warm_targets[key] = new_target
            return
        effective_time = self.current_time + delay
        self._event_serial += 1
        heapq.heappush(
            self._event_heap,
            (effective_time, self._event_serial, "resize", node_id, function_id, new_target),
        )

    def request_global_warm_target(self, function_id: str, total_target: int, delay: float) -> None:
        """Like set_global_warm_target, but goes through request_scale (so
        it respects provisioning delay) and through memory_capped_target
        (so it respects per-node memory pressure) on each node's share."""

        total_target = max(0, int(total_target))
        node_count = max(1, len(self.nodes))
        base = total_target // node_count
        remainder = total_target % node_count
        for index, node in enumerate(self.nodes):
            per_node = base + (1 if index < remainder else 0)
            per_node = self.memory_capped_target(node.node_id, function_id, per_node)
            self.request_scale(node.node_id, function_id, per_node, delay)

    def snapshot_warm_pools(self, time: float) -> None:
        for function_id in self.function_profiles:
            target = self.total_warm_target(function_id)
            active = self.total_warm_active(function_id)
            self.warm_pool_trace.append(
                WarmPoolSnapshot(
                    time=time,
                    scheduler_name=self.scheduler_name,
                    scenario_name=self.scenario_name,
                    function_id=function_id,
                    target=target,
                    active=active,
                    idle=max(0, target - active),
                )
            )

    def reserve_invocation(
        self,
        start_time: float,
        finish_time: float,
        node_id: int,
        function_id: str,
        warm_used: bool,
    ) -> None:
        key = (node_id, function_id)
        self.active_invocations[key] += 1
        self._event_serial += 1
        if warm_used:
            if start_time <= self.current_time + 1e-9:
                self.warm_active[key] += 1
            else:
                heapq.heappush(
                    self._event_heap,
                    (start_time, self._event_serial, "warm_start", node_id, function_id, 0),
                )
                self._event_serial += 1
            heapq.heappush(
                self._event_heap,
                (finish_time, self._event_serial, "finish_warm", node_id, function_id, 0),
            )
        else:
            heapq.heappush(
                self._event_heap,
                (finish_time, self._event_serial, "finish_cold", node_id, function_id, 0),
            )

    def _finish_invocation(self, node_id: int, function_id: str, warm_used: bool) -> None:
        key = (node_id, function_id)
        self.active_invocations[key] = max(0, self.active_invocations[key] - 1)
        if warm_used:
            self.warm_active[key] = max(0, self.warm_active[key] - 1)

    def _process_event(self, event_type: str, node_id: int, function_id: str, payload: int = 0) -> None:
        if event_type == "warm_start":
            self.warm_active[(node_id, function_id)] += 1
        elif event_type == "finish_warm":
            self._finish_invocation(node_id, function_id, warm_used=True)
        elif event_type == "finish_cold":
            self._finish_invocation(node_id, function_id, warm_used=False)
        elif event_type == "resize":
            self.warm_targets[(node_id, function_id)] = payload

    def _integrate_idle_cost_until(self, time: float) -> None:
        if time <= self._last_cost_time:
            return
        elapsed = time - self._last_cost_time
        self.idle_warm_cost += (
            elapsed * self.total_idle_warm() * self.sim_config.idle_cost_per_container_second
        )
        self._last_cost_time = time

    def advance_time(self, new_time: float) -> None:
        """Advance simulated time, releasing warm slots / applying resize
        events exactly at their scheduled instants."""

        new_time = max(new_time, self.current_time)
        while self._event_heap and self._event_heap[0][0] <= new_time:
            event_time, _, event_type, node_id, function_id, payload = heapq.heappop(self._event_heap)
            self._integrate_idle_cost_until(event_time)
            self._process_event(event_type, node_id, function_id, payload)
            self.current_time = event_time
        self._integrate_idle_cost_until(new_time)
        self.current_time = new_time


class BaseScheduler:
    name = "base"
    #: Whether this scheduler's *per-invocation dispatch* rule consults
    #: per-function predictive state (as opposed to purely core-availability
    #: rules like least-loaded). Used to scale the modeled per-invocation
    #: scheduling overhead (Reviewer comment 3: "no scheduler overhead
    #: scaling"). Only the PCG-S family sets this True; HHP and MPC use
    #: least-loaded dispatch so are O(c) like LL/SWP/RA despite having
    #: richer *control loops*.
    uses_predictive_state = False

    def __init__(self, config: SchedulerConfig | None = None):
        self.config = config or SchedulerConfig()

    def initialize(self, state: SchedulerState) -> None:
        for function_id in state.function_profiles:
            state.set_per_node_warm_target(function_id, self.config.initial_warm_per_function_per_node)
        state.snapshot_warm_pools(0.0)

    def advance_control(self, time: float, state: SchedulerState) -> None:
        return None

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        raise NotImplementedError

    def _least_loaded_core(self, state: SchedulerState) -> Core:
        return min(state.all_cores(), key=lambda core: (core.available_at, core.node_id, core.core_id))


class RoundRobinScheduler(BaseScheduler):
    name = "round_robin"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(config)
        self._next_core_index = 0

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        cores = list(state.all_cores())
        core = cores[self._next_core_index % len(cores)]
        self._next_core_index += 1
        return SchedulingDecision(node_id=core.node_id, core_id=core.core_id, score=float(self._next_core_index), cores_evaluated=1)


class LeastLoadedScheduler(BaseScheduler):
    name = "least_loaded"

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        core = self._least_loaded_core(state)
        return SchedulingDecision(
            node_id=core.node_id, core_id=core.core_id, score=core.available_at,
            cores_evaluated=state.sim_config.total_cores,
        )


class StaticWarmPoolScheduler(LeastLoadedScheduler):
    name = "static_warm_pool"

    def initialize(self, state: SchedulerState) -> None:
        for function_id in state.function_profiles:
            state.set_per_node_warm_target(function_id, self.config.static_warm_per_function_per_node)
        state.snapshot_warm_pools(0.0)


class ReactiveAutoscalingScheduler(LeastLoadedScheduler):
    name = "reactive_autoscaling"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(config)
        self._next_control_time = self.config.control_interval

    def advance_control(self, time: float, state: SchedulerState) -> None:
        while self._next_control_time <= time:
            state.advance_time(self._next_control_time)
            self._run_control_loop(self._next_control_time, state)
            self._next_control_time += self.config.control_interval

    def _run_control_loop(self, time: float, state: SchedulerState) -> None:
        start = max(0.0, time - self.config.control_interval)
        pressure = state.backlog_work_seconds(time) / max(1, state.sim_config.total_cores)
        busy_fraction = state.busy_core_fraction(time)
        scale_up = (
            pressure >= self.config.reactive_threshold_seconds
            or busy_fraction >= self.config.reactive_utilization_threshold
        )

        for function_id in state.function_profiles:
            # RA's scale up/down gate is driven by its own scheduling state
            # (queue backlog, core busy-fraction) which it knows exactly
            # (those are its own past decisions), not external telemetry;
            # only the "has there been any traffic at all" gate reads
            # arrival counts, so it is left on the noise-free accessor.
            observed = state.count_arrivals(function_id, start, time)
            current_target = state.total_warm_target(function_id)
            minimum_target = self.config.initial_warm_per_function_per_node * len(state.nodes)
            if scale_up and observed > 0:
                next_target = min(
                    self.config.reactive_max_warm_per_function,
                    current_target + self.config.reactive_scale_step,
                )
            elif not scale_up and current_target > minimum_target:
                next_target = max(minimum_target, current_target - 1)
            else:
                next_target = current_target
            state.request_global_warm_target(function_id, next_target, state.sim_config.warm_pool_provision_delay)
        state.snapshot_warm_pools(time)

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        best_core = None
        best_score = math.inf
        cores_evaluated = 0
        for core in state.all_cores():
            cores_evaluated += 1
            start_time = max(invocation.arrival_time, core.available_at)
            cold_risk = 0.0 if state.warm_available_at(core.node_id, invocation.function_id, start_time) > 0 else 1.0
            score = max(0.0, core.available_at - invocation.arrival_time) + 0.25 * cold_risk
            if score < best_score:
                best_score = score
                best_core = core
        assert best_core is not None
        return SchedulingDecision(best_core.node_id, best_core.core_id, best_score, cores_evaluated=cores_evaluated)


class HistoricalHintScheduler(BaseScheduler):
    """Coarse, node-granular, history-hint-driven pre-warming.

    Inspired by the family of application/history-knowledge-hint approaches
    to FaaS keep-alive sizing (e.g. Bermbach, Karakaya and Buchholz, "Using
    Application Knowledge to Reduce Cold Starts in FaaS Services", ACM
    SAC 2020): a flat (unweighted) trailing-window rate estimate is
    projected over a fixed keep-alive horizon to size a per-function warm
    pool. Unlike PCG-S there is no adaptive smoothing, no residual-based
    safety-margin overlay, no quantile-based sizing, and dispatch is
    least-loaded rather than core-granular multi-objective scoring --
    matching this family's node-level (not per-core) granularity.
    """

    name = "hint_prewarming"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(config)
        self._next_control_time = self.config.control_interval

    def initialize(self, state: SchedulerState) -> None:
        for function_id in state.function_profiles:
            state.set_per_node_warm_target(function_id, self.config.initial_warm_per_function_per_node)
        state.snapshot_warm_pools(0.0)

    def advance_control(self, time: float, state: SchedulerState) -> None:
        while self._next_control_time <= time:
            state.advance_time(self._next_control_time)
            self._run_control_loop(self._next_control_time, state)
            self._next_control_time += self.config.control_interval

    def _run_control_loop(self, time: float, state: SchedulerState) -> None:
        window = min(self.config.hint_history_window, max(time, 1e-9))
        start = max(0.0, time - window)
        for function_id in state.function_profiles:
            hinted_rate = state.observed_rate(function_id, start, time)
            warm_target = int(math.ceil(hinted_rate * self.config.hint_keepalive_horizon))
            warm_target = min(self.config.max_warm_containers, max(0, warm_target))
            if hinted_rate > 0.0:
                warm_target = max(warm_target, self.config.initial_warm_per_function_per_node)
            state.request_global_warm_target(function_id, warm_target, state.sim_config.warm_pool_provision_delay)
            state.arrival_rate_trace.append(
                ArrivalRateSnapshot(
                    time=time, scheduler_name=state.scheduler_name, scenario_name=state.scenario_name,
                    function_id=function_id, observed_rate=hinted_rate, predicted_rate=hinted_rate,
                    safe_rate=hinted_rate, warm_target=warm_target,
                )
            )
        state.snapshot_warm_pools(time)

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        core = self._least_loaded_core(state)
        return SchedulingDecision(
            node_id=core.node_id, core_id=core.core_id, score=core.available_at,
            cores_evaluated=state.sim_config.total_cores,
        )


class ModelPredictiveScheduler(BaseScheduler):
    """Receding-horizon predictive warm-pool controller.

    Inspired by Nguyen, Bhuyan and Elmroth, "Taming Cold Starts: Proactive
    Serverless Scheduling with Model Predictive Control" (MASCOTS 2025): a
    Holt's-linear-trend forecast (level + trend) is rolled forward over a
    short horizon of future control intervals, and the warm-pool target is
    sized to cover the worst (highest-demand) point in that horizon at a
    target service quantile -- re-solved every control epoch (receding
    horizon), which lets it anticipate a ramping burst ahead of a
    single-step EWMA. Unlike PCG-S there is no residual-based safety-margin
    overlay and no per-core multi-objective scoring (dispatch is
    least-loaded across the cluster, matching this family's coarser
    dispatch granularity).
    """

    name = "mpc_scheduler"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(config)
        self._next_control_time = self.config.control_interval
        self.level: Dict[str, float] = defaultdict(float)
        self.trend: Dict[str, float] = defaultdict(float)
        self._seen_functions: set = set()

    def initialize(self, state: SchedulerState) -> None:
        for function_id in state.function_profiles:
            state.set_per_node_warm_target(function_id, self.config.initial_warm_per_function_per_node)
            self.level[function_id] = 0.0
            self.trend[function_id] = 0.0
        state.snapshot_warm_pools(0.0)

    def advance_control(self, time: float, state: SchedulerState) -> None:
        while self._next_control_time <= time:
            state.advance_time(self._next_control_time)
            self._run_control_loop(self._next_control_time, state)
            self._next_control_time += self.config.control_interval

    def _update_forecast(self, function_id: str, observed_rate: float) -> None:
        beta = self.config.mpc_trend_beta
        gamma = self.config.mpc_trend_gamma
        damping = self.config.mpc_trend_damping
        if function_id not in self._seen_functions:
            self.level[function_id] = observed_rate
            self.trend[function_id] = 0.0
            self._seen_functions.add(function_id)
            return
        previous_level = self.level[function_id]
        damped_previous_trend = damping * self.trend[function_id]
        new_level = beta * observed_rate + (1.0 - beta) * (previous_level + damped_previous_trend)
        new_trend = gamma * (new_level - previous_level) + (1.0 - gamma) * damped_previous_trend
        self.level[function_id] = max(0.0, new_level)
        self.trend[function_id] = new_trend

    def _run_control_loop(self, time: float, state: SchedulerState) -> None:
        window = self.config.control_interval
        start = max(0.0, time - window)
        damping = self.config.mpc_trend_damping
        for function_id in state.function_profiles:
            observed_rate = state.observed_rate(function_id, start, time)
            self._update_forecast(function_id, observed_rate)
            level = self.level[function_id]
            trend = self.trend[function_id]

            # Damped h-step forecast: level + trend * (phi + phi^2 + ... +
            # phi^h), a bounded geometric series rather than an unbounded
            # linear one (see mpc_trend_damping docstring in config.py).
            horizon_rates = []
            damped_sum, phi_power = 0.0, 1.0
            for _ in range(1, self.config.mpc_horizon_steps + 1):
                phi_power *= damping
                damped_sum += phi_power
                horizon_rates.append(max(0.0, level + damped_sum * trend))
            worst_case_rate = max(horizon_rates) if horizon_rates else level
            expected_demand = max(0.0, worst_case_rate * self.config.prediction_window)
            quantile = poisson_quantile(expected_demand, 1.0 - self.config.cold_start_target)
            warm_target = min(self.config.max_warm_containers, int(max(0, quantile)))
            if observed_rate > 0.0:
                warm_target = max(warm_target, self.config.initial_warm_per_function_per_node)
            state.request_global_warm_target(function_id, warm_target, state.sim_config.warm_pool_provision_delay)
            state.arrival_rate_trace.append(
                ArrivalRateSnapshot(
                    time=time, scheduler_name=state.scheduler_name, scenario_name=state.scenario_name,
                    function_id=function_id, observed_rate=observed_rate, predicted_rate=level,
                    safe_rate=worst_case_rate, warm_target=warm_target,
                )
            )
        state.snapshot_warm_pools(time)

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        core = self._least_loaded_core(state)
        return SchedulingDecision(
            node_id=core.node_id, core_id=core.core_id, score=core.available_at,
            cores_evaluated=state.sim_config.total_cores,
        )


class PredictiveCoreGranularScheduler(BaseScheduler):
    name = "pcg_s"
    uses_predictive_state = True

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(config)
        self._next_control_time = self.config.control_interval
        self.lambda_hat: Dict[str, float] = defaultdict(float)
        self.safe_lambda: Dict[str, float] = defaultdict(float)
        self.residuals: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=12))
        self.core_targets: Dict[str, int] = defaultdict(lambda: 1)

    def initialize(self, state: SchedulerState) -> None:
        for function_id in state.function_profiles:
            state.set_per_node_warm_target(function_id, self.config.initial_warm_per_function_per_node)
            self.lambda_hat[function_id] = 0.0
            self.safe_lambda[function_id] = 0.0
            self.core_targets[function_id] = 1
        state.snapshot_warm_pools(0.0)

    def update_ewma(self, function_id: str, observed_rate: float) -> float:
        if not self.config.pcgs_use_ewma:
            # Ablation: "PCG-S without EWMA" -- the "prediction" is just the
            # latest (telemetry-noised) observation, with no smoothing.
            self.lambda_hat[function_id] = max(0.0, observed_rate)
            return self.lambda_hat[function_id]
        previous = self.lambda_hat.get(function_id, observed_rate)
        updated = self.config.alpha * observed_rate + (1.0 - self.config.alpha) * previous
        self.lambda_hat[function_id] = max(0.0, updated)
        return self.lambda_hat[function_id]

    def calculate_warm_target(self, safe_rate: float) -> int:
        expected_demand = max(0.0, safe_rate * self.config.prediction_window)
        if not self.config.pcgs_use_quantile:
            # Ablation: "PCG-S without quantile provisioning" -- size to the
            # expected mean demand with a plain ceiling, no probabilistic
            # safety stock.
            return min(self.config.max_warm_containers, int(math.ceil(expected_demand)))
        quantile = poisson_quantile(expected_demand, 1.0 - self.config.cold_start_target)
        return min(self.config.max_warm_containers, int(max(0, quantile)))

    def advance_control(self, time: float, state: SchedulerState) -> None:
        while self._next_control_time <= time:
            state.advance_time(self._next_control_time)
            self._run_control_loop(self._next_control_time, state)
            self._next_control_time += self.config.control_interval

    def _run_control_loop(self, time: float, state: SchedulerState) -> None:
        window = self.config.control_interval
        start = max(0.0, time - window)
        raw_core_targets: Dict[str, int] = {}

        for function_id, profile in state.function_profiles.items():
            observed_rate = state.observed_rate(function_id, start, time)
            predicted = self.update_ewma(function_id, observed_rate)

            if self.config.pcgs_use_safety_margin:
                residual = observed_rate - predicted
                self.residuals[function_id].append(residual)
                sigma = statistics.pstdev(self.residuals[function_id]) if len(self.residuals[function_id]) > 1 else abs(residual)
                safe = max(0.0, predicted + self.config.kappa * sigma)
            else:
                # Ablation: "PCG-S without safety margin" -- provision to
                # the point prediction only.
                safe = max(0.0, predicted)

            self.safe_lambda[function_id] = safe
            warm_target = self.calculate_warm_target(safe)
            if observed_rate > 0.0:
                warm_target = max(warm_target, self.config.initial_warm_per_function_per_node)
            state.request_global_warm_target(function_id, warm_target, state.sim_config.warm_pool_provision_delay)

            service_rate = 1.0 / max(profile.mean_execution_time, 1e-6)
            raw_core_targets[function_id] = max(1, math.ceil((safe + self.config.slack_delta) / service_rate))
            state.arrival_rate_trace.append(
                ArrivalRateSnapshot(
                    time=time,
                    scheduler_name=state.scheduler_name,
                    scenario_name=state.scenario_name,
                    function_id=function_id,
                    observed_rate=observed_rate,
                    predicted_rate=predicted,
                    safe_rate=safe,
                    warm_target=warm_target,
                )
            )

        self._fit_core_targets_to_capacity(raw_core_targets, state.sim_config.total_cores)
        state.snapshot_warm_pools(time)

    def _fit_core_targets_to_capacity(self, raw_targets: Dict[str, int], total_cores: int) -> None:
        total_requested = sum(raw_targets.values())
        if total_requested <= max(1, total_cores):
            self.core_targets.update(raw_targets)
            return

        scale = max(1, total_cores) / total_requested
        scaled = {function_id: max(1, int(math.floor(target * scale))) for function_id, target in raw_targets.items()}
        while sum(scaled.values()) > total_cores:
            largest = max(scaled, key=lambda function_id: scaled[function_id])
            if scaled[largest] <= 1:
                break
            scaled[largest] -= 1
        self.core_targets.update(scaled)

    def select_core(self, invocation: Invocation, state: SchedulerState) -> SchedulingDecision:
        function_id = invocation.function_id
        target_per_node = max(1.0, self.core_targets.get(function_id, 1) / max(1, len(state.nodes)))
        total_active = state.total_active_for_function(function_id)
        function_target = max(1, self.core_targets.get(function_id, 1))
        overload_penalty = max(0.0, (total_active - function_target) / function_target)
        queue_only = self.config.pcgs_dispatch_mode == "queue_only"

        best_core = None
        best_score = math.inf
        cores_evaluated = 0
        for core in state.all_cores():
            cores_evaluated += 1
            core_queue_delay = max(0.0, core.available_at - invocation.arrival_time)
            if queue_only:
                # Ablation: "queue-only dispatch" -- strip the multi-
                # objective core score down to pure queue-delay
                # minimization (the warm-pool provisioning machinery above
                # is left intact, isolating the dispatch formula's own
                # contribution).
                score = core_queue_delay
            else:
                start_time = max(invocation.arrival_time, core.available_at)
                node_function_active = state.active_invocations[(core.node_id, function_id)]
                predicted_load = node_function_active / target_per_node
                cold_risk = 0.0 if state.warm_available_at(core.node_id, function_id, start_time) > 0 else 1.0
                score = (
                    self.config.gamma_utilization * core_queue_delay
                    + self.config.gamma_predicted_load * predicted_load
                    + self.config.gamma_cold_start * cold_risk
                    + 0.10 * overload_penalty
                )
            if score < best_score:
                best_score = score
                best_core = core

        assert best_core is not None
        return SchedulingDecision(
            node_id=best_core.node_id, core_id=best_core.core_id, score=best_score,
            cores_evaluated=cores_evaluated,
        )


class PCGSWithoutEWMA(PredictiveCoreGranularScheduler):
    """Ablation: PCG-S without EWMA (Reviewer comment 7)."""

    name = "pcgs_no_ewma"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(replace(config or SchedulerConfig(), pcgs_use_ewma=False))


class PCGSWithoutQuantile(PredictiveCoreGranularScheduler):
    """Ablation: PCG-S without quantile provisioning (Reviewer comment 7)."""

    name = "pcgs_no_quantile"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(replace(config or SchedulerConfig(), pcgs_use_quantile=False))


class PCGSWithoutSafetyMargin(PredictiveCoreGranularScheduler):
    """Ablation: PCG-S without safety margin (Reviewer comment 7)."""

    name = "pcgs_no_safety_margin"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(replace(config or SchedulerConfig(), pcgs_use_safety_margin=False))


class PCGSQueueOnlyDispatch(PredictiveCoreGranularScheduler):
    """Ablation: queue-only dispatch (Reviewer comment 7)."""

    name = "pcgs_queue_only"

    def __init__(self, config: SchedulerConfig | None = None):
        super().__init__(replace(config or SchedulerConfig(), pcgs_dispatch_mode="queue_only"))


def create_scheduler(name: str, config: SchedulerConfig | None = None) -> BaseScheduler:
    normalized = name.lower().strip()
    if normalized in {"round_robin", "rr"}:
        return RoundRobinScheduler(config)
    if normalized in {"least_loaded", "ll"}:
        return LeastLoadedScheduler(config)
    if normalized in {"reactive_autoscaling", "reactive", "ra"}:
        return ReactiveAutoscalingScheduler(config)
    if normalized in {"static_warm_pool", "static", "swp"}:
        return StaticWarmPoolScheduler(config)
    if normalized in {"hint_prewarming", "hhp", "hint"}:
        return HistoricalHintScheduler(config)
    if normalized in {"mpc_scheduler", "mpc"}:
        return ModelPredictiveScheduler(config)
    if normalized in {"pcg_s", "pcgs", "predictive"}:
        return PredictiveCoreGranularScheduler(config)
    if normalized in {"pcgs_no_ewma"}:
        return PCGSWithoutEWMA(config)
    if normalized in {"pcgs_no_quantile"}:
        return PCGSWithoutQuantile(config)
    if normalized in {"pcgs_no_safety_margin"}:
        return PCGSWithoutSafetyMargin(config)
    if normalized in {"pcgs_queue_only"}:
        return PCGSQueueOnlyDispatch(config)
    raise ValueError(f"Unknown scheduler: {name}")


def default_scheduler_names() -> List[str]:
    """The main comparison set: the four classic baselines, the two
    related-work-inspired predictive baselines (Reviewer comment 1), and
    PCG-S."""

    return [
        "round_robin",
        "least_loaded",
        "reactive_autoscaling",
        "static_warm_pool",
        "hint_prewarming",
        "mpc_scheduler",
        "pcg_s",
    ]


def ablation_scheduler_names() -> List[str]:
    """PCG-S and its four single-component ablations (Reviewer comment 7)."""

    return [
        "pcg_s",
        "pcgs_no_ewma",
        "pcgs_no_quantile",
        "pcgs_no_safety_margin",
        "pcgs_queue_only",
    ]
