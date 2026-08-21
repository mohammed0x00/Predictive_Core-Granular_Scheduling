from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np

from .models import FunctionProfile, Invocation, Workload
from .utils import gamma_sample

RateFn = Callable[[float], float]


def default_function_profiles() -> Dict[str, FunctionProfile]:
    return {
        "image-resize": FunctionProfile(
            function_id="image-resize",
            tenant_id="tenant-a",
            mean_execution_time=0.22,
            mean_cold_start_time=0.65,
            execution_cv=0.45,
            cold_start_cv=0.35,
            memory_mb=256,
        ),
        "checkout": FunctionProfile(
            function_id="checkout",
            tenant_id="tenant-b",
            mean_execution_time=0.16,
            mean_cold_start_time=0.42,
            execution_cv=0.55,
            cold_start_cv=0.4,
            memory_mb=192,
        ),
        "analytics": FunctionProfile(
            function_id="analytics",
            tenant_id="tenant-c",
            mean_execution_time=0.38,
            mean_cold_start_time=0.9,
            execution_cv=0.6,
            cold_start_cv=0.45,
            memory_mb=512,
        ),
        "auth": FunctionProfile(
            function_id="auth",
            tenant_id="tenant-a",
            mean_execution_time=0.08,
            mean_cold_start_time=0.28,
            execution_cv=0.5,
            cold_start_cv=0.35,
            memory_mb=128,
        ),
    }


def _sample_invocation(
    invocation_id: int,
    arrival_time: float,
    profile: FunctionProfile,
    rng: np.random.Generator,
    workload_class: str,
    sla_threshold: float | None = None,
) -> Invocation:
    return Invocation(
        invocation_id=invocation_id,
        arrival_time=arrival_time,
        function_id=profile.function_id,
        execution_time=gamma_sample(rng, profile.mean_execution_time, profile.execution_cv),
        cold_start_time=gamma_sample(rng, profile.mean_cold_start_time, profile.cold_start_cv),
        tenant_id=profile.tenant_id,
        workload_class=workload_class,
        sla_threshold=sla_threshold,
    )


def _generate_poisson_arrivals(rate: float, duration: float, rng: np.random.Generator) -> List[float]:
    arrivals: List[float] = []
    if rate <= 0:
        return arrivals
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / rate))
        if t >= duration:
            break
        arrivals.append(t)
    return arrivals


def _generate_inhomogeneous_poisson(
    rate_fn: RateFn,
    max_rate: float,
    duration: float,
    rng: np.random.Generator,
) -> List[float]:
    arrivals: List[float] = []
    if max_rate <= 0:
        return arrivals
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / max_rate))
        if t >= duration:
            break
        if rng.random() <= max(rate_fn(t), 0.0) / max_rate:
            arrivals.append(t)
    return arrivals


def _build_workload(
    name: str,
    arrivals_by_function: Dict[str, Iterable[float]],
    profiles: Dict[str, FunctionProfile],
    duration: float,
    seed: int,
    description: str,
    workload_class: str,
    rate_trace: list[tuple[float, float]] | None = None,
    sla_by_function: Dict[str, float] | None = None,
) -> Workload:
    rng = np.random.default_rng(seed)
    invocations: List[Invocation] = []
    invocation_id = 0
    for function_id, arrivals in arrivals_by_function.items():
        profile = profiles[function_id]
        sla_threshold = (sla_by_function or {}).get(function_id)
        for arrival_time in arrivals:
            invocations.append(
                _sample_invocation(
                    invocation_id=invocation_id,
                    arrival_time=float(arrival_time),
                    profile=profile,
                    rng=rng,
                    workload_class=workload_class,
                    sla_threshold=sla_threshold,
                )
            )
            invocation_id += 1

    invocations.sort(key=lambda item: (item.arrival_time, item.invocation_id))
    invocations = [
        Invocation(
            invocation_id=index,
            arrival_time=invocation.arrival_time,
            function_id=invocation.function_id,
            execution_time=invocation.execution_time,
            cold_start_time=invocation.cold_start_time,
            tenant_id=invocation.tenant_id,
            workload_class=invocation.workload_class,
            sla_threshold=invocation.sla_threshold,
        )
        for index, invocation in enumerate(invocations)
    ]
    return Workload(
        name=name,
        invocations=invocations,
        function_profiles={key: profiles[key] for key in arrivals_by_function},
        duration=duration,
        description=description,
        rate_trace=rate_trace,
    )


def poisson_workload(
    duration: float,
    rate: float,
    seed: int,
    function_id: str = "image-resize",
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "poisson",
) -> Workload:
    profiles = profiles or default_function_profiles()
    rng = np.random.default_rng(seed)
    arrivals = _generate_poisson_arrivals(rate, duration, rng)
    trace = [(t, rate) for t in np.linspace(0, duration, num=50)]
    return _build_workload(
        name=name,
        arrivals_by_function={function_id: arrivals},
        profiles=profiles,
        duration=duration,
        seed=seed + 17,
        description=f"Stationary Poisson workload at {rate:.2f} invocations/s.",
        workload_class="poisson",
        rate_trace=trace,
    )


def sudden_burst_workload(
    duration: float,
    base_rate: float,
    burst_rate: float,
    burst_start: float,
    burst_end: float,
    seed: int,
    function_id: str = "image-resize",
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "sudden_burst",
) -> Workload:
    profiles = profiles or default_function_profiles()

    def rate_fn(t: float) -> float:
        return burst_rate if burst_start <= t < burst_end else base_rate

    rng = np.random.default_rng(seed)
    arrivals = _generate_inhomogeneous_poisson(rate_fn, max(base_rate, burst_rate), duration, rng)
    trace = [(float(t), float(rate_fn(float(t)))) for t in np.linspace(0, duration, num=120)]
    return _build_workload(
        name=name,
        arrivals_by_function={function_id: arrivals},
        profiles=profiles,
        duration=duration,
        seed=seed + 23,
        description=(
            f"Piecewise Poisson burst: {base_rate:.1f}/s baseline, "
            f"{burst_rate:.1f}/s from {burst_start:.1f}s to {burst_end:.1f}s."
        ),
        workload_class="sudden-burst",
        rate_trace=trace,
    )


def diurnal_spike_workload(
    duration: float,
    base_rate: float,
    amplitude: float,
    period: float,
    spikes: Sequence[tuple[float, float, float]],
    seed: int,
    function_id: str = "checkout",
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "diurnal_spike",
) -> Workload:
    profiles = profiles or default_function_profiles()

    def rate_fn(t: float) -> float:
        diurnal = base_rate * (1.0 + amplitude * math.sin(2.0 * math.pi * t / max(period, 1e-6)))
        spike_rate = sum(extra for start, end, extra in spikes if start <= t < end)
        return max(0.0, diurnal + spike_rate)

    max_rate = base_rate * (1.0 + abs(amplitude)) + sum(extra for _, _, extra in spikes)
    rng = np.random.default_rng(seed)
    arrivals = _generate_inhomogeneous_poisson(rate_fn, max_rate, duration, rng)
    trace = [(float(t), float(rate_fn(float(t)))) for t in np.linspace(0, duration, num=160)]
    return _build_workload(
        name=name,
        arrivals_by_function={function_id: arrivals},
        profiles=profiles,
        duration=duration,
        seed=seed + 31,
        description="Sinusoidal background load with one or more injected spikes.",
        workload_class="diurnal-spike",
        rate_trace=trace,
    )


def multi_tenant_workload(
    duration: float,
    seed: int,
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "multi_tenant_contention",
) -> Workload:
    profiles = profiles or default_function_profiles()
    rng = np.random.default_rng(seed)

    def image_rate(t: float) -> float:
        return 10.0 + (30.0 if 45.0 <= t < 75.0 else 0.0)

    def checkout_rate(t: float) -> float:
        return 18.0 + 6.0 * math.sin(2.0 * math.pi * t / max(duration, 1e-6))

    def analytics_rate(t: float) -> float:
        return 6.0 + (14.0 if 70.0 <= t < 110.0 else 0.0)

    def auth_rate(t: float) -> float:
        return 12.0

    functions: Dict[str, tuple[RateFn, float]] = {
        "image-resize": (image_rate, 40.0),
        "checkout": (checkout_rate, 24.0),
        "analytics": (analytics_rate, 20.0),
        "auth": (auth_rate, 12.0),
    }
    arrivals_by_function = {
        function_id: _generate_inhomogeneous_poisson(rate_fn, max_rate, duration, rng)
        for function_id, (rate_fn, max_rate) in functions.items()
    }
    trace = []
    for t in np.linspace(0, duration, num=160):
        total_rate = image_rate(float(t)) + checkout_rate(float(t)) + analytics_rate(float(t)) + auth_rate(float(t))
        trace.append((float(t), float(total_rate)))
    return _build_workload(
        name=name,
        arrivals_by_function=arrivals_by_function,
        profiles=profiles,
        duration=duration,
        seed=seed + 41,
        description="Four tenants/functions sharing the same worker-node and core pool.",
        workload_class="multi-tenant",
        rate_trace=trace,
    )


def flash_crowd_workload(
    duration: float,
    base_rate: float,
    peak_rate: float,
    wave_starts: Sequence[float],
    wave_width: float,
    seed: int,
    function_id: str = "image-resize",
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "flash_crowd",
) -> Workload:
    """Repeated short, extreme-amplitude bursts ("waves") well above anything
    seen in the sudden/sustained burst scenarios, stress-testing a
    predictor's ability to react to (and, across repeated waves, learn) a
    demand magnitude far outside its recent history."""

    profiles = profiles or default_function_profiles()

    def rate_fn(t: float) -> float:
        for wave_start in wave_starts:
            if wave_start <= t < wave_start + wave_width:
                return peak_rate
        return base_rate

    rng = np.random.default_rng(seed)
    arrivals = _generate_inhomogeneous_poisson(rate_fn, max(base_rate, peak_rate), duration, rng)
    trace = [(float(t), float(rate_fn(float(t)))) for t in np.linspace(0, duration, num=200)]
    amplification = peak_rate / max(base_rate, 1e-9)
    return _build_workload(
        name=name,
        arrivals_by_function={function_id: arrivals},
        profiles=profiles,
        duration=duration,
        seed=seed + 61,
        description=(
            f"Flash crowd: {len(wave_starts)} waves of {peak_rate:.0f} req/s for {wave_width:.1f}s each "
            f"against a {base_rate:.0f} req/s baseline ({amplification:.0f}x amplification)."
        ),
        workload_class="flash-crowd",
        rate_trace=trace,
    )


def mixed_sla_workload(
    duration: float,
    total_rate: float,
    critical_fraction: float,
    critical_sla: float,
    batch_sla: float,
    seed: int,
    critical_function_id: str = "checkout",
    batch_function_id: str = "analytics",
    profiles: Dict[str, FunctionProfile] | None = None,
    name: str = "mixed_sla",
) -> Workload:
    """Two SLA tiers sharing the same cluster: a latency-critical class
    (short SLA) and a batch-tolerant class (long SLA), so a scheduler's
    *implicit* prioritization behavior across SLA tiers can be evaluated."""

    profiles = profiles or default_function_profiles()
    critical_rate = total_rate * critical_fraction
    batch_rate = total_rate * (1.0 - critical_fraction)

    rng = np.random.default_rng(seed)
    critical_arrivals = _generate_poisson_arrivals(critical_rate, duration, rng)
    batch_arrivals = _generate_poisson_arrivals(batch_rate, duration, rng)
    trace = [(float(t), critical_rate + batch_rate) for t in np.linspace(0, duration, num=50)]

    return _build_workload(
        name=name,
        arrivals_by_function={critical_function_id: critical_arrivals, batch_function_id: batch_arrivals},
        profiles=profiles,
        duration=duration,
        seed=seed + 53,
        description=(
            f"Mixed-SLA workload: {critical_fraction * 100:.0f}% latency-critical traffic "
            f"(SLA={critical_sla:.2f}s) via '{critical_function_id}', "
            f"{(1 - critical_fraction) * 100:.0f}% batch-tolerant (SLA={batch_sla:.2f}s) via "
            f"'{batch_function_id}', {total_rate:.1f} req/s total."
        ),
        workload_class="mixed-sla",
        rate_trace=trace,
        sla_by_function={critical_function_id: critical_sla, batch_function_id: batch_sla},
    )


def build_named_workload(name: str, duration: float, seed: int) -> Workload:
    """Factory for the required project scenarios."""

    if name == "light_load":
        return poisson_workload(duration=duration, rate=20.0, seed=seed, name=name)
    if name == "moderate_load":
        return poisson_workload(duration=duration, rate=50.0, seed=seed, name=name)
    if name == "high_load":
        return poisson_workload(duration=duration, rate=57.0, seed=seed, name=name)
    if name == "sudden_burst":
        return sudden_burst_workload(
            duration=duration,
            base_rate=20.0,
            burst_rate=110.0,
            burst_start=0.35 * duration,
            burst_end=0.58 * duration,
            seed=seed,
            name=name,
        )
    if name == "sustained_burst":
        return sudden_burst_workload(
            duration=duration,
            base_rate=35.0,
            burst_rate=92.0,
            burst_start=0.22 * duration,
            burst_end=0.82 * duration,
            seed=seed,
            name=name,
        )
    if name == "diurnal_spike":
        return diurnal_spike_workload(
            duration=duration,
            base_rate=34.0,
            amplitude=0.45,
            period=duration,
            spikes=[(0.48 * duration, 0.63 * duration, 72.0)],
            seed=seed,
            name=name,
        )
    if name == "multi_tenant_contention":
        return multi_tenant_workload(duration=duration, seed=seed, name=name)
    if name == "core_constrained":
        # A 2-node x 3-core (6-core) pool has roughly 6 x (1/0.22) ~= 27
        # req/s of image-resize service capacity; base/burst rates below
        # keep peak utilization high (~0.8) without diverging into
        # unbounded overload, so "constrained" means "little slack to
        # absorb a burst", not "permanently unstable".
        return sudden_burst_workload(
            duration=duration,
            base_rate=10.0,
            burst_rate=22.0,
            burst_start=0.30 * duration,
            burst_end=0.70 * duration,
            seed=seed,
            name=name,
        )
    if name == "flash_crowd":
        return flash_crowd_workload(
            duration=duration,
            base_rate=20.0,
            peak_rate=200.0,
            wave_starts=[0.167 * duration, 0.458 * duration, 0.75 * duration],
            wave_width=duration / 12.0,
            seed=seed,
            name=name,
        )
    if name == "mixed_sla":
        return mixed_sla_workload(
            duration=duration,
            total_rate=50.0,
            critical_fraction=0.6,
            critical_sla=0.5,
            batch_sla=5.0,
            seed=seed,
            name=name,
        )
    if name == "azure_trace" or name.startswith("azure_trace_"):
        from .azure_trace import azure_trace_workload

        return azure_trace_workload(seed=seed, name=name)
    raise ValueError(f"Unknown workload scenario: {name}")
