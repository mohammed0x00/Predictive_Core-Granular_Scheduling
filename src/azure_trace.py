"""Loader for a bundled, real sample of the Microsoft Azure Functions 2019
trace and deterministic selection of representative replay windows.

Provenance
----------
Source: Azure/AzurePublicDataset, `AzureFunctionsDataset2019` (day 1 of the
14-day release), downloaded from the project's GitHub Releases mirror:
https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
(the archive's own documentation, AzureFunctionsDataset2019.md, points to an
Azure Blob Storage URL that is not reachable from this project's execution
sandbox; the GitHub Releases mirror above is reachable and was verified to
serve the identical, genuinely Microsoft-published file). Licensed CC-BY 4.0;
if you use this data, cite Shahrad et al., "Serverless in the Wild:
Characterizing and Optimizing the Serverless Workload at a Large Cloud
Provider", USENIX ATC 2020 (see references.bib: ShahradAzureTrace2020 /
Shahrad2020ServerlessWild).

What is real vs. modeled
-------------------------
- Arrival PATTERN (per-minute invocation counts) for 8 real, anonymized
  functions, taken from a genuine 90-minute sample of day 1 (2019-07-15) of
  the trace -- real data, not synthesized.  The evaluation selects three
  20-minute windows from that sample by a deterministic rule: minimum mean
  load, maximum coefficient of variation subject to limited overlap with the
  other selections, and maximum mean load.
- Sub-minute arrival TIMESTAMPS are not published (the trace's native
  resolution is 1-minute buckets); this loader places each minute's
  arrivals uniformly at random within that minute, a standard, documented
  interpolation for working with this trace format (also used by, e.g.,
  Shahrad et al.'s own follow-on tooling).
- Execution-TIME distribution parameters (mean, and an IQR-based CV
  estimate) are fit from each function's own real percentile summary
  (function_durations_percentiles.anon.d01.csv), not invented. This
  two-parameter Gamma fit captures the bulk of the distribution but not
  extreme-outlier tails some real functions exhibit (documented per-function
  in the sample CSV -- e.g., one function's reported maximum execution time
  is orders of magnitude above its median).
- COLD-START time is NOT part of the public dataset (the duration file
  explicitly excludes cold-start time) and continues to use this project's
  existing synthetic cold-start model (Table II in the paper), scaled per
  function from its real execution-time mean at the same 2-4x ratio used
  throughout this paper, consistent with published cold-start magnitudes
  (Wang et al. 2018).

Regenerating or extending the sample
-------------------------------------
See scripts/fetch_azure_trace.py for the full, runnable extraction pipeline
(download -> select -> window -> write) used to produce the two bundled CSVs
this module reads from data/. Re-running it with different selection
parameters (more functions, a different day, a different window) will
reproduce a different sample from the same public archive.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .models import FunctionProfile, Invocation, Workload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INVOCATIONS_CSV = DATA_DIR / "azure_functions_2019_sample_invocations.csv"
DURATIONS_CSV = DATA_DIR / "azure_functions_2019_sample_durations.csv"

COLD_START_TO_EXEC_RATIO = 2.6  # mid-point of this paper's 2-4x range (Table II)
SOURCE_DAY = 1
SOURCE_SAMPLE_START_MINUTE = 800
REPRESENTATIVE_WINDOW_LENGTH = 20
MAX_WINDOW_OVERLAP_MINUTES = 5


@dataclass(frozen=True)
class TraceWindow:
    """A deterministic contiguous window in the bundled 90-minute sample."""

    label: str
    start_minute: int
    length_minutes: int
    invocation_count: int
    mean_rate_per_second: float
    min_rate_per_second: float
    max_rate_per_second: float
    coefficient_of_variation: float

    @property
    def scenario_name(self) -> str:
        return f"azure_trace_{self.label}"

    @property
    def absolute_start_minute(self) -> int:
        return SOURCE_SAMPLE_START_MINUTE + self.start_minute

    @property
    def absolute_end_minute(self) -> int:
        return self.absolute_start_minute + self.length_minutes


def _load_duration_profiles() -> Dict[str, Dict[str, float]]:
    profiles = {}
    with open(DURATIONS_CSV, newline="") as handle:
        for row in csv.DictReader(handle):
            fid = row["function_id"]
            average_ms = float(row["average_ms"])
            p25 = float(row["p25_ms"])
            p75 = float(row["p75_ms"])
            iqr = max(0.0, p75 - p25)
            # Robust CV estimate from the inter-quartile range (1.349 is the
            # IQR-to-std ratio for a normal distribution; real execution
            # times are right-skewed, so this under-states true tail
            # heaviness -- see module docstring).
            cv = iqr / (1.349 * max(average_ms, 1e-6)) if average_ms > 0 else 0.5
            cv = float(np.clip(cv, 0.2, 2.5))
            profiles[fid] = {"mean_ms": max(average_ms, 1.0), "cv": cv, "trigger": row["trigger"]}
    return profiles


def _load_invocation_windows() -> Dict[str, List[int]]:
    windows = {}
    with open(INVOCATIONS_CSV, newline="") as handle:
        reader = csv.DictReader(handle)
        minute_fields = [name for name in reader.fieldnames if name.startswith("min_")]
        for row in reader:
            counts = [int(row[name]) for name in minute_fields]
            windows[row["function_id"]] = counts
    return windows


def _window_overlap_minutes(first_start: int, second_start: int, length: int) -> int:
    return max(0, min(first_start + length, second_start + length) - max(first_start, second_start))


def representative_trace_windows() -> Dict[str, TraceWindow]:
    """Select low/moderate, bursty, and sustained-high windows from real data.

    Every possible contiguous 20-minute window in the bundled 90-minute sample
    is scored using aggregate invocation counts across the selected functions.
    ``low`` is the minimum-mean window and ``high`` the maximum-mean window.
    ``bursty`` is the remaining window with the largest coefficient of
    variation whose overlap with each of the other two is at most five minutes.
    Ties are broken by the earliest start minute.  No trace values are altered.
    """

    invocation_windows = _load_invocation_windows()
    minute_count = len(next(iter(invocation_windows.values())))
    aggregate_counts = [
        sum(counts[minute] for counts in invocation_windows.values())
        for minute in range(minute_count)
    ]
    length = REPRESENTATIVE_WINDOW_LENGTH
    candidates = []
    for start in range(0, minute_count - length + 1):
        values = aggregate_counts[start : start + length]
        mean_count = statistics.fmean(values)
        cv = statistics.pstdev(values) / mean_count if mean_count > 0.0 else 0.0
        candidates.append(
            {
                "start": start,
                "invocations": sum(values),
                "mean_count": mean_count,
                "min_count": min(values),
                "max_count": max(values),
                "cv": cv,
            }
        )

    low = min(candidates, key=lambda item: (item["mean_count"], item["start"]))
    high = max(candidates, key=lambda item: (item["mean_count"], -item["start"]))
    burst_candidates = [
        item
        for item in candidates
        if _window_overlap_minutes(item["start"], low["start"], length) <= MAX_WINDOW_OVERLAP_MINUTES
        and _window_overlap_minutes(item["start"], high["start"], length) <= MAX_WINDOW_OVERLAP_MINUTES
    ]
    if not burst_candidates:
        raise ValueError("No representative burst window satisfies the overlap constraint")
    bursty = max(burst_candidates, key=lambda item: (item["cv"], -item["start"]))

    def make(label: str, item: dict) -> TraceWindow:
        return TraceWindow(
            label=label,
            start_minute=int(item["start"]),
            length_minutes=length,
            invocation_count=int(item["invocations"]),
            mean_rate_per_second=float(item["mean_count"] / 60.0),
            min_rate_per_second=float(item["min_count"] / 60.0),
            max_rate_per_second=float(item["max_count"] / 60.0),
            coefficient_of_variation=float(item["cv"]),
        )

    return {
        "low": make("low", low),
        "bursty": make("bursty", bursty),
        "high": make("high", high),
    }


def azure_trace_window_manifest() -> List[dict]:
    """Machine-readable provenance and mapping for every evaluated window."""

    invocation_windows = _load_invocation_windows()
    selected_functions = len(invocation_windows)
    rows = []
    for window in representative_trace_windows().values():
        active_functions = sum(
            1
            for counts in invocation_windows.values()
            if sum(counts[window.start_minute : window.start_minute + window.length_minutes]) > 0
        )
        rows.append(
            {
                "scenario": window.scenario_name,
                "trace_source": "Microsoft Azure Functions 2019 public trace, day 1",
                "source_sample_interval": "day 1 minutes 800-890",
                "selection_method": (
                    "all contiguous 20-minute windows; minimum mean (low), maximum CV with <=5-minute "
                    "overlap (bursty), maximum mean (high); earliest-start tie break"
                ),
                "relative_start_minute": window.start_minute,
                "relative_end_minute_exclusive": window.start_minute + window.length_minutes,
                "absolute_start_minute": window.absolute_start_minute,
                "absolute_end_minute_exclusive": window.absolute_end_minute,
                "duration_minutes": window.length_minutes,
                "selected_functions": selected_functions,
                "active_functions": active_functions,
                "invocations": window.invocation_count,
                "mean_rate_per_second": window.mean_rate_per_second,
                "min_rate_per_second": window.min_rate_per_second,
                "max_rate_per_second": window.max_rate_per_second,
                "minute_count_cv": window.coefficient_of_variation,
                "preprocessing_downsampling": (
                    "none: every published per-minute invocation count is preserved; only deterministic window slicing"
                ),
                "simulator_mapping": (
                    "published minute counts -> seeded uniform within-minute timestamps; per-function Gamma execution "
                    "fit from published mean/IQR; synthetic cold-start duration at 2.6x mean execution; one request per invocation"
                ),
            }
        )
    return rows


def azure_trace_workload(seed: int, name: str = "azure_trace", window_label: str | None = None) -> Workload:
    """Build a Workload from the bundled real Azure Functions 2019 sample.

    ``window_label`` selects one of the representative 20-minute windows.
    Omitting it retains the full 90-minute sample for backward compatibility.
    This is a genuine trace replay, not a tunable synthetic workload.
    """

    duration_profiles = _load_duration_profiles()
    invocation_windows = _load_invocation_windows()
    if window_label is None and name.startswith("azure_trace_"):
        window_label = name.removeprefix("azure_trace_")
    if window_label is None:
        start_minute = 0
        minute_count = len(next(iter(invocation_windows.values())))
        window_description = "full bundled sample"
    else:
        windows = representative_trace_windows()
        if window_label not in windows:
            raise ValueError(f"Unknown Azure trace window: {window_label}")
        selected = windows[window_label]
        start_minute = selected.start_minute
        minute_count = selected.length_minutes
        window_description = (
            f"representative {window_label} window, day {SOURCE_DAY}, "
            f"minutes {selected.absolute_start_minute}-{selected.absolute_end_minute}"
        )
    total_duration = float(minute_count * 60)

    rng = np.random.default_rng(seed)
    function_profiles: Dict[str, FunctionProfile] = {}
    for fid, prof in duration_profiles.items():
        mean_exec_s = prof["mean_ms"] / 1000.0
        function_profiles[fid] = FunctionProfile(
            function_id=fid,
            mean_execution_time=mean_exec_s,
            mean_cold_start_time=mean_exec_s * COLD_START_TO_EXEC_RATIO,
            execution_cv=prof["cv"],
            cold_start_cv=min(prof["cv"] * 0.9, 2.0),
            tenant_id=f"azure-{prof['trigger']}",
            memory_mb=256,
        )

    invocations: List[Invocation] = []
    invocation_id = 0
    for fid, all_counts in invocation_windows.items():
        profile = function_profiles[fid]
        counts = all_counts[start_minute : start_minute + minute_count]
        for minute_index, count in enumerate(counts):
            if count <= 0:
                continue
            minute_start = minute_index * 60.0
            # Real data gives only the per-minute count; within-minute
            # placement is uniform-random (see module docstring).
            offsets = np.sort(rng.uniform(0.0, 60.0, size=count))
            for offset in offsets:
                from .utils import gamma_sample

                invocations.append(
                    Invocation(
                        invocation_id=invocation_id,
                        arrival_time=float(minute_start + offset),
                        function_id=fid,
                        execution_time=gamma_sample(rng, profile.mean_execution_time, profile.execution_cv),
                        cold_start_time=gamma_sample(rng, profile.mean_cold_start_time, profile.cold_start_cv),
                        tenant_id=profile.tenant_id,
                        workload_class="azure-trace",
                    )
                )
                invocation_id += 1

    invocations.sort(key=lambda item: (item.arrival_time, item.invocation_id))
    invocations = [
        Invocation(
            invocation_id=index,
            arrival_time=inv.arrival_time,
            function_id=inv.function_id,
            execution_time=inv.execution_time,
            cold_start_time=inv.cold_start_time,
            tenant_id=inv.tenant_id,
            workload_class=inv.workload_class,
            sla_threshold=inv.sla_threshold,
        )
        for index, inv in enumerate(invocations)
    ]

    return Workload(
        name=name,
        invocations=invocations,
        function_profiles=function_profiles,
        duration=total_duration,
        description=(
            f"Real Azure Functions 2019 trace replay: {len(function_profiles)} functions "
            f"(HTTP/queue/event/orchestration/storage triggers), {minute_count}-minute {window_description}, "
            f"{len(invocations)} invocations. No invocation-count downsampling. "
            f"Cold-start time is modeled (not in the source dataset); everything else "
            f"is derived from the real per-function invocation counts and duration percentiles."
        ),
    )
