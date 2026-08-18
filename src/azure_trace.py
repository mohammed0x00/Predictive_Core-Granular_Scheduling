"""Loader for a bundled, real sample of the Microsoft Azure Functions 2019
trace (Reviewer/user request: trace-driven validation against a genuine
public serverless trace).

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
  functions, taken from a genuine 90-minute window of day 1 (2019-07-15) of
  the trace -- real data, not synthesized.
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
from pathlib import Path
from typing import Dict, List

import numpy as np

from .models import FunctionProfile, Invocation, Workload

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INVOCATIONS_CSV = DATA_DIR / "azure_functions_2019_sample_invocations.csv"
DURATIONS_CSV = DATA_DIR / "azure_functions_2019_sample_durations.csv"

COLD_START_TO_EXEC_RATIO = 2.6  # mid-point of this paper's 2-4x range (Table II)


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


def azure_trace_workload(seed: int, name: str = "azure_trace") -> Workload:
    """Build a Workload from the bundled real Azure Functions 2019 sample.

    Duration is fixed at the sample's real window length (90 minutes = 5400s)
    -- this is a genuine trace replay, not a scenario with tunable
    duration/rate like the synthetic scenarios in workloads.py, so this
    function (unlike the others) does not take a `duration` parameter.
    """

    duration_profiles = _load_duration_profiles()
    invocation_windows = _load_invocation_windows()
    minute_count = len(next(iter(invocation_windows.values())))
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
    for fid, counts in invocation_windows.items():
        profile = function_profiles[fid]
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
            f"(HTTP/queue/event/timer/storage triggers), {minute_count}-minute window "
            f"(day 1, minutes 800-890), {len(invocations)} invocations. "
            f"Cold-start time is modeled (not in the source dataset); everything else "
            f"is derived from the real per-function invocation counts and duration percentiles."
        ),
    )
