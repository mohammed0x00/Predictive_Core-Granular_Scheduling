# Response to Review

This document maps each of the professor's seven original review comments
(Group 01, PCG-S: Predictive Core-Granular Scheduling for Bursty Serverless
Workloads) to what was implemented, the experiments that produced the
evidence, and where each is discussed in the paper. A second round of
internal review (tracked separately) further strengthened several of these
responses; those changes are folded into the same sections below rather than
kept as a separate list, since they answer the same seven original comments
more completely.

---

## Comment 1 — Add comparisons with related predictive-scheduling work

> "In addition to the standard baseline (RR, LL, RA, SWP) comparisons, it
> is required to add comparisons (using the same custom simulator) with one
> or two related works (with predictive scheduling) as mentioned in Table 1."

**Implemented:** Two schedulers inspired by related work in Table I,
implemented in the same simulator and included in the main comparison
battery:
- **HHP** (`src/schedulers.py::HistoricalHintScheduler`) — a history-hint,
  node-granular pre-warmer in the spirit of Bermbach, Karakaya and
  Buchholz (SAC 2020).
- **MPC** (`src/schedulers.py::ModelPredictiveScheduler`) — a damped-trend
  receding-horizon controller in the spirit of Nguyen, Bhuyan and Elmroth
  (MASCOTS 2025).

Both are documented with an explicit statement of what is real vs.
simplified, their parameters, and how they differ from PCG-S (paper
Section IV-B; see also "What is simplified" note below).

**Evidence:** Main comparison battery (`results/aggregated_results.csv`,
7 schedulers x 10 scenarios, N=40-170), reported in paper Table VI and
discussed in Section VII-F ("Related-Work Baseline Comparison"),
Figs. 6-7 (`plots/predictive_baselines_*.png`).

**What is simplified, stated explicitly (paper Section IV-B):** neither HHP
nor MPC is a reproduction of the original authors' code; each captures the
cited work's *design principle* (flat historical-hint sizing; receding-
horizon trend forecasting) using this paper's own simulator primitives.
MPC's damped-trend smoothing is this paper's own addition (a standard
technique, not attributed to the source paper) — added after an undamped
version showed a genuine forecasting pathology under repeated bursts
(documented, not hidden, in Section IV-B).

---

## Comment 2 — Validation beyond the custom simulator

> "All findings are just based on a custom simulator. It is better to add
> [a prototype implementation / trace-driven validation / Knative-OpenFaaS
> deployment / comparison against a real serverless runtime]."

**Implemented, two complementary validations, both genuine and both
explicitly scoped:**

1. **Real-process prototype** (`experiments/prototype_validation.py`) — a
   Python multiprocessing/threading harness that replays the *exact* full
   `sudden_burst` trace (2,440 invocations, identical arrival times and
   invocation IDs to what the simulator consumes for the same seed) against
   real OS processes, with real-time pacing and bounded concurrency. This is
   explicitly **not** Knative/OpenFaaS or a real serverless deployment — the
   paper states this in Section VI-D and again in Section VII-G.
2. **Real trace-driven validation** (`src/azure_trace.py`,
   `scripts/fetch_azure_trace.py`) — genuine data from Microsoft's public
   Azure Functions 2019 trace (Shahrad et al., USENIX ATC 2020), downloaded
   from the project's own GitHub Releases mirror after confirming the
   dataset's documented Blob Storage URL is unreachable from this sandbox.
   8 real, anonymized functions across 5 trigger types, a genuine 90-minute
   window, real per-function execution-time percentiles. Documented fully
   in Section VI-E, including exactly what is real data vs. modeled (cold
   start is not in the public dataset and continues to use this paper's
   synthetic model).

**Evidence:** `results/prototype_validation_results.csv`,
`plots/prototype_validation.png` (Table XII, Fig. 8); `data/azure_functions_2019_sample_*.csv`,
`results/azure_trace_*.csv`, `plots/azure_trace_*.png` (Section VII-H).

**Explicitly not claimed:** a Knative/OpenFaaS deployment. This remains
future work (paper Section VIII-C), now better motivated by both
validations above.

---

## Comment 3 — Simulator assumptions are optimistic

> "instantaneous warm pool resizing, perfect telemetry, simplified
> cold-start modeling, no network contention, no container image
> variability, no memory pressure, and no scheduler overhead scaling."

**Implemented:** All six extensions, each an independently toggleable
`SimulationConfig` field defaulting to on
(`src/config.py`, `src/schedulers.py`, `src/simulator.py`):
provisioning delay, telemetry noise, image-pull caching, network
contention, memory pressure, scheduler-overhead scaling.

**Evidence, two experiments:**
1. **Aggregate idealized-vs-realistic** (`results/realism_*.csv`,
   `plots/realism_impact.png`) — every extension on vs. off together
   (Section VII-D).
2. **Per-extension decomposition** (`results/realism_decomposition_*.csv`,
   `plots/realism_decomposition.png`) — each of the six extensions added
   *individually* against an idealized baseline, plus all six together, on
   3 scenarios x 2 schedulers (Section VII-E). This isolates each
   mechanism's own contribution and reveals that the paper's central
   multi-tenant finding is an *interaction effect* among extensions, not
   attributable to any single one — a more precise finding than the
   aggregate comparison alone could show.

---

## Comment 4 — Insufficient repetitions (target SD < 0.5)

> "The reported mean over only 5 repetitions... You may need to do more
> runs to reduce the standard deviation to less than 0.5."

**Implemented:** Repetitions increased 5 -> 40 for the main and ablation
batteries, topped up further (to N=100-200) on the small number of cells
whose P99 latency's standard error of the mean (SEM) still exceeded 0.5s
at N=40. The paper (Section VI-B, "Statistical Methodology") explains
explicitly why *population standard deviation* does not shrink with more
repetitions (it is a property of the workload's genuine run-to-run
variability) while *SEM* does, and why SEM — not raw SD — is the
statistically appropriate quantity to drive below 0.5s. Every reported
aggregate now includes mean, SD, SEM, and a 95% CI half-width
(`src/metrics.py::aggregate_metrics`, columns `*_mean`, `*_std`, `*_sem`,
`*_ci95`).

**Identical seeds across schedulers:** confirmed and stated explicitly —
`run_all_experiments.py::_seed_for` keys the per-repetition seed only on
`(scenario, run_id)`, not on scheduler name, so every scheduler in a given
repetition sees the identical arrival trace and execution-time draws
(common random numbers), which is what makes the paired per-scenario
comparisons in every results table meaningful.

**Evidence:** max SEM across all 70 main-battery cells is 0.47s; across all
50 ablation cells, 0.48s (both below the 0.5s target; verified
programmatically in `results/aggregated_results.csv` /
`ablation_aggregated_results.csv`, see the `*_sem` columns).

---

## Comment 5 — Justify configuration parameters

> "Need to justify the key configuration parameters... with some
> experiments with different combinations of the parameters."

**Implemented, two complementary sweeps:**
1. **1D one-at-a-time** (`results/pcgs_sensitivity_results.csv`,
   `plots/pcgs_sensitivity.png`) — 6 parameters x 5 values x 2 scenarios
   (Section VI-C, Section VII-I).
2. **2D grids** (`results/pcgs_2d_sensitivity_results.csv`,
   `plots/sensitivity_2d_*.png`) — `alpha x kappa` (multi-tenant
   contention) and `cold_start_target x control_interval` (sudden burst),
   full 5x5 grids, rendered as heatmaps with the paper's chosen default
   marked, so robustness (or lack of it) around the default is visible
   directly rather than only along single-parameter slices (Section VII-J).
   The `alpha x kappa` heatmap in particular shows the default sits in a
   broad, robust low-latency region, while low alpha combined with
   moderate kappa is a fragile combination the 1D sweep alone would not
   have shown.

---

## Comment 6 — Literature review missing recent work

> "...latest journal articles on Knative autoscaling, Kubernetes
> autoscalers, RL-based FaaS scheduling, adaptive queueing control, and
> trace-driven serverless optimization."

**Implemented:** Five verified 2024-2026 citations added, one per named
area (paper Section II-F, `references.bib`):
- Knative autoscaling: Tran & Kim, *Future Generation Computer Systems* 152, 2024.
- Kubernetes/decentralized autoscaling: Straesser et al., *Performance Evaluation* 167, 2025.
- RL-based FaaS scheduling: Zhou, Zheng, Pan & Liu, *J. Network and Computer Applications* 243, 2026.
- Adaptive queueing control: Wang et al., *IEEE TPDS* 36(4), 2025.
- Trace-driven serverless optimization: Huang et al. (LACE), *J. King Saud University — CIS* 38(3), 2026.

**Verification (Comment 8 of the follow-up review; folded in here since it
answers the same underlying concern):** every one of the above, plus the
two related-work-inspired baselines' source papers and the Azure trace
citation, was independently re-verified via live search against at least
one bibliographic database (ACM DL, ScienceDirect, dblp, or the
publisher) immediately before this submission. Two errors were found and
corrected in that process: the RL-based FaaS scheduling citation had
incorrect author given names (fixed to the verified Zhou, Zheng, Pan, Liu);
the LACE citation's given names could not be independently verified beyond
initials, so the bibliography entry now cites it by initials only rather
than presenting unverified full names as fact. A pre-existing citation
inherited from the original submission (Bermbach et al.) was also found
during the first review round to have a garbled title/venue and was
corrected then. No citation in the current bibliography is fabricated;
where verification was incomplete, the entry says so rather than guessing.

---

## Comment 7 — No component contribution analysis

> "...there is no analysis of which component contributes most. ... PCG-S
> without EWMA / without quantile provisioning / without safety margin /
> queue-only dispatch."

**Implemented:** All four requested ablations, each a genuine
single-component variant sharing PCG-S's exact implementation with exactly
one mechanism flipped off (`src/schedulers.py::PCGSWithoutEWMA`,
`PCGSWithoutQuantile`, `PCGSWithoutSafetyMargin`, `PCGSQueueOnlyDispatch`;
design and rationale in Section IV-C).

**Evidence:** Ablation battery (`results/ablation_*.csv`, N=40-200,
10 scenarios), reported across **four** metrics — P99 latency, cold-start
ratio, idle cost, and SLA violation rate — not P99 alone
(`plots/ablation_comparison.png`, Section VII-B).

**Which components contribute most, and under what workloads (Section
VII-B):** core-granular dispatch matters most under *light, uncontended*
load — removing it (queue-only dispatch) degrades `light_load` P99 by
62.9% with every other mechanism unchanged. The safety margin matters most
under *multi-tenant memory contention* — removing it does not just shift
the mean, it roughly triples the run-to-run standard deviation there,
because the margin is what prevents transient under-provisioning from
tripping a memory-contention cascade (Section VII-D). EWMA smoothing and
quantile provisioning show smaller, more scenario-dependent effects; under
memory contention specifically, *removing* EWMA smoothing or dispatch
sophistication can even outperform full PCG-S, because less aggressive
provisioning competes less intensely for the shared memory budget — a
genuine, if initially counterintuitive, finding, discussed with that
caveat in the paper rather than smoothed over.

---

## Honesty notes (apply across all seven items)

- No result in this paper was fabricated. Where an experiment could not be
  run to full statistical power in this environment's time budget (the
  Azure-trace battery, N=5, and the prototype validation, a single paced
  run per policy), the paper states the achieved N and SEM rather than
  presenting it as equivalent to the main battery's N=40+.
- Two genuine bugs were found and fixed during this work (an MPC
  forecasting pathology; a memory-pressure accounting bug that could
  starve co-located functions) rather than left in or silently patched
  without mention — both are described in the paper at the point where
  they matter (Sections IV-B and VI-C respectively).
- One claim in the original submission (that PCG-S's latency improves
  across successive flash-crowd waves as it "learns" the pattern) did not
  hold up against corrected, fully-tabulated data and was retracted and
  replaced with the actual observed behavior (Section VII-C).
