# PCGS Serverless Scheduling Simulator

A discrete-event serverless computing simulator for evaluating CPU-core-aware scheduling strategies, warm container management, cold-start mitigation, and multi-tenant workload behavior.

This simulator was developed to evaluate the **Predictive CPU-core Guided Scheduling (PCGS)** strategy against multiple baseline schedulers under realistic serverless workloads and burst scenarios.

---

## Features

- Discrete-event simulation engine
- CPU-core-aware invocation scheduling
- Cold-start and warm-container modeling
- Multi-node and multi-core infrastructure simulation
- Configurable workload generation
- Multiple scheduling algorithms
- Experiment automation and reproducibility
- Metrics aggregation and CSV export
- Interactive GUI dashboard
- Automated testing suite

---

## Repository Structure

```text
.
├── data/
│   ├── azure_functions_2019_sample_invocations.csv   # real trace sample (bundled)
│   └── azure_functions_2019_sample_durations.csv     # real trace sample (bundled)
│
├── scripts/
│   └── fetch_azure_trace.py     # reproduces data/*.csv from the full public dataset
│
├── experiments/
│   ├── experiment_config.yaml   # reference/documentation of CLI defaults
│   ├── run_all_experiments.py   # main/ablation/realism/sensitivity/2D-sweep orchestration
│   ├── generate_plots.py        # every figure in the paper; see its module docstring
│   │                             # for the full figure -> input CSV -> output PNG manifest
│   └── prototype_validation.py  # real-process trace-driven validation
│
├── gui/
│   ├── app.py
│   └── static/
│
├── src/
│   ├── config.py         # SimulationConfig / SchedulerConfig, incl. 6 realism knobs
│   ├── metrics.py         # per-run + aggregated (mean/SD/SEM/95% CI) metrics
│   ├── models.py
│   ├── schedulers.py      # RR/LL/RA/SWP/HHP/MPC/PCG-S + 4 PCG-S ablations
│   ├── simulator.py
│   ├── azure_trace.py     # loads data/*.csv into a Workload (real trace replay)
│   ├── utils.py
│   └── workloads.py       # 10 synthetic scenarios + azure_trace
│
├── tests/
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_schedulers.py
│   ├── test_workloads.py
│   ├── test_azure_trace.py
│   └── test_prototype_and_sweeps.py
│
├── results/    # CSVs (generated; see "Reproducing everything" below)
├── plots/      # PNGs (generated; see generate_plots.py's manifest)
├── REVIEW_RESPONSE.md   # maps each review comment to code/experiments/paper sections
└── README.md
```

---

## Scheduling Algorithms

The simulator currently supports the following scheduling strategies:

| Scheduler | Description |
|---|---|
| `round_robin` | Sequential core assignment across available cores |
| `least_loaded` | Assigns invocations to the least loaded core |
| `reactive_autoscaling` | Dynamically adjusts warm containers based on observed utilization |
| `static_warm_pool` | Maintains a fixed warm-container pool |
| `hint_prewarming` | History-hint pre-warmer (flat trailing-window rate, node-level), in the spirit of Bermbach et al. -- see paper Sec. IV-B for exactly what is real vs. simplified |
| `mpc_scheduler` | Damped-trend receding-horizon controller, in the spirit of Nguyen et al.'s MPC scheduler -- see paper Sec. IV-B |
| `pcg_s` | Predictive Core-Granular Scheduling strategy (this paper's contribution) |

Four additional single-component ablations of `pcg_s` are also available for the component-contribution study: `pcgs_no_ewma`, `pcgs_no_quantile`, `pcgs_no_safety_margin`, `pcgs_queue_only` (see `src/schedulers.py::ablation_scheduler_names()`).

---

## Simulator Architecture

The simulator models:

- Worker nodes
- CPU cores
- Function invocations
- Warm containers
- Cold starts
- Queueing delays
- Invocation latency
- Autoscaling decisions

### Core Simulation Workflow

1. Generate workload traces
2. Initialize worker nodes and CPU cores
3. Process invocation arrivals chronologically
4. Execute scheduler decision logic
5. Apply cold-start penalties when required
6. Record metrics and execution traces
7. Export experiment results

---

## PCGS Scheduling Strategy

The PCGS scheduler combines:

- Predictive workload estimation
- CPU-core-aware placement
- Warm-container optimization
- Cold-start reduction
- Utilization balancing

The scheduler attempts to minimize:

- P99 latency
- Cold-start ratio
- Queueing delay
- Idle warm-container cost

while maximizing:

- Resource utilization
- Throughput stability
- SLA compliance

---

## Installation

### Requirements

- Python 3.10+
- pip

### Clone Repository

```bash
git clone https://github.com/your-username/pcgs-serverless-simulator.git
cd pcgs-serverless-simulator
```

### Install Dependencies

```bash
pip install numpy pandas matplotlib pyyaml pytest
```

(`pandas` and `pyyaml` are not required by the core simulator/experiment
code but are commonly useful for inspecting the CSV/YAML outputs; the
hard requirements are `numpy` and `matplotlib`.)

---

## Reproducing everything: exact commands

All commands below assume you are in the repository root. Every experiment
script writes to `results/`, and `generate_plots.py` reads only from
`results/` and writes only to `plots/` -- so figures can always be
regenerated from the CSVs without re-running any simulation.

### 1. Run tests

```bash
python -m pytest tests/ -q
```

### 2. Main comparison (7 schedulers x 10 scenarios)

```bash
python experiments/run_all_experiments.py --skip-ablation --skip-realism \
    --skip-realism-decomp --skip-sensitivity --skip-2d-sweeps --skip-plots
```
Writes `results/raw_results.csv` and `results/aggregated_results.csv`
(includes the two predictive baselines HHP and MPC alongside RR/LL/RA/SWP/PCG-S --
there is no separate "predictive baselines" command; they are part of the
main battery by design, see paper Sec. IV-B).

### 3. Ablation study (PCG-S + 4 single-component ablations)

```bash
python experiments/run_all_experiments.py --skip-main --skip-realism \
    --skip-realism-decomp --skip-sensitivity --skip-2d-sweeps --skip-plots
```
Writes `results/ablation_raw_results.csv` / `ablation_aggregated_results.csv`.

### 4. Realism-impact battery (idealized vs. realistic, all-vs-all)

```bash
python experiments/run_all_experiments.py --skip-main --skip-ablation \
    --skip-realism-decomp --skip-sensitivity --skip-2d-sweeps --skip-plots
```
Writes `results/realism_raw_results.csv` / `realism_aggregated_results.csv`.

### 5. Realism decomposition (each of the 6 extensions individually + all)

```bash
python experiments/run_all_experiments.py --skip-main --skip-ablation \
    --skip-realism --skip-sensitivity --skip-2d-sweeps --skip-plots
```
Writes `results/realism_decomposition_raw_results.csv` /
`realism_decomposition_aggregated_results.csv`.

### 6. Parameter sensitivity: 1D sweep + 2D heatmaps

```bash
python experiments/run_all_experiments.py --skip-main --skip-ablation \
    --skip-realism --skip-realism-decomp --skip-plots
```
Writes `results/pcgs_sensitivity_results.csv` (1D, 6 parameters x 5 values)
and `results/pcgs_2d_sensitivity_results.csv` (2D grids: `alpha x kappa`,
`cold_start_target x control_interval`).

### 7. Real-process prototype validation (Comment 2 / Comment 1 of the follow-up review)

```bash
python experiments/prototype_validation.py
```
Takes about 2 minutes wall-clock (it replays the full 2,440-invocation
`sudden_burst` trace paced to real inter-arrival gaps, once per policy).
Writes `results/prototype_spawn_overhead.csv` and
`results/prototype_validation_results.csv`. See the module docstring for
exactly what this does and does not validate (it is **not** Knative,
OpenFaaS, or a real serverless deployment).

### 8. Real trace-driven validation (Azure Functions 2019)

The bundled sample in `data/` is already real, downloaded, verified data --
you do not need network access to use it. To reproduce it from scratch
(or extend it: more functions, a different day/window):

```bash
python scripts/fetch_azure_trace.py           # re-derives data/*.csv from the public archive
```

To run the scheduler comparison against it (~4 minutes wall-clock per
repetition; the script below runs 1):

```bash
python experiments/run_all_experiments.py --skip-main --skip-ablation \
    --skip-realism --skip-realism-decomp --skip-sensitivity --skip-2d-sweeps \
    --skip-plots --run-azure-trace --azure-trace-repetitions 1
```
Writes `results/azure_trace_raw_results.csv` /
`azure_trace_aggregated_results.csv`. The paper's reported N=5 result can be
reproduced by running the command above 5 times with `--base-seed` left at
its default (each run advances the seed automatically) or by increasing
`--azure-trace-repetitions` in one call if your environment allows longer
single invocations.

### 9. Regenerate every figure in the paper

```bash
python experiments/generate_plots.py
```
Reads whichever of the CSVs above are present in `results/` and writes the
matching PNGs to `plots/`. See the manifest at the top of
`experiments/generate_plots.py` for the exact figure -> input CSV -> output
file mapping for every figure used in the paper -- there is no figure in the
paper without a corresponding entry there.

### Everything at once (long-running)

```bash
python experiments/run_all_experiments.py            # main + ablation + realism +
                                                       # realism-decomp + sensitivity + 2D + plots
python experiments/prototype_validation.py            # + real-process prototype
python experiments/run_all_experiments.py --skip-main --skip-ablation --skip-realism \
    --skip-realism-decomp --skip-sensitivity --skip-2d-sweeps --run-azure-trace \
    --azure-trace-repetitions 5                        # + real-trace battery (slow: ~20 min)
python experiments/generate_plots.py                   # regenerate all figures from final CSVs
```

Run `python experiments/run_all_experiments.py --help` for the full flag
list (repetition counts, `--quick` for a fast low-repetition iteration
pass, `--scenarios` to restrict to a subset, etc).

---

## GUI Dashboard

Launch the interactive GUI:

```bash
python gui/app.py
```

The GUI allows you to:

- Configure simulation parameters
- Select workloads and schedulers
- Execute simulations interactively
- Visualize performance metrics
- Export results

---

## Simulation Configuration Reference

`experiments/experiment_config.yaml` documents (it is not directly loaded;
`run_all_experiments.py` is driven by CLI flags -- see `--help`) the default
values every experiment above resolves to:

```yaml
repetitions: 40
base_seed: 252

simulation:
  num_nodes: 4
  cores_per_node: 4
  duration: 120.0
```

`SimulationConfig` (`src/config.py`) also exposes six realism knobs --
`warm_pool_provision_delay`, `telemetry_noise_std`, `image_pull_penalty_s`,
`network_base_latency_s` / `network_contention_coeff_s`,
`memory_pressure_enabled`, and `per_core_eval_overhead_s` /
`per_function_state_overhead_s` -- all on by default. Use
`idealized_simulation_config()` to construct a config with every extension
disabled (the original optimistic model), used for the idealized-vs-realistic
comparison and the realism decomposition.

### Available Scenarios

| Scenario | Description |
|---|---|
| `light_load` | Low invocation arrival rate |
| `moderate_load` | Moderate balanced workload |
| `high_load` | Sustained high arrival rate |
| `sudden_burst` | Sharp temporary workload spikes |
| `sustained_burst` | Long burst intervals |
| `diurnal_spike` | Time-varying workload behavior |
| `multi_tenant_contention` | Multi-tenant interference scenario |
| `core_constrained` | Limited CPU-core environment (runs on a 2-node x 3-core cluster) |
| `flash_crowd` | Three short, extreme-amplitude bursts ($10\times$ baseline) |
| `mixed_sla` | Latency-critical (0.5s SLA) + batch-tolerant (5.0s SLA) traffic classes |
| `azure_trace` | Real Microsoft Azure Functions 2019 trace replay (8 real functions, 90-min window; runs on a 7-node x 5-core cluster with a larger per-node memory budget -- see paper Sec. VI-E for why) |

---

## What is synthetic vs. real vs. a real deployment

This project produces four categorically different kinds of evidence, and
the paper is careful to label every result with which one it is:

1. **Synthetic discrete-event simulation** (10 scenarios in the table
   above except `azure_trace`) -- arrival processes and service-time
   distributions are generated from parametric models (Poisson /
   inhomogeneous-Poisson arrivals, Gamma execution/cold-start times); this
   is the primary evaluation vehicle for statistical power (N=40-200).
2. **Trace-driven simulation** (`azure_trace` scenario) -- the same
   discrete-event simulator, but arrival timing and execution-time
   distributions are taken from real, published Azure Functions 2019 data
   rather than a parametric model; cold-start time still uses this paper's
   synthetic model (the public dataset does not include it).
3. **Multiprocessing prototype** (`experiments/prototype_validation.py`) --
   real OS processes, real wall-clock measurements, on this project's own
   sandbox hardware. Validates the *direction* of the warm/cold effect on
   physical timings; explicitly not a container runtime.
4. **Actual serverless deployment** (e.g., Knative, OpenFaaS, AWS Lambda) --
   **not performed in this project.** Every claim in the paper about "real"
   evidence refers to (2) or (3) above, never to (4); Section VIII-A
   (Limitations) states this explicitly.

---

## Metrics Collected

The simulator collects detailed execution statistics including:

| Metric | Description |
|---|---|
| Latency | End-to-end invocation latency |
| P99 Latency | 99th percentile latency |
| Waiting Time | Queueing delay before execution |
| Cold Start Ratio | Percentage of cold starts |
| Scheduler Overhead | Scheduling decision overhead |
| Resource Utilization | CPU utilization across cores |
| Idle Warm Cost | Cost of maintaining idle warm containers |
| Throughput | Completed invocations over time |

---

## Output Files

Simulation outputs are exported to CSV files and traces including:

- Invocation-level metrics
- Aggregated metrics
- Warm pool traces
- Arrival-rate traces
- Scheduler comparison summaries

Example output directories:

```text
results/
├── aggregated_metrics.csv
├── invocation_metrics.csv
├── warm_pool_trace.csv
└── arrival_rate_trace.csv
```

---

## Testing

Run the unit tests using:

```bash
pytest tests/
```

The testing suite validates:

- Scheduler correctness
- Metric calculations
- Workload generation
- Simulation consistency

---

## Example Research Use Cases

This simulator can be used for:

- Serverless scheduling research
- Cold-start optimization studies
- Autoscaling policy evaluation
- Multi-tenant interference analysis
- Resource utilization studies
- Edge-cloud scheduling experiments
- Performance benchmarking

---

## Reproducibility

The simulator supports reproducible experiments through:

- Fixed random seeds
- YAML-based configuration
- Deterministic workload generation
- Automated batch execution

---

## Future Improvements

Potential extensions include:

- GPU-aware scheduling
- Energy-aware scheduling policies
- Kubernetes/Knative or OpenFaaS deployment (see README "What is synthetic vs. real vs. a real deployment" -- not yet performed in this project)
- Cross-function memory-aware warm-pool coordination (motivated directly by the multi-tenant finding in paper Sec. VII-D/VII-H)
- Distributed execution
- Heterogeneous node modeling
- Reinforcement-learning-based scheduling
- Live visualization dashboards

---

## Citation

If you use this simulator in your research, please cite:

```bibtex
@software{pcgs_simulator,
  title={PCGS Serverless Scheduling Simulator},
  author={Moneer Al-Bokaiti, Mohammed Mansour},
  year={2026}
}
```

---

## License

This project is intended for academic and research purposes.

Add your preferred open-source license here:

- MIT License
- Apache 2.0
- GPL v3

---

## Author

**Moneer Al-Bokaiti**  
PhD Student — Computer Engineering  
King Fahd University of Petroleum and Minerals (KFUPM)

**Mohammed Mansour**  
PhD Student — Computer Engineering  
King Fahd University of Petroleum and Minerals (KFUPM)

---

## Acknowledgments

This project was inspired by modern serverless scheduling challenges including:

- Cold-start mitigation
- Function placement optimization
- Predictive autoscaling
- Resource-aware scheduling
- Multi-tenant serverless orchestration

