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
├── experiments/
│   ├── experiment_config.yaml
│   └── run_all_experiments.py
│
├── gui/
│   ├── app.py
│   └── static/
│
├── src/
│   ├── config.py
│   ├── metrics.py
│   ├── models.py
│   ├── schedulers.py
│   ├── simulator.py
│   ├── utils.py
│   └── workloads.py
│
├── tests/
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_schedulers.py
│   └── test_workloads.py
│
└── results/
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
| `pcg_s` | Predictive CPU-core Guided Scheduling strategy |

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
pip install -r requirements.txt
```

If a `requirements.txt` file is not yet available, install the common dependencies manually:

```bash
pip install numpy pandas matplotlib pyyaml pytest
```

---

## Running the Simulator

### Execute Full Experiment Suite

```bash
python experiments/run_all_experiments.py
```

This runs all configured scenarios and schedulers defined in:

```text
experiments/experiment_config.yaml
```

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

## Experiment Configuration

The simulator uses YAML-based experiment configuration.

Example:

```yaml
repetitions: 5
base_seed: 252

simulation:
  num_nodes: 4
  cores_per_node: 4
  duration: 120.0
```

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
| `core_constrained` | Limited CPU-core environment |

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
- Kubernetes integration
- Real trace replay support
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

