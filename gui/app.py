from __future__ import annotations

import errno
import json
import mimetypes
import os
import re
import sys
import threading
import time
import webbrowser
from dataclasses import asdict, fields, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

IS_FROZEN = bool(getattr(sys, "frozen", False))
SOURCE_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", SOURCE_ROOT)).resolve()
ROOT = BUNDLE_ROOT if IS_FROZEN else SOURCE_ROOT
STATIC_DIR = ROOT / "gui" / "static"


def _user_data_root() -> Path:
    override = os.environ.get("PCGS_SIMULATOR_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return Path(base).expanduser() / "PCGS-Simulator" if base else Path.home() / "AppData" / "Local" / "PCGS-Simulator"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PCGS-Simulator"
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base).expanduser() if base else Path.home() / ".local" / "share") / "pcgs-simulator"


def _default_runs_dir() -> Path:
    override = os.environ.get("PCGS_SIMULATOR_RUNS_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if IS_FROZEN:
        return _user_data_root() / "results" / "gui_runs"
    return SOURCE_ROOT / "results" / "gui_runs"


RUNS_DIR = _default_runs_dir()

if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from src.config import SchedulerConfig, SimulationConfig
from src.metrics import (
    aggregate_metrics,
    compute_metrics,
    export_aggregated_rows,
    export_arrival_rate_trace,
    export_metric_rows,
    export_warm_pool_trace,
)
from src.schedulers import create_scheduler, default_scheduler_names
from src.simulator import ServerlessSimulator
from src.utils import ensure_dir, stable_hash_int, write_csv
from src.workloads import build_named_workload


SCENARIOS = [
    "light_load",
    "moderate_load",
    "high_load",
    "sudden_burst",
    "sustained_burst",
    "diurnal_spike",
    "multi_tenant_contention",
    "core_constrained",
    "flash_crowd",
    "mixed_sla",
]


def _dataclass_defaults(cls: type) -> dict[str, Any]:
    return {field.name: getattr(cls(), field.name) for field in fields(cls)}


def _clean_number(value: Any, fallback: int | float, cast: type) -> Any:
    try:
        return cast(value)
    except (TypeError, ValueError):
        return fallback


def _bounded_number(
    value: Any,
    fallback: int | float,
    cast: type,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
) -> Any:
    number = _clean_number(value, fallback, cast)
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return cast(number)


def _safe_slug(text: str) -> str:
    text = text.strip().lower() or "gui-run"
    return re.sub(r"[^a-z0-9_-]+", "-", text).strip("-")[:48] or "gui-run"


def _safe_child_path(base: Path, relative: str) -> Path | None:
    base_path = base.resolve()
    candidate = (base_path / relative).resolve()
    if candidate == base_path or not candidate.is_relative_to(base_path):
        return None
    return candidate


def scenario_simulation_config(base: SimulationConfig, scenario: str) -> SimulationConfig:
    if scenario == "core_constrained":
        return replace(base, num_nodes=2, cores_per_node=3)
    return base


def write_workload_rate_trace(path: Path, scenario: str, trace: list[tuple[float, float]]) -> None:
    rows = [{"scenario": scenario, "time": sample_time, "arrival_rate": rate} for sample_time, rate in trace]
    write_csv(path, rows, ["scenario", "time", "arrival_rate"])


def build_simulation_config(payload: dict[str, Any], seed: int) -> SimulationConfig:
    defaults = SimulationConfig()
    raw = payload.get("simulation", {})
    return SimulationConfig(
        num_nodes=_bounded_number(raw.get("num_nodes"), defaults.num_nodes, int, 1, 512),
        cores_per_node=_bounded_number(raw.get("cores_per_node"), defaults.cores_per_node, int, 1, 512),
        duration=_bounded_number(raw.get("duration"), defaults.duration, float, 1.0, 86_400.0),
        idle_cost_per_container_second=_bounded_number(
            raw.get("idle_cost_per_container_second"),
            defaults.idle_cost_per_container_second,
            float,
            0.0,
        ),
        sla_latency_threshold=_bounded_number(raw.get("sla_latency_threshold"), defaults.sla_latency_threshold, float, 0.0),
        random_seed=seed,
        node_memory_mb=_bounded_number(raw.get("node_memory_mb"), defaults.node_memory_mb, int, 1),
    )


def build_scheduler_config(payload: dict[str, Any]) -> SchedulerConfig:
    defaults = SchedulerConfig()
    raw = payload.get("scheduler", {})
    return SchedulerConfig(
        initial_warm_per_function_per_node=_bounded_number(
            raw.get("initial_warm_per_function_per_node"),
            defaults.initial_warm_per_function_per_node,
            int,
            0,
        ),
        static_warm_per_function_per_node=_bounded_number(
            raw.get("static_warm_per_function_per_node"),
            defaults.static_warm_per_function_per_node,
            int,
            0,
        ),
        reactive_threshold_seconds=_bounded_number(raw.get("reactive_threshold_seconds"), defaults.reactive_threshold_seconds, float, 0.0),
        reactive_utilization_threshold=_bounded_number(
            raw.get("reactive_utilization_threshold"),
            defaults.reactive_utilization_threshold,
            float,
            0.0,
            1.0,
        ),
        reactive_scale_step=_bounded_number(raw.get("reactive_scale_step"), defaults.reactive_scale_step, int, 1),
        reactive_max_warm_per_function=_bounded_number(
            raw.get("reactive_max_warm_per_function"),
            defaults.reactive_max_warm_per_function,
            int,
            0,
        ),
        control_interval=_bounded_number(raw.get("control_interval"), defaults.control_interval, float, 0.001),
        alpha=_bounded_number(raw.get("alpha"), defaults.alpha, float, 0.0, 1.0),
        prediction_window=_bounded_number(raw.get("prediction_window"), defaults.prediction_window, float, 0.001),
        kappa=_bounded_number(raw.get("kappa"), defaults.kappa, float, 0.0),
        max_warm_containers=_bounded_number(raw.get("max_warm_containers"), defaults.max_warm_containers, int, 0),
        cold_start_target=_bounded_number(raw.get("cold_start_target"), defaults.cold_start_target, float, 1e-9, 0.999999),
        slack_delta=_bounded_number(raw.get("slack_delta"), defaults.slack_delta, float, 0.0),
        gamma_utilization=_bounded_number(raw.get("gamma_utilization"), defaults.gamma_utilization, float, 0.0),
        gamma_predicted_load=_bounded_number(raw.get("gamma_predicted_load"), defaults.gamma_predicted_load, float, 0.0),
        gamma_cold_start=_bounded_number(raw.get("gamma_cold_start"), defaults.gamma_cold_start, float, 0.0),
    )


def metric_improvements(aggregated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in aggregated:
        by_scenario.setdefault(str(row["scenario"]), []).append(row)

    for scenario, items in sorted(by_scenario.items()):
        pcgs = next((item for item in items if item["scheduler"] == "pcg_s"), None)
        if not pcgs:
            continue
        baselines = [item for item in items if item["scheduler"] != "pcg_s"]
        best_baseline = min(baselines, key=lambda item: float(item["p99_latency_mean"])) if baselines else None
        if best_baseline:
            baseline_p99 = float(best_baseline["p99_latency_mean"])
            pcgs_p99 = float(pcgs["p99_latency_mean"])
            improvement = ((baseline_p99 - pcgs_p99) / baseline_p99 * 100.0) if baseline_p99 > 0 else 0.0
            rows.append(
                {
                    "scenario": scenario,
                    "pcgs_p99": pcgs_p99,
                    "best_baseline": best_baseline["scheduler"],
                    "best_baseline_p99": baseline_p99,
                    "p99_improvement_percent": improvement,
                    "pcgs_cold_start_ratio": float(pcgs["cold_start_ratio_mean"]),
                    "pcgs_idle_cost": float(pcgs["idle_warm_container_cost_mean"]),
                }
            )
    return rows


def run_configured_experiment(payload: dict[str, Any]) -> dict[str, Any]:
    repetitions = max(1, min(20, _clean_number(payload.get("repetitions"), 1, int)))
    base_seed = _clean_number(payload.get("base_seed"), 252, int)
    scenarios = [item for item in payload.get("scenarios", []) if item in SCENARIOS] or ["sudden_burst"]
    schedulers = [item for item in payload.get("schedulers", []) if item in default_scheduler_names()] or default_scheduler_names()
    label = _safe_slug(str(payload.get("label", "gui-run")))
    run_id = f"{int(time.time())}-{uuid4().hex[:8]}-{label}"
    run_dir = ensure_dir(RUNS_DIR / run_id)

    scheduler_config = build_scheduler_config(payload)
    metric_rows: list[dict[str, Any]] = []
    warm_trace = []
    arrival_trace = []
    started = time.perf_counter()

    for run_index in range(repetitions):
        for scenario in scenarios:
            seed = base_seed + run_index * 1000 + stable_hash_int(scenario) % 997
            base_sim_config = build_simulation_config(payload, seed)
            sim_config = scenario_simulation_config(base_sim_config, scenario)
            workload = build_named_workload(scenario, sim_config.duration, seed)
            if run_index == 0 and scenario == "sudden_burst" and workload.rate_trace:
                write_workload_rate_trace(run_dir / "workload_rate_trace.csv", scenario, workload.rate_trace)

            for scheduler_name in schedulers:
                scheduler = create_scheduler(scheduler_name, scheduler_config)
                output = ServerlessSimulator(sim_config).run(workload, scheduler, scenario_name=scenario)
                metric_rows.append(
                    compute_metrics(
                        output,
                        sla_latency_threshold=sim_config.sla_latency_threshold,
                        run_id=run_index,
                        seed=seed,
                    )
                )
                if scheduler.name == "pcg_s" and run_index == 0:
                    warm_trace.extend(output.warm_pool_trace)
                    arrival_trace.extend(output.arrival_rate_trace)

    aggregated = aggregate_metrics(metric_rows)
    improvements = metric_improvements(aggregated)

    export_metric_rows(run_dir / "raw_results.csv", metric_rows)
    export_aggregated_rows(run_dir / "aggregated_results.csv", aggregated)
    export_warm_pool_trace(run_dir / "pcgs_warm_pool_trace.csv", warm_trace)
    export_arrival_rate_trace(run_dir / "pcgs_arrival_rate_trace.csv", arrival_trace)
    write_csv(
        run_dir / "pcgs_improvements.csv",
        improvements,
        [
            "scenario",
            "pcgs_p99",
            "best_baseline",
            "best_baseline_p99",
            "p99_improvement_percent",
            "pcgs_cold_start_ratio",
            "pcgs_idle_cost",
        ],
    )

    manifest = {
        "run_id": run_id,
        "label": label,
        "created_at": int(time.time()),
        "elapsed_seconds": time.perf_counter() - started,
        "output_dir": str(run_dir),
        "repetitions": repetitions,
        "scenarios": scenarios,
        "schedulers": schedulers,
        "simulation": asdict(build_simulation_config(payload, base_seed)),
        "scheduler_config": asdict(scheduler_config),
        "files": [
            "raw_results.csv",
            "aggregated_results.csv",
            "pcgs_improvements.csv",
            "pcgs_warm_pool_trace.csv",
            "pcgs_arrival_rate_trace.csv",
            "workload_rate_trace.csv",
        ],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "manifest": manifest,
        "aggregated": aggregated,
        "raw": metric_rows,
        "improvements": improvements,
        "warm_trace": [asdict(item) for item in warm_trace],
        "arrival_trace": [asdict(item) for item in arrival_trace],
        "download_base": f"/api/download?run={run_id}&file=",
    }


class GUIHandler(BaseHTTPRequestHandler):
    server_version = "PCGSGUI/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_file(STATIC_DIR / "index.html")
        elif parsed.path.startswith("/static/"):
            relative = unquote(parsed.path.removeprefix("/static/"))
            path = _safe_child_path(STATIC_DIR, relative)
            if path is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid static path")
                return
            self._send_file(path)
        elif parsed.path == "/api/defaults":
            self._send_json(
                {
                    "scenarios": SCENARIOS,
                    "schedulers": default_scheduler_names(),
                    "simulation": _dataclass_defaults(SimulationConfig),
                    "scheduler": _dataclass_defaults(SchedulerConfig),
                    "recommendations": {
                        "fast": {"repetitions": 1, "duration": 35, "scenarios": ["sudden_burst", "diurnal_spike"]},
                        "report": {"repetitions": 5, "duration": 120, "scenarios": SCENARIOS},
                    },
                }
            )
        elif parsed.path == "/api/runs":
            self._send_json({"runs": self._list_runs()})
        elif parsed.path == "/api/download":
            self._send_download(parsed.query)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            result = run_configured_experiment(payload)
            self._send_json(result)
        except Exception as exc:  # noqa: BLE001 - surfaced in local GUI response.
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[gui] {self.address_string()} - {format % args}")

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_download(self, query: str) -> None:
        params = parse_qs(query)
        run_id = params.get("run", [""])[0]
        filename = params.get("file", [""])[0]
        if not re.fullmatch(r"[0-9]+-[a-f0-9]{8}-[a-z0-9_-]+", run_id) or not re.fullmatch(r"[A-Za-z0-9_.-]+", filename):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid download path")
            return
        path = _safe_child_path(RUNS_DIR / run_id, filename)
        if path is None:
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid download path")
            return
        self._send_file(path)

    def _list_runs(self) -> list[dict[str, Any]]:
        if not RUNS_DIR.exists():
            return []
        runs = []
        for manifest_path in sorted(RUNS_DIR.glob("*/manifest.json"), reverse=True):
            try:
                runs.append(json.loads(manifest_path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return runs


class GUIHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def _bind_server(host: str, port: int) -> GUIHTTPServer:
    if port == 0:
        return GUIHTTPServer((host, port), GUIHandler)

    last_error: OSError | None = None
    for candidate in range(port, port + 20):
        try:
            return GUIHTTPServer((host, candidate), GUIHandler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            last_error = exc
    assert last_error is not None
    raise last_error


def main() -> None:
    global RUNS_DIR

    import argparse

    parser = argparse.ArgumentParser(description="Run the PCG-S local experiment GUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--runs-dir", type=Path, help="Directory where GUI run CSV files are saved.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args()

    if args.runs_dir:
        RUNS_DIR = args.runs_dir.expanduser().resolve()

    ensure_dir(RUNS_DIR)
    server = _bind_server(args.host, args.port)
    bound_host, bound_port = server.server_address[:2]
    display_host = "127.0.0.1" if bound_host in {"", "0.0.0.0"} else bound_host
    url = f"http://{display_host}:{bound_port}"
    print(f"PCG-S experiment GUI running at {url}")
    print(f"Run outputs will be saved under {RUNS_DIR}")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GUI server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
