"""Local NEUROSHIFT benchmark playback API (software ECU only)."""
from pathlib import Path
from threading import RLock
from typing import Literal
import math
import time

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from backend.hardware_api import router as hardware_router, HardwareCommand, update_mock_hardware

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "mpc": "continuous_mpc_v6.csv",
    "baseline": "continuous_baseline_v2.csv",
}
LABELS = {"mpc": "Predictive MPC V6", "baseline": "Rule-Based EMS V2"}
COMMON = {"cycle", "filename", "time_s", "speed_kmh", "wheel_power_kw",
          "actual_ice_kw", "actual_motor_kw", "regen_power_kw", "tracking_error_kw",
          "soc_after", "mode", "decision_time_ms"}
MPC_FIELDS = {"predicted_peak_kw", "predicted_min_kw", "prediction_time_ms",
              "segment_1_fraction", "segment_2_fraction", "segment_3_fraction",
              "projected_terminal_soc", "horizon_fuel_l", "optimization_cost"}

def load_dataset(key):
    frame = pd.read_csv(ROOT / "data" / DATASETS[key])
    frame.columns = frame.columns.str.strip()
    required = COMMON | (MPC_FIELDS if key == "mpc" else set())
    missing = required - set(frame.columns)
    if frame.empty or missing:
        raise ValueError(f"Invalid {key} dataset; missing columns: {sorted(missing)}")
    for col in required - {"mode", "filename"}:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if col in COMMON and not all(math.isfinite(float(v)) for v in frame[col]):
            raise ValueError(f"Non-finite value in {key}: {col}")
    if not frame["soc_after"].between(0, 1).all():
        raise ValueError(f"Expected fractional SoC in {key}")
    return frame

FRAMES = {key: load_dataset(key) for key in DATASETS}
# Require aligned benchmark schedules before allowing comparisons.
if len(FRAMES["mpc"]) != len(FRAMES["baseline"]) or not (
    FRAMES["mpc"][["cycle", "filename", "time_s"]] == FRAMES["baseline"][["cycle", "filename", "time_s"]]
).all().all():
    raise ValueError("Benchmark schedules do not match")

MIN_SOC = {key: float(frame["soc_after"].min()) * 100 for key, frame in FRAMES.items()}

METRIC_COLS = ["charge_balanced_fuel_l", "final_soc_percent", "minimum_soc_percent",
               "mean_tracking_error_kw", "maximum_tracking_error_kw",
               "mean_prediction_time_ms", "mean_mpc_decision_time_ms"]
metrics_frame = pd.read_csv(ROOT / "results" / "final_benchmark_metrics.csv")
BENCHMARKS = {}
for key, label in LABELS.items():
    rows = metrics_frame.loc[metrics_frame["controller"] == label]
    if len(rows) != 1:
        raise ValueError(f"Expected one benchmark summary for {label}")
    row = rows.iloc[0]
    BENCHMARKS[key] = {field: float(row[field]) for field in METRIC_COLS}
    if not all(math.isfinite(v) for v in BENCHMARKS[key].values()):
        raise ValueError(f"Invalid benchmark summary for {label}")
    BENCHMARKS[key]["label"] = label
# Baseline has no prediction stage. Do not report its placeholder zero as inference.
BENCHMARKS["baseline"]["mean_prediction_time_ms"] = None

app = FastAPI(title="NEUROSHIFT V6 API", version="6.1.0",
              description="Local dual-controller benchmark playback; no physical actuation")
app.include_router(hardware_router)

# Retain the existing local-browser protection. This is NOT public-server authentication.
ALLOWED_ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                   for port in (5173, 4173)}

@app.middleware("http")
async def local_security(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse(status_code=403, content={"detail": "Cross-site request blocked"})
        if origin is not None and origin not in ALLOWED_ORIGINS:
            return JSONResponse(status_code=403, content={"detail": "Origin not allowed"})
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            if origin not in ALLOWED_ORIGINS or request.headers.get("X-Neuroshift-Local") != "1":
                return JSONResponse(status_code=403, content={"detail": "Control request blocked"})
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

# One local playback session; serialized state changes prevent mixed-controller snapshots.
lock = RLock()
controller = "mpc"
current_index = 0
simulation_running = False
simulation_started_at = None
paused_elapsed_seconds = 0.0
SIMULATION_DT_SECONDS = 1.0

class ControllerSelection(BaseModel):
    controller: Literal["mpc", "baseline"]

def advance():
    global current_index, simulation_running, simulation_started_at, paused_elapsed_seconds
    if simulation_running and simulation_started_at is not None:
        elapsed = max(0.0, time.monotonic() - simulation_started_at)
        last = len(FRAMES[controller]) - 1
        current_index = min(int(elapsed / SIMULATION_DT_SECONDS), last)
        if current_index == last:
            simulation_running = False
            simulation_started_at = None
            paused_elapsed_seconds = last * SIMULATION_DT_SECONDS

def reset_clock():
    global current_index, simulation_running, simulation_started_at, paused_elapsed_seconds
    current_index = 0
    simulation_running = False
    simulation_started_at = None
    paused_elapsed_seconds = 0.0

def snapshot():
    """Caller holds lock. Read only the selected dataset, with no real-device I/O."""
    advance()
    frame = FRAMES[controller]
    row = frame.iloc[current_index]
    predictive = controller == "mpc"
    mode = str(row["mode"])
    def num(key, digits=4):
        value = float(row[key])
        return round(value, digits) if math.isfinite(value) else None
    def optional_num(sample, key, digits=4):
        value = float(sample[key])
        return round(value, digits) if math.isfinite(value) else None
    mock = dict(update_mock_hardware(HardwareCommand(
        ice=num("actual_ice_kw") > 0.1, motor=num("actual_motor_kw") > 0.1,
        regen=num("regen_power_kw") > 0.1, fallback="FALLBACK" in mode.upper(),
        mode=mode, source="NEUROSHIFT_V6" if predictive else "NEUROSHIFT_BASELINE_V2"
    )))
    history = []
    for i in range(max(0, current_index - 15), current_index + 1):
        sample = frame.iloc[i]
        history.append({
            "seconds_ago": (current_index - i) * SIMULATION_DT_SECONDS,
            "demand_kw": round(float(sample["wheel_power_kw"]), 4),
            "predicted_peak_kw": optional_num(sample, "predicted_peak_kw") if predictive else None,
            "predicted_min_kw": optional_num(sample, "predicted_min_kw") if predictive else None,
        })
    return {
        "system": "NEUROSHIFT", "status": "ONLINE", "engine": "DUAL_BENCHMARK_PLAYBACK",
        "controller": controller, "controller_label": LABELS[controller],
        "simulation_index": current_index, "running": simulation_running,
        "simulation_complete": current_index >= len(frame) - 1,
        "progress_percent": round(current_index / max(len(frame)-1, 1) * 100, 2),
        "total_rows": len(frame), "cycle": int(row["cycle"]),
        "total_cycles": int(frame["cycle"].nunique()), "time_s": num("time_s", 3),
        "vehicle_speed_kmh": num("speed_kmh", 3), "wheel_demand_kw": num("wheel_power_kw"),
        "battery_soc_percent": round(float(row["soc_after"]) * 100, 4),
        "ice_power_kw": num("actual_ice_kw"), "motor_power_kw": num("actual_motor_kw"),
        "regen_power_kw": num("regen_power_kw"), "target_soc_percent": 60.0,
        "tracking_error_kw": num("tracking_error_kw", 6),
        "minimum_simulated_soc_percent": round(MIN_SOC[controller], 4),
        "decision_latency_ms": num("decision_time_ms", 6),
        "mpc_decision_latency_ms": num("decision_time_ms", 6) if predictive else None,
        "prediction_latency_ms": num("prediction_time_ms", 6) if predictive else None,
        "predicted_peak_kw": num("predicted_peak_kw") if predictive else None,
        "predicted_min_kw": num("predicted_min_kw") if predictive else None,
        "forecast_horizon_seconds": 15 if predictive else None,
        "forecast_kw": [],  # No individual horizon samples in either supplied CSV.
        "forecast_kind": "recorded_bounds" if predictive else "not_applicable",
        "segment_1_fraction": num("segment_1_fraction") if predictive else None,
        "segment_2_fraction": num("segment_2_fraction") if predictive else None,
        "segment_3_fraction": num("segment_3_fraction") if predictive else None,
        "projected_terminal_soc_percent": round(float(row["projected_terminal_soc"]) * 100, 4) if predictive and math.isfinite(float(row["projected_terminal_soc"])) else None,
        "horizon_fuel_l": num("horizon_fuel_l", 6) if predictive else None,
        "optimization_cost": num("optimization_cost", 6) if predictive else None,
        "mode": mode, "history": history, "hardware": mock, "benchmarks": BENCHMARKS,
    }

@app.get("/")
def root():
    return {"system": "NEUROSHIFT", "version": "6.1", "status": "ONLINE",
            "engine": "DUAL_BENCHMARK_PLAYBACK", "rows": len(FRAMES["mpc"])}

@app.get("/api/status")
def status():
    with lock:
        return snapshot()

@app.post("/api/control/controller")
def select_controller(selection: ControllerSelection):
    global controller
    with lock:
        if selection.controller != controller:
            controller = selection.controller
            reset_clock()
        return snapshot()

@app.post("/api/control/start")
def start_simulation():
    global simulation_running, simulation_started_at
    with lock:
        advance()
        if current_index >= len(FRAMES[controller]) - 1:
            reset_clock()
        if not simulation_running:
            simulation_started_at = time.monotonic() - paused_elapsed_seconds
            simulation_running = True
        return snapshot()

@app.post("/api/control/pause")
def pause_simulation():
    global simulation_running, simulation_started_at, paused_elapsed_seconds
    with lock:
        advance()
        if simulation_running and simulation_started_at is not None:
            paused_elapsed_seconds = max(0.0, time.monotonic() - simulation_started_at)
        simulation_running = False
        simulation_started_at = None
        return snapshot()

@app.post("/api/control/reset")
@app.post("/api/reset")
def reset_simulation():
    with lock:
        reset_clock()
        return snapshot()

@app.get("/api/benchmark/soc")
def benchmark_soc():
    with lock:
        key = controller
    frame = FRAMES[key]
    trajectory = [{"cycle": int(row.cycle), "time_s": round(float(row.time_s), 2),
                   "soc_percent": round(float(row.soc_after) * 100, 4)}
                  for row in frame.itertuples()]
    return {"system": "NEUROSHIFT", "controller": key, "dataset": DATASETS[key],
            "cycles": int(frame["cycle"].nunique()), "points": len(trajectory),
            "target_soc_percent": 60.0, "minimum_soc_percent": round(MIN_SOC[key], 4),
            "trajectory": trajectory}

@app.get("/api/simulation/info")
def simulation_info():
    with lock:
        state = snapshot()
        return {"system": state["system"], "engine": state["engine"], "controller": controller,
                "dataset": DATASETS[controller], "rows": state["total_rows"],
                "cycles": state["total_cycles"], "duration_seconds_per_cycle": 120,
                "prediction_horizon_seconds": state["forecast_horizon_seconds"],
                "current_index": state["simulation_index"], "running": state["running"],
                "progress_percent": state["progress_percent"]}
