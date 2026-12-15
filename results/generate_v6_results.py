import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

v6 = pd.read_csv(DATA_DIR / "continuous_mpc_v6.csv")
baseline = pd.read_csv(DATA_DIR / "continuous_baseline_v2.csv")

# ============================================================
# 1. POWER TRACKING — BASELINE VS V6
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    baseline["time_s"],
    baseline["wheel_power_kw"],
    label="Rule-Based EMS"
)

plt.plot(
    v6["time_s"],
    v6["actual_wheel_kw"],
    label="Predictive MPC V6"
)

plt.xlabel("Time (s)")
plt.ylabel("Wheel Power (kW)")
plt.title("NEUROSHIFT — Wheel Power Tracking")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "v6_power_tracking.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 2. BATTERY SOC — BASELINE VS V6
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    baseline["time_s"],
    baseline["soc_after"] * 100,
    label="Rule-Based EMS"
)

plt.plot(
    v6["time_s"],
    v6["soc_after"] * 100,
    label="Predictive MPC V6"
)

plt.axhline(
    60,
    linestyle="--",
    label="Initial SoC"
)

plt.xlabel("Time (s)")
plt.ylabel("Battery SoC (%)")
plt.title("NEUROSHIFT — Battery State of Charge")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "v6_soc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 3. ICE + MOTOR POWER
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    v6["time_s"],
    v6["actual_ice_kw"],
    label="ICE Power"
)

plt.plot(
    v6["time_s"],
    v6["actual_motor_kw"],
    label="Motor Power"
)

plt.plot(
    v6["time_s"],
    v6["actual_wheel_kw"],
    label="Wheel Power"
)

plt.xlabel("Time (s)")
plt.ylabel("Power (kW)")
plt.title("NEUROSHIFT V6 — Predictive Power Split")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "v6_power_split.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 4. COMPUTATION LATENCY
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    v6["time_s"],
    v6["prediction_time_ms"],
    label="Prediction"
)

plt.plot(
    v6["time_s"],
    v6["decision_time_ms"],
    label="MPC Decision"
)

total_compute = (
    v6["prediction_time_ms"]
    + v6["decision_time_ms"]
)

plt.plot(
    v6["time_s"],
    total_compute,
    label="Total Compute"
)

plt.xlabel("Time (s)")
plt.ylabel("Latency (ms)")
plt.title("NEUROSHIFT V6 — Computational Latency")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "v6_latency.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 5. OPERATING MODE TIMELINE
# ============================================================

mode_map = {
    "MPC_V6_IDLE": 0,
    "MPC_V6_OPTIMIZED": 1,
    "MPC_V6_REGEN": 2,
    "MPC_V6_FALLBACK": 3,
}

mode_numeric = v6["mode"].map(mode_map)

plt.figure(figsize=(14, 4))

plt.step(
    v6["time_s"],
    mode_numeric,
    where="post"
)

plt.yticks(
    list(mode_map.values()),
    [
        "Idle",
        "Optimized",
        "Regeneration",
        "Fallback"
    ]
)

plt.xlabel("Time (s)")
plt.ylabel("Operating Mode")
plt.title("NEUROSHIFT V6 — EMS Operating Mode")
plt.grid(True, alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "v6_mode_timeline.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 6. FINAL METRICS CSV
# ============================================================

baseline_fuel = baseline["fuel_used_l"].sum()
v6_fuel = v6["fuel_used_l"].sum()

baseline_final_soc = baseline["soc_after"].iloc[-1]
v6_final_soc = v6["soc_after"].iloc[-1]

BATTERY_KWH = 1.3
ENGINE_EFFICIENCY = 0.32
FUEL_ENERGY_KWH_PER_L = 9.7
INITIAL_SOC = 0.60


def charge_balanced_fuel(raw_fuel, final_soc):
    soc_change = final_soc - INITIAL_SOC

    battery_energy_change = soc_change * BATTERY_KWH

    fuel_equivalent = (
        battery_energy_change
        / (ENGINE_EFFICIENCY * FUEL_ENERGY_KWH_PER_L)
    )

    return raw_fuel - fuel_equivalent


baseline_cb = charge_balanced_fuel(
    baseline_fuel,
    baseline_final_soc
)

v6_cb = charge_balanced_fuel(
    v6_fuel,
    v6_final_soc
)

baseline_mean_tracking = baseline["tracking_error_kw"].mean()
v6_mean_tracking = v6["tracking_error_kw"].mean()

baseline_max_tracking = baseline["tracking_error_kw"].max()
v6_max_tracking = v6["tracking_error_kw"].max()

baseline_min_soc = baseline["soc_after"].min()
v6_min_soc = v6["soc_after"].min()

baseline_max_soc = baseline["soc_after"].max()
v6_max_soc = v6["soc_after"].max()

v6_prediction_ms = v6["prediction_time_ms"].mean()
v6_decision_ms = v6["decision_time_ms"].mean()

metrics = pd.DataFrame([
    {
        "controller": "Rule-Based EMS V2",
        "raw_fuel_l": baseline_fuel,
        "charge_balanced_fuel_l": baseline_cb,
        "final_soc_percent": baseline_final_soc * 100,
        "minimum_soc_percent": baseline_min_soc * 100,
        "maximum_soc_percent": baseline_max_soc * 100,
        "mean_tracking_error_kw": baseline_mean_tracking,
        "maximum_tracking_error_kw": baseline_max_tracking,
        "mean_prediction_time_ms": 0.0,
        "mean_mpc_decision_time_ms": baseline["decision_time_ms"].mean(),
    },
    {
        "controller": "Predictive MPC V6",
        "raw_fuel_l": v6_fuel,
        "charge_balanced_fuel_l": v6_cb,
        "final_soc_percent": v6_final_soc * 100,
        "minimum_soc_percent": v6_min_soc * 100,
        "maximum_soc_percent": v6_max_soc * 100,
        "mean_tracking_error_kw": v6_mean_tracking,
        "maximum_tracking_error_kw": v6_max_tracking,
        "mean_prediction_time_ms": v6_prediction_ms,
        "mean_mpc_decision_time_ms": v6_decision_ms,
    }
])

metrics.to_csv(
    RESULTS_DIR / "final_benchmark_metrics.csv",
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

tracking_reduction = (
    (baseline_mean_tracking - v6_mean_tracking)
    / baseline_mean_tracking
    * 100
)

print()
print("=" * 70)
print("NEUROSHIFT — FINAL V6 RESULTS PACKAGE")
print("=" * 70)

print()
print("FILES GENERATED:")

for filename in [
    "v6_power_tracking.png",
    "v6_soc_comparison.png",
    "v6_power_split.png",
    "v6_latency.png",
    "v6_mode_timeline.png",
    "final_benchmark_metrics.csv",
]:
    print("  ✓", RESULTS_DIR / filename)

print()
print("KEY RESULTS")
print("-" * 70)

print(f"Baseline charge-balanced fuel : {baseline_cb:.6f} L")
print(f"V6 charge-balanced fuel       : {v6_cb:.6f} L")

print(
    f"Mean tracking error reduction : "
    f"{tracking_reduction:.2f}%"
)

print(
    f"Baseline minimum SoC          : "
    f"{baseline_min_soc * 100:.4f}%"
)

print(
    f"V6 minimum SoC                : "
    f"{v6_min_soc * 100:.4f}%"
)

print(
    f"V6 prediction latency         : "
    f"{v6_prediction_ms:.4f} ms"
)

print(
    f"V6 MPC decision latency       : "
    f"{v6_decision_ms:.4f} ms"
)

print("=" * 70)
print()
