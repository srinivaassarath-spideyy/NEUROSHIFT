import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import time
import pandas as pd
import numpy as np
import joblib

from ems.rule_based_ems_v2 import RuleBasedEMS_V2
from ems.mpc_ems_v6 import PredictiveMPCEMS_V6
from simulation.hybrid_powertrain import HybridPowertrain


CYCLE_DIR = "data/driving_cycles"
OUTPUT_DIR = "data"
MODEL_PATH = "results/models/neuroshift_constrained_ridge.joblib"

INITIAL_SOC = 0.60
DT = 1.0


def load_cycles():
    files = sorted(glob.glob(os.path.join(CYCLE_DIR, "*.csv")))

    if not files:
        raise FileNotFoundError(
            f"No driving cycles found in {CYCLE_DIR}"
        )

    return files


def get_wheel_demand(row):
    if "wheel_power_kw" in row:
        return float(row["wheel_power_kw"])

    if "wheel_power_demand_kw" in row:
        return float(row["wheel_power_demand_kw"])

    raise ValueError(
        "No wheel power column found in driving-cycle file."
    )


def run_baseline(cycle_files):
    controller = RuleBasedEMS_V2()
    vehicle = HybridPowertrain(initial_soc=INITIAL_SOC)

    results = []

    for cycle_number, cycle_path in enumerate(cycle_files, start=1):

        df = pd.read_csv(cycle_path)

        for _, row in df.iterrows():

            time_s = float(row["time_s"])
            speed_kmh = float(row["speed_kmh"])
            acceleration_ms2 = float(row["acceleration_ms2"])
            wheel_demand = get_wheel_demand(row)

            soc_before = vehicle.soc

            start = time.perf_counter()

            decision = controller.decide(
                wheel_demand,
                soc_before
            )

            decision_time_ms = (
                time.perf_counter() - start
            ) * 1000.0

            mode = decision["mode"]

            if wheel_demand < -1.0:

                regen_request = min(
                    abs(wheel_demand),
                    abs(decision["regen_power_kw"]),
                    30.0
                )

                regen_result = vehicle.regenerative_braking(
                    -regen_request,
                    DT
                )

                actual_regen = regen_result["regen_power_kw"]

                mechanical_braking = max(
                    0.0,
                    abs(wheel_demand) - actual_regen
                )

                actual_wheel = -(
                    actual_regen +
                    mechanical_braking
                )

                fuel_used = 0.0
                actual_ice = 0.0
                actual_motor = 0.0

            elif wheel_demand <= 1.0:

                actual_wheel = 0.0
                actual_regen = 0.0
                mechanical_braking = 0.0
                fuel_used = 0.0
                actual_ice = 0.0
                actual_motor = 0.0

            else:

                propulsion = vehicle.propulsion_step(
                    decision["ice_power_kw"],
                    decision["motor_power_kw"],
                    DT
                )

                actual_ice = propulsion["ice_power_kw"]
                actual_motor = propulsion["motor_power_kw"]
                actual_wheel = propulsion["wheel_power_kw"]
                fuel_used = propulsion["fuel_used_l"]
                actual_regen = 0.0
                mechanical_braking = 0.0

            tracking_error = abs(
                wheel_demand - actual_wheel
            )

            soc_after = vehicle.soc

            results.append({
                "cycle": cycle_number,
                "filename": os.path.basename(cycle_path),
                "time_s": time_s,
                "speed_kmh": speed_kmh,
                "acceleration_ms2": acceleration_ms2,
                "wheel_power_kw": wheel_demand,
                "actual_ice_kw": actual_ice,
                "actual_motor_kw": actual_motor,
                "actual_wheel_kw": actual_wheel,
                "tracking_error_kw": tracking_error,
                "fuel_used_l": fuel_used,
                "regen_power_kw": actual_regen,
                "mechanical_braking_kw": mechanical_braking,
                "soc_before": soc_before,
                "soc_after": soc_after,
                "mode": mode,
                "decision_time_ms": decision_time_ms
            })

    return pd.DataFrame(results)


def run_mpc(cycle_files):
    controller = PredictiveMPCEMS_V6()
    model = joblib.load(MODEL_PATH)
    vehicle = HybridPowertrain(initial_soc=INITIAL_SOC)

    results = []

    previous_power_kw = 0.0

    for cycle_number, cycle_path in enumerate(cycle_files, start=1):

        df = pd.read_csv(cycle_path)

        power_values = [
            get_wheel_demand(row)
            for _, row in df.iterrows()
        ]

        for index, (_, row) in enumerate(df.iterrows()):

            time_s = float(row["time_s"])
            speed_kmh = float(row["speed_kmh"])
            acceleration_ms2 = float(row["acceleration_ms2"])
            wheel_demand = power_values[index]

            soc_before = vehicle.soc

            history = pd.DataFrame({
                "speed_kmh": [speed_kmh],
                "acceleration_ms2": [acceleration_ms2],
                "wheel_power_kw": [wheel_demand],
                "previous_power_kw": [previous_power_kw],
                "power_change_kw": [
                    wheel_demand - previous_power_kw
                ],
                "speed_change_kmh": [0.0],
                "soc_before": [soc_before]
            })

            prediction_start = time.perf_counter()

            future_predictions = model.predict(
                history
            )[0]

            future_predictions = np.asarray(
                future_predictions,
                dtype=float
            )

            future_predictions = np.nan_to_num(
                future_predictions,
                nan=0.0,
                posinf=133.5,
                neginf=-150.0
            )

            prediction_time_ms = (
                time.perf_counter() - prediction_start
            ) * 1000.0

            decision_start = time.perf_counter()

            decision = controller.decide(
                wheel_demand,
                soc_before,
                future_predictions
            )

            decision_time_ms = (
                time.perf_counter() - decision_start
            ) * 1000.0

            mode = decision["mode"]

            if wheel_demand < -1.0:

                regen_request = min(
                    abs(wheel_demand),
                    abs(decision["regen_power_kw"]),
                    30.0
                )

                regen_result = vehicle.regenerative_braking(
                    -regen_request,
                    DT
                )

                actual_regen = regen_result["regen_power_kw"]

                mechanical_braking = max(
                    0.0,
                    abs(wheel_demand) - actual_regen
                )

                actual_wheel = -(
                    actual_regen +
                    mechanical_braking
                )

                fuel_used = 0.0
                actual_ice = 0.0
                actual_motor = 0.0

            elif wheel_demand <= 1.0:

                actual_wheel = 0.0
                actual_regen = 0.0
                mechanical_braking = 0.0
                fuel_used = 0.0
                actual_ice = 0.0
                actual_motor = 0.0

            else:

                propulsion = vehicle.propulsion_step(
                    decision["ice_power_kw"],
                    decision["motor_power_kw"],
                    DT
                )

                actual_ice = propulsion["ice_power_kw"]
                actual_motor = propulsion["motor_power_kw"]
                actual_wheel = propulsion["wheel_power_kw"]
                fuel_used = propulsion["fuel_used_l"]
                actual_regen = 0.0
                mechanical_braking = 0.0

            tracking_error = abs(
                wheel_demand - actual_wheel
            )

            soc_after = vehicle.soc

            results.append({
                "cycle": cycle_number,
                "filename": os.path.basename(cycle_path),
                "time_s": time_s,
                "speed_kmh": speed_kmh,
                "acceleration_ms2": acceleration_ms2,
                "wheel_power_kw": wheel_demand,
                "predicted_peak_kw": float(
                    max(future_predictions)
                ),
                "predicted_min_kw": float(
                    min(future_predictions)
                ),
                "actual_ice_kw": actual_ice,
                "actual_motor_kw": actual_motor,
                "actual_wheel_kw": actual_wheel,
                "tracking_error_kw": tracking_error,
                "fuel_used_l": fuel_used,
                "regen_power_kw": actual_regen,
                "mechanical_braking_kw": mechanical_braking,
                "soc_before": soc_before,
                "soc_after": soc_after,
                "mode": mode,
                "prediction_time_ms": prediction_time_ms,
                "decision_time_ms": decision_time_ms,

                # Real V6 MPC explainability telemetry.
                "segment_1_fraction": float(
                    decision.get("segment_1_fraction", 0.0)
                ),
                "segment_2_fraction": float(
                    decision.get("segment_2_fraction", 0.0)
                ),
                "segment_3_fraction": float(
                    decision.get("segment_3_fraction", 0.0)
                ),
                "projected_terminal_soc": float(
                    decision.get(
                        "projected_terminal_soc",
                        soc_before
                    )
                ),
                "horizon_fuel_l": float(
                    decision.get("horizon_fuel_l", 0.0)
                ),
                "optimization_cost": float(
                    decision.get("optimization_cost", 0.0)
                )
            })

            previous_power_kw = wheel_demand

    return pd.DataFrame(results)


def print_summary(name, df):

    print()
    print("=" * 90)
    print(name)
    print("=" * 90)

    print(
        f"Total fuel              : "
        f"{df['fuel_used_l'].sum():.6f} L"
    )

    print(
        f"Initial SoC             : "
        f"{df['soc_before'].iloc[0] * 100:.2f}%"
    )

    print(
        f"Final SoC               : "
        f"{df['soc_after'].iloc[-1] * 100:.2f}%"
    )

    print(
        f"Minimum SoC             : "
        f"{df['soc_after'].min() * 100:.2f}%"
    )

    print(
        f"Maximum SoC             : "
        f"{df['soc_after'].max() * 100:.2f}%"
    )

    print(
        f"Mean tracking error     : "
        f"{df['tracking_error_kw'].mean():.6f} kW"
    )

    print(
        f"Maximum tracking error  : "
        f"{df['tracking_error_kw'].max():.6f} kW"
    )

    print(
        f"Total regen energy      : "
        f"{df['regen_power_kw'].sum() * DT / 3600:.6f} kWh"
    )

    print(
        f"Mechanical braking      : "
        f"{df['mechanical_braking_kw'].sum() * DT / 3600:.6f} kWh"
    )

    if "prediction_time_ms" in df:

        print(
            f"Mean prediction time   : "
            f"{df['prediction_time_ms'].mean():.4f} ms"
        )

        print(
            f"Mean MPC decision time : "
            f"{df['decision_time_ms'].mean():.4f} ms"
        )

        print(
            f"Mean total compute     : "
            f"{(
                df['prediction_time_ms']
                + df['decision_time_ms']
            ).mean():.4f} ms"
        )

    else:

        print(
            f"Mean decision time     : "
            f"{df['decision_time_ms'].mean():.4f} ms"
        )


def main():

    print("=" * 100)
    print("NEUROSHIFT — CONTINUOUS CHARGE-SUSTAINING BENCHMARK")
    print("=" * 100)

    cycle_files = load_cycles()

    print()
    print(f"Driving cycles loaded: {len(cycle_files)}")
    print("Initial SoC for both controllers: 60.00%")
    print("Cycles are now CONTINUOUS — SoC carries forward.")

    baseline = run_baseline(cycle_files)

    mpc = run_mpc(cycle_files)

    baseline_file = (
        f"{OUTPUT_DIR}/continuous_baseline_v2.csv"
    )

    mpc_file = (
        f"{OUTPUT_DIR}/continuous_mpc_v6.csv"
    )

    combined_file = (
        f"{OUTPUT_DIR}/continuous_benchmark.csv"
    )

    baseline.to_csv(
        baseline_file,
        index=False
    )

    mpc.to_csv(
        mpc_file,
        index=False
    )

    combined = pd.concat([
        baseline.assign(
            controller="Rule-Based EMS V2"
        ),
        mpc.assign(
            controller="Predictive MPC V6"
        )
    ])

    combined.to_csv(
        combined_file,
        index=False
    )

    print_summary(
        "RULE-BASED EMS V2",
        baseline
    )

    print_summary(
        "PREDICTIVE MPC V6",
        mpc
    )

    print()
    print("=" * 100)
    print("DIRECT COMPARISON")
    print("=" * 100)

    fuel_b = baseline["fuel_used_l"].sum()
    fuel_m = mpc["fuel_used_l"].sum()

    soc_b = baseline["soc_after"].iloc[-1]
    soc_m = mpc["soc_after"].iloc[-1]

    print(f"Fuel — baseline : {fuel_b:.6f} L")
    print(f"Fuel — MPC      : {fuel_m:.6f} L")

    print()

    print(
        f"Final SoC — baseline : "
        f"{soc_b * 100:.2f}%"
    )

    print(
        f"Final SoC — MPC      : "
        f"{soc_m * 100:.2f}%"
    )

    print()

    print(
        f"Mean tracking — baseline : "
        f"{baseline['tracking_error_kw'].mean():.6f} kW"
    )

    print(
        f"Mean tracking — MPC      : "
        f"{mpc['tracking_error_kw'].mean():.6f} kW"
    )

    print()
    print("=" * 100)
    print("SAVED FILES")
    print("=" * 100)

    print(baseline_file)
    print(mpc_file)
    print(combined_file)


if __name__ == "__main__":
    main()
