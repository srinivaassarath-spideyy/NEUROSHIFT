import os
import sys
import time
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# PATH
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from simulation.hybrid_powertrain import HybridPowertrain
from ems.rule_based_ems_v2 import RuleBasedEMS_V2
from ems.mpc_ems_v3 import PredictiveMPCEMS_V3


# ---------------------------------------------------------
# CONFIG
# ---------------------------------------------------------

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "final_prediction_dataset.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "models",
    "neuroshift_constrained_ridge.joblib"
)

TARGET_SOC = 0.60


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.sort_values(
    ["cycle_id", "time_s"]
).reset_index(drop=True)

print("=" * 90)
print("NEUROSHIFT — CHARGE-SUSTAINING BENCHMARK")
print("=" * 90)

print(f"Rows                 : {len(df)}")
print(f"Cycles               : {df['cycle_id'].nunique()}")
print(f"Initial target SoC   : {TARGET_SOC * 100:.2f}%")
print()


# ---------------------------------------------------------
# LOAD PREDICTION MODEL
# ---------------------------------------------------------

model = joblib.load(MODEL_PATH)

print("Prediction model     : Constrained Ridge")
print("Prediction horizon   : 15 seconds")
print()


# ---------------------------------------------------------
# FEATURES
# ---------------------------------------------------------

FEATURES = [
    "speed_kmh",
    "acceleration_ms2",
    "wheel_power_kw",
    "previous_power_kw",
    "power_change_kw",
    "speed_change_kmh",
    "soc_before",
]


# ---------------------------------------------------------
# RUN CONTROLLER
# ---------------------------------------------------------

def run_controller(name, controller_type):

    vehicle = HybridPowertrain(
        initial_soc=TARGET_SOC
    )

    if controller_type == "baseline":

        controller = RuleBasedEMS_V2()

    elif controller_type == "mpc":

        controller = PredictiveMPCEMS_V3(
            target_soc=TARGET_SOC
        )

    else:
        raise ValueError(
            f"Unknown controller type: {controller_type}"
        )

    previous_power = 0.0
    previous_speed = 0.0

    records = []

    total_fuel = 0.0
    total_regen = 0.0
    total_mechanical = 0.0

    tracking_errors = []

    prediction_times = []
    decision_times = []

    for idx, row in df.iterrows():

        speed = float(row["speed_kmh"])
        acceleration = float(row["acceleration_ms2"])
        demand = float(row["wheel_power_kw"])

        # -------------------------------------------------
        # PREDICTION
        # -------------------------------------------------

        if controller_type == "mpc":

            x = np.array([[
                speed,
                acceleration,
                demand,
                previous_power,
                demand - previous_power,
                speed - previous_speed,
                vehicle.soc,
            ]])

            start = time.perf_counter()

            future_predictions = model.predict(x)[0]

            prediction_time = (
                time.perf_counter() - start
            ) * 1000

            prediction_times.append(
                prediction_time
            )

            # -------------------------------------------------
            # MPC DECISION
            # -------------------------------------------------

            start = time.perf_counter()

            decision = controller.decide(
                wheel_power_kw=demand,
                soc=vehicle.soc,
                future_predictions=future_predictions
            )

            decision_time = (
                time.perf_counter() - start
            ) * 1000

            decision_times.append(
                decision_time
            )

        else:

            start = time.perf_counter()

            decision = controller.decide(
                wheel_power_kw=demand,
                soc=vehicle.soc
            )

            decision_time = (
                time.perf_counter() - start
            ) * 1000

            decision_times.append(
                decision_time
            )

            prediction_time = 0.0

        # -------------------------------------------------
        # COMMANDS
        # -------------------------------------------------

        ice_power = float(
            decision.get(
                "ice_power_kw",
                0.0
            )
        )

        motor_power = float(
            decision.get(
                "motor_power_kw",
                0.0
            )
        )

        regen_power = float(
            decision.get(
                "regen_power_kw",
                0.0
            )
        )

        # -------------------------------------------------
        # VEHICLE STEP
        # -------------------------------------------------

        result = vehicle.step(
            wheel_power_kw=demand,
            ice_power_kw=ice_power,
            motor_power_kw=motor_power,
    
            dt_s=1.0
        )

        actual_wheel = float(
            result.get(
                "actual_wheel_power_kw",
                result.get(
                    "wheel_power_kw",
                    0.0
                )
            )
        )

        fuel = float(
            result.get(
                "fuel_used_l",
                0.0
            )
        )

        regen_actual = float(
            result.get(
                "regen_power_kw",
                regen_power
            )
        )

        mechanical = float(
            result.get(
                "mechanical_braking_kw",
                0.0
            )
        )

        tracking_error = abs(
            demand - actual_wheel
        )

        total_fuel += fuel

        # kW × seconds → kWh
        total_regen += (
            regen_actual / 3600.0
        )

        total_mechanical += (
            mechanical / 3600.0
        )

        tracking_errors.append(
            tracking_error
        )

        records.append({
            "index": idx,
            "cycle_id": row["cycle_id"],
            "time_s": row["time_s"],
            "speed_kmh": speed,
            "wheel_demand_kw": demand,
            "actual_wheel_kw": actual_wheel,
            "ice_power_kw": ice_power,
            "motor_power_kw": motor_power,
            "regen_power_kw": regen_actual,
            "soc": vehicle.soc,
            "fuel_used_l": fuel,
            "tracking_error_kw": tracking_error,
            "prediction_time_ms": prediction_time,
            "decision_time_ms": decision_time,
            "mode": decision.get(
                "mode",
                "UNKNOWN"
            ),
        })

        previous_power = demand
        previous_speed = speed

    result_df = pd.DataFrame(records)

    # -----------------------------------------------------
    # METRICS
    # -----------------------------------------------------

    final_soc = vehicle.soc

    min_soc = result_df["soc"].min()
    max_soc = result_df["soc"].max()

    mean_error = np.mean(
        tracking_errors
    )

    max_error = np.max(
        tracking_errors
    )

    mean_prediction = (
        np.mean(prediction_times)
        if prediction_times
        else 0.0
    )

    mean_decision = np.mean(
        decision_times
    )

    mean_total_compute = (
        mean_prediction +
        mean_decision
    )

    # -----------------------------------------------------
    # PRINT
    # -----------------------------------------------------

    print("=" * 90)
    print(name)
    print("=" * 90)

    print(
        f"Total fuel              : "
        f"{total_fuel:.6f} L"
    )

    print(
        f"Initial SoC             : "
        f"{TARGET_SOC * 100:.2f}%"
    )

    print(
        f"Final SoC               : "
        f"{final_soc * 100:.2f}%"
    )

    print(
        f"SoC deviation           : "
        f"{(final_soc - TARGET_SOC) * 100:+.4f} pp"
    )

    print(
        f"Minimum SoC             : "
        f"{min_soc * 100:.2f}%"
    )

    print(
        f"Maximum SoC             : "
        f"{max_soc * 100:.2f}%"
    )

    print(
        f"Mean tracking error     : "
        f"{mean_error:.6f} kW"
    )

    print(
        f"Maximum tracking error  : "
        f"{max_error:.6f} kW"
    )

    print(
        f"Total regen energy      : "
        f"{total_regen:.6f} kWh"
    )

    print(
        f"Mechanical braking      : "
        f"{total_mechanical:.6f} kWh"
    )

    print(
        f"Mean decision time      : "
        f"{mean_decision:.4f} ms"
    )

    if prediction_times:

        print(
            f"Mean prediction time    : "
            f"{mean_prediction:.4f} ms"
        )

        print(
            f"Mean total compute      : "
            f"{mean_total_compute:.4f} ms"
        )

    print()

    return {
        "name": name,
        "data": result_df,
        "fuel": total_fuel,
        "final_soc": final_soc,
        "min_soc": min_soc,
        "max_soc": max_soc,
        "mean_error": mean_error,
        "max_error": max_error,
        "regen": total_regen,
        "mechanical": total_mechanical,
        "prediction_ms": mean_prediction,
        "decision_ms": mean_decision,
        "total_compute_ms": mean_total_compute,
    }


# ---------------------------------------------------------
# BASELINE
# ---------------------------------------------------------

baseline = run_controller(
    "RULE-BASED EMS V2",
    "baseline"
)


# ---------------------------------------------------------
# NEUROSHIFT
# ---------------------------------------------------------

mpc = run_controller(
    "NEUROSHIFT PREDICTIVE MPC V3",
    "mpc"
)


# ---------------------------------------------------------
# COMPARISON
# ---------------------------------------------------------

print("=" * 90)
print("CHARGE-SUSTAINING COMPARISON")
print("=" * 90)

baseline_soc_error = abs(
    baseline["final_soc"] - TARGET_SOC
)

mpc_soc_error = abs(
    mpc["final_soc"] - TARGET_SOC
)

print(
    f"Baseline final SoC error : "
    f"{baseline_soc_error * 100:.4f} pp"
)

print(
    f"NEUROSHIFT final SoC error: "
    f"{mpc_soc_error * 100:.4f} pp"
)

print()

fuel_difference = (
    mpc["fuel"] -
    baseline["fuel"]
)

fuel_percentage = (
    fuel_difference /
    baseline["fuel"]
) * 100

print(
    f"Raw fuel difference      : "
    f"{fuel_difference:+.6f} L"
)

print(
    f"Raw fuel percentage      : "
    f"{fuel_percentage:+.2f}%"
)

print()

print(
    f"Tracking error change    : "
    f"{mpc['mean_error'] - baseline['mean_error']:+.6f} kW"
)

print(
    f"SoC difference           : "
    f"{(mpc['final_soc'] - baseline['final_soc']) * 100:+.4f} pp"
)

print()

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

os.makedirs(
    os.path.join(
        PROJECT_ROOT,
        "results"
    ),
    exist_ok=True
)

baseline["data"].to_csv(
    os.path.join(
        PROJECT_ROOT,
        "results",
        "charge_sustaining_baseline.csv"
    ),
    index=False
)

mpc["data"].to_csv(
    os.path.join(
        PROJECT_ROOT,
        "results",
        "charge_sustaining_mpc.csv"
    ),
    index=False
)

summary = pd.DataFrame([
    {
        "controller": "Rule-Based EMS V2",
        "fuel_l": baseline["fuel"],
        "initial_soc": TARGET_SOC,
        "final_soc": baseline["final_soc"],
        "soc_deviation": baseline_soc_error,
        "min_soc": baseline["min_soc"],
        "max_soc": baseline["max_soc"],
        "mean_tracking_error_kw": baseline["mean_error"],
        "max_tracking_error_kw": baseline["max_error"],
        "regen_kwh": baseline["regen"],
        "mechanical_braking_kwh": baseline["mechanical"],
        "prediction_ms": baseline["prediction_ms"],
        "decision_ms": baseline["decision_ms"],
        "total_compute_ms": baseline["total_compute_ms"],
    },
    {
        "controller": "NEUROSHIFT Predictive MPC V3",
        "fuel_l": mpc["fuel"],
        "initial_soc": TARGET_SOC,
        "final_soc": mpc["final_soc"],
        "soc_deviation": mpc_soc_error,
        "min_soc": mpc["min_soc"],
        "max_soc": mpc["max_soc"],
        "mean_tracking_error_kw": mpc["mean_error"],
        "max_tracking_error_kw": mpc["max_error"],
        "regen_kwh": mpc["regen"],
        "mechanical_braking_kwh": mpc["mechanical"],
        "prediction_ms": mpc["prediction_ms"],
        "decision_ms": mpc["decision_ms"],
        "total_compute_ms": mpc["total_compute_ms"],
    }
])

summary.to_csv(
    os.path.join(
        PROJECT_ROOT,
        "results",
        "charge_sustaining_summary.csv"
    ),
    index=False
)


# ---------------------------------------------------------
# DONE
# ---------------------------------------------------------

print("=" * 90)
print("RESULT FILES")
print("=" * 90)

print("results/charge_sustaining_baseline.csv")
print("results/charge_sustaining_mpc.csv")
print("results/charge_sustaining_summary.csv")

print("=" * 90)
