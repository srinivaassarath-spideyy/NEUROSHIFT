import os
import glob
import time

import joblib
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.predictive_ems import PredictiveEMS


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "results/models/neuroshift_rf.joblib"

CYCLE_DIR = "data/driving_cycles"

OUTPUT_FILE = "data/multi_cycle_predictive.csv"

DT = 1.0

INITIAL_SOC = 0.60


# ============================================================
# FEATURE BUILDER
# ============================================================

def build_features(cycle_df, index, soc):
    """
    Build prediction features using only information available
    at the current instant.

    Features:
        1. speed
        2. acceleration
        3. current power
        4. previous power
        5. power change
        6. speed change
        7. current SoC
    """

    row = cycle_df.iloc[index]

    speed = float(row["speed_kmh"])

    acceleration = float(row["acceleration_ms2"])

    current_power = float(row["wheel_power_kW"])

    if index > 0:
        previous_power = float(
            cycle_df.iloc[index - 1]["wheel_power_kW"]
        )

        previous_speed = float(
            cycle_df.iloc[index - 1]["speed_kmh"]
        )
    else:
        previous_power = current_power
        previous_speed = speed

    power_change = current_power - previous_power

    speed_change = speed - previous_speed

    features = pd.DataFrame(
        [[
            speed,
            acceleration,
            current_power,
            previous_power,
            power_change,
            speed_change,
            soc,
        ]],
        columns=[
            "speed_kmh",
            "acceleration_ms2",
            "wheel_power_kw",
            "previous_power_kw",
            "power_change_kw",
            "speed_change_kmh",
            "soc_before",
        ],
    )

    return features


# ============================================================
# MAIN SIMULATION
# ============================================================

def run_predictive_simulation():

    print()
    print("=" * 70)
    print("NEUROSHIFT PREDICTIVE EMS")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    print()
    print("Loading prediction model...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Prediction model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")
    print(f"Model path: {MODEL_PATH}")

    # --------------------------------------------------------
    # FIND DRIVING CYCLES
    # --------------------------------------------------------

    cycle_files = sorted(
        glob.glob(
            os.path.join(
                CYCLE_DIR,
                "*.csv"
            )
        )
    )

    if not cycle_files:
        raise FileNotFoundError(
            f"No driving cycles found in {CYCLE_DIR}"
        )

    print()
    print(f"Driving cycles found: {len(cycle_files)}")

    # --------------------------------------------------------
    # STORAGE
    # --------------------------------------------------------

    all_results = []

    # ========================================================
    # PROCESS EACH CYCLE
    # ========================================================

    for cycle_number, cycle_file in enumerate(
        cycle_files,
        start=1
    ):

        cycle_name = os.path.basename(cycle_file)

        print()
        print("-" * 70)
        print(
            f"Cycle {cycle_number}/{len(cycle_files)}: "
            f"{cycle_name}"
        )
        print("-" * 70)

        # ----------------------------------------------------
        # LOAD DATA
        # ----------------------------------------------------

        cycle_df = pd.read_csv(cycle_file)

        required_columns = [
            "time_s",
            "speed_kmh",
            "acceleration_ms2",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in cycle_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {cycle_name}: "
                f"{missing_columns}"
            )

        # ----------------------------------------------------
        # CALCULATE WHEEL POWER
        # ----------------------------------------------------
        # Driving-cycle CSV files contain speed and acceleration.
        # Wheel power is calculated here so the predictive runner
        # does not depend on a pre-generated power column.

        if "wheel_power_kW" not in cycle_df.columns:

            vehicle_model = HybridPowertrain()

            wheel_power_values = []

            for _, cycle_row in cycle_df.iterrows():

                speed_ms = (
                    float(cycle_row["speed_kmh"])
                    / 3.6
                )

                acceleration = float(
                    cycle_row["acceleration_ms2"]
                )

                mass = 1650.0
                gravity = 9.81
                air_density = 1.225
                drag_coefficient = 0.29
                frontal_area = 2.2
                rolling_coefficient = 0.012

                force_acceleration = (
                    mass * acceleration
                )

                force_rolling = (
                    mass
                    * gravity
                    * rolling_coefficient
                )

                force_aero = (
                    0.5
                    * air_density
                    * drag_coefficient
                    * frontal_area
                    * speed_ms
                    * speed_ms
                )

                total_force = (
                    force_acceleration
                    + force_rolling
                    + force_aero
                )

                wheel_power_kw = (
                    total_force
                    * speed_ms
                    / 1000.0
                )

                wheel_power_values.append(
                    wheel_power_kw
                )

            cycle_df["wheel_power_kW"] = (
                wheel_power_values
            )

        cycle_df["wheel_power_kW"] = (
            pd.to_numeric(
                cycle_df["wheel_power_kW"],
                errors="coerce",
            )
            .fillna(0.0)
        )

        # ----------------------------------------------------
        # CREATE VEHICLE + EMS
        # ----------------------------------------------------

        vehicle = HybridPowertrain(
            ice_max_power_kw=100.0,
            motor_max_power_kw=45.0,
            battery_capacity_kwh=1.3,
            initial_soc=INITIAL_SOC,
        )

        predictive_ems = PredictiveEMS(
            motor_max_kw=45.0,
            ice_max_kw=100.0,
            prediction_horizon=15,
        )

        cycle_results = []

        # ----------------------------------------------------
        # CYCLE METRICS
        # ----------------------------------------------------

        cycle_fuel = 0.0

        cycle_regen_energy = 0.0

        cycle_mechanical_braking_energy = 0.0

        cycle_errors = []

        cycle_predictions = []

        # ====================================================
        # TIMESTEP LOOP
        # ====================================================

        for index in range(len(cycle_df)):

            row = cycle_df.iloc[index]

            time_s = float(row["time_s"])

            speed_kmh = float(row["speed_kmh"])

            acceleration_ms2 = float(
                row["acceleration_ms2"]
            )

            current_power = float(
                row["wheel_power_kW"]
            )

            soc_before = float(vehicle.soc)

            # ------------------------------------------------
            # BUILD CURRENT-ONLY FEATURES
            # ------------------------------------------------

            features = build_features(
                cycle_df,
                index,
                soc_before,
            )

            # ------------------------------------------------
            # PREDICT NEXT 15 SECONDS
            # ------------------------------------------------

            prediction_start = time.perf_counter()

            predicted_power = model.predict(
                features
            )[0]

            prediction_time_ms = (
                time.perf_counter()
                - prediction_start
            ) * 1000.0

            predicted_power = np.asarray(
                predicted_power,
                dtype=float,
            )

            # Safety cleanup
            predicted_power = np.nan_to_num(
                predicted_power,
                nan=0.0,
                posinf=100.0,
                neginf=-100.0,
            )

            predicted_peak = (
                float(np.max(predicted_power))
                if len(predicted_power) > 0
                else 0.0
            )

            predicted_min = (
                float(np.min(predicted_power))
                if len(predicted_power) > 0
                else 0.0
            )

            predicted_average = (
                float(
                    np.mean(
                        np.maximum(
                            predicted_power,
                            0.0,
                        )
                    )
                )
                if len(predicted_power) > 0
                else 0.0
            )

            if predicted_peak >= 40.0:
                future_risk = "HIGH_DEMAND"

            elif predicted_peak >= 25.0:
                future_risk = "MEDIUM_DEMAND"

            else:
                future_risk = "LOW_DEMAND"

            # ------------------------------------------------
            # PREDICTIVE EMS DECISION
            # ------------------------------------------------

            decision = predictive_ems.decide(
                wheel_power_kw=current_power,
                soc=soc_before,
                future_predictions=predicted_power,
            )

            ice_command = float(
                decision.get(
                    "ice_power_kw",
                    0.0,
                )
            )

            motor_command = float(
                decision.get(
                    "motor_power_kw",
                    0.0,
                )
            )

            regen_command = float(
                decision.get(
                    "regen_power_kw",
                    0.0,
                )
            )

            mode = decision.get(
                "mode",
                "UNKNOWN",
            )

            # ------------------------------------------------
            # POWERTRAIN STEP
            # ------------------------------------------------

            if current_power < -1.0:

                # Requested braking power
                braking_demand = abs(
                    current_power
                )

                # Regen is limited by:
                # 1. current braking demand
                # 2. EMS command
                # 3. physical regen limit
                regen_request = min(
                    braking_demand,
                    abs(regen_command),
                    30.0,
                )

                result = vehicle.regenerative_braking(
                    -regen_request,
                    dt_s=DT,
                )

                actual_regen_power = float(
                    result.get(
                        "regen_power_kw",
                        regen_request,
                    )
                )

                # Remaining braking is mechanical braking.
                mechanical_braking_power = max(
                    0.0,
                    braking_demand
                    - actual_regen_power,
                )

                actual_wheel_power = -(
                    actual_regen_power
                    + mechanical_braking_power
                )

                power_balance_error = (
                    abs(current_power)
                    - (
                        actual_regen_power
                        + mechanical_braking_power
                    )
                )

                fuel_used = 0.0

                actual_ice_power = 0.0

                actual_motor_power = 0.0

            elif current_power <= 1.0:

                result = vehicle.step(
                    wheel_power_kw=0.0,
                    dt_s=DT,
                )

                actual_wheel_power = float(
                    result.get(
                        "wheel_power_kw",
                        0.0,
                    )
                )

                actual_regen_power = 0.0

                mechanical_braking_power = 0.0

                power_balance_error = (
                    current_power
                    - actual_wheel_power
                )

                fuel_used = float(
                    result.get(
                        "fuel_used_l",
                        0.0,
                    )
                )

                actual_ice_power = float(
                    result.get(
                        "ice_power_kw",
                        0.0,
                    )
                )

                actual_motor_power = float(
                    result.get(
                        "motor_power_kw",
                        0.0,
                    )
                )

            else:

                result = vehicle.propulsion_step(
                    ice_power_kw=ice_command,
                    motor_power_kw=motor_command,
                    dt_s=DT,
                )

                actual_wheel_power = float(
                    result.get(
                        "wheel_power_kw",
                        0.0,
                    )
                )

                actual_regen_power = 0.0

                mechanical_braking_power = 0.0

                power_balance_error = (
                    current_power
                    - actual_wheel_power
                )

                fuel_used = float(
                    result.get(
                        "fuel_used_l",
                        0.0,
                    )
                )

                actual_ice_power = float(
                    result.get(
                        "ice_power_kw",
                        0.0,
                    )
                )

                actual_motor_power = float(
                    result.get(
                        "motor_power_kw",
                        0.0,
                    )
                )

            # ------------------------------------------------
            # SOC
            # ------------------------------------------------

            soc_after = float(vehicle.soc)

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            absolute_error = abs(
                power_balance_error
            )

            cycle_errors.append(
                absolute_error
            )

            cycle_fuel += fuel_used

            cycle_regen_energy += (
                actual_regen_power
                * DT
                / 3600.0
            )

            cycle_mechanical_braking_energy += (
                mechanical_braking_power
                * DT
                / 3600.0
            )

            cycle_predictions.extend(
                predicted_power.tolist()
            )

            # ------------------------------------------------
            # STORE RESULT
            # ------------------------------------------------

            cycle_results.append(
                {
                    "cycle_id": cycle_number,
                    "cycle_file": cycle_name,
                    "time_s": time_s,
                    "speed_kmh": speed_kmh,
                    "acceleration_ms2": acceleration_ms2,
                    "wheel_power_demand_kw": current_power,
                    "soc_before": soc_before,
                    "soc_after": soc_after,
                    "predicted_peak_kw": predicted_peak,
                    "predicted_min_kw": predicted_min,
                    "predicted_average_kw": predicted_average,
                    "predicted_t1_kw": (
                        float(predicted_power[0])
                        if len(predicted_power) >= 1
                        else 0.0
                    ),
                    "predicted_t15_kw": (
                        float(predicted_power[14])
                        if len(predicted_power) >= 15
                        else float(
                            predicted_power[-1]
                        )
                        if len(predicted_power) > 0
                        else 0.0
                    ),
                    "future_risk": future_risk,
                    "mode": mode,
                    "ice_command_kw": ice_command,
                    "motor_command_kw": motor_command,
                    "regen_command_kw": regen_command,
                    "actual_ice_power_kw": actual_ice_power,
                    "actual_motor_power_kw": actual_motor_power,
                    "actual_regen_power_kw": actual_regen_power,
                    "mechanical_braking_power_kw": (
                        mechanical_braking_power
                    ),
                    "actual_wheel_power_kw": (
                        actual_wheel_power
                    ),
                    "power_balance_error_kw": (
                        power_balance_error
                    ),
                    "fuel_used_l": fuel_used,
                    "prediction_inference_ms": (
                        prediction_time_ms
                    ),
                }
            )

        # ====================================================
        # CYCLE SUMMARY
        # ====================================================

        cycle_results_df = pd.DataFrame(
            cycle_results
        )

        all_results.extend(
            cycle_results
        )

        final_soc = float(
            vehicle.soc
        )

        mean_abs_error = (
            float(
                np.mean(cycle_errors)
            )
            if cycle_errors
            else 0.0
        )

        max_abs_error = (
            float(
                np.max(cycle_errors)
            )
            if cycle_errors
            else 0.0
        )

        minimum_prediction = (
            float(
                np.min(cycle_predictions)
            )
            if cycle_predictions
            else 0.0
        )

        maximum_prediction = (
            float(
                np.max(cycle_predictions)
            )
            if cycle_predictions
            else 0.0
        )

        print(
            f"{cycle_name:25s} "
            f"Fuel={cycle_fuel:.6f} L   "
            f"Final SoC={final_soc * 100:.2f}%   "
            f"Regen={cycle_regen_energy:.4f} kWh   "
            f"MechBrake={cycle_mechanical_braking_energy:.4f} kWh   "
            f"MAE={mean_abs_error:.6f} kW"
        )

        print(
            f"    Max tracking error: "
            f"{max_abs_error:.6f} kW"
        )

        print(
            f"    Prediction range: "
            f"{minimum_prediction:.2f} "
            f"-> "
            f"{maximum_prediction:.2f} kW"
        )

    # ========================================================
    # GLOBAL DATAFRAME
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    total_fuel = float(
        results_df["fuel_used_l"].sum()
    )

    total_regen_kwh = (
        results_df[
            "actual_regen_power_kw"
        ].sum()
        * DT
        / 3600.0
    )

    total_mechanical_braking_kwh = (
        results_df[
            "mechanical_braking_power_kw"
        ].sum()
        * DT
        / 3600.0
    )

    minimum_soc = float(
        results_df["soc_after"].min()
    )

    maximum_soc = float(
        results_df["soc_after"].max()
    )

    mean_balance_error = float(
        results_df[
            "power_balance_error_kw"
        ].abs().mean()
    )

    max_balance_error = float(
        results_df[
            "power_balance_error_kw"
        ].abs().max()
    )

    minimum_prediction = float(
        results_df[
            "predicted_min_kw"
        ].min()
    )

    maximum_prediction = float(
        results_df[
            "predicted_peak_kw"
        ].max()
    )

    mean_inference_time = float(
        results_df[
            "prediction_inference_ms"
        ].mean()
    )

    # ========================================================
    # GLOBAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("NEUROSHIFT PREDICTIVE EMS - GLOBAL RESULTS")
    print("=" * 70)

    print(
        f"Cycles                    : "
        f"{results_df['cycle_id'].nunique()}"
    )

    print(
        f"Total fuel consumption    : "
        f"{total_fuel:.6f} L"
    )

    print(
        f"Total regenerative energy : "
        f"{total_regen_kwh:.6f} kWh"
    )

    print(
        f"Mechanical braking energy : "
        f"{total_mechanical_braking_kwh:.6f} kWh"
    )

    print(
        f"Minimum SoC               : "
        f"{minimum_soc * 100:.2f}%"
    )

    print(
        f"Maximum SoC               : "
        f"{maximum_soc * 100:.2f}%"
    )

    print(
        f"Mean power tracking error : "
        f"{mean_balance_error:.6f} kW"
    )

    print(
        f"Maximum tracking error    : "
        f"{max_balance_error:.6f} kW"
    )

    print(
        f"Prediction range          : "
        f"{minimum_prediction:.2f} "
        f"-> "
        f"{maximum_prediction:.2f} kW"
    )

    print(
        f"Mean RF inference time    : "
        f"{mean_inference_time:.4f} ms"
    )

    print()
    print(
        f"Saved results to: "
        f"{OUTPUT_FILE}"
    )

    print("=" * 70)
    print("PREDICTIVE SIMULATION COMPLETE")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_predictive_simulation()