import os
import time
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.mpc_ems import PredictiveMPCEMS


CYCLE_DIR = "data/driving_cycles"
OUTPUT_FILE = "data/multi_cycle_mpc_predictive.csv"

INITIAL_SOC = 0.60
DT = 1.0


def calculate_wheel_power(speed_kmh, acceleration_ms2):
    """
    Calculate wheel power using the NEUROSHIFT vehicle model.
    """

    mass = 1650.0
    gravity = 9.81
    air_density = 1.225
    drag_coefficient = 0.29
    frontal_area = 2.2
    rolling_coefficient = 0.012

    speed_ms = speed_kmh / 3.6

    f_acc = mass * acceleration_ms2
    f_roll = rolling_coefficient * mass * gravity
    f_aero = (
        0.5
        * air_density
        * drag_coefficient
        * frontal_area
        * speed_ms ** 2
    )

    f_total = f_acc + f_roll + f_aero

    return f_total * speed_ms / 1000.0


def get_future_predictions(model, df, index, soc):
    """
    Build the exact 7-feature input expected by the trained
    Ridge prediction model and generate a 15-second forecast.
    """

    row = df.iloc[index]

    speed = float(row["speed_kmh"])
    acceleration = float(row["acceleration_ms2"])
    wheel_power = float(row["wheel_power_kw"])

    if index > 0:
        previous_power = float(
            df.iloc[index - 1]["wheel_power_kw"]
        )
    else:
        previous_power = wheel_power

    power_change = wheel_power - previous_power

    if index > 0:
        previous_speed = float(
            df.iloc[index - 1]["speed_kmh"]
        )
    else:
        previous_speed = speed

    speed_change = speed - previous_speed

    features = pd.DataFrame(
        [[
            speed,
            acceleration,
            wheel_power,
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

    start = time.perf_counter()

    prediction = model.predict(features)

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000.0

    return (
        prediction[0],
        elapsed_ms,
    )


def main():

    print()
    print("=" * 70)
    print("NEUROSHIFT MPC PREDICTIVE EMS")
    print("=" * 70)

    model_path = (
        "results/models/"
        "neuroshift_constrained_ridge.joblib"
    )

    print("Model :", model_path)
    print("Output:", OUTPUT_FILE)

    import joblib

    model = joblib.load(model_path)

    cycle_files = sorted(
        [
            f
            for f in os.listdir(CYCLE_DIR)
            if f.endswith(".csv")
        ]
    )

    print("Cycles found :", len(cycle_files))
    print()

    all_results = []

    for cycle_file in cycle_files:

        path = os.path.join(
            CYCLE_DIR,
            cycle_file,
        )

        df = pd.read_csv(path)

        if "wheel_power_kw" not in df.columns:

            df["wheel_power_kw"] = [
                calculate_wheel_power(
                    speed,
                    acceleration,
                )
                for speed, acceleration
                in zip(
                    df["speed_kmh"],
                    df["acceleration_ms2"],
                )
            ]

        powertrain = HybridPowertrain(
            initial_soc=INITIAL_SOC
        )

        controller = PredictiveMPCEMS()

        cycle_results = []

        for i in range(len(df)):

            current_power = float(
                df.iloc[i]["wheel_power_kw"]
            )

            future_prediction, inference_ms = (
                get_future_predictions(
                    model,
                    df,
                    i,
                    powertrain.soc,
                )
            )

            decision = controller.decide(
                current_power,
                powertrain.soc,
                future_prediction,
            )

            before_soc = powertrain.soc

            # ------------------------------------------------
            # BRAKING
            # ------------------------------------------------

            if current_power < -1.0:

                regen_request = min(
                    abs(current_power),
                    abs(
                        decision["regen_power_kw"]
                    ),
                    30.0,
                )

                regen_result = (
                    powertrain.regenerative_braking(
                        -regen_request,
                        DT,
                    )
                )

                actual_regen = (
                    regen_result[
                        "battery_charge_power_kw"
                    ]
                )

                mechanical_braking = max(
                    0.0,
                    abs(current_power)
                    - regen_request,
                )

                actual_wheel_power = -(
                    regen_request
                    + mechanical_braking
                )

                fuel_used = 0.0

                ice_power = 0.0
                motor_power = 0.0

            # ------------------------------------------------
            # IDLE
            # ------------------------------------------------

            elif current_power <= 1.0:

                ice_power = 0.0
                motor_power = 0.0
                actual_regen = 0.0
                mechanical_braking = 0.0
                actual_wheel_power = 0.0
                fuel_used = 0.0

            # ------------------------------------------------
            # PROPULSION
            # ------------------------------------------------

            else:

                propulsion = (
                    powertrain.propulsion_step(
                        decision["ice_power_kw"],
                        decision["motor_power_kw"],
                        DT,
                    )
                )

                ice_power = propulsion[
                    "ice_power_kw"
                ]

                motor_power = propulsion[
                    "motor_power_kw"
                ]

                actual_wheel_power = propulsion[
                    "wheel_power_kw"
                ]

                fuel_used = propulsion[
                    "fuel_used_l"
                ]

                actual_regen = 0.0
                mechanical_braking = 0.0

            balance_error = (
                abs(current_power)
                - abs(actual_wheel_power)
            )

            if current_power >= 0:
                balance_error = (
                    current_power
                    - actual_wheel_power
                )
            else:
                balance_error = (
                    abs(current_power)
                    - (
                        abs(actual_wheel_power)
                    )
                )

            cycle_results.append(
                {
                    "cycle": cycle_file,
                    "time_s": float(
                        df.iloc[i]["time_s"]
                    ),
                    "wheel_power_kw": current_power,
                    "ice_power_kw": ice_power,
                    "motor_power_kw": motor_power,
                    "actual_regen_power_kw": actual_regen,
                    "mechanical_braking_kw": mechanical_braking,
                    "fuel_used_l": fuel_used,
                    "soc_before": before_soc,
                    "soc_after": powertrain.soc,
                    "balance_error_kw": balance_error,
                    "mode": decision["mode"],
                    "predicted_peak_kw": decision[
                        "predicted_peak_kw"
                    ],
                    "predicted_min_kw": decision[
                        "predicted_min_kw"
                    ],
                    "mpc_cost": decision["cost"],
                    "ridge_inference_ms": inference_ms,
                }
            )

        cycle_df = pd.DataFrame(
            cycle_results
        )

        all_results.append(cycle_df)

        print(
            f"{cycle_file:<28} "
            f"fuel={cycle_df.fuel_used_l.sum():.6f} L "
            f"SoC={cycle_df.soc_after.iloc[-1]:.4f} "
            f"regen={cycle_df.actual_regen_power_kw.sum()/3600:.4f} kWh "
            f"MAE={cycle_df.balance_error_kw.abs().mean():.4f} kW"
        )

    final_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    os.makedirs(
        "data",
        exist_ok=True,
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print("=" * 70)
    print("NEUROSHIFT MPC RESULTS")
    print("=" * 70)

    print(
        f"Cycles                  : "
        f"{len(cycle_files)}"
    )

    print(
        f"Total fuel              : "
        f"{final_df.fuel_used_l.sum():.6f} L"
    )

    print(
        f"Min SoC                 : "
        f"{final_df.soc_after.min()*100:.2f}%"
    )

    print(
        f"Max SoC                 : "
        f"{final_df.soc_after.max()*100:.2f}%"
    )

    print(
        f"Mean tracking error     : "
        f"{final_df.balance_error_kw.abs().mean():.6f} kW"
    )

    print(
        f"Max tracking error      : "
        f"{final_df.balance_error_kw.abs().max():.6f} kW"
    )

    print(
        f"Total regen energy      : "
        f"{final_df.actual_regen_power_kw.sum()/3600:.6f} kWh"
    )

    print(
        f"Total mechanical brake  : "
        f"{final_df.mechanical_braking_kw.sum()/3600:.6f} kWh"
    )

    print(
        f"Mean Ridge inference    : "
        f"{final_df.ridge_inference_ms.mean():.4f} ms"
    )

    print(
        f"Prediction minimum      : "
        f"{final_df.predicted_min_kw.min():.2f} kW"
    )

    print(
        f"Prediction maximum      : "
        f"{final_df.predicted_peak_kw.max():.2f} kW"
    )

    print()
    print("MODE DISTRIBUTION")

    print(
        final_df["mode"].value_counts()
    )

    print()
    print("OUTPUT")
    print(
        f"Saved to                : "
        f"{OUTPUT_FILE}"
    )

    print()
    print(
        "MPC PREDICTIVE SIMULATION COMPLETE"
    )


if __name__ == "__main__":
    main()
