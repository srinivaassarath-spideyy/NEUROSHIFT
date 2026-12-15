import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

import os
import time
import joblib
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.mpc_ems_v5 import PredictiveMPCEMS_V5


MODEL_PATH = (
    "results/models/"
    "neuroshift_constrained_ridge.joblib"
)

CYCLE_DIR = "data/driving_cycles"

INITIAL_SOC = 0.60
TARGET_SOC = 0.60
DT = 1.0

BATTERY_CAPACITY_KWH = 1.3

WEIGHTS = [
    100000.0,
    250000.0,
    500000.0,
    1000000.0,
    2000000.0,
    5000000.0,
]


def load_cycles():

    files = sorted(
        os.path.join(
            CYCLE_DIR,
            f
        )
        for f in os.listdir(CYCLE_DIR)
        if f.endswith(".csv")
    )

    if len(files) != 20:
        raise RuntimeError(
            f"Expected 20 cycle files, "
            f"found {len(files)}"
        )

    return files


def run(weight):

    controller = PredictiveMPCEMS_V5(
        target_soc=TARGET_SOC,
        terminal_soc_weight=weight,
        horizon_soc_weight=500.0,
        fuel_weight=100.0,
        battery_weight=1.0,
        reserve_weight=0.02,
        tracking_weight=10.0,
    )

    vehicle = HybridPowertrain(
        initial_soc=INITIAL_SOC
    )

    model = joblib.load(MODEL_PATH)

    results = []

    previous_power_kw = 0.0

    for cycle_number, cycle_path in enumerate(
        load_cycles(),
        start=1
    ):

        df = pd.read_csv(cycle_path)

        for _, row in df.iterrows():

            time_s = float(row["time_s"])

            speed_kmh = float(
                row["speed_kmh"]
            )

            acceleration_ms2 = float(
                row["acceleration_ms2"]
            )

            wheel_demand = float(
                row["wheel_power_kw"]
            )

            soc_before = vehicle.soc

            history = pd.DataFrame({
                "speed_kmh": [speed_kmh],
                "acceleration_ms2": [
                    acceleration_ms2
                ],
                "wheel_power_kw": [
                    wheel_demand
                ],
                "previous_power_kw": [
                    previous_power_kw
                ],
                "power_change_kw": [
                    wheel_demand
                    - previous_power_kw
                ],
                "speed_change_kmh": [0.0],
                "soc_before": [soc_before],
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

            prediction_ms = (
                time.perf_counter()
                - prediction_start
            ) * 1000.0

            decision_start = time.perf_counter()

            decision = controller.decide(
                wheel_demand,
                soc_before,
                future_predictions
            )

            decision_ms = (
                time.perf_counter()
                - decision_start
            ) * 1000.0

            mode = decision["mode"]

            # ================================================
            # REGENERATION
            # ================================================

            if wheel_demand < -1.0:

                regen_request = min(
                    abs(wheel_demand),
                    abs(
                        decision.get(
                            "regen_power_kw",
                            0.0
                        )
                    ),
                    30.0
                )

                regen_result = (
                    vehicle.regenerative_braking(
                        -regen_request,
                        DT
                    )
                )

                actual_regen = (
                    regen_result[
                        "regen_power_kw"
                    ]
                )

                mechanical_braking = max(
                    0.0,
                    abs(wheel_demand)
                    - actual_regen
                )

                actual_wheel = -(
                    actual_regen
                    + mechanical_braking
                )

                actual_ice = 0.0
                actual_motor = 0.0
                fuel_used = 0.0

            # ================================================
            # IDLE
            # ================================================

            elif wheel_demand <= 1.0:

                actual_wheel = 0.0
                actual_regen = 0.0
                mechanical_braking = 0.0
                actual_ice = 0.0
                actual_motor = 0.0
                fuel_used = 0.0

            # ================================================
            # PROPULSION
            # ================================================

            else:

                propulsion = (
                    vehicle.propulsion_step(
                        decision[
                            "ice_power_kw"
                        ],
                        decision[
                            "motor_power_kw"
                        ],
                        DT
                    )
                )

                actual_ice = propulsion[
                    "ice_power_kw"
                ]

                actual_motor = propulsion[
                    "motor_power_kw"
                ]

                actual_wheel = propulsion[
                    "wheel_power_kw"
                ]

                fuel_used = propulsion[
                    "fuel_used_l"
                ]

                actual_regen = 0.0
                mechanical_braking = 0.0

            tracking_error = abs(
                wheel_demand
                - actual_wheel
            )

            results.append({
                "cycle": cycle_number,
                "time_s": time_s,
                "wheel_power_kw":
                    wheel_demand,
                "actual_wheel_kw":
                    actual_wheel,
                "actual_ice_kw":
                    actual_ice,
                "actual_motor_kw":
                    actual_motor,
                "tracking_error_kw":
                    tracking_error,
                "fuel_used_l":
                    fuel_used,
                "regen_power_kw":
                    actual_regen,
                "mechanical_braking_kw":
                    mechanical_braking,
                "soc_before":
                    soc_before,
                "soc_after":
                    vehicle.soc,
                "mode":
                    mode,
                "prediction_ms":
                    prediction_ms,
                "decision_ms":
                    decision_ms,
                "terminal_soc_prediction":
                    decision.get(
                        "terminal_soc_prediction",
                        np.nan
                    ),
            })

            previous_power_kw = wheel_demand

    result_df = pd.DataFrame(results)

    final_soc = vehicle.soc

    raw_fuel = result_df[
        "fuel_used_l"
    ].sum()

    min_soc = result_df[
        "soc_after"
    ].min()

    mean_tracking = result_df[
        "tracking_error_kw"
    ].mean()

    max_tracking = result_df[
        "tracking_error_kw"
    ].max()

    prediction_ms = result_df[
        "prediction_ms"
    ].mean()

    decision_ms = result_df[
        "decision_ms"
    ].mean()

    final_soc_error = abs(
        final_soc
        - TARGET_SOC
    )

    battery_energy_change = (
        (final_soc - INITIAL_SOC)
        * BATTERY_CAPACITY_KWH
    )

    fuel_equivalent = (
        battery_energy_change
        / (9.7 * 0.32)
    )

    charge_balanced_fuel = (
        raw_fuel
        - fuel_equivalent
    )

    return {
        "terminal_soc_weight":
            weight,

        "fuel_l":
            raw_fuel,

        "final_soc_pct":
            final_soc * 100.0,

        "min_soc_pct":
            min_soc * 100.0,

        "final_soc_error_pp":
            final_soc_error * 100.0,

        "mean_tracking_kw":
            mean_tracking,

        "max_tracking_kw":
            max_tracking,

        "prediction_ms":
            prediction_ms,

        "decision_ms":
            decision_ms,

        "charge_balanced_fuel_l":
            charge_balanced_fuel,
    }


def main():

    print()
    print("=" * 100)
    print(
        "NEUROSHIFT V5 — CHARGE-SUSTAINING WEIGHT SWEEP"
    )
    print("=" * 100)

    results = []

    for weight in WEIGHTS:

        print()
        print(
            f"Running terminal SoC weight "
            f"= {weight:.0f}..."
        )

        result = run(weight)

        results.append(result)

        print(
            f"  fuel              : "
            f"{result['fuel_l']:.6f} L"
        )

        print(
            f"  final SoC          : "
            f"{result['final_soc_pct']:.3f}%"
        )

        print(
            f"  min SoC            : "
            f"{result['min_soc_pct']:.3f}%"
        )

        print(
            f"  final SoC error     : "
            f"{result['final_soc_error_pp']:.3f} pp"
        )

        print(
            f"  charge-balanced    : "
            f"{result['charge_balanced_fuel_l']:.6f} L"
        )

        print(
            f"  mean tracking      : "
            f"{result['mean_tracking_kw']:.6f} kW"
        )

        print(
            f"  max tracking       : "
            f"{result['max_tracking_kw']:.6f} kW"
        )

    output = pd.DataFrame(results)

    output_path = (
        "data/neuroshift_v5_weight_sweep.csv"
    )

    output.to_csv(
        output_path,
        index=False
    )

    print()
    print("=" * 100)
    print("FINAL V5 SWEEP")
    print("=" * 100)

    print(
        output.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}"
        )
    )

    print()
    print(
        f"SAVED: {output_path}"
    )

    print()
    print("=" * 100)


if __name__ == "__main__":
    main()
