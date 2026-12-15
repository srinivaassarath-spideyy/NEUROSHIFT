import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import time
import joblib
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.mpc_ems_v3 import PredictiveMPCEMS_V3


MODEL_PATH = "results/models/neuroshift_constrained_ridge.joblib"
CYCLE_DIR = "data/driving_cycles"

INITIAL_SOC = 0.60
DT = 1.0
BATTERY_CAPACITY_KWH = 1.3

HORIZON_SOC_WEIGHT = 500.0
FUEL_WEIGHT = 100.0
BATTERY_WEIGHT = 1.0
RESERVE_WEIGHT = 0.02
TRACKING_WEIGHT = 10.0

TERMINAL_WEIGHTS = [
    150.0,
    1000.0,
    2000.0,
    3000.0,
    4000.0,
    5000.0,
    6000.0,
    8000.0,
    10000.0,
]


class SweepMPC(PredictiveMPCEMS_V3):

    def __init__(self, terminal_soc_weight):
        super().__init__()
        self.sweep_terminal_soc_weight = terminal_soc_weight

    def _cost(self, simulation, future_peak_kw):

        fuel_cost = (
            simulation["fuel_liters"]
            * FUEL_WEIGHT
        )

        terminal_soc = simulation["terminal_soc"]

        terminal_soc_cost = (
            (terminal_soc - self.target_soc) ** 2
            * self.sweep_terminal_soc_weight
        )

        soc_history = np.asarray(
            simulation["soc_history"],
            dtype=float
        )

        horizon_soc_cost = (
            np.mean(
                (soc_history - self.target_soc) ** 2
            )
            * HORIZON_SOC_WEIGHT
        )

        battery_cost = (
            simulation["battery_kwh"]
            * BATTERY_WEIGHT
        )

        reserve_cost = (
            simulation["battery_kwh"]
            * max(0.0, future_peak_kw - 30.0)
            * RESERVE_WEIGHT
        )

        tracking_cost = (
            simulation["tracking_error"]
            * TRACKING_WEIGHT
        )

        return (
            fuel_cost
            + terminal_soc_cost
            + horizon_soc_cost
            + battery_cost
            + reserve_cost
            + tracking_cost
        )


def load_cycles():

    files = sorted(
        os.path.join(CYCLE_DIR, f)
        for f in os.listdir(CYCLE_DIR)
        if f.endswith(".csv")
    )

    if len(files) != 20:
        raise RuntimeError(
            f"Expected 20 cycle files, found {len(files)}"
        )

    return files


def run_controller(terminal_weight):

    controller = SweepMPC(
        terminal_soc_weight=terminal_weight
    )

    vehicle = HybridPowertrain(
        initial_soc=INITIAL_SOC
    )

    model = joblib.load(MODEL_PATH)

    cycle_files = load_cycles()

    results = []

    previous_power_kw = 0.0

    for cycle_number, cycle_path in enumerate(
        cycle_files,
        start=1
    ):

        df = pd.read_csv(cycle_path)

        for _, row in df.iterrows():

            time_s = float(row["time_s"])
            speed_kmh = float(row["speed_kmh"])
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

            prediction_time_ms = (
                time.perf_counter()
                - prediction_start
            ) * 1000.0

            # IMPORTANT:
            # Use the actual V3 decide() path.
            decision_start = time.perf_counter()

            decision = controller.decide(
                wheel_demand,
                soc_before,
                future_predictions
            )

            decision_time_ms = (
                time.perf_counter()
                - decision_start
            ) * 1000.0

            mode = decision["mode"]

            # -------------------------------------------------
            # BRAKING / REGENERATION
            # -------------------------------------------------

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

                actual_regen = regen_result[
                    "regen_power_kw"
                ]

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

            # -------------------------------------------------
            # IDLE
            # -------------------------------------------------

            elif wheel_demand <= 1.0:

                actual_wheel = 0.0
                actual_regen = 0.0
                mechanical_braking = 0.0
                actual_ice = 0.0
                actual_motor = 0.0
                fuel_used = 0.0

            # -------------------------------------------------
            # PROPULSION
            # -------------------------------------------------

            else:

                propulsion = (
                    vehicle.propulsion_step(
                        decision["ice_power_kw"],
                        decision["motor_power_kw"],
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
                "wheel_power_kw": wheel_demand,
                "actual_ice_kw": actual_ice,
                "actual_motor_kw": actual_motor,
                "actual_wheel_kw": actual_wheel,
                "tracking_error_kw": tracking_error,
                "fuel_used_l": fuel_used,
                "regen_power_kw": actual_regen,
                "mechanical_braking_kw":
                    mechanical_braking,
                "soc_before": soc_before,
                "soc_after": vehicle.soc,
                "mode": mode,
                "prediction_ms":
                    prediction_time_ms,
                "decision_ms":
                    decision_time_ms,
            })

            previous_power_kw = wheel_demand

    results_df = pd.DataFrame(results)

    initial_soc = INITIAL_SOC
    final_soc = vehicle.soc

    raw_fuel = results_df[
        "fuel_used_l"
    ].sum()

    min_soc = results_df[
        "soc_after"
    ].min()

    mean_tracking = results_df[
        "tracking_error_kw"
    ].mean()

    max_tracking = results_df[
        "tracking_error_kw"
    ].max()

    mean_prediction = results_df[
        "prediction_ms"
    ].mean()

    mean_decision = results_df[
        "decision_ms"
    ].mean()

    battery_energy_change = (
        (final_soc - initial_soc)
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
            terminal_weight,
        "fuel_l":
            raw_fuel,
        "final_soc_pct":
            final_soc * 100.0,
        "min_soc_pct":
            min_soc * 100.0,
        "mean_tracking_kw":
            mean_tracking,
        "max_tracking_kw":
            max_tracking,
        "prediction_ms":
            mean_prediction,
        "decision_ms":
            mean_decision,
        "charge_balanced_fuel_l":
            charge_balanced_fuel,
    }


def main():

    print()
    print("=" * 100)
    print(
        "NEUROSHIFT — TRUE V3 TERMINAL SoC WEIGHT SWEEP"
    )
    print("=" * 100)

    all_results = []

    for weight in TERMINAL_WEIGHTS:

        print()
        print(
            f"Running terminal SoC weight = {weight:.0f}..."
        )

        result = run_controller(weight)

        all_results.append(result)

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

    final_df = pd.DataFrame(all_results)

    output_path = (
        "data/neuroshift_true_v3_weight_sweep.csv"
    )

    final_df.to_csv(
        output_path,
        index=False
    )

    print()
    print("=" * 100)
    print("FINAL SWEEP")
    print("=" * 100)

    print(
        final_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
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
