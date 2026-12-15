import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import os
import glob
import time

import pandas as pd

from ems.rule_based_ems_v2 import RuleBasedEMS_V2
from simulation.hybrid_powertrain import HybridPowertrain


CYCLE_DIR = "data/driving_cycles"
OUTPUT_FILE = "data/multi_cycle_baseline_v2.csv"

INITIAL_SOC = 0.60
DT = 1.0


def run_cycle(cycle_path):

    df = pd.read_csv(cycle_path)

    controller = RuleBasedEMS_V2()

    vehicle = HybridPowertrain(
        initial_soc=INITIAL_SOC
    )

    results = []

    for _, row in df.iterrows():

        time_s = float(row["time_s"])
        speed_kmh = float(row["speed_kmh"])
        acceleration_ms2 = float(row["acceleration_ms2"])

        if "wheel_power_kw" in row:
            wheel_demand = float(row["wheel_power_kw"])

        elif "wheel_power_demand_kw" in row:
            wheel_demand = float(row["wheel_power_demand_kw"])

        else:
            raise ValueError(
                "No wheel power column found in driving-cycle file."
            )

        soc_before = vehicle.soc

        decision_start = time.perf_counter()

        decision = controller.decide(
            wheel_demand,
            soc_before
        )

        decision_time_ms = (
            time.perf_counter() - decision_start
        ) * 1000.0

        mode = decision["mode"]

        # -------------------------------------------------
        # REGENERATIVE BRAKING
        # -------------------------------------------------

        if wheel_demand < -1.0:

            regen_request = min(
                abs(wheel_demand),
                abs(decision["regen_power_kw"]),
                controller.max_regen_kw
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
                actual_regen + mechanical_braking
            )

            tracking_error = abs(
                abs(wheel_demand)
                - (actual_regen + mechanical_braking)
            )

            actual_ice = 0.0
            actual_motor = 0.0
            fuel_used = 0.0

        # -------------------------------------------------
        # IDLE
        # -------------------------------------------------

        elif wheel_demand <= 1.0:

            actual_wheel = 0.0

            actual_ice = 0.0
            actual_motor = 0.0
            actual_regen = 0.0
            mechanical_braking = 0.0
            fuel_used = 0.0

            tracking_error = abs(wheel_demand)

        # -------------------------------------------------
        # PROPULSION
        # -------------------------------------------------

        else:

            propulsion = vehicle.propulsion_step(
                decision["ice_power_kw"],
                decision["motor_power_kw"],
                DT
            )

            actual_ice = propulsion["ice_power_kw"]
            actual_motor = propulsion["motor_power_kw"]

            actual_wheel = propulsion["wheel_power_kw"]

            actual_regen = 0.0
            mechanical_braking = 0.0

            fuel_used = propulsion["fuel_used_l"]

            tracking_error = abs(
                wheel_demand - actual_wheel
            )

        soc_after = vehicle.soc

        results.append({

            "cycle": 0,
            "filename": os.path.basename(cycle_path),

            "time_s": time_s,
            "speed_kmh": speed_kmh,
            "acceleration_ms2": acceleration_ms2,

            "wheel_power_kw": wheel_demand,

            "ice_command_kw": decision["ice_power_kw"],
            "motor_command_kw": decision["motor_power_kw"],
            "regen_command_kw": decision["regen_power_kw"],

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

            "decision_time_ms": decision_time_ms,

        })

    return pd.DataFrame(results)


def main():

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
            f"No CSV files found in {CYCLE_DIR}"
        )

    all_results = []

    print()
    print("=" * 100)
    print("NEUROSHIFT — FAIR BASELINE V2")
    print("=" * 100)

    for cycle_number, cycle_path in enumerate(
        cycle_files,
        start=1
    ):

        result = run_cycle(cycle_path)

        result["cycle"] = cycle_number

        all_results.append(result)

        fuel = result["fuel_used_l"].sum()

        final_soc = result["soc_after"].iloc[-1]

        regen = (
            result["regen_power_kw"].sum()
            / 3600.0
        )

        mae = result["tracking_error_kw"].mean()

        print(
            f"{os.path.basename(cycle_path):<28}"
            f"fuel={fuel:.6f} L "
            f"final SoC={final_soc:.4f} "
            f"regen={regen:.4f} kWh "
            f"MAE={mae:.4f} kW"
        )

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("=" * 100)
    print("GLOBAL RESULTS")
    print("=" * 100)

    print(
        f"Cycles                  : "
        f"{combined['cycle'].nunique()}"
    )

    print(
        f"Total fuel              : "
        f"{combined['fuel_used_l'].sum():.6f} L"
    )

    print(
        f"Minimum SoC             : "
        f"{combined['soc_after'].min()*100:.2f}%"
    )

    print(
        f"Maximum SoC             : "
        f"{combined['soc_after'].max()*100:.2f}%"
    )

    print(
        f"Mean tracking error     : "
        f"{combined['tracking_error_kw'].mean():.6f} kW"
    )

    print(
        f"Maximum tracking error  : "
        f"{combined['tracking_error_kw'].max():.6f} kW"
    )

    print(
        f"Total regen energy      : "
        f"{combined['regen_power_kw'].sum()/3600:.6f} kWh"
    )

    print(
        f"Mean decision time      : "
        f"{combined['decision_time_ms'].mean():.4f} ms"
    )

    print()
    print(
        f"Saved                   : "
        f"{OUTPUT_FILE}"
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
