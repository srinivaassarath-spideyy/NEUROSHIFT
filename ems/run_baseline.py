import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from simulation.hybrid_powertrain import HybridPowertrain
from ems.rule_based_ems import RuleBasedEMS


CYCLE_DIR = "data/driving_cycles"
OUTPUT_FILE = "data/multi_cycle_baseline.csv"

INITIAL_SOC = 0.60
DT_S = 1.0


def run_cycle(cycle_path):

    cycle = pd.read_csv(cycle_path)

    vehicle = HybridPowertrain(
        initial_soc=INITIAL_SOC
    )

    controller = RuleBasedEMS()

    records = []

    previous_power = 0.0

    for _, row in cycle.iterrows():

        demand = float(row["wheel_power_kw"])

        soc_before = vehicle.soc

        decision = controller.decide(
            demand,
            soc_before
        )

        ice_command = float(
            decision["ice_power_kw"]
        )

        motor_command = float(
            decision["motor_power_kw"]
        )

        regen_command = float(
            decision.get("regen_power_kw", 0.0)
        )

        if demand < 0:

            regen_request = min(
                abs(demand),
                abs(regen_command),
                vehicle.max_regen_power_kw
            )

            result = vehicle.regenerative_braking(
                -regen_request,
                dt_s=DT_S
            )

            actual_ice = 0.0
            actual_motor = 0.0
            actual_regen = result["regen_power_kw"]
            actual_wheel = result["wheel_power_kw"]
            fuel = result["fuel_used_l"]
            mode = decision["mode"]

        elif demand > 1.0:

            result = vehicle.propulsion_step(
                ice_power_kw=ice_command,
                motor_power_kw=motor_command,
                dt_s=DT_S
            )

            actual_ice = result["ice_power_kw"]
            actual_motor = result["motor_power_kw"]
            actual_regen = 0.0
            actual_wheel = result["wheel_power_kw"]
            fuel = result["fuel_used_l"]
            mode = decision["mode"]

        else:

            actual_ice = 0.0
            actual_motor = 0.0
            actual_regen = 0.0
            actual_wheel = 0.0
            fuel = 0.0
            mode = "IDLE"

        balance_error = actual_wheel - demand

        records.append({
            "time_s": float(row["time_s"]),
            "speed_kmh": float(row["speed_kmh"]),
            "acceleration_ms2": float(row["acceleration_ms2"]),

            "wheel_power_demand_kw": demand,

            "soc_before": soc_before,
            "soc_after": vehicle.soc,

            "ice_power_kw": actual_ice,
            "motor_power_kw": actual_motor,
            "regen_power_kw": actual_regen,

            "actual_wheel_power_kw": actual_wheel,
            "power_balance_error_kw": balance_error,

            "fuel_used_l": fuel,

            "mode": mode
        })

        previous_power = demand

    result_df = pd.DataFrame(records)

    filename = os.path.basename(cycle_path)

    parts = filename.replace(".csv", "").split("_")

    cycle_id = next(
    	int(part)
    	for part in parts
   	if part.isdigit()
    )

    result_df["cycle_id"] = cycle_id
        
    

    result_df["cycle_name"] = os.path.basename(
        cycle_path
    )

    return result_df


def main():

    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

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
            f"No cycle files found in {CYCLE_DIR}"
        )

    print("=" * 70)
    print("NEUROSHIFT RULE-BASED BASELINE")
    print("=" * 70)

    all_results = []

    for cycle_path in cycle_files:

        result = run_cycle(cycle_path)

        all_results.append(result)

        total_fuel = result["fuel_used_l"].sum()
        final_soc = result["soc_after"].iloc[-1]
        total_regen = (
            result["regen_power_kw"].sum()
            * DT_S
            / 3600.0
        )

        mean_balance = (
            result["power_balance_error_kw"]
            .abs()
            .mean()
        )

        print(
            f"{os.path.basename(cycle_path):30s} "
            f"fuel={total_fuel:.6f} L   "
            f"final SoC={final_soc:.4f}   "
            f"regen={total_regen:.4f} kWh   "
            f"MAE={mean_balance:.4f} kW"
        )

    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    combined.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 70)
    print("GLOBAL BASELINE RESULTS")
    print("=" * 70)

    total_fuel = combined["fuel_used_l"].sum()

    total_regen = (
        combined["regen_power_kw"].sum()
        * DT_S
        / 3600.0
    )

    mean_balance = (
        combined["power_balance_error_kw"]
        .abs()
        .mean()
    )

    min_soc = combined["soc_after"].min()
    max_soc = combined["soc_after"].max()

    print(f"Cycles              : {combined['cycle_id'].nunique()}")
    print(f"Total fuel          : {total_fuel:.6f} L")
    print(f"Total regen energy  : {total_regen:.6f} kWh")
    print(f"Minimum SoC         : {min_soc:.4f}")
    print(f"Maximum SoC         : {max_soc:.4f}")
    print(f"Mean balance error  : {mean_balance:.6f} kW")

    first_cycle = combined[
        combined["cycle_id"] ==
        combined["cycle_id"].min()
    ]

    plt.figure(figsize=(12, 5))

    plt.plot(
        first_cycle["time_s"],
        first_cycle["speed_kmh"]
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Speed (km/h)")
    plt.title("NEUROSHIFT Baseline — Speed")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "results/baseline_speed.png",
        dpi=200
    )
    plt.close()

    plt.figure(figsize=(12, 5))

    plt.plot(
        first_cycle["time_s"],
        first_cycle["wheel_power_demand_kw"],
        label="Demand"
    )

    plt.plot(
        first_cycle["time_s"],
        first_cycle["ice_power_kw"],
        label="ICE"
    )

    plt.plot(
        first_cycle["time_s"],
        first_cycle["motor_power_kw"],
        label="Motor"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Power (kW)")
    plt.title("NEUROSHIFT Baseline — Power Split")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "results/baseline_power_split.png",
        dpi=200
    )
    plt.close()

    plt.figure(figsize=(12, 5))

    plt.plot(
        first_cycle["time_s"],
        first_cycle["soc_after"] * 100
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Battery SoC (%)")
    plt.title("NEUROSHIFT Baseline — Battery SoC")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "results/baseline_soc.png",
        dpi=200
    )
    plt.close()

    print("\nSaved:")
    print(f"  {OUTPUT_FILE}")
    print("  results/baseline_speed.png")
    print("  results/baseline_power_split.png")
    print("  results/baseline_soc.png")


if __name__ == "__main__":
    main()
