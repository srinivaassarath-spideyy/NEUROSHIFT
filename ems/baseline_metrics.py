import json
import pandas as pd


def main():

    print("========================================")
    print("      NEUROSHIFT BASELINE METRICS")
    print("========================================")

    df = pd.read_csv("results/baseline_results.csv")

    dt = 1.0  # simulation timestep in seconds

    # Energy calculations
    fuel_used_l = df["fuel_used_l"].sum()

    ice_energy_kwh = (
        df["ice_power_kw"].sum() * dt / 3600
    )

    motor_energy_kwh = (
        df["motor_power_kw"].sum() * dt / 3600
    )

    regen_energy_kwh = (
        df["regen_power_kw"].sum() * dt / 3600
    )

    # Battery statistics
    initial_soc = df["soc"].iloc[0]
    final_soc = df["soc"].iloc[-1]
    minimum_soc = df["soc"].min()
    maximum_soc = df["soc"].max()

    # Drive-cycle statistics
    max_speed = df["speed_kmh"].max()
    max_demand = df["power_demand_kw"].max()
    minimum_demand = df["power_demand_kw"].min()

    # Operating modes
    mode_counts = df["mode"].value_counts().to_dict()

    metrics = {
        "simulation_time_s": float(df["time_s"].iloc[-1]),
        "fuel_used_l": float(fuel_used_l),

        "initial_soc": float(initial_soc),
        "final_soc": float(final_soc),
        "soc_change": float(final_soc - initial_soc),
        "minimum_soc": float(minimum_soc),
        "maximum_soc": float(maximum_soc),

        "ice_energy_kwh": float(ice_energy_kwh),
        "motor_energy_kwh": float(motor_energy_kwh),
        "regen_energy_kwh": float(regen_energy_kwh),

        "maximum_speed_kmh": float(max_speed),
        "maximum_power_demand_kw": float(max_demand),
        "minimum_power_demand_kw": float(minimum_demand),

        "mode_counts": mode_counts
    }

    # Save JSON
    with open(
        "results/baseline_metrics.json",
        "w"
    ) as f:
        json.dump(
            metrics,
            f,
            indent=4
        )

    print()
    print("BASELINE METRICS")
    print("----------------------------------------")

    print(f"Simulation time      : {metrics['simulation_time_s']:.0f} s")
    print(f"Fuel used            : {metrics['fuel_used_l']:.6f} L")

    print()
    print("BATTERY")
    print("----------------------------------------")
    print(f"Initial SoC          : {initial_soc * 100:.2f}%")
    print(f"Final SoC            : {final_soc * 100:.2f}%")
    print(f"SoC change           : {(final_soc - initial_soc) * 100:.2f}%")
    print(f"Minimum SoC          : {minimum_soc * 100:.2f}%")
    print(f"Maximum SoC          : {maximum_soc * 100:.2f}%")

    print()
    print("ENERGY")
    print("----------------------------------------")
    print(f"ICE energy           : {ice_energy_kwh:.4f} kWh")
    print(f"Motor energy         : {motor_energy_kwh:.4f} kWh")
    print(f"Regenerated energy   : {regen_energy_kwh:.4f} kWh")

    print()
    print("DRIVING CYCLE")
    print("----------------------------------------")
    print(f"Maximum speed        : {max_speed:.2f} km/h")
    print(f"Maximum demand       : {max_demand:.2f} kW")
    print(f"Minimum demand       : {minimum_demand:.2f} kW")

    print()
    print("OPERATING MODES")
    print("----------------------------------------")

    for mode, count in mode_counts.items():
        print(f"{mode:<20}: {count}")

    print()
    print("Saved:")
    print("  results/baseline_metrics.json")

    print()
    print("========================================")
    print("   BASELINE METRICS COMPLETE")
    print("========================================")


if __name__ == "__main__":
    main()
