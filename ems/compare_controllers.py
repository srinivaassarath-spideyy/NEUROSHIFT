import pandas as pd
import numpy as np
import json
from pathlib import Path


BASELINE_FILE = "data/multi_cycle_baseline.csv"
PREDICTIVE_FILE = "data/multi_cycle_predictive.csv"

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


def calculate_metrics(df):
    """Calculate aggregate metrics for one controller."""

    fuel = df["fuel_used_l"].sum()

    regen = (
        df["regen_power_kw"].sum()
        * 1.0
        / 3600.0
    )

    initial_soc = df.groupby("cycle_id")["soc_before"].first()

    final_soc = df.groupby("cycle_id")["soc_after"].last()

    delta_soc = final_soc - initial_soc

    battery_capacity = 1.3

    battery_energy_change_kwh = (
        delta_soc * battery_capacity
    )

    return {
        "total_fuel_l": float(fuel),
        "total_regen_kwh": float(regen),
        "average_final_soc": float(final_soc.mean()),
        "minimum_final_soc": float(final_soc.min()),
        "maximum_final_soc": float(final_soc.max()),
        "average_delta_soc": float(delta_soc.mean()),
        "total_battery_energy_change_kwh": float(
            battery_energy_change_kwh.sum()
        ),
    }


def main():

    print("=" * 65)
    print("NEUROSHIFT CONTROLLER COMPARISON")
    print("=" * 65)

    print("\nLoading datasets...")

    baseline = pd.read_csv(BASELINE_FILE)
    predictive = pd.read_csv(PREDICTIVE_FILE)

    print(f"Baseline samples   : {len(baseline)}")
    print(f"Predictive samples : {len(predictive)}")

    # ---------------------------------------------------------
    # Aggregate metrics
    # ---------------------------------------------------------

    baseline_metrics = calculate_metrics(baseline)
    predictive_metrics = calculate_metrics(predictive)

    # ---------------------------------------------------------
    # Cycle-by-cycle comparison
    # ---------------------------------------------------------

    baseline_cycle = (
        baseline
        .groupby("cycle_id")
        .agg(
            baseline_fuel_l=("fuel_used_l", "sum"),
            baseline_initial_soc=("soc_before", "first"),
            baseline_final_soc=("soc_after", "last"),
            baseline_regen_kw=("regen_power_kw", "sum"),
        )
        .reset_index()
    )

    predictive_cycle = (
        predictive
        .groupby("cycle_id")
        .agg(
            predictive_fuel_l=("fuel_used_l", "sum"),
            predictive_initial_soc=("soc_before", "first"),
            predictive_final_soc=("soc_after", "last"),
            predictive_regen_kw=("regen_power_kw", "sum"),
        )
        .reset_index()
    )

    comparison = baseline_cycle.merge(
        predictive_cycle,
        on="cycle_id",
        how="inner"
    )

    # ---------------------------------------------------------
    # Differences
    # ---------------------------------------------------------

    comparison["fuel_difference_l"] = (
        comparison["predictive_fuel_l"]
        - comparison["baseline_fuel_l"]
    )

    comparison["fuel_difference_percent"] = (
        comparison["fuel_difference_l"]
        / comparison["baseline_fuel_l"].replace(0, np.nan)
        * 100.0
    )

    comparison["baseline_delta_soc"] = (
        comparison["baseline_final_soc"]
        - comparison["baseline_initial_soc"]
    )

    comparison["predictive_delta_soc"] = (
        comparison["predictive_final_soc"]
        - comparison["predictive_initial_soc"]
    )

    comparison["delta_soc_difference"] = (
        comparison["predictive_delta_soc"]
        - comparison["baseline_delta_soc"]
    )

    # Battery energy difference
    battery_capacity = 1.3

    comparison["baseline_battery_change_kwh"] = (
        comparison["baseline_delta_soc"]
        * battery_capacity
    )

    comparison["predictive_battery_change_kwh"] = (
        comparison["predictive_delta_soc"]
        * battery_capacity
    )

    comparison["battery_change_difference_kwh"] = (
        comparison["predictive_battery_change_kwh"]
        - comparison["baseline_battery_change_kwh"]
    )

    # ---------------------------------------------------------
    # Save cycle comparison
    # ---------------------------------------------------------

    comparison_file = OUTPUT_DIR / "comparison_metrics.csv"

    comparison.to_csv(
        comparison_file,
        index=False
    )

    # ---------------------------------------------------------
    # Aggregate summary
    # ---------------------------------------------------------

    fuel_difference = (
        predictive_metrics["total_fuel_l"]
        - baseline_metrics["total_fuel_l"]
    )

    fuel_difference_percent = (
        fuel_difference
        / baseline_metrics["total_fuel_l"]
        * 100.0
    )

    summary = {
        "baseline": baseline_metrics,
        "predictive": predictive_metrics,
        "difference": {
            "fuel_difference_l": float(
                fuel_difference
            ),
            "fuel_difference_percent": float(
                fuel_difference_percent
            ),
            "battery_energy_change_difference_kwh": float(
                predictive_metrics[
                    "total_battery_energy_change_kwh"
                ]
                - baseline_metrics[
                    "total_battery_energy_change_kwh"
                ]
            ),
        },
    }

    summary_file = OUTPUT_DIR / "comparison_summary.json"

    with open(summary_file, "w") as f:
        json.dump(
            summary,
            f,
            indent=4
        )

    # ---------------------------------------------------------
    # Console report
    # ---------------------------------------------------------

    print("\n" + "-" * 65)
    print("AGGREGATE RESULTS")
    print("-" * 65)

    print(
        f"\n{'Metric':35s}"
        f"{'Baseline':>14s}"
        f"{'Predictive':>14s}"
    )

    print("-" * 65)

    print(
        f"{'Total fuel (L)':35s}"
        f"{baseline_metrics['total_fuel_l']:14.6f}"
        f"{predictive_metrics['total_fuel_l']:14.6f}"
    )

    print(
        f"{'Total regen (kWh)':35s}"
        f"{baseline_metrics['total_regen_kwh']:14.6f}"
        f"{predictive_metrics['total_regen_kwh']:14.6f}"
    )

    print(
        f"{'Average final SoC (%)':35s}"
        f"{baseline_metrics['average_final_soc'] * 100:14.2f}"
        f"{predictive_metrics['average_final_soc'] * 100:14.2f}"
    )

    print(
        f"{'Minimum final SoC (%)':35s}"
        f"{baseline_metrics['minimum_final_soc'] * 100:14.2f}"
        f"{predictive_metrics['minimum_final_soc'] * 100:14.2f}"
    )

    print(
        f"{'Average ΔSoC (%)':35s}"
        f"{baseline_metrics['average_delta_soc'] * 100:14.2f}"
        f"{predictive_metrics['average_delta_soc'] * 100:14.2f}"
    )

    print(
        f"{'Battery energy change (kWh)':35s}"
        f"{baseline_metrics['total_battery_energy_change_kwh']:14.6f}"
        f"{predictive_metrics['total_battery_energy_change_kwh']:14.6f}"
    )

    print("\n" + "-" * 65)

    print(
        f"Fuel difference : "
        f"{fuel_difference:+.6f} L"
    )

    print(
        f"Fuel difference : "
        f"{fuel_difference_percent:+.2f}%"
    )

    print("-" * 65)

    # ---------------------------------------------------------
    # Cycle table
    # ---------------------------------------------------------

    print("\nCYCLE-BY-CYCLE FUEL COMPARISON")
    print("-" * 65)

    for _, row in comparison.iterrows():

        print(
            f"Cycle {int(row['cycle_id']):02d} | "
            f"Baseline={row['baseline_fuel_l']:.6f} L | "
            f"Predictive={row['predictive_fuel_l']:.6f} L | "
            f"Δ={row['fuel_difference_percent']:+.2f}%"
        )

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETE")
    print("=" * 65)

    print("\nSaved:")
    print(f"  {comparison_file}")
    print(f"  {summary_file}")

    print("=" * 65)


if __name__ == "__main__":
    main()
