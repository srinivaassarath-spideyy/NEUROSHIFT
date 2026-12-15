import os
import pandas as pd


BASELINE_FILE = "data/multi_cycle_baseline_v2.csv"
MPC_FILE = "data/multi_cycle_mpc_v3_predictive.csv"
OUTPUT_FILE = "data/controller_comparison.csv"


def summarize(df, controller_name):
    return {
        "controller": controller_name,
        "cycles": df["cycle"].nunique(),
        "total_fuel_l": df["fuel_used_l"].sum(),
        "min_soc_percent": df["soc_after"].min() * 100,
        "max_soc_percent": df["soc_after"].max() * 100,
        "mean_tracking_error_kw": df["tracking_error_kw"].mean(),
        "max_tracking_error_kw": df["tracking_error_kw"].max(),
        "regen_energy_kwh": df["regen_power_kw"].sum() / 3600.0,
        "mechanical_braking_kwh": df["mechanical_braking_kw"].sum() / 3600.0,
    }


def get_cycle_summary(df):
    rows = []

    for cycle in sorted(df["cycle"].unique()):
        c = df[df["cycle"] == cycle]

        rows.append({
            "cycle": cycle,
            "fuel_l": c["fuel_used_l"].sum(),
            "initial_soc_percent": c["soc_before"].iloc[0] * 100,
            "final_soc_percent": c["soc_after"].iloc[-1] * 100,
            "min_soc_percent": c["soc_after"].min() * 100,
            "max_soc_percent": c["soc_after"].max() * 100,
            "mean_tracking_error_kw": c["tracking_error_kw"].mean(),
            "max_tracking_error_kw": c["tracking_error_kw"].max(),
            "regen_energy_kwh": c["regen_power_kw"].sum() / 3600.0,
            "mechanical_braking_kwh": (
                c["mechanical_braking_kw"].sum() / 3600.0
            ),
        })

    return pd.DataFrame(rows)


def main():

    print("=" * 100)
    print("NEUROSHIFT — FAIR CONTROLLER COMPARISON")
    print("=" * 100)

    if not os.path.exists(BASELINE_FILE):
        raise FileNotFoundError(
            f"Baseline file not found: {BASELINE_FILE}"
        )

    if not os.path.exists(MPC_FILE):
        raise FileNotFoundError(
            f"MPC V3 file not found: {MPC_FILE}"
        )

    baseline = pd.read_csv(BASELINE_FILE)
    mpc = pd.read_csv(MPC_FILE)

    baseline_summary = summarize(
        baseline,
        "Rule-Based EMS V2"
    )

    mpc_summary = summarize(
        mpc,
        "Predictive MPC V3"
    )

    comparison = pd.DataFrame([
        baseline_summary,
        mpc_summary
    ])

    print()
    print("GLOBAL RESULTS")
    print("-" * 100)
    print(comparison.to_string(index=False))

    print()
    print("=" * 100)
    print("RAW METRIC DIFFERENCES")
    print("=" * 100)

    fuel_difference = (
        mpc_summary["total_fuel_l"]
        - baseline_summary["total_fuel_l"]
    )

    fuel_percent = (
        fuel_difference
        / baseline_summary["total_fuel_l"]
    ) * 100

    tracking_difference = (
        mpc_summary["mean_tracking_error_kw"]
        - baseline_summary["mean_tracking_error_kw"]
    )

    tracking_percent = (
        tracking_difference
        / baseline_summary["mean_tracking_error_kw"]
    ) * 100

    min_soc_difference = (
        mpc_summary["min_soc_percent"]
        - baseline_summary["min_soc_percent"]
    )

    print(
        f"Fuel difference             : "
        f"{fuel_difference:+.6f} L"
    )

    print(
        f"Fuel percentage difference  : "
        f"{fuel_percent:+.2f}%"
    )

    print(
        f"Tracking error difference   : "
        f"{tracking_difference:+.6f} kW"
    )

    print(
        f"Tracking percentage change  : "
        f"{tracking_percent:+.2f}%"
    )

    print(
        f"Minimum SoC difference      : "
        f"{min_soc_difference:+.2f} percentage points"
    )

    print()
    print("=" * 100)
    print("UNSEEN VALIDATION — CYCLES 17 TO 20")
    print("=" * 100)

    baseline_unseen = baseline[
        baseline["cycle"].isin([17, 18, 19, 20])
    ]

    mpc_unseen = mpc[
        mpc["cycle"].isin([17, 18, 19, 20])
    ]

    unseen_comparison = pd.DataFrame([
        summarize(
            baseline_unseen,
            "Rule-Based EMS V2"
        ),
        summarize(
            mpc_unseen,
            "Predictive MPC V3"
        )
    ])

    print(unseen_comparison.to_string(index=False))

    print()
    print("=" * 100)
    print("PER-CYCLE COMPARISON")
    print("=" * 100)

    baseline_cycles = get_cycle_summary(baseline)
    mpc_cycles = get_cycle_summary(mpc)

    cycle_comparison = baseline_cycles.merge(
        mpc_cycles,
        on="cycle",
        how="inner",
        suffixes=("_baseline", "_mpc")
    )

    print(cycle_comparison.to_string(index=False))

    cycle_comparison.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print()
    print("=" * 100)
    print(f"Saved: {OUTPUT_FILE}")
    print("=" * 100)


if __name__ == "__main__":
    main()
