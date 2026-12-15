import os
import glob
import pandas as pd

HORIZON = 15

CYCLE_DIR = "data/driving_cycles"
DATA_DIR = "data"


def build_master_dataset():

    print("=" * 55)
    print("       NEUROSHIFT MULTI-CYCLE DATASET")
    print("=" * 55)

    # ---------------------------------------------------------
    # FIND CYCLE FILES
    # ---------------------------------------------------------

    cycle_files = sorted(
        glob.glob(
            os.path.join(
                CYCLE_DIR,
                "cycle_*.csv"
            )
        )
    )

    if not cycle_files:

        print("\nERROR: No cycle CSV files found.")
        print("Expected directory:")
        print(CYCLE_DIR)

        return

    print(f"\nCycles found : {len(cycle_files)}")

    # ---------------------------------------------------------
    # LOAD CYCLES
    # ---------------------------------------------------------

    all_cycles = []

    for file in cycle_files:

        df = pd.read_csv(file)

        filename = os.path.basename(file)

        name = filename.replace(
            ".csv",
            ""
        )

        parts = name.split("_")

        cycle_id = (
            f"{parts[0]}_{parts[1]}"
        )

        if "urban" in filename:
            scenario = "urban"

        elif "highway" in filename:
            scenario = "highway"

        elif "aggressive" in filename:
            scenario = "aggressive"

        elif "mixed" in filename:
            scenario = "mixed"

        else:
            scenario = "unknown"

        df["cycle_id"] = cycle_id
        df["scenario"] = scenario

        all_cycles.append(df)

    # ---------------------------------------------------------
    # COMBINE
    # ---------------------------------------------------------

    master = pd.concat(
        all_cycles,
        ignore_index=True
    )

    master = master.sort_values(
        ["cycle_id", "time_s"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # FEATURE ENGINEERING
    # ---------------------------------------------------------

    master["previous_power_kw"] = (
        master
        .groupby("cycle_id")["wheel_power_kw"]
        .shift(1)
    )

    master["power_change_kw"] = (
        master["wheel_power_kw"]
        - master["previous_power_kw"]
    )

    master["speed_change_kmh"] = (
        master
        .groupby("cycle_id")["speed_kmh"]
        .diff()
    )

    # ---------------------------------------------------------
    # FUTURE TARGETS
    # ---------------------------------------------------------

    for step in range(1, HORIZON + 1):

        master[
            f"target_power_t+{step}"
        ] = (
            master
            .groupby("cycle_id")["wheel_power_kw"]
            .shift(-step)
        )

    # ---------------------------------------------------------
    # FEATURES
    # ---------------------------------------------------------

    features = [
        "speed_kmh",
        "acceleration_ms2",
        "wheel_power_kw",
        "previous_power_kw",
        "power_change_kw",
        "speed_change_kmh",
    ]

    # ---------------------------------------------------------
    # TARGETS
    # ---------------------------------------------------------

    targets = [
        f"target_power_t+{step}"
        for step in range(1, HORIZON + 1)
    ]

    # ---------------------------------------------------------
    # REMOVE INVALID ROWS
    # ---------------------------------------------------------

    master = master.dropna(
        subset=features + targets
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # SAVE
    # ---------------------------------------------------------

    output_file = os.path.join(
        DATA_DIR,
        "multi_cycle_prediction_dataset.csv"
    )

    master.to_csv(
        output_file,
        index=False
    )

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------

    print("\n----------------------------------------")
    print("DATASET SUMMARY")
    print("----------------------------------------")

    print(
        f"Raw samples          : "
        f"{len(all_cycles) * 120}"
    )

    print(
        f"Final samples        : "
        f"{len(master)}"
    )

    print(
        f"Prediction horizon   : "
        f"{HORIZON} seconds"
    )

    print(
        f"Input features       : "
        f"{len(features)}"
    )

    print(
        f"Prediction targets   : "
        f"{len(targets)}"
    )

    print("\nFEATURES")

    for feature in features:
        print(f"  - {feature}")

    print("\nTARGETS")

    print("  - target_power_t+1")
    print("  - ...")
    print(
        f"  - target_power_t+{HORIZON}"
    )

    print("\n----------------------------------------")
    print("SCENARIO DISTRIBUTION")
    print("----------------------------------------")

    print(
        master["scenario"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\n----------------------------------------")
    print("CYCLE DISTRIBUTION")
    print("----------------------------------------")

    print(
        master["cycle_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\n----------------------------------------")
    print("OUTPUT")
    print("----------------------------------------")

    print(output_file)

    print("\n========================================")
    print("   MULTI-CYCLE DATASET COMPLETE")
    print("========================================")


if __name__ == "__main__":
    build_master_dataset()