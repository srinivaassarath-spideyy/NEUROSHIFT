import os
import glob
import pandas as pd
import numpy as np

# ============================================================
# NEUROSHIFT — MULTI-CYCLE PREDICTION DATASET BUILDER
# ============================================================

CYCLE_DIR = "data/driving_cycles"
OUTPUT_DIR = "data"

HORIZON = 15

os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_dataset():

    print("\n========================================")
    print("   NEUROSHIFT MULTI-CYCLE DATASET")
    print("========================================\n")

    # --------------------------------------------------------
    # FIND ALL DRIVING CYCLES
    # --------------------------------------------------------

    cycle_files = sorted(
        glob.glob(
            os.path.join(
                CYCLE_DIR,
                "cycle_*.csv"
            )
        )
    )

    if not cycle_files:
        print("ERROR: No cycle CSV files found.")
        print(f"Expected directory: {CYCLE_DIR}")
        return

    print(f"Cycles found : {len(cycle_files)}")
    print(f"Cycle folder: {CYCLE_DIR}\n")

    all_datasets = []

    # --------------------------------------------------------
    # PROCESS EACH CYCLE
    # --------------------------------------------------------

    for cycle_id, file in enumerate(cycle_files, start=1):

        print(
            f"Processing {cycle_id:02d}/{len(cycle_files)} : "
            f"{os.path.basename(file)}"
        )

        df = pd.read_csv(file)

        required_columns = [
            "time_s",
            "speed_kmh",
            "acceleration_ms2",
            "wheel_power_kw"
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            print(
                f"  WARNING: Missing columns {missing}"
            )
            continue

        # ----------------------------------------------------
        # BASIC FEATURES
        # ----------------------------------------------------

        df["previous_power_kw"] = (
            df["wheel_power_kw"].shift(1)
        )

        df["previous_power_kw"] = (
            df["previous_power_kw"]
            .fillna(df["wheel_power_kw"])
        )

        df["power_change_kw"] = (
            df["wheel_power_kw"]
            - df["previous_power_kw"]
        )

        df["speed_change_kmh"] = (
            df["speed_kmh"].diff().fillna(0)
        )

        # ----------------------------------------------------
        # CYCLE IDENTIFICATION
        # ----------------------------------------------------

        df["cycle_id"] = cycle_id

        df["cycle_name"] = os.path.basename(file)

        # ----------------------------------------------------
        # CREATE FUTURE POWER TARGETS
        #
        # target_t+1 ... target_t+15
        # ----------------------------------------------------

        valid_length = len(df) - HORIZON

        if valid_length <= 0:
            print(
                f"  WARNING: Cycle too short. Skipping."
            )
            continue

        for horizon in range(1, HORIZON + 1):

            df[f"target_t+{horizon}"] = (
                df["wheel_power_kw"].shift(-horizon)
            )

        # ----------------------------------------------------
        # KEEP ONLY VALID TRAINING ROWS
        # ----------------------------------------------------

        feature_columns = [
            "time_s",
            "speed_kmh",
            "acceleration_ms2",
            "wheel_power_kw",
            "previous_power_kw",
            "power_change_kw",
            "speed_change_kmh",
            "cycle_id",
            "cycle_name"
        ]

        target_columns = [
            f"target_t+{h}"
            for h in range(1, HORIZON + 1)
        ]

        dataset = df[
            feature_columns + target_columns
        ].dropna()

        all_datasets.append(dataset)

        print(
            f"  Samples generated: {len(dataset)}"
        )

    # --------------------------------------------------------
    # COMBINE ALL CYCLES
    # --------------------------------------------------------

    if not all_datasets:
        print("\nERROR: No valid datasets generated.")
        return

    final_dataset = pd.concat(
        all_datasets,
        ignore_index=True
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output_file = os.path.join(
        OUTPUT_DIR,
        "multi_cycle_prediction_dataset.csv"
    )

    final_dataset.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n========================================")
    print("DATASET BUILD COMPLETE")
    print("========================================")

    print(
        f"Cycles processed : {len(all_datasets)}"
    )

    print(
        f"Total samples    : {len(final_dataset)}"
    )

    print(
        f"Features         : 9"
    )

    print(
        f"Targets          : {HORIZON}"
    )

    print(
        f"Dataset shape    : {final_dataset.shape}"
    )

    print(
        f"Output file      : {output_file}"
    )

    print("\nColumns:")
    print(
        list(final_dataset.columns)
    )

    print("\n========================================\n")


if __name__ == "__main__":
    build_dataset()