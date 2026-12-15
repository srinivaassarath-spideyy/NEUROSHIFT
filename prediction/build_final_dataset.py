import os
import pandas as pd


# ============================================================
# NEUROSHIFT — FINAL PREDICTION DATASET
# ============================================================

PREDICTION_FILE = (
    "data/multi_cycle_prediction_dataset.csv"
)

BASELINE_FILE = (
    "data/multi_cycle_baseline.csv"
)

OUTPUT_FILE = (
    "data/final_prediction_dataset.csv"
)


# ============================================================
# MAIN
# ============================================================

def build_final_dataset():

    print("\n========================================")
    print("   NEUROSHIFT FINAL DATASET BUILDER")
    print("========================================\n")

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not os.path.exists(PREDICTION_FILE):

        print(
            f"ERROR: Missing {PREDICTION_FILE}"
        )

        return

    if not os.path.exists(BASELINE_FILE):

        print(
            f"ERROR: Missing {BASELINE_FILE}"
        )

        return

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    prediction_df = pd.read_csv(
        PREDICTION_FILE
    )

    baseline_df = pd.read_csv(
        BASELINE_FILE
    )

    print(
        f"Prediction dataset : "
        f"{prediction_df.shape}"
    )

    print(
        f"Baseline dataset   : "
        f"{baseline_df.shape}"
    )

    # --------------------------------------------------------
    # SELECT BASELINE INFORMATION
    # --------------------------------------------------------

    baseline_features = baseline_df[
        [
            "cycle_id",
            "time_s",
            "soc_before",
            "soc_after",
            "ice_power_kw",
            "motor_power_kw",
            "regen_power_kw",
            "fuel_used_l",
            "mode"
        ]
    ].copy()

    # --------------------------------------------------------
    # MERGE
    # --------------------------------------------------------

    final_df = prediction_df.merge(
        baseline_features,
        on=[
            "cycle_id",
            "time_s"
        ],
        how="inner"
    )

    # --------------------------------------------------------
    # REMOVE DUPLICATES
    # --------------------------------------------------------

    final_df = final_df.drop_duplicates(
        subset=[
            "cycle_id",
            "time_s"
        ]
    )

    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    final_df = final_df.sort_values(
        [
            "cycle_id",
            "time_s"
        ]
    ).reset_index(
        drop=True
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n========================================")
    print("       FINAL DATASET COMPLETE")
    print("========================================\n")

    print(
        f"Final samples : "
        f"{len(final_df)}"
    )

    print(
        f"Final columns : "
        f"{len(final_df.columns)}"
    )

    print(
        f"Output        : "
        f"{OUTPUT_FILE}"
    )

    print("\nFinal columns:\n")

    for column in final_df.columns:

        print(
            f"  - {column}"
        )

    print("\n========================================\n")


if __name__ == "__main__":
    build_final_dataset()
