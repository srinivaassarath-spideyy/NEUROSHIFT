import pandas as pd
import numpy as np


HORIZON = 15


def build_dataset():

    print("========================================")
    print("   NEUROSHIFT PREDICTION DATASET")
    print("========================================")

    # Load vehicle power-demand data
    df = pd.read_csv("data/power_demand.csv")

    # Make sure data is ordered correctly
    df = df.sort_values("time_s").reset_index(drop=True)

    # --------------------------------------------------
    # Create temporal features
    # --------------------------------------------------

    df["previous_power_kw"] = (
        df["wheel_power_kW"].shift(1)
    )

    df["power_change_kw"] = (
        df["wheel_power_kW"].diff()
    )

    df["speed_change_kmh"] = (
        df["speed_kmh"].diff()
    )

    # For this first predictor dataset,
    # use the baseline SoC trajectory as an available
    # vehicle-state feature.
    baseline = pd.read_csv(
        "results/baseline_results.csv"
    )

    df["soc"] = baseline["soc"]

    # Remove first row created by diff/shift
    df = df.dropna().reset_index(drop=True)

    samples = []

    # --------------------------------------------------
    # Build 15-second prediction targets
    # --------------------------------------------------

    for i in range(len(df) - HORIZON):

        current = df.iloc[i]

        future_power = df.loc[
            i + 1:i + HORIZON,
            "wheel_power_kW"
        ].values

        sample = {
            "time_s": current["time_s"],

            "speed_kmh": current["speed_kmh"],
            "acceleration_ms2": current["acceleration_ms2"],

            "wheel_power_kw": current["wheel_power_kW"],
            "previous_power_kw": current["previous_power_kw"],
            "power_change_kw": current["power_change_kw"],

            "speed_change_kmh": current["speed_change_kmh"],

            "soc": current["soc"]
        }

        # Add 15 future targets
        for step in range(HORIZON):
            sample[
                f"target_power_t+{step + 1}"
            ] = future_power[step]

        samples.append(sample)

    dataset = pd.DataFrame(samples)

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    dataset.to_csv(
        "data/prediction_dataset.csv",
        index=False
    )

    print()
    print("DATASET CREATED")
    print("----------------------------------------")

    print(f"Original samples      : {len(df)}")
    print(f"Prediction horizon    : {HORIZON} s")
    print(f"Training samples      : {len(dataset)}")
    print(f"Input features        : 8")
    print(f"Prediction targets    : {HORIZON}")

    print()
    print("FEATURES")
    print("----------------------------------------")

    features = [
        "speed_kmh",
        "acceleration_ms2",
        "wheel_power_kw",
        "previous_power_kw",
        "power_change_kw",
        "speed_change_kmh",
        "soc"
    ]

    for feature in features:
        print(f"  {feature}")

    print()
    print("TARGETS")
    print("----------------------------------------")

    print("  t+1 ... t+15 seconds")

    print()
    print("Saved:")
    print("  data/prediction_dataset.csv")

    print()
    print("========================================")
    print("  PREDICTION DATASET COMPLETE")
    print("========================================")


if __name__ == "__main__":
    build_dataset()
