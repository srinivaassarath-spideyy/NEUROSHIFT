import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


DATA_DIR = "data/driving_cycles"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


def main():

    files = sorted(
        glob.glob(
            f"{DATA_DIR}/cycle_*.csv"
        )
    )

    if not files:
        print("ERROR: No driving cycles found.")
        return

    print()
    print("========================================")
    print("     NEUROSHIFT CYCLE VALIDATION")
    print("========================================")
    print()

    all_data = []

    for file in files:

        df = pd.read_csv(file)

        df["cycle"] = os.path.basename(file)

        all_data.append(df)

    data = pd.concat(
        all_data,
        ignore_index=True
    )

    # ========================================================
    # BASIC STATISTICS
    # ========================================================

    print(f"Cycles found       : {len(files)}")
    print(f"Total samples      : {len(data)}")
    print()

    print("----------------------------------------")
    print("GLOBAL STATISTICS")
    print("----------------------------------------")

    print(
        f"Maximum speed      : "
        f"{data['speed_kmh'].max():.2f} km/h"
    )

    print(
        f"Minimum speed      : "
        f"{data['speed_kmh'].min():.2f} km/h"
    )

    print(
        f"Maximum acceleration : "
        f"{data['acceleration_ms2'].max():.3f} m/s²"
    )

    print(
        f"Minimum acceleration : "
        f"{data['acceleration_ms2'].min():.3f} m/s²"
    )

    print(
        f"Maximum wheel power : "
        f"{data['wheel_power_kW'].max():.2f} kW"
    )

    print(
        f"Minimum wheel power : "
        f"{data['wheel_power_kW'].min():.2f} kW"
    )

    # ========================================================
    # CYCLE-BY-CYCLE STATISTICS
    # ========================================================

    print()
    print("----------------------------------------")
    print("CYCLE STATISTICS")
    print("----------------------------------------")

    summary_rows = []

    for file in files:

        df = pd.read_csv(file)

        filename = os.path.basename(file)

        summary_rows.append({
            "cycle": filename,
            "max_speed_kmh": df["speed_kmh"].max(),
            "min_speed_kmh": df["speed_kmh"].min(),
            "max_accel_ms2": df["acceleration_ms2"].max(),
            "min_accel_ms2": df["acceleration_ms2"].min(),
            "max_power_kw": df["wheel_power_kW"].max(),
            "min_power_kw": df["wheel_power_kW"].min(),
            "mean_power_kw": df["wheel_power_kW"].mean()
        })

        print(
            f"{filename:<30} "
            f"MaxSpeed={df['speed_kmh'].max():6.2f} "
            f"MaxP={df['wheel_power_kW'].max():6.2f} "
            f"MinP={df['wheel_power_kW'].min():7.2f}"
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        f"{RESULTS_DIR}/cycle_validation.csv",
        index=False
    )

    # ========================================================
    # SPEED OVERVIEW
    # ========================================================

    plt.figure(figsize=(14, 7))

    for file in files:

        df = pd.read_csv(file)

        plt.plot(
            df["time_s"],
            df["speed_kmh"],
            alpha=0.45
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Speed (km/h)")
    plt.title(
        "NEUROSHIFT - Driving Cycle Diversity"
    )
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/cycle_speed_overview.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # POWER OVERVIEW
    # ========================================================

    plt.figure(figsize=(14, 7))

    for file in files:

        df = pd.read_csv(file)

        plt.plot(
            df["time_s"],
            df["wheel_power_kW"],
            alpha=0.45
        )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Wheel Power (kW)")
    plt.title(
        "NEUROSHIFT - Power Demand Diversity"
    )
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/cycle_power_overview.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # ACCELERATION OVERVIEW
    # ========================================================

    plt.figure(figsize=(14, 7))

    for file in files:

        df = pd.read_csv(file)

        plt.plot(
            df["time_s"],
            df["acceleration_ms2"],
            alpha=0.45
        )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Acceleration (m/s²)")
    plt.title(
        "NEUROSHIFT - Driving Aggressiveness"
    )
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/cycle_acceleration_overview.png",
        dpi=200
    )

    plt.close()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("----------------------------------------")
    print("VALIDATION FILES")
    print("----------------------------------------")

    print(
        "results/cycle_validation.csv"
    )

    print(
        "results/cycle_speed_overview.png"
    )

    print(
        "results/cycle_power_overview.png"
    )

    print(
        "results/cycle_acceleration_overview.png"
    )

    print()
    print("========================================")
    print("       CYCLE VALIDATION COMPLETE")
    print("========================================")
    print()


if __name__ == "__main__":
    main()
