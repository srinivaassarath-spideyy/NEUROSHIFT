import os
import glob
import pandas as pd
import numpy as np

from ems.rule_based_ems import RuleBasedEMS
from simulation.hybrid_powertrain import HybridPowertrain


# ============================================================
# NEUROSHIFT — MULTI-CYCLE BASELINE SIMULATION
# ============================================================

CYCLE_DIR = "data/driving_cycles"
OUTPUT_FILE = "data/multi_cycle_baseline.csv"

DT = 1.0


# ============================================================
# MAIN
# ============================================================

def run_baseline():

    print("\n========================================")
    print("   NEUROSHIFT MULTI-CYCLE BASELINE")
    print("========================================\n")

    # --------------------------------------------------------
    # FIND CYCLES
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

        print("ERROR: No driving cycles found.")
        print(
            f"Expected directory: {CYCLE_DIR}"
        )

        return

    print(
        f"Cycles found : {len(cycle_files)}\n"
    )

    all_results = []

    # --------------------------------------------------------
    # PROCESS EACH CYCLE
    # --------------------------------------------------------

    for cycle_number, cycle_file in enumerate(
        cycle_files,
        start=1
    ):

        cycle_name = os.path.basename(
            cycle_file
        )

        print(
            f"Simulating {cycle_number:02d}/"
            f"{len(cycle_files):02d} : "
            f"{cycle_name}"
        )

        df = pd.read_csv(
            cycle_file
        )

        # ----------------------------------------------------
        # INITIALIZE VEHICLE + EMS
        # ----------------------------------------------------

        powertrain = HybridPowertrain()

        ems = RuleBasedEMS()

        cycle_results = []

        # ----------------------------------------------------
        # SIMULATE EVERY TIME STEP
        # ----------------------------------------------------

        for _, row in df.iterrows():

            time_s = float(
                row["time_s"]
            )

            speed_kmh = float(
                row["speed_kmh"]
            )

            acceleration_ms2 = float(
                row["acceleration_ms2"]
            )

            wheel_power_kw = float(
                row["wheel_power_kw"]
            )

            # ------------------------------------------------
            # CURRENT BATTERY STATE
            # ------------------------------------------------

            soc_before = (
                powertrain.soc
            )

            # ------------------------------------------------
            # EMS DECISION
            # ------------------------------------------------

            decision = ems.decide(
                wheel_power_kw,
                soc_before
            )

            # ------------------------------------------------
            # EXTRACT COMMANDS
            # ------------------------------------------------

            ice_power_kw = float(
                decision.get(
                    "ice_power_kw",
                    0
                )
            )

            motor_power_kw = float(
                decision.get(
                    "motor_power_kw",
                    0
                )
            )

            mode = decision.get(
                "mode",
                "UNKNOWN"
            )

            # ------------------------------------------------
            # POWERTRAIN STEP
            # ------------------------------------------------

            result = powertrain.step(
                wheel_power_kw,
                ice_power_kw,
                motor_power_kw,
                DT
            )

            # ------------------------------------------------
            # EXTRACT RESULTS
            # ------------------------------------------------

            soc_after = float(
                powertrain.soc
            )

            fuel_used_l = float(
                result.get(
                    "fuel_used_l",
                    0
                )
            )

            regen_power_kw = float(
                result.get(
                    "regen_power_kw",
                    0
                )
            )

            # ------------------------------------------------
            # STORE RESULT
            # ------------------------------------------------

            cycle_results.append({

                "cycle_id":
                    cycle_number,

                "cycle_name":
                    cycle_name,

                "time_s":
                    time_s,

                "speed_kmh":
                    speed_kmh,

                "acceleration_ms2":
                    acceleration_ms2,

                "wheel_power_kw":
                    wheel_power_kw,

                "soc_before":
                    soc_before,

                "soc_after":
                    soc_after,

                "ice_power_kw":
                    ice_power_kw,

                "motor_power_kw":
                    motor_power_kw,

                "regen_power_kw":
                    regen_power_kw,

                "fuel_used_l":
                    fuel_used_l,

                "mode":
                    mode
            })

        # ----------------------------------------------------
        # CONVERT TO DATAFRAME
        # ----------------------------------------------------

        cycle_df = pd.DataFrame(
            cycle_results
        )

        all_results.append(
            cycle_df
        )

        # ----------------------------------------------------
        # CYCLE SUMMARY
        # ----------------------------------------------------

        initial_soc = (
            cycle_df["soc_before"].iloc[0]
        )

        final_soc = (
            cycle_df["soc_after"].iloc[-1]
        )

        fuel = (
            cycle_df["fuel_used_l"].sum()
        )

        regen_energy = (
            cycle_df["regen_power_kw"].sum()
            * DT
            / 3600
        )

        print(
            f"  Initial SoC : "
            f"{initial_soc * 100:.2f}%"
        )

        print(
            f"  Final SoC   : "
            f"{final_soc * 100:.2f}%"
        )

        print(
            f"  Fuel        : "
            f"{fuel:.6f} L"
        )

        print(
            f"  Regen       : "
            f"{regen_energy:.6f} kWh"
        )

    # --------------------------------------------------------
    # COMBINE ALL CYCLES
    # --------------------------------------------------------

    final_df = pd.concat(
        all_results,
        ignore_index=True
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_FILE
        ),
        exist_ok=True
    )

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------------
    # GLOBAL SUMMARY
    # --------------------------------------------------------

    print("\n========================================")
    print("      MULTI-CYCLE BASELINE COMPLETE")
    print("========================================\n")

    print(
        f"Cycles simulated : "
        f"{len(cycle_files)}"
    )

    print(
        f"Total samples    : "
        f"{len(final_df)}"
    )

    print(
        f"Total fuel       : "
        f"{final_df['fuel_used_l'].sum():.6f} L"
    )

    print(
        f"Total regen      : "
        f"{final_df['regen_power_kw'].sum() * DT / 3600:.6f} kWh"
    )

    print(
        f"Output file      : "
        f"{OUTPUT_FILE}"
    )

    print("\nColumns:")

    print(
        list(final_df.columns)
    )

    print("\n========================================\n")


if __name__ == "__main__":
    run_baseline()
