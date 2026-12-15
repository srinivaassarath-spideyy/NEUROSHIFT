import os
import time
import joblib
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.mpc_ems_v3 import PredictiveMPCEMS_V3


# ============================================================
# NEUROSHIFT MPC V3 — FULL 20-CYCLE RUNNER
# ============================================================

CYCLE_DIR = "data/driving_cycles"

MODEL_FILE = (
    "results/models/"
    "neuroshift_constrained_ridge.joblib"
)

OUTPUT_FILE = (
    "data/multi_cycle_mpc_v3_predictive.csv"
)

INITIAL_SOC = 0.60
DT = 1.0


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("NEUROSHIFT MPC V3 PREDICTIVE EMS")
print("=" * 70)
print()

print("Model :", MODEL_FILE)
print("Output:", OUTPUT_FILE)


# ============================================================
# LOAD PREDICTION MODEL
# ============================================================

model = joblib.load(MODEL_FILE)

print("Model loaded successfully")


# ============================================================
# CREATE MPC V3
# ============================================================

controller = PredictiveMPCEMS_V3()


# ============================================================
# VEHICLE PARAMETERS
# ============================================================

MASS_KG = 1650.0
GRAVITY = 9.81

AIR_DENSITY = 1.225
CD = 0.29
FRONTAL_AREA = 2.2

ROLLING_COEFFICIENT = 0.012


# ============================================================
# WHEEL POWER
# ============================================================

def calculate_wheel_power(
    speed_kmh,
    acceleration_ms2,
):

    speed_ms = speed_kmh / 3.6

    f_acc = (
        MASS_KG
        * acceleration_ms2
    )

    f_roll = (
        MASS_KG
        * GRAVITY
        * ROLLING_COEFFICIENT
    )

    f_aero = (
        0.5
        * AIR_DENSITY
        * CD
        * FRONTAL_AREA
        * speed_ms ** 2
    )

    f_total = (
        f_acc
        + f_roll
        + f_aero
    )

    power_w = (
        f_total
        * speed_ms
    )

    return power_w / 1000.0


# ============================================================
# FIND DRIVING CYCLES
# ============================================================

cycle_files = sorted(
    [
        os.path.join(
            CYCLE_DIR,
            filename,
        )
        for filename in os.listdir(
            CYCLE_DIR
        )
        if filename.endswith(".csv")
    ]
)

print(
    "Cycles found :",
    len(cycle_files),
)

print()


# ============================================================
# RESULT STORAGE
# ============================================================

all_results = []


# ============================================================
# RUN CYCLES
# ============================================================

for cycle_index, cycle_path in enumerate(
    cycle_files,
    start=1,
):

    filename = os.path.basename(
        cycle_path
    )

    df = pd.read_csv(
        cycle_path
    )

    # --------------------------------------------------------
    # NEW POWERTRAIN FOR EACH CYCLE
    # --------------------------------------------------------

    vehicle = HybridPowertrain(
        initial_soc=INITIAL_SOC
    )

    soc = INITIAL_SOC

    previous_power = 0.0
    previous_speed = 0.0

    cycle_rows = []

    fuel_total = 0.0
    regen_energy = 0.0
    mechanical_brake_energy = 0.0

    tracking_errors = []

    prediction_times = []
    decision_times = []

    # --------------------------------------------------------
    # CYCLE HEADER
    # --------------------------------------------------------

    print(
        f"{cycle_index:02d} "
        f"{filename:<28}",
        end="",
    )

    # ========================================================
    # TIME STEPS
    # ========================================================

    for i in range(
        len(df)
    ):

        # ----------------------------------------------------
        # CURRENT STATE
        # ----------------------------------------------------

        speed = float(
            df.iloc[i]["speed_kmh"]
        )

        acceleration = float(
            df.iloc[i]["acceleration_ms2"]
        )

        current_power = (
            calculate_wheel_power(
                speed,
                acceleration,
            )
        )

        # ----------------------------------------------------
        # FEATURES
        # ----------------------------------------------------

        speed_change = (
            speed
            - previous_speed
        )

        power_change = (
            current_power
            - previous_power
        )

        feature_row = pd.DataFrame(
            [[
                speed,
                acceleration,
                current_power,
                previous_power,
                power_change,
                speed_change,
                soc,
            ]],
            columns=[
                "speed_kmh",
                "acceleration_ms2",
                "wheel_power_kw",
                "previous_power_kw",
                "power_change_kw",
                "speed_change_kmh",
                "soc_before",
            ],
        )

        # ----------------------------------------------------
        # 15-SECOND PREDICTION
        # ----------------------------------------------------

        prediction_start = (
            time.perf_counter()
        )

        future_prediction = (
            model.predict(
                feature_row
            )[0]
        )

        prediction_time_ms = (
            time.perf_counter()
            - prediction_start
        ) * 1000.0

        prediction_times.append(
            prediction_time_ms
        )

        # ----------------------------------------------------
        # MPC V3
        # ----------------------------------------------------

        decision_start = (
            time.perf_counter()
        )

        decision = controller.decide(
            current_power,
            soc,
            future_prediction,
        )

        decision_time_ms = (
            time.perf_counter()
            - decision_start
        ) * 1000.0

        decision_times.append(
            decision_time_ms
        )

        # ----------------------------------------------------
        # COMMANDS
        # ----------------------------------------------------

        ice_command = float(
            decision[
                "ice_power_kw"
            ]
        )

        motor_command = float(
            decision[
                "motor_power_kw"
            ]
        )

        regen_command = float(
            decision[
                "regen_power_kw"
            ]
        )

        mode = decision[
            "mode"
        ]

        # ----------------------------------------------------
        # EXECUTE POWERTRAIN
        # ----------------------------------------------------

        actual_ice = 0.0
        actual_motor = 0.0
        actual_wheel = 0.0

        actual_regen = 0.0
        mechanical_braking = 0.0

        fuel_used = 0.0

        # ====================================================
        # BRAKING
        # ====================================================

        if current_power < -1.0:

            regen_request = min(
                abs(current_power),
                abs(regen_command),
                30.0,
            )

            regen_result = (
                vehicle.regenerative_braking(
                    -regen_request,
                    DT,
                )
            )

            actual_regen = float(
                regen_result[
                    "regen_power_kw"
                ]
            )

            mechanical_braking = max(
                0.0,
                abs(current_power)
                - actual_regen,
            )

            total_braking = (
                actual_regen
                + mechanical_braking
            )

            actual_wheel = (
                -total_braking
            )

            tracking_error = abs(
                abs(current_power)
                - total_braking
            )

            regen_energy += (
                actual_regen
                * DT
                / 3600.0
            )

            mechanical_brake_energy += (
                mechanical_braking
                * DT
                / 3600.0
            )

        # ====================================================
        # IDLE
        # ====================================================

        elif current_power <= 1.0:

            tracking_error = abs(
                current_power
            )

        # ====================================================
        # PROPULSION
        # ====================================================

        else:

            result = (
                vehicle.propulsion_step(
                    ice_command,
                    motor_command,
                    DT,
                )
            )

            actual_ice = float(
                result[
                    "ice_power_kw"
                ]
            )

            actual_motor = float(
                result[
                    "motor_power_kw"
                ]
            )

            actual_wheel = float(
                result[
                    "wheel_power_kw"
                ]
            )

            fuel_used = float(
                result[
                    "fuel_used_l"
                ]
            )

            fuel_total += fuel_used

            tracking_error = abs(
                current_power
                - actual_wheel
            )

        # ----------------------------------------------------
        # RECORD TRACKING
        # ----------------------------------------------------

        tracking_errors.append(
            tracking_error
        )

        # ----------------------------------------------------
        # RECORD RESULT
        # ----------------------------------------------------

        cycle_rows.append(
            {
                "cycle":
                    cycle_index,

                "filename":
                    filename,

                "time_s":
                    float(
                        df.iloc[i][
                            "time_s"
                        ]
                    ),

                "speed_kmh":
                    speed,

                "acceleration_ms2":
                    acceleration,

                "wheel_power_kw":
                    current_power,

                "predicted_peak_kw":
                    float(
                        np.max(
                            future_prediction
                        )
                    ),

                "predicted_min_kw":
                    float(
                        np.min(
                            future_prediction
                        )
                    ),

                "predicted_average_kw":
                    float(
                        np.mean(
                            np.maximum(
                                future_prediction,
                                0.0,
                            )
                        )
                    ),

                "ice_command_kw":
                    ice_command,

                "motor_command_kw":
                    motor_command,

                "regen_command_kw":
                    regen_command,

                "actual_ice_kw":
                    actual_ice,

                "actual_motor_kw":
                    actual_motor,

                "actual_wheel_kw":
                    actual_wheel,

                "tracking_error_kw":
                    tracking_error,

                "fuel_used_l":
                    fuel_used,

                "regen_power_kw":
                    actual_regen,

                "mechanical_braking_kw":
                    mechanical_braking,

                "soc_before":
                    soc,

                "soc_after":
                    vehicle.soc,

                "mode":
                    mode,

                "prediction_time_ms":
                    prediction_time_ms,

                "decision_time_ms":
                    decision_time_ms,

                "mpc_cost":
                    float(
                        decision.get(
                            "cost",
                            0.0,
                        )
                    ),

                "selected_motor_fraction":
                    decision.get(
                        "selected_motor_fraction",
                        0.0,
                    ),

                "predicted_terminal_soc":
                    decision.get(
                        "terminal_soc_prediction",
                        vehicle.soc,
                    ),

                "predicted_horizon_fuel_l":
                    decision.get(
                        "predicted_horizon_fuel_l",
                        0.0,
                    ),
            }
        )

        # ----------------------------------------------------
        # UPDATE STATE
        # ----------------------------------------------------

        soc = vehicle.soc

        previous_power = (
            current_power
        )

        previous_speed = speed

    # ========================================================
    # CYCLE SUMMARY
    # ========================================================

    cycle_df = pd.DataFrame(
        cycle_rows
    )

    cycle_mae = cycle_df[
        "tracking_error_kw"
    ].mean()

    cycle_regen = (
        cycle_df[
            "regen_power_kw"
        ].sum()
        * DT
        / 3600.0
    )

    mean_decision_time = np.mean(
        decision_times
    )

    all_results.extend(
        cycle_rows
    )

    print(
        f"fuel={fuel_total:.6f} L "
        f"SoC={vehicle.soc:.4f} "
        f"regen={cycle_regen:.4f} kWh "
        f"MAE={cycle_mae:.4f} kW "
        f"MPC={mean_decision_time:.3f} ms"
    )


# ============================================================
# SAVE
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)


# ============================================================
# GLOBAL METRICS
# ============================================================

total_fuel = results_df[
    "fuel_used_l"
].sum()

minimum_soc = results_df[
    "soc_after"
].min()

maximum_soc = results_df[
    "soc_after"
].max()

mean_tracking_error = (
    results_df[
        "tracking_error_kw"
    ].mean()
)

max_tracking_error = (
    results_df[
        "tracking_error_kw"
    ].max()
)

total_regen_energy = (
    results_df["regen_power_kw"].sum()
    * DT
    / 3600.0
)

total_mechanical_braking = (
    results_df["mechanical_braking_kw"].sum()
    * DT
    / 3600.0
)

mean_prediction_time = (
    results_df["prediction_time_ms"].mean()
)

mean_decision_time = (
    results_df["decision_time_ms"].mean()
)

max_decision_time = (
    results_df["decision_time_ms"].max()
)

mean_total_compute = (
    results_df["prediction_time_ms"]
    + results_df["decision_time_ms"]
).mean()



