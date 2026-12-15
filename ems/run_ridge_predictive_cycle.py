import os
import time
import joblib
import numpy as np
import pandas as pd

from simulation.hybrid_powertrain import HybridPowertrain
from ems.predictive_ems import PredictiveEMS


CYCLE_DIR = "data/driving_cycles"

MODEL_FILE = (
    "results/models/"
    "neuroshift_constrained_ridge.joblib"
)

OUTPUT_FILE = (
    "data/multi_cycle_ridge_predictive.csv"
)

FEATURES = [
    "speed_kmh",
    "acceleration_ms2",
    "wheel_power_kw",
    "previous_power_kw",
    "power_change_kw",
    "speed_change_kmh",
    "soc_before",
]

TARGETS = [
    f"target_t+{i}"
    for i in range(1, 16)
]

MIN_PREDICTION_KW = -150.0
MAX_PREDICTION_KW = 133.5


def calculate_wheel_power(speed_kmh, acceleration_ms2):
    mass = 1650.0
    gravity = 9.81
    air_density = 1.225
    drag_coefficient = 0.29
    frontal_area = 2.2
    rolling_coefficient = 0.012

    speed_ms = speed_kmh / 3.6

    F_acc = mass * acceleration_ms2
    F_roll = rolling_coefficient * mass * gravity
    F_aero = 0.5 * air_density * drag_coefficient * frontal_area * speed_ms**2
    F_total = F_acc + F_roll + F_aero

    return (F_total * speed_ms) / 1000.0


def constrain_prediction(prediction):
    return np.clip(
        prediction,
        MIN_PREDICTION_KW,
        MAX_PREDICTION_KW,
    )


print()
print("=" * 70)
print("NEUROSHIFT RIDGE PREDICTIVE EMS")
print("=" * 70)

print(f"Model : {MODEL_FILE}")
print(f"Output: {OUTPUT_FILE}")

model = joblib.load(MODEL_FILE)


all_records = []
cycle_summaries = []

cycle_files = sorted(
    [
        f
        for f in os.listdir(CYCLE_DIR)
        if f.endswith(".csv")
    ]
)

print()
print(f"Cycles found : {len(cycle_files)}")

for cycle_number, filename in enumerate(cycle_files, start=1):

    path = os.path.join(
        CYCLE_DIR,
        filename,
    )

    df = pd.read_csv(path)

    # Fresh vehicle/controller for each cycle.
    powertrain = HybridPowertrain(
        initial_soc=0.60
    )

    ems = PredictiveEMS()

    previous_power_kw = 0.0
    previous_speed_kmh = 0.0

    cycle_fuel = 0.0
    cycle_regen_energy = 0.0
    cycle_mechanical_braking = 0.0
    cycle_errors = []

    cycle_predictions = []

    for _, row in df.iterrows():

        time_s = float(row["time_s"])

        speed_kmh = float(
            row["speed_kmh"]
        )

        acceleration_ms2 = float(
            row["acceleration_ms2"]
        )

        wheel_power_kw = calculate_wheel_power(
            speed_kmh,
            acceleration_ms2,
        )

        power_change_kw = (
            wheel_power_kw
            - previous_power_kw
        )

        speed_change_kmh = (
            speed_kmh
            - previous_speed_kmh
        )

        soc_before = powertrain.soc

        X = pd.DataFrame(
            [[
                speed_kmh,
                acceleration_ms2,
                wheel_power_kw,
                previous_power_kw,
                power_change_kw,
                speed_change_kmh,
                soc_before,
            ]],
            columns=FEATURES,
        )

        # 15-second prediction.
        inference_start = time.perf_counter()

        raw_prediction = model.predict(X)[0]

        inference_ms = (
            time.perf_counter()
            - inference_start
        ) * 1000.0

        future_prediction = constrain_prediction(
            raw_prediction
        )

        cycle_predictions.extend(
            future_prediction.tolist()
        )

        # Predictive EMS decision.
        decision = ems.decide(
            wheel_power_kw,
            soc_before,
            future_prediction,
        )

        current_power = wheel_power_kw

        actual_ice = 0.0
        actual_motor = 0.0
        actual_regen = 0.0
        fuel_used = 0.0
        mechanical_braking = 0.0
        actual_wheel = 0.0

        # -------------------------
        # BRAKING
        # -------------------------
        if current_power < -1.0:

            regen_request = min(
                abs(current_power),
                abs(
                    decision.get(
                        "regen_power_kw",
                        0.0,
                    )
                ),
                30.0,
            )

            regen_result = (
                powertrain.regenerative_braking(
                    -regen_request
                )
            )

            actual_regen = (
                regen_result[
                    "battery_charge_power_kw"
                ]
            )

            actual_regen_wheel = (
                -regen_result[
                    "wheel_power_kw"
                ]
            )

            mechanical_braking = max(
                0.0,
                abs(current_power)
                - actual_regen_wheel,
            )

            actual_wheel = (
                -actual_regen_wheel
                - mechanical_braking
            )

            cycle_regen_energy += (
                actual_regen * 1.0 / 3600.0
            )

            cycle_mechanical_braking += (
                mechanical_braking
                * 1.0
                / 3600.0
            )

        # -------------------------
        # PROPULSION
        # -------------------------
        elif current_power > 1.0:

            result = powertrain.propulsion_step(
                decision.get(
                    "ice_power_kw",
                    0.0,
                ),
                decision.get(
                    "motor_power_kw",
                    0.0,
                ),
                dt_s=1.0,
            )

            actual_ice = result[
                "ice_power_kw"
            ]

            actual_motor = result[
                "motor_power_kw"
            ]

            actual_wheel = result[
                "wheel_power_kw"
            ]

            fuel_used = result[
                "fuel_used_l"
            ]

            cycle_fuel += fuel_used

        # -------------------------
        # IDLE
        # -------------------------
        else:
            actual_wheel = 0.0

        # Power balance.
        if current_power >= 0:
            balance_error = abs(
                current_power
                - actual_wheel
            )
        else:
            total_braking = (
                abs(actual_wheel)
            )

            balance_error = abs(
                abs(current_power)
                - total_braking
            )

        cycle_errors.append(
            balance_error
        )

        all_records.append({
            "cycle_id": cycle_number,
            "cycle_name": filename,
            "time_s": time_s,
            "speed_kmh": speed_kmh,
            "acceleration_ms2": acceleration_ms2,
            "wheel_power_kw": wheel_power_kw,

            "previous_power_kw":
                previous_power_kw,

            "power_change_kw":
                power_change_kw,

            "speed_change_kmh":
                speed_change_kmh,

            "soc_before":
                soc_before,

            "soc_after":
                powertrain.soc,

            "predicted_min_kw":
                float(np.min(
                    future_prediction
                )),

            "predicted_peak_kw":
                float(np.max(
                    future_prediction
                )),

            "prediction_inference_ms":
                inference_ms,

            "ice_power_kw":
                actual_ice,

            "motor_power_kw":
                actual_motor,

            "regen_power_kw":
                actual_regen,

            "mechanical_braking_kw":
                mechanical_braking,

            "actual_wheel_power_kw":
                actual_wheel,

            "balance_error_kw":
                balance_error,

            "fuel_used_l":
                fuel_used,

            "mode":
                decision.get(
                    "mode",
                    "UNKNOWN",
                ),
        })

        previous_power_kw = (
            wheel_power_kw
        )

        previous_speed_kmh = (
            speed_kmh
        )

    final_soc = powertrain.soc

    cycle_mae = np.mean(
        np.abs(cycle_errors)
    )

    cycle_summaries.append({
        "cycle_id": cycle_number,
        "cycle_name": filename,
        "fuel_l": cycle_fuel,
        "final_soc": final_soc,
        "regen_kwh": cycle_regen_energy,
        "mechanical_braking_kwh":
            cycle_mechanical_braking,
        "mean_balance_error_kw":
            cycle_mae,
    })

    print(
        f"{cycle_number:02d} "
        f"{filename:<25} "
        f"fuel={cycle_fuel:.6f} L "
        f"SoC={final_soc:.4f} "
        f"regen={cycle_regen_energy:.4f} kWh "
        f"MAE={cycle_mae:.4f} kW"
    )


# ---------------------------------------
# SAVE RESULTS
# ---------------------------------------

results_df = pd.DataFrame(
    all_records
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

summary_df = pd.DataFrame(
    cycle_summaries
)

total_fuel = summary_df[
    "fuel_l"
].sum()

min_soc = results_df[
    "soc_after"
].min()

max_soc = results_df[
    "soc_after"
].max()

total_regen = summary_df[
    "regen_kwh"
].sum()

total_mechanical = summary_df[
    "mechanical_braking_kwh"
].sum()

mean_tracking_error = results_df[
    "balance_error_kw"
].mean()

max_tracking_error = results_df[
    "balance_error_kw"
].max()

mean_inference = results_df[
    "prediction_inference_ms"
].mean()

prediction_min = results_df[
    "predicted_min_kw"
].min()

prediction_max = results_df[
    "predicted_peak_kw"
].max()


print()
print("=" * 70)
print("NEUROSHIFT RIDGE PREDICTIVE RESULTS")
print("=" * 70)

print(
    f"Cycles                  : "
    f"{len(summary_df)}"
)

print(
    f"Total fuel              : "
    f"{total_fuel:.6f} L"
)

print(
    f"Min SoC                 : "
    f"{min_soc * 100:.2f}%"
)

print(
    f"Max SoC                 : "
    f"{max_soc * 100:.2f}%"
)

print(
    f"Mean tracking error     : "
    f"{mean_tracking_error:.6f} kW"
)

print(
    f"Max tracking error      : "
    f"{max_tracking_error:.6f} kW"
)

print(
    f"Total regen energy      : "
    f"{total_regen:.6f} kWh"
)

print(
    f"Total mechanical brake  : "
    f"{total_mechanical:.6f} kWh"
)

print(
    f"Mean Ridge inference    : "
    f"{mean_inference:.4f} ms"
)

print(
    f"Prediction minimum      : "
    f"{prediction_min:.2f} kW"
)

print(
    f"Prediction maximum      : "
    f"{prediction_max:.2f} kW"
)

print()
print("OUTPUT")
print(
    f"Saved to                : "
    f"{OUTPUT_FILE}"
)

print()
print("=" * 70)
print("RIDGE PREDICTIVE SIMULATION COMPLETE")
print("=" * 70)


