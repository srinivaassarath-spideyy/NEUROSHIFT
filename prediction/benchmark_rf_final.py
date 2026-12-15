import pandas as pd
import numpy as np
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_FILE = "data/final_prediction_dataset.csv"

TRAIN_CYCLES = list(range(1, 17))
TEST_CYCLES = list(range(17, 21))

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


df = pd.read_csv(DATA_FILE)

train_df = df[df["cycle_id"].isin(TRAIN_CYCLES)].copy()
test_df = df[df["cycle_id"].isin(TEST_CYCLES)].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGETS]

X_test = test_df[FEATURES]
y_test = test_df[TARGETS]


print("\n========================================")
print("NEUROSHIFT RANDOM FOREST BENCHMARK")
print("========================================")

print(f"Training samples : {len(train_df)}")
print(f"Testing samples  : {len(test_df)}")
print(f"Train cycles     : {TRAIN_CYCLES}")
print(f"Test cycles      : {TEST_CYCLES}")


# -------------------------------------------------
# TRAIN
# -------------------------------------------------

start = time.perf_counter()

rf = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
)

rf.fit(X_train, y_train)

training_time = time.perf_counter() - start


# -------------------------------------------------
# INFERENCE
# -------------------------------------------------

start = time.perf_counter()

pred = rf.predict(X_test)

inference_time = time.perf_counter() - start

inference_ms_per_sample = (
    inference_time / len(X_test)
) * 1000


# -------------------------------------------------
# METRICS
# -------------------------------------------------

mae = mean_absolute_error(
    y_test,
    pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        pred
    )
)


# -------------------------------------------------
# HORIZON METRICS
# -------------------------------------------------

print("\nOVERALL PERFORMANCE")

print(f"MAE  : {mae:.4f} kW")
print(f"RMSE : {rmse:.4f} kW")

print("\nTIMING")

print(
    f"Training time        : "
    f"{training_time:.4f} s"
)

print(
    f"Inference time       : "
    f"{inference_ms_per_sample:.6f} ms/sample"
)


print("\nHORIZON PERFORMANCE")

for i in range(15):

    horizon_mae = mean_absolute_error(
        y_test.iloc[:, i],
        pred[:, i]
    )

    horizon_rmse = np.sqrt(
        mean_squared_error(
            y_test.iloc[:, i],
            pred[:, i]
        )
    )

    print(
        f"t+{i+1:02d} | "
        f"MAE={horizon_mae:8.4f} kW | "
        f"RMSE={horizon_rmse:8.4f} kW"
    )


# -------------------------------------------------
# RANGE
# -------------------------------------------------

print("\nPREDICTION RANGE")

print(
    f"Minimum prediction : "
    f"{pred.min():.4f} kW"
)

print(
    f"Maximum prediction : "
    f"{pred.max():.4f} kW"
)

print("\nACTUAL TEST TARGET RANGE")

print(
    f"Minimum target : "
    f"{y_test.values.min():.4f} kW"
)

print(
    f"Maximum target : "
    f"{y_test.values.max():.4f} kW"
)


# -------------------------------------------------
# PER-CYCLE
# -------------------------------------------------

print("\nPER-CYCLE PERFORMANCE")

for cycle in TEST_CYCLES:

    mask = test_df["cycle_id"].values == cycle

    cycle_true = y_test.values[mask]
    cycle_pred = pred[mask]

    cycle_mae = mean_absolute_error(
        cycle_true,
        cycle_pred
    )

    cycle_rmse = np.sqrt(
        mean_squared_error(
            cycle_true,
            cycle_pred
        )
    )

    print(
        f"Cycle {cycle:02d} | "
        f"MAE={cycle_mae:8.4f} kW | "
        f"RMSE={cycle_rmse:8.4f} kW"
    )


print("\n========================================")
print("BENCHMARK COMPLETE")
print("========================================")
