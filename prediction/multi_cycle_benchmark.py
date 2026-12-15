import os
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


# ============================================================
# NEUROSHIFT — MULTI-CYCLE PREDICTION BENCHMARK
# ============================================================

DATASET = "data/multi_cycle_prediction_dataset.csv"

HORIZON = 15

# Entire cycles are held out for testing.
TRAIN_CYCLES = list(range(1, 17))
TEST_CYCLES = list(range(17, 21))


FEATURES = [
    "speed_kmh",
    "acceleration_ms2",
    "wheel_power_kw",
    "previous_power_kw",
    "power_change_kw",
    "speed_change_kmh",
]

TARGETS = [
    f"target_t+{h}"
    for h in range(1, HORIZON + 1)
]


# ============================================================
# LOAD DATA
# ============================================================

print("\n========================================")
print("   NEUROSHIFT MULTI-CYCLE BENCHMARK")
print("========================================\n")

if not os.path.exists(DATASET):
    print(f"ERROR: Dataset not found: {DATASET}")
    print("Run:")
    print("python -m prediction.multi_cycle_dataset")
    raise SystemExit(1)

df = pd.read_csv(DATASET)

print(f"Dataset samples : {len(df)}")
print(f"Dataset columns : {len(df.columns)}")

# ------------------------------------------------------------
# SPLIT BY COMPLETE DRIVING CYCLE
# ------------------------------------------------------------

train_df = df[df["cycle_id"].isin(TRAIN_CYCLES)].copy()
test_df = df[df["cycle_id"].isin(TEST_CYCLES)].copy()

print(f"\nTraining cycles : {TRAIN_CYCLES}")
print(f"Testing cycles  : {TEST_CYCLES}")

print(f"Training samples: {len(train_df)}")
print(f"Testing samples : {len(test_df)}")


X_train = train_df[FEATURES]
Y_train = train_df[TARGETS]

X_test = test_df[FEATURES]
Y_test = test_df[TARGETS]


# ============================================================
# METRIC FUNCTION
# ============================================================

def evaluate_model(name, predictions):

    mae = mean_absolute_error(
        Y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            Y_test,
            predictions
        )
    )

    horizon_mae = []

    for i in range(HORIZON):

        value = mean_absolute_error(
            Y_test.iloc[:, i],
            predictions[:, i]
        )

        horizon_mae.append(value)

    return {
        "model": name,
        "mae_kw": mae,
        "rmse_kw": rmse,
        "horizon_mae": horizon_mae
    }


results = []


# ============================================================
# MODEL 1 — PERSISTENCE BASELINE
# ============================================================

print("\n----------------------------------------")
print("MODEL 1: PERSISTENCE BASELINE")
print("----------------------------------------")

start = time.perf_counter()

current_power = (
    X_test["wheel_power_kw"]
    .to_numpy()
    .reshape(-1, 1)
)

persistence_predictions = np.repeat(
    current_power,
    HORIZON,
    axis=1
)

inference_time = (
    time.perf_counter() - start
)

persistence_result = evaluate_model(
    "Persistence",
    persistence_predictions
)

persistence_result["inference_ms"] = (
    inference_time
    / len(X_test)
    * 1000
)

results.append(persistence_result)

print(
    f"MAE  : {persistence_result['mae_kw']:.3f} kW"
)

print(
    f"RMSE : {persistence_result['rmse_kw']:.3f} kW"
)

print(
    f"Inference: "
    f"{persistence_result['inference_ms']:.4f} ms/sample"
)


# ============================================================
# MODEL 2 — RANDOM FOREST
# ============================================================

print("\n----------------------------------------")
print("MODEL 2: RANDOM FOREST")
print("----------------------------------------")

rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

start = time.perf_counter()

rf.fit(
    X_train,
    Y_train
)

training_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

rf_predictions = rf.predict(
    X_test
)

inference_time = (
    time.perf_counter() - start
)

rf_result = evaluate_model(
    "Random Forest",
    rf_predictions
)

rf_result["training_s"] = training_time

rf_result["inference_ms"] = (
    inference_time
    / len(X_test)
    * 1000
)

results.append(rf_result)

print(
    f"MAE  : {rf_result['mae_kw']:.3f} kW"
)

print(
    f"RMSE : {rf_result['rmse_kw']:.3f} kW"
)

print(
    f"Training: {training_time:.3f} s"
)

print(
    f"Inference: "
    f"{rf_result['inference_ms']:.4f} ms/sample"
)


# ============================================================
# MODEL 3 — RIDGE REGRESSION
# ============================================================

print("\n----------------------------------------")
print("MODEL 3: RIDGE REGRESSION")
print("----------------------------------------")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)

ridge = Ridge(
    alpha=1.0
)

start = time.perf_counter()

ridge.fit(
    X_train_scaled,
    Y_train
)

training_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

ridge_predictions = ridge.predict(
    X_test_scaled
)

inference_time = (
    time.perf_counter() - start
)

ridge_result = evaluate_model(
    "Ridge",
    ridge_predictions
)

ridge_result["training_s"] = training_time

ridge_result["inference_ms"] = (
    inference_time
    / len(X_test)
    * 1000
)

results.append(ridge_result)

print(
    f"MAE  : {ridge_result['mae_kw']:.3f} kW"
)

print(
    f"RMSE : {ridge_result['rmse_kw']:.3f} kW"
)

print(
    f"Training: {training_time:.3f} s"
)

print(
    f"Inference: "
    f"{ridge_result['inference_ms']:.4f} ms/sample"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("        BENCHMARK SUMMARY")
print("========================================\n")

summary_rows = []

for result in results:

    summary_rows.append({
        "model": result["model"],
        "MAE_kW": result["mae_kw"],
        "RMSE_kW": result["rmse_kw"],
        "Inference_ms": result["inference_ms"]
    })

summary = pd.DataFrame(
    summary_rows
)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# HORIZON ANALYSIS
# ============================================================

print("\n========================================")
print("       HORIZON ERROR ANALYSIS")
print("========================================\n")

horizon_rows = []

for result in results:

    for h in range(HORIZON):

        horizon_rows.append({
            "model": result["model"],
            "horizon_s": h + 1,
            "MAE_kW": result["horizon_mae"][h]
        })

horizon_df = pd.DataFrame(
    horizon_rows
)

for result in results:

    print(
        f"\n{result['model']}"
    )

    for h in range(HORIZON):

        print(
            f"t+{h+1:02d}s : "
            f"{result['horizon_mae'][h]:.3f} kW"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)

summary.to_csv(
    "results/prediction_benchmark_summary.csv",
    index=False
)

horizon_df.to_csv(
    "results/prediction_horizon_errors.csv",
    index=False
)

print("\n========================================")
print("RESULTS SAVED")
print("========================================")

print(
    "results/prediction_benchmark_summary.csv"
)

print(
    "results/prediction_horizon_errors.csv"
)

print("\nBenchmark complete.\n")
