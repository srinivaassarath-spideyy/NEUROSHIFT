import pandas as pd
import numpy as np
import joblib
import json
import time
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "data/final_prediction_dataset.csv"

MODEL_DIR = Path("results/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "neuroshift_rf.joblib"
METADATA_FILE = MODEL_DIR / "neuroshift_rf_metadata.json"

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


# ============================================================
# LOAD DATA
# ============================================================

print("\n==============================================")
print("NEUROSHIFT FINAL RANDOM FOREST TRAINING")
print("==============================================")

df = pd.read_csv(DATA_FILE)

train_df = df[
    df["cycle_id"].isin(TRAIN_CYCLES)
].copy()

test_df = df[
    df["cycle_id"].isin(TEST_CYCLES)
].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGETS]

X_test = test_df[FEATURES]
y_test = test_df[TARGETS]

print(f"\nTotal dataset     : {len(df)} samples")
print(f"Training samples  : {len(train_df)}")
print(f"Testing samples   : {len(test_df)}")

print(f"\nTraining cycles   : {TRAIN_CYCLES}")
print(f"Testing cycles    : {TEST_CYCLES}")


# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining Random Forest...")

start = time.perf_counter()

model = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
)

model.fit(X_train, y_train)

training_time = time.perf_counter() - start

print(
    f"Training completed in "
    f"{training_time:.4f} seconds"
)


# ============================================================
# VALIDATION
# ============================================================

print("\nRunning unseen-cycle validation...")

start = time.perf_counter()

pred = model.predict(X_test)

inference_time = time.perf_counter() - start

inference_ms = (
    inference_time / len(X_test)
) * 1000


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


# ============================================================
# RESULTS
# ============================================================

print("\n==============================================")
print("FINAL MODEL VALIDATION")
print("==============================================")

print(f"\nMAE  : {mae:.4f} kW")
print(f"RMSE : {rmse:.4f} kW")

print(
    f"\nInference time : "
    f"{inference_ms:.6f} ms/sample"
)

print(
    f"Prediction range : "
    f"{pred.min():.4f} → {pred.max():.4f} kW"
)


# ============================================================
# HORIZON PERFORMANCE
# ============================================================

print("\nHORIZON PERFORMANCE")

horizon_results = []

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

    horizon_results.append({
        "horizon_s": i + 1,
        "mae_kw": horizon_mae,
        "rmse_kw": horizon_rmse,
    })

    print(
        f"t+{i+1:02d} | "
        f"MAE={horizon_mae:8.4f} kW | "
        f"RMSE={horizon_rmse:8.4f} kW"
    )


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)

print(
    f"\nModel saved to:"
    f"\n{MODEL_FILE}"
)


# ============================================================
# SAVE METADATA
# ============================================================

metadata = {
    "model": "RandomForestRegressor",
    "wrapper": "MultiOutputRegressor",
    "n_estimators": 300,
    "max_depth": 16,
    "min_samples_leaf": 2,
    "random_state": 42,

    "horizon_seconds": 15,

    "train_cycles": TRAIN_CYCLES,
    "test_cycles": TEST_CYCLES,

    "features": FEATURES,
    "targets": TARGETS,

    "training_samples": len(train_df),
    "testing_samples": len(test_df),

    "mae_kw": float(mae),
    "rmse_kw": float(rmse),

    "training_time_s": float(training_time),
    "inference_ms_per_sample": float(inference_ms),

    "prediction_min_kw": float(pred.min()),
    "prediction_max_kw": float(pred.max()),

    "horizon_results": horizon_results,
}

with open(
    METADATA_FILE,
    "w"
) as f:
    json.dump(
        metadata,
        f,
        indent=2
    )

print(
    f"Metadata saved to:"
    f"\n{METADATA_FILE}"
)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n==============================================")
print("FINAL RF MODEL READY")
print("==============================================")

print("\nNEUROSHIFT predictor:")
print("  Random Forest")
print("  15-second horizon")
print("  Train: cycles 1-16")
print("  Validate: cycles 17-20")

print("\nREADY FOR EMS INTEGRATION.")
