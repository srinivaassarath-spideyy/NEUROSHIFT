import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# NEUROSHIFT — FINAL PREDICTOR TRAINING
# ============================================================

DATASET = "data/final_prediction_dataset.csv"

MODEL_DIR = "results/models"

HORIZON = 15

TRAIN_CYCLES = list(range(1, 17))
TEST_CYCLES = list(range(17, 21))


# ============================================================
# FEATURES
# ============================================================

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
    f"target_t+{h}"
    for h in range(1, HORIZON + 1)
]


# ============================================================
# LOAD DATA
# ============================================================

print("\n========================================")
print("   NEUROSHIFT FINAL PREDICTOR")
print("========================================\n")


if not os.path.exists(DATASET):

    print(
        f"ERROR: Dataset not found: {DATASET}"
    )

    print(
        "Run:"
    )

    print(
        "python -m prediction.build_final_dataset"
    )

    raise SystemExit(1)


df = pd.read_csv(DATASET)


print(
    f"Dataset samples : {len(df)}"
)

print(
    f"Dataset columns : {len(df.columns)}"
)


# ============================================================
# TRAIN / TEST SPLIT BY COMPLETE CYCLE
# ============================================================

train_df = df[
    df["cycle_id"].isin(TRAIN_CYCLES)
].copy()


test_df = df[
    df["cycle_id"].isin(TEST_CYCLES)
].copy()


print(
    f"\nTraining cycles : {TRAIN_CYCLES}"
)

print(
    f"Testing cycles  : {TEST_CYCLES}"
)

print(
    f"Training samples: {len(train_df)}"
)

print(
    f"Testing samples : {len(test_df)}"
)


# ============================================================
# INPUT / TARGET MATRICES
# ============================================================

X_train = train_df[FEATURES]

Y_train = train_df[TARGETS]

X_test = test_df[FEATURES]

Y_test = test_df[TARGETS]


# ============================================================
# METRIC FUNCTION
# ============================================================

def evaluate(
    name,
    predictions,
    training_time,
    inference_time,
):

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

    horizon_errors = []

    for i in range(HORIZON):

        error = mean_absolute_error(
            Y_test.iloc[:, i],
            predictions[:, i]
        )

        horizon_errors.append(
            error
        )

    inference_ms = (
        inference_time
        / len(X_test)
        * 1000
    )

    return {
        "model": name,
        "mae_kw": mae,
        "rmse_kw": rmse,
        "training_s": training_time,
        "inference_ms": inference_ms,
        "horizon_errors": horizon_errors,
    }


# ============================================================
# RIDGE
# ============================================================

print("\n----------------------------------------")
print("MODEL 1: RIDGE")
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


ridge_training_time = (
    time.perf_counter() - start
)


start = time.perf_counter()


ridge_predictions = ridge.predict(
    X_test_scaled
)


ridge_inference_time = (
    time.perf_counter() - start
)


ridge_result = evaluate(
    "Ridge",
    ridge_predictions,
    ridge_training_time,
    ridge_inference_time,
)


print(
    f"MAE : "
    f"{ridge_result['mae_kw']:.4f} kW"
)


print(
    f"RMSE: "
    f"{ridge_result['rmse_kw']:.4f} kW"
)


print(
    f"Training: "
    f"{ridge_result['training_s']:.4f} s"
)


print(
    f"Inference: "
    f"{ridge_result['inference_ms']:.6f} ms/sample"
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n----------------------------------------")
print("MODEL 2: RANDOM FOREST")
print("----------------------------------------")


rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)


start = time.perf_counter()


rf.fit(
    X_train,
    Y_train
)


rf_training_time = (
    time.perf_counter() - start
)


start = time.perf_counter()


rf_predictions = rf.predict(
    X_test
)


rf_inference_time = (
    time.perf_counter() - start
)


rf_result = evaluate(
    "Random Forest",
    rf_predictions,
    rf_training_time,
    rf_inference_time,
)


print(
    f"MAE : "
    f"{rf_result['mae_kw']:.4f} kW"
)


print(
    f"RMSE: "
    f"{rf_result['rmse_kw']:.4f} kW"
)


print(
    f"Training: "
    f"{rf_result['training_s']:.4f} s"
)


print(
    f"Inference: "
    f"{rf_result['inference_ms']:.6f} ms/sample"
)


# ============================================================
# MODEL COMPARISON
# ============================================================

print("\n========================================")
print("       FINAL MODEL COMPARISON")
print("========================================\n")


summary = pd.DataFrame([

    {
        "model":
            ridge_result["model"],

        "MAE_kW":
            ridge_result["mae_kw"],

        "RMSE_kW":
            ridge_result["rmse_kw"],

        "Training_s":
            ridge_result["training_s"],

        "Inference_ms":
            ridge_result["inference_ms"],
    },

    {
        "model":
            rf_result["model"],

        "MAE_kW":
            rf_result["mae_kw"],

        "RMSE_kW":
            rf_result["rmse_kw"],

        "Training_s":
            rf_result["training_s"],

        "Inference_ms":
            rf_result["inference_ms"],
    },

])


print(
    summary.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.6f}"
    )
)


# ============================================================
# HORIZON ERRORS
# ============================================================

print("\n========================================")
print("       HORIZON ERROR")
print("========================================\n")


horizon_rows = []


for result in [
    ridge_result,
    rf_result,
]:

    print(
        f"\n{result['model']}"
    )

    for h in range(HORIZON):

        error = (
            result["horizon_errors"][h]
        )

        print(
            f"t+{h+1:02d}s : "
            f"{error:.4f} kW"
        )

        horizon_rows.append({

            "model":
                result["model"],

            "horizon_s":
                h + 1,

            "MAE_kW":
                error,
        })


horizon_df = pd.DataFrame(
    horizon_rows
)


# ============================================================
# SELECT MODEL
# ============================================================

if (
    ridge_result["mae_kw"]
    <=
    rf_result["mae_kw"]
):

    selected_model = ridge

    selected_scaler = scaler

    selected_name = "Ridge"

else:

    selected_model = rf

    selected_scaler = None

    selected_name = "Random Forest"


print("\n========================================")
print("       DEPLOYMENT MODEL")
print("========================================\n")


print(
    f"Selected model: {selected_name}"
)


# ============================================================
# SAVE MODELS
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


if selected_name == "Ridge":

    joblib.dump(
        selected_model,
        os.path.join(
            MODEL_DIR,
            "neuroshift_ridge.joblib"
        )
    )

    joblib.dump(
        selected_scaler,
        os.path.join(
            MODEL_DIR,
            "neuroshift_scaler.joblib"
        )
    )

else:

    joblib.dump(
        selected_model,
        os.path.join(
            MODEL_DIR,
            "neuroshift_random_forest.joblib"
        )
    )


# ============================================================
# SAVE RESULTS
# ============================================================

summary.to_csv(
    "results/final_predictor_comparison.csv",
    index=False
)


horizon_df.to_csv(
    "results/final_predictor_horizon_errors.csv",
    index=False
)


# ============================================================
# SAVE METADATA
# ============================================================

metadata = {

    "selected_model":
        selected_name,

    "horizon_seconds":
        HORIZON,

    "train_cycles":
        TRAIN_CYCLES,

    "test_cycles":
        TEST_CYCLES,

    "features":
        FEATURES,

    "targets":
        TARGETS,

}


pd.Series(metadata).to_json(
    "results/final_predictor_metadata.json"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n========================================")
print("       TRAINING COMPLETE")
print("========================================\n")


print(
    "Saved model directory:"
)

print(
    MODEL_DIR
)


print(
    "\nSaved:"
)

print(
    "results/final_predictor_comparison.csv"
)

print(
    "results/final_predictor_horizon_errors.csv"
)

print(
    "results/final_predictor_metadata.json"
)

print("\n")
