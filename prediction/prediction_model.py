import json
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES = [
    "speed_kmh",
    "acceleration_ms2",
    "wheel_power_kw",
    "previous_power_kw",
    "power_change_kw",
    "speed_change_kmh",
    "soc"
]

TARGETS = [
    f"target_power_t+{i}"
    for i in range(1, 16)
]


def main():

    print("========================================")
    print("      NEUROSHIFT PREDICTION MODEL")
    print("========================================")

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    df = pd.read_csv(
        "data/prediction_dataset.csv"
    )

    X = df[FEATURES]
    y = df[TARGETS]

    # --------------------------------------------------
    # Chronological train/test split
    # --------------------------------------------------
    #
    # We deliberately do NOT shuffle time-series data.
    #

    split_index = int(len(df) * 0.80)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print()
    print("DATASET")
    print("----------------------------------------")
    print(f"Total samples       : {len(df)}")
    print(f"Training samples    : {len(X_train)}")
    print(f"Testing samples     : {len(X_test)}")
    print(f"Input features      : {len(FEATURES)}")
    print(f"Prediction horizon  : 15 s")

    # --------------------------------------------------
    # Random Forest
    # --------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    print()
    print("TRAINING MODEL...")
    print("----------------------------------------")

    train_start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    train_time = (
        time.perf_counter() - train_start
    )

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    inference_start = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = (
        time.perf_counter() - inference_start
    )

    # Average inference time per sample
    inference_per_sample_ms = (
        inference_time /
        max(len(X_test), 1)
        * 1000
    )

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    y_true = y_test.to_numpy()

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    # Per-horizon MAE
    horizon_mae = []

    for i in range(15):

        error = mean_absolute_error(
            y_true[:, i],
            predictions[:, i]
        )

        horizon_mae.append(
            float(error)
        )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    import joblib

    joblib.dump(
        model,
        "prediction/neuroshift_predictor.joblib"
    )

    # --------------------------------------------------
    # Save metrics
    # --------------------------------------------------

    metrics = {
        "model": "RandomForestRegressor",
        "n_estimators": 200,
        "max_depth": 12,

        "total_samples": len(df),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),

        "prediction_horizon_s": 15,

        "mae_kw": float(mae),
        "rmse_kw": float(rmse),

        "training_time_s": float(train_time),
        "test_inference_time_s": float(inference_time),
        "inference_per_sample_ms": float(
            inference_per_sample_ms
        ),

        "horizon_mae_kw": horizon_mae
    }

    with open(
        "results/prediction_metrics.json",
        "w"
    ) as f:
        json.dump(
            metrics,
            f,
            indent=4
        )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print()
    print("MODEL PERFORMANCE")
    print("----------------------------------------")
    print(f"MAE                 : {mae:.4f} kW")
    print(f"RMSE                : {rmse:.4f} kW")
    print(f"Training time       : {train_time:.4f} s")
    print(
        f"Inference/sample   : "
        f"{inference_per_sample_ms:.4f} ms"
    )

    print()
    print("HORIZON MAE")
    print("----------------------------------------")

    for i, error in enumerate(
        horizon_mae,
        start=1
    ):
        print(
            f"t+{i:02d}s               : "
            f"{error:.4f} kW"
        )

    print()
    print("MODEL SAVED:")
    print(
        "  prediction/neuroshift_predictor.joblib"
    )

    print()
    print("METRICS SAVED:")
    print(
        "  results/prediction_metrics.json"
    )

    print()
    print("========================================")
    print("    PREDICTION MODEL COMPLETE")
    print("========================================")


if __name__ == "__main__":
    main()
