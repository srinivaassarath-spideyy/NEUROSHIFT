import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor


DATA_FILE = "data/final_prediction_dataset.csv"
MODEL_FILE = "results/models/neuroshift_constrained_ridge.joblib"

FEATURES = [
    "speed_kmh",
    "acceleration_ms2",
    "wheel_power_kw",
    "previous_power_kw",
    "power_change_kw",
    "speed_change_kmh",
    "soc_before",
]

TARGETS = [f"target_t+{i}" for i in range(1, 16)]

# Physical wheel-power limits based on the modeled hybrid powertrain.
# ICE: 100 kW * 0.92 drivetrain efficiency
# Motor: 45 kW * 0.90 motor efficiency
MAX_PROPULSION_KW = (100.0 * 0.92) + (45.0 * 0.90)

# Allow braking demand to be represented while preventing
# absurd extrapolated values from the linear model.
MIN_BRAKING_KW = -150.0
MAX_POWER_KW = MAX_PROPULSION_KW


def constrain_predictions(predictions):
    """
    Apply physical output bounds to the raw Ridge forecast.
    """
    constrained = np.asarray(predictions, dtype=float).copy()

    constrained = np.clip(
        constrained,
        MIN_BRAKING_KW,
        MAX_POWER_KW,
    )

    return constrained


print()
print("=" * 70)
print("NEUROSHIFT CONSTRAINED RIDGE TRAINING")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

train = df[df["cycle_id"] <= 16].copy()
test = df[df["cycle_id"] >= 17].copy()

X_train = train[FEATURES]
Y_train = train[TARGETS]

X_test = test[FEATURES]
Y_test = test[TARGETS]

print(f"Training samples    : {len(train)}")
print(f"Testing samples     : {len(test)}")
print(f"Features            : {len(FEATURES)}")
print(f"Forecast horizon    : 15 seconds")

# Train lightweight Ridge model.
model = MultiOutputRegressor(
    Ridge(alpha=10.0)
)

train_start = time.perf_counter()
model.fit(X_train, Y_train)
train_time = time.perf_counter() - train_start

# Raw predictions.
raw_predictions = model.predict(X_test)

# Apply physical constraints.
predictions = constrain_predictions(raw_predictions)

# Accuracy metrics.
mae = np.mean(
    np.abs(predictions - Y_test.values)
)

rmse = np.sqrt(
    np.mean(
        (predictions - Y_test.values) ** 2
    )
)

raw_min = raw_predictions.min()
raw_max = raw_predictions.max()

constrained_min = predictions.min()
constrained_max = predictions.max()

# Inference benchmark.
sample = X_test.iloc[[0]]

for _ in range(3):
    model.predict(sample)

N = 20

start = time.perf_counter()

for _ in range(N):
    model.predict(sample)

elapsed = time.perf_counter() - start

inference_ms = (elapsed / N) * 1000
prediction_rate = 1000 / inference_ms

# Model size.
os.makedirs(
    os.path.dirname(MODEL_FILE),
    exist_ok=True
)

joblib.dump(model, MODEL_FILE)

model_size_kb = os.path.getsize(MODEL_FILE) / 1024

print()
print("=" * 70)
print("CONSTRAINED RIDGE RESULTS")
print("=" * 70)

print(f"Train time              : {train_time:.4f} s")
print(f"Unseen-cycle MAE        : {mae:.4f} kW")
print(f"Unseen-cycle RMSE       : {rmse:.4f} kW")

print()
print("RAW RIDGE RANGE")
print(f"Minimum                 : {raw_min:.2f} kW")
print(f"Maximum                 : {raw_max:.2f} kW")

print()
print("CONSTRAINED RANGE")
print(f"Minimum                 : {constrained_min:.2f} kW")
print(f"Maximum                 : {constrained_max:.2f} kW")

print()
print("ECU INFERENCE")
print(f"Average inference       : {inference_ms:.4f} ms")
print(f"Equivalent rate         : {prediction_rate:.2f} predictions/sec")

print()
print("MODEL")
print(f"Saved to                : {MODEL_FILE}")
print(f"Model size              : {model_size_kb:.2f} KB")

print()
print("=" * 70)
print("CONSTRAINED RIDGE COMPLETE")
print("=" * 70)

