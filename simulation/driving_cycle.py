import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Simulation settings
dt = 1.0
total_time = 120

time = np.arange(0, total_time + dt, dt)

speed_kmh = np.zeros_like(time, dtype=float)


# -----------------------------------------
# CREATE SYNTHETIC DRIVING CYCLE
# -----------------------------------------

for i, t in enumerate(time):

    if t < 15:
        # Accelerate: 0 -> 50 km/h
        speed_kmh[i] = 50 * (t / 15)

    elif t < 35:
        # Cruise at 50 km/h
        speed_kmh[i] = 50

    elif t < 50:
        # Accelerate: 50 -> 80 km/h
        speed_kmh[i] = 50 + 30 * ((t - 35) / 15)

    elif t < 65:
        # Cruise at 80 km/h
        speed_kmh[i] = 80

    elif t < 80:
        # Decelerate: 80 -> 30 km/h
        speed_kmh[i] = 80 - 50 * ((t - 65) / 15)

    elif t < 90:
        # Cruise at 30 km/h
        speed_kmh[i] = 30

    elif t < 105:
        # Accelerate: 30 -> 70 km/h
        speed_kmh[i] = 30 + 40 * ((t - 90) / 15)

    elif t < 115:
        # Cruise at 70 km/h
        speed_kmh[i] = 70

    else:
        # Final stop
        speed_kmh[i] = 70 * (1 - (t - 115) / 5)


# Convert km/h -> m/s
speed_ms = speed_kmh / 3.6


# Calculate acceleration
acceleration = np.gradient(speed_ms, dt)


# Create dataframe
drive_cycle = pd.DataFrame({
    "time_s": time,
    "speed_kmh": speed_kmh,
    "speed_ms": speed_ms,
    "acceleration_ms2": acceleration
})


# Save dataset
drive_cycle.to_csv(
    "data/driving_cycle.csv",
    index=False
)


# -----------------------------------------
# DISPLAY INFORMATION
# -----------------------------------------

print("================================")
print("      NEUROSHIFT DRIVE CYCLE")
print("================================")

print(f"Duration       : {total_time} seconds")
print(f"Time step      : {dt} second")
print(f"Maximum speed  : {speed_kmh.max():.2f} km/h")
print(f"Data points    : {len(drive_cycle)}")

print("================================")
print("DATASET PREVIEW")
print("================================")

print(drive_cycle.head(10))

print("================================")
print("Saved to: data/driving_cycle.csv")
print("================================")


# -----------------------------------------
# PLOT DRIVING CYCLE
# -----------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    time,
    speed_kmh,
    linewidth=2
)

plt.xlabel("Time (s)")
plt.ylabel("Vehicle Speed (km/h)")
plt.title("NEUROSHIFT Synthetic Driving Cycle")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/driving_cycle.png",
    dpi=200
)

plt.show()
