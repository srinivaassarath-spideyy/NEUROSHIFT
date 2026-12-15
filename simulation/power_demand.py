import pandas as pd
import matplotlib.pyplot as plt

from vehicle_model import Vehicle


# -----------------------------------------
# LOAD DRIVING CYCLE
# -----------------------------------------

drive_cycle = pd.read_csv("data/driving_cycle.csv")

vehicle = Vehicle()


# -----------------------------------------
# CALCULATE POWER DEMAND
# -----------------------------------------

results = []

for _, row in drive_cycle.iterrows():

    speed = row["speed_ms"]
    acceleration = row["acceleration_ms2"]

    physics = vehicle.calculate_forces(
        speed=speed,
        acceleration=acceleration
    )

    results.append({
        "time_s": row["time_s"],
        "speed_kmh": row["speed_kmh"],
        "acceleration_ms2": acceleration,
        "tractive_force_N": physics["F_total"],
        "wheel_power_W": physics["power_wheel"]
    })


power_data = pd.DataFrame(results)


# Convert power to kW
power_data["wheel_power_kW"] = (
    power_data["wheel_power_W"] / 1000
)


# -----------------------------------------
# SAVE RESULTS
# -----------------------------------------

power_data.to_csv(
    "data/power_demand.csv",
    index=False
)


# -----------------------------------------
# STATISTICS
# -----------------------------------------

max_power = power_data["wheel_power_kW"].max()
min_power = power_data["wheel_power_kW"].min()
average_power = power_data["wheel_power_kW"].mean()


print("================================")
print("   NEUROSHIFT POWER DEMAND")
print("================================")

print(f"Maximum power : {max_power:.2f} kW")
print(f"Minimum power : {min_power:.2f} kW")
print(f"Average power : {average_power:.2f} kW")

print("================================")
print("POWER DEMAND PREVIEW")
print("================================")

print(
    power_data[
        [
            "time_s",
            "speed_kmh",
            "acceleration_ms2",
            "tractive_force_N",
            "wheel_power_kW"
        ]
    ].head(10)
)

print("================================")
print("Saved to: data/power_demand.csv")
print("================================")


# -----------------------------------------
# POWER DEMAND GRAPH
# -----------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    power_data["time_s"],
    power_data["wheel_power_kW"],
    linewidth=2
)

plt.axhline(
    0,
    linewidth=1
)

plt.xlabel("Time (s)")
plt.ylabel("Wheel Power Demand (kW)")
plt.title("NEUROSHIFT Wheel Power Demand")

plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/power_demand.png",
    dpi=200
)

plt.show()
