import pandas as pd

BASELINE = "data/multi_cycle_baseline.csv"
V3 = "data/multi_cycle_mpc_v3_predictive.csv"

BATTERY_KWH = 1.3
FUEL_ENERGY_KWH_PER_L = 9.7


def analyze_baseline(path):
    df = pd.read_csv(path)
    rows = []

    for cycle in sorted(df["cycle_id"].unique()):
        c = df[df["cycle_id"] == cycle]

        initial_soc = c["soc_before"].iloc[0]
        final_soc = c["soc_after"].iloc[-1]

        fuel_l = c["fuel_used_l"].sum()
        fuel_energy = fuel_l * FUEL_ENERGY_KWH_PER_L

        battery_delta = (final_soc - initial_soc) * BATTERY_KWH

        regen = c["regen_power_kw"].sum() / 3600

        rows.append({
            "cycle": cycle,
            "fuel_l": fuel_l,
            "fuel_energy_kwh": fuel_energy,
            "battery_delta_kwh": battery_delta,
            "regen_kwh": regen,
            "final_soc": final_soc,
            "tracking_error": c["power_balance_error_kw"].abs().mean()
        })

    return pd.DataFrame(rows)


def analyze_v3(path):
    df = pd.read_csv(path)
    rows = []

    for cycle in sorted(df["cycle"].unique()):
        c = df[df["cycle"] == cycle]

        initial_soc = c["soc_before"].iloc[0]
        final_soc = c["soc_after"].iloc[-1]

        fuel_l = c["fuel_used_l"].sum()
        fuel_energy = fuel_l * FUEL_ENERGY_KWH_PER_L

        battery_delta = (final_soc - initial_soc) * BATTERY_KWH

        regen = c["regen_power_kw"].sum() / 3600

        rows.append({
            "cycle": cycle,
            "fuel_l": fuel_l,
            "fuel_energy_kwh": fuel_energy,
            "battery_delta_kwh": battery_delta,
            "regen_kwh": regen,
            "final_soc": final_soc,
            "tracking_error": c["tracking_error_kw"].mean()
        })

    return pd.DataFrame(rows)


base = analyze_baseline(BASELINE)
v3 = analyze_v3(V3)

m = base.merge(
    v3,
    on="cycle",
    suffixes=("_baseline", "_v3")
)

m["equivalent_energy_baseline_kwh"] = (
    m["fuel_energy_kwh_baseline"]
    - m["battery_delta_kwh_baseline"]
)

m["equivalent_energy_v3_kwh"] = (
    m["fuel_energy_kwh_v3"]
    - m["battery_delta_kwh_v3"]
)


print()
print("=" * 110)
print("NEUROSHIFT — ENERGY-EQUIVALENT ANALYSIS")
print("=" * 110)

print()
print(
    f"{'Cycle':<8}"
    f"{'Base Fuel':>12}"
    f"{'V3 Fuel':>12}"
    f"{'Base ΔE':>12}"
    f"{'V3 ΔE':>12}"
    f"{'Base Eq.E':>14}"
    f"{'V3 Eq.E':>14}"
)

print("-" * 110)

for _, r in m.iterrows():
    print(
        f"{int(r['cycle']):<8}"
        f"{r['fuel_l_baseline']:>12.6f}"
        f"{r['fuel_l_v3']:>12.6f}"
        f"{r['battery_delta_kwh_baseline']:>12.4f}"
        f"{r['battery_delta_kwh_v3']:>12.4f}"
        f"{r['equivalent_energy_baseline_kwh']:>14.4f}"
        f"{r['equivalent_energy_v3_kwh']:>14.4f}"
    )

print("-" * 110)

base_eq = m["equivalent_energy_baseline_kwh"].sum()
v3_eq = m["equivalent_energy_v3_kwh"].sum()

base_fuel = m["fuel_l_baseline"].sum()
v3_fuel = m["fuel_l_v3"].sum()

base_battery = m["battery_delta_kwh_baseline"].sum()
v3_battery = m["battery_delta_kwh_v3"].sum()

print()
print("20-CYCLE AGGREGATE")
print("-" * 70)

print(f"Baseline fuel              : {base_fuel:.6f} L")
print(f"V3 fuel                    : {v3_fuel:.6f} L")

print(f"Baseline battery ΔE        : {base_battery:.6f} kWh")
print(f"V3 battery ΔE              : {v3_battery:.6f} kWh")

print(f"Baseline equivalent energy : {base_eq:.6f} kWh")
print(f"V3 equivalent energy       : {v3_eq:.6f} kWh")

difference = (v3_eq - base_eq) / base_eq * 100

print(f"V3 vs baseline change      : {difference:+.2f}%")

print()
print("TRACKING")
print("-" * 70)

print(
    f"Baseline mean error        : "
    f"{m['tracking_error_baseline'].mean():.6f} kW"
)

print(
    f"V3 mean error              : "
    f"{m['tracking_error_v3'].mean():.6f} kW"
)

print()
print("=" * 110)
print("NOTE: This is an energy-accounting diagnostic.")
print("The 20 cycles are independent experiments, each starting at 60% SoC.")
print("=" * 110)
