class HybridPowertrain:

    def __init__(
        self,
        ice_max_power_kw=100.0,
        motor_max_power_kw=45.0,
        battery_capacity_kwh=1.3,
        initial_soc=0.60,
        min_soc=0.20,
        max_soc=0.90,
        drivetrain_efficiency=0.92,
        motor_efficiency=0.90,
        regen_efficiency=0.75,
        max_regen_power_kw=30.0,
        fuel_energy_kwh_per_liter=9.7,
        engine_efficiency=0.32,
    ):
        self.ice_max_power_kw = ice_max_power_kw
        self.motor_max_power_kw = motor_max_power_kw
        self.battery_capacity_kwh = battery_capacity_kwh

        self.soc = initial_soc
        self.min_soc = min_soc
        self.max_soc = max_soc

        self.drivetrain_efficiency = drivetrain_efficiency
        self.motor_efficiency = motor_efficiency
        self.regen_efficiency = regen_efficiency
        self.max_regen_power_kw = max_regen_power_kw

        self.fuel_energy_kwh_per_liter = fuel_energy_kwh_per_liter
        self.engine_efficiency = engine_efficiency

    def discharge_battery(self, power_kw, dt_s):
        power_kw = max(0.0, power_kw)

        available_kwh = (
            self.soc - self.min_soc
        ) * self.battery_capacity_kwh

        requested_kwh = power_kw * dt_s / 3600.0

        actual_kwh = min(
            requested_kwh,
            max(0.0, available_kwh)
        )

        self.soc -= actual_kwh / self.battery_capacity_kwh

        self.soc = max(
            self.min_soc,
            min(self.max_soc, self.soc)
        )

        return actual_kwh * 3600.0 / dt_s

    def charge_battery(self, power_kw, dt_s):
        power_kw = max(0.0, power_kw)

        available_kwh = (
            self.max_soc - self.soc
        ) * self.battery_capacity_kwh

        requested_kwh = power_kw * dt_s / 3600.0

        actual_kwh = min(
            requested_kwh,
            max(0.0, available_kwh)
        )

        self.soc += actual_kwh / self.battery_capacity_kwh

        self.soc = max(
            self.min_soc,
            min(self.max_soc, self.soc)
        )

        return actual_kwh * 3600.0 / dt_s

    def consume_fuel(self, ice_power_kw, dt_s):
        ice_power_kw = max(
            0.0,
            min(self.ice_max_power_kw, ice_power_kw)
        )

        mechanical_kwh = ice_power_kw * dt_s / 3600.0

        fuel_kwh = mechanical_kwh / self.engine_efficiency

        return fuel_kwh / self.fuel_energy_kwh_per_liter

    def propulsion_step(
        self,
        ice_power_kw,
        motor_power_kw,
        dt_s=1.0,
    ):
        ice_power_kw = max(
            0.0,
            min(self.ice_max_power_kw, ice_power_kw)
        )

        motor_power_kw = max(
            0.0,
            min(self.motor_max_power_kw, motor_power_kw)
        )

        actual_motor_power_kw = self.discharge_battery(
            motor_power_kw,
            dt_s
        )

        ice_wheel_power_kw = (
            ice_power_kw *
            self.drivetrain_efficiency
        )

        motor_wheel_power_kw = (
            actual_motor_power_kw *
            self.motor_efficiency
        )

        wheel_power_kw = (
            ice_wheel_power_kw +
            motor_wheel_power_kw
        )

        fuel_used_l = self.consume_fuel(
            ice_power_kw,
            dt_s
        )

        return {
            "ice_power_kw": ice_power_kw,
            "motor_power_kw": actual_motor_power_kw,
            "wheel_power_kw": wheel_power_kw,
            "ice_wheel_power_kw": ice_wheel_power_kw,
            "motor_wheel_power_kw": motor_wheel_power_kw,
            "fuel_used_l": fuel_used_l,
            "soc": self.soc,
        }

    def regenerative_braking(
        self,
        wheel_power_kw,
        dt_s=1.0,
    ):
        wheel_power_kw = min(0.0, wheel_power_kw)

        braking_power_kw = min(
            abs(wheel_power_kw),
            self.max_regen_power_kw
        )

        battery_charge_power_kw = (
            braking_power_kw *
            self.regen_efficiency
        )

        actual_charge_power_kw = self.charge_battery(
            battery_charge_power_kw,
            dt_s
        )

        return {
            "regen_power_kw": braking_power_kw,
            "battery_charge_power_kw": actual_charge_power_kw,
            "wheel_power_kw": -braking_power_kw,
            "fuel_used_l": 0.0,
            "soc": self.soc,
        }

    def step(
        self,
        wheel_power_kw,
        ice_power_kw=0.0,
        motor_power_kw=0.0,
        dt_s=1.0,
    ):
        if wheel_power_kw < -1e-9:
            result = self.regenerative_braking(
                wheel_power_kw,
                dt_s
            )

            result["mode"] = "REGENERATIVE_BRAKING"

            return result

        if wheel_power_kw > 1e-9:
            result = self.propulsion_step(
                ice_power_kw,
                motor_power_kw,
                dt_s
            )

            result["mode"] = "PROPULSION"

            return result

        return {
            "ice_power_kw": 0.0,
            "motor_power_kw": 0.0,
            "wheel_power_kw": 0.0,
            "ice_wheel_power_kw": 0.0,
            "motor_wheel_power_kw": 0.0,
            "fuel_used_l": 0.0,
            "soc": self.soc,
            "mode": "IDLE",
        }


if __name__ == "__main__":

    print("=" * 60)
    print("NEUROSHIFT HYBRID POWERTRAIN TEST")
    print("=" * 60)

    hybrid = HybridPowertrain(initial_soc=0.60)

    print("\nPROPULSION TEST")

    result = hybrid.propulsion_step(
        ice_power_kw=20.0,
        motor_power_kw=15.0,
        dt_s=1.0
    )

    expected = 20.0 * 0.92 + 15.0 * 0.90

    print(f"ICE power      : {result['ice_power_kw']:.4f} kW")
    print(f"Motor power    : {result['motor_power_kw']:.4f} kW")
    print(f"Wheel power    : {result['wheel_power_kw']:.4f} kW")
    print(f"Expected wheel : {expected:.4f} kW")
    print(f"Fuel used      : {result['fuel_used_l']:.6f} L")
    print(f"SoC            : {result['soc']:.4f}")

    print("\nREGEN TEST")

    result = hybrid.regenerative_braking(
        wheel_power_kw=-25.0,
        dt_s=1.0
    )

    print(f"Regen power    : {result['regen_power_kw']:.4f} kW")
    print(
        f"Battery charge : "
        f"{result['battery_charge_power_kw']:.4f} kW"
    )
    print(f"Wheel power    : {result['wheel_power_kw']:.4f} kW")
    print(f"SoC            : {result['soc']:.4f}")

    print("\nUNIFIED STEP TEST")

    demand = 30.0

    result = hybrid.step(
        wheel_power_kw=demand,
        ice_power_kw=20.0,
        motor_power_kw=10.0,
        dt_s=1.0
    )

    error = result["wheel_power_kw"] - demand

    print(f"Requested wheel : {demand:.4f} kW")
    print(
        f"Actual wheel    : "
        f"{result['wheel_power_kw']:.4f} kW"
    )
    print(f"Balance error   : {error:.6f} kW")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
