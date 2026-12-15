class RuleBasedEMS:

    def __init__(
        self,
        motor_max_kw=45.0,
        ice_max_kw=100.0,
        high_soc=0.80,
        low_soc=0.35,
        electric_threshold_kw=25.0,
        max_regen_kw=30.0,
    ):
        self.motor_max_kw = motor_max_kw
        self.ice_max_kw = ice_max_kw
        self.high_soc = high_soc
        self.low_soc = low_soc
        self.electric_threshold_kw = electric_threshold_kw
        self.max_regen_kw = max_regen_kw

        self.ice_efficiency = 0.92
        self.motor_efficiency = 0.90

    def balanced_split(self, wheel_power_kw, motor_fraction):

        wheel_power_kw = max(0.0, wheel_power_kw)

        motor_wheel_kw = (
            wheel_power_kw *
            motor_fraction
        )

        ice_wheel_kw = (
            wheel_power_kw -
            motor_wheel_kw
        )

        motor_source_kw = (
            motor_wheel_kw /
            self.motor_efficiency
        )

        ice_source_kw = (
            ice_wheel_kw /
            self.ice_efficiency
        )

        motor_source_kw = min(
            motor_source_kw,
            self.motor_max_kw
        )

        ice_source_kw = min(
            ice_source_kw,
            self.ice_max_kw
        )

        return ice_source_kw, motor_source_kw

    def decide(self, wheel_power_kw, soc):

        demand = float(wheel_power_kw)
        soc = float(soc)

        # -------------------------------------------------
        # REGENERATIVE BRAKING
        # -------------------------------------------------

        if demand < -1.0:

            regen = min(
                abs(demand),
                self.max_regen_kw
            )

            return {
                "mode": "REGENERATE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen,
            }

        # -------------------------------------------------
        # IDLE
        # -------------------------------------------------

        if demand <= 1.0:

            return {
                "mode": "IDLE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
            }

        # -------------------------------------------------
        # LOW BATTERY
        # -------------------------------------------------

        if soc <= self.low_soc:

            ice_source = (
                demand /
                self.ice_efficiency
            )

            ice_source = min(
                ice_source,
                self.ice_max_kw
            )

            return {
                "mode": "ICE_PRIORITY",
                "ice_power_kw": ice_source,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
            }

        # -------------------------------------------------
        # LOW DEMAND → ELECTRIC
        # -------------------------------------------------

        if demand <= self.electric_threshold_kw:

            ice_source, motor_source = (
                self.balanced_split(
                    demand,
                    1.0
                )
            )

            return {
                "mode": "ELECTRIC",
                "ice_power_kw": ice_source,
                "motor_power_kw": motor_source,
                "regen_power_kw": 0.0,
            }

        # -------------------------------------------------
        # HIGH SOC → MORE ELECTRIC
        # -------------------------------------------------

        if soc >= self.high_soc:

            ice_source, motor_source = (
                self.balanced_split(
                    demand,
                    0.40
                )
            )

            return {
                "mode": "HYBRID_ELECTRIC",
                "ice_power_kw": ice_source,
                "motor_power_kw": motor_source,
                "regen_power_kw": 0.0,
            }

        # -------------------------------------------------
        # NORMAL HYBRID OPERATION
        # -------------------------------------------------

        ice_source, motor_source = (
            self.balanced_split(
                demand,
                0.20
            )
        )

        return {
            "mode": "HYBRID",
            "ice_power_kw": ice_source,
            "motor_power_kw": motor_source,
            "regen_power_kw": 0.0,
        }


if __name__ == "__main__":

    controller = RuleBasedEMS()

    tests = [
        (0.0, 0.60),
        (15.0, 0.60),
        (40.0, 0.60),
        (40.0, 0.85),
        (40.0, 0.30),
        (-20.0, 0.60),
    ]

    print("=" * 60)
    print("NEUROSHIFT RULE-BASED EMS TEST")
    print("=" * 60)

    for demand, soc in tests:

        result = controller.decide(
            demand,
            soc
        )

        print(
            f"\nDemand={demand:6.1f} kW | "
            f"SoC={soc:.2f}"
        )

        print(
            f"Mode={result['mode']:18s} "
            f"ICE={result['ice_power_kw']:7.2f} kW "
            f"Motor={result['motor_power_kw']:7.2f} kW "
            f"Regen={result['regen_power_kw']:7.2f} kW"
        )

        if demand > 1.0:

            actual_wheel = (
                result["ice_power_kw"] * 0.92 +
                result["motor_power_kw"] * 0.90
            )

            error = actual_wheel - demand

            print(
                f"Actual wheel={actual_wheel:.4f} kW | "
                f"Balance error={error:.6f} kW"
            )
