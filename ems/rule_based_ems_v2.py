class RuleBasedEMS_V2:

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

    def _balanced_split(self, wheel_power_kw, motor_fraction):

        demand = max(0.0, wheel_power_kw)

        motor_wheel = demand * motor_fraction
        ice_wheel = demand - motor_wheel

        motor_source = motor_wheel / self.motor_efficiency
        ice_source = ice_wheel / self.ice_efficiency

        motor_source = min(motor_source, self.motor_max_kw)
        ice_source = min(ice_source, self.ice_max_kw)

        actual_wheel = (
            ice_source * self.ice_efficiency
            + motor_source * self.motor_efficiency
        )

        return {
            "ice_power_kw": ice_source,
            "motor_power_kw": motor_source,
            "actual_wheel_power_kw": actual_wheel,
            "tracking_error_kw": abs(demand - actual_wheel),
        }

    def decide(self, wheel_power_kw, soc):

        demand = wheel_power_kw

        # -------------------------
        # BRAKING
        # -------------------------
        if demand < -1.0:

            regen = min(abs(demand), self.max_regen_kw)

            return {
                "mode": "REGENERATIVE_BRAKING",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen,
            }

        # -------------------------
        # IDLE
        # -------------------------
        if demand <= 1.0:

            return {
                "mode": "IDLE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
            }

        # -------------------------
        # LOW BATTERY
        # -------------------------
        if soc <= self.low_soc:

            split = self._balanced_split(
                demand,
                motor_fraction=0.0
            )

            return {
                "mode": "ICE_PRIORITY",
                "ice_power_kw": split["ice_power_kw"],
                "motor_power_kw": split["motor_power_kw"],
                "regen_power_kw": 0.0,
            }

        # -------------------------
        # LOW DEMAND
        # -------------------------
        if demand <= self.electric_threshold_kw:

            split = self._balanced_split(
                demand,
                motor_fraction=1.0
            )

            return {
                "mode": "ELECTRIC",
                "ice_power_kw": split["ice_power_kw"],
                "motor_power_kw": split["motor_power_kw"],
                "regen_power_kw": 0.0,
            }

        # -------------------------
        # HIGH BATTERY SoC
        # -------------------------
        if soc >= self.high_soc:

            split = self._balanced_split(
                demand,
                motor_fraction=0.40
            )

            return {
                "mode": "HYBRID_ELECTRIC",
                "ice_power_kw": split["ice_power_kw"],
                "motor_power_kw": split["motor_power_kw"],
                "regen_power_kw": 0.0,
            }

        # -------------------------
        # NORMAL HYBRID
        # -------------------------
        split = self._balanced_split(
            demand,
            motor_fraction=0.20
        )

        return {
            "mode": "HYBRID",
            "ice_power_kw": split["ice_power_kw"],
            "motor_power_kw": split["motor_power_kw"],
            "regen_power_kw": 0.0,
        }
