import numpy as np


class PredictiveMPCEMS_V2:
    """
    NEUROSHIFT MPC V2

    Physically constrained predictive energy-management controller.

    Design goals:
    1. Exactly satisfy instantaneous wheel-power demand.
    2. Respect ICE and motor source-power limits.
    3. Penalize unnecessary battery depletion.
    4. Preserve SoC around a target.
    5. Use the 15-second prediction to anticipate future demand.
    6. Keep the controller lightweight enough for ECU demonstration.
    """

    def __init__(
        self,
        ice_max_kw=100.0,
        motor_max_kw=45.0,
        ice_efficiency=0.92,
        motor_efficiency=0.90,
        battery_capacity_kwh=1.3,
        min_soc=0.20,
        max_soc=0.90,
        target_soc=0.60,
        max_regen_kw=30.0,
    ):
        self.ice_max_kw = float(ice_max_kw)
        self.motor_max_kw = float(motor_max_kw)

        self.ice_efficiency = float(ice_efficiency)
        self.motor_efficiency = float(motor_efficiency)

        self.battery_capacity_kwh = float(
            battery_capacity_kwh
        )

        self.min_soc = float(min_soc)
        self.max_soc = float(max_soc)
        self.target_soc = float(target_soc)

        self.max_regen_kw = float(max_regen_kw)

    # ---------------------------------------------------------
    # UTILITIES
    # ---------------------------------------------------------

    @staticmethod
    def _clip(value, low, high):
        return max(low, min(high, value))

    # ---------------------------------------------------------
    # PHYSICALLY CONSTRAINED POWER SPLIT
    # ---------------------------------------------------------

    def _split_from_motor_wheel_power(
        self,
        demand_kw,
        motor_wheel_kw,
    ):
        """
        Given a positive wheel-power demand and a desired
        motor wheel-power contribution, calculate the exact
        source powers required from the ICE and motor.

        Constraint:

            ICE_wheel + MOTOR_wheel = DEMAND
        """

        demand_kw = max(0.0, float(demand_kw))

        motor_wheel_kw = self._clip(
            float(motor_wheel_kw),
            0.0,
            demand_kw,
        )

        ice_wheel_kw = (
            demand_kw - motor_wheel_kw
        )

        motor_source_kw = (
            motor_wheel_kw
            / self.motor_efficiency
        )

        ice_source_kw = (
            ice_wheel_kw
            / self.ice_efficiency
        )

        # Physical source limits.
        feasible = True

        if motor_source_kw > self.motor_max_kw:
            feasible = False

        if ice_source_kw > self.ice_max_kw:
            feasible = False

        motor_source_kw = self._clip(
            motor_source_kw,
            0.0,
            self.motor_max_kw,
        )

        ice_source_kw = self._clip(
            ice_source_kw,
            0.0,
            self.ice_max_kw,
        )

        actual_motor_wheel = (
            motor_source_kw
            * self.motor_efficiency
        )

        actual_ice_wheel = (
            ice_source_kw
            * self.ice_efficiency
        )

        actual_wheel = (
            actual_motor_wheel
            + actual_ice_wheel
        )

        tracking_error = (
            demand_kw - actual_wheel
        )

        return {
            "ice_source_kw": ice_source_kw,
            "motor_source_kw": motor_source_kw,
            "ice_wheel_kw": actual_ice_wheel,
            "motor_wheel_kw": actual_motor_wheel,
            "actual_wheel_kw": actual_wheel,
            "tracking_error_kw": tracking_error,
            "feasible": feasible,
        }

    # ---------------------------------------------------------
    # ENERGY COST
    # ---------------------------------------------------------

    def _fuel_energy_cost(
        self,
        ice_power_kw,
        dt_s=1.0,
    ):
        """
        Approximate ICE fuel-energy expenditure.
        """

        mechanical_energy_kwh = (
            max(0.0, ice_power_kw)
            * dt_s
            / 3600.0
        )

        # 32% assumed engine efficiency.
        return mechanical_energy_kwh / 0.32

    def _battery_energy_cost(
        self,
        motor_power_kw,
        dt_s=1.0,
    ):
        """
        Battery energy consumed by motor.
        """

        return (
            max(0.0, motor_power_kw)
            * dt_s
            / 3600.0
        )

    # ---------------------------------------------------------
    # SoC MODEL
    # ---------------------------------------------------------

    def _project_soc(
        self,
        soc,
        motor_power_kw,
        dt_s=1.0,
    ):
        battery_energy = (
            self._battery_energy_cost(
                motor_power_kw,
                dt_s,
            )
        )

        projected_soc = (
            soc
            - battery_energy
            / self.battery_capacity_kwh
        )

        return projected_soc

    def _soc_penalty(self, soc):
        """
        Strongly discourage boundary violations and
        gently pull operation toward target SoC.
        """

        if soc < self.min_soc:
            return 10000.0 * (
                self.min_soc - soc
            )

        if soc > self.max_soc:
            return 10000.0 * (
                soc - self.max_soc
            )

        # Quadratic target penalty.
        return 5.0 * (
            soc - self.target_soc
        ) ** 2

    # ---------------------------------------------------------
    # FUTURE DEMAND ANALYSIS
    # ---------------------------------------------------------

    def _future_energy(self, predictions):
        positive = np.maximum(
            predictions,
            0.0,
        )

        return np.sum(positive) / 3600.0

    def _future_peak(self, predictions):
        positive = predictions[
            predictions > 0.0
        ]

        if len(positive) == 0:
            return 0.0

        return float(np.max(positive))

    # ---------------------------------------------------------
    # MPC OPTIMIZATION
    # ---------------------------------------------------------

    def optimize(
        self,
        current_demand_kw,
        soc,
        future_predictions,
    ):
        """
        Search over candidate motor wheel-power fractions.

        Every candidate is evaluated using:

        - fuel energy
        - battery usage
        - SoC deviation
        - future demand reserve
        - feasibility
        - instantaneous tracking
        """

        demand_kw = max(
            0.0,
            float(current_demand_kw),
        )

        soc = float(soc)

        predictions = np.asarray(
            future_predictions,
            dtype=float,
        )

        predictions = predictions[
            np.isfinite(predictions)
        ]

        if len(predictions) == 0:
            predictions = np.array(
                [demand_kw],
                dtype=float,
            )

        # Candidate motor wheel-power fractions.
        fractions = np.linspace(
            0.0,
            0.60,
            13,
        )

        future_peak = self._future_peak(
            predictions
        )

        future_energy = self._future_energy(
            predictions
        )

        best = None

        for fraction in fractions:

            motor_wheel_request = (
                demand_kw * fraction
            )

            split = (
                self._split_from_motor_wheel_power(
                    demand_kw,
                    motor_wheel_request,
                )
            )

            # ---------------------------------------------
            # Feasibility
            # ---------------------------------------------

            if not split["feasible"]:
                continue

            if abs(
                split["tracking_error_kw"]
            ) > 0.01:

                continue

            projected_soc = self._project_soc(
                soc,
                split["motor_source_kw"],
            )

            # ---------------------------------------------
            # Cost components
            # ---------------------------------------------

            fuel_cost = self._fuel_energy_cost(
                split["ice_source_kw"]
            )

            battery_cost = self._battery_energy_cost(
                split["motor_source_kw"]
            )

            soc_cost = self._soc_penalty(
                projected_soc
            )

            # Battery preservation becomes more important
            # when future demand is large.
            future_reserve_cost = (
                battery_cost
                * (future_peak / 40.0)
                * 2.0
            )

            # Small cost for battery usage.
            battery_usage_cost = (
                battery_cost * 0.50
            )

            # Small tracking penalty.
            tracking_cost = (
                abs(
                    split["tracking_error_kw"]
                )
                * 10.0
            )

            total_cost = (
                fuel_cost
                + battery_usage_cost
                + soc_cost
                + future_reserve_cost
                + tracking_cost
            )

            candidate = {
                "fraction": fraction,
                "ice_power_kw": split[
                    "ice_source_kw"
                ],
                "motor_power_kw": split[
                    "motor_source_kw"
                ],
                "actual_wheel_kw": split[
                    "actual_wheel_kw"
                ],
                "tracking_error_kw": split[
                    "tracking_error_kw"
                ],
                "projected_soc": projected_soc,
                "fuel_cost": fuel_cost,
                "battery_cost": battery_cost,
                "future_peak_kw": future_peak,
                "future_energy_kwh": future_energy,
                "cost": total_cost,
            }

            if (
                best is None
                or candidate["cost"]
                < best["cost"]
            ):
                best = candidate

        # -----------------------------------------------------
        # FALLBACK
        # -----------------------------------------------------

        if best is None:

            ice_power = min(
                demand_kw
                / self.ice_efficiency,
                self.ice_max_kw,
            )

            actual_wheel = (
                ice_power
                * self.ice_efficiency
            )

            best = {
                "fraction": 0.0,
                "ice_power_kw": ice_power,
                "motor_power_kw": 0.0,
                "actual_wheel_kw": actual_wheel,
                "tracking_error_kw": (
                    demand_kw
                    - actual_wheel
                ),
                "projected_soc": soc,
                "fuel_cost": self._fuel_energy_cost(
                    ice_power
                ),
                "battery_cost": 0.0,
                "future_peak_kw": future_peak,
                "future_energy_kwh": future_energy,
                "cost": 9999.0,
            }

        return best

    # ---------------------------------------------------------
    # MAIN DECISION
    # ---------------------------------------------------------

    def decide(
        self,
        wheel_power_kw,
        soc,
        future_predictions=None,
    ):
        current = float(
            wheel_power_kw
        )

        soc = float(soc)

        if future_predictions is None:
            future_predictions = np.array(
                [current],
                dtype=float,
            )

        predictions = np.asarray(
            future_predictions,
            dtype=float,
        )

        predictions = predictions[
            np.isfinite(predictions)
        ]

        if len(predictions) == 0:
            predictions = np.array(
                [current],
                dtype=float,
            )

        predicted_peak = self._future_peak(
            predictions
        )

        predicted_min = float(
            np.min(predictions)
        )

        # -----------------------------------------------------
        # REGENERATIVE BRAKING
        # -----------------------------------------------------

        if current < -1.0:

            regen = min(
                abs(current),
                self.max_regen_kw,
            )

            return {
                "mode": "MPC_V2_REGEN",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 0.0,
            }

        # -----------------------------------------------------
        # IDLE
        # -----------------------------------------------------

        if current <= 1.0:

            return {
                "mode": "MPC_V2_IDLE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 0.0,
            }

        # -----------------------------------------------------
        # HARD SoC PROTECTION
        # -----------------------------------------------------

        if soc <= self.min_soc + 0.02:

            ice_power = min(
                current
                / self.ice_efficiency,
                self.ice_max_kw,
            )

            return {
                "mode": "MPC_V2_SOC_PROTECT",
                "ice_power_kw": ice_power,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": self._fuel_energy_cost(
                    ice_power
                ),
            }

        # -----------------------------------------------------
        # OPTIMIZE
        # -----------------------------------------------------

        result = self.optimize(
            current,
            soc,
            predictions,
        )

        return {
            "mode": "MPC_V2_OPTIMIZED",
            "ice_power_kw": result[
                "ice_power_kw"
            ],
            "motor_power_kw": result[
                "motor_power_kw"
            ],
            "regen_power_kw": 0.0,
            "predicted_peak_kw": predicted_peak,
            "predicted_min_kw": predicted_min,
            "projected_soc": result[
                "projected_soc"
            ],
            "fuel_cost": result[
                "fuel_cost"
            ],
            "battery_cost": result[
                "battery_cost"
            ],
            "tracking_error_kw": result[
                "tracking_error_kw"
            ],
            "cost": result["cost"],
        }
