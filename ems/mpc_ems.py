import numpy as np


class PredictiveMPCEMS:
    """
    NEUROSHIFT Predictive Energy Management Controller

    Uses a short-horizon predicted wheel-power profile to
    evaluate candidate ICE/motor power splits.

    This is a lightweight MPC-style controller intended
    for real-time automotive ECU demonstration.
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
        self.ice_max_kw = ice_max_kw
        self.motor_max_kw = motor_max_kw

        self.ice_efficiency = ice_efficiency
        self.motor_efficiency = motor_efficiency

        self.battery_capacity_kwh = battery_capacity_kwh
        self.min_soc = min_soc
        self.max_soc = max_soc
        self.target_soc = target_soc

        self.max_regen_kw = max_regen_kw

    def _clip(self, value, low, high):
        return max(low, min(high, value))

    def _candidate_split(self, demand_kw, motor_fraction):
        """
        Convert desired wheel-power demand into ICE and motor
        source powers.
        """

        demand_kw = max(0.0, float(demand_kw))

        motor_wheel_kw = demand_kw * motor_fraction
        ice_wheel_kw = demand_kw - motor_wheel_kw

        motor_source_kw = motor_wheel_kw / self.motor_efficiency
        ice_source_kw = ice_wheel_kw / self.ice_efficiency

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

        actual_wheel_kw = (
            ice_source_kw * self.ice_efficiency
            + motor_source_kw * self.motor_efficiency
        )

        return {
            "ice_kw": ice_source_kw,
            "motor_kw": motor_source_kw,
            "actual_wheel_kw": actual_wheel_kw,
        }

    def _fuel_cost(self, ice_power_kw, dt_s=1.0):
        """
        Approximate fuel energy cost.

        Lower is better.
        """

        mechanical_energy_kwh = (
            max(0.0, ice_power_kw) * dt_s / 3600.0
        )

        fuel_energy_kwh = mechanical_energy_kwh / 0.32

        return fuel_energy_kwh

    def _battery_cost(self, motor_power_kw, dt_s=1.0):
        """
        Approximate battery energy usage.
        """

        return max(0.0, motor_power_kw) * dt_s / 3600.0

    def _soc_penalty(self, projected_soc):
        """
        Penalize operation near SoC boundaries and reward
        staying near the target SoC.
        """

        if projected_soc < self.min_soc:
            return 1000.0 * (self.min_soc - projected_soc)

        if projected_soc > self.max_soc:
            return 1000.0 * (projected_soc - self.max_soc)

        return 2.0 * abs(projected_soc - self.target_soc)

    def _future_demand_penalty(self, predicted_power):
        """
        Penalize draining the battery when substantial future
        positive demand is predicted.
        """

        positive_power = np.maximum(predicted_power, 0.0)

        future_energy = np.sum(positive_power) / 3600.0

        return future_energy

    def optimize(self, current_demand_kw, soc, future_predictions):
        """
        Evaluate multiple candidate motor fractions.
        """

        demand_kw = float(current_demand_kw)
        soc = float(soc)

        predictions = np.asarray(
            future_predictions,
            dtype=float,
        )

        predictions = predictions[
            np.isfinite(predictions)
        ]

        if len(predictions) == 0:
            predictions = np.array([demand_kw])

        # Candidate motor contribution percentages.
        candidates = [
            0.00,
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
            0.60,
        ]

        best = None

        for fraction in candidates:

            split = self._candidate_split(
                demand_kw,
                fraction,
            )

            battery_energy = self._battery_cost(
                split["motor_kw"]
            )

            projected_soc = (
                soc
                - battery_energy
                / self.battery_capacity_kwh
            )

            fuel_cost = self._fuel_cost(
                split["ice_kw"]
            )

            soc_penalty = self._soc_penalty(
                projected_soc
            )

            future_penalty = (
                self._future_demand_penalty(
                    predictions
                )
                * fraction
                * 0.15
            )

            # Small penalty for excessive motor usage.
            motor_penalty = (
                split["motor_kw"] / self.motor_max_kw
            ) * 0.02

            total_cost = (
                fuel_cost
                + soc_penalty
                + future_penalty
                + motor_penalty
            )

            candidate = {
                "fraction": fraction,
                "ice_kw": split["ice_kw"],
                "motor_kw": split["motor_kw"],
                "actual_wheel_kw": split[
                    "actual_wheel_kw"
                ],
                "projected_soc": projected_soc,
                "cost": total_cost,
            }

            if best is None or candidate["cost"] < best["cost"]:
                best = candidate

        return best

    def decide(
        self,
        wheel_power_kw,
        soc,
        future_predictions=None,
    ):
        """
        Main controller interface.
        """

        demand_kw = float(wheel_power_kw)
        soc = float(soc)

        if future_predictions is None:
            future_predictions = np.array(
                [demand_kw]
            )

        # -------------------------------------------------
        # BRAKING
        # -------------------------------------------------

        if demand_kw < -1.0:

            regen_kw = min(
                abs(demand_kw),
                self.max_regen_kw,
            )

            return {
                "mode": "MPC_REGEN",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen_kw,
                "predicted_peak_kw": float(
                    np.max(future_predictions)
                ),
                "predicted_min_kw": float(
                    np.min(future_predictions)
                ),
                "cost": 0.0,
            }

        # -------------------------------------------------
        # IDLE
        # -------------------------------------------------

        if demand_kw <= 1.0:

            return {
                "mode": "MPC_IDLE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": float(
                    np.max(future_predictions)
                ),
                "predicted_min_kw": float(
                    np.min(future_predictions)
                ),
                "cost": 0.0,
            }

        # -------------------------------------------------
        # LOW SoC PROTECTION
        # -------------------------------------------------

        if soc <= self.min_soc + 0.03:

            ice_power = min(
                demand_kw / self.ice_efficiency,
                self.ice_max_kw,
            )

            return {
                "mode": "MPC_SOC_PROTECT",
                "ice_power_kw": ice_power,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": float(
                    np.max(future_predictions)
                ),
                "predicted_min_kw": float(
                    np.min(future_predictions)
                ),
                "cost": self._fuel_cost(
                    ice_power
                ),
            }

        # -------------------------------------------------
        # MPC OPTIMIZATION
        # -------------------------------------------------

        result = self.optimize(
            demand_kw,
            soc,
            future_predictions,
        )

        return {
            "mode": "MPC_OPTIMIZED",
            "ice_power_kw": result["ice_kw"],
            "motor_power_kw": result["motor_kw"],
            "regen_power_kw": 0.0,
            "predicted_peak_kw": float(
                np.max(future_predictions)
            ),
            "predicted_min_kw": float(
                np.min(future_predictions)
            ),
            "cost": result["cost"],
        }
