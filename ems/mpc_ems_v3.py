import numpy as np


class PredictiveMPCEMS_V3:
    """
    NEUROSHIFT MPC V3
    Charge-sustaining predictive MPC.

    The controller:
      - predicts future wheel-power demand
      - evaluates several candidate motor-assist strategies
      - simulates their future SoC trajectory
      - penalizes terminal SoC deviation
      - enforces instantaneous power feasibility
      - applies only the first control action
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
        engine_efficiency=0.32,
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
        self.engine_efficiency = float(
            engine_efficiency
        )

    # ========================================================
    # PHYSICAL POWER SPLIT
    # ========================================================

    def _feasible_split(
        self,
        demand_kw,
        motor_fraction,
    ):
        """
        Convert a desired motor fraction into source powers.

        Wheel power:

          ICE_source * ICE_eff
        + MOTOR_source * MOTOR_eff
        = wheel demand
        """

        demand_kw = max(
            0.0,
            float(demand_kw),
        )

        motor_wheel = (
            demand_kw
            * float(motor_fraction)
        )

        motor_source = (
            motor_wheel
            / self.motor_efficiency
        )

        ice_wheel = (
            demand_kw
            - motor_wheel
        )

        ice_source = (
            ice_wheel
            / self.ice_efficiency
        )

        # Check source limits.
        if motor_source > self.motor_max_kw:
            return None

        if ice_source > self.ice_max_kw:
            return None

        actual_wheel = (
            ice_source * self.ice_efficiency
            + motor_source * self.motor_efficiency
        )

        error = abs(
            demand_kw - actual_wheel
        )

        if error > 0.01:
            return None

        return {
            "ice_source_kw": ice_source,
            "motor_source_kw": motor_source,
            "actual_wheel_kw": actual_wheel,
            "tracking_error_kw": error,
        }

    # ========================================================
    # BATTERY / SOC
    # ========================================================

    def _soc_after_discharge(
        self,
        soc,
        motor_power_kw,
        dt_s=1.0,
    ):
        energy_kwh = (
            max(0.0, motor_power_kw)
            * dt_s
            / 3600.0
        )

        return (
            soc
            - energy_kwh
            / self.battery_capacity_kwh
        )

    def _soc_after_regen(
        self,
        soc,
        regen_power_kw,
        dt_s=1.0,
    ):
        """
        Approximate battery-side regenerative charging.
        """

        battery_charge_kw = (
            max(0.0, regen_power_kw)
            * 0.75
        )

        energy_kwh = (
            battery_charge_kw
            * dt_s
            / 3600.0
        )

        return (
            soc
            + energy_kwh
            / self.battery_capacity_kwh
        )

    # ========================================================
    # FUEL
    # ========================================================

    def _fuel_liters(
        self,
        ice_power_kw,
        dt_s=1.0,
    ):
        """
        Fuel consumption using the simplified
        32% engine-efficiency model.
        """

        mechanical_kwh = (
            max(0.0, ice_power_kw)
            * dt_s
            / 3600.0
        )

        fuel_energy_kwh = (
            mechanical_kwh
            / self.engine_efficiency
        )

        return (
            fuel_energy_kwh
            / 9.7
        )

    # ========================================================
    # CANDIDATE HORIZON SIMULATION
    # ========================================================

    def _simulate_strategy(
        self,
        soc_start,
        predictions,
        motor_fraction,
    ):
        """
        Simulate one candidate motor-assist strategy
        across the complete prediction horizon.
        """

        soc = float(soc_start)

        total_fuel = 0.0
        total_battery = 0.0
        total_tracking = 0.0

        soc_history = [soc]

        for predicted_power in predictions:

            demand = float(
                predicted_power
            )

            # ------------------------------------------------
            # Future braking
            # ------------------------------------------------

            if demand < -1.0:

                regen = min(
                    abs(demand),
                    self.max_regen_kw,
                )

                soc = self._soc_after_regen(
                    soc,
                    regen,
                )

                soc = min(
                    soc,
                    self.max_soc,
                )

                soc_history.append(soc)

                continue

            # ------------------------------------------------
            # Future idle
            # ------------------------------------------------

            if demand <= 1.0:

                soc_history.append(soc)

                continue

            # ------------------------------------------------
            # Future propulsion
            # ------------------------------------------------

            split = self._feasible_split(
                demand,
                motor_fraction,
            )

            if split is None:
                return None

            motor_power = split[
                "motor_source_kw"
            ]

            ice_power = split[
                "ice_source_kw"
            ]

            soc = self._soc_after_discharge(
                soc,
                motor_power,
            )

            # Hard SoC violation.
            if soc < self.min_soc:
                return None

            if soc > self.max_soc:
                return None

            total_fuel += self._fuel_liters(
                ice_power
            )

            total_battery += (
                motor_power / 3600.0
            )

            total_tracking += split[
                "tracking_error_kw"
            ]

            soc_history.append(soc)

        return {
            "terminal_soc": soc,
            "soc_history": soc_history,
            "fuel_liters": total_fuel,
            "battery_kwh": total_battery,
            "tracking_error": total_tracking,
        }

    # ========================================================
    # MPC COST
    # ========================================================

    def _cost(
        self,
        simulation,
        future_peak_kw,
    ):
        """
        Charge-sustaining objective.

        Main terms:
          1. fuel consumption
          2. terminal SoC deviation
          3. horizon SoC deviation
          4. battery throughput
          5. future-demand reserve
        """

        terminal_soc = simulation[
            "terminal_soc"
        ]

        soc_history = np.asarray(
            simulation["soc_history"],
            dtype=float,
        )

        fuel_cost = (
            simulation["fuel_liters"]
            * 100.0
        )

        terminal_soc_cost = (
            (terminal_soc - self.target_soc)
            ** 2
            * 150.0
        )

        horizon_soc_cost = (
            np.mean(
                (soc_history - self.target_soc)
                ** 2
            )
            * 500.0
        )

        battery_cost = (
            simulation["battery_kwh"]
            * 1.0
        )

        reserve_cost = (
            simulation["battery_kwh"]
            * max(
                0.0,
                future_peak_kw - 30.0,
            )
            * 0.02
        )

        tracking_cost = (
            simulation["tracking_error"]
            * 10.0
        )

        return (
            fuel_cost
            + terminal_soc_cost
            + horizon_soc_cost
            + battery_cost
            + reserve_cost
            + tracking_cost
        )

    # ========================================================
    # OPTIMIZATION
    # ========================================================

    def optimize(
        self,
        current_demand_kw,
        soc,
        future_predictions,
    ):
        predictions = np.asarray(
            future_predictions,
            dtype=float,
        )

        predictions = predictions[
            np.isfinite(predictions)
        ]

        if len(predictions) == 0:
            predictions = np.array(
                [current_demand_kw],
                dtype=float,
            )

        # Candidate motor fractions.
        candidates = np.linspace(
            0.0,
            0.60,
            13,
        )

        future_peak = 0.0

        positive = predictions[
            predictions > 0.0
        ]

        if len(positive) > 0:
            future_peak = float(
                np.max(positive)
            )

        best = None

        for fraction in candidates:

            simulation = (
                self._simulate_strategy(
                    soc,
                    predictions,
                    fraction,
                )
            )

            if simulation is None:
                continue

            cost = self._cost(
                simulation,
                future_peak,
            )

            candidate = {
                "fraction": fraction,
                "simulation": simulation,
                "cost": cost,
            }

            if (
                best is None
                or cost < best["cost"]
            ):
                best = candidate

        return best

    # ========================================================
    # MAIN DECISION
    # ========================================================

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

        predicted_peak = 0.0

        positive = predictions[
            predictions > 0.0
        ]

        if len(positive) > 0:
            predicted_peak = float(
                np.max(positive)
            )

        predicted_min = float(
            np.min(predictions)
        )

        # ----------------------------------------------------
        # REGENERATION
        # ----------------------------------------------------

        if current < -1.0:

            regen = min(
                abs(current),
                self.max_regen_kw,
            )

            return {
                "mode": "MPC_V3_REGEN",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 0.0,
            }

        # ----------------------------------------------------
        # IDLE
        # ----------------------------------------------------

        if current <= 1.0:

            return {
                "mode": "MPC_V3_IDLE",
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 0.0,
            }

        # ----------------------------------------------------
        # LOW SOC PROTECTION
        # ----------------------------------------------------

        if soc <= self.min_soc + 0.02:

            ice_power = min(
                current
                / self.ice_efficiency,
                self.ice_max_kw,
            )

            return {
                "mode": "MPC_V3_SOC_PROTECT",
                "ice_power_kw": ice_power,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": self._fuel_liters(
                    ice_power
                ),
            }

        # ----------------------------------------------------
        # MPC OPTIMIZATION
        # ----------------------------------------------------

        result = self.optimize(
            current,
            soc,
            predictions,
        )

        # ----------------------------------------------------
        # FALLBACK
        # ----------------------------------------------------

        if result is None:

            # ------------------------------------------------
            # PHYSICALLY FEASIBLE FALLBACK
            # ------------------------------------------------
            # Use the ICE at its maximum feasible output and
            # request only the motor assistance required to
            # satisfy the remaining wheel-power demand.

            ice_power = min(
                current / self.ice_efficiency,
                self.ice_max_kw,
            )

            ice_wheel = (
                ice_power
                * self.ice_efficiency
            )

            remaining_wheel = max(
                0.0,
                current - ice_wheel,
            )

            motor_power = min(
                remaining_wheel
                / self.motor_efficiency,
                self.motor_max_kw,
            )

            return {
                "mode": "MPC_V3_FALLBACK",
                "ice_power_kw": ice_power,
                "motor_power_kw": motor_power,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 9999.0,
            }

        # ----------------------------------------------------
        # APPLY ONLY FIRST CONTROL ACTION
        # ----------------------------------------------------

        selected_fraction = result[
            "fraction"
        ]

        split = self._feasible_split(
            current,
            selected_fraction,
        )

        if split is None:

            # ------------------------------------------------
            # PHYSICALLY FEASIBLE FALLBACK
            # ------------------------------------------------

            ice_power = min(
                current / self.ice_efficiency,
                self.ice_max_kw,
            )

            ice_wheel = (
                ice_power
                * self.ice_efficiency
            )

            remaining_wheel = max(
                0.0,
                current - ice_wheel,
            )

            motor_power = min(
                remaining_wheel
                / self.motor_efficiency,
                self.motor_max_kw,
            )

            return {
                "mode": "MPC_V3_FALLBACK",
                "ice_power_kw": ice_power,
                "motor_power_kw": motor_power,
                "regen_power_kw": 0.0,
                "predicted_peak_kw": predicted_peak,
                "predicted_min_kw": predicted_min,
                "cost": 9999.0,
            }

        projected_soc = (
            self._soc_after_discharge(
                soc,
                split["motor_source_kw"],
            )
        )

        return {
            "mode": "MPC_V3_OPTIMIZED",
            "ice_power_kw": split[
                "ice_source_kw"
            ],
            "motor_power_kw": split[
                "motor_source_kw"
            ],
            "regen_power_kw": 0.0,
            "predicted_peak_kw": predicted_peak,
            "predicted_min_kw": predicted_min,
            "projected_soc": projected_soc,
            "tracking_error_kw": split[
                "tracking_error_kw"
            ],
            "terminal_soc_prediction": result[
                "simulation"
            ]["terminal_soc"],
            "selected_motor_fraction": (
                selected_fraction
            ),
            "predicted_horizon_fuel_l": result[
                "simulation"
            ]["fuel_liters"],
            "cost": result["cost"],
        }
