import numpy as np

from ems.mpc_ems_v3 import PredictiveMPCEMS_V3


class PredictiveMPCEMS_V6(PredictiveMPCEMS_V3):
    """
    NEUROSHIFT V6

    Lightweight receding-horizon predictive MPC.

    The 15-second prediction horizon is divided into three
    5-second control segments.

        Segment 1: prediction steps  0-4
        Segment 2: prediction steps  5-9
        Segment 3: prediction steps 10-14

    Each segment independently selects a motor-assist fraction
    from 0.00 to 0.60.

    Total candidate strategies:
        13^3 = 2197

    Only the first segment is applied to the real controller.
    At the next control step, prediction and optimization are
    repeated.

    This is a lightweight candidate-strategy receding-horizon
    MPC formulation rather than a full nonlinear trajectory
    optimizer.
    """

    def __init__(
        self,
        *args,
        terminal_soc_weight=5000.0,
        horizon_soc_weight=250.0,
        fuel_weight=100.0,
        battery_weight=1.0,
        reserve_weight=0.02,
        tracking_weight=10.0,
        segment_length=5,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.terminal_soc_weight = float(
            terminal_soc_weight
        )

        self.horizon_soc_weight = float(
            horizon_soc_weight
        )

        self.fuel_weight = float(
            fuel_weight
        )

        self.battery_weight = float(
            battery_weight
        )

        self.reserve_weight = float(
            reserve_weight
        )

        self.tracking_weight = float(
            tracking_weight
        )

        self.segment_length = int(
            segment_length
        )

    # ========================================================
    # SEGMENTED CANDIDATE HORIZON SIMULATION
    # ========================================================

    def _simulate_segmented_strategy(
        self,
        soc_start,
        predictions,
        fractions,
    ):
        """
        Simulate one three-segment motor-assist strategy.

        fractions[0] -> first 5 seconds
        fractions[1] -> next 5 seconds
        fractions[2] -> final 5 seconds

        The physics and feasibility calculations are inherited
        directly from validated V3 methods.
        """

        soc = float(soc_start)

        total_fuel = 0.0
        total_battery = 0.0
        total_tracking = 0.0

        soc_history = [soc]

        for index, predicted_power in enumerate(
            predictions
        ):

            demand = float(
                predicted_power
            )

            # Determine which control segment is active.
            segment_index = min(
                index // self.segment_length,
                len(fractions) - 1,
            )

            motor_fraction = float(
                fractions[segment_index]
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

                soc_history.append(
                    soc
                )

                continue

            # ------------------------------------------------
            # Future idle
            # ------------------------------------------------

            if demand <= 1.0:

                soc_history.append(
                    soc
                )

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

            # Hard SoC protection.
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

            soc_history.append(
                soc
            )

        return {
            "terminal_soc": soc,
            "soc_history": soc_history,
            "fuel_liters": total_fuel,
            "battery_kwh": total_battery,
            "tracking_error": total_tracking,
        }

    # ========================================================
    # V6 COST FUNCTION
    # ========================================================

    def _v6_cost(
        self,
        simulation,
        future_peak_kw,
    ):
        """
        Charge-aware MPC objective.

        Lower cost is preferred.

        Terms:
            1. fuel consumption
            2. terminal SoC deviation
            3. horizon SoC deviation
            4. battery throughput
            5. future-demand reserve
            6. tracking error
        """

        terminal_soc = float(
            simulation["terminal_soc"]
        )

        soc_history = np.asarray(
            simulation["soc_history"],
            dtype=float,
        )

        fuel_cost = (
            simulation["fuel_liters"]
            * self.fuel_weight
        )

        terminal_soc_cost = (
            (terminal_soc - self.target_soc) ** 2
            * self.terminal_soc_weight
        )

        horizon_soc_cost = (
            np.mean(
                (soc_history - self.target_soc) ** 2
            )
            * self.horizon_soc_weight
        )

        battery_cost = (
            simulation["battery_kwh"]
            * self.battery_weight
        )

        reserve_cost = (
            simulation["battery_kwh"]
            * max(
                0.0,
                future_peak_kw - 30.0,
            )
            * self.reserve_weight
        )

        tracking_cost = (
            simulation["tracking_error"]
            * self.tracking_weight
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
    # V6 OPTIMIZATION
    # ========================================================

    def optimize(
        self,
        current_demand_kw,
        soc,
        future_predictions,
    ):
        """
        Search all 3-segment motor-fraction strategies.

        13 possible fractions per segment:

            0.00 ... 0.60

        Therefore:

            13^3 = 2197 candidates
        """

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

        # ----------------------------------------------------
        # Exhaustive 3-segment candidate search
        # ----------------------------------------------------

        for fraction_1 in candidates:

            for fraction_2 in candidates:

                for fraction_3 in candidates:

                    fractions = (
                        fraction_1,
                        fraction_2,
                        fraction_3,
                    )

                    simulation = (
                        self._simulate_segmented_strategy(
                            soc,
                            predictions,
                            fractions,
                        )
                    )

                    if simulation is None:
                        continue

                    cost = self._v6_cost(
                        simulation,
                        future_peak,
                    )

                    candidate = {
                        "fractions": tuple(
                            float(x)
                            for x in fractions
                        ),
                        "fraction": float(
                            fraction_1
                        ),
                        "simulation": simulation,
                        "cost": float(cost),
                    }

                    if (
                        best is None
                        or cost < best["cost"]
                    ):

                        best = candidate

        # Store the selected V6 strategy for telemetry.
        # This does not change the optimization or control action.
        self.last_optimization = best

        return best

    # ========================================================
    # MAIN DECISION
    # ========================================================

    def decide(
        self,
        current_demand_kw,
        soc,
        future_predictions=None,
    ):
        """
        Use V3's validated decision pipeline.

        V3 calls optimize(), receives the V6 candidate,
        and applies the first control action only.

        V6 additionally exposes the selected strategy telemetry
        for the benchmark/dashboard without changing the action.
        """

        # Clear any previous optimization record.
        self.last_optimization = None

        # Run the original validated V3 decision pipeline.
        decision = super().decide(
            current_demand_kw,
            soc,
            future_predictions,
        )

        # Read the V6 candidate selected by optimize().
        optimization = getattr(
            self,
            "last_optimization",
            None,
        )

        if optimization is not None:
            fractions = optimization.get(
                "fractions",
                (0.0, 0.0, 0.0),
            )

            simulation = optimization.get(
                "simulation",
                {},
            )

            decision["segment_1_fraction"] = float(
                fractions[0]
            )

            decision["segment_2_fraction"] = float(
                fractions[1]
            )

            decision["segment_3_fraction"] = float(
                fractions[2]
            )

            decision["projected_terminal_soc"] = float(
                simulation.get(
                    "terminal_soc",
                    soc,
                )
            )

            decision["horizon_fuel_l"] = float(
                simulation.get(
                    "fuel_liters",
                    0.0,
                )
            )

            decision["optimization_cost"] = float(
                optimization.get(
                    "cost",
                    0.0,
                )
            )

        else:
            # Regen / idle / SoC protection / fallback
            # do not perform the 2,197-strategy search.
            decision["segment_1_fraction"] = 0.0
            decision["segment_2_fraction"] = 0.0
            decision["segment_3_fraction"] = 0.0

            decision["projected_terminal_soc"] = float(
                soc
            )

            decision["horizon_fuel_l"] = 0.0

            decision["optimization_cost"] = float(
                decision.get(
                    "cost",
                    0.0,
                )
            )

        return decision

