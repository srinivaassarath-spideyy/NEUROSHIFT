import numpy as np

from ems.mpc_ems_v3 import PredictiveMPCEMS_V3


class PredictiveMPCEMS_V5(PredictiveMPCEMS_V3):
    """
    NEUROSHIFT V5

    Charge-sustaining predictive MPC controller.

    V5 preserves the validated V3 physical model and receding-horizon
    candidate-strategy optimization, while increasing the terminal SoC
    penalty so the controller explicitly values returning toward TARGET_SOC.
    """

    def __init__(
        self,
        *args,
        terminal_soc_weight=20000.0,
        horizon_soc_weight=500.0,
        fuel_weight=100.0,
        battery_weight=1.0,
        reserve_weight=0.02,
        tracking_weight=10.0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.terminal_soc_weight = float(terminal_soc_weight)
        self.horizon_soc_weight = float(horizon_soc_weight)
        self.fuel_weight = float(fuel_weight)
        self.battery_weight = float(battery_weight)
        self.reserve_weight = float(reserve_weight)
        self.tracking_weight = float(tracking_weight)

    def _cost(self, simulation, future_peak_kw):
        terminal_soc = float(simulation["terminal_soc"])

        soc_history = np.asarray(
            simulation["soc_history"],
            dtype=float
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
            * max(0.0, future_peak_kw - 30.0)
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

            simulation = self._simulate_strategy(
                soc,
                predictions,
                fraction,
            )

            if simulation is None:
                continue

            cost = self._cost(
                simulation,
                future_peak,
            )

            candidate = {
                "fraction": float(fraction),
                "simulation": simulation,
                "cost": float(cost),
            }

            if (
                best is None
                or cost < best["cost"]
            ):
                best = candidate

        return best

    def decide(
        self,
        current_demand_kw,
        soc,
        future_predictions=None,
    ):
        return super().decide(
            current_demand_kw,
            soc,
            future_predictions,
        )

