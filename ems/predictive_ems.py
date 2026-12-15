"""
NEUROSHIFT Predictive Energy Management System
"""

import numpy as np


class PredictiveEMS:

    def __init__(
        self,
        motor_max_kw=45.0,
        ice_max_kw=100.0,
        prediction_horizon=15,
        high_soc_threshold=0.80,
        low_soc_threshold=0.35,
    ):

        self.motor_max_kw = motor_max_kw
        self.ice_max_kw = ice_max_kw
        self.prediction_horizon = prediction_horizon

        self.high_soc_threshold = high_soc_threshold
        self.low_soc_threshold = low_soc_threshold

        # Same efficiencies used by HybridPowertrain
        self.ice_efficiency = 0.92
        self.motor_efficiency = 0.90

        self.max_regen_kw = 30.0

    # =========================================================
    # POWER-BALANCED SPLIT
    # =========================================================

    def _balanced_split(self, demand_kw, motor_fraction):

        demand_kw = max(0.0, float(demand_kw))

        motor_fraction = float(
            np.clip(motor_fraction, 0.0, 1.0)
        )

        # Desired wheel-power contribution
        motor_wheel_kw = demand_kw * motor_fraction
        ice_wheel_kw = demand_kw - motor_wheel_kw

        # Convert wheel power to source power
        motor_power_kw = (
            motor_wheel_kw / self.motor_efficiency
        )

        ice_power_kw = (
            ice_wheel_kw / self.ice_efficiency
        )

        # Motor power limit
        if motor_power_kw > self.motor_max_kw:

            motor_power_kw = self.motor_max_kw

            motor_wheel_kw = (
                motor_power_kw
                * self.motor_efficiency
            )

            ice_wheel_kw = max(
                0.0,
                demand_kw - motor_wheel_kw
            )

            ice_power_kw = (
                ice_wheel_kw
                / self.ice_efficiency
            )

        # ICE power limit
        if ice_power_kw > self.ice_max_kw:

            ice_power_kw = self.ice_max_kw

            ice_wheel_kw = (
                ice_power_kw
                * self.ice_efficiency
            )

            remaining_wheel_kw = max(
                0.0,
                demand_kw - ice_wheel_kw
            )

            motor_power_kw = (
                remaining_wheel_kw
                / self.motor_efficiency
            )

            motor_power_kw = min(
                motor_power_kw,
                self.motor_max_kw
            )

        return (
            max(0.0, ice_power_kw),
            max(0.0, motor_power_kw),
        )

    # =========================================================
    # PREDICTION ANALYSIS
    # =========================================================

    def _analyze_prediction(self, future_predictions):

        predictions = np.asarray(
            future_predictions,
            dtype=float
        )

        predictions = predictions[
            np.isfinite(predictions)
        ]

        if len(predictions) == 0:

            return {
                "predicted_peak_kw": 0.0,
                "predicted_average_kw": 0.0,
                "future_risk": "UNKNOWN",
            }

        positive_predictions = predictions[
            predictions > 0
        ]

        if len(positive_predictions) > 0:

            predicted_peak = float(
                np.max(positive_predictions)
            )

        else:

            predicted_peak = 0.0

        predicted_average = float(
            np.mean(
                np.maximum(
                    predictions,
                    0.0
                )
            )
        )

        if predicted_peak >= 40.0:

            future_risk = "HIGH_DEMAND"

        elif predicted_peak >= 25.0:

            future_risk = "MEDIUM_DEMAND"

        else:

            future_risk = "LOW_DEMAND"

        return {
            "predicted_peak_kw": predicted_peak,
            "predicted_average_kw": predicted_average,
            "future_risk": future_risk,
        }

    # =========================================================
    # MAIN DECISION FUNCTION
    # =========================================================

    def decide(
        self,
        wheel_power_kw,
        soc,
        future_predictions=None,
    ):

        current_power = float(
            wheel_power_kw
        )

        soc = float(soc)

        if future_predictions is None:

            future_predictions = []

        analysis = self._analyze_prediction(
            future_predictions
        )

        predicted_peak = analysis[
            "predicted_peak_kw"
        ]

        predicted_average = analysis[
            "predicted_average_kw"
        ]

        future_risk = analysis[
            "future_risk"
        ]

        # =====================================================
        # 1. REGENERATIVE BRAKING
        # =====================================================

        if current_power < 0.0:

            regen_power = min(
                abs(current_power),
                self.max_regen_kw
            )

            return {
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": regen_power,
                "mode": "REGENERATIVE_BRAKING",
                "predicted_peak_kw": predicted_peak,
                "predicted_avg_kw": predicted_average,
                "future_risk": future_risk,
            }

        # =====================================================
        # 2. IDLE
        # =====================================================

        if current_power <= 1.0:

            return {
                "ice_power_kw": 0.0,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "mode": "IDLE",
                "predicted_peak_kw": predicted_peak,
                "predicted_avg_kw": predicted_average,
                "future_risk": future_risk,
            }

        # =====================================================
        # 3. LOW BATTERY
        # =====================================================

        if soc <= self.low_soc_threshold:

            ice_power = (
                current_power
                / self.ice_efficiency
            )

            ice_power = min(
                ice_power,
                self.ice_max_kw
            )

            return {
                "ice_power_kw": ice_power,
                "motor_power_kw": 0.0,
                "regen_power_kw": 0.0,
                "mode": "ICE_PRIORITY",
                "predicted_peak_kw": predicted_peak,
                "predicted_avg_kw": predicted_average,
                "future_risk": future_risk,
            }

        # =====================================================
        # 4. PREDICTIVE HIGH-DEMAND PREPARATION
        # =====================================================

        if predicted_peak > 25.0:

            if soc < self.high_soc_threshold:

                ice_power, motor_power = (
                    self._balanced_split(
                        current_power,
                        0.25
                    )
                )

                mode = "PREDICTIVE_ICE_PREP"

            else:

                ice_power, motor_power = (
                    self._balanced_split(
                        current_power,
                        0.40
                    )
                )

                mode = "PREDICTIVE_ELECTRIC_ASSIST"

            return {
                "ice_power_kw": ice_power,
                "motor_power_kw": motor_power,
                "regen_power_kw": 0.0,
                "mode": mode,
                "predicted_peak_kw": predicted_peak,
                "predicted_avg_kw": predicted_average,
                "future_risk": future_risk,
            }

        # =====================================================
        # 5. LOW FUTURE DEMAND
        # =====================================================

        if predicted_average < 15.0:

            ice_power, motor_power = (
                self._balanced_split(
                    current_power,
                    0.10
                )
            )

            return {
                "ice_power_kw": ice_power,
                "motor_power_kw": motor_power,
                "regen_power_kw": 0.0,
                "mode": "PREDICTIVE_ECO",
                "predicted_peak_kw": predicted_peak,
                "predicted_avg_kw": predicted_average,
                "future_risk": future_risk,
            }

        # =====================================================
        # 6. NORMAL PREDICTIVE HYBRID
        # =====================================================

        ice_power, motor_power = (
            self._balanced_split(
                current_power,
                0.30
            )
        )

        return {
            "ice_power_kw": ice_power,
            "motor_power_kw": motor_power,
            "regen_power_kw": 0.0,
            "mode": "PREDICTIVE_HYBRID",
            "predicted_peak_kw": predicted_peak,
            "predicted_avg_kw": predicted_average,
            "future_risk": future_risk,
        }


# =============================================================
# TEST
# =============================================================

if __name__ == "__main__":

    ems = PredictiveEMS()

    current_demand = 12.0

    future_predictions = [
        18,
        22,
        28,
        32,
        35,
        40,
        38,
        30,
        25,
        20,
        18,
        15,
        12,
        10,
        8,
    ]

    soc = 0.60

    result = ems.decide(
        wheel_power_kw=current_demand,
        soc=soc,
        future_predictions=future_predictions,
    )

    ice = result["ice_power_kw"]
    motor = result["motor_power_kw"]

    actual_wheel_power = (
        ice * 0.92
        + motor * 0.90
    )

    balance_error = (
        actual_wheel_power
        - current_demand
    )

    print()
    print("=" * 60)
    print("NEUROSHIFT PREDICTIVE EMS TEST")
    print("=" * 60)

    print(
        f"Mode              : {result['mode']}"
    )

    print(
        f"ICE power         : {ice:.4f} kW"
    )

    print(
        f"Motor power       : {motor:.4f} kW"
    )

    print(
        f"Predicted peak    : "
        f"{result['predicted_peak_kw']:.2f} kW"
    )

    print(
        f"Predicted average : "
        f"{result['predicted_avg_kw']:.2f} kW"
    )

    print(
        f"Future risk       : "
        f"{result['future_risk']}"
    )

    print()

    print(
        f"Current demand    : "
        f"{current_demand:.4f} kW"
    )

    print(
        f"Actual wheel power: "
        f"{actual_wheel_power:.4f} kW"
    )

    print(
        f"Balance error     : "
        f"{balance_error:.6f} kW"
    )

    print("=" * 60)
