import numpy as np


class Vehicle:
    def __init__(
        self,
        mass=1650,
        gravity=9.81,
        air_density=1.225,
        drag_coefficient=0.29,
        frontal_area=2.2,
        rolling_coefficient=0.012
    ):
        self.mass = mass
        self.gravity = gravity
        self.air_density = air_density
        self.drag_coefficient = drag_coefficient
        self.frontal_area = frontal_area
        self.rolling_coefficient = rolling_coefficient

    def calculate_forces(self, speed, acceleration, road_grade=0):
        """
        speed       : vehicle speed in m/s
        acceleration: vehicle acceleration in m/s^2
        road_grade  : road angle in radians
        """

        # Inertial force
        F_acc = self.mass * acceleration

        # Rolling resistance
        F_roll = (
            self.mass
            * self.gravity
            * self.rolling_coefficient
            * np.cos(road_grade)
        )

        # Aerodynamic drag
        F_aero = (
            0.5
            * self.air_density
            * self.drag_coefficient
            * self.frontal_area
            * speed**2
        )

        # Road grade resistance
        F_grade = self.mass * self.gravity * np.sin(road_grade)

        # Total tractive force
        F_total = F_acc + F_roll + F_aero + F_grade

        # Wheel power
        power_wheel = F_total * speed

        return {
            "F_acc": F_acc,
            "F_roll": F_roll,
            "F_aero": F_aero,
            "F_grade": F_grade,
            "F_total": F_total,
            "power_wheel": power_wheel
        }


if __name__ == "__main__":

    vehicle = Vehicle()

    # Example:
    # 60 km/h = 16.67 m/s
    # acceleration = 1 m/s²
    speed = 60 / 3.6
    acceleration = 1.0

    result = vehicle.calculate_forces(
        speed=speed,
        acceleration=acceleration
    )

    print("================================")
    print("     NEUROSHIFT VEHICLE TWIN")
    print("================================")

    for key, value in result.items():
        print(f"{key:15s}: {value:.3f}")

    print("================================")
