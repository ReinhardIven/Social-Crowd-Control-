"""Modul Kinematika Robot 2-Wheel Differential Drive (Hari 1)."""

import numpy as np

WHEEL_RADIUS = 0.05   # meter
WHEELBASE = 0.26      # meter
CHASSIS_RADIUS = 0.15 # meter


def vw_to_wheel_vel(
    v: float, omega: float, w_wheel_max: float = 20.0
) -> tuple[float, float]:
    """Konversi perintah (v, omega) ke kecepatan roda kiri & kanan (rad/s)."""
    omega_left = (v - (WHEELBASE / 2.0) * omega) / WHEEL_RADIUS
    omega_right = (v + (WHEELBASE / 2.0) * omega) / WHEEL_RADIUS

    omega_left = np.clip(omega_left, -w_wheel_max, w_wheel_max)
    omega_right = np.clip(omega_right, -w_wheel_max, w_wheel_max)

    return float(omega_left), float(omega_right)


if __name__ == "__main__":
    w_l, w_r = vw_to_wheel_vel(0.5, 0.0, 20.0)
    print(f"Kasus A: Omega Left = {w_l:.2f} rad/s, Omega Right = {w_r:.2f} rad/s")

    w_l, w_r = vw_to_wheel_vel(0.4, 1.0, 20.0)
    print(f"Kasus B: Omega Left = {w_l:.2f} rad/s, Omega Right = {w_r:.2f} rad/s")
