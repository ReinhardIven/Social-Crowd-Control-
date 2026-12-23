import numpy as np

WHEEL_RADIUS = 0.05
WHEELBASE = 0.26

def vw_to_wheel_vel(v: float, omega: float, w_wheel_max: float = 20.0) -> tuple[float, float]:
    # calculate omega left and omega right
    omega_left = (v - (WHEELBASE / 2) * omega) / WHEEL_RADIUS
    omega_right = (v + (WHEELBASE / 2) * omega) / WHEEL_RADIUS
    
    # np.clup batasi kecepatan 
    omega_left = np.clip(omega_left, -w_wheel_max, w_wheel_max)
    omega_right = np.clip(omega_right, -w_wheel_max, w_wheel_max)
    
    return float(omega_left), float(omega_right)


# Kasus A kecepatan linear 0.5 m/s dan kecepatan angular 0
omega_left, omega_right = vw_to_wheel_vel(0.5, 0, 20.0)
print(f"Kasus A: Omega Left = {omega_left:.2f} rad/s, Omega Right = {omega_right:.2f} rad/s")
# Kasus B kecepatan linear 0.4 m/s dan kecepatan angular 1 rad/s
omega_left, omega_right = vw_to_wheel_vel(0.4, 1, 20.0)


#print hasil 

print(f"Kasus B: Omega Left = {omega_left:.2f} rad/s, Omega Right = {omega_right:.2f} rad/s")


