import math
import numpy as np

def wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def goal_controller(
    x: float, y: float, theta: float,
    gx: float, gy: float,
    k_dist: float = 1.5, k_w: float = 2.0,
    v_max: float = 0.8, w_max: float = 1.8,
    stop_radius: float = 0.15,
) -> tuple[float, float, float]:
    # 1. Hitung dx, dy, dan dist = math.hypot(dx, dy)
    dx = gx - x
    dy = gy - y
    dist = math.hypot(dx, dy)

    # 2. Jika dist < stop_radius, kembalikan (0.0, 0.0, float(dist))
    if dist < stop_radius:
        return 0.0, 0.0, float(dist)

    # 3. Hitung target_angle = math.atan2(dy, dx), lalu alpha = wrap_to_pi(...)
    target_angle = math.atan2(dy, dx)
    alpha = wrap_to_pi(target_angle - theta)

    # 4. Hitung omega dan v (jangan lupa np.clip!)
    v = k_dist * dist * max(0.0, math.cos(alpha))  # v = k_dist * dist * max(0.0, math.cos(alpha))
    omega = k_w * alpha
    v = np.clip(v, -v_max, v_max)
    omega = np.clip(omega, -w_max, w_max)

    return float(v), float(omega), float(dist)


# # kasus 1 theta = 3.0 rad dan theta = -3.0 rad, maka alpha = wrap_to_pi(-3.0 - 3.0
# print(wrap_to_pi(-3.0 - 3.0))  # -0.28318530717958623

# # kasus 2  Robot berada di (1.9 , 0.0 ) dengan theta = 0 dan goal berada di (2.0 ,0.0) 

# # print distance only from goal controller function 
# print(goal_controller(0.0, 0.0, 0.0, -2.0, 0.0)[2])

# # print omega only from goal controller function
# print(goal_controller(0.0, 0.0, 0.0, -2.0, 0.0)[1])

# # print linear velocity only for goal controller function
# print(goal_controller(0.0, 0.0, 0.0, -2.0, 0.0)[0])

