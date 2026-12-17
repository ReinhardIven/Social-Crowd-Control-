import math
import numpy as np
from Day2_controllergoal import wrap_to_pi
from Day3_ModellingCrowd import compute_repulsion


def force_field_planner(
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    r_robot: float = 0.15,
    r_human: float = 0.30,
    k_att: float = 1.5,
    A_rep: float = 3.0,
    B_rep: float = 0.4,
    sense_range: float = 4.0,
    k_w: float = 2.0,
    k_f: float = 0.6,
    v_max: float = 0.8,
    w_max: float = 1.8,
    stop_radius: float = 0.15,
) -> tuple[float, float, np.ndarray]:
    # 1. Hitung selisih & jarak ke goal. Jika dist_goal < stop_radius: return 0.0, 0.0, np.zeros(2)
    diff_goal = goal_pos - robot_pos
    dist_goal = np.linalg.norm(diff_goal)
    if dist_goal < stop_radius:                                                                                                                                                                                                                         
        return 0.0, 0.0, np.zeros(2)
    
    # 2. Hitung F_att = k_att * (goal_pos - robot_pos) / dist_goal
    F_att = k_att * diff_goal / dist_goal
    
    # 3. Siapkan F_rep = np.zeros(2). Loop tiap h_pos di human_positions:
    #    jika jarak robot ke h_pos <= sense_range, tambahkan compute_repulsion(...) ke F_rep
    F_rep = np.zeros(2)
    for h_pos in human_positions:
        diff_human = h_pos - robot_pos
        dist_human = np.linalg.norm(diff_human)
        if dist_human <= sense_range:
            F_rep += compute_repulsion(robot_pos, h_pos, r_robot, r_human, A_rep, B_rep)

    # 4. F_total = F_att + F_rep
    F_total = F_att + F_rep

    # 5. Jika np.linalg.norm(F_total) < 1e-6: return 0.0, 0.0, F_total
    if np.linalg.norm(F_total) < 1e-6:
        return 0.0, 0.0, F_total

    # 6. Hitung target_angle = math.atan2(F_total[1], F_total[0]), alpha = wrap_to_pi(...)
    target_angle = math.atan2(F_total[1], F_total[0])
    alpha = wrap_to_pi(target_angle - robot_theta)
    
    # 7. Hitung omega & v dengan np.clip, lalu return float(v), float(omega), F_total
    omega = np.clip(k_w * alpha, -w_max, w_max)
    v = np.clip(k_f * np.linalg.norm(F_total) * max(0.0, math.cos(alpha)), 0.0, v_max)
    return float(v), float(omega), F_total  


    """
    Contoh Kasus 
    Robot di pr = (0,0) menghadap theta r  = 0 , rr = 0.15 
    Goal di pg (5.0, 0.0) dengan k_att = 1.5
    Manusia di depan robot ph = (0.8 . 0 ) dengan rh = 0.3, A_rep = 3.0, B_rep = 0.4
    """
    
# Print hanya vektor F_ATT
print(force_field_planner(np.array([0.0, 0.0]), 0.0, np.array([5.0, 0.0]), [np.array([0.8, 0.0])])[2])  

# tampilkan F rep dari manusia tersebut 
print(force_field_planner(np.array([0.0, 0.0]), 0.0, np.array([5.0, 0.0]), [np.array([0.8, 0.0])])[2] - 
      (1.5 * (np.array([5.0, 0.0]) - np.array([0.0, 0.0])) / np.linalg.norm(np.array([5.0, 0.0]) - np.array([0.0, 0.0]))))

# F total 
print(force_field_planner(np.array([0.0, 0.0]), 0.0, np.array([5.0, 0.0]), [np.array([0.8, 0.0])])[2])  


# print kecepatan linear dan omega 
print("v, omega:", force_field_planner(np.array([0.0, 0.0]), 0.0, np.array([5.0, 0.0]), [np.array([0.8, 0.0])])[:2])