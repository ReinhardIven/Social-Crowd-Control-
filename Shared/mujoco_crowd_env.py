"""Environment MuJoCo Crowd Navigation (menggunakan modul buatan user Hari 1-4).

Menyatukan:
- Robot 2-wheel differential drive (robot_kinematics.vw_to_wheel_vel)
- Crowd manusia dengan Social Force Model (Day3_ModellingCrowd.compute_repulsion)
- Sensing jarak terbatas + noise + Estimator (Day3_Estimation.alpha_beta_update)
- Evaluasi 5 metrik komparatif (SR, CR, DR, T_nav, Path Efficiency, Angular Jerk)
"""

import argparse
import math
import time
import mujoco
import mujoco.viewer
import numpy as np

from Shared.robot_kinematics import CHASSIS_RADIUS, WHEEL_RADIUS, WHEELBASE, vw_to_wheel_vel
from Shared.Day3_ModellingCrowd import compute_repulsion
from Shared.Day3_Estimation import alpha_beta_update
from Shared.Day4_ForceField import force_field_fair_planner, force_field_planner

HUMAN_RADIUS = 0.30
COMFORT_DIST = 0.25  # jarak bersih (surface-to-surface) nyaman


def generate_crowd_scenario(
    num_humans: int = 6, seed: int = 42, half_size: float = 3.5
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Membuat skenario pejalan kaki (berpapasan + menyeberang jalur) yang alami."""
    rng = np.random.default_rng(seed)
    robot_start = np.array([-3.0, 0.0], dtype=float)
    goal_pos = np.array([3.0, 0.0], dtype=float)

    starts: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    for i in range(num_humans):
        if i % 2 == 0:
            # Pejalan kaki berpapasan (dari kanan ke kiri di jalur berbeda)
            y_lane = rng.uniform(-1.8, 1.8)
            s = np.array([rng.uniform(1.8, half_size), y_lane])
            g = np.array([-half_size, y_lane + rng.uniform(-0.4, 0.4)])
        else:
            # Pejalan kaki menyeberang (atas <-> bawah)
            x_lane = rng.uniform(-1.8, 2.2)
            direction = 1.0 if (i % 4 == 1) else -1.0
            s = np.array([x_lane, direction * rng.uniform(2.0, half_size)])
            g = np.array([x_lane + rng.uniform(-0.4, 0.4), -direction * half_size])
        starts.append(s)
        goals.append(g)
    return robot_start, goal_pos, starts, goals


def build_crowd_spec(
    robot_start: np.ndarray,
    goal_pos: np.ndarray,
    human_starts: list[np.ndarray],
) -> mujoco.MjSpec:
    """Membangun arena MuJoCo berisi robot 2-wheel, goal marker, dan N manusia."""
    spec = mujoco.MjSpec()
    spec.modelname = "social_crowd_navigation"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    world = spec.worldbody
    world.add_light(
        pos=[0, 0, 6.0],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.1],
        rgba=[0.88, 0.90, 0.92, 1.0],
    )
    world.add_geom(
        name="goal_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[float(goal_pos[0]), float(goal_pos[1]), 0.005],
        size=[0.20, 0.005, 0.0],
        contype=0,
        conaffinity=0,
        rgba=[0.1, 0.85, 0.3, 0.65],
    )

    # Robot 2-wheel
    chassis = world.add_body(
        name="chassis", pos=[float(robot_start[0]), float(robot_start[1]), 0.08]
    )
    chassis.add_freejoint(name="root")
    chassis.add_geom(
        name="chassis_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CHASSIS_RADIUS, 0.04, 0.0],
        mass=2.0,
        rgba=[0.2, 0.55, 0.9, 1.0],
    )
    chassis.add_geom(
        name="nose",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[CHASSIS_RADIUS * 0.7, 0.0, 0.045],
        size=[0.03, 0.02, 0.01],
        mass=0.05,
        rgba=[0.95, 0.3, 0.2, 1.0],
    )

    for side, y_offset in [("left", WHEELBASE / 2.0), ("right", -WHEELBASE / 2.0)]:
        wheel = chassis.add_body(name=f"{side}_wheel", pos=[0.0, y_offset, -0.03])
        wheel.add_joint(
            name=f"{side}_wheel_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            damping=0.02,
            armature=0.005,
        )
        wheel.add_geom(
            name=f"{side}_wheel_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[WHEEL_RADIUS, 0.015, 0.0],
            euler=[90.0, 0.0, 0.0],
            mass=0.2,
            friction=[1.2, 0.005, 0.0001],
            rgba=[0.12, 0.12, 0.12, 1.0],
        )
        kv = 0.8
        act = spec.add_actuator(
            name=f"{side}_vel",
            target=f"{side}_wheel_joint",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.gainprm[0] = kv
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.biasprm[2] = -kv

    for cname, x_offset in [("front_caster", 0.10), ("rear_caster", -0.10)]:
        chassis.add_geom(
            name=cname,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[x_offset, 0.0, -0.055],
            size=[0.025, 0.0, 0.0],
            mass=0.05,
            priority=1,
            friction=[0.001, 0.0001, 0.0001],
            rgba=[0.4, 0.4, 0.4, 1.0],
        )

    # Agen manusia (mocap: badan + kepala + penanda arah hadap agar terlihat orientasinya)
    for i, h_pos in enumerate(human_starts):
        h_body = world.add_body(
            name=f"human_{i}",
            mocap=True,
            pos=[float(h_pos[0]), float(h_pos[1]), 0.0],
        )
        # Torso (silinder)
        h_body.add_geom(
            name=f"human_{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, 0.70],
            size=[HUMAN_RADIUS * 0.75, 0.45, 0.0],
            rgba=[0.88, 0.48, 0.18, 0.95],
        )
        # Kepala
        h_body.add_geom(
            name=f"human_{i}_head",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[0.0, 0.0, 1.32],
            size=[0.14, 0.0, 0.0],
            contype=0,
            conaffinity=0,
            rgba=[0.95, 0.80, 0.68, 1.0],
        )
        # Penanda arah pandang/hidung (+X lokal)
        h_body.add_geom(
            name=f"human_{i}_face",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.13, 0.0, 1.32],
            size=[0.04, 0.06, 0.03],
            contype=0,
            conaffinity=0,
            rgba=[0.15, 0.15, 0.15, 1.0],
        )

    return spec


def get_robot_pose(data: mujoco.MjData) -> tuple[np.ndarray, float]:
    pos = data.body("chassis").xpos
    w, x, y, z = data.body("chassis").xquat
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([float(pos[0]), float(pos[1])]), yaw


def step_crowd_sfm(
    human_pos: list[np.ndarray],
    human_vel: list[np.ndarray],
    human_goals: list[np.ndarray],
    human_starts: list[np.ndarray],
    robot_pos: np.ndarray,
    dt: float,
    v_pref: float = 0.85,
) -> None:
    """Update posisi & kecepatan manusia dengan sidestepping halus (anti-pantul)."""
    n = len(human_pos)
    new_vels: list[np.ndarray] = []
    for i in range(n):
        to_goal = human_goals[i] - human_pos[i]
        dist_g = float(np.linalg.norm(to_goal))
        if dist_g < 0.35:
            # Balik arah kontinu (swap start <-> goal) agar tidak ada teleportasi fisik
            human_starts[i], human_goals[i] = human_goals[i].copy(), human_starts[i].copy()
            to_goal = human_goals[i] - human_pos[i]
            dist_g = max(float(np.linalg.norm(to_goal)), 1e-4)

        dir_goal = to_goal / dist_g
        # Variasi kecil kecepatan tiap pejalan kaki (0.75 - 1.00 m/s)
        v_i_pref = v_pref * (0.88 + 0.05 * (i % 4))
        v_des = v_i_pref * dir_goal
        f_goal = 3.0 * (v_des - human_vel[i])

        f_avoid = np.zeros(2)
        for j in range(n):
            if i == j:
                continue
            diff = human_pos[i] - human_pos[j]
            d = max(float(np.linalg.norm(diff)), 1e-4)
            if d < 2.2:
                # Gaya tolak radial lembut + sidestep tangensial (geser kanan saat berpapasan)
                rep = compute_repulsion(
                    human_pos[i], human_pos[j], HUMAN_RADIUS, HUMAN_RADIUS, A=0.9, B=0.35
                )
                n_vec = diff / d
                # Vektor tegak lurus (tangensial) agar saling menyalip halus, bukan terpental mundur
                tangent = np.array([-n_vec[1], n_vec[0]])
                f_avoid += rep + 0.45 * float(np.linalg.norm(rep)) * tangent

        # Sedikit menghindar dari robot (tetap halus)
        diff_r = human_pos[i] - robot_pos
        d_r = max(float(np.linalg.norm(diff_r)), 1e-4)
        if d_r < 2.0:
            rep_r = compute_repulsion(
                human_pos[i], robot_pos, HUMAN_RADIUS, CHASSIS_RADIUS, A=0.8, B=0.35
            )
            n_r = diff_r / d_r
            tangent_r = np.array([-n_r[1], n_r[0]])
            f_avoid += rep_r + 0.45 * float(np.linalg.norm(rep_r)) * tangent_r

        vel = human_vel[i] + (f_goal + f_avoid) * dt
        speed = float(np.linalg.norm(vel))
        if speed > 1.05:
            vel = vel * (1.05 / speed)
        new_vels.append(vel)

    for i in range(n):
        human_vel[i] = new_vels[i]
        human_pos[i] = human_pos[i] + human_vel[i] * dt


def run_episode(
    num_humans: int = 6,
    seed: int = 42,
    sensor_noise: float = 0.03,
    sense_range: float = 4.0,
    max_time: float = 25.0,
    view: bool = False,
    A_rep: float = 7.0,
    B_rep: float = 0.6,
    planner_mode: str = "force_field",
    sarl_planner=None,
    k_att: float = 1.5,
    k_f: float = 0.6,
    k_w: float = 2.0,
    k_tang: float = 0.5,
    t_pred: float = 0.6,
) -> dict[str, float | bool]:
    """Menjalankan 1 episode di MuJoCo dan mengembalikan 5 metrik evaluasi."""
    rng = np.random.default_rng(seed)
    robot_start, goal_pos, h_starts, h_goals = generate_crowd_scenario(num_humans, seed)
    model = build_crowd_spec(robot_start, goal_pos, h_starts).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    h_starts_ep = [p.copy() for p in h_starts]
    h_goals_ep = [p.copy() for p in h_goals]
    h_pos = [p.copy() for p in h_starts_ep]
    h_vel = [np.zeros(2) for _ in range(num_humans)]
    h_est_pos: list[np.ndarray | None] = [None] * num_humans
    h_est_vel = [np.zeros(2) for _ in range(num_humans)]

    control_dt = 0.05  # 20 Hz planner loop
    substeps = int(round(control_dt / model.opt.timestep))
    max_ticks = int(max_time / control_dt)

    # Catatan metrik evaluasi
    path_length = 0.0
    prev_pos = robot_start.copy()
    prev_omega = 0.0
    jerk_sum = 0.0
    discomfort_steps = 0
    min_clearance = float("inf")
    max_h_jump = 0.0
    collided = False
    success = False

    viewer = None
    if view:
        viewer = mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        )
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = (0.0, 0.0, 0.0)
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -90.0
            viewer.cam.distance = 13.5
        viewer.sync()
    try:
        v_cmd, w_cmd = 0.0, 0.0
        ticks = 0
        for tick in range(max_ticks):
            ticks = tick + 1
            r_pos, r_theta = get_robot_pose(data)

            # 1. Sensing & Estimation (Alpha-Beta Filter buatan user)
            sensed_positions: list[np.ndarray] = []
            sensed_velocities: list[np.ndarray] = []
            for i in range(num_humans):
                true_d = float(np.linalg.norm(h_pos[i] - r_pos))
                if true_d <= sense_range:
                    z_meas = h_pos[i] + rng.normal(0.0, sensor_noise, size=2)
                    if h_est_pos[i] is None:
                        h_est_pos[i] = z_meas
                        h_est_vel[i] = np.zeros(2)
                    else:
                        h_est_pos[i], h_est_vel[i] = alpha_beta_update(
                            h_est_pos[i], h_est_vel[i], z_meas, dt=control_dt, alpha=0.35, beta=0.05
                        )
                    sensed_positions.append(h_est_pos[i])
                    sensed_velocities.append(h_est_vel[i])
                else:
                    h_est_pos[i] = None

                clearance = true_d - (CHASSIS_RADIUS + HUMAN_RADIUS)
                min_clearance = min(min_clearance, clearance)
                if clearance < 0.0:
                    collided = True

            if min_clearance < COMFORT_DIST:
                # Cek pada tick saat ini apakah ada manusia di zona tidak nyaman
                tick_min = min(
                    float(np.linalg.norm(hp - r_pos)) - (CHASSIS_RADIUS + HUMAN_RADIUS)
                    for hp in h_pos
                )
                if tick_min < COMFORT_DIST:
                    discomfort_steps += 1

            path_length += float(np.linalg.norm(r_pos - prev_pos))
            prev_pos = r_pos.copy()

            if collided:
                break
            if float(np.linalg.norm(goal_pos - r_pos)) < 0.20:
                success = True
                break

            # 2. Motion Planning: Force Field (Hari 4) vs SARL (Hari 5)
            if planner_mode == "sarl":
                if sarl_planner is None:
                    raise ValueError("sarl_planner harus diberikan saat planner_mode='sarl'")
                # Update keputusan SARL tiap 0.15s (3 tick) agar tidak zig-zag liar di 20Hz
                if tick % 3 == 0:
                    v_cmd, w_cmd = sarl_planner.select_action(
                        r_pos,
                        r_theta,
                        goal_pos,
                        sensed_positions,
                        sensed_velocities,
                        prev_w=prev_omega,
                    )
            elif planner_mode == "force_field_fair":
                v_cmd, w_cmd, _ = force_field_fair_planner(
                    r_pos,
                    r_theta,
                    goal_pos,
                    sensed_positions,
                    sensed_velocities,
                    k_att=k_att,
                    A_rep=A_rep,
                    B_rep=B_rep,
                    k_tang=k_tang,
                    t_pred=t_pred,
                    sense_range=sense_range,
                    k_w=k_w,
                    k_f=k_f,
                )
            else:
                v_cmd, w_cmd, _ = force_field_planner(
                    r_pos,
                    r_theta,
                    goal_pos,
                    sensed_positions,
                    k_att=k_att,
                    A_rep=A_rep,
                    B_rep=B_rep,
                    sense_range=sense_range,
                    k_w=k_w,
                    k_f=k_f,
                )
            jerk_sum += abs(w_cmd - prev_omega) / control_dt
            prev_omega = w_cmd

            w_l, w_r = vw_to_wheel_vel(v_cmd, w_cmd)

            # 3. Step Crowd & MuJoCo Physics
            prev_h_pos = [p.copy() for p in h_pos]
            step_crowd_sfm(h_pos, h_vel, h_goals_ep, h_starts_ep, r_pos, control_dt)
            for i in range(num_humans):
                h_jump = float(np.linalg.norm(h_pos[i] - prev_h_pos[i]))
                if h_jump > max_h_jump:
                    max_h_jump = h_jump
                mocap_id = model.body(f"human_{i}").mocapid[0]
                data.mocap_pos[mocap_id][0] = float(h_pos[i][0])
                data.mocap_pos[mocap_id][1] = float(h_pos[i][1])

            for _ in range(substeps):
                data.actuator("left_vel").ctrl[0] = w_l
                data.actuator("right_vel").ctrl[0] = w_r
                mujoco.mj_step(model, data)

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(control_dt)
    finally:
        if viewer is not None:
            viewer.close()

    straight_dist = float(np.linalg.norm(goal_pos - robot_start))
    return {
        "success": success,
        "collision": collided,
        "timeout": (not success and not collided),
        "nav_time": float(data.time),
        "discomfort_rate": discomfort_steps / max(ticks, 1),
        "path_efficiency": straight_dist / max(path_length, 1e-6) if success else 0.0,
        "angular_jerk": jerk_sum / max(ticks, 1),
        "min_clearance": min_clearance,
        "max_h_jump": max_h_jump,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--humans", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()

    metrics = run_episode(
        num_humans=args.humans, seed=args.seed, sensor_noise=args.noise, view=args.view
    )
    print("\n=== Hasil Evaluasi Force Field di MuJoCo ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:18s}: {v:.3f}")
        else:
            print(f"  {k:18s}: {v}")


if __name__ == "__main__":
    main()
