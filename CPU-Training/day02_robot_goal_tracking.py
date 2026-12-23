"""Hari 2: System Modelling Robot 2-Wheel + Closed-Loop Goal Tracking di MuJoCo."""

import argparse
import math
import time
import mujoco
import mujoco.viewer
import numpy as np

WHEEL_RADIUS = 0.05
WHEELBASE = 0.26
CHASSIS_RADIUS = 0.15


def wrap_to_pi(angle: float) -> float:
    """Normalisasi sudut ke rentang [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def build_arena_with_robot(goal_xy: tuple[float, float]) -> mujoco.MjSpec:
    """Membuat arena 10x10 m, goal marker hijau, dan robot 2-wheel."""
    spec = mujoco.MjSpec()
    spec.modelname = "day02_goal_tracking"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Lantai & penanda goal (hijau transparan, tanpa kolisi)
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[6.0, 6.0, 0.1],
        rgba=[0.88, 0.90, 0.92, 1.0],
    )
    spec.worldbody.add_geom(
        name="goal_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[goal_xy[0], goal_xy[1], 0.005],
        size=[0.20, 0.005, 0.0],
        contype=0,
        conaffinity=0,
        rgba=[0.1, 0.85, 0.3, 0.6],
    )

    # Robot chassis
    chassis = spec.worldbody.add_body(name="chassis", pos=[0.0, 0.0, 0.08])
    chassis.add_freejoint(name="root")
    chassis.add_geom(
        name="chassis_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CHASSIS_RADIUS, 0.04, 0.0],
        mass=2.0,
        rgba=[0.2, 0.5, 0.85, 1.0],
    )
    chassis.add_geom(
        name="nose",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[CHASSIS_RADIUS * 0.7, 0.0, 0.045],
        size=[0.03, 0.02, 0.01],
        mass=0.05,
        rgba=[0.95, 0.3, 0.2, 1.0],
    )

    # Roda kiri & kanan dengan kv lebih responsif (0.8)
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
            rgba=[0.15, 0.15, 0.15, 1.0],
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

    # Caster depan & belakang
    for cname, x_offset in [("front_caster", 0.10), ("rear_caster", -0.10)]:
        chassis.add_geom(
            name=cname,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=[x_offset, 0.0, -0.055],
            size=[0.025, 0.0, 0.0],
            mass=0.05,
            friction=[0.01, 0.001, 0.0001],
            rgba=[0.4, 0.4, 0.4, 1.0],
        )

    return spec


def get_robot_pose(data: mujoco.MjData) -> tuple[float, float, float]:
    """Mengembalikan (x, y, yaw_rad) dari state MuJoCo."""
    pos = data.body("chassis").xpos
    w, x, y, z = data.body("chassis").xquat
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return float(pos[0]), float(pos[1]), yaw


def goal_controller(
    x: float,
    y: float,
    theta: float,
    goal_xy: tuple[float, float],
    v_max: float = 0.6,
    omega_max: float = 1.8,
) -> tuple[float, float, float]:
    """Closed-loop P-controller menuju goal (gx, gy). Mengembalikan (v, omega, jarak)."""
    dx = goal_xy[0] - x
    dy = goal_xy[1] - y
    dist = math.hypot(dx, dy)
    if dist < 0.15:
        return 0.0, 0.0, dist

    alpha = wrap_to_pi(math.atan2(dy, dx) - theta)
    omega = float(np.clip(2.0 * alpha, -omega_max, omega_max))
    # Robot hanya maju jika arah hadapnya sudah cukup mengarah ke goal
    v = float(np.clip(0.8 * dist * max(0.0, math.cos(alpha)), 0.0, v_max))
    return v, omega, dist


def vw_to_wheel_vel(v: float, omega: float) -> tuple[float, float]:
    return (
        (v - 0.5 * WHEELBASE * omega) / WHEEL_RADIUS,
        (v + 0.5 * WHEELBASE * omega) / WHEEL_RADIUS,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="Buka MuJoCo viewer")
    parser.add_argument("--gx", type=float, default=2.5, help="Koordinat X goal")
    parser.add_argument("--gy", type=float, default=2.0, help="Koordinat Y goal")
    args = parser.parse_args()

    goal_xy = (args.gx, args.gy)
    model = build_arena_with_robot(goal_xy).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    viewer = mujoco.viewer.launch_passive(model, data) if args.view else None
    try:
        max_steps = int(15.0 / model.opt.timestep)
        for step in range(max_steps):
            x, y, theta = get_robot_pose(data)
            v, omega, dist = goal_controller(x, y, theta, goal_xy)
            w_l, w_r = vw_to_wheel_vel(v, omega)

            data.actuator("left_vel").ctrl[0] = w_l
            data.actuator("right_vel").ctrl[0] = w_r
            mujoco.mj_step(model, data)

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(model.opt.timestep)

            if step % 500 == 0 or dist < 0.15:
                print(
                    f"t={data.time:5.2f}s | pos=({x:5.2f}, {y:5.2f}) | "
                    f"yaw={math.degrees(theta):6.1f} deg | dist={dist:4.2f} m"
                )
                if dist < 0.15:
                    print("Goal tercapai!")
                    break
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
