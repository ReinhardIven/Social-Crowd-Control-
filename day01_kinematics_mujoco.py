"""Hari 1: Pengenalan MuJoCo (MjSpec, MjModel, MjData) & Kinematika 2-Wheel Robot.

Menjalankan simulasi headless (default) atau dengan viewer interaktif (--view).
"""

import argparse
import math
import time
import mujoco
import mujoco.viewer
import numpy as np

WHEEL_RADIUS = 0.05   # meter (5 cm)
WHEELBASE = 0.26      # meter (jarak antar roda kiri-kanan, L)
CHASSIS_RADIUS = 0.15 # meter (muat di celah crowd manusia)


def build_two_wheel_robot_spec() -> mujoco.MjSpec:
    """Membuat model robot 2-wheel differential drive sederhana via MjSpec."""
    spec = mujoco.MjSpec()
    spec.modelname = "two_wheel_robot"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Lantai
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10.0, 10.0, 0.1],
        rgba=[0.85, 0.88, 0.90, 1.0],
    )

    # Badan utama robot (chassis) di atas lantai (z = 0.08 m)
    chassis = spec.worldbody.add_body(name="chassis", pos=[0.0, 0.0, 0.08])
    chassis.add_freejoint(name="root")
    chassis.add_geom(
        name="chassis_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CHASSIS_RADIUS, 0.04, 0.0],
        mass=2.0,
        rgba=[0.2, 0.5, 0.85, 1.0],
    )
    # Penanda arah depan robot (nose)
    chassis.add_geom(
        name="nose",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[CHASSIS_RADIUS * 0.7, 0.0, 0.045],
        size=[0.03, 0.02, 0.01],
        mass=0.05,
        rgba=[0.95, 0.3, 0.2, 1.0],
    )

    # Roda kiri (+y) dan roda kanan (-y), sumbu putar di sumbu Y lokal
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

        # Velocity servo actuator: tau = kv * (ctrl - qvel)
        kv = 0.3
        act = spec.add_actuator(
            name=f"{side}_vel",
            target=f"{side}_wheel_joint",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        act.gainprm[0] = kv
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.biasprm[2] = -kv

    # Caster depan & belakang (gesekan sangat kecil untuk kestabilan)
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


def vw_to_wheel_vel(v: float, omega: float) -> tuple[float, float]:
    """Konversi kecepatan linear (v) dan sudut (omega) ke kecepatan roda (rad/s)."""
    omega_left = (v - 0.5 * WHEELBASE * omega) / WHEEL_RADIUS
    omega_right = (v + 0.5 * WHEELBASE * omega) / WHEEL_RADIUS
    return omega_left, omega_right


def get_yaw_from_quat(quat: np.ndarray) -> float:
    """Ambil sudut yaw (rad) dari quaternion MuJoCo [w, x, y, z]."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="Buka MuJoCo viewer interaktif")
    args = parser.parse_args()

    spec = build_two_wheel_robot_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Target gerak melingkar: v = 0.4 m/s, omega = 0.5 rad/s
    v_cmd, omega_cmd = 0.4, 0.5
    w_left, w_right = vw_to_wheel_vel(v_cmd, omega_cmd)
    print(f"Perintah: v={v_cmd} m/s, omega={omega_cmd} rad/s")
    print(f"Target kecepatan roda: kiri={w_left:.2f} rad/s, kanan={w_right:.2f} rad/s\n")

    viewer = mujoco.viewer.launch_passive(model, data) if args.view else None
    try:
        steps = int(5.0 / model.opt.timestep)
        for step in range(steps):
            data.actuator("left_vel").ctrl[0] = w_left
            data.actuator("right_vel").ctrl[0] = w_right
            mujoco.mj_step(model, data)

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(model.opt.timestep)

            if step % 500 == 0 or step == steps - 1:
                pos = data.body("chassis").xpos
                yaw = get_yaw_from_quat(data.body("chassis").xquat)
                print(
                    f"t={data.time:4.2f}s | pos=({pos[0]:6.3f}, {pos[1]:6.3f}) m | "
                    f"yaw={math.degrees(yaw):6.2f} deg"
                )
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
