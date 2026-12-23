"""Hari 4: SimPlugin MuJoCo Studio yang memakai modul buatan user (Hari 1-4)."""

import math
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

from Shared.Day3_Estimation import alpha_beta_update
from Shared.Day4_ForceField import force_field_planner
from Shared.mujoco_crowd_env import (
    CHASSIS_RADIUS,
    HUMAN_RADIUS,
    build_crowd_spec,
    generate_crowd_scenario,
    get_robot_pose,
    step_crowd_sfm,
)
from Shared.robot_kinematics import vw_to_wheel_vel


class SimPlugin(plugin.SimPlugin):
    """Menjalankan robot 2-wheel + crowd manusia + Force Field di MuJoCo Studio."""

    num_humans: int = 6
    seed: int = 42
    a_rep: float = 3.0
    b_rep: float = 0.4
    sensor_noise: float = 0.03
    sense_range: float = 4.0

    spec: mujoco.MjSpec | None = None
    reset_requested: bool = False

    def __init__(self) -> None:
        super().__init__()
        self._init_episode_state()

    def _init_episode_state(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.robot_start, self.goal_pos, self.h_starts, self.h_goals = (
            generate_crowd_scenario(self.num_humans, self.seed)
        )
        self.h_pos = [p.copy() for p in self.h_starts]
        self.h_vel = [np.zeros(2) for _ in range(self.num_humans)]
        self.h_est_pos: list[np.ndarray | None] = [None] * self.num_humans
        self.h_est_vel = [np.zeros(2) for _ in range(self.num_humans)]
        self.last_plan_time = -1.0
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.collided = False
        self.reached = False
        self.min_clearance = float("inf")

    def build_spec(self) -> mujoco.MjSpec:
        self._init_episode_state()
        spec = build_crowd_spec(self.robot_start, self.goal_pos, self.h_starts)
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.global_.azimuth = 90
        spec.visual.global_.elevation = -55
        return spec

    @messages.handler
    def on_load_model(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self.spec = self.build_spec()
        self.handle.set_model(self.spec)
        return True

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        if self.reset_requested:
            self.reset_requested = False
            mujoco.mj_resetData(event.model, event.data)
            mujoco.mj_forward(event.model, event.data)

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_crowd_config(self, snapshot: user_messages.CrowdConfig) -> None:
        rebuild = (
            snapshot.num_humans != self.num_humans or snapshot.seed != self.seed
        )
        self.num_humans = snapshot.num_humans
        self.seed = snapshot.seed
        self.a_rep = snapshot.a_rep
        self.b_rep = snapshot.b_rep
        self.sensor_noise = snapshot.sensor_noise
        if rebuild:
            self.reset_requested = True
            self.handle.reload()

    @messages.handler
    def on_reset_crowd(self, event: user_messages.ResetCrowdEvent) -> None:
        del event
        self.reset_requested = True
        self.handle.reload()

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        model, data = event.model, event.data
        r_pos, r_theta = get_robot_pose(data)
        control_dt = 0.05

        # Update posisi & orientasi manusia di SETIAP step (500 Hz) agar gerak halus (tidak patah-patah)
        if not self.collided and not self.reached:
            step_crowd_sfm(
                self.h_pos,
                self.h_vel,
                self.h_goals,
                self.h_starts,
                r_pos,
                model.opt.timestep,
            )
        for i in range(self.num_humans):
            mocap_id = model.body(f"human_{i}").mocapid[0]
            data.mocap_pos[mocap_id][0] = float(self.h_pos[i][0])
            data.mocap_pos[mocap_id][1] = float(self.h_pos[i][1])
            vx, vy = float(self.h_vel[i][0]), float(self.h_vel[i][1])
            if math.hypot(vx, vy) > 0.05:
                yaw_h = math.atan2(vy, vx)
                data.mocap_quat[mocap_id][0] = math.cos(0.5 * yaw_h)
                data.mocap_quat[mocap_id][1] = 0.0
                data.mocap_quat[mocap_id][2] = 0.0
                data.mocap_quat[mocap_id][3] = math.sin(0.5 * yaw_h)

        # Sensing, Estimation, dan Force Field Planner di 20 Hz (seperti robot nyata)
        if data.time - self.last_plan_time >= control_dt - 1e-6:
            self.last_plan_time = float(data.time)

            sensed: list[np.ndarray] = []
            for i in range(self.num_humans):
                d = float(np.linalg.norm(self.h_pos[i] - r_pos))
                clearance = d - (CHASSIS_RADIUS + HUMAN_RADIUS)
                self.min_clearance = min(self.min_clearance, clearance)
                if clearance < 0.0:
                    self.collided = True
                if d <= self.sense_range:
                    z = self.h_pos[i] + self.rng.normal(0.0, self.sensor_noise, size=2)
                    if self.h_est_pos[i] is None:
                        self.h_est_pos[i] = z
                        self.h_est_vel[i] = np.zeros(2)
                    else:
                        self.h_est_pos[i], self.h_est_vel[i] = alpha_beta_update(
                            self.h_est_pos[i],
                            self.h_est_vel[i],
                            z,
                            dt=control_dt,
                            alpha=0.35,
                            beta=0.05,
                        )
                    sensed.append(self.h_est_pos[i])
                else:
                    self.h_est_pos[i] = None

            dist_goal = float(np.linalg.norm(self.goal_pos - r_pos))
            if dist_goal < 0.20:
                self.reached = True

            if self.collided or self.reached:
                self.v_cmd, self.w_cmd = 0.0, 0.0
            else:
                self.v_cmd, self.w_cmd, _ = force_field_planner(
                    r_pos,
                    r_theta,
                    self.goal_pos,
                    sensed,
                    A_rep=self.a_rep,
                    B_rep=self.b_rep,
                    sense_range=self.sense_range,
                )

        w_l, w_r = vw_to_wheel_vel(self.v_cmd, self.w_cmd)
        data.actuator("left_vel").ctrl[0] = w_l
        data.actuator("right_vel").ctrl[0] = w_r

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        data = event.data
        r_pos, _ = get_robot_pose(data)
        dist_goal = float(np.linalg.norm(self.goal_pos - r_pos))
        status = (
            "TABRAKAN!"
            if self.collided
            else ("GOAL TERCAPAI!" if self.reached else "Menavigasi crowd...")
        )
        self.handle.send_to_viewer(
            user_messages.CrowdTelemetry(
                sim_time=float(data.time),
                dist_goal=dist_goal,
                min_clearance=0.0
                if self.min_clearance == float("inf")
                else self.min_clearance,
                v_cmd=self.v_cmd,
                w_cmd=self.w_cmd,
                status=status,
            )
        )
