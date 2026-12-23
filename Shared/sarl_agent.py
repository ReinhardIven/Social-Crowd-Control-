"""Hari 5: Pure SARL (Chen et al., ICRA 2019) untuk Robot Non-Holonomic.

Implementasi SARL Murni (tanpa fitur rekayasa manual & tanpa multi-step rollout):
1. Input fitur mentah saja (robot-centric):
   - robot_feat (4): [dist_goal/6, cos(alpha), sin(alpha), robot_v]
   - pair_feats (5): [px_loc/4, py_loc/4, vx_loc/1.5, vy_loc/1.5, d/4]
   (TANPA t_cpa, TANPA c_cpa, TANPA closing-speed manual).
2. Arsitektur Masked Self-Attention Value Network (identik Chen et al., 2019;
   masking hanya agar N=0 menghasilkan crowd_vec = 0 tanpa NaN).
3. Pemilihan aksi murni 1-Step Bellman Lookahead (Chen et al., 2019 Eq. 2):
   a* = argmax_a [ R(s, a) + gamma * V_theta(s_{t+dt}) ]
   (TANPA 6-step rollout, TANPA cek 3 kecepatan manusia, TANPA buffer -0.08 m,
   TANPA penalti smoothing prev_w).
4. Training: Stage 1 IL Warm-Start (500 ep) + Stage 2 Pure 1-Step Deep V-Learning
   (1.500 ep) dengan validasi MuJoCo strictly pada val_seeds 100..109 (zero leakage).
"""

from __future__ import annotations

<<<<<<< Updated upstream:sarl_agent.py
import copy
=======
import argparse
from collections import deque
from Shared.sarl_variants import Training, PaperValueNet, orca_teacher
>>>>>>> Stashed changes:Shared/sarl_agent.py
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn

<<<<<<< Updated upstream:sarl_agent.py
from Day2_controllergoal import wrap_to_pi
from Day3_Estimation import alpha_beta_update
from Day3_ModellingCrowd import compute_repulsion
from Day5_Sarl_Reward import compute_sarl_reward
from robot_kinematics import CHASSIS_RADIUS

HUMAN_RADIUS = 0.30
R_SUM = CHASSIS_RADIUS + HUMAN_RADIUS  # 0.45 m
SENSE_RANGE = 4.0
CONTROL_DECISION_DT = 0.15  # Selaras dengan tick % 3 pada loop 20 Hz di mujoco_crowd_env.py
PAIR_DIM = 5
DUMMY_ROW = np.array([0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float32)

# 24 kandidat aksi diskrit simetris (v, omega), termasuk berhenti (0.0, 0.0)
CANDIDATE_ACTIONS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, -1.5),
    (0.0, 1.5),
    *[(v, w) for v in (0.30, 0.55, 0.80) for w in (-1.6, -1.0, -0.5, 0.0, 0.5, 1.0, 1.6)],
]
_ACTIONS_V = np.array([a[0] for a in CANDIDATE_ACTIONS], dtype=np.float64)
_ACTIONS_W = np.array([a[1] for a in CANDIDATE_ACTIONS], dtype=np.float64)


def build_sarl_features(
    robot_pos: np.ndarray,
    robot_theta: float,
    robot_v: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Mengubah state dunia menjadi fitur mentah robot-centric untuk Pure SARL.

    Returns:
        robot_feat: (4,) -> [dist_goal/6, cos(alpha), sin(alpha), robot_v]
        pair_feats: (N, 5) -> [px_loc/4, py_loc/4, vx_loc/1.5, vy_loc/1.5, d/4]
    """
    diff_g = goal_pos - robot_pos
    dist_g = float(np.linalg.norm(diff_g))
    alpha = wrap_to_pi(math.atan2(float(diff_g[1]), float(diff_g[0])) - robot_theta)
    robot_feat = np.array(
        [min(dist_g / 6.0, 1.5), math.cos(alpha), math.sin(alpha), robot_v],
        dtype=np.float32,
    )

    if len(human_positions) == 0:
        return robot_feat, DUMMY_ROW[None, :].copy()

    cos_t = math.cos(-robot_theta)
    sin_t = math.sin(-robot_theta)
    r_vx = robot_v * math.cos(robot_theta)
    r_vy = robot_v * math.sin(robot_theta)

    rows = []
    for h_pos, h_vel in zip(human_positions, human_velocities):
        dp_x = float(h_pos[0] - robot_pos[0])
        dp_y = float(h_pos[1] - robot_pos[1])
        dv_x = float(h_vel[0] - r_vx)
        dv_y = float(h_vel[1] - r_vy)

        px_loc = cos_t * dp_x - sin_t * dp_y
        py_loc = sin_t * dp_x + cos_t * dp_y
        vx_loc = cos_t * dv_x - sin_t * dv_y
        vy_loc = sin_t * dv_x + cos_t * dv_y
        d = math.hypot(px_loc, py_loc)

        rows.append([px_loc / 4.0, py_loc / 4.0, vx_loc / 1.5, vy_loc / 1.5, d / 4.0])
    return robot_feat, np.array(rows, dtype=np.float32)
=======
from Shared.sarl_sim import (
    HUMAN_RADIUS, R_SUM, SENSE_RANGE, CONTROL_DECISION_DT, PAIR_DIM, DUMMY_ROW,
    CANDIDATE_ACTIONS, _ACTIONS_V, _ACTIONS_W, CHASSIS_RADIUS, compute_sarl_reward,
    build_sarl_features, candidates, _sim_kinematic_crowd_step, _il_demonstrator,
    _generate_training_scenario, _step_robot_and_sense,
)
>>>>>>> Stashed changes:Shared/sarl_agent.py


def _mirror_sample(rf: np.ndarray, pf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Augmentasi cermin kiri-kanan (y -> -y) agar policy simetris."""
    rf_m = rf.copy()
    rf_m[2] = -rf_m[2]  # sin(-alpha) = -sin(alpha)
    pf_m = pf.copy()
    pf_m[:, 1] = -pf_m[:, 1]  # py_loc
    pf_m[:, 3] = -pf_m[:, 3]  # vy_loc
    return rf_m, pf_m


def _collate_padded(batch_rf: list[np.ndarray], batch_pf: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Padding pair_feats panjang bervariasi menggunakan DUMMY_ROW."""
    bsz = len(batch_rf)
    max_n = max(pf.shape[0] for pf in batch_pf)
    rf_arr = np.stack(batch_rf).astype(np.float32, copy=False)
    pf_arr = np.broadcast_to(DUMMY_ROW, (bsz, max_n, PAIR_DIM)).copy()
    for i, pf in enumerate(batch_pf):
        n_i = pf.shape[0]
        pf_arr[i, :n_i, :] = pf
    return torch.from_numpy(rf_arr), torch.from_numpy(pf_arr)


class SARLValueNet(nn.Module):
    """Pure SARL Value Network (Chen et al., ICRA 2019) versi compact 128/64 dengan Masked Self-Attention."""

    def __init__(self, robot_dim: int = 4, pair_dim: int = PAIR_DIM, embed_dim: int = 64) -> None:
        super().__init__()
        self.interaction_mlp = nn.Sequential(
            nn.Linear(robot_dim + pair_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
            nn.ReLU(),
        )
        self.attention_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.value_mlp = nn.Sequential(
            nn.Linear(robot_dim + embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self, robot_feat: torch.Tensor, pair_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass dengan masking eksak untuk sentinel dummy (d/4 >= 9.0)."""
        bsz, n_humans, _ = pair_feats.shape
        valid = (pair_feats[..., 4] < 9.0).float()  # (B, N)
        valid_count = valid.sum(dim=1, keepdim=True)  # (B, 1)
        has_any = (valid_count > 0.5).float()  # (B, 1)

        robot_exp = robot_feat.unsqueeze(1).expand(bsz, n_humans, -1)
        pair_in = torch.cat([robot_exp, pair_feats], dim=-1)  # (B, N, 9)
        e_i = self.interaction_mlp(pair_in) * valid.unsqueeze(-1)  # (B, N, 64)

        e_mean = (e_i.sum(dim=1, keepdim=True) / valid_count.clamp(min=1.0).unsqueeze(-1)).expand_as(e_i)
        attn_logits = self.attention_mlp(torch.cat([e_i, e_mean], dim=-1)).squeeze(-1)  # (B, N)
        attn_logits = attn_logits.masked_fill(valid < 0.5, -1e9)
        alpha = torch.softmax(attn_logits, dim=1) * valid  # (B, N), NaN-free

        crowd_vec = torch.sum(alpha.unsqueeze(-1) * e_i, dim=1) * has_any  # (B, 64)
        value = self.value_mlp(torch.cat([robot_feat, crowd_vec], dim=-1)).squeeze(-1)
        return value, alpha


class SARLPlanner:
    """Pure 1-Step Bellman Lookahead Planner (Chen et al., ICRA 2019)."""

<<<<<<< Updated upstream:sarl_agent.py
    def __init__(self, weights_path: str | None = None, gamma: float = 0.97) -> None:
        self.net = SARLValueNet()
        self.gamma = gamma
=======
    def __init__(self, weights_path: str | None = None, gamma: float = 0.97, config: Training | None = None) -> None:
        self.shaped = bool(config and config.shaped)
        self.reward_fn = compute_sarl_reward
        if self.shaped:
            from Shared.sarl_sim import navigation_reward
            self.reward_fn = navigation_reward
        self.net = (PaperValueNet(config.preferred_speed, CHASSIS_RADIUS, HUMAN_RADIUS)
                    if config and config.model == "paper" else SARLValueNet())
        self.gamma = config.discount(CONTROL_DECISION_DT) if config else gamma
>>>>>>> Stashed changes:Shared/sarl_agent.py
        self.last_attention: np.ndarray | None = None
        if weights_path is not None:
            self.net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def select_action(
        self,
        robot_pos: np.ndarray,
        robot_theta: float,
        goal_pos: np.ndarray,
        human_positions: list[np.ndarray],
        human_velocities: list[np.ndarray],
        epsilon: float = 0.0,
        prev_w: float = 0.0,  # dipertahankan hanya untuk kompatibilitas tanda tangan fungsi (tidak dipakai)
    ) -> tuple[float, float]:
        del prev_w  # Pure SARL tidak memakai penalti smoothing tambahan
        dist_curr = float(np.linalg.norm(goal_pos - robot_pos))
        if dist_curr < 0.20:
            return 0.0, 0.0

        if epsilon > 0.0 and random.random() < epsilon:
            return random.choice(CANDIDATE_ACTIONS)

        dt = CONTROL_DECISION_DT
        n_act = len(CANDIDATE_ACTIONS)

        # Prediksi kinematik unicycle murni 1 langkah (vektorisasi 24 aksi sekaligus)
        mid_th = robot_theta + 0.5 * _ACTIONS_W * dt
        nx = float(robot_pos[0]) + _ACTIONS_V * np.cos(mid_th) * dt
        ny = float(robot_pos[1]) + _ACTIONS_V * np.sin(mid_th) * dt
        nth = (robot_theta + _ACTIONS_W * dt + np.pi) % (2.0 * np.pi) - np.pi
        dn = np.hypot(float(goal_pos[0]) - nx, float(goal_pos[1]) - ny)

        # Robot features (24, 4)
        ang_g = np.arctan2(float(goal_pos[1]) - ny, float(goal_pos[0]) - nx)
        alpha_g = (ang_g - nth + np.pi) % (2.0 * np.pi) - np.pi
        rf_batch = np.stack(
            [np.minimum(dn / 6.0, 1.5), np.cos(alpha_g), np.sin(alpha_g), _ACTIONS_V],
            axis=1,
        ).astype(np.float32)

        n_h = len(human_positions)
        if n_h == 0:
            min_clrs = np.full(n_act, 5.0, dtype=np.float64)
            pf_batch = np.broadcast_to(DUMMY_ROW, (n_act, 1, PAIR_DIM)).copy()
        else:
            hp = np.asarray(human_positions, dtype=np.float64)  # (N, 2)
            hv = np.asarray(human_velocities, dtype=np.float64)  # (N, 2)
            # Prediksi kecepatan konstan 1 langkah untuk manusia (murni Chen et al., 2019)
            hn = hp + hv * dt  # (N, 2)

            # Jarak bersih 1 langkah (titik tengah segmen & titik akhir, tanpa buffer tambahan)
            p_mid_x = 0.5 * (float(robot_pos[0]) + nx)
            p_mid_y = 0.5 * (float(robot_pos[1]) + ny)
            h_mid = 0.5 * (hp + hn)
            c_mid = np.hypot(h_mid[None, :, 0] - p_mid_x[:, None], h_mid[None, :, 1] - p_mid_y[:, None]) - R_SUM
            c_end = np.hypot(hn[None, :, 0] - nx[:, None], hn[None, :, 1] - ny[:, None]) - R_SUM
            min_clrs = np.minimum(c_mid.min(axis=1), c_end.min(axis=1))

            # Pair features mentah (24, N, 5)
            cos_t = np.cos(-nth)[:, None]
            sin_t = np.sin(-nth)[:, None]
            r_vx = (_ACTIONS_V * np.cos(nth))[:, None]
            r_vy = (_ACTIONS_V * np.sin(nth))[:, None]

            dp_x = hn[None, :, 0] - nx[:, None]
            dp_y = hn[None, :, 1] - ny[:, None]
            dv_x = hv[None, :, 0] - r_vx
            dv_y = hv[None, :, 1] - r_vy

            px_loc = cos_t * dp_x - sin_t * dp_y
            py_loc = sin_t * dp_x + cos_t * dp_y
            vx_loc = cos_t * dv_x - sin_t * dv_y
            vy_loc = sin_t * dv_x + cos_t * dv_y
            d_loc = np.hypot(px_loc, py_loc)

            pf_batch = np.stack(
                [px_loc / 4.0, py_loc / 4.0, vx_loc / 1.5, vy_loc / 1.5, d_loc / 4.0],
                axis=2,
            ).astype(np.float32)

        values, alphas = self.net(torch.from_numpy(rf_batch), torch.from_numpy(pf_batch))
        vals_np = values.numpy()

        # Persamaan Bellman 1-Step murni: Q(s, a) = R(s, a) + gamma * V(s')
        best_idx = 0
        best_q = -1e9
        for idx in range(n_act):
            r1, done1 = compute_sarl_reward(dist_curr, float(dn[idx]), float(min_clrs[idx]))
            q_val = r1 if done1 else r1 + self.gamma * float(vals_np[idx])
            if q_val > best_q:
                best_q = q_val
                best_idx = idx

        self.last_attention = alphas[best_idx].numpy()
        return CANDIDATE_ACTIONS[best_idx]


# ---------------------------------------------------------------------------
# Simulasi Crowd Ter-vektorisasi (Identik Secara Fisika dengan mujoco_crowd_env.py)
# ---------------------------------------------------------------------------
def _sim_kinematic_crowd_step(
    h_pos: np.ndarray,
    h_vel: np.ndarray,
    h_goals: np.ndarray,
    h_starts: np.ndarray,
    robot_pos: np.ndarray,
    dt: float,
    v_pref: float = 0.85,
) -> None:
    """In-place vectorized Social Force Model + continuous goal-swap (identik dengan MuJoCo)."""
    n = h_pos.shape[0]
    if n == 0:
        return

    to_goal = h_goals - h_pos
    dist_g = np.linalg.norm(to_goal, axis=1)
    reset_mask = dist_g < 0.35
    if np.any(reset_mask):
        old_starts = h_starts[reset_mask].copy()
        h_starts[reset_mask] = h_goals[reset_mask]
        h_goals[reset_mask] = old_starts
        to_goal = h_goals - h_pos
        dist_g = np.maximum(np.linalg.norm(to_goal, axis=1), 1e-4)

    dir_goal = to_goal / dist_g[:, None]
    speed_mult = 0.88 + 0.05 * (np.arange(n) % 4)
    v_des = (v_pref * speed_mult)[:, None] * dir_goal
    f_total = 3.0 * (v_des - h_vel)

    if n > 1:
        diff = h_pos[:, None, :] - h_pos[None, :, :]
        d = np.maximum(np.linalg.norm(diff, axis=2), 1e-4)
        mask = (d < 2.2) & (~np.eye(n, dtype=bool))
        if np.any(mask):
            n_vec = diff / d[:, :, None]
            mag = np.where(mask, 0.9 * np.exp((2.0 * HUMAN_RADIUS - d) / 0.35), 0.0)
            rep = mag[:, :, None] * n_vec
            tang = np.stack([-n_vec[:, :, 1], n_vec[:, :, 0]], axis=2)
            f_total += (rep + 0.45 * mag[:, :, None] * tang).sum(axis=1)

    diff_r = h_pos - robot_pos[None, :]
    d_r = np.maximum(np.linalg.norm(diff_r, axis=1), 1e-4)
    mask_r = d_r < 2.0
    if np.any(mask_r):
        n_r = diff_r / d_r[:, None]
        mag_r = np.where(mask_r, 0.8 * np.exp((R_SUM - d_r) / 0.35), 0.0)
        rep_r = mag_r[:, None] * n_r
        tang_r = np.stack([-n_r[:, 1], n_r[:, 0]], axis=1)
        f_total += rep_r + 0.45 * mag_r[:, None] * tang_r

    vel = h_vel + f_total * dt
    sp = np.linalg.norm(vel, axis=1)
    too_fast = sp > 1.05
    if np.any(too_fast):
        vel[too_fast] *= (1.05 / sp[too_fast])[:, None]
    h_vel[:] = vel
    h_pos[:] = h_pos + vel * dt


# ---------------------------------------------------------------------------
# Demonstrasi Guru Sederhana untuk Stage 1 Imitation Learning (seperti ORCA di Chen 2019)
# ---------------------------------------------------------------------------
def _il_demonstrator(
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
    side: float = 1.0,
) -> tuple[float, float]:
    """Demonstrator Social Force simetris sederhana (side in {-1, +1}) untuk warm-start IL."""
    diff_g = goal_pos - robot_pos
    dist_g = float(np.linalg.norm(diff_g))
    if dist_g < 0.20:
        return 0.0, 0.0

    f_att = 1.8 * diff_g / dist_g
    f_rep = np.zeros(2)
    for hp, hv in zip(human_positions, human_velocities):
        best_hp = hp
        best_d = float(np.linalg.norm(robot_pos - hp))
        for t_p in (0.35, 0.70):
            cand = hp + t_p * hv
            dc = float(np.linalg.norm(robot_pos - cand))
            if dc < best_d:
                best_d = dc
                best_hp = cand
        if best_d <= SENSE_RANGE:
            rep = compute_repulsion(robot_pos, best_hp, CHASSIS_RADIUS, HUMAN_RADIUS, A=6.0, B=0.55)
            n_vec = (robot_pos - best_hp) / max(best_d, 1e-4)
            tangent = side * np.array([-n_vec[1], n_vec[0]])
            f_rep += rep + 0.55 * float(np.linalg.norm(rep)) * tangent

    f_tot = f_att + f_rep
    if np.linalg.norm(f_tot) < 1e-5:
        return 0.0, 1.5 * side
    alpha = wrap_to_pi(math.atan2(float(f_tot[1]), float(f_tot[0])) - robot_theta)
    w = float(np.clip(2.0 * alpha, -1.6, 1.6))
    v = float(np.clip(0.80 * min(1.0, float(np.linalg.norm(f_tot)) / 1.5) * max(0.0, math.cos(alpha)), 0.0, 0.80))
    return v, w


def _generate_training_scenario(
    num_humans: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    robot_start = np.array([-3.0, 0.0], dtype=float)
    goal_pos = np.array([3.0, 0.0], dtype=float)
    if num_humans == 0:
        return robot_start, goal_pos, [], []

    starts, goals = [], []
    for i in range(num_humans):
        if i % 2 == 0:
            y_lane = float(rng.uniform(-1.8, 1.8))
            s = np.array([float(rng.uniform(1.8, 3.5)), y_lane])
            g = np.array([-3.5, y_lane + float(rng.uniform(-0.4, 0.4))])
        else:
            x_lane = float(rng.uniform(-1.8, 2.2))
            direction = 1.0 if (i % 4 == 1) else -1.0
            s = np.array([x_lane, direction * float(rng.uniform(2.0, 3.5))])
            g = np.array([x_lane + float(rng.uniform(-0.4, 0.4)), -direction * 3.5])
        starts.append(s)
        goals.append(g)
    return robot_start, goal_pos, starts, goals


def _step_robot_and_sense(
    r_pos: np.ndarray,
    r_theta: float,
    v_cmd: float,
    w_cmd: float,
    v_act: float,
    w_act: float,
    h_pos: np.ndarray,
    h_vel: np.ndarray,
    h_goals: np.ndarray,
    h_starts: np.ndarray,
    h_est_pos: list[np.ndarray | None],
    h_est_vel: list[np.ndarray],
    use_noise: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float, float, float, list[np.ndarray], list[np.ndarray]]:
    """Menjalankan 1 langkah keputusan dt=0.15 s (3 substep x 0.05 s) dengan lag aktuator & sensing."""
    min_clear = 5.0
    n_h = h_pos.shape[0]
    for _ in range(3):
        v_act += 0.55 * (0.975 * v_cmd - v_act)
        w_act += 0.55 * (0.96 * w_cmd - w_act)
        r_pos = r_pos + np.array([v_act * math.cos(r_theta), v_act * math.sin(r_theta)]) * 0.05
        r_theta = wrap_to_pi(r_theta + w_act * 0.05)
        if n_h > 0:
            _sim_kinematic_crowd_step(h_pos, h_vel, h_goals, h_starts, r_pos, 0.05)
            d_all = np.linalg.norm(h_pos - r_pos[None, :], axis=1) - R_SUM
            c_sub = float(d_all.min())
            if c_sub < min_clear:
                min_clear = c_sub
            if use_noise:
                for i in range(n_h):
                    if d_all[i] + R_SUM <= SENSE_RANGE:
                        z = h_pos[i] + rng.normal(0.0, 0.03, size=2)
                        if h_est_pos[i] is None:
                            h_est_pos[i] = z
                            h_est_vel[i] = np.zeros(2)
                        else:
                            h_est_pos[i], h_est_vel[i] = alpha_beta_update(
                                h_est_pos[i], h_est_vel[i], z, dt=0.05, alpha=0.35, beta=0.05
                            )
                    else:
                        h_est_pos[i] = None

    sensed_pos: list[np.ndarray] = []
    sensed_vel: list[np.ndarray] = []
    if n_h > 0:
        d_now = np.linalg.norm(h_pos - r_pos[None, :], axis=1)
        for i in range(n_h):
            if d_now[i] <= SENSE_RANGE:
                if use_noise and h_est_pos[i] is not None:
                    sensed_pos.append(h_est_pos[i])
                    sensed_vel.append(h_est_vel[i])
                else:
                    sensed_pos.append(h_pos[i].copy())
                    sensed_vel.append(h_vel[i].copy())

    return r_pos, r_theta, v_act, w_act, min_clear, sensed_pos, sensed_vel


def _eval_mujoco_val(planner: SARLPlanner) -> tuple[float, str]:
    """Validasi di MuJoCo nyata pada 10 held-out seeds (100..109) — TIDAK menyentuh seed tes 0..19."""
    from Shared.mujoco_crowd_env import run_episode

    was_training = planner.net.training
    planner.net.eval()
    val_seeds = tuple(range(100, 110))

    r0 = run_episode(num_humans=0, seed=0, sensor_noise=0.0, planner_mode="sarl", sarl_planner=planner)
    sr0 = 1.0 if r0["success"] else 0.0

    r10 = [run_episode(num_humans=10, seed=s, sensor_noise=0.03, planner_mode="sarl", sarl_planner=planner) for s in val_seeds]

    sr10 = sum(1 for r in r10 if r["success"]) / len(r10)
    cr10 = sum(1 for r in r10 if r["collision"]) / len(r10)
    to10 = sum(1 for r in r10 if r["timeout"]) / len(r10)
    dr10 = sum(float(r["discomfort_rate"]) for r in r10) / len(r10)
    t10 = sum(float(r["nav_time"]) for r in r10) / len(r10)

    score = 0.5 * sr0 + 2.0 * sr10 - 2.5 * cr10 - 1.2 * dr10 - 0.01 * t10
<<<<<<< Updated upstream:sarl_agent.py
=======
    if getattr(planner, "shaped", False):
        # Rank by crowded successes first, then penalize collisions and timeouts.
        score = 100*sr10 + .5*sr0 - 2.5*cr10 - 1.2*to10 - dr10 - .01*t10
>>>>>>> Stashed changes:Shared/sarl_agent.py
    msg = (
        f"val={score:+.3f} | 0h:{int(sr0)}/1({r0['nav_time']:.1f}s) | "
        f"10h(10s):SR={sr10*100:.0f}% CR={cr10*100:.0f}% TO={to10*100:.0f}% DR={dr10:.3f} T={t10:.1f}s"
    )
    if was_training:
        planner.net.train()
    return score, msg


def train_sarl(save_path: str = "d:/Robotics/sarl_weights.pt") -> None:
    """Melatih Pure 1-Step SARL (Chen et al., 2019): Stage 1 IL Warm-Start + Stage 2 Deep V-Learning."""
    t0 = time.time()
<<<<<<< Updated upstream:sarl_agent.py
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
=======
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check your NVIDIA driver and CUDA build of PyTorch.")
    if save_path is None:
        output_dir = Path(__file__).resolve().parents[1] / "runs"
        output_dir.mkdir(exist_ok=True)
        save_path = output_dir / time.strftime("sarl_retrained_%Y%m%d_%H%M%S.pt")
    print("Training on", torch.cuda.get_device_name(device) if device.type == "cuda" else device,
          "->", save_path, flush=True)
    cfg = config or Training.current()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
>>>>>>> Stashed changes:Shared/sarl_agent.py

    gamma = 0.97
    planner = SARLPlanner(gamma=gamma)
    target_net = SARLValueNet()
    optimizer = torch.optim.Adam(planner.net.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    rng = np.random.default_rng(2026)
    max_steps = 167  # 167 * 0.15 s = 25.05 s
    densities = [0, 4, 6, 8, 10, 10, 12]

    # --- STAGE 1: Imitation Learning Warm-Start (500 episode) ---
    il_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    il_success = 0
    il_coll = 0
<<<<<<< Updated upstream:sarl_agent.py
    n_il_eps = 500
    for ep in range(n_il_eps):
        n_h = 0 if (ep % 12 == 0) else densities[(ep % (len(densities) - 1)) + 1]
        r_pos, goal_pos, h_starts_l, h_goals_l = _generate_training_scenario(n_h, rng)
        h_starts = np.array(h_starts_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_goals = np.array(h_goals_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_pos = h_starts.copy()
        h_vel = np.zeros_like(h_pos)
        h_est_pos: list[np.ndarray | None] = [None] * n_h
        h_est_vel = [np.zeros(2) for _ in range(n_h)]
=======
    n_il_eps = cfg.il_episodes
    replay = deque(maxlen=cfg.capacity)
    from Shared.sarl_workers import trajectories, WIDTH
>>>>>>> Stashed changes:Shared/sarl_agent.py

        use_noise = (ep % 2 == 1) and (n_h > 0)
        side = 1.0 if rng.random() < 0.5 else -1.0

        r_theta = 0.0
        v_act = w_act = 0.0
        sensed_pos = [h_pos[i].copy() for i in range(n_h) if np.linalg.norm(h_pos[i] - r_pos) <= SENSE_RANGE]
        sensed_vel = [np.zeros(2) for _ in range(len(sensed_pos))]

        traj: list[tuple[np.ndarray, np.ndarray, float]] = []
        for _ in range(max_steps):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)
            v_cmd, w_cmd = _il_demonstrator(r_pos, r_theta, goal_pos, sensed_pos, sensed_vel, side=side)

            r_pos, r_theta, v_act, w_act, min_clear, sensed_pos, sensed_vel = _step_robot_and_sense(
                r_pos, r_theta, v_cmd, w_cmd, v_act, w_act,
                h_pos, h_vel, h_goals, h_starts, h_est_pos, h_est_vel, use_noise, rng,
            )
            dist_curr = float(np.linalg.norm(goal_pos - r_pos))
            rew, done = compute_sarl_reward(dist_prev, dist_curr, min_clear)
            traj.append((rf, pf, rew))
            if done:
                if min_clear < 0.0:
                    il_coll += 1
                elif dist_curr < 0.20:
                    il_success += 1
                break

        g_ret = 0.0
        for rf, pf, rew in reversed(traj):
            g_ret = rew + gamma * g_ret
            il_samples.append((rf, pf, g_ret))
            rf_m, pf_m = _mirror_sample(rf, pf)
            il_samples.append((rf_m, pf_m, g_ret))

    planner.net.train()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=2e-4)
    batch_size = 256
    avg_loss = 0.0
    for _ in range(20):
        random.shuffle(il_samples)
        total_loss = 0.0
        batches = 0
        for i in range(0, len(il_samples), batch_size):
            batch = il_samples[i : i + batch_size]
            rf_b, pf_b = _collate_padded([b[0] for b in batch], [b[1] for b in batch])
            tgt_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            pred, _ = planner.net(rf_b, pf_b)
            loss = loss_fn(pred, tgt_b)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        scheduler.step()
        avg_loss = total_loss / max(batches, 1)

    best_val, val_msg = _eval_mujoco_val(planner)
    best_state = copy.deepcopy(planner.net.state_dict())
    torch.save(best_state, save_path)
    print(
        f"[Stage 1 IL] Sukses={il_success}/{n_il_eps} Coll={il_coll}/{n_il_eps} Samples={len(il_samples)} "
        f"| Loss={avg_loss:.4f} | {val_msg}",
        flush=True,
    )

    # --- STAGE 2: Pure 1-Step Deep V-Learning (1.500 episode, exact Chen et al. 2019 TD) ---
    target_net.load_state_dict(planner.net.state_dict())
    target_net.eval()
    rl_optimizer = torch.optim.Adam(planner.net.parameters(), lr=1e-4)
    replay: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
    max_replay = 60000
    n_rl_eps = 1500
    rl_success = 0
    rl_coll = 0
    win_succ = 0
    win_coll = 0

    for ep in range(n_rl_eps):
        n_h = 0 if (ep % 15 == 0) else densities[(ep % (len(densities) - 1)) + 1]
        r_pos, goal_pos, h_starts_l, h_goals_l = _generate_training_scenario(n_h, rng)
        h_starts = np.array(h_starts_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_goals = np.array(h_goals_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_pos = h_starts.copy()
        h_vel = np.zeros_like(h_pos)
        h_est_pos = [None] * n_h
        h_est_vel = [np.zeros(2) for _ in range(n_h)]
        use_noise = (ep % 2 == 1) and (n_h > 0)

        r_theta = 0.0
        v_act = w_act = 0.0
        sensed_pos = [h_pos[i].copy() for i in range(n_h) if np.linalg.norm(h_pos[i] - r_pos) <= SENSE_RANGE]
        sensed_vel = [np.zeros(2) for _ in range(len(sensed_pos))]

        eps = max(0.02, 0.25 * (1.0 - ep / (0.8 * n_rl_eps)))
        planner.net.eval()

        for _ in range(max_steps):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)
            v_cmd, w_cmd = planner.select_action(
                r_pos, r_theta, goal_pos, sensed_pos, sensed_vel, epsilon=eps
            )

            r_pos, r_theta, v_act, w_act, min_clear, sensed_pos, sensed_vel = _step_robot_and_sense(
                r_pos, r_theta, v_cmd, w_cmd, v_act, w_act,
                h_pos, h_vel, h_goals, h_starts, h_est_pos, h_est_vel, use_noise, rng,
            )
            dist_curr = float(np.linalg.norm(goal_pos - r_pos))
            rew, done = compute_sarl_reward(dist_prev, dist_curr, min_clear)
            next_rf, next_pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)

            # Simpan transisi 1-step TD + cermin kiri-kanan
            replay.append((rf, pf, rew, next_rf, next_pf, done))
            rf_m, pf_m = _mirror_sample(rf, pf)
            nrf_m, npf_m = _mirror_sample(next_rf, next_pf)
            replay.append((rf_m, pf_m, rew, nrf_m, npf_m, done))

            if done:
                if min_clear < 0.0:
                    rl_coll += 1
                    win_coll += 1
                elif dist_curr < 0.20:
                    rl_success += 1
                    win_succ += 1
                break

        if len(replay) > max_replay:
            del replay[: len(replay) - max_replay]

        if len(replay) >= 2000:
            planner.net.train()
            for _ in range(6):
                batch = random.sample(replay, 128)
                rf_b, pf_b = _collate_padded([x[0] for x in batch], [x[1] for x in batch])
                rew_b = torch.tensor([x[2] for x in batch], dtype=torch.float32)
                nrf_b, npf_b = _collate_padded([x[3] for x in batch], [x[4] for x in batch])
                done_b = torch.tensor([x[5] for x in batch], dtype=torch.float32)

                with torch.no_grad():
                    next_v, _ = target_net(nrf_b, npf_b)
                    tgt = rew_b + (1.0 - done_b) * gamma * next_v
                pred, _ = planner.net(rf_b, pf_b)
                loss = loss_fn(pred, tgt)
                rl_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 0.5)
                rl_optimizer.step()

        if (ep + 1) % 20 == 0:
            target_net.load_state_dict(planner.net.state_dict())

        if (ep + 1) % 150 == 0:
            val_score, val_msg = _eval_mujoco_val(planner)
            marker = ""
            if val_score > best_val:
                best_val = val_score
                best_state = copy.deepcopy(planner.net.state_dict())
                torch.save(best_state, save_path)
                marker = " [BEST SAVED]"
            print(
                f"[Stage 2 ep={ep+1:4d}/{n_rl_eps}] train150:SR={win_succ/1.5:4.1f}% CR={win_coll/1.5:4.1f}% "
                f"| {val_msg}{marker}",
                flush=True,
            )
            win_succ = 0
            win_coll = 0

    planner.net.load_state_dict(best_state)
    torch.save(best_state, save_path)
    print(
        f"[SELESAI] Pure 1-Step SARL RL Sukses={rl_success}/{n_rl_eps} Coll={rl_coll}/{n_rl_eps} "
        f"| Best val={best_val:+.3f} | Waktu={time.time() - t0:.1f}s -> {save_path}",
        flush=True,
    )


if __name__ == "__main__":
    train_sarl()
