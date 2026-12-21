"""Hari 5: Arsitektur PyTorch SARL (Masked Self-Attention + Value Net + 2-Step Lookahead).

Perbaikan utama terhadap versi awal:
1. Masked Self-Attention sehingga N=0 (tidak ada manusia terdeteksi) menghasilkan crowd_vec = 0
   secara eksak (menghilangkan bug dummy OOD yang membuat robot berputar di tempat).
2. Fitur Closest Point of Approach (CPA) clearance yang simetris terhadap cermin kiri-kanan.
3. Aksi diskrit simetris 24 aksi termasuk berhenti (0.0, 0.0), dt selaras (0.15 s),
   gamma konsisten (0.97), dan 2-step Bellman lookahead dengan lag aktuator MuJoCo.
4. Training realistis: sense_range=4.0 m, Alpha-Beta filter + noise, lag aktuator,
   dua guru simetris (Predictive Rollout + Predictive SFM bolak-balik arah), augmentasi cermin,
   Stage 2 5-step TD Deep V-Learning, dan validasi MuJoCo pada held-out seeds (100..102).
"""

from __future__ import annotations

import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn

from Day2_controllergoal import wrap_to_pi
from Day3_Estimation import alpha_beta_update
from Day3_ModellingCrowd import compute_repulsion
from Day5_Sarl_Reward import compute_sarl_reward
from robot_kinematics import CHASSIS_RADIUS

HUMAN_RADIUS = 0.30
R_SUM = CHASSIS_RADIUS + HUMAN_RADIUS  # 0.45 m
COMFORT_DIST = 0.25
SENSE_RANGE = 4.0
CONTROL_DECISION_DT = 0.15  # Selaras dengan tick % 3 pada loop 20 Hz di mujoco_crowd_env.py
DUMMY_ROW = np.array([0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0], dtype=np.float32)

# 24 kandidat aksi diskrit simetris (v, omega), termasuk berhenti (0.0, 0.0)
CANDIDATE_ACTIONS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, -1.5),
    (0.0, 1.5),
    *[(v, w) for v in (0.30, 0.55, 0.80) for w in (-1.6, -1.0, -0.5, 0.0, 0.5, 1.0, 1.6)],
]
_BASE_ACTIONS_NP = np.array(CANDIDATE_ACTIONS, dtype=np.float32)


def build_sarl_features(
    robot_pos: np.ndarray,
    robot_theta: float,
    robot_v: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Mengubah state dunia menjadi fitur robot-centric untuk SARL.

    Returns:
        robot_feat: (4,) -> [dist_goal/6, cos(alpha), sin(alpha), robot_v]
        pair_feats: (N, 7) -> [px/4, py/4, vx/1.5, vy/1.5, d/4, c_cpa/2, closing/1.5]
            Saat N=0, dikembalikan sentinel dummy dengan kolom d/4 = 10.0 (>= 9.0)
            yang dimask menjadi crowd_vec = 0 di dalam SARLValueNet.forward().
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
        closing = max(0.0, -(dp_x * dv_x + dp_y * dv_y) / (d + 0.1))

        # Prediksi jarak bersih minimum saat Closest Point of Approach (CPA) hingga 1.5 s
        dv2 = dv_x * dv_x + dv_y * dv_y + 1e-4
        t_cpa = min(1.5, max(0.0, -(dp_x * dv_x + dp_y * dv_y) / dv2))
        c_cpa = math.hypot(dp_x + t_cpa * dv_x, dp_y + t_cpa * dv_y) - R_SUM
        c_cpa_norm = float(np.clip(c_cpa / 2.0, -0.5, 2.0))

        rows.append(
            [
                px_loc / 4.0,
                py_loc / 4.0,
                vx_loc / 1.5,
                vy_loc / 1.5,
                d / 4.0,
                c_cpa_norm,
                closing / 1.5,
            ]
        )
    return robot_feat, np.array(rows, dtype=np.float32)


def _mirror_sample(rf: np.ndarray, pf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Augmentasi cermin kiri-kanan (y -> -y) agar policy 100% simetris."""
    rf_m = rf.copy()
    rf_m[2] = -rf_m[2]  # sin(-alpha) = -sin(alpha)
    pf_m = pf.copy()
    pf_m[:, 1] = -pf_m[:, 1]  # py_loc
    pf_m[:, 3] = -pf_m[:, 3]  # vy_loc
    return rf_m, pf_m


def _collate_padded(batch_rf: list[np.ndarray], batch_pf: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Padding pair_feats dengan panjang bervariasi menggunakan DUMMY_ROW agar batch efisien."""
    bsz = len(batch_rf)
    max_n = max(pf.shape[0] for pf in batch_pf)
    rf_arr = np.stack(batch_rf).astype(np.float32, copy=False)
    pf_arr = np.broadcast_to(DUMMY_ROW, (bsz, max_n, 7)).copy()
    for i, pf in enumerate(batch_pf):
        n_i = pf.shape[0]
        pf_arr[i, :n_i, :] = pf
    return torch.from_numpy(rf_arr), torch.from_numpy(pf_arr)


class SARLValueNet(nn.Module):
    """Socially Attentive Reinforcement Learning (Value Network + Masked Self-Attention)."""

    def __init__(self, robot_dim: int = 4, pair_dim: int = 7, embed_dim: int = 64) -> None:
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
        """Forward pass dengan masking eksak untuk sentinel dummy (d/4 >= 9.0).

        Args:
            robot_feat: (B, 4)
            pair_feats: (B, N, 7)
        Returns:
            value: (B,)
            attn_weights: (B, N)
        """
        bsz, n_humans, _ = pair_feats.shape
        valid = (pair_feats[..., 4] < 9.0).float()  # (B, N)
        valid_count = valid.sum(dim=1, keepdim=True)  # (B, 1)
        has_any = (valid_count > 0.5).float()  # (B, 1)

        robot_exp = robot_feat.unsqueeze(1).expand(bsz, n_humans, -1)
        pair_in = torch.cat([robot_exp, pair_feats], dim=-1)  # (B, N, 11)
        e_i = self.interaction_mlp(pair_in) * valid.unsqueeze(-1)  # (B, N, 64)

        e_mean = (e_i.sum(dim=1, keepdim=True) / valid_count.clamp(min=1.0).unsqueeze(-1)).expand_as(e_i)
        attn_logits = self.attention_mlp(torch.cat([e_i, e_mean], dim=-1)).squeeze(-1)  # (B, N)
        attn_logits = attn_logits.masked_fill(valid < 0.5, -1e9)
        alpha = torch.softmax(attn_logits, dim=1) * valid  # (B, N), NaN-free

        crowd_vec = torch.sum(alpha.unsqueeze(-1) * e_i, dim=1) * has_any  # (B, 64)
        value = self.value_mlp(torch.cat([robot_feat, crowd_vec], dim=-1)).squeeze(-1)
        return value, alpha


def _min_segment_clearance(
    p_start: np.ndarray,
    p_end: np.ndarray,
    h_starts: list[np.ndarray],
    h_ends: list[np.ndarray],
) -> float:
    """Jarak bersih minimum sepanjang segmen gerak (titik tengah f=0.5 dan titik akhir f=1.0)."""
    if len(h_starts) == 0:
        return 5.0
    p_mid = 0.5 * (p_start + p_end)
    min_c = 5.0
    for hs, he in zip(h_starts, h_ends):
        h_mid = 0.5 * (hs + he)
        c_mid = math.hypot(float(h_mid[0] - p_mid[0]), float(h_mid[1] - p_mid[1])) - R_SUM
        c_end = math.hypot(float(he[0] - p_end[0]), float(he[1] - p_end[1])) - R_SUM
        if c_mid < min_c:
            min_c = c_mid
        if c_end < min_c:
            min_c = c_end
    return min_c


class SARLPlanner:
    """Planner 6-step Bellman lookahead (0.90 s) berbasis SARLValueNet."""

    def __init__(self, weights_path: str | None = None, gamma: float = 0.97) -> None:
        self.net = SARLValueNet()
        self.gamma = gamma
        self.last_attention: np.ndarray | None = None
        if weights_path is not None:
            self.net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.net.eval()

    def predict_next_state(
        self,
        robot_pos: np.ndarray,
        robot_theta: float,
        v: float,
        w: float,
        human_positions: list[np.ndarray],
        human_velocities: list[np.ndarray],
        lookahead_dt: float = CONTROL_DECISION_DT,
    ) -> tuple[np.ndarray, float, list[np.ndarray]]:
        """Model kinematik 1-langkah (memperhitungkan lag steady-state MuJoCo ~0.95x)."""
        v_eff = 0.95 * v
        w_eff = 0.94 * w
        mid_theta = robot_theta + 0.5 * w_eff * lookahead_dt
        next_pos = robot_pos + np.array([v_eff * math.cos(mid_theta), v_eff * math.sin(mid_theta)]) * lookahead_dt
        next_theta = wrap_to_pi(robot_theta + w_eff * lookahead_dt)
        next_humans = [hp + hv * lookahead_dt for hp, hv in zip(human_positions, human_velocities)]
        return next_pos, next_theta, next_humans

    @torch.no_grad()
    def select_action(
        self,
        robot_pos: np.ndarray,
        robot_theta: float,
        goal_pos: np.ndarray,
        human_positions: list[np.ndarray],
        human_velocities: list[np.ndarray],
        epsilon: float = 0.0,
        prev_w: float = 0.0,
    ) -> tuple[float, float]:
        dist_curr = float(np.linalg.norm(goal_pos - robot_pos))
        if dist_curr < 0.20:
            return 0.0, 0.0

        if epsilon > 0.0 and random.random() < epsilon:
            return random.choice(CANDIDATE_ACTIONS)

        robot_batch = []
        pair_batch = []
        roll_info: list[tuple[float, float, bool]] = []
        n_steps = 6

        for v, w in CANDIDATE_ACTIONS:
            p, th, hs = robot_pos, robot_theta, human_positions
            d_prev = dist_curr
            acc_r = 0.0
            disc = 1.0
            ended = False
            for k in range(n_steps):
                wk = w if k < max(1, n_steps - 1) else 0.5 * w
                pn, thn, hn = self.predict_next_state(
                    p, th, v, wk, hs, human_velocities, lookahead_dt=CONTROL_DECISION_DT
                )
                dn = float(np.linalg.norm(goal_pos - pn))
                clr = _min_segment_clearance(p, pn, hs, hn)
                if len(hs) > 0:
                    hn_slow = [hp + 0.45 * hv * CONTROL_DECISION_DT for hp, hv in zip(hs, human_velocities)]
                    clr = min(
                        clr,
                        _min_segment_clearance(p, pn, hs, hn_slow),
                        _min_segment_clearance(p, pn, hs, hs),
                    ) - 0.08
                rk, dk = compute_sarl_reward(d_prev, dn, clr)
                acc_r += disc * rk
                disc *= self.gamma
                p, th, hs, d_prev = pn, thn, hn, dn
                if dk:
                    ended = True
                    break

            rf, pf = build_sarl_features(p, th, v, goal_pos, hs, human_velocities)
            robot_batch.append(rf)
            pair_batch.append(pf)
            roll_info.append((acc_r, disc, ended))

        r_tensor = torch.from_numpy(np.stack(robot_batch))
        p_tensor = torch.from_numpy(np.stack(pair_batch))
        values, alphas = self.net(r_tensor, p_tensor)

        scores = []
        for idx, (_, w_cand) in enumerate(CANDIDATE_ACTIONS):
            acc_r, disc, ended = roll_info[idx]
            q_val = acc_r if ended else acc_r + disc * float(values[idx].item())
            smooth_pen = 0.016 * abs(w_cand - prev_w)
            scores.append(q_val - smooth_pen)

        best_idx = int(np.argmax(scores))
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
    """In-place vectorized Social Force Model + tangential sidestepping (identik dengan MuJoCo)."""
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

    # Inter-human avoidance
    if n > 1:
        diff = h_pos[:, None, :] - h_pos[None, :, :]  # (N, N, 2)
        d = np.maximum(np.linalg.norm(diff, axis=2), 1e-4)  # (N, N)
        mask = (d < 2.2) & (~np.eye(n, dtype=bool))
        if np.any(mask):
            n_vec = diff / d[:, :, None]
            mag = np.where(mask, 0.9 * np.exp((2.0 * HUMAN_RADIUS - d) / 0.35), 0.0)
            rep = mag[:, :, None] * n_vec
            tang = np.stack([-n_vec[:, :, 1], n_vec[:, :, 0]], axis=2)
            f_total += (rep + 0.45 * mag[:, :, None] * tang).sum(axis=1)

    # Human-robot avoidance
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
# Dua Guru Simetris untuk Stage 1 Imitation Learning
# ---------------------------------------------------------------------------
def _hybrid_rollout_teacher(
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
    prev_w: float = 0.0,
) -> tuple[float, float]:
    """Guru prediktif non-holonomic 2-durasi (0.45 s & 1.05 s) dengan horizon 1.50 s."""
    dist_now = float(np.linalg.norm(goal_pos - robot_pos))
    if dist_now < 0.20:
        return 0.0, 0.0

    n_a = len(_BASE_ACTIONS_NP)
    v0 = np.concatenate([_BASE_ACTIONS_NP[:, 0], _BASE_ACTIONS_NP[:, 0]])
    w0 = np.concatenate([_BASE_ACTIONS_NP[:, 1], _BASE_ACTIONS_NP[:, 1]])
    turn_steps = np.concatenate([np.full(n_a, 3), np.full(n_a, 7)])
    m = 2 * n_a
    dt = 0.15
    horizon = 10

    px = np.full(m, robot_pos[0], dtype=np.float32)
    py = np.full(m, robot_pos[1], dtype=np.float32)
    th = np.full(m, robot_theta, dtype=np.float32)
    traj_x = np.empty((m, horizon), dtype=np.float32)
    traj_y = np.empty((m, horizon), dtype=np.float32)
    v_seg2 = np.where((v0 == 0.0) & (np.abs(w0) > 0.1), 0.50, v0)
    for k in range(horizon):
        in_turn = k < turn_steps
        vk = np.where(in_turn, 0.95 * v0, 0.95 * v_seg2)
        wk = np.where(in_turn, 0.94 * w0, 0.0)
        mid = th + 0.5 * wk * dt
        px = px + vk * np.cos(mid) * dt
        py = py + vk * np.sin(mid) * dt
        th = (th + wk * dt + np.pi) % (2.0 * np.pi) - np.pi
        traj_x[:, k] = px
        traj_y[:, k] = py

    dists = np.hypot(goal_pos[0] - traj_x, goal_pos[1] - traj_y)
    min_d = dists.min(axis=1)
    if dist_now < 0.9:
        score = 3.0 * (dist_now - min_d) + 0.8 * (dist_now - dists[:, 0])
    else:
        score = 1.3 * (dist_now - dists[:, -1]) + 0.7 * (dist_now - min_d)
    ang_g = np.arctan2(goal_pos[1] - py, goal_pos[0] - px)
    head_err = np.abs((ang_g - th + np.pi) % (2.0 * np.pi) - np.pi)
    score -= 0.14 * head_err + 0.03 * np.abs(w0 - prev_w)
    max_abs_y = np.abs(traj_y).max(axis=1)
    score -= np.where(max_abs_y > 2.6, 0.6 * (max_abs_y - 2.6), 0.0)

    if len(human_positions) > 0:
        hp = np.asarray(human_positions, dtype=np.float32)
        hv = np.asarray(human_velocities, dtype=np.float32)
        ts = np.arange(1, horizon + 1, dtype=np.float32) * dt
        t_w = 1.0 / (ts + 0.20)
        r_safe = 0.22 + 0.14 * ts
        r_comf = 0.55 + 0.10 * ts

        for v_sc, sc_w in ((1.0, 1.0), (0.35, 0.75), (1.35, 0.45)):
            h_fut = hp[None, :, :] + v_sc * hv[None, :, :] * ts[:, None, None]
            clr = np.hypot(
                traj_x[:, :, None] - h_fut[None, :, :, 0],
                traj_y[:, :, None] - h_fut[None, :, :, 1],
            ) - R_SUM
            ms = r_safe[None, :, None]
            mc = r_comf[None, :, None]
            coll_mat = np.where(clr < ms, (60.0 + 80.0 * (ms - clr)) * t_w[None, :, None], 0.0)
            imm_min = clr[:, :3, :].min(axis=(1, 2))
            imm_pen = np.where(imm_min < 0.28, 160.0 * (0.28 - imm_min), 0.0)
            exp_bar = np.exp(-np.clip(clr, -0.3, 2.5) / 0.30) * t_w[None, :, None]
            comf_mat = np.where(clr < mc, 3.0 * (mc - np.maximum(clr, 0.0)) * t_w[None, :, None], 0.0)
            score -= sc_w * (
                coll_mat.max(axis=(1, 2))
                + 0.35 * coll_mat.sum(axis=(1, 2))
                + imm_pen
                + 0.35 * comf_mat.sum(axis=(1, 2))
                + 1.4 * exp_bar.sum(axis=(1, 2)) / horizon
            )

    best = int(np.argmax(score)) % n_a
    return float(_BASE_ACTIONS_NP[best, 0]), float(_BASE_ACTIONS_NP[best, 1])


def _teacher_policy(
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
    side: float = 1.0,
) -> tuple[float, float]:
    """Guru Predictive Social Force dengan arah sidestep acak (side in {-1, +1})."""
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
            rep = compute_repulsion(robot_pos, best_hp, CHASSIS_RADIUS, HUMAN_RADIUS, A=6.5, B=0.55)
            n_vec = (robot_pos - best_hp) / max(best_d, 1e-4)
            tangent = side * np.array([-n_vec[1], n_vec[0]])
            f_rep += rep + 0.60 * float(np.linalg.norm(rep)) * tangent

    f_tot = f_att + f_rep
    if np.linalg.norm(f_tot) < 1e-5:
        return 0.0, 1.5 * side
    alpha = wrap_to_pi(math.atan2(float(f_tot[1]), float(f_tot[0])) - robot_theta)
    w = float(np.clip(2.2 * alpha, -1.6, 1.6))
    v = float(np.clip(0.80 * min(1.0, float(np.linalg.norm(f_tot)) / 1.5) * max(0.0, math.cos(alpha)), 0.0, 0.80))
    return v, w


def _generate_training_scenario(
    num_humans: int, rng: np.random.Generator, special: str | None = None
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    robot_start = np.array([-3.0, 0.0], dtype=float)
    goal_pos = np.array([3.0, 0.0], dtype=float)
    if num_humans == 0:
        return robot_start, goal_pos, [], []

    if special == "gate":
        # Gerbang simetris statis/lambat agar robot belajar memecah simetri
        y_gap = float(rng.uniform(0.38, 0.55))
        x_g = float(rng.uniform(-0.5, 0.5))
        starts = [np.array([x_g, +y_gap]), np.array([x_g, -y_gap])]
        goals = [np.array([x_g, +y_gap]), np.array([x_g, -y_gap])]
        return robot_start, goal_pos, starts, goals

    if special == "crossing":
        # Pejalan kaki memotong tegak lurus jalur robot
        direction = 1.0 if rng.random() < 0.5 else -1.0
        x_c = float(rng.uniform(-0.5, 0.8))
        y_c = float(rng.uniform(2.2, 3.2))
        starts = [np.array([x_c, direction * y_c])]
        goals = [np.array([x_c, -direction * 3.5])]
        for i in range(num_humans - 1):
            y_lane = float(rng.uniform(-1.8, 1.8))
            s = np.array([float(rng.uniform(1.6, 3.5)), y_lane])
            g = np.array([-3.5, y_lane + float(rng.uniform(-0.4, 0.4))])
            starts.append(s)
            goals.append(g)
        return robot_start, goal_pos, starts, goals

    starts, goals = [], []
    for i in range(num_humans):
        if i % 2 == 0:
            y_lane = float(rng.uniform(-1.8, 1.8))
            s = np.array([float(rng.uniform(1.5, 3.5)), y_lane])
            g = np.array([-3.5, y_lane + float(rng.uniform(-0.4, 0.4))])
        else:
            x_lane = float(rng.uniform(-1.8, 2.2))
            direction = 1.0 if (i % 4 == 1) else -1.0
            s = np.array([x_lane, direction * float(rng.uniform(1.8, 3.5))])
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
    from mujoco_crowd_env import run_episode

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
    msg = (
        f"val={score:+.3f} | 0h:{int(sr0)}/1({r0['nav_time']:.1f}s) | "
        f"10h(10s):SR={sr10*100:.0f}% CR={cr10*100:.0f}% TO={to10*100:.0f}% DR={dr10:.3f} T={t10:.1f}s"
    )
    if was_training:
        planner.net.train()
    return score, msg


def train_sarl(save_path: str = "d:/Robotics/sarl_weights.pt") -> None:
    """Melatih SARL: Stage 1 Symmetric IL + Stage 2 IL-Anchored 5-Step TD Deep V-Learning."""
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    gamma = 0.97
    planner = SARLPlanner(gamma=gamma)
    target_net = SARLValueNet()
    optimizer = torch.optim.Adam(planner.net.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    rng = np.random.default_rng(2026)
    max_steps = 167  # 167 * 0.15 s = 25.05 s
    il_densities = [0, 4, 6, 8, 10, 10, 12]

    # --- STAGE 1: Symmetric Imitation Learning Warm-Start (400 episode) ---
    il_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    il_success = 0
    il_coll = 0
    for ep in range(400):
        roll = rng.random()
        special: str | None = None
        if roll < 0.08:
            n_h = 0
        elif roll < 0.13:
            n_h = 2
            special = "gate"
        elif roll < 0.18:
            n_h = int(rng.choice([1, 3, 5]))
            special = "crossing"
        else:
            n_h = il_densities[(ep % (len(il_densities) - 1)) + 1]

        r_pos, goal_pos, h_starts_l, h_goals_l = _generate_training_scenario(n_h, rng, special=special)
        h_starts = np.array(h_starts_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_goals = np.array(h_goals_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_pos = h_starts.copy()
        h_vel = np.zeros_like(h_pos)
        h_est_pos: list[np.ndarray | None] = [None] * n_h
        h_est_vel = [np.zeros(2) for _ in range(n_h)]

        use_noise = (ep % 2 == 1) and (n_h > 0)
        use_sfm_teacher = (ep % 2 == 0)
        side = 1.0 if rng.random() < 0.5 else -1.0

        r_theta = 0.0
        v_act = w_act = prev_w = 0.0
        sensed_pos = [h_pos[i].copy() for i in range(n_h) if np.linalg.norm(h_pos[i] - r_pos) <= SENSE_RANGE]
        sensed_vel = [np.zeros(2) for _ in range(len(sensed_pos))]

        traj: list[tuple[np.ndarray, np.ndarray, float]] = []
        ep_succ = False
        for _ in range(max_steps):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)

            if n_h == 0 or not use_sfm_teacher:
                v_cmd, w_cmd = _hybrid_rollout_teacher(r_pos, r_theta, goal_pos, sensed_pos, sensed_vel, prev_w=prev_w)
            else:
                v_cmd, w_cmd = _teacher_policy(r_pos, r_theta, goal_pos, sensed_pos, sensed_vel, side=side)
            prev_w = w_cmd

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
                    ep_succ = True
                    il_success += 1
                break

        if ep_succ or (ep % 4 == 0):
            g_ret = 0.0
            for rf, pf, rew in reversed(traj):
                g_ret = rew + gamma * g_ret
                il_samples.append((rf, pf, g_ret))
                rf_m, pf_m = _mirror_sample(rf, pf)
                il_samples.append((rf_m, pf_m, g_ret))

    # Latih Stage 1 IL dengan batch padded + cosine LR decay
    planner.net.train()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=2e-4)
    batch_size = 256
    avg_loss = 0.0
    for epoch in range(20):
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
        f"[Stage 1 IL] Sukses={il_success}/400 Coll={il_coll}/400 Samples={len(il_samples)} "
        f"| Loss={avg_loss:.4f} | {val_msg}",
        flush=True,
    )

    # Anchor permanen dari IL agar Stage 2 RL tidak mengalami catastrophic forgetting
    il_anchor = random.sample(il_samples, min(15000, len(il_samples)))

    # --- STAGE 2: IL-Anchored 5-Step TD Deep V-Learning (175 episode) ---
    target_net.load_state_dict(planner.net.state_dict())
    target_net.eval()
    rl_optimizer = torch.optim.Adam(planner.net.parameters(), lr=6e-5)
    replay: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool, int]] = []
    max_replay = 30000
    n_step = 5
    rl_densities = [0, 6, 8, 10, 10, 12]
    rl_success = 0
    rl_coll = 0

    for ep in range(175):
        roll = rng.random()
        special = None
        if roll < 0.08:
            n_h = 0
        elif roll < 0.13:
            n_h = 2
            special = "gate"
        elif roll < 0.18:
            n_h = int(rng.choice([1, 3, 5]))
            special = "crossing"
        else:
            n_h = rl_densities[(ep % (len(rl_densities) - 1)) + 1]

        r_pos, goal_pos, h_starts_l, h_goals_l = _generate_training_scenario(n_h, rng, special=special)
        h_starts = np.array(h_starts_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_goals = np.array(h_goals_l, dtype=np.float64) if n_h > 0 else np.zeros((0, 2))
        h_pos = h_starts.copy()
        h_vel = np.zeros_like(h_pos)
        h_est_pos = [None] * n_h
        h_est_vel = [np.zeros(2) for _ in range(n_h)]
        use_noise = (ep % 2 == 1) and (n_h > 0)

        r_theta = 0.0
        v_act = w_act = prev_w = 0.0
        sensed_pos = [h_pos[i].copy() for i in range(n_h) if np.linalg.norm(h_pos[i] - r_pos) <= SENSE_RANGE]
        sensed_vel = [np.zeros(2) for _ in range(len(sensed_pos))]

        eps = max(0.02, 0.08 * (1.0 - ep / 120.0))
        ep_buf: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
        planner.net.eval()

        for _ in range(max_steps):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)
            v_cmd, w_cmd = planner.select_action(
                r_pos, r_theta, goal_pos, sensed_pos, sensed_vel, epsilon=eps, prev_w=prev_w
            )
            prev_w = w_cmd

            r_pos, r_theta, v_act, w_act, min_clear, sensed_pos, sensed_vel = _step_robot_and_sense(
                r_pos, r_theta, v_cmd, w_cmd, v_act, w_act,
                h_pos, h_vel, h_goals, h_starts, h_est_pos, h_est_vel, use_noise, rng,
            )
            dist_curr = float(np.linalg.norm(goal_pos - r_pos))
            rew, done = compute_sarl_reward(dist_prev, dist_curr, min_clear)
            next_rf, next_pf = build_sarl_features(r_pos, r_theta, v_act, goal_pos, sensed_pos, sensed_vel)
            ep_buf.append((rf, pf, rew, next_rf, next_pf, done))
            if done:
                if min_clear < 0.0:
                    rl_coll += 1
                elif dist_curr < 0.20:
                    rl_success += 1
                break

        # 5-step TD return + augmentasi cermin
        ep_len = len(ep_buf)
        for t in range(ep_len):
            g_acc = 0.0
            disc = 1.0
            end_idx = t
            done_end = False
            steps_used = 0
            for k in range(n_step):
                idx = t + k
                if idx >= ep_len:
                    break
                g_acc += disc * ep_buf[idx][2]
                disc *= gamma
                end_idx = idx
                steps_used += 1
                if ep_buf[idx][5]:
                    done_end = True
                    break
            rf0, pf0 = ep_buf[t][0], ep_buf[t][1]
            nrf, npf = ep_buf[end_idx][3], ep_buf[end_idx][4]
            replay.append((rf0, pf0, g_acc, nrf, npf, done_end, steps_used))
            rf0_m, pf0_m = _mirror_sample(rf0, pf0)
            nrf_m, npf_m = _mirror_sample(nrf, npf)
            replay.append((rf0_m, pf0_m, g_acc, nrf_m, npf_m, done_end, steps_used))

        if len(replay) > max_replay:
            del replay[: len(replay) - max_replay]

        if len(replay) >= 1000:
            planner.net.train()
            for _ in range(8):
                # 96 RL 5-step TD samples + 32 IL anchor samples
                batch = random.sample(replay, 96)
                rf_b, pf_b = _collate_padded([x[0] for x in batch], [x[1] for x in batch])
                ret_b = torch.tensor([x[2] for x in batch], dtype=torch.float32)
                nrf_b, npf_b = _collate_padded([x[3] for x in batch], [x[4] for x in batch])
                done_b = torch.tensor([x[5] for x in batch], dtype=torch.float32)
                steps_b = torch.tensor([x[6] for x in batch], dtype=torch.float32)

                with torch.no_grad():
                    next_v, _ = target_net(nrf_b, npf_b)
                    tgt_rl = ret_b + (1.0 - done_b) * (gamma ** steps_b) * next_v
                pred_rl, _ = planner.net(rf_b, pf_b)
                loss_rl = loss_fn(pred_rl, tgt_rl)

                il_b = random.sample(il_anchor, 32)
                il_rf, il_pf = _collate_padded([b[0] for b in il_b], [b[1] for b in il_b])
                il_tgt = torch.tensor([b[2] for b in il_b], dtype=torch.float32)
                pred_il, _ = planner.net(il_rf, il_pf)
                loss_il = loss_fn(pred_il, il_tgt)

                loss = 0.75 * loss_rl + 0.25 * loss_il
                rl_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 0.5)
                rl_optimizer.step()

        if (ep + 1) % 10 == 0:
            target_net.load_state_dict(planner.net.state_dict())

        if (ep + 1) % 25 == 0:
            val_score, val_msg = _eval_mujoco_val(planner)
            marker = ""
            if val_score > best_val:
                best_val = val_score
                best_state = copy.deepcopy(planner.net.state_dict())
                torch.save(best_state, save_path)
                marker = " [BEST SAVED]"
            print(f"[Stage 2 ep={ep+1:3d}/175] {val_msg}{marker}", flush=True)

    # Simpan checkpoint terbaik (held-out MuJoCo val)
    planner.net.load_state_dict(best_state)
    torch.save(best_state, save_path)
    print(
        f"[SELESAI] Stage 2 RL Sukses={rl_success}/175 Coll={rl_coll}/175 "
        f"| Best val={best_val:+.3f} | Waktu={time.time() - t0:.1f}s -> {save_path}",
        flush=True,
    )


if __name__ == "__main__":
    train_sarl()
