"""Hari 5: Arsitektur PyTorch SARL (Pairwise MLP + Softmax Attention + Value Net) & Trainer."""

import math
import random
import time
import numpy as np
import torch
import torch.nn as nn

from Day2_controllergoal import wrap_to_pi
from Day3_ModellingCrowd import compute_repulsion
from Day5_Sarl_Reward import compute_sarl_reward
from robot_kinematics import CHASSIS_RADIUS

HUMAN_RADIUS = 0.30
COMFORT_DIST = 0.25

# 17 kandidat aksi diskrit (v, omega) sesuai batas robot 2-wheel
CANDIDATE_ACTIONS: list[tuple[float, float]] = [
    (0.0, -1.5),
    (0.0, 1.5),
    *[(v, w) for v in (0.35, 0.65, 0.80) for w in (-1.6, -0.8, 0.0, 0.8, 1.6)],
]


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
        pair_feats: (N, 7) -> fitur relatif tiap manusia di frame lokal robot
    """
    diff_g = goal_pos - robot_pos
    dist_g = float(np.linalg.norm(diff_g))
    alpha = wrap_to_pi(math.atan2(diff_g[1], diff_g[0]) - robot_theta)
    robot_feat = np.array(
        [min(dist_g / 6.0, 1.5), math.cos(alpha), math.sin(alpha), robot_v],
        dtype=np.float32,
    )

    cos_t = math.cos(-robot_theta)
    sin_t = math.sin(-robot_theta)
    r_vx = robot_v * math.cos(robot_theta)
    r_vy = robot_v * math.sin(robot_theta)

    if len(human_positions) == 0:
        # Dummy agen jauh jika tidak ada manusia terdeteksi
        dummy = np.array([[8.0, 0.0, 0.0, 0.0, 8.0, CHASSIS_RADIUS + HUMAN_RADIUS, 0.0]], dtype=np.float32)
        return robot_feat, dummy

    rows = []
    for h_pos, h_vel in zip(human_positions, human_velocities):
        dp = h_pos - robot_pos
        dv = h_vel - np.array([r_vx, r_vy])
        px_loc = cos_t * dp[0] - sin_t * dp[1]
        py_loc = sin_t * dp[0] + cos_t * dp[1]
        vx_loc = cos_t * dv[0] - sin_t * dv[1]
        vy_loc = sin_t * dv[0] + cos_t * dv[1]
        d = float(math.hypot(px_loc, py_loc))
        # Laju mendekat (closing rate > 0 jika jarak makin mengecil)
        closing = max(0.0, -(dp[0] * dv[0] + dp[1] * dv[1]) / (d + 0.1))
        rows.append(
            [
                px_loc / 4.0,
                py_loc / 4.0,
                vx_loc / 1.5,
                vy_loc / 1.5,
                d / 4.0,
                CHASSIS_RADIUS + HUMAN_RADIUS,
                closing / 1.5,
            ]
        )
    return robot_feat, np.array(rows, dtype=np.float32)


class SARLValueNet(nn.Module):
    """Socially Attentive Reinforcement Learning (Value Network + Attention)."""

    def __init__(self, robot_dim: int = 4, pair_dim: int = 7, embed_dim: int = 64) -> None:
        super().__init__()
        self.interaction_mlp = nn.Sequential(
            nn.Linear(robot_dim + pair_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
            nn.ReLU(),
        )
        self.attention_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.value_mlp = nn.Sequential(
            nn.Linear(robot_dim + embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self, robot_feat: torch.Tensor, pair_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            robot_feat: (B, 4)
            pair_feats: (B, N, 7)
        Returns:
            value: (B,)
            attn_weights: (B, N)
        """
        bsz, n_humans, _ = pair_feats.shape
        robot_exp = robot_feat.unsqueeze(1).expand(bsz, n_humans, -1)
        pair_in = torch.cat([robot_exp, pair_feats], dim=-1)  # (B, N, 11)
        e_i = self.interaction_mlp(pair_in)  # (B, N, 64)

        e_mean = e_i.mean(dim=1, keepdim=True).expand_as(e_i)  # (B, N, 64)
        attn_logits = self.attention_mlp(torch.cat([e_i, e_mean], dim=-1)).squeeze(-1)  # (B, N)
        alpha = torch.softmax(attn_logits, dim=1)  # (B, N)

        crowd_vec = torch.sum(alpha.unsqueeze(-1) * e_i, dim=1)  # (B, 64)
        value = self.value_mlp(torch.cat([robot_feat, crowd_vec], dim=-1)).squeeze(-1)
        return value, alpha


class SARLPlanner:
    """Planner 1-step lookahead berbasis SARLValueNet."""

    def __init__(self, weights_path: str | None = None, gamma: float = 0.985) -> None:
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
        lookahead_dt: float = 0.25,
    ) -> tuple[np.ndarray, float, list[np.ndarray]]:
        """Model kinematik 1-langkah (memperhitungkan lag inersia MuJoCo ~0.88x)."""
        v_eff = 0.88 * v
        w_eff = 0.88 * w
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
        immediate_rewards = []
        dones = []

        for v, w in CANDIDATE_ACTIONS:
            next_pos, next_theta, next_humans = self.predict_next_state(
                robot_pos, robot_theta, v, w, human_positions, human_velocities
            )
            dist_next = float(np.linalg.norm(goal_pos - next_pos))
            if len(next_humans) > 0:
                min_clear = min(
                    float(np.linalg.norm(hp - next_pos)) - (CHASSIS_RADIUS + HUMAN_RADIUS)
                    for hp in next_humans
                )
                mid_pos = 0.5 * (robot_pos + next_pos)
                mid_clear = min(
                    float(np.linalg.norm((hp + 0.5 * (nhp - hp)) - mid_pos))
                    - (CHASSIS_RADIUS + HUMAN_RADIUS)
                    for hp, nhp in zip(human_positions, next_humans)
                )
                min_clear = min(min_clear, mid_clear)
            else:
                min_clear = 5.0

            r_imm, done = compute_sarl_reward(dist_curr, dist_next, min_clear)
            rf, pf = build_sarl_features(
                next_pos, next_theta, v, goal_pos, next_humans, human_velocities
            )
            robot_batch.append(rf)
            pair_batch.append(pf)
            immediate_rewards.append(r_imm)
            dones.append(done)

        r_tensor = torch.from_numpy(np.stack(robot_batch))
        p_tensor = torch.from_numpy(np.stack(pair_batch))
        values, alphas = self.net(r_tensor, p_tensor)

        scores = []
        for idx, (_, w_cand) in enumerate(CANDIDATE_ACTIONS):
            future = 0.0 if dones[idx] else self.gamma * float(values[idx].item())
            # Penalti kecil perubahan omega mendadak agar gerakan halus (tidak bergetar)
            smooth_pen = 0.008 * abs(w_cand - prev_w)
            scores.append(immediate_rewards[idx] + future - smooth_pen)

        best_idx = int(np.argmax(scores))
        self.last_attention = alphas[best_idx].numpy()
        return CANDIDATE_ACTIONS[best_idx]


def _teacher_policy(
    robot_pos: np.ndarray,
    robot_theta: float,
    goal_pos: np.ndarray,
    human_positions: list[np.ndarray],
    human_velocities: list[np.ndarray],
) -> tuple[float, float]:
    """Guru prediktif (Predictive Social Force + sidestepping) untuk warm-start IL."""
    diff_g = goal_pos - robot_pos
    dist_g = float(np.linalg.norm(diff_g))
    if dist_g < 0.20:
        return 0.0, 0.0

    f_att = 1.6 * diff_g / dist_g
    f_rep = np.zeros(2)
    for hp, hv in zip(human_positions, human_velocities):
        # Prediksi posisi manusia 0.5 detik ke depan + sidestepping
        hp_pred = hp + 0.5 * hv
        d_now = float(np.linalg.norm(robot_pos - hp))
        d_pred = float(np.linalg.norm(robot_pos - hp_pred))
        target_hp = hp_pred if d_pred < d_now else hp
        d = float(np.linalg.norm(robot_pos - target_hp))
        if d <= 4.0:
            rep = compute_repulsion(robot_pos, target_hp, CHASSIS_RADIUS, HUMAN_RADIUS, A=6.5, B=0.60)
            n_vec = (robot_pos - target_hp) / max(d, 1e-4)
            tangent = np.array([-n_vec[1], n_vec[0]])
            f_rep += rep + 0.55 * float(np.linalg.norm(rep)) * tangent

    f_tot = f_att + f_rep
    if np.linalg.norm(f_tot) < 1e-5:
        return 0.0, 1.5
    alpha = wrap_to_pi(math.atan2(f_tot[1], f_tot[0]) - robot_theta)
    w = float(np.clip(2.0 * alpha, -1.6, 1.6))
    v = float(np.clip(0.75 * float(np.linalg.norm(f_tot)) * max(0.0, math.cos(alpha)), 0.0, 0.80))
    return v, w


def _sim_kinematic_crowd_step(
    h_pos: list[np.ndarray],
    h_vel: list[np.ndarray],
    h_goals: list[np.ndarray],
    h_starts: list[np.ndarray],
    robot_pos: np.ndarray,
    dt: float,
) -> None:
    n = len(h_pos)
    new_vels = []
    for i in range(n):
        to_goal = h_goals[i] - h_pos[i]
        dist_g = float(np.linalg.norm(to_goal))
        if dist_g < 0.35:
            h_pos[i] = h_starts[i].copy()
            to_goal = h_goals[i] - h_pos[i]
            dist_g = max(float(np.linalg.norm(to_goal)), 1e-4)
        v_des = 0.85 * (0.88 + 0.05 * (i % 4)) * (to_goal / dist_g)
        f_goal = 3.0 * (v_des - h_vel[i])
        f_avoid = np.zeros(2)
        for j in range(n):
            if i == j:
                continue
            diff = h_pos[i] - h_pos[j]
            d = max(float(np.linalg.norm(diff)), 1e-4)
            if d < 2.2:
                rep = compute_repulsion(h_pos[i], h_pos[j], HUMAN_RADIUS, HUMAN_RADIUS, A=0.9, B=0.35)
                n_vec = diff / d
                f_avoid += rep + 0.45 * float(np.linalg.norm(rep)) * np.array([-n_vec[1], n_vec[0]])
        diff_r = h_pos[i] - robot_pos
        d_r = max(float(np.linalg.norm(diff_r)), 1e-4)
        if d_r < 2.0:
            rep_r = compute_repulsion(h_pos[i], robot_pos, HUMAN_RADIUS, CHASSIS_RADIUS, A=0.8, B=0.35)
            n_r = diff_r / d_r
            f_avoid += rep_r + 0.45 * float(np.linalg.norm(rep_r)) * np.array([-n_r[1], n_r[0]])
        vel = h_vel[i] + (f_goal + f_avoid) * dt
        sp = float(np.linalg.norm(vel))
        if sp > 1.05:
            vel = vel * (1.05 / sp)
        new_vels.append(vel)
    for i in range(n):
        h_vel[i] = new_vels[i]
        h_pos[i] = h_pos[i] + h_vel[i] * dt


def _generate_training_scenario(num_humans: int, rng: np.random.Generator):
    robot_start = np.array([-3.0, 0.0], dtype=float)
    goal_pos = np.array([3.0, 0.0], dtype=float)
    starts, goals = [], []
    for i in range(num_humans):
        if i % 2 == 0:
            y_lane = rng.uniform(-1.8, 1.8)
            s = np.array([rng.uniform(1.5, 3.5), y_lane])
            g = np.array([-3.5, y_lane + rng.uniform(-0.4, 0.4)])
        else:
            x_lane = rng.uniform(-1.8, 2.2)
            direction = 1.0 if (i % 4 == 1) else -1.0
            s = np.array([x_lane, direction * rng.uniform(1.8, 3.5)])
            g = np.array([x_lane + rng.uniform(-0.4, 0.4), -direction * 3.5])
        starts.append(s)
        goals.append(g)
    return robot_start, goal_pos, starts, goals


def train_sarl(save_path: str = "d:/Robotics/sarl_weights.pt") -> None:
    """Melatih SARL: Stage 1 Imitation Learning + Stage 2 Stabilized RL Fine-Tuning."""
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    planner = SARLPlanner(gamma=0.98)
    target_net = SARLValueNet()
    optimizer = torch.optim.Adam(planner.net.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()

    dt = 0.25
    substeps = 5
    sub_dt = dt / substeps

    # --- STAGE 1: Imitation Learning Warm-Start (350 episode) ---
    il_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    rng = np.random.default_rng(100)
    il_success = 0
    for ep in range(350):
        n_h = 6 if ep % 3 != 0 else 8
        r_pos, goal_pos, h_starts, h_goals = _generate_training_scenario(n_h, rng)
        r_theta = 0.0
        r_v = 0.0
        h_pos = [p.copy() for p in h_starts]
        h_vel = [np.zeros(2) for _ in range(n_h)]

        traj = []
        ep_succ = False
        for _ in range(100):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, r_v, goal_pos, h_pos, h_vel)
            v, w = _teacher_policy(r_pos, r_theta, goal_pos, h_pos, h_vel)

            for _ in range(substeps):
                r_pos = r_pos + np.array([v * math.cos(r_theta), v * math.sin(r_theta)]) * sub_dt
                r_theta = wrap_to_pi(r_theta + w * sub_dt)
                _sim_kinematic_crowd_step(h_pos, h_vel, h_goals, h_starts, r_pos, sub_dt)
            r_v = v

            dist_curr = float(np.linalg.norm(goal_pos - r_pos))
            min_clear = min(float(np.linalg.norm(hp - r_pos)) - (CHASSIS_RADIUS + HUMAN_RADIUS) for hp in h_pos)
            rew, done = compute_sarl_reward(dist_prev, dist_curr, min_clear)
            traj.append((rf, pf, rew))
            if done:
                if dist_curr < 0.20:
                    il_success += 1
                    ep_succ = True
                break

        # Simpan semua episode sukses + 25% episode gagal (agar tahu bahaya tabrakan)
        if ep_succ or (ep % 4 == 0):
            g_ret = 0.0
            for rf, pf, rew in reversed(traj):
                g_ret = rew + planner.gamma * g_ret
                il_samples.append((rf, pf, g_ret))

    planner.net.train()
    for epoch in range(25):
        random.shuffle(il_samples)
        total_loss = 0.0
        batches = 0
        by_n_il: dict[int, list] = {}
        for s in il_samples:
            by_n_il.setdefault(s[1].shape[0], []).append(s)
        for items in by_n_il.values():
            for i in range(0, len(items), 64):
                batch = items[i : i + 64]
                rf_b = torch.from_numpy(np.stack([b[0] for b in batch]))
                pf_b = torch.from_numpy(np.stack([b[1] for b in batch]))
                tgt_b = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                pred, _ = planner.net(rf_b, pf_b)
                loss = loss_fn(pred, tgt_b)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                batches += 1
    print(f"[Stage 1 IL] Guru sukses {il_success}/350 ep | Avg Loss={total_loss/max(batches,1):.4f}", flush=True)

    # --- STAGE 2: RL Fine-Tuning (150 episode, 10 update per episode, stabil) ---
    target_net.load_state_dict(planner.net.state_dict())
    replay: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
    rl_success = 0
    for ep in range(150):
        n_h = 6 if ep % 3 != 0 else 8
        r_pos, goal_pos, h_starts, h_goals = _generate_training_scenario(n_h, rng)
        r_theta = 0.0
        r_v = 0.0
        r_w = 0.0
        h_pos = [p.copy() for p in h_starts]
        h_vel = [np.zeros(2) for _ in range(n_h)]

        eps = max(0.02, 0.12 * (1.0 - ep / 120.0))
        planner.net.eval()
        for _ in range(100):
            dist_prev = float(np.linalg.norm(goal_pos - r_pos))
            rf, pf = build_sarl_features(r_pos, r_theta, r_v, goal_pos, h_pos, h_vel)
            v, w = planner.select_action(r_pos, r_theta, goal_pos, h_pos, h_vel, epsilon=eps, prev_w=r_w)

            for _ in range(substeps):
                r_pos = r_pos + np.array([v * math.cos(r_theta), v * math.sin(r_theta)]) * sub_dt
                r_theta = wrap_to_pi(r_theta + w * sub_dt)
                _sim_kinematic_crowd_step(h_pos, h_vel, h_goals, h_starts, r_pos, sub_dt)
            r_v, r_w = v, w

            dist_curr = float(np.linalg.norm(goal_pos - r_pos))
            min_clear = min(float(np.linalg.norm(hp - r_pos)) - (CHASSIS_RADIUS + HUMAN_RADIUS) for hp in h_pos)
            rew, done = compute_sarl_reward(dist_prev, dist_curr, min_clear)
            next_rf, next_pf = build_sarl_features(r_pos, r_theta, r_v, goal_pos, h_pos, h_vel)
            replay.append((rf, pf, rew, next_rf, next_pf, done))
            if len(replay) > 12000:
                replay.pop(0)
            if done:
                if dist_curr < 0.20:
                    rl_success += 1
                break

        if len(replay) >= 500:
            planner.net.train()
            for _ in range(10):
                batch = random.sample(replay, 64)
                by_n: dict[int, list] = {}
                for item in batch:
                    by_n.setdefault(item[1].shape[0], []).append(item)
                loss_acc = torch.tensor(0.0)
                for items in by_n.values():
                    rf_b = torch.from_numpy(np.stack([x[0] for x in items]))
                    pf_b = torch.from_numpy(np.stack([x[1] for x in items]))
                    rew_b = torch.tensor([x[2] for x in items], dtype=torch.float32)
                    nrf_b = torch.from_numpy(np.stack([x[3] for x in items]))
                    npf_b = torch.from_numpy(np.stack([x[4] for x in items]))
                    done_b = torch.tensor([x[5] for x in items], dtype=torch.float32)
                    with torch.no_grad():
                        next_v, _ = target_net(nrf_b, npf_b)
                        tgt = rew_b + (1.0 - done_b) * planner.gamma * next_v
                    pred, _ = planner.net(rf_b, pf_b)
                    loss_acc = loss_acc + loss_fn(pred, tgt) * (len(items) / len(batch))
                optimizer.zero_grad()
                loss_acc.backward()
                torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 0.5)
                optimizer.step()

        if (ep + 1) % 10 == 0:
            target_net.load_state_dict(planner.net.state_dict())

    torch.save(planner.net.state_dict(), save_path)
    print(f"[Stage 2 RL] Sukses={rl_success}/150 ep | Selesai dalam {time.time() - t0:.1f}s -> {save_path}", flush=True)


if __name__ == "__main__":
    train_sarl()
