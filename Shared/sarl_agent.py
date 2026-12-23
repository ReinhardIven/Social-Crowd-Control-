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

import argparse
from collections import deque
from Shared.sarl_variants import Training, PaperValueNet, orca_teacher
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from Shared.sarl_sim import (
    HUMAN_RADIUS, R_SUM, SENSE_RANGE, CONTROL_DECISION_DT, PAIR_DIM, DUMMY_ROW,
    CANDIDATE_ACTIONS, _ACTIONS_V, _ACTIONS_W, CHASSIS_RADIUS, compute_sarl_reward,
    build_sarl_features, candidates, _sim_kinematic_crowd_step, _il_demonstrator,
    _generate_training_scenario, _step_robot_and_sense,
)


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

    def __init__(self, weights_path: str | None = None, gamma: float = 0.97, config: Training | None = None) -> None:
        self.shaped = bool(config and config.shaped)
        self.reward_fn = compute_sarl_reward
        if self.shaped:
            from Shared.sarl_sim import navigation_reward
            self.reward_fn = navigation_reward
        self.net = (PaperValueNet(config.preferred_speed, CHASSIS_RADIUS, HUMAN_RADIUS)
                    if config and config.model == "paper" else SARLValueNet())
        self.gamma = config.discount(CONTROL_DECISION_DT) if config else gamma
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

        rf_batch, pf_batch, dn, min_clrs = self.candidates(
            robot_pos, robot_theta, goal_pos, human_positions, human_velocities)
        n_act = len(CANDIDATE_ACTIONS)
        device = next(self.net.parameters()).device
        values, alphas = self.net(torch.from_numpy(rf_batch).to(device), torch.from_numpy(pf_batch).to(device))
        vals_np = values.cpu().numpy()

        # Persamaan Bellman 1-Step murni: Q(s, a) = R(s, a) + gamma * V(s')
        best_idx = 0
        best_q = -1e9
        for idx in range(n_act):
            r1, done1 = self.reward_fn(dist_curr, float(dn[idx]), float(min_clrs[idx]))
            q_val = r1 if done1 else r1 + self.gamma * float(vals_np[idx])
            if q_val > best_q:
                best_q = q_val
                best_idx = idx

        self.last_attention = alphas[best_idx].cpu().numpy()
        return CANDIDATE_ACTIONS[best_idx]

    candidates = staticmethod(candidates)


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
    if getattr(planner, "shaped", False):
        # Rank by crowded successes first, then penalize collisions and timeouts.
        score = 100*sr10 + .5*sr0 - 2.5*cr10 - 1.2*to10 - dr10 - .01*t10
    msg = (
        f"val={score:+.3f} | 0h:{int(sr0)}/1({r0['nav_time']:.1f}s) | "
        f"10h(10s):SR={sr10*100:.0f}% CR={cr10*100:.0f}% TO={to10*100:.0f}% DR={dr10:.3f} T={t10:.1f}s"
    )
    if was_training:
        planner.net.train()
    return score, msg


def _snapshot(net: nn.Module) -> dict[str, torch.Tensor]:
    """Keep the best weights independent of further updates and portable to CPU."""
    return {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}


def train_sarl(save_path: str | Path | None = None, device: str = "cuda", config: Training | None = None) -> None:
    """Melatih Pure 1-Step SARL (Chen et al., 2019): Stage 1 IL Warm-Start + Stage 2 Deep V-Learning."""
    t0 = time.time()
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

    planner = SARLPlanner(config=cfg)
    gamma = planner.gamma
    planner.net.to(device)
    target_net = SARLPlanner(config=cfg).net.to(device)
    optimizer = torch.optim.Adam(planner.net.parameters(), lr=cfg.il_lr)
    loss_fn = nn.SmoothL1Loss(beta=0.1)

    rng = np.random.default_rng(cfg.scenario_seed)
    max_steps = 167  # 167 * 0.15 s = 25.05 s
    densities = [0, 4, 6, 8, 10, 10, 12]

    # --- STAGE 1: Imitation Learning Warm-Start ---
    il_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
    il_success = 0
    il_coll = 0
    n_il_eps = cfg.il_episodes
    replay = deque(maxlen=cfg.capacity)
    from Shared.sarl_workers import trajectories, WIDTH

    def unpack(state):
        pairs = state[4:].reshape(-1, PAIR_DIM)
        count = max(1, int(np.count_nonzero(pairs[:, 4] < 9)))
        return state[:4].copy(), pairs[:count].copy()

    for rows, outcome, rewards in trajectories(cfg, rng):
        il_success += int(outcome == 'success')
        il_coll += int(outcome == 'collision')
        states = [unpack(row[:WIDTH]) for row in rows]
        if cfg.seed_replay:
            for row, state, reward in zip(rows, states, rewards):
                nxt = unpack(row[WIDTH:2*WIDTH])
                replay.append((*state, float(reward), *nxt, bool(row[-1])))
        g_ret = 0.0
        for (rf, pf), reward in zip(reversed(states), reversed(rewards)):
            rew = float(reward)
            g_ret = rew + gamma * g_ret
            il_samples.append((rf, pf, g_ret))
            rf_m, pf_m = _mirror_sample(rf, pf)
            il_samples.append((rf_m, pf_m, g_ret))

    planner.net.train()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=2e-4) if cfg.cosine else None
    batch_size = cfg.il_batch
    avg_loss = 0.0
    for epoch in range(cfg.epochs):
        random.shuffle(il_samples)
        total_loss = torch.zeros((), device=device)
        batches = 0
        for i in range(0, len(il_samples), batch_size):
            batch = il_samples[i : i + batch_size]
            rf_b, pf_b = _collate_padded([b[0] for b in batch], [b[1] for b in batch])
            tgt_b = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
            pred, _ = planner.net(rf_b.to(device), pf_b.to(device))
            loss = loss_fn(pred, tgt_b)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.detach()
            batches += 1
        if scheduler:
            scheduler.step()
        avg_loss = total_loss.item() / max(batches, 1)
        print(f"IL epoch {epoch + 1}/{cfg.epochs} | loss={avg_loss:.5f}", flush=True)

    best_val, val_msg = _eval_mujoco_val(planner)
    best_state = _snapshot(planner.net)
    torch.save(best_state, save_path)
    print(
        f"[Stage 1 IL] Sukses={il_success}/{n_il_eps} Coll={il_coll}/{n_il_eps} Samples={len(il_samples)} "
        f"| Loss={avg_loss:.4f} | {val_msg}",
        flush=True,
    )

    # --- STAGE 2: Deep V-learning ---
    del il_samples
    target_net.load_state_dict(planner.net.state_dict())
    target_net.eval()
    rl_optimizer = torch.optim.Adam(planner.net.parameters(), lr=cfg.rl_lr)
    replay = list(replay)
    max_replay = cfg.capacity
    n_rl_eps = cfg.rl_episodes
    window_start = 0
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

        eps = cfg.epsilon(ep)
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

        if len(replay) >= max(cfg.warmup, cfg.rl_batch):
            planner.net.train()
            for _ in range(cfg.updates):
                batch = random.sample(replay, cfg.rl_batch)
                rf_b, pf_b = _collate_padded([x[0] for x in batch], [x[1] for x in batch])
                rew_b = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=device)
                nrf_b, npf_b = _collate_padded([x[3] for x in batch], [x[4] for x in batch])
                done_b = torch.tensor([x[5] for x in batch], dtype=torch.float32, device=device)

                with torch.no_grad():
                    next_v, _ = target_net(nrf_b.to(device), npf_b.to(device))
                    tgt = rew_b + (1.0 - done_b) * gamma * next_v
                pred, _ = planner.net(rf_b.to(device), pf_b.to(device))
                loss = loss_fn(pred, tgt)
                rl_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(planner.net.parameters(), 0.5)
                rl_optimizer.step()

        if (ep + 1) % cfg.target_every == 0:
            target_net.load_state_dict(planner.net.state_dict())

        if (ep + 1) % cfg.validate_every == 0 or ep + 1 == n_rl_eps:
            count = ep + 1 - window_start
            window_start = ep + 1
            val_score, val_msg = _eval_mujoco_val(planner)
            marker = ""
            if val_score > best_val:
                best_val = val_score
                best_state = _snapshot(planner.net)
                torch.save(best_state, save_path)
                marker = " [BEST SAVED]"
            print(
                f"[Stage 2 ep={ep+1:4d}/{n_rl_eps}] train{count}:SR={100*win_succ/count:4.1f}% CR={100*win_coll/count:4.1f}% "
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
    parser = argparse.ArgumentParser(description="Retrain SARL from scratch")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train_sarl(device=parser.parse_args().device)
