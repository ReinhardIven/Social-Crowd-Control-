"""NumPy-only simulation shared by training and lightweight CPU workers."""
from __future__ import annotations
import math
import numpy as np
from Shared.Day2_controllergoal import wrap_to_pi
from Shared.Day3_Estimation import alpha_beta_update
from Shared.Day3_ModellingCrowd import compute_repulsion
from Shared.Day5_Sarl_Reward import compute_sarl_reward
from Shared.robot_kinematics import CHASSIS_RADIUS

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


def candidates(robot_pos, robot_theta, goal_pos, human_positions, human_velocities):
    """Shared one-step predictions for single and batched planning."""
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

    return rf_batch, pf_batch, dn, min_clrs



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


def orca_teacher(pos, theta, speed, goal, people, velocities, radius, dt, horizon, gain=2.):
    """Project goal velocity onto reciprocal half-planes, then steer the two wheels.

    Uses the ORCA velocity obstacle geometry (https://gamma-web.iacs.umd.edu/ORCA/).
    If planes conflict, brake. The final steering projection is approximate.
    """
    heading = np.array([math.cos(theta), math.sin(theta)])
    current = speed * heading
    desired = goal - pos
    desired *= min(.8 / max(np.linalg.norm(desired), 1e-9), 1 / dt)
    velocity = desired.copy()
    planes = []
    for p, vel in zip(people, velocities):
        delta = p - pos
        dv = current - vel
        d2 = delta @ delta
        overlap = d2 <= radius**2
        period = dt if overlap else horizon
        offset = dv - delta / period
        dot = offset @ delta
        if overlap or (dot < 0 and dot**2 > radius**2 * (offset @ offset)):
            length = np.linalg.norm(offset)
            normal = offset / length if length > 1e-10 else -heading
            shift = radius / period - length
        else:
            side = 1 if delta[0]*dv[1] > delta[1]*dv[0] else -1
            normal = (side*math.sqrt(d2-radius**2)*np.array([-delta[1], delta[0]]) - radius*delta) / d2
            shift = -(dv @ normal)
        bound = normal @ current + .5 * shift
        if normal @ velocity < bound:
            # Solve the constrained projection along this boundary inside the speed disk.
            if bound > .8:
                return 0., 0.
            tangent = np.array([-normal[1], normal[0]])
            base = bound * normal
            hi = math.sqrt(max(0., .8**2 - bound**2))
            lo = -hi
            for n, b in planes:
                a, gap = n @ tangent, b - n @ base
                if abs(a) < 1e-10:
                    if gap > 1e-9:
                        return 0., 0.
                elif a > 0:
                    lo = max(lo, gap/a)
                else:
                    hi = min(hi, gap/a)
            if lo > hi:
                return 0., 0.
            velocity = base + tangent * np.clip(desired @ tangent, lo, hi)
        planes.append((normal, bound))
    if np.linalg.norm(velocity) < 1e-9:
        return 0., 0.
    turn = math.remainder(math.atan2(velocity[1], velocity[0]) - theta, 2*math.pi)
    return max(0., float(velocity @ heading)), float(np.clip(gain*turn, -1.6, 1.6))


def navigation_reward(previous, distance, gap):
    if gap < 0:
        return -1., True
    if distance < .20:
        return 1., True
    discomfort = .18 * max(0., .45-gap) + 1.02 * max(0., .25-gap)
    return .15*(previous-distance) - .006 - discomfort, False
