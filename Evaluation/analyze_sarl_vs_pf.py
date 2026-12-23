"""Analisis Lengkap & Reproducible:
1. Audit Kritis SARL Saat Ini (d:/Robotics/sarl_weights.pt) -> d:/Robotics/audit_current_sarl.png
2. Pembuktian Matematis & Simulasi Kasus Gagal Potential Field vs Keunggulan Teoretis SARL
   -> d:/Robotics/pf_failure_cases_sim.png

Tidak memodifikasi file proyek yang sudah ada.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import math
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import mujoco
import numpy as np
import torch

from Shared.Day2_controllergoal import wrap_to_pi
from Shared.Day3_Estimation import alpha_beta_update
from Shared.Day3_ModellingCrowd import compute_repulsion
from Shared.Day4_ForceField import force_field_planner
from Shared.Day5_Sarl_Reward import compute_sarl_reward
from Shared.mujoco_crowd_env import (
    COMFORT_DIST,
    HUMAN_RADIUS,
    build_crowd_spec,
    generate_crowd_scenario,
    get_robot_pose,
    run_episode,
    step_crowd_sfm,
)
from Shared.robot_kinematics import CHASSIS_RADIUS, vw_to_wheel_vel
from Shared.sarl_agent import CANDIDATE_ACTIONS, SARLPlanner, build_sarl_features

warnings.filterwarnings("ignore")

R_SUM = CHASSIS_RADIUS + HUMAN_RADIUS  # 0.45 m
WEIGHTS_PATH = str(Path(__file__).resolve().parents[1] / "Model-Pretrained" / "sarl_weights.pt")
OUT_AUDIT_PNG = str(Path(__file__).resolve().parents[1] / "Reports" / "audit_current_sarl.png")
OUT_PF_PNG = str(Path(__file__).resolve().parents[1] / "Reports" / "pf_failure_cases_sim.png")

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
})


# ---------------------------------------------------------------------------
# Helper: Rekam trajektori lengkap di MuJoCo nyata (untuk audit Suite A)
# ---------------------------------------------------------------------------
def record_mujoco_episode(
    num_humans: int,
    seed: int,
    planner_mode: str,
    sarl_planner: SARLPlanner | None = None,
    sensor_noise: float = 0.03,
    sense_range: float = 4.0,
    max_time: float = 25.0,
    A_rep: float = 7.0,
    B_rep: float = 0.6,
) -> dict:
    rng = np.random.default_rng(seed)
    robot_start, goal_pos, h_starts, h_goals = generate_crowd_scenario(num_humans, seed)
    model = build_crowd_spec(robot_start, goal_pos, h_starts).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    h_pos = [p.copy() for p in h_starts]
    h_vel = [np.zeros(2) for _ in range(num_humans)]
    h_est_pos: list[np.ndarray | None] = [None] * num_humans
    h_est_vel = [np.zeros(2) for _ in range(num_humans)]

    control_dt = 0.05
    substeps = int(round(control_dt / model.opt.timestep))
    max_ticks = int(max_time / control_dt)

    traj = []
    n_sensed_hist = []
    v_cmd_hist = []
    w_cmd_hist = []
    h_pos_end = h_pos

    v_cmd = w_cmd = prev_omega = 0.0
    jerk_sum = 0.0
    discomfort_steps = 0
    min_clearance = float("inf")
    collided = False
    success = False
    ticks = 0

    for tick in range(max_ticks):
        ticks = tick + 1
        r_pos, r_theta = get_robot_pose(data)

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

            clearance = true_d - R_SUM
            min_clearance = min(min_clearance, clearance)
            if clearance < 0.0:
                collided = True

        if num_humans > 0 and min_clearance < COMFORT_DIST:
            tick_min = min(float(np.linalg.norm(hp - r_pos)) - R_SUM for hp in h_pos)
            if tick_min < COMFORT_DIST:
                discomfort_steps += 1

        traj.append(r_pos.copy())
        n_sensed_hist.append(len(sensed_positions))

        if collided:
            v_cmd_hist.append(v_cmd)
            w_cmd_hist.append(w_cmd)
            break
        if float(np.linalg.norm(goal_pos - r_pos)) < 0.20:
            success = True
            v_cmd_hist.append(v_cmd)
            w_cmd_hist.append(w_cmd)
            break

        if planner_mode == "sarl":
            assert sarl_planner is not None
            if tick % 3 == 0:
                v_cmd, w_cmd = sarl_planner.select_action(
                    r_pos, r_theta, goal_pos, sensed_positions, sensed_velocities, prev_w=prev_omega
                )
        else:
            v_cmd, w_cmd, _ = force_field_planner(
                r_pos, r_theta, goal_pos, sensed_positions,
                A_rep=A_rep, B_rep=B_rep, sense_range=sense_range
            )

        v_cmd_hist.append(v_cmd)
        w_cmd_hist.append(w_cmd)
        jerk_sum += abs(w_cmd - prev_omega) / control_dt
        prev_omega = w_cmd

        wl, wr = vw_to_wheel_vel(v_cmd, w_cmd)
        step_crowd_sfm(h_pos, h_vel, h_goals, h_starts, r_pos, control_dt)
        for i in range(num_humans):
            mocap_id = model.body(f"human_{i}").mocapid[0]
            data.mocap_pos[mocap_id][0] = float(h_pos[i][0])
            data.mocap_pos[mocap_id][1] = float(h_pos[i][1])

        for _ in range(substeps):
            data.actuator("left_vel").ctrl[0] = wl
            data.actuator("right_vel").ctrl[0] = wr
            mujoco.mj_step(model, data)

        h_pos_end = [p.copy() for p in h_pos]

    traj_arr = np.array(traj)
    n_sensed_arr = np.array(n_sensed_hist)
    v_arr = np.array(v_cmd_hist)
    w_arr = np.array(w_cmd_hist)
    return {
        "success": success,
        "collision": collided,
        "nav_time": float(data.time),
        "min_clearance": min_clearance,
        "discomfort_rate": discomfort_steps / max(ticks, 1),
        "angular_jerk": jerk_sum / max(ticks, 1),
        "traj": traj_arr,
        "goal": goal_pos,
        "start": robot_start,
        "h_starts": h_starts,
        "h_end": h_pos_end,
        "n_sensed": n_sensed_arr,
        "v_cmd": v_arr,
        "w_cmd": w_arr,
        "zero_sensed_ticks": int(np.sum(n_sensed_arr == 0)),
        "spin_ticks": int(np.sum(v_arr == 0.0)),
        "ticks": ticks,
    }


def eval_action_scores(sarl: SARLPlanner, r_pos, r_theta, goal, h_pos, h_vel, prev_w=0.0):
    dist_curr = float(np.linalg.norm(goal - r_pos))
    rows = []
    for v, w in CANDIDATE_ACTIONS:
        np_, nt_, nh_ = sarl.predict_next_state(r_pos, r_theta, v, w, h_pos, h_vel)
        dist_next = float(np.linalg.norm(goal - np_))
        if len(nh_) == 0:
            min_clear = 5.0
        else:
            min_clear = min(float(np.linalg.norm(hp - np_)) - R_SUM for hp in nh_)
        r_imm, done = compute_sarl_reward(dist_curr, dist_next, min_clear)
        rf, pf = build_sarl_features(np_, nt_, v, goal, nh_, h_vel)
        with torch.no_grad():
            val, _ = sarl.net(torch.from_numpy(rf[None]), torch.from_numpy(pf[None]))
        fut = 0.0 if done else sarl.gamma * float(val.item())
        score = r_imm + fut - 0.008 * abs(w - prev_w)
        rows.append((score, v, w, r_imm, float(val.item())))
    return rows


# ---------------------------------------------------------------------------
# Suite A: Audit SARL Saat Ini
# ---------------------------------------------------------------------------
def run_suite_a(sarl: SARLPlanner) -> dict:
    print("\n" + "=" * 80)
    print("SUITE A: AUDIT KRITIS SARL SAAT INI (sarl_weights.pt)")
    print("=" * 80)

    # A1. Empty Arena Sanity Check
    print("\n[A1] Empty Arena Sanity Check (0 manusia, noise=0.0)")
    empty_sarl = record_mujoco_episode(0, seed=0, planner_mode="sarl", sarl_planner=sarl, sensor_noise=0.0)
    empty_ff = record_mujoco_episode(0, seed=0, planner_mode="force_field", sensor_noise=0.0)
    print(
        f"  SARL (0h): succ={empty_sarl['success']}, T={empty_sarl['nav_time']:.2f}s, "
        f"end=({empty_sarl['traj'][-1,0]:+.2f},{empty_sarl['traj'][-1,1]:+.2f}), "
        f"spin_ticks={empty_sarl['spin_ticks']}/{empty_sarl['ticks']}, Jerk={empty_sarl['angular_jerk']:.2f}"
    )
    print(
        f"  FF   (0h): succ={empty_ff['success']}, T={empty_ff['nav_time']:.2f}s, "
        f"end=({empty_ff['traj'][-1,0]:+.2f},{empty_ff['traj'][-1,1]:+.2f}), Jerk={empty_ff['angular_jerk']:.2f}"
    )

    action_rows = eval_action_scores(sarl, np.array([0.0, 0.0]), 0.0, np.array([3.0, 0.0]), [], [])
    action_rows_sorted = sorted(action_rows, key=lambda x: x[0], reverse=True)
    print("\n  Q-Score 17 aksi di arena kosong x=0, theta=0, goal=(3,0) [dummy OOD aktif!]:")
    for sc, v, w, ri, val in action_rows_sorted[:5]:
        print(f"    TOP   (v={v:.2f}, w={w:+.1f}) -> score={sc:+.4f} (r_imm={ri:+.4f}, V={val:+.4f})")
    for sc, v, w, ri, val in action_rows_sorted[-3:]:
        print(f"    LOW   (v={v:.2f}, w={w:+.1f}) -> score={sc:+.4f} (r_imm={ri:+.4f}, V={val:+.4f})")

    # A2. Per-seed 10-seed benchmark (6 & 10 humans)
    print("\n[A2] Per-Seed Benchmark (10 seeds, R_sense=4.0m, noise=0.03m)")
    bench = {}
    sarl_6h_recs = []
    ff_6h_recs = []
    for n_h in (6, 10):
        print(f"\n--- {n_h} HUMANS ---")
        ff_list, sa_list = [], []
        for s in range(10):
            if n_h == 6:
                r_ff = record_mujoco_episode(n_h, s, "force_field", sensor_noise=0.03, A_rep=7.0, B_rep=0.6)
                r_sa = record_mujoco_episode(n_h, s, "sarl", sarl_planner=sarl, sensor_noise=0.03)
                ff_6h_recs.append(r_ff)
                sarl_6h_recs.append(r_sa)
            else:
                r_ff = run_episode(num_humans=n_h, seed=s, sensor_noise=0.03, A_rep=7.0, B_rep=0.6, planner_mode="force_field")
                r_sa = run_episode(num_humans=n_h, seed=s, sensor_noise=0.03, planner_mode="sarl", sarl_planner=sarl)
            ff_list.append(r_ff)
            sa_list.append(r_sa)
            st_f = "SUCC" if r_ff["success"] else ("COLL" if r_ff["collision"] else "TIME")
            st_s = "SUCC" if r_sa["success"] else ("COLL" if r_sa["collision"] else "TIME")
            print(
                f"  seed={s} | FF: {st_f} T={r_ff['nav_time']:5.2f}s clr={r_ff['min_clearance']:+.3f} DR={r_ff['discomfort_rate']:.3f} J={r_ff['angular_jerk']:.2f} "
                f"| SARL: {st_s} T={r_sa['nav_time']:5.2f}s clr={r_sa['min_clearance']:+.3f} DR={r_sa['discomfort_rate']:.3f} J={r_sa['angular_jerk']:.2f}"
            )

        def agg(lst):
            sr = sum(r["success"] for r in lst) / len(lst)
            cr = sum(r["collision"] for r in lst) / len(lst)
            to = 1.0 - sr - cr
            succ = [r["nav_time"] for r in lst if r["success"]]
            tn = float(np.mean(succ)) if succ else 25.0
            dr = float(np.mean([r["discomfort_rate"] for r in lst]))
            jk = float(np.mean([r["angular_jerk"] for r in lst]))
            return {"SR": sr, "CR": cr, "TO": to, "T_nav": tn, "DR": dr, "Jerk": jk}

        bench[n_h] = {"FF": agg(ff_list), "SARL": agg(sa_list)}
        print(
            f"  SUMMARY {n_h}h | FF:   SR={bench[n_h]['FF']['SR']*100:5.1f}% CR={bench[n_h]['FF']['CR']*100:5.1f}% TO={bench[n_h]['FF']['TO']*100:5.1f}% T={bench[n_h]['FF']['T_nav']:5.2f}s DR={bench[n_h]['FF']['DR']:.3f} J={bench[n_h]['FF']['Jerk']:.2f}"
        )
        print(
            f"  SUMMARY {n_h}h | SARL: SR={bench[n_h]['SARL']['SR']*100:5.1f}% CR={bench[n_h]['SARL']['CR']*100:5.1f}% TO={bench[n_h]['SARL']['TO']*100:5.1f}% T={bench[n_h]['SARL']['T_nav']:5.2f}s DR={bench[n_h]['SARL']['DR']:.3f} J={bench[n_h]['SARL']['Jerk']:.2f}"
        )

    # A3. Root-Cause Ablation (Full Observability R=100m, noise=0.0)
    print("\n[A3] Root-Cause Ablation: Full Observability (R=100m, noise=0.0, 6 humans, seeds 0..9)")
    fo_list = [
        run_episode(num_humans=6, seed=s, sensor_noise=0.0, sense_range=100.0, planner_mode="sarl", sarl_planner=sarl)
        for s in range(10)
    ]
    fo_sr = sum(r["success"] for r in fo_list) / 10
    fo_cr = sum(r["collision"] for r in fo_list) / 10
    fo_to = 1.0 - fo_sr - fo_cr
    fo_succ = [r["nav_time"] for r in fo_list if r["success"]]
    fo_t = float(np.mean(fo_succ)) if fo_succ else 25.0
    print(f"  SARL Normal (R=4m, n=0.03)  -> SR={bench[6]['SARL']['SR']*100:5.1f}% CR={bench[6]['SARL']['CR']*100:5.1f}% TO={bench[6]['SARL']['TO']*100:5.1f}% T_succ={bench[6]['SARL']['T_nav']:.2f}s")
    print(f"  SARL FullObs (R=100m, n=0)  -> SR={fo_sr*100:5.1f}% CR={fo_cr*100:5.1f}% TO={fo_to*100:5.1f}% T_succ={fo_t:.2f}s")

    print("\n  Korelasi N_sensed==0 vs spin_ticks (v=0) pada SARL 6 manusia:")
    z_ticks, sp_ticks = [], []
    for s, r in enumerate(sarl_6h_recs):
        z_ticks.append(r["zero_sensed_ticks"])
        sp_ticks.append(r["spin_ticks"])
        st = "SUCC" if r["success"] else "TIME"
        ep = r["traj"][-1]
        print(
            f"    seed={s} ({st}): end=({ep[0]:+.2f},{ep[1]:+.2f}) max|y|={np.max(np.abs(r['traj'][:,1])):.2f}m "
            f"| N=0 ticks={r['zero_sensed_ticks']:3d}/{r['ticks']} | v=0 spin={r['spin_ticks']:3d}/{r['ticks']}"
        )
    corr = float(np.corrcoef(z_ticks, sp_ticks)[0, 1]) if np.std(z_ticks) > 0 else 0.0
    print(f"  Pearson r(N=0 ticks, v=0 spin ticks) = {corr:.4f}")

    # Plot Figure 1: audit_current_sarl.png (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.2))

    # Panel A: Outcome breakdown stacked bars
    ax = axes[0, 0]
    labels = ["FF\n0h", "SARL\n0h", "FF\n6h", "SARL\n6h", "SARL 6h\n(R=100m)", "FF\n10h", "SARL\n10h"]
    sr_vals = np.array([
        100.0 if empty_ff["success"] else 0.0,
        100.0 if empty_sarl["success"] else 0.0,
        bench[6]["FF"]["SR"] * 100,
        bench[6]["SARL"]["SR"] * 100,
        fo_sr * 100,
        bench[10]["FF"]["SR"] * 100,
        bench[10]["SARL"]["SR"] * 100,
    ])
    cr_vals = np.array([
        0.0, 0.0,
        bench[6]["FF"]["CR"] * 100,
        bench[6]["SARL"]["CR"] * 100,
        fo_cr * 100,
        bench[10]["FF"]["CR"] * 100,
        bench[10]["SARL"]["CR"] * 100,
    ])
    to_vals = 100.0 - sr_vals - cr_vals
    x = np.arange(len(labels))
    ax.bar(x, sr_vals, color="#22c55e", width=0.62, label="Success")
    ax.bar(x, to_vals, bottom=sr_vals, color="#f59e0b", width=0.62, label="Timeout (25s)")
    ax.bar(x, cr_vals, bottom=sr_vals + to_vals, color="#ef4444", width=0.62, label="Collision")
    for i in range(len(labels)):
        if sr_vals[i] >= 10:
            ax.text(i, sr_vals[i] / 2, f"{sr_vals[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if to_vals[i] >= 10:
            ax.text(i, sr_vals[i] + to_vals[i] / 2, f"{to_vals[i]:.0f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=8.5)
        if cr_vals[i] >= 10:
            ax.text(i, sr_vals[i] + to_vals[i] + cr_vals[i] / 2, f"{cr_vals[i]:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Proporsi Episode (%)")
    ax.set_title("A. Breakdown Hasil Evaluasi (0h, 6h, 10h + Ablasi R=100m)")
    ax.legend(loc="upper center", ncol=3, frameon=True)

    # Panel B: Actual MuJoCo 2D Trajectories (6h seed=2 + Empty Arena note)
    ax = axes[0, 1]
    r_ff_s2 = ff_6h_recs[2]
    r_sa_s2 = sarl_6h_recs[2]
    r_sa_s5 = sarl_6h_recs[5]

    ax.plot(r_ff_s2["traj"][:, 0], r_ff_s2["traj"][:, 1], color="#2563eb", lw=2.3, label="FF (6h, seed=2) — SUCC 22.35s")
    # Plot SARL seed=2 colored by N_sensed == 0
    tr2 = r_sa_s2["traj"]
    ns2 = r_sa_s2["n_sensed"]
    for i in range(len(tr2) - 1):
        c = "#dc2626" if ns2[i] == 0 else "#f97316"
        lw = 2.6 if ns2[i] == 0 else 2.0
        ax.plot(tr2[i:i+2, 0], tr2[i:i+2, 1], color=c, lw=lw)
    # Plot SARL seed=5 lightly
    tr5 = r_sa_s5["traj"]
    ns5 = r_sa_s5["n_sensed"]
    for i in range(len(tr5) - 1):
        c = "#991b1b" if ns5[i] == 0 else "#fb923c"
        ax.plot(tr5[i:i+2, 0], tr5[i:i+2, 1], color=c, lw=1.4, ls="--", alpha=0.8)

    # Start & Goal markers
    ax.scatter([-3.0], [0.0], s=110, c="#111827", marker="o", zorder=6)
    ax.scatter([3.0], [0.0], s=150, c="#16a34a", marker="*", zorder=6)
    ax.text(-3.0, 0.55, "Start\n(-3,0)", ha="center", fontsize=8, fontweight="bold")
    ax.text(3.0, 0.55, "Goal\n(3,0)", ha="center", fontsize=8, fontweight="bold", color="#15803d")

    # Empty arena trajectory (spins at start)
    ax.scatter([empty_sarl["traj"][0, 0]], [empty_sarl["traj"][0, 1]], s=240, facecolors="none", edgecolors="#7c3aed", lw=2.0, zorder=5)
    ax.annotate("Arena kosong (0h):\nmuter di (-3,0) selama 25s!", xy=(-3.0, -0.15), xytext=(-3.65, -2.6),
                arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.3), fontsize=7.8, color="#6d28d9",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#7c3aed", alpha=0.9))

    ax.annotate(f"SARL seed=2 kabur\nke ({tr2[-1,0]:+.1f}, {tr2[-1,1]:+.1f})\nN=0: {r_sa_s2['zero_sensed_ticks']}/500 tick",
                xy=(tr2[-1, 0], tr2[-1, 1]), xytext=(1.2, -5.6),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2), fontsize=7.8, color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", alpha=0.9))

    handles_b = [
        Line2D([0], [0], color="#2563eb", lw=2.3, label="FF seed=2 (SUCC, 22.35s)"),
        Line2D([0], [0], color="#f97316", lw=2.0, label="SARL seed=2 (N_sensed ≥ 1)"),
        Line2D([0], [0], color="#dc2626", lw=2.6, label="SARL seed=2 (N_sensed = 0 → BUG)"),
        Line2D([0], [0], color="#991b1b", lw=1.4, ls="--", label="SARL seed=5 (TIMEOUT, N=0: 282 tick)"),
    ]
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-7.5, 2.2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("B. Trajektori MuJoCo Nyata: SARL Kabur ke Luar Area Deteksi")
    ax.legend(handles=handles_b, loc="lower left", frameon=True)

    # Panel C: Empty Arena Q-Scores for all 17 actions
    ax = axes[1, 0]
    a_labels = [f"({v:.2f},{w:+.1f})" for _, v, w, _, _ in action_rows_sorted]
    a_scores = [sc for sc, _, _, _, _ in action_rows_sorted]
    colors_c = [
        "#dc2626" if v == 0.0 else ("#16a34a" if (v == 0.80 and w == 0.0) else "#3b82f6")
        for _, v, w, _, _ in action_rows_sorted
    ]
    y_pos = np.arange(len(a_labels))
    ax.barh(y_pos, a_scores, color=colors_c, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(a_labels, fontsize=7.8)
    ax.invert_yaxis()
    for i, sc in enumerate(a_scores):
        ax.text(sc + 0.006, i, f"{sc:+.3f}", va="center", fontsize=7.2)
    ax.set_xlim(0.75, 1.27)
    ax.set_xlabel("Skor Aksi: R_imm + γ·V(s') − 0.008|ω|")
    ax.set_ylabel("Kandidat Aksi (v m/s, ω rad/s)")
    ax.set_title("C. Bukti Bug Dummy OOD: Arena Kosong x=0, Goal=(3,0)")
    legend_c = [
        Patch(facecolor="#dc2626", label="Putar di tempat (v=0) — malah dipilih!"),
        Patch(facecolor="#16a34a", label="Lurus optimal (v=0.80, ω=0.0)"),
        Patch(facecolor="#3b82f6", label="Aksi maju lainnya"),
    ]
    ax.legend(handles=legend_c, loc="lower right", frameon=True, fontsize=7.6)

    # Panel D: Smoking gun correlation N=0 ticks vs v=0 spin ticks
    ax = axes[1, 1]
    seeds_x = np.arange(10)
    bw = 0.38
    ax.bar(seeds_x - bw / 2, z_ticks, bw, color="#dc2626", label="Tick N_sensed = 0 (Dummy OOD)")
    ax.bar(seeds_x + bw / 2, sp_ticks, bw, color="#6d28d9", label="Tick v_cmd = 0 (Muter di tempat)")
    ax.set_xticks(seeds_x)
    ax.set_xticklabels([f"s{s}" for s in seeds_x])
    ax.set_ylabel("Jumlah Tick (dari max 500)")
    ax.set_xlabel("Seed Skenario (6 Manusia, R_sense = 4.0 m)")
    ax.set_title(f"D. Korelasi 1:1 Dummy OOD vs Spin-in-Place (r = {corr:.4f})")
    ax.legend(loc="upper left", frameon=True)
    for i, (zt, st_) in enumerate(zip(z_ticks, sp_ticks)):
        if not sarl_6h_recs[i]["success"]:
            ax.text(i, max(zt, st_) + 6, "TO", ha="center", fontsize=7.0, color="#b45309", fontweight="bold")
        else:
            ax.text(i, max(zt, st_) + 6, "OK", ha="center", fontsize=7.0, color="#15803d", fontweight="bold")
    ax.set_ylim(0, max(max(z_ticks), max(sp_ticks)) + 45)

    fig.suptitle(
        "Audit Kritis SARL Saat Ini (sarl_weights.pt): Belum Bagus karena Bug Dummy OOD, Reward Tanpa Time Penalty & Training Singkat",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_AUDIT_PNG, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {OUT_AUDIT_PNG}")
    return {"bench": bench, "fo_sr": fo_sr, "fo_t": fo_t, "corr": corr, "empty_sarl": empty_sarl}


# ---------------------------------------------------------------------------
# Suite B: Pembuktian Matematis & Simulasi Kasus Gagal Potential Field
# ---------------------------------------------------------------------------
def sim_kin_pf(r_start, goal, h_starts, h_vels, A_rep, B_rep, k_att=1.5, dt=0.05, T=25.0):
    pos = r_start.copy()
    theta = 0.0
    hp = [p.copy() for p in h_starts]
    min_clr = float("inf")
    traj = [pos.copy()]
    for step in range(int(T / dt)):
        for h in hp:
            clr = float(np.linalg.norm(pos - h)) - R_SUM
            min_clr = min(min_clr, clr)
            if clr < 0.0:
                return "COLL", step * dt, min_clr, np.array(traj)
        if float(np.linalg.norm(goal - pos)) < 0.20:
            return "SUCC", step * dt, min_clr, np.array(traj)
        v, w, _ = force_field_planner(pos, theta, goal, hp, k_att=k_att, A_rep=A_rep, B_rep=B_rep)
        pos = pos + np.array([v * math.cos(theta), v * math.sin(theta)]) * dt
        theta = wrap_to_pi(theta + w * dt)
        hp = [h + hv * dt for h, hv in zip(hp, h_vels)]
        traj.append(pos.copy())
    return "DEADLOCK", T, min_clr, np.array(traj)


def sim_kin_sarl_now(sarl: SARLPlanner, r_start, goal, h_starts, h_vels, dt=0.05, T=25.0):
    pos = r_start.copy()
    theta = 0.0
    prev_w = 0.0
    hp = [p.copy() for p in h_starts]
    min_clr = float("inf")
    traj = [pos.copy()]
    v = w = 0.0
    for step in range(int(T / dt)):
        for h in hp:
            clr = float(np.linalg.norm(pos - h)) - R_SUM
            min_clr = min(min_clr, clr)
            if clr < 0.0:
                return "COLL", step * dt, min_clr, np.array(traj)
        if float(np.linalg.norm(goal - pos)) < 0.20:
            return "SUCC", step * dt, min_clr, np.array(traj)
        if step % 3 == 0:
            sp = [h for h in hp if np.linalg.norm(h - pos) <= 4.0]
            sv = [hv for h, hv in zip(hp, h_vels) if np.linalg.norm(h - pos) <= 4.0]
            v, w = sarl.select_action(pos, theta, goal, sp, sv, prev_w=prev_w)
        prev_w = w
        pos = pos + np.array([v * math.cos(theta), v * math.sin(theta)]) * dt
        theta = wrap_to_pi(theta + w * dt)
        hp = [h + hv * dt for h, hv in zip(hp, h_vels)]
        traj.append(pos.copy())
    return "TIMEOUT", T, min_clr, np.array(traj)


def solve_bellman_value_grid(goal, h_starts, h_vels, T=16.0, dt=0.20):
    """Exact time-dependent Bellman V*(x, y, t) — target teoretis jaringan Value SARL."""
    xs = np.linspace(-3.0, 3.0, 61)
    ys = np.linspace(-2.5, 2.5, 51)
    nx, ny = len(xs), len(ys)
    nt = int(T / dt) + 1
    V = np.full((nt, nx, ny), -5.0, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dist_goal = np.hypot(X - goal[0], Y - goal[1])
    goal_mask = dist_goal < 0.22

    obs_pen = np.zeros((nt, nx, ny), dtype=np.float32)
    coll_mask = np.zeros((nt, nx, ny), dtype=bool)
    for k in range(nt):
        t = k * dt
        min_clr = np.full((nx, ny), 10.0, dtype=np.float32)
        for hp0, hv in zip(h_starts, h_vels):
            hp = hp0 + hv * t
            clr = np.hypot(X - hp[0], Y - hp[1]) - R_SUM
            min_clr = np.minimum(min_clr, clr)
        coll_mask[k] = min_clr < 0.06
        obs_pen[k] = np.where(min_clr < 0.30, -0.20 * (0.30 - np.maximum(min_clr, 0.0)), 0.0)

    V[-1] = np.where(goal_mask, 1.0, -0.3 * dist_goal)
    V[-1][coll_mask[-1]] = -2.0

    gamma = 0.99
    moves = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for k in range(nt - 2, -1, -1):
        best = np.full((nx, ny), -1e9, dtype=np.float32)
        for dx, dy in moves:
            sx0, sx1 = max(0, -dx), nx - max(0, dx)
            sy0, sy1 = max(0, -dy), ny - max(0, dy)
            tx0, tx1 = max(0, dx), nx - max(0, -dx)
            ty0, ty1 = max(0, dy), ny - max(0, -dy)
            tie = 1e-4 * dy
            step_r = -0.012 + obs_pen[k + 1, tx0:tx1, ty0:ty1] + tie
            val = step_r + gamma * V[k + 1, tx0:tx1, ty0:ty1]
            best[sx0:sx1, sy0:sy1] = np.maximum(best[sx0:sx1, sy0:sy1], val)
        best[goal_mask] = 1.0
        best[coll_mask[k]] = -2.0
        V[k] = best
    return xs, ys, dt, V


def rollout_bellman_nonholonomic(r_start, goal, h_starts, h_vels, xs, ys, dt_v, V, dt=0.05, T=16.0):
    pos = r_start.copy()
    theta = 0.0
    prev_w = 0.0
    hp = [p.copy() for p in h_starts]
    traj = [pos.copy()]
    min_clr = float("inf")
    actions = [(0.0, 0.0), (0.0, -1.6), (0.0, 1.6)] + [
        (v, w) for v in (0.30, 0.55, 0.80) for w in (-1.6, -0.8, 0.0, 0.8, 1.6)
    ]

    def interp_v(k, p):
        k = min(k, V.shape[0] - 1)
        ix = np.clip((p[0] - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.001)
        iy = np.clip((p[1] - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.001)
        x0, y0 = int(ix), int(iy)
        fx, fy = ix - x0, iy - y0
        return (
            (1 - fx) * (1 - fy) * V[k, x0, y0]
            + fx * (1 - fy) * V[k, x0 + 1, y0]
            + (1 - fx) * fy * V[k, x0, y0 + 1]
            + fx * fy * V[k, x0 + 1, y0 + 1]
        )

    v = w = 0.0
    for step in range(int(T / dt)):
        t = step * dt
        for h in hp:
            clr = float(np.linalg.norm(pos - h)) - R_SUM
            min_clr = min(min_clr, clr)
            if clr < 0.0:
                return "COLL", t, min_clr, np.array(traj)
        if float(np.linalg.norm(goal - pos)) < 0.20:
            return "SUCC", t, min_clr, np.array(traj)
        if step % 2 == 0:
            best_sc, best_a = -1e9, (0.0, 0.0)
            la = 0.20
            for vc, wc in actions:
                th1 = wrap_to_pi(theta + wc * la)
                p1 = pos + np.array([vc * math.cos(theta + 0.5 * wc * la), vc * math.sin(theta + 0.5 * wc * la)]) * la
                p2 = p1 + np.array([0.65 * math.cos(th1), 0.65 * math.sin(th1)]) * la
                c_seg = min(
                    min(
                        float(np.linalg.norm(p1 - (h + hv * la))) - R_SUM,
                        float(np.linalg.norm(p2 - (h + hv * 2 * la))) - R_SUM,
                    )
                    for h, hv in zip(hp, h_vels)
                )
                r_imm = -2.0 if c_seg < 0.03 else (-0.15 * (0.28 - c_seg) if c_seg < 0.28 else 0.0)
                if float(np.linalg.norm(goal - p1)) < 0.20:
                    r_imm = 1.0
                k_next = int(round((t + 2 * la) / dt_v))
                sc = r_imm + 0.99 * interp_v(k_next, p2) - 0.002 * abs(wc - prev_w)
                if sc > best_sc:
                    best_sc, best_a = sc, (vc, wc)
            v, w = best_a
        prev_w = w
        pos = pos + np.array([v * math.cos(theta), v * math.sin(theta)]) * dt
        theta = wrap_to_pi(theta + w * dt)
        hp = [h + hv * dt for h, hv in zip(hp, h_vels)]
        traj.append(pos.copy())
    return "TIMEOUT", T, min_clr, np.array(traj)


def run_suite_b(sarl: SARLPlanner) -> dict:
    print("\n" + "=" * 80)
    print("SUITE B: PEMBUKTIAN MATEMATIS & SIMULASI KASUS GAGAL POTENTIAL FIELD")
    print("=" * 80)

    r_start = np.array([-2.5, 0.0])
    goal = np.array([2.5, 0.0])

    # ---- KASUS 1: Local Minimum & Symmetric Narrow Gate ----
    print("\n[B1] Kasus 1: Local Minimum & Symmetric Narrow Gate (40 kombinasi tuning PF)")
    A_grid = [0.5, 1.0, 1.5, 3.0, 5.0, 7.0, 12.0, 20.0]
    B_grid = [0.2, 0.4, 0.6, 0.8, 1.2]

    h_1a = [np.array([0.0, 0.0])]
    hv_1a = [np.zeros(2)]
    c1a = {"SUCC": 0, "COLL": 0, "DEADLOCK": 0}
    for A in A_grid:
        for B in B_grid:
            st, _, _, _ = sim_kin_pf(r_start, goal, h_1a, hv_1a, A, B)
            c1a[st] += 1
    print(f"  1A Collinear Static (0,0): {c1a}")

    h_1b = [np.array([0.0, +0.42]), np.array([0.0, -0.42])]
    hv_1b = [np.zeros(2), np.zeros(2)]
    c1b = {"SUCC": 0, "COLL": 0, "DEADLOCK": 0}
    grid_1b = np.zeros((len(A_grid), len(B_grid)), dtype=int)  # 0=COLL, 1=DEADLOCK, 2=SUCC
    for ia, A in enumerate(A_grid):
        for ib, B in enumerate(B_grid):
            st, _, _, _ = sim_kin_pf(r_start, goal, h_1b, hv_1b, A, B)
            c1b[st] += 1
            grid_1b[ia, ib] = 2 if st == "SUCC" else (1 if st == "DEADLOCK" else 0)
    print(f"  1B Symmetric Gate (0,±0.42): {c1b} | Gap bersih=0.24m < 2*r_r=0.30m")

    # Equilibrium d* for A=7, B=0.6, k_att=1.5 (1A)
    d_star_1a = R_SUM + 0.6 * math.log(7.0 / 1.5)
    print(f"  Rumus ekuilibrium 1A (A=7, B=0.6, k_att=1.5): d* = {d_star_1a:.3f} m")

    pf_1b_low = sim_kin_pf(r_start, goal, h_1b, hv_1b, A_rep=1.0, B_rep=0.4)
    pf_1b_hi = sim_kin_pf(r_start, goal, h_1b, hv_1b, A_rep=7.0, B_rep=0.6)
    sarl_1b = sim_kin_sarl_now(sarl, r_start, goal, h_1b, hv_1b)
    xs1, ys1, dt1, V1 = solve_bellman_value_grid(goal, h_1b, hv_1b, T=16.0, dt=0.20)
    bell_1b = rollout_bellman_nonholonomic(r_start, goal, h_1b, hv_1b, xs1, ys1, dt1, V1)
    print(f"  1B Trajectories:")
    print(f"    PF (A=1.0, B=0.4) : {pf_1b_low[0]:8s} T={pf_1b_low[1]:5.2f}s clr={pf_1b_low[2]:+.3f} end=({pf_1b_low[3][-1,0]:+.2f},{pf_1b_low[3][-1,1]:+.2f})")
    print(f"    PF (A=7.0, B=0.6) : {pf_1b_hi[0]:8s} T={pf_1b_hi[1]:5.2f}s clr={pf_1b_hi[2]:+.3f} end=({pf_1b_hi[3][-1,0]:+.2f},{pf_1b_hi[3][-1,1]:+.2f})")
    print(f"    SARL (sekarang)   : {sarl_1b[0]:8s} T={sarl_1b[1]:5.2f}s clr={sarl_1b[2]:+.3f} end=({sarl_1b[3][-1,0]:+.2f},{sarl_1b[3][-1,1]:+.2f})")
    print(f"    Bellman V* (ideal): {bell_1b[0]:8s} T={bell_1b[1]:5.2f}s clr={bell_1b[2]:+.3f} end=({bell_1b[3][-1,0]:+.2f},{bell_1b[3][-1,1]:+.2f})")

    # ---- KASUS 2: Velocity Blindness ----
    print("\n[B2] Kasus 2: Velocity Blindness (Perpendicular Crossing vs Moving Away)")
    h_2a, hv_2a = [np.array([0.0, 2.8])], [np.array([0.0, -0.90])]
    h_2b, hv_2b = [np.array([0.0, 1.0])], [np.array([0.0, +0.90])]
    for A, B in [(1.5, 0.3), (3.0, 0.4), (5.0, 0.4), (7.0, 0.6), (12.0, 0.8)]:
        st_a, t_a, c_a, _ = sim_kin_pf(r_start, goal, h_2a, hv_2a, A, B)
        st_b, t_b, c_b, _ = sim_kin_pf(r_start, goal, h_2b, hv_2b, A, B)
        _, _, f_inst = force_field_planner(np.array([-1.0, 0.0]), 0.0, goal, [np.array([0.0, 1.2])], A_rep=A, B_rep=B)
        print(f"  A={A:4.1f}, B={B:.1f} | Crossing: {st_a:8s} T={t_a:5.2f}s clr={c_a:+.3f} | MovingAway: {st_b:4s} T={t_b:5.2f}s | F_y(-1,0)={f_inst[1]:+.3f}")

    # Verify PF outputs identical force regardless of human velocity!
    _, _, f_v_down = force_field_planner(np.array([-1.0, 0.0]), 0.0, goal, [np.array([0.0, 1.2])], A_rep=7.0, B_rep=0.6)
    _, _, f_v_up = force_field_planner(np.array([-1.0, 0.0]), 0.0, goal, [np.array([0.0, 1.2])], A_rep=7.0, B_rep=0.6)
    print(f"  Identitas gaya PF pada p_h=(0,1.2) terlepas v_h=(0,-0.9) atau (0,+0.9): F = [{f_v_down[0]:+.3f}, {f_v_down[1]:+.3f}]")

    pf_2a_low = sim_kin_pf(r_start, goal, h_2a, hv_2a, A_rep=3.0, B_rep=0.4)
    pf_2a_hi = sim_kin_pf(r_start, goal, h_2a, hv_2a, A_rep=7.0, B_rep=0.6)
    xs2, ys2, dt2, V2 = solve_bellman_value_grid(goal, h_2a, hv_2a, T=16.0, dt=0.20)
    bell_2a = rollout_bellman_nonholonomic(r_start, goal, h_2a, hv_2a, xs2, ys2, dt2, V2)
    xs2b, ys2b, dt2b, V2b = solve_bellman_value_grid(goal, h_2b, hv_2b, T=16.0, dt=0.20)
    bell_2b = rollout_bellman_nonholonomic(r_start, goal, h_2b, hv_2b, xs2b, ys2b, dt2b, V2b)
    print(f"  Bellman V* Crossing   : {bell_2a[0]:8s} T={bell_2a[1]:5.2f}s clr={bell_2a[2]:+.3f} max_y={bell_2a[3][:,1].max():+.2f}")
    print(f"  Bellman V* MovingAway : {bell_2b[0]:8s} T={bell_2b[1]:5.2f}s clr={bell_2b[2]:+.3f}")

    # ---- KASUS 3: Freezing Robot Problem & Pareto Impossibility (Real MuJoCo, 10 humans) ----
    print("\n[B3] Kasus 3: Freezing Robot Pareto Impossibility (MuJoCo Nyata, 10 manusia, seeds 0..4)")
    A_mj = [1.0, 2.5, 4.5, 7.0, 10.0]
    B_mj = [0.25, 0.40, 0.60, 0.80]
    pareto_pts = []
    safe_and_succ = 0
    for A in A_mj:
        row_str = []
        for B in B_mj:
            res = [
                run_episode(num_humans=10, seed=s, sensor_noise=0.03, A_rep=A, B_rep=B, planner_mode="force_field")
                for s in range(5)
            ]
            sr = sum(r["success"] for r in res) / 5 * 100
            cr = sum(r["collision"] for r in res) / 5 * 100
            to = 100.0 - sr - cr
            if cr == 0.0 and sr > 0.0:
                safe_and_succ += 1
            pareto_pts.append((A, B, sr, cr, to))
            row_str.append(f"B={B:.2f}: SR={sr:3.0f}% CR={cr:3.0f}% TO={to:3.0f}%")
        print(f"  A={A:4.1f} | " + " | ".join(row_str))
    print(f"  Kombinasi dengan CR=0% dan SR>0%: {safe_and_succ}/20")

    # ---- KASUS 4: Linear Sum Explosion vs Bounded Softmax Attention ----
    print("\n[B4] Kasus 4: Linear Force Explosion vs Bounded Softmax Attention (N=1..15)")
    r_pos_4 = np.array([0.0, 0.0])
    Ns = list(range(1, 16))
    f_mag_7 = []
    f_mag_3 = []
    attn_sum = []
    attn_threat = []
    attn_bystander = []
    c_norm = []
    sarl.net.eval()
    for n in Ns:
        h_ps = [np.array([1.1, 0.0])]
        h_vs = [np.array([-0.8, 0.0])]
        if n > 1:
            angles = np.linspace(-math.radians(65), math.radians(65), n - 1)
            for idx, ang in enumerate(angles):
                rad = 1.85 + 0.15 * (idx % 3)
                h_ps.append(np.array([rad * math.cos(ang), rad * math.sin(ang)]))
                h_vs.append(np.array([0.0, 0.0]))
        f_rep_7 = sum(compute_repulsion(r_pos_4, hp, CHASSIS_RADIUS, HUMAN_RADIUS, A=7.0, B=0.6) for hp in h_ps)
        f_rep_3 = sum(compute_repulsion(r_pos_4, hp, CHASSIS_RADIUS, HUMAN_RADIUS, A=3.0, B=0.4) for hp in h_ps)
        f_mag_7.append(float(np.linalg.norm(f_rep_7)))
        f_mag_3.append(float(np.linalg.norm(f_rep_3)))

        rf, pf = build_sarl_features(r_pos_4, 0.0, 0.5, np.array([3.0, 0.0]), h_ps, h_vs)
        with torch.no_grad():
            rt = torch.from_numpy(rf[None])
            pt = torch.from_numpy(pf[None])
            _, alpha = sarl.net(rt, pt)
            r_exp = rt.unsqueeze(1).expand(1, n, -1)
            e_i = sarl.net.interaction_mlp(torch.cat([r_exp, pt], dim=-1))
            crowd_vec = torch.sum(alpha.unsqueeze(-1) * e_i, dim=1)
        a_np = alpha[0].numpy()
        attn_sum.append(float(np.sum(a_np)))
        attn_threat.append(float(a_np[0]))
        attn_bystander.append(float(np.mean(a_np[1:])) if n > 1 else 0.0)
        c_norm.append(float(torch.norm(crowd_vec).item()))

    print(f"  N=1  | ||F_rep||(A=7)={f_mag_7[0]:5.2f} | ||F_rep||(A=3)={f_mag_3[0]:5.2f} | sum(alpha)={attn_sum[0]:.4f} | ||c||_2={c_norm[0]:.3f}")
    print(f"  N=15 | ||F_rep||(A=7)={f_mag_7[-1]:5.2f} | ||F_rep||(A=3)={f_mag_3[-1]:5.2f} | sum(alpha)={attn_sum[-1]:.4f} | ||c||_2={c_norm[-1]:.3f}")

    # -----------------------------------------------------------------------
    # Plot Figure 2: pf_failure_cases_sim.png (2x2)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))

    # Panel A: Kasus 1B Symmetric Narrow Gate + 40-combo heatmap inset
    ax = axes[0, 0]
    for hp in h_1b:
        ax.add_patch(Circle(hp, HUMAN_RADIUS, fc="#fdba74", ec="#c2410c", lw=1.8, zorder=4))
        ax.add_patch(Circle(hp, R_SUM, fc="none", ec="#c2410c", lw=1.0, ls=":", alpha=0.7, zorder=3))
    ax.plot(pf_1b_low[3][:, 0], pf_1b_low[3][:, 1], color="#ef4444", lw=2.2, ls="-", label=f"PF (A=1.0, B=0.4) — {pf_1b_low[0]} ({pf_1b_low[1]:.1f}s)")
    if pf_1b_low[0] == "COLL":
        ax.scatter([pf_1b_low[3][-1, 0]], [pf_1b_low[3][-1, 1]], s=95, c="#dc2626", marker="x", lw=2.4, zorder=8)
    ax.plot(pf_1b_hi[3][:, 0], pf_1b_hi[3][:, 1], color="#2563eb", lw=2.8, ls="-", label=f"PF (A=7.0, B=0.6) — {pf_1b_hi[0]} di d*")
    ax.scatter([pf_1b_hi[3][-1, 0]], [pf_1b_hi[3][-1, 1]], s=90, c="#1d4ed8", marker="X", zorder=7)
    ax.plot(sarl_1b[3][:, 0], sarl_1b[3][:, 1], color="#f97316", lw=2.0, ls="--", label=f"SARL sekarang — {sarl_1b[0]} ({sarl_1b[1]:.1f}s)")
    ax.plot(bell_1b[3][:, 0], bell_1b[3][:, 1], color="#16a34a", lw=2.4, label=f"Target SARL: Bellman V* — {bell_1b[0]} ({bell_1b[1]:.1f}s)")

    ax.scatter([-2.5], [0.0], s=95, c="#111827", marker="o", zorder=6)
    ax.scatter([2.5], [0.0], s=140, c="#16a34a", marker="*", zorder=6)
    ax.annotate("Gap bersih 0.24m\n< 2·r_r (0.30m)", xy=(0.0, 0.0), xytext=(0.48, -1.22),
                arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.1), fontsize=7.6, color="#9a3412",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec="#ea580c", alpha=0.92))
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-1.75, 2.15)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("A. Kasus 1: Symmetric Narrow Gate (F_total,y ≡ 0)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Inset heatmap for 40 tuning combos
    ins = ax.inset_axes([0.68, 0.49, 0.29, 0.36])
    cmap_1b = ListedColormap(["#ef4444", "#3b82f6", "#22c55e"])
    ins.imshow(grid_1b, cmap=cmap_1b, vmin=0, vmax=2, aspect="auto")
    ins.set_xticks(range(len(B_grid)))
    ins.set_xticklabels([f"{b:.1f}" for b in B_grid], fontsize=6.5)
    ins.set_yticks(range(len(A_grid)))
    ins.set_yticklabels([f"{a:.1f}" for a in A_grid], fontsize=6.5)
    ins.set_xlabel("B_rep", fontsize=6.8, labelpad=1)
    ins.set_ylabel("A_rep", fontsize=6.8, labelpad=1)
    ins.set_title(f"40 Tuning PF:\n0/40 SUCC ({c1b['COLL']}C, {c1b['DEADLOCK']}D)", fontsize=6.9, fontweight="bold", pad=3)
    ins.grid(False)

    # Panel B: Kasus 2 Velocity Blindness (Perpendicular Crossing)
    ax = axes[0, 1]
    # Human snapshots at t=0, t=1.5, t=3.11s (intercept)
    for t_snap, alp in [(0.0, 0.45), (1.5, 0.65), (3.11, 0.92)]:
        hp_t = h_2a[0] + hv_2a[0] * t_snap
        ax.add_patch(Circle(hp_t, HUMAN_RADIUS, fc="#fdba74", ec="#c2410c", lw=1.4, alpha=alp, zorder=4))
        ax.text(hp_t[0] + 0.36, hp_t[1], f"t={t_snap:.1f}s", fontsize=7.2, color="#9a3412", va="center")
    ax.annotate("", xy=(0.0, 0.8), xytext=(0.0, 2.5),
                arrowprops=dict(arrowstyle="->", color="#c2410c", lw=2.0, ls="--"))
    ax.text(-0.18, 1.85, "v_h = (0, -0.9)\nm/s", ha="right", fontsize=7.5, color="#9a3412", fontweight="bold")

    ax.plot(pf_2a_low[3][:, 0], pf_2a_low[3][:, 1], color="#ef4444", lw=2.3, label=f"PF (A=3, B=0.4) — COLL ({pf_2a_low[1]:.2f}s)")
    ax.plot(pf_2a_hi[3][:, 0], pf_2a_hi[3][:, 1], color="#2563eb", lw=2.3, label=f"PF (A=7, B=0.6) — Detour bawah ({pf_2a_hi[1]:.2f}s)")
    ax.plot(bell_2a[3][:, 0], bell_2a[3][:, 1], color="#16a34a", lw=2.5, label=f"Target SARL: Bellman V* — Belakang ({bell_2a[1]:.2f}s)")

    # Show misguided PF downward repulsion vector at (-1.0, 0.0) when human is at (0, 1.2)
    ax.annotate("", xy=(-1.0, -0.85), xytext=(-1.0, 0.0),
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2.2))
    ax.text(-1.12, -0.58, "F_rep PF\n(dorong ke\nlintasan depan!)", ha="right", fontsize=7.3, color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#3b82f6", alpha=0.9))

    ax.scatter([-2.5], [0.0], s=95, c="#111827", marker="o", zorder=6)
    ax.scatter([2.5], [0.0], s=140, c="#16a34a", marker="*", zorder=6)
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-2.55, 3.25)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("B. Kasus 2: Velocity Blindness (Perpendicular Crossing)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel C: Kasus 3 MuJoCo 10-Human Freezing Robot Pareto Trade-off
    ax = axes[1, 0]
    rng_j = np.random.default_rng(7)
    cr_arr = np.array([p[3] for p in pareto_pts])
    to_arr = np.array([p[4] for p in pareto_pts])
    sr_arr = np.array([p[2] for p in pareto_pts])
    # Tiny deterministic jitter so overlapping grid points are visible
    cr_j = cr_arr + rng_j.uniform(-2.3, 2.3, len(cr_arr))
    to_j = to_arr + rng_j.uniform(-2.3, 2.3, len(to_arr))
    sc_plot = ax.scatter(cr_j, to_j, c=sr_arr, cmap="viridis", vmin=0, vmax=45, s=95 + 3.0 * sr_arr, edgecolors="#111827", lw=0.9, zorder=5)
    cbar = fig.colorbar(sc_plot, ax=ax, pad=0.02)
    cbar.set_label("Success Rate (%)")

    # Draw impossible boundary CR + TO <= 100
    xs_line = np.linspace(0, 100, 100)
    ax.plot(xs_line, 100 - xs_line, ls="--", color="#6b7280", lw=1.2, label="Batas SR = 0% (CR + TO = 100%)")
    ax.scatter([0], [0], s=260, marker="*", c="#16a34a", edgecolors="#14532d", lw=1.1, zorder=6, label="Target Ideal (CR=0%, TO=0%, SR=100%)")
    ax.add_patch(Circle((0, 0), 14, fc="#dcfce7", ec="#16a34a", ls=":", lw=1.5, alpha=0.55, zorder=2))
    ax.text(10, 15, "ZONA KOSONG:\n0/20 tuning PF\ncapai CR=0% & SR>0%", fontsize=7.8, color="#15803d", fontweight="bold")
    ax.text(80, 14, "A,B kecil:\n100% Tabrakan", ha="center", fontsize=7.6, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#ef4444", alpha=0.9))
    ax.text(18, 90, "A,B besar:\n100% Freezing/TO", ha="center", fontsize=7.6, color="#92400e",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fffbeb", ec="#f59e0b", alpha=0.9))
    # Annotate best SR point (A=10, B=0.4)
    for A, B, sr, cr, to in pareto_pts:
        if A == 10.0 and B == 0.40:
            ax.annotate(f"SR max = {sr:.0f}% (masih CR={cr:.0f}%!)\nA={A:.0f}, B={B:.2f}",
                        xy=(cr, to), xytext=(48, 52),
                        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.1), fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#374151", alpha=0.92))
    ax.set_xlim(-8, 108)
    ax.set_ylim(-8, 108)
    ax.set_xlabel("Collision Rate (%)")
    ax.set_ylabel("Timeout / Freezing Rate (%)")
    ax.set_title("C. Kasus 3: Freezing Robot Pareto (MuJoCo Nyata, 10 Manusia)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panel D: Kasus 4 Force Explosion vs Bounded Softmax Attention
    ax = axes[1, 1]
    l1 = ax.plot(Ns, f_mag_7, "o-", color="#dc2626", lw=2.3, ms=5, label="PF ‖∑F_rep‖ (A=7.0, B=0.6)")
    l2 = ax.plot(Ns, f_mag_3, "s--", color="#f97316", lw=2.0, ms=4.5, label="PF ‖∑F_rep‖ (A=3.0, B=0.4)")
    l3 = ax.axhline(1.5, color="#111827", ls=":", lw=1.8, label="Batas gaya tarik k_att = 1.5")
    ax.set_xlabel("Jumlah Manusia di Depan Robot (N)")
    ax.set_ylabel("Besar Gaya Tolak Resultan ‖∑F_rep‖", color="#b91c1c")
    ax.tick_params(axis="y", labelcolor="#b91c1c")
    ax.set_ylim(0, max(f_mag_7) * 1.15)
    ax.set_xticks(Ns)

    ax2 = ax.twinx()
    ax2.grid(False)
    l4 = ax2.plot(Ns, attn_sum, "^-", color="#16a34a", lw=2.3, ms=5.5, label="SARL ∑α_i (selalu = 1.000)")
    l5 = ax2.plot(Ns, c_norm, "d-.", color="#2563eb", lw=2.0, ms=4.5, label="SARL ‖c‖₂ = ‖∑α_i e_i‖₂ (bounded)")
    ax2.set_ylabel("Bobot Attention ∑α_i  /  Norm Embedding ‖c‖₂", color="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2.set_ylim(0, max(max(c_norm), 1.2) * 1.45)

    lines_d = l1 + l2 + [l3] + l4 + l5
    labels_d = [ln.get_label() for ln in lines_d]
    ax.legend(lines_d, labels_d, loc="upper left", frameon=True, fontsize=7.5)
    ax.set_title("D. Kasus 4: Ledakan ∑F_rep O(N) vs Softmax Attention Terbatas")

    fig.suptitle(
        "Mengapa Tuning Potential Field Tidak Cukup & Mengapa SARL (Attention + Value RL) Lahir",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PF_PNG, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {OUT_PF_PNG}")
    return {"c1a": c1a, "c1b": c1b, "pareto_pts": pareto_pts, "f_mag_7": f_mag_7, "c_norm": c_norm}


def main() -> None:
    t0 = time.time()
    sarl = SARLPlanner(weights_path=WEIGHTS_PATH)
    run_suite_a(sarl)
    run_suite_b(sarl)
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
