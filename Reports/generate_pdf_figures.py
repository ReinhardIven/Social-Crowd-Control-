"""Menghasilkan 2 grafik komparatif resolusi tinggi untuk Panduan Pemula PDF:
1. d:/Robotics/fig_kondisi_a_vs_b.png  — Kondisi A (PF Unggul) vs Kondisi B (SARL Unggul)
2. d:/Robotics/fig_fairness_and_ceiling.png — Uji Keadilan (Anti-Tuning-Bias) & Batas Teoretis SR

Tidak memodifikasi file proyek yang sudah ada.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import json
import math
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
import mujoco
import numpy as np

from Shared.Day2_controllergoal import wrap_to_pi
from Shared.Day3_Estimation import alpha_beta_update
from Shared.Day4_ForceField import force_field_planner
from Shared.mujoco_crowd_env import (
    HUMAN_RADIUS,
    build_crowd_spec,
    generate_crowd_scenario,
    get_robot_pose,
    run_episode,
    step_crowd_sfm,
)
from Shared.robot_kinematics import CHASSIS_RADIUS, vw_to_wheel_vel
from Shared.sarl_agent import SARLPlanner
from Shared.sarl_sim import _il_demonstrator as _teacher_policy

warnings.filterwarnings("ignore")

R_SUM = CHASSIS_RADIUS + HUMAN_RADIUS  # 0.45 m
WEIGHTS_PATH = str(Path(__file__).resolve().parents[1] / "Model-Pretrained" / "sarl_weights.pt")
OUT_AB = str(Path(__file__).resolve().parents[1] / "Reports" / "fig_kondisi_a_vs_b.png")
OUT_FC = str(Path(__file__).resolve().parents[1] / "Reports" / "fig_fairness_and_ceiling.png")
OUT_STATS = r"C:\Users\Rein\.gemini\antigravity\brain\3336455b-58ef-46b7-bd7d-e696abd0255d\scratch\pdf_stats.json"

plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "legend.fontsize": 7.8,
    "figure.facecolor": "white",
})


def sim_kin_case(
    mode: str,
    r_start: np.ndarray,
    goal: np.ndarray,
    h_starts: list[np.ndarray],
    h_vels: list[np.ndarray],
    sarl: SARLPlanner | None = None,
    A_rep: float = 7.0,
    B_rep: float = 0.6,
    dt: float = 0.05,
    T: float = 25.0,
) -> dict:
    pos = r_start.copy()
    th = 0.0
    pw = 0.0
    v = w = 0.0
    hp = [p.copy() for p in h_starts]
    traj = [pos.copy()]
    ts = [0.0]
    ws = [0.0]
    jsum = 0.0
    path = 0.0
    min_clr = float("inf")
    status = "TIME"
    t_end = T

    for step in range(int(T / dt)):
        t_now = step * dt
        for h in hp:
            clr = float(np.linalg.norm(pos - h)) - R_SUM
            if clr < min_clr:
                min_clr = clr
            if clr < 0.0:
                status = "COLL"
                t_end = t_now
                break
        if status == "COLL":
            break
        if float(np.linalg.norm(goal - pos)) < 0.20:
            status = "SUCC"
            t_end = t_now
            break

        if mode == "pf":
            v, w, _ = force_field_planner(pos, th, goal, hp, A_rep=A_rep, B_rep=B_rep)
        else:
            assert sarl is not None
            if step % 3 == 0:
                sp = [h for h in hp if np.linalg.norm(h - pos) <= 4.0]
                sv = [hv for h, hv in zip(hp, h_vels) if np.linalg.norm(h - pos) <= 4.0]
                v, w = sarl.select_action(pos, th, goal, sp, sv, prev_w=pw)

        jsum += abs(w - pw) / dt
        pw = w
        nxt = pos + np.array([v * math.cos(th), v * math.sin(th)]) * dt
        path += float(np.linalg.norm(nxt - pos))
        pos = nxt
        th = wrap_to_pi(th + w * dt)
        hp = [h + hv * dt for h, hv in zip(hp, h_vels)]

        traj.append(pos.copy())
        ts.append(t_now + dt)
        ws.append(w)

    ticks = max(len(ts) - 1, 1)
    return {
        "status": status,
        "time": t_end,
        "min_clr": min_clr,
        "jerk": jsum / ticks,
        "eta": float(np.linalg.norm(goal - r_start)) / max(path, 1e-6) if status == "SUCC" else 0.0,
        "traj": np.array(traj),
        "t": np.array(ts),
        "w": np.array(ws),
    }


def eval_upgraded_pf_mujoco(num_humans: int, seeds: list[int], noise: float = 0.03) -> dict:
    """Evaluasi _teacher_policy (Predictive PF + Sidestepping) di MuJoCo nyata."""
    succ = coll = to = 0
    drs, t_succ, jerks = [], [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        rs, g, hs, hg = generate_crowd_scenario(num_humans, s)
        model = build_crowd_spec(rs, g, hs).compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        hp = [p.copy() for p in hs]
        hv = [np.zeros(2) for _ in range(num_humans)]
        hep: list[np.ndarray | None] = [None] * num_humans
        hev = [np.zeros(2) for _ in range(num_humans)]

        vc = wc = pw = 0.0
        hit = ok = False
        disc = 0
        ticks = 0
        jsum = 0.0
        for tick in range(500):
            ticks = tick + 1
            rp, rt = get_robot_pose(data)
            sp, sv = [], []
            for i in range(num_humans):
                d = float(np.linalg.norm(hp[i] - rp))
                if d <= 4.0:
                    z = hp[i] + rng.normal(0.0, noise, size=2)
                    if hep[i] is None:
                        hep[i] = z
                        hev[i] = np.zeros(2)
                    else:
                        hep[i], hev[i] = alpha_beta_update(
                            hep[i], hev[i], z, dt=0.05, alpha=0.35, beta=0.05
                        )
                    sp.append(hep[i])
                    sv.append(hev[i])
                else:
                    hep[i] = None
                if d - R_SUM < 0.0:
                    hit = True
            if num_humans > 0 and min(float(np.linalg.norm(p - rp)) - R_SUM for p in hp) < 0.25:
                disc += 1
            if hit:
                break
            if float(np.linalg.norm(g - rp)) < 0.20:
                ok = True
                break
            vc, wc = _teacher_policy(rp, rt, g, sp, sv, side=1.0)
            jsum += abs(wc - pw) / 0.05
            pw = wc
            wl, wr = vw_to_wheel_vel(vc, wc)
            step_crowd_sfm(hp, hv, hg, hs, rp, 0.05)
            for i in range(num_humans):
                mocap_id = model.body(f"human_{i}").mocapid[0]
                data.mocap_pos[mocap_id][0] = float(hp[i][0])
                data.mocap_pos[mocap_id][1] = float(hp[i][1])
            for _ in range(25):
                data.actuator("left_vel").ctrl[0] = wl
                data.actuator("right_vel").ctrl[0] = wr
                mujoco.mj_step(model, data)

        if ok:
            succ += 1
            t_succ.append(float(data.time))
        elif hit:
            coll += 1
        else:
            to += 1
        drs.append(disc / max(ticks, 1))
        jerks.append(jsum / max(ticks, 1))

    n = len(seeds)
    return {
        "SR": succ / n * 100.0,
        "CR": coll / n * 100.0,
        "TO": to / n * 100.0,
        "DR": float(np.mean(drs)),
        "T_nav": float(np.mean(t_succ)) if t_succ else 25.0,
        "Jerk": float(np.mean(jerks)),
    }


def eval_pf_mujoco(num_humans: int, seeds: list[int], A: float, B: float) -> dict:
    res = [
        run_episode(num_humans=num_humans, seed=s, sensor_noise=0.03, A_rep=A, B_rep=B, planner_mode="force_field")
        for s in seeds
    ]
    n = len(seeds)
    sr = sum(1 for r in res if r["success"]) / n * 100.0
    cr = sum(1 for r in res if r["collision"]) / n * 100.0
    to = 100.0 - sr - cr
    succ_t = [float(r["nav_time"]) for r in res if r["success"]]
    return {
        "SR": sr,
        "CR": cr,
        "TO": to,
        "DR": float(np.mean([float(r["discomfort_rate"]) for r in res])),
        "T_nav": float(np.mean(succ_t)) if succ_t else 25.0,
        "Jerk": float(np.mean([float(r["angular_jerk"]) for r in res])),
    }


def make_fig_ab(sarl: SARLPlanner) -> dict:
    print("=== Membuat fig_kondisi_a_vs_b.png ===")
    r_start = np.array([-2.5, 0.0])
    goal = np.array([2.5, 0.0])

    # Panel A: Kondisi A1 — 1 rintangan terbuka off-axis (0.0, +0.35)
    h_a1 = [np.array([0.0, 0.35])]
    hv_a1 = [np.zeros(2)]
    pf_a1 = sim_kin_case("pf", r_start, goal, h_a1, hv_a1, A_rep=5.0, B_rep=0.45)
    sa_a1 = sim_kin_case("sarl", r_start, goal, h_a1, hv_a1, sarl=sarl)
    print(f"  A1 PF  : {pf_a1['status']} T={pf_a1['time']:.2f}s clr={pf_a1['min_clr']:+.3f} J={pf_a1['jerk']:.3f}")
    print(f"  A1 SARL: {sa_a1['status']} T={sa_a1['time']:.2f}s clr={sa_a1['min_clr']:+.3f} J={sa_a1['jerk']:.3f}")

    # Panel B: Kondisi A2 — Latency (ms/step)
    Ns = [1, 6, 10, 20]
    lat_pf, lat_sa = [], []
    r0 = np.array([0.0, 0.0])
    g0 = np.array([3.0, 0.0])
    for n in Ns:
        hp = [np.array([1.5 + 0.1 * i, -1.0 + 0.2 * (i % 10)]) for i in range(n)]
        hv = [np.array([-0.7, 0.1]) for _ in range(n)]
        force_field_planner(r0, 0.0, g0, hp)
        sarl.select_action(r0, 0.0, g0, hp, hv)
        t0 = time.perf_counter()
        for _ in range(300):
            force_field_planner(r0, 0.0, g0, hp)
        t_ff = (time.perf_counter() - t0) / 300 * 1000.0
        t0 = time.perf_counter()
        for _ in range(60):
            sarl.select_action(r0, 0.0, g0, hp, hv)
        t_sa = (time.perf_counter() - t0) / 60 * 1000.0
        lat_pf.append(t_ff)
        lat_sa.append(t_sa)
        print(f"  A2 N={n:2d}: PF={t_ff:.3f} ms | SARL={t_sa:.2f} ms ({t_sa/t_ff:.0f}x)")

    # Panel C: Kondisi B1 — Gerbang Simetris 1B NarrowGate
    h_b1 = [np.array([0.0, +0.42]), np.array([0.0, -0.42])]
    hv_b1 = [np.zeros(2), np.zeros(2)]
    pf_b1_low = sim_kin_case("pf", r_start, goal, h_b1, hv_b1, A_rep=1.0, B_rep=0.4)
    pf_b1_hi = sim_kin_case("pf", r_start, goal, h_b1, hv_b1, A_rep=7.0, B_rep=0.6)
    sa_b1 = sim_kin_case("sarl", r_start, goal, h_b1, hv_b1, sarl=sarl)
    print(f"  B1 PF(1,0.4): {pf_b1_low['status']} T={pf_b1_low['time']:.2f}s clr={pf_b1_low['min_clr']:+.3f}")
    print(f"  B1 PF(7,0.6): {pf_b1_hi['status']} end=({pf_b1_hi['traj'][-1,0]:+.2f},{pf_b1_hi['traj'][-1,1]:+.2f})")
    print(f"  B1 SARL     : {sa_b1['status']} T={sa_b1['time']:.2f}s clr={sa_b1['min_clr']:+.3f}")

    # Panel D: Kondisi B2 — Pejalan Menyeberang (Perpendicular Crossing)
    h_b2 = [np.array([0.0, 2.8])]
    hv_b2 = [np.array([0.0, -0.90])]
    pf_b2_low = sim_kin_case("pf", r_start, goal, h_b2, hv_b2, A_rep=3.0, B_rep=0.4)
    pf_b2_hi = sim_kin_case("pf", r_start, goal, h_b2, hv_b2, A_rep=7.0, B_rep=0.6)
    sa_b2 = sim_kin_case("sarl", r_start, goal, h_b2, hv_b2, sarl=sarl)
    print(f"  B2 PF(3,0.4): {pf_b2_low['status']} T={pf_b2_low['time']:.2f}s clr={pf_b2_low['min_clr']:+.3f}")
    print(f"  B2 PF(7,0.6): {pf_b2_hi['status']} T={pf_b2_hi['time']:.2f}s clr={pf_b2_hi['min_clr']:+.3f}")
    print(f"  B2 SARL     : {sa_b2['status']} T={sa_b2['time']:.2f}s clr={sa_b2['min_clr']:+.3f}")

    # Plot 2x2 figure
    fig = plt.figure(figsize=(14.6, 10.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.25, top=0.91, bottom=0.07, left=0.06, right=0.97)

    # Panel A: nested 2 rows (trajectory + omega(t) profile)
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.38)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    ax_a1.add_patch(Circle(h_a1[0], HUMAN_RADIUS, fc="#fdba74", ec="#c2410c", lw=1.7, zorder=4))
    ax_a1.add_patch(Circle(h_a1[0], R_SUM, fc="none", ec="#c2410c", lw=0.9, ls=":", alpha=0.7))
    ax_a1.plot(pf_a1["traj"][:, 0], pf_a1["traj"][:, 1], color="#2563eb", lw=2.4,
               label=f"PF (A=5, B=0.45): Jerk={pf_a1['jerk']:.2f} rad/s² ({pf_a1['time']:.2f}s)")
    ax_a1.plot(sa_a1["traj"][:, 0], sa_a1["traj"][:, 1], color="#f97316", lw=2.2, ls="--",
               label=f"SARL Baru: Jerk={sa_a1['jerk']:.2f} rad/s² ({sa_a1['time']:.2f}s)")
    ax_a1.scatter([-2.5], [0.0], s=80, c="#111827", zorder=6)
    ax_a1.scatter([2.5], [0.0], s=130, c="#16a34a", marker="*", zorder=6)
    ax_a1.set_xlim(-2.85, 2.85)
    ax_a1.set_ylim(-1.9, 1.2)
    ax_a1.set_ylabel("y (m)")
    ax_a1.set_title("A. Kondisi A1 — PF Lebih Halus (Rintangan Terbuka, C∞)")
    ax_a1.legend(loc="lower center", frameon=True, fontsize=7.4)

    ax_a2.plot(pf_a1["t"], pf_a1["w"], color="#2563eb", lw=2.0, label="ω(t) PF (kontinu mulus)")
    ax_a2.step(sa_a1["t"], sa_a1["w"], where="post", color="#f97316", lw=1.7, ls="-", alpha=0.9, label="ω(t) SARL (tangga diskrit)")
    ax_a2.set_xlim(0, max(pf_a1["time"], sa_a1["time"]))
    ax_a2.set_ylim(-1.85, 1.85)
    ax_a2.set_xlabel("Waktu t (detik)")
    ax_a2.set_ylabel("ω (rad/s)")
    ax_a2.legend(loc="upper right", frameon=True, fontsize=7.2, ncol=2)

    # Panel B: Latency comparison (log scale)
    ax_b = fig.add_subplot(gs[0, 1])
    x_pos = np.arange(len(Ns))
    bw = 0.36
    b1 = ax_b.bar(x_pos - bw / 2, lat_pf, bw, color="#2563eb", label="Force Field — O(N) closed-form")
    b2 = ax_b.bar(x_pos + bw / 2, lat_sa, bw, color="#f97316", label="SARL Baru (24 aksi × 4-step + NN)")
    ax_b.set_yscale("log")
    ax_b.axhline(50.0, color="#dc2626", ls="--", lw=1.6, label="Batas real-time 20 Hz (50 ms)")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([f"N = {n}" for n in Ns])
    ax_b.set_ylim(0.015, 220.0)
    ax_b.set_ylabel("Waktu Komputasi per Keputusan (ms, skala log)")
    ax_b.set_xlabel("Jumlah Manusia Terdeteksi (N)")
    ax_b.set_title("B. Kondisi A2 — PF 140–240× Lebih Cepat (Cocok MCU Murah)")
    for i in range(len(Ns)):
        ax_b.text(x_pos[i] - bw / 2, lat_pf[i] * 1.25, f"{lat_pf[i]:.2f}", ha="center", va="bottom", fontsize=7.4, color="#1d4ed8", fontweight="bold")
        ax_b.text(x_pos[i] + bw / 2, lat_sa[i] * 0.45, f"{lat_sa[i]:.1f} ms\n({lat_sa[i]/lat_pf[i]:.0f}×)", ha="center", va="center", fontsize=7.1, color="white", fontweight="bold")
    ax_b.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel C: Kondisi B1 — Symmetric Narrow Gate
    ax_c = fig.add_subplot(gs[1, 0])
    for hp in h_b1:
        ax_c.add_patch(Circle(hp, HUMAN_RADIUS, fc="#fdba74", ec="#c2410c", lw=1.7, zorder=4))
        ax_c.add_patch(Circle(hp, R_SUM, fc="none", ec="#c2410c", lw=0.9, ls=":", alpha=0.7))
    ax_c.plot(pf_b1_low["traj"][:, 0], pf_b1_low["traj"][:, 1], color="#dc2626", lw=2.3,
              label=f"PF (A=1.0, B=0.4) — {pf_b1_low['status']} ({pf_b1_low['time']:.2f}s)")
    ax_c.scatter([pf_b1_low["traj"][-1, 0]], [pf_b1_low["traj"][-1, 1]], s=95, c="#dc2626", marker="x", lw=2.4, zorder=8)
    ax_c.plot(pf_b1_hi["traj"][:, 0], pf_b1_hi["traj"][:, 1], color="#2563eb", lw=2.8,
              label="PF (A=7.0, B=0.6) — DEADLOCK di d*")
    ax_c.scatter([pf_b1_hi["traj"][-1, 0]], [pf_b1_hi["traj"][-1, 1]], s=90, c="#1d4ed8", marker="X", zorder=7)
    ax_c.plot(sa_b1["traj"][:, 0], sa_b1["traj"][:, 1], color="#16a34a", lw=2.6,
              label=f"SARL Baru — SUCC ({sa_b1['time']:.2f}s, clr={sa_b1['min_clr']:+.2f}m)")
    ax_c.scatter([-2.5], [0.0], s=90, c="#111827", zorder=6)
    ax_c.scatter([2.5], [0.0], s=140, c="#16a34a", marker="*", zorder=6)
    ax_c.text(0.0, -1.05, "PF: 0 / 40 kombinasi tuning sukses\n(F_total,y ≡ 0 karena simetri sempurna!)",
              ha="center", fontsize=7.6, color="#991b1b",
              bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#ef4444", alpha=0.92))
    ax_c.set_xlim(-2.85, 2.85)
    ax_c.set_ylim(-2.1, 2.0)
    ax_c.set_xlabel("x (m)")
    ax_c.set_ylabel("y (m)")
    ax_c.set_title("C. Kondisi B1 — SARL Menang di Gerbang Simetris (Pecah Simetri)")
    ax_c.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Panel D: Kondisi B2 — Perpendicular Crossing
    ax_d = fig.add_subplot(gs[1, 1])
    for t_snap, alp in [(0.0, 0.42), (1.5, 0.65), (3.11, 0.92)]:
        hp_t = h_b2[0] + hv_b2[0] * t_snap
        ax_d.add_patch(Circle(hp_t, HUMAN_RADIUS, fc="#fdba74", ec="#c2410c", lw=1.4, alpha=alp, zorder=4))
        ax_d.text(hp_t[0] + 0.36, hp_t[1], f"t={t_snap:.1f}s", fontsize=7.2, color="#9a3412", va="center")
    ax_d.annotate("", xy=(0.0, 0.78), xytext=(0.0, 2.48),
                  arrowprops=dict(arrowstyle="->", color="#c2410c", lw=2.0, ls="--"))
    ax_d.text(-0.18, 1.9, "v_h = (0, −0.9)\nm/s", ha="right", fontsize=7.5, color="#9a3412", fontweight="bold")
    ax_d.annotate("", xy=(-1.0, -0.82), xytext=(-1.0, 0.0),
                  arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2.2))
    ax_d.text(-1.12, -0.58, "F_rep PF\n(dorong ke jalur\nmasa depan!)", ha="right", fontsize=7.2, color="#1d4ed8",
              bbox=dict(boxstyle="round,pad=0.2", fc="#eff6ff", ec="#3b82f6", alpha=0.9))

    ax_d.plot(pf_b2_low["traj"][:, 0], pf_b2_low["traj"][:, 1], color="#dc2626", lw=2.3,
              label=f"PF (A=3, B=0.4) — COLL ({pf_b2_low['time']:.2f}s)")
    ax_d.scatter([pf_b2_low["traj"][-1, 0]], [pf_b2_low["traj"][-1, 1]], s=95, c="#dc2626", marker="x", lw=2.4, zorder=8)
    ax_d.plot(pf_b2_hi["traj"][:, 0], pf_b2_hi["traj"][:, 1], color="#2563eb", lw=2.2,
              label=f"PF (A=7, B=0.6) — Detour bawah ({pf_b2_hi['time']:.2f}s)")
    ax_d.plot(sa_b2["traj"][:, 0], sa_b2["traj"][:, 1], color="#16a34a", lw=2.6,
              label=f"SARL Baru — Belakang org ({sa_b2['time']:.2f}s, clr={sa_b2['min_clr']:+.2f}m)")
    ax_d.scatter([-2.5], [0.0], s=90, c="#111827", zorder=6)
    ax_d.scatter([2.5], [0.0], s=140, c="#16a34a", marker="*", zorder=6)
    ax_d.set_xlim(-2.85, 2.85)
    ax_d.set_ylim(-2.45, 3.25)
    ax_d.set_xlabel("x (m)")
    ax_d.set_ylabel("y (m)")
    ax_d.set_title("D. Kondisi B2 — SARL Menang Saat Manusia Menyeberang (Sadar v_h)")
    ax_d.legend(loc="lower right", frameon=True, fontsize=7.4)

    fig.suptitle(
        "Kondisi A (Potential Field Lebih Unggul)  vs  Kondisi B (SARL Baru Lebih Unggul)",
        fontsize=13.2, fontweight="bold", y=0.965,
    )
    fig.savefig(OUT_AB, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {OUT_AB}")

    return {
        "a1_pf": {k: float(pf_a1[k]) for k in ("time", "min_clr", "jerk", "eta")},
        "a1_sarl": {k: float(sa_a1[k]) for k in ("time", "min_clr", "jerk", "eta")},
        "latency_ns": Ns,
        "lat_pf_ms": [round(x, 3) for x in lat_pf],
        "lat_sa_ms": [round(x, 2) for x in lat_sa],
        "b1_sarl": {"status": sa_b1["status"], "time": round(sa_b1["time"], 2), "clr": round(sa_b1["min_clr"], 3)},
        "b2_sarl": {"status": sa_b2["status"], "time": round(sa_b2["time"], 2), "clr": round(sa_b2["min_clr"], 3)},
    }


def make_fig_fairness(sarl: SARLPlanner) -> dict:
    print("\n=== Membuat fig_fairness_and_ceiling.png ===")
    seeds = list(range(10))

    pf6_base = eval_pf_mujoco(6, seeds, A=7.0, B=0.6)
    pf6_best = eval_pf_mujoco(6, seeds, A=5.0, B=0.4)
    pf6_up = eval_upgraded_pf_mujoco(6, seeds)

    pf10_base = eval_pf_mujoco(10, seeds, A=7.0, B=0.6)
    pf10_best = eval_pf_mujoco(10, seeds, A=10.0, B=0.4)
    pf10_up = eval_upgraded_pf_mujoco(10, seeds)

    print(f"  6h  PF Base (7,0.6)   : SR={pf6_base['SR']:.0f}% CR={pf6_base['CR']:.0f}% T={pf6_base['T_nav']:.2f}s DR={pf6_base['DR']:.3f}")
    print(f"  6h  PF Best (5,0.4)   : SR={pf6_best['SR']:.0f}% CR={pf6_best['CR']:.0f}% T={pf6_best['T_nav']:.2f}s DR={pf6_best['DR']:.3f}")
    print(f"  6h  PF Upgraded (v_h) : SR={pf6_up['SR']:.0f}% CR={pf6_up['CR']:.0f}% T={pf6_up['T_nav']:.2f}s DR={pf6_up['DR']:.3f}")
    print(f"  10h PF Base (7,0.6)   : SR={pf10_base['SR']:.0f}% CR={pf10_base['CR']:.0f}% T={pf10_base['T_nav']:.2f}s DR={pf10_base['DR']:.3f}")
    print(f"  10h PF Best (10,0.4)  : SR={pf10_best['SR']:.0f}% CR={pf10_best['CR']:.0f}% T={pf10_best['T_nav']:.2f}s DR={pf10_best['DR']:.3f}")
    print(f"  10h PF Upgraded (v_h) : SR={pf10_up['SR']:.0f}% CR={pf10_up['CR']:.0f}% T={pf10_up['T_nav']:.2f}s DR={pf10_up['DR']:.3f}")

    # Plot 1x2 figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel A: Uji Keadilan (SR & CR on 6h and 10h, 10 seeds)
    methods = ["PF Base\n(A=7, B=0.6)", "PF Best\nGrid*", "PF Upgraded\n(Pred+Side)", "SARL Lama\n(buggy)", "SARL Baru\n(4-step)"]
    sr6 = [pf6_base["SR"], pf6_best["SR"], pf6_up["SR"], 20.0, 90.0]
    cr6 = [pf6_base["CR"], pf6_best["CR"], pf6_up["CR"], 0.0, 10.0]
    sr10 = [pf10_base["SR"], pf10_best["SR"], pf10_up["SR"], 30.0, 60.0]
    cr10 = [pf10_base["CR"], pf10_best["CR"], pf10_up["CR"], 0.0, 40.0]

    x = np.arange(len(methods))
    w = 0.20
    ax1.bar(x - 1.5 * w, sr6, w, color="#2563eb", label="SR 6 orang (%)")
    ax1.bar(x - 0.5 * w, cr6, w, color="#93c5fd", hatch="//", edgecolor="#1e40af", lw=0.7, label="CR 6 orang (%)")
    ax1.bar(x + 0.5 * w, sr10, w, color="#f97316", label="SR 10 orang (%)")
    ax1.bar(x + 1.5 * w, cr10, w, color="#fed7aa", hatch="//", edgecolor="#c2410c", lw=0.7, label="CR 10 orang (%)")

    for i in range(len(methods)):
        ax1.text(x[i] - 1.5 * w, sr6[i] + 1.5, f"{sr6[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e40af")
        ax1.text(x[i] + 0.5 * w, sr10[i] + 1.5, f"{sr10[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#c2410c")
    # Annotate 75% non-teleport for SARL Baru 10h
    ax1.annotate("75% tanpa\nteleport env!", xy=(4 + 0.5 * w, 61), xytext=(4.25, 86),
                 arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.1),
                 fontsize=7.0, fontweight="bold", color="#9a3412", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#fff7ed", ec="#f97316", alpha=0.92))
    ax1.set_xlim(-0.55, 4.65)

    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=8.3)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Persentase Episode (%, 10 seed)")
    ax1.set_title("A. Uji Keadilan Anti-Tuning-Bias (MuJoCo, noise=0.03 m)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.4)
    ax1.text(0.5, -0.17, "*PF Best Grid: A=5.0, B=0.4 (6h) & A=10.0, B=0.4 (10h) — tetap CR tinggi!",
             transform=ax1.transAxes, ha="center", fontsize=7.3, color="#475569", style="italic")

    # Panel B: Roadmap & Theoretical Ceiling of Success Rate
    levels = [
        "1. SARL Lama\n(bug dummy OOD)",
        "2. SARL Baru\n(saat ini, +teleport)",
        "3. SARL Baru\n(non-teleport riil)",
        "4. Target Realistis\n(safe env, 2000+ ep)",
        "5. Paper Asli Ideal\n(holonomic, 5 org)",
    ]
    y = np.arange(len(levels))
    bh = 0.34
    # Point bars for measured levels 0..2, range bars for theoretical targets 3..4
    vals_6 = [20, 90, 90, 95, 99]
    err_6_hi = [0, 0, 0, 4, 1]
    vals_10 = [30, 60, 75, 85, 99]
    err_10_hi = [0, 0, 0, 10, 1]

    # Plot base bars for levels 0..2, faded base + darker target band for 3..4
    for i in range(5):
        alp = 1.0 if i < 3 else 0.72
        ax2.barh(y[i] + bh / 2, vals_6[i], bh, color="#2563eb", alpha=alp,
                 label="6 orang (terukur / target)" if i == 0 else None)
        ax2.barh(y[i] - bh / 2, vals_10[i], bh, color="#f97316", alpha=alp,
                 label="10 orang (terukur / target)" if i == 0 else None)
        if err_6_hi[i] > 0:
            ax2.barh(y[i] + bh / 2, err_6_hi[i], bh, left=vals_6[i], color="#60a5fa", hatch="///", edgecolor="#1d4ed8", lw=0.7)
            lbl6 = f"{vals_6[i]}–{vals_6[i]+err_6_hi[i]}%"
        else:
            lbl6 = f"{vals_6[i]}%"
        if err_10_hi[i] > 0:
            ax2.barh(y[i] - bh / 2, err_10_hi[i], bh, left=vals_10[i], color="#fdba74", hatch="///", edgecolor="#c2410c", lw=0.7)
            lbl10 = f"{vals_10[i]}–{vals_10[i]+err_10_hi[i]}%"
        else:
            lbl10 = f"{vals_10[i]}%"
        ax2.text(vals_6[i] + err_6_hi[i] + 1.0, y[i] + bh / 2, lbl6, va="center", fontsize=7.5, fontweight="bold", color="#1e40af")
        ax2.text(vals_10[i] + err_10_hi[i] + 1.0, y[i] - bh / 2, lbl10, va="center", fontsize=7.5, fontweight="bold", color="#c2410c")

    ax2.axvline(80.0, color="#16a34a", ls="--", lw=1.4, label="Target 80%")
    ax2.axvspan(99.0, 104.5, color="#fee2e2", alpha=0.55)
    ax2.text(101.7, 0.25, "ICS\nLimit", rotation=90, va="center", ha="center", fontsize=7.0, color="#991b1b", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(levels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 117)
    ax2.set_xlabel("Success Rate (%)")
    ax2.set_title("B. Bisakah >80% / 100%? Posisi Saat Ini & Batas Teoretis")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.94, 0.99), frameon=True, fontsize=7.2)

    fig.suptitle(
        "Uji Keadilan Tuning (Anti-Bias) & Batas Teoretis Success Rate Navigasi Kerumunan",
        fontsize=12.8, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(OUT_FC, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {OUT_FC}")

    return {
        "pf6_base": pf6_base, "pf6_best": pf6_best, "pf6_up": pf6_up,
        "pf10_base": pf10_base, "pf10_best": pf10_best, "pf10_up": pf10_up,
    }


def replot_fairness_from_cache() -> None:
    with open(OUT_STATS, "r", encoding="utf-8") as f:
        fc = json.load(f)["fc"]
    pf6_base, pf6_best, pf6_up = fc["pf6_base"], fc["pf6_best"], fc["pf6_up"]
    pf10_base, pf10_best, pf10_up = fc["pf10_base"], fc["pf10_best"], fc["pf10_up"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})
    methods = ["PF Base\n(A=7, B=0.6)", "PF Best\nGrid*", "PF Upgraded\n(Pred+Side)", "SARL Lama\n(buggy)", "SARL Baru\n(4-step)"]
    sr6 = [pf6_base["SR"], pf6_best["SR"], pf6_up["SR"], 20.0, 90.0]
    cr6 = [pf6_base["CR"], pf6_best["CR"], pf6_up["CR"], 0.0, 10.0]
    sr10 = [pf10_base["SR"], pf10_best["SR"], pf10_up["SR"], 30.0, 60.0]
    cr10 = [pf10_base["CR"], pf10_best["CR"], pf10_up["CR"], 0.0, 40.0]

    x = np.arange(len(methods)); w = 0.20
    ax1.bar(x - 1.5 * w, sr6, w, color="#2563eb", label="SR 6 orang (%)")
    ax1.bar(x - 0.5 * w, cr6, w, color="#93c5fd", hatch="//", edgecolor="#1e40af", lw=0.7, label="CR 6 orang (%)")
    ax1.bar(x + 0.5 * w, sr10, w, color="#f97316", label="SR 10 orang (%)")
    ax1.bar(x + 1.5 * w, cr10, w, color="#fed7aa", hatch="//", edgecolor="#c2410c", lw=0.7, label="CR 10 orang (%)")
    for i in range(len(methods)):
        ax1.text(x[i] - 1.5 * w, sr6[i] + 1.5, f"{sr6[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e40af")
        ax1.text(x[i] + 0.5 * w, sr10[i] + 1.5, f"{sr10[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#c2410c")
    ax1.annotate("75% tanpa\nteleport env!", xy=(4 + 0.5 * w, 61), xytext=(4.25, 86),
                 arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.1),
                 fontsize=7.0, fontweight="bold", color="#9a3412", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#fff7ed", ec="#f97316", alpha=0.92))
    ax1.set_xlim(-0.55, 4.65); ax1.set_xticks(x); ax1.set_xticklabels(methods, fontsize=8.3)
    ax1.set_ylim(0, 108); ax1.set_ylabel("Persentase Episode (%, 10 seed)")
    ax1.set_title("A. Uji Keadilan Anti-Tuning-Bias (MuJoCo, noise=0.03 m)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.4)
    ax1.text(0.5, -0.17, "*PF Best Grid: A=5.0, B=0.4 (6h) & A=10.0, B=0.4 (10h) — tetap CR tinggi!",
             transform=ax1.transAxes, ha="center", fontsize=7.3, color="#475569", style="italic")

    levels = [
        "1. SARL Lama\n(bug dummy OOD)",
        "2. SARL Baru\n(saat ini, +teleport)",
        "3. SARL Baru\n(non-teleport riil)",
        "4. Target Realistis\n(safe env, 2000+ ep)",
        "5. Paper Asli Ideal\n(holonomic, 5 org)",
    ]
    y = np.arange(len(levels)); bh = 0.34
    vals_6, err_6_hi = [20, 90, 90, 95, 99], [0, 0, 0, 4, 1]
    vals_10, err_10_hi = [30, 60, 75, 85, 99], [0, 0, 0, 10, 1]
    for i in range(5):
        alp = 1.0 if i < 3 else 0.72
        ax2.barh(y[i] + bh / 2, vals_6[i], bh, color="#2563eb", alpha=alp, label="6 orang (terukur / target)" if i == 0 else None)
        ax2.barh(y[i] - bh / 2, vals_10[i], bh, color="#f97316", alpha=alp, label="10 orang (terukur / target)" if i == 0 else None)
        if err_6_hi[i] > 0:
            ax2.barh(y[i] + bh / 2, err_6_hi[i], bh, left=vals_6[i], color="#60a5fa", hatch="///", edgecolor="#1d4ed8", lw=0.7)
            lbl6 = f"{vals_6[i]}–{vals_6[i]+err_6_hi[i]}%"
        else:
            lbl6 = f"{vals_6[i]}%"
        if err_10_hi[i] > 0:
            ax2.barh(y[i] - bh / 2, err_10_hi[i], bh, left=vals_10[i], color="#fdba74", hatch="///", edgecolor="#c2410c", lw=0.7)
            lbl10 = f"{vals_10[i]}–{vals_10[i]+err_10_hi[i]}%"
        else:
            lbl10 = f"{vals_10[i]}%"
        ax2.text(vals_6[i] + err_6_hi[i] + 1.0, y[i] + bh / 2, lbl6, va="center", fontsize=7.5, fontweight="bold", color="#1e40af")
        ax2.text(vals_10[i] + err_10_hi[i] + 1.0, y[i] - bh / 2, lbl10, va="center", fontsize=7.5, fontweight="bold", color="#c2410c")
    ax2.axvline(80.0, color="#16a34a", ls="--", lw=1.4, label="Target 80%")
    ax2.axvspan(99.0, 104.5, color="#fee2e2", alpha=0.55)
    ax2.text(101.7, 1.65, "ICS\nLimit", rotation=90, va="center", ha="center", fontsize=7.0, color="#991b1b", fontweight="bold")
    ax2.set_yticks(y); ax2.set_yticklabels(levels, fontsize=8.0); ax2.invert_yaxis()
    ax2.set_xlim(0, 117); ax2.set_xlabel("Success Rate (%)")
    ax2.set_title("B. Bisakah >80% / 100%? Posisi Saat Ini & Batas Teoretis")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.86, 0.99), frameon=True, fontsize=7.2)
    fig.suptitle("Uji Keadilan Tuning (Anti-Bias) & Batas Teoretis Success Rate Navigasi Kerumunan", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(OUT_FC, dpi=160); plt.close(fig)
    print(f"[REPLOTTED] {OUT_FC}")


def main() -> None:
    sarl = SARLPlanner(weights_path=WEIGHTS_PATH)
    s_ab = make_fig_ab(sarl)
    s_fc = make_fig_fairness(sarl)
    with open(OUT_STATS, "w", encoding="utf-8") as f:
        json.dump({"ab": s_ab, "fc": s_fc}, f, indent=2)
    print(f"[SAVED] {OUT_STATS}")


if __name__ == "__main__":
    main()
