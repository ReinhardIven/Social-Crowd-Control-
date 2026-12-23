"""Evaluasi Zero-Leakage Apple-to-Apple (Non-Holonomic, 10 Manusia):
PF Original vs PF Classic Tuned vs PF Fair-Info Tuned vs SARL.

- Tuning/seleksi model (baik grid-search PF maupun checkpoint SARL) hanya memakai
  VALIDATION SPLIT: seeds 100..109 (10 seed).
- Pengujian akhir yang dilaporkan hanya memakai HELD-OUT TEST SPLIT:
  seeds 0..19 (20 seed, disjoint dari validasi).
- Seluruh simulasi memakai robot non-holonomic 2-wheel di MuJoCo 500 Hz,
  kerumunan kontinu (goal-swap, tanpa teleportasi), sense_range=4.0 m, noise=0.03 m,
  dan Alpha-Beta filter yang identik.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Shared.mujoco_crowd_env import run_episode
from Shared.sarl_agent import SARLPlanner


def summarize(results: list[dict]) -> dict[str, float]:
    n = len(results)
    sr = sum(1 for r in results if r["success"]) / n
    cr = sum(1 for r in results if r["collision"]) / n
    to = sum(1 for r in results if r["timeout"]) / n
    dr = sum(float(r["discomfort_rate"]) for r in results) / n
    succ = [r for r in results if r["success"]]
    t_nav = sum(float(r["nav_time"]) for r in succ) / len(succ) if succ else 25.0
    eta = sum(float(r["path_efficiency"]) for r in succ) / len(succ) if succ else 0.0
    jerk = sum(float(r["angular_jerk"]) for r in results) / n
    min_clr = min(float(r["min_clearance"]) for r in results)
    max_jump = max(float(r["max_h_jump"]) for r in results)
    return {
        "SR": sr,
        "CR": cr,
        "TO": to,
        "DR": dr,
        "T_nav": t_nav,
        "eta": eta,
        "jerk": jerk,
        "min_clr": min_clr,
        "max_jump": max_jump,
    }


def val_score(m: dict[str, float]) -> tuple[float, float]:
    """Skor seleksi validasi: SR - 0.5*CR - 0.1*DR (tie-break: T_nav lebih kecil)."""
    return (m["SR"] - 0.5 * m["CR"] - 0.1 * m["DR"], -m["T_nav"])


def main() -> None:
    num_humans = 10
    noise = 0.03
    val_seeds = list(range(100, 110))   # 10 validation seeds (disjoint dari test!)
    test_seeds = list(range(20))        # 20 held-out test seeds

    # 1. Grid-search PF Classic Tuned pada val_seeds (100..109)
    print("=== [1/3] Grid-Search PF Classic Tuned (val seeds 100..109, 10 manusia) ===", flush=True)
    best_classic_cfg: dict[str, float] = {}
    best_classic_m: dict[str, float] = {}
    best_classic_key = (-1e9, -1e9)
    for a_rep, b_rep in itertools.product((2.5, 4.0, 5.5, 7.0), (0.35, 0.50, 0.65)):
        res = [
            run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field",
                A_rep=a_rep,
                B_rep=b_rep,
                k_att=1.8,
                k_f=0.7,
            )
            for s in val_seeds
        ]
        m = summarize(res)
        key = val_score(m)
        if key > best_classic_key:
            best_classic_key = key
            best_classic_cfg = {"A_rep": a_rep, "B_rep": b_rep, "k_att": 1.8, "k_f": 0.7}
            best_classic_m = m
    print(
        f"  Terpilih PF Classic Tuned: {best_classic_cfg} | "
        f"Val SR={best_classic_m['SR']*100:.0f}% CR={best_classic_m['CR']*100:.0f}% "
        f"TO={best_classic_m['TO']*100:.0f}% T={best_classic_m['T_nav']:.2f}s",
        flush=True,
    )

    # 2. Grid-search PF Fair-Info Tuned (strictly 1-step 0.15s & general t_pred) pada val_seeds (100..109)
    print("\n=== [2/3] Grid-Search PF Fair-Info Tuned (val seeds 100..109, 10 manusia) ===", flush=True)
    best_fair_cfg: dict[str, float] = {}
    best_fair_m: dict[str, float] = {}
    best_fair_key = (-1e9, -1e9)
    best_fair1_cfg: dict[str, float] = {}
    best_fair1_m: dict[str, float] = {}
    best_fair1_key = (-1e9, -1e9)
    for a_rep, b_rep, k_tang, t_pred in itertools.product(
        (3.0, 4.5, 6.0), (0.40, 0.55), (0.45, 0.70), (0.15, 0.60, 0.90)
    ):
        res = [
            run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field_fair",
                A_rep=a_rep,
                B_rep=b_rep,
                k_att=1.8,
                k_f=0.7,
                k_tang=k_tang,
                t_pred=t_pred,
            )
            for s in val_seeds
        ]
        m = summarize(res)
        key = val_score(m)
        cfg = {
            "A_rep": a_rep,
            "B_rep": b_rep,
            "k_att": 1.8,
            "k_f": 0.7,
            "k_tang": k_tang,
            "t_pred": t_pred,
        }
        if key > best_fair_key:
            best_fair_key = key
            best_fair_cfg = cfg
            best_fair_m = m
        if t_pred == 0.15 and key > best_fair1_key:
            best_fair1_key = key
            best_fair1_cfg = cfg
            best_fair1_m = m
    print(
        f"  Terpilih PF Fair-Info (0.15s): {best_fair1_cfg} | "
        f"Val SR={best_fair1_m['SR']*100:.0f}% CR={best_fair1_m['CR']*100:.0f}% "
        f"TO={best_fair1_m['TO']*100:.0f}% T={best_fair1_m['T_nav']:.2f}s",
        flush=True,
    )
    print(
        f"  Terpilih PF Fair-Info (Best):  {best_fair_cfg} | "
        f"Val SR={best_fair_m['SR']*100:.0f}% CR={best_fair_m['CR']*100:.0f}% "
        f"TO={best_fair_m['TO']*100:.0f}% T={best_fair_m['T_nav']:.2f}s",
        flush=True,
    )

    # 3. Evaluasi akhir pada HELD-OUT TEST SPLIT (seeds 0..19)
    print("\n=== [3/3] Evaluasi Held-Out Test (seeds 0..19, 20 seed, 10 manusia) ===", flush=True)
    sarl = SARLPlanner(weights_path=str(Path(__file__).resolve().parents[1] / "Model-Pretrained" / "sarl_weights.pt"))

    methods = [
        (
            "PF Original",
            lambda s: run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field",
                A_rep=7.0,
                B_rep=0.60,
            ),
        ),
        (
            "PF Classic Tuned",
            lambda s: run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field",
                **best_classic_cfg,
            ),
        ),
        (
            "PF Fair-Info (0.15s)",
            lambda s: run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field_fair",
                **best_fair1_cfg,
            ),
        ),
        (
            "PF Fair-Info (Best)",
            lambda s: run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="force_field_fair",
                **best_fair_cfg,
            ),
        ),
        (
            "Pure SARL (1-Step)",
            lambda s: run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=noise,
                planner_mode="sarl",
                sarl_planner=sarl,
            ),
        ),
    ]

    summary_rows: list[tuple[str, dict[str, float]]] = []
    global_max_jump = 0.0
    for name, fn in methods:
        results = [fn(s) for s in test_seeds]
        m = summarize(results)
        global_max_jump = max(global_max_jump, m["max_jump"])
        assert m["max_jump"] < 0.15, f"Teleportasi terdeteksi pada {name}: max_h_jump={m['max_jump']:.3f} m"
        summary_rows.append((name, m))

    print(
        "\n================ HASIL APPLE-TO-APPLE ZERO-LEAKAGE (10 MANUSIA, 20 TEST SEEDS) ================"
    )
    print(f"Max human displacement per tick (anti-teleport check): {global_max_jump:.4f} m (< 0.15 m OK)")
    print(
        f"{'Metode':22s} | {'SR(%)':>6s} | {'CR(%)':>6s} | {'TO(%)':>6s} | "
        f"{'DR':>6s} | {'T_nav(s)':>8s} | {'Eta':>5s} | {'Jerk':>6s} | {'MinClr(m)':>9s}"
    )
    print("-" * 98)
    for name, m in summary_rows:
        print(
            f"{name:22s} | {m['SR']*100:6.1f} | {m['CR']*100:6.1f} | {m['TO']*100:6.1f} | "
            f"{m['DR']:6.3f} | {m['T_nav']:8.2f} | {m['eta']:5.3f} | {m['jerk']:6.3f} | {m['min_clr']:9.3f}"
        )
    print("-" * 98)

    # Buat grafik perbandingan 4 panel
    names = [name for name, _ in summary_rows]
    short_labels = ["PF\nOrig.", "PF Classic\nTuned", "PF Fair\n(0.15s)", "PF Fair\n(Best)", "Pure SARL\n(1-Step)"]
    colors = ["#64748b", "#3b82f6", "#38bdf8", "#0284c7", "#f97316"]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))

    # Panel 1: Success Rate (%)
    sr_vals = [m["SR"] * 100.0 for _, m in summary_rows]
    bars = axes[0].bar(x, sr_vals, color=colors, width=0.62)
    axes[0].axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Target Zhou et al. (80%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Success Rate (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    for b, v in zip(bars, sr_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Failure Breakdown (Collision vs Timeout %)
    cr_vals = [m["CR"] * 100.0 for _, m in summary_rows]
    to_vals = [m["TO"] * 100.0 for _, m in summary_rows]
    w = 0.36
    b1 = axes[1].bar(x - w / 2, cr_vals, width=w, color="#ef4444", label="Collision (%)")
    b2 = axes[1].bar(x + w / 2, to_vals, width=w, color="#eab308", label="Timeout (%)")
    axes[1].set_ylim(0, max(max(cr_vals + to_vals) + 15, 30))
    axes[1].set_title("Collision & Timeout (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="upper right")
    for b, v in zip(b1, cr_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, to_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=8)

    # Panel 3: Avg Navigation Time (s)
    t_vals = [m["T_nav"] for _, m in summary_rows]
    bars_t = axes[2].bar(x, t_vals, color=colors, width=0.62)
    axes[2].set_ylim(0, max(t_vals) + 4.0)
    axes[2].set_title("Avg Navigation Time (s, succ)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels, fontsize=9)
    axes[2].grid(axis="y", alpha=0.3)
    for b, v in zip(bars_t, t_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 4: Discomfort Rate
    dr_vals = [m["DR"] for _, m in summary_rows]
    bars_d = axes[3].bar(x, dr_vals, color=colors, width=0.62)
    axes[3].set_ylim(0, max(max(dr_vals) * 1.28, 0.05))
    axes[3].set_title("Discomfort Rate (d < 0.25m)")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(short_labels, fontsize=9)
    axes[3].grid(axis="y", alpha=0.3)
    for b, v in zip(bars_d, dr_vals):
        axes[3].text(b.get_x() + b.get_width() / 2, v + max(dr_vals) * 0.03 + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle(
        "Apple-to-Apple Murni (Zero-Leakage): PF vs Pure 1-Step SARL (Non-Holonomic, 10 Manusia, 20 Test Seeds)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = str(Path(__file__).resolve().parents[1] / "Reports" / "comparison_ff_vs_sarl.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nGrafik tersimpan di: {out_path}", flush=True)


if __name__ == "__main__":
    main()
