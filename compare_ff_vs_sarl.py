"""Evaluasi Komparatif Apple-to-Apple: Classical Force Field vs Deep Learning SARL di MuJoCo."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mujoco_crowd_env import run_episode
from sarl_agent import SARLPlanner


def summarize(results: list[dict]) -> dict[str, float]:
    n = len(results)
    sr = sum(1 for r in results if r["success"]) / n
    cr = sum(1 for r in results if r["collision"]) / n
    dr = sum(r["discomfort_rate"] for r in results) / n
    succ = [r for r in results if r["success"]]
    t_nav = sum(r["nav_time"] for r in succ) / len(succ) if succ else 25.0
    eta = sum(r["path_efficiency"] for r in succ) / len(succ) if succ else 0.0
    jerk = sum(r["angular_jerk"] for r in results) / n
    return {"SR": sr, "CR": cr, "DR": dr, "T_nav": t_nav, "eta": eta, "jerk": jerk}


def main() -> None:
    seeds = list(range(10))  # 10 skenario tetap (seed 0..9)
    sarl = SARLPlanner(weights_path="d:/Robotics/sarl_weights.pt")

    summary_rows = []
    for num_humans in (6, 10):
        ff_res = [
            run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=0.03,
                A_rep=7.0,
                B_rep=0.6,
                planner_mode="force_field",
            )
            for s in seeds
        ]
        sarl_res = [
            run_episode(
                num_humans=num_humans,
                seed=s,
                sensor_noise=0.03,
                planner_mode="sarl",
                sarl_planner=sarl,
            )
            for s in seeds
        ]
        ff_m = summarize(ff_res)
        sarl_m = summarize(sarl_res)
        summary_rows.append((num_humans, ff_m, sarl_m))

    print("\n================ HASIL PERBANDINGAN APPLE-TO-APPLE (10 SEEDS) ================")
    print(
        f"{'Skenario':10s} | {'Metode':12s} | {'SR(%)':>6s} | {'CR(%)':>6s} | "
        f"{'DR':>6s} | {'T_nav(s)':>8s} | {'Eta':>5s} | {'Jerk':>6s}"
    )
    print("-" * 78)
    for num_h, ff_m, sarl_m in summary_rows:
        for name, m in (("ForceField", ff_m), ("SARL", sarl_m)):
            print(
                f"{f'{num_h} orang':10s} | {name:12s} | {m['SR']*100:6.1f} | "
                f"{m['CR']*100:6.1f} | {m['DR']:6.3f} | {m['T_nav']:8.2f} | "
                f"{m['eta']:5.3f} | {m['jerk']:6.3f}"
            )
        print("-" * 78)

    # Buat grafik perbandingan
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labels = [f"{n} Manusia" for n, _, _ in summary_rows]
    x = np.arange(len(labels))
    w = 0.35

    metrics_cfg = [
        ("SR", "Success Rate (%)", 100.0),
        ("T_nav", "Avg Navigation Time (s)", 1.0),
        ("DR", "Discomfort Rate", 1.0),
    ]
    for ax, (key, title, scale) in zip(axes, metrics_cfg):
        ff_vals = [ff[key] * scale for _, ff, _ in summary_rows]
        sarl_vals = [sr[key] * scale for _, _, sr in summary_rows]
        ax.bar(x - w / 2, ff_vals, w, label="Force Field (A=7, B=0.6)", color="#3b82f6")
        ax.bar(x + w / 2, sarl_vals, w, label="SARL (Attention RL)", color="#f97316")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig("d:/Robotics/comparison_ff_vs_sarl.png", dpi=150)
    print("\nGrafik tersimpan di: d:/Robotics/comparison_ff_vs_sarl.png")


if __name__ == "__main__":
    main()
