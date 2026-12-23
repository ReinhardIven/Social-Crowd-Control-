#!/usr/bin/env python
"""Create report-ready figures from the APF-fair test results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUTCOME_COLORS = {"success": "#2E8B57", "collision": "#D64545", "timeout": "#D99400"}
OUTCOME_LABELS = {"success": "Success", "collision": "Collision", "timeout": "Timeout"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = dict(r)
        for k in ("seed", "ticks", "control_steps_executed", "first_collision_human_id", "first_collision_tick"):
            d[k] = int(d[k])
        for k in ("success", "collision", "timeout"):
            d[k] = str(d[k]).lower() == "true"
        for k, v in list(d.items()):
            if k not in ("seed", "outcome", "success", "collision", "timeout", "ticks",
                         "control_steps_executed", "first_collision_human_id", "first_collision_tick"):
                d[k] = float(v)
        out.append(d)
    return out


def plot_trajectories(rows: list[dict], trace_dir: Path, out_path: Path) -> None:
    n = len(rows)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(15.5, 3.6 * nrows + 0.9), sharex=True, sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).ravel()
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(0.0, max(float(r["nav_time_s"]) for r in rows))
    for ax, row in zip(axes, rows):
        seed = int(row["seed"])
        with np.load(trace_dir / f"seed_{seed:02d}.npz") as tr:
            xy = tr["robot_xy"]
            hxy = tr["human_xy"]
            t = tr["t"]
        for i in range(hxy.shape[1]):
            ax.plot(hxy[:, i, 0], hxy[:, i, 1], color="#9EA3A8", lw=0.7, alpha=0.46, zorder=1)
        segs = np.stack([xy[:-1], xy[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=norm, linewidth=2.7, zorder=4)
        lc.set_array((t[:-1] + t[1:]) / 2.0)
        ax.add_collection(lc)
        ax.scatter([-3.0], [0.0], marker="^", s=58, color="#111111", zorder=6)
        ax.scatter([3.0], [0.0], marker="*", s=150, color="#2E8B57", edgecolor="white", linewidth=0.5, zorder=6)
        outcome = row["outcome"]
        color = OUTCOME_COLORS[outcome]
        if outcome == "collision":
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="X", s=90, color=color, edgecolor="white", zorder=7)
        elif outcome == "timeout":
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="s", s=55, color=color, edgecolor="white", zorder=7)
        else:
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="o", s=44, color=color, edgecolor="white", zorder=7)
        ax.set_xlim(-3.7, 3.7)
        ax.set_ylim(-3.8, 3.8)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35, color="#DDDDDD", alpha=0.65)
        ax.set_title(
            f"Seed {seed:02d}  |  {OUTCOME_LABELS[outcome]}  {row['nav_time_s']:.2f} s",
            fontsize=10.5, color=color, fontweight="bold",
        )
    for ax in axes[n:]:
        ax.set_visible(False)
    for ax in axes:
        ax.set_xlabel("x (m)", fontsize=8)
        if ax in axes[::ncols]:
            ax.set_ylabel("y (m)", fontsize=8)
        ax.tick_params(labelsize=8)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.tolist(), orientation="horizontal", fraction=0.025, pad=0.02, aspect=55)
    cbar.set_label("Elapsed time along robot path (s)", fontsize=10)
    handles = [
        Line2D([0], [0], color="#6A3D9A", lw=3, label="Robot path (colored by time)"),
        Line2D([0], [0], color="#9EA3A8", lw=1.2, label="Pedestrian paths"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#111111", markersize=8, label="Robot start"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#2E8B57", markeredgecolor="white", markersize=13, label="Goal"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=OUTCOME_COLORS["collision"], markeredgecolor="white", markersize=10, label="Terminal position"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.suptitle("APF-fair test episodes — robot and pedestrian trajectories", fontsize=16, fontweight="bold")
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def plot_metrics(rows: list[dict], summary: dict, out_path: Path) -> None:
    seeds = np.array([r["seed"] for r in rows])
    colors = [OUTCOME_COLORS[r["outcome"]] for r in rows]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), constrained_layout=True)
    axes = axes.ravel()

    counts = summary["outcomes"]
    labels = ["success", "collision", "timeout"]
    bars = axes[0].bar(
        [OUTCOME_LABELS[k] for k in labels], [counts[k] for k in labels],
        color=[OUTCOME_COLORS[k] for k in labels], width=0.65,
    )
    for b, k in zip(bars, labels):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12,
                     f"{counts[k]}  ({summary['rates'][k + '_rate'] * 100:.1f}%)",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, max(counts.values()) + 2.0)
    axes[0].set_ylabel("Episodes")
    axes[0].set_title("(a) Outcomes, n = 20 seeds", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    succ = [r for r in rows if r["success"]]
    axes[1].bar([r["seed"] for r in succ], [r["nav_time_s"] for r in succ],
                color=OUTCOME_COLORS["success"], alpha=0.9)
    mean_t = summary["metrics"]["navigation_time_s"]["mean"]
    if mean_t is not None:
        axes[1].axhline(mean_t, color="#222222", ls="--", lw=1.2, label=f"mean = {mean_t:.2f} s")
        axes[1].legend(fontsize=8.5, frameon=False)
    axes[1].set_ylim(0, 25.5)
    axes[1].set_xlabel("Test seed")
    axes[1].set_ylabel("Navigation time (s)")
    axes[1].set_title("(b) Navigation time, successful episodes", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar([r["seed"] for r in succ], [r["path_efficiency"] for r in succ],
                color=OUTCOME_COLORS["success"], alpha=0.9)
    mean_eff = summary["metrics"]["path_efficiency"]["mean"]
    if mean_eff is not None:
        axes[2].axhline(mean_eff, color="#222222", ls="--", lw=1.2, label=f"mean = {mean_eff:.3f}")
        axes[2].legend(fontsize=8.5, frameon=False)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xlabel("Test seed")
    axes[2].set_ylabel("Path efficiency (6 m / path length)")
    axes[2].set_title("(c) Path efficiency, successful episodes", loc="left", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.25)

    dr = [r["discomfort_rate"] for r in rows]
    axes[3].bar(seeds, dr, color=colors, alpha=0.9)
    axes[3].axhline(summary["metrics"]["discomfort_rate"]["mean"], color="#222222", ls="--", lw=1.2,
                    label=f"mean = {summary['metrics']['discomfort_rate']['mean']:.3f}")
    axes[3].legend(fontsize=8.5, frameon=False)
    axes[3].set_xlabel("Test seed")
    axes[3].set_ylabel("Discomfort rate")
    axes[3].set_title("(d) Discomfort rate (all episodes)", loc="left", fontweight="bold")
    axes[3].grid(axis="y", alpha=0.25)

    axes[4].bar(seeds, [r["angular_jerk_rad_s2"] for r in rows], color=colors, alpha=0.9)
    axes[4].axhline(summary["metrics"]["angular_jerk_rad_s2"]["mean"], color="#222222", ls="--", lw=1.2,
                    label=f"mean = {summary['metrics']['angular_jerk_rad_s2']['mean']:.2f}")
    axes[4].legend(fontsize=8.5, frameon=False)
    axes[4].set_xlabel("Test seed")
    axes[4].set_ylabel("Angular jerk (rad/s$^2$)")
    axes[4].set_title("(e) Command angular jerk (all episodes)", loc="left", fontweight="bold")
    axes[4].grid(axis="y", alpha=0.25)

    axes[5].bar(seeds, [r["min_clearance_m"] for r in rows], color=colors, alpha=0.9)
    axes[5].axhline(0.0, color="#222222", lw=1.0)
    axes[5].axhline(0.25, color="#8B5CF6", ls=":", lw=1.4, label="comfort threshold 0.25 m")
    axes[5].legend(fontsize=8.5, frameon=False)
    axes[5].set_xlabel("Test seed")
    axes[5].set_ylabel("Minimum surface clearance (m)")
    axes[5].set_title("(f) Minimum clearance (all episodes)", loc="left", fontweight="bold")
    axes[5].grid(axis="y", alpha=0.25)

    legend = [Patch(facecolor=OUTCOME_COLORS[k], label=OUTCOME_LABELS[k]) for k in labels]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("APF-fair on held-out seeds 0–19: per-episode metrics", fontsize=16, fontweight="bold")
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def plot_clearance(rows: list[dict], trace_dir: Path, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.7), constrained_layout=True)
    for row in rows:
        seed = int(row["seed"])
        with np.load(trace_dir / f"seed_{seed:02d}.npz") as tr:
            t = tr["t"]
            c = tr["min_clearance_m"]
            t = t[: len(c)]
        outcome = row["outcome"]
        lw = 2.2 if outcome != "success" else 1.2
        alpha = 1.0 if outcome != "success" else 0.62
        label = None
        if seed == next((r["seed"] for r in rows if r["outcome"] == outcome), -1):
            label = OUTCOME_LABELS[outcome]
        ax.plot(t, c, color=OUTCOME_COLORS[outcome], lw=lw, alpha=alpha, label=label)
    ax.axhline(0.0, color="#111111", lw=1.2, label="contact (0 m)")
    ax.axhline(0.25, color="#8B5CF6", ls="--", lw=1.4, label="comfort threshold (0.25 m)")
    ax.set_xlim(0, 25.0)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Minimum surface clearance to any pedestrian (m)")
    ax.set_title("True minimum clearance over time (one line per test seed)", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    rows = parse_rows(read_rows(args.results / "per_seed.csv"))
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    trace_dir = args.results / "trajectories"
    plot_trajectories(rows, trace_dir, args.figures / "fig_trajectories.png")
    plot_metrics(rows, summary, args.figures / "fig_metrics.png")
    plot_clearance(rows, trace_dir, args.figures / "fig_clearance_profiles.png")
    print("Wrote figures to", args.figures)


if __name__ == "__main__":
    main()
