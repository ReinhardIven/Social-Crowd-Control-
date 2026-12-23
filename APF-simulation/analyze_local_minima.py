#!/usr/bin/env python
"""Quantify trapping versus late-arrival behaviour in the two APF-fair timeouts."""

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

HERE = Path(__file__).resolve().parent


def load_row(results: Path, seed: int) -> dict:
    with (results / "per_seed.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if int(r["seed"]) == seed)
    for k in ("success", "collision", "timeout"):
        row[k] = str(row[k]).lower() == "true"
    for k in ("seed", "ticks", "control_steps_executed", "first_collision_human_id", "first_collision_tick"):
        row[k] = int(row[k])
    for k in list(row):
        if k not in ("outcome", "seed", "success", "collision", "timeout", "ticks",
                     "control_steps_executed", "first_collision_human_id", "first_collision_tick"):
            row[k] = float(row[k])
    return row


def analyze_trace(trace_path: Path, goal: np.ndarray) -> dict:
    with np.load(trace_path) as tr:
        t = tr["t"]
        xy = tr["robot_xy"]
        theta = tr["robot_theta"]
        v = tr["v_cmd_rad"]
        w = tr["w_cmd_rad_s"]
    gd = np.linalg.norm(xy - goal, axis=1)
    i_min = int(np.argmin(gd))
    # Unwrap heading to measure how much the robot keeps turning.
    heading_change = float(np.sum(np.abs(np.diff(np.unwrap(theta)))))
    net_heading_change = float(np.unwrap(theta)[-1] - np.unwrap(theta)[0])
    steps = np.diff(xy, axis=0)
    step_len = np.linalg.norm(steps, axis=1)
    speed = step_len / np.diff(t)
    # Radial velocity toward the goal and signed angular rate around the goal.
    rel = xy - goal
    tang = np.stack([-rel[:, 1], rel[:, 0]], axis=1)
    tang_unit = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    # Signed angular sweep around goal, unwrapped.
    bearing = np.arctan2(rel[:, 1], rel[:, 0])
    bearing_unwrapped = np.unwrap(bearing)
    sweep = float(bearing_unwrapped[-1] - bearing_unwrapped[0])
    # Check the last 5 s: is the robot moving yet making no goal progress?
    last = t >= (t[-1] - 5.0 - 1e-9)
    last_xy = xy[last]
    last_path = float(np.sum(np.linalg.norm(np.diff(last_xy, axis=0), axis=1)))
    last_net = float(np.linalg.norm(last_xy[-1] - last_xy[0]))
    last_t = t[last]
    last_bearing = np.unwrap(np.arctan2((last_xy - goal)[:, 1], (last_xy - goal)[:, 0]))
    last_sweep = float(last_bearing[-1] - last_bearing[0])
    # Closed-loop (winding) angle accumulated near the goal: check any 180 deg+ orbit.
    in_near = gd < 1.0
    near_fraction = float(np.mean(in_near))
    # Direction reversals of angular command (how often the robot switches spin direction).
    wf = w[np.isfinite(w)]
    sign_changes = int(np.sum(np.sign(wf[1:]) != np.sign(wf[:-1])))
    return {
        "min_goal_distance_m": float(gd[i_min]),
        "min_goal_distance_time_s": float(t[i_min]),
        "final_goal_distance_m": float(gd[-1]),
        "trace_polyline_length_m": float(step_len.sum()),
        "mean_speed_m_s": float(speed.mean()),
        "max_speed_m_s": float(speed.max()),
        "percent_time_speed_below_0.05_m_s": float(100.0 * np.mean(speed < 0.05)),
        "total_path_heading_change_rad": heading_change,
        "net_heading_change_rad": net_heading_change,
        "goal_bearing_sweep_rad": sweep,
        "goal_bearing_sweep_turns": sweep / (2.0 * math.pi),
        "percent_time_within_1m_of_goal": 100.0 * near_fraction,
        "last_5s_path_length_m": last_path,
        "last_5s_net_displacement_m": last_net,
        "last_5s_goal_bearing_sweep_rad": last_sweep,
        "last_5s_goal_bearing_sweep_turns": last_sweep / (2.0 * math.pi),
        "last_5s_mean_speed_m_s": float(np.mean(np.linalg.norm(np.diff(last_xy, axis=0), axis=1) / np.diff(last_t))),
        "w_command_sign_changes": sign_changes,
        "goal_distance_samples": {
            f"{tt:.0f}s": float(gd[np.argmin(np.abs(t - tt))]) for tt in (0, 5, 10, 15, 20, 25)
        },
    }


def make_figure(results: Path, out_path: Path) -> None:
    """Two timeouts side by side: trajectory and goal-distance history."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.12, 1.0]})
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(0.0, 25.0)
    captions = {
        3: "Seed 03 — cyclic trapping (timeout)",
        8: "Seed 08 — late arrival (timeout)",
    }
    for row_idx, seed in enumerate((3, 8)):
        trace_path = results / "trajectories" / f"seed_{seed:02d}.npz"
        with np.load(trace_path) as tr:
            t = tr["t"]
            xy = tr["robot_xy"]
            hxy = tr["human_xy"]
            goal = tr["goal"]
        gd = np.linalg.norm(xy - goal, axis=1)
        i_min = int(np.argmin(gd))
        ax = axes[row_idx, 0]
        for i in range(hxy.shape[1]):
            ax.plot(hxy[:, i, 0], hxy[:, i, 1], color="#B5B9BE", lw=0.65, alpha=0.5, zorder=1)
        segs = np.stack([xy[:-1], xy[1:]], axis=1)
        lc = LineCollection(segs, cmap=cmap, norm=norm, linewidth=3.0, zorder=4)
        lc.set_array((t[:-1] + t[1:]) / 2.0)
        ax.add_collection(lc)
        ax.scatter([-3], [0], marker="^", s=75, color="#111111", zorder=7)
        ax.scatter([3], [0], marker="*", s=230, color="#2E8B57", edgecolor="white", zorder=7)
        ax.scatter(xy[i_min, 0], xy[i_min, 1], marker="D", s=80, color="#E69F00", edgecolor="black", zorder=8)
        ax.scatter(xy[-1, 0], xy[-1, 1], marker="s", s=65, color="#D64545", edgecolor="black", zorder=8)
        if i_min >= len(xy) - 3:
            ax.annotate(f"min = final d = {gd[-1]:.2f} m\nat t = {t[-1]:.2f} s",
                        xy=(xy[-1, 0], xy[-1, 1]), xytext=(10, -34), textcoords="offset points",
                        fontsize=8.5, zorder=9, arrowprops=dict(arrowstyle="->", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D99400", alpha=0.95))
        else:
            offset_min = (16, 44)
            offset_final = (-105, -58)
            ax.annotate(f"min d = {gd[i_min]:.2f} m\n(at {t[i_min]:.2f} s)",
                        xy=(xy[i_min, 0], xy[i_min, 1]), xytext=offset_min, textcoords="offset points",
                        fontsize=8.5, zorder=9, arrowprops=dict(arrowstyle="->", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D99400", alpha=0.95))
            ax.annotate(f"final d = {gd[-1]:.2f} m",
                        xy=(xy[-1, 0], xy[-1, 1]), xytext=offset_final, textcoords="offset points",
                        fontsize=8.5, zorder=9, arrowprops=dict(arrowstyle="->", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D64545", alpha=0.95))
        ax.set_xlim(-3.75, 3.75)
        ax.set_ylim(-3.75, 3.75)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(alpha=0.22)
        ax.set_title(captions[seed], loc="left", fontsize=10.5, fontweight="bold")

        ax2 = axes[row_idx, 1]
        ax2.plot(t, gd, color="#1F5FA8", lw=2.2)
        ax2.axhline(0.20, color="#2E8B57", ls="--", lw=1.2, label="success threshold (0.20 m)")
        ax2.scatter(t[i_min], gd[i_min], color="#E69F00", edgecolor="black", s=55, zorder=5)
        ax2.axvspan(20.0, 25.0, color="#F1C40F", alpha=0.10)
        ax2.set_xlim(0, 25)
        ax2.set_ylim(0, 6.4)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Robot–goal distance (m)")
        ax2.grid(alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8.5, frameon=False)
        ax2.set_title(f"Seed {seed:02d}: goal-distance history", loc="left", fontsize=10.5, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[:, 0].tolist(), orientation="horizontal", fraction=0.04, pad=0.03, aspect=50)
    cbar.set_label("Elapsed time along robot path (s)")
    fig.suptitle("Two APF-fair timeouts on test seeds 3 and 8: what they do and do not show",
                 fontsize=15, fontweight="bold")
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "local_minima_diagnostics.json")
    parser.add_argument("--figure", type=Path, default=HERE / "figures" / "fig_local_minima.png")
    args = parser.parse_args()
    rows = [load_row(args.results, s) for s in (3, 8)]
    diag = {}
    for row in rows:
        with np.load(args.results / "trajectories" / f"seed_{row['seed']:02d}.npz") as tr:
            goal = tr["goal"]
        diag[f"seed_{row['seed']:02d}"] = analyze_trace(
            args.results / "trajectories" / f"seed_{row['seed']:02d}.npz", goal
        )
        diag[f"seed_{row['seed']:02d}"]["outcome"] = row["outcome"]
        diag[f"seed_{row['seed']:02d}"]["final_xy_m"] = [row["final_robot_x_m"], row["final_robot_y_m"]]
    args.out.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    make_figure(args.results, args.figure)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
