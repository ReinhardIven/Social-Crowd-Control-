#!/usr/bin/env python
"""Render one APF-fair episode trace to an MP4 (real-time, 20 fps)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
COLORS = {"success": "#2E8B57", "collision": "#D64545", "timeout": "#D99400"}
LABELS = {"success": "SUCCESS", "collision": "COLLISION", "timeout": "TIMEOUT"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--dpi", type=int, default=115)
    args = parser.parse_args()

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    with (args.results / "per_seed.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if int(r["seed"]) == args.seed)
    outcome = row["outcome"]
    with np.load(args.results / "trajectories" / f"seed_{args.seed:02d}.npz") as tr:
        robot = tr["robot_xy"]
        theta = tr["robot_theta"]
        humans = tr["human_xy"]
        clearance = tr["min_clearance_m"]
        t = tr["t"]
        h_start = tr["human_start"]
        h_goal = tr["human_goal"]
    n = len(t)
    out = args.out or (HERE / "media" / f"apf_fair_seed_{args.seed:02d}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=args.dpi, constrained_layout=True)
    ax.set_xlim(-3.75, 3.75)
    ax.set_ylim(-3.75, 3.75)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.22)

    # Full routes in the background; current positions move on top.
    for i in range(humans.shape[1]):
        ax.plot(humans[:, i, 0], humans[:, i, 1], color="#B8BDC2", lw=0.8, alpha=0.45, zorder=1)
    ax.plot(robot[:, 0], robot[:, 1], color="#C9CED3", lw=1.2, alpha=0.75, zorder=2)
    robot_trail, = ax.plot([], [], color="#1F5FA8", lw=2.8, zorder=4)
    (human_dots,) = ax.plot([], [], "o", ms=10.5, color="#E07B39", mec="white", mew=0.8, zorder=5)
    (robot_dot,) = ax.plot([], [], "o", ms=11, color="#1F5FA8", mec="white", mew=1.2, zorder=6)
    (heading,) = ax.plot([], [], color="#111111", lw=1.6, zorder=7)
    ax.scatter([-3.0], [0.0], marker="^", s=75, color="#111111", zorder=8)
    ax.scatter([3.0], [0.0], marker="*", s=220, color="#2E8B57", edgecolor="white", zorder=8)
    ax.text(-3.0, -0.34, "start", ha="center", fontsize=8)
    ax.text(3.0, -0.34, "goal", ha="center", fontsize=8)

    # Constant-size, true-scale radius rings for the first pedestrian and robot.
    ax.add_patch(Circle((0, 0), 0.30, fill=False, ec="#E07B39", lw=1.0, alpha=0.85, zorder=3))
    ax.add_patch(Circle((0, 0), 0.15, fill=False, ec="#1F5FA8", lw=1.0, alpha=0.85, zorder=3))
    clearance_artist = ax.text(0.99, 0.98, "", transform=ax.transAxes, ha="right", va="top",
                               fontsize=10, zorder=9,
                               bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.92))
    title = ax.set_title("", fontsize=12, fontweight="bold")
    status = ax.text(0.01, 0.98, "", transform=ax.transAxes, ha="left", va="top",
                     fontsize=10, color=COLORS[outcome], fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.92))

    def update(k: int):
        k = min(k, n - 1)
        robot_trail.set_data(robot[: k + 1, 0], robot[: k + 1, 1])
        human_dots.set_data(humans[k, :, 0], humans[k, :, 1])
        robot_dot.set_data([robot[k, 0]], [robot[k, 1]])
        nose = np.array([np.cos(theta[k]), np.sin(theta[k])]) * 0.33
        heading.set_data([robot[k, 0], robot[k, 0] + nose[0]], [robot[k, 1], robot[k, 1] + nose[1]])
        # Radius rings follow pedestrian 0 and the robot.
        ax.patches[0].center = (float(humans[k, 0, 0]), float(humans[k, 0, 1]))
        ax.patches[1].center = (float(robot[k, 0]), float(robot[k, 1]))
        ci = min(k, len(clearance) - 1)
        clearance_artist.set_text(
            f"t = {t[k]:5.2f} s\nmin clearance = {clearance[ci]:+.3f} m"
        )
        status.set_text(f"seed {args.seed:02d}  |  {LABELS[outcome]}")
        title.set_text("APF Fair-Info — robot in a 10-pedestrian MuJoCo crowd")
        return []

    anim = animation.FuncAnimation(fig, update, frames=n, interval=1000.0 / args.fps, blit=False, repeat=False)
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2200,
                                    extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    anim.save(str(out), writer=writer, dpi=args.dpi, savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
