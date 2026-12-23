#!/usr/bin/env python
"""Run the classical APF-fair planner on the 20 held-out test seeds.

The simulation loop intentionally mirrors ``repo/Shared/mujoco_crowd_env.py``
(``run_episode``) so that its metrics are directly comparable with the SARL
evaluation.  This wrapper adds per-episode trajectory recording and exports.

Run from any directory:
    python simulate.py --config config.json --out results
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _find_repo_root() -> Path:
    """Locate the MuJoCo repo whether this folder sits beside it or inside it."""
    for candidate in (HERE.parent, HERE.parent / "repo"):
        if (candidate / "Shared" / "mujoco_crowd_env.py").is_file():
            return candidate
    raise FileNotFoundError("Cannot find Shared/mujoco_crowd_env.py near " + str(HERE))


REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Shared.Day3_Estimation prints a worked example at import time.  Silence that
# import side effect without changing any repo file.
with contextlib.redirect_stdout(io.StringIO()):
    import mujoco
    from Shared.Day3_Estimation import alpha_beta_update
    from Shared.Day4_ForceField import force_field_fair_planner
    from Shared.mujoco_crowd_env import (
        COMFORT_DIST,
        HUMAN_RADIUS,
        build_crowd_spec,
        generate_crowd_scenario,
        get_robot_pose,
        step_crowd_sfm,
    )
    from Shared.robot_kinematics import CHASSIS_RADIUS, vw_to_wheel_vel

CONTROL_DT = 0.05
COMFORT_DIST_M = COMFORT_DIST


def run_episode_recorded(
    *,
    seed: int,
    num_humans: int,
    sensor_noise: float,
    sense_range: float,
    max_time: float,
    planner_params: dict[str, float],
    decision_interval_s: float = CONTROL_DT,
) -> tuple[dict[str, float | int | str | bool], dict[str, np.ndarray]]:
    """MuJoCo episode with the same order of operations as repo run_episode."""
    rng = np.random.default_rng(seed)
    robot_start, goal_pos, h_starts, h_goals = generate_crowd_scenario(num_humans, seed)
    model = build_crowd_spec(robot_start, goal_pos, h_starts).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    h_starts_ep = [p.copy() for p in h_starts]
    h_goals_ep = [p.copy() for p in h_goals]
    h_pos = [p.copy() for p in h_starts_ep]
    h_vel = [np.zeros(2) for _ in range(num_humans)]
    h_est_pos: list[np.ndarray | None] = [None] * num_humans
    h_est_vel = [np.zeros(2) for _ in range(num_humans)]

    substeps = int(round(CONTROL_DT / model.opt.timestep))
    max_ticks = int(max_time / CONTROL_DT)
    decision_every = max(1, int(round(decision_interval_s / CONTROL_DT)))

    path_length = 0.0
    prev_pos = robot_start.copy()
    prev_omega = 0.0
    jerk_sum = 0.0
    discomfort_steps = 0
    min_clearance = float("inf")
    max_h_jump = 0.0
    collided = False
    success = False
    timeout = False
    first_collision_human_id = -1
    first_collision_tick: int | None = None

    robot_xy = [robot_start.copy()]
    robot_theta: list[float] = [float(get_robot_pose(data)[1])]
    human_xy = [[p.copy() for p in h_pos]]
    human_vel = [[v.copy() for v in h_vel]]
    state_times = [0.0]
    clearances: list[float] = []
    sensed_counts: list[int] = []
    cmd_v: list[float] = []
    cmd_w: list[float] = []

    v_cmd, w_cmd = 0.0, 0.0
    ticks = 0
    for tick in range(max_ticks):
        ticks = tick + 1
        r_pos, r_theta = get_robot_pose(data)

        sensed_positions: list[np.ndarray] = []
        sensed_velocities: list[np.ndarray] = []
        tick_min_clearance = float("inf")
        tick_collision_human_id = -1
        for i in range(num_humans):
            true_d = float(np.linalg.norm(h_pos[i] - r_pos))
            if true_d <= sense_range:
                z_meas = h_pos[i] + rng.normal(0.0, sensor_noise, size=2)
                if h_est_pos[i] is None:
                    h_est_pos[i] = z_meas
                    h_est_vel[i] = np.zeros(2)
                else:
                    h_est_pos[i], h_est_vel[i] = alpha_beta_update(
                        h_est_pos[i],
                        h_est_vel[i],
                        z_meas,
                        dt=CONTROL_DT,
                        alpha=0.35,
                        beta=0.05,
                    )
                sensed_positions.append(h_est_pos[i])
                sensed_velocities.append(h_est_vel[i])
            else:
                h_est_pos[i] = None

            clearance = true_d - (CHASSIS_RADIUS + HUMAN_RADIUS)
            if clearance < tick_min_clearance:
                tick_min_clearance = clearance
                tick_collision_human_id = i
            if clearance < 0.0:
                collided = True
                if first_collision_human_id < 0:
                    first_collision_human_id = i
                    first_collision_tick = tick

        clearances.append(tick_min_clearance)
        sensed_counts.append(len(sensed_positions))
        min_clearance = min(min_clearance, tick_min_clearance)
        if tick_min_clearance < COMFORT_DIST:
            discomfort_steps += 1

        path_length += float(np.linalg.norm(r_pos - prev_pos))
        prev_pos = r_pos.copy()

        if collided:
            break
        if float(np.linalg.norm(goal_pos - r_pos)) < 0.20:
            success = True
            break

        # The repository's APF-fair baseline is evaluated whenever control runs.
        # Other held intervals are available only for an explicit ablation.
        if tick % decision_every == 0:
            v_cmd, w_cmd, _ = force_field_fair_planner(
                r_pos,
                r_theta,
                goal_pos,
                sensed_positions,
                sensed_velocities,
                sense_range=sense_range,
                **planner_params,
            )
        cmd_v.append(float(v_cmd))
        cmd_w.append(float(w_cmd))

        jerk_sum += abs(w_cmd - prev_omega) / CONTROL_DT
        prev_omega = w_cmd
        w_l, w_r = vw_to_wheel_vel(v_cmd, w_cmd)

        prev_h_pos = [p.copy() for p in h_pos]
        step_crowd_sfm(h_pos, h_vel, h_goals_ep, h_starts_ep, r_pos, CONTROL_DT)
        for i in range(num_humans):
            h_jump = float(np.linalg.norm(h_pos[i] - prev_h_pos[i]))
            if h_jump > max_h_jump:
                max_h_jump = h_jump
            mocap_id = model.body(f"human_{i}").mocapid[0]
            data.mocap_pos[mocap_id][0] = float(h_pos[i][0])
            data.mocap_pos[mocap_id][1] = float(h_pos[i][1])

        for _ in range(substeps):
            data.actuator("left_vel").ctrl[0] = w_l
            data.actuator("right_vel").ctrl[0] = w_r
            mujoco.mj_step(model, data)

        p_after, theta_after = get_robot_pose(data)
        robot_xy.append(p_after.copy())
        robot_theta.append(float(theta_after))
        human_xy.append([p.copy() for p in h_pos])
        human_vel.append([v.copy() for v in h_vel])
        state_times.append(float(data.time))

    if not success and not collided:
        timeout = True
    outcome = "success" if success else ("collision" if collided else "timeout")
    straight_dist = float(np.linalg.norm(goal_pos - robot_start))
    final_pos, _ = get_robot_pose(data)
    goal_dist = float(np.linalg.norm(goal_pos - final_pos))
    final_time = float(data.time)
    if not math.isfinite(min_clearance):
        min_clearance = float("nan")

    # Pad commands to the state timeline; the last terminal state has no action.
    n_states = len(robot_xy)
    cmd_v_padded = np.full(n_states, np.nan, dtype=float)
    cmd_w_padded = np.full(n_states, np.nan, dtype=float)
    cmd_v_padded[: len(cmd_v)] = cmd_v
    cmd_w_padded[: len(cmd_w)] = cmd_w

    metrics: dict[str, float | int | str | bool] = {
        "seed": int(seed),
        "outcome": outcome,
        "success": bool(success),
        "collision": bool(collided),
        "timeout": bool(timeout),
        "ticks": int(ticks),
        "control_steps_executed": int(len(cmd_v)),
        "nav_time_s": final_time,
        "discomfort_rate": discomfort_steps / max(ticks, 1),
        "path_efficiency": straight_dist / max(path_length, 1e-6) if success else 0.0,
        "angular_jerk_rad_s2": jerk_sum / max(ticks, 1),
        "path_length_m": path_length,
        "straight_distance_m": straight_dist,
        "min_clearance_m": float(min_clearance),
        "max_human_step_m": max_h_jump,
        "final_goal_distance_m": goal_dist,
        "final_robot_x_m": float(final_pos[0]),
        "final_robot_y_m": float(final_pos[1]),
        "first_collision_human_id": int(first_collision_human_id),
        "first_collision_tick": -1 if first_collision_tick is None else int(first_collision_tick),
        "mean_sensed_humans": float(np.mean(sensed_counts)) if sensed_counts else 0.0,
    }

    trace = {
        "t": np.asarray(state_times, dtype=float),
        "robot_xy": np.asarray(robot_xy, dtype=float),
        "robot_theta": np.asarray(robot_theta, dtype=float),
        "human_xy": np.asarray(human_xy, dtype=float).reshape(n_states, num_humans, 2),
        "human_vel": np.asarray(human_vel, dtype=float).reshape(n_states, num_humans, 2),
        "min_clearance_m": np.asarray(clearances, dtype=float),
        "sensed_humans": np.asarray(sensed_counts, dtype=int),
        "v_cmd_rad": cmd_v_padded,
        "w_cmd_rad_s": cmd_w_padded,
        "goal": np.asarray(goal_pos, dtype=float),
        "robot_start": np.asarray(robot_start, dtype=float),
        "human_start": np.asarray(h_starts, dtype=float),
        "human_goal": np.asarray(h_goals, dtype=float),
    }
    return metrics, trace


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _describe(values: list[float]) -> dict[str, float | int | None]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    success = [r for r in rows if r["success"]]
    collision = [r for r in rows if r["collision"]]
    timeout = [r for r in rows if r["timeout"]]
    if not success:
        t_nav_values = [25.0]
        eff_values = [0.0]
    else:
        t_nav_values = [float(r["nav_time_s"]) for r in success]
        eff_values = [float(r["path_efficiency"]) for r in success]

    return {
        "n_episodes": n,
        "outcomes": {
            "success": len(success),
            "collision": len(collision),
            "timeout": len(timeout),
        },
        "rates": {
            "success_rate": len(success) / n if n else 0.0,
            "collision_rate": len(collision) / n if n else 0.0,
            "timeout_rate": len(timeout) / n if n else 0.0,
        },
        "metrics": {
            "navigation_time_s": _describe(t_nav_values),
            "discomfort_rate": _describe([float(r["discomfort_rate"]) for r in rows]),
            "path_efficiency": _describe(eff_values),
            "angular_jerk_rad_s2": _describe([float(r["angular_jerk_rad_s2"]) for r in rows]),
            "min_clearance_m": _describe([float(r["min_clearance_m"]) for r in rows]),
            "final_goal_distance_m": _describe([float(r["final_goal_distance_m"]) for r in rows]),
            "mean_sensed_humans": _describe([float(r["mean_sensed_humans"]) for r in rows]),
        },
        "global": {
            "min_clearance_m": float(np.nanmin([float(r["min_clearance_m"]) for r in rows])),
            "max_human_step_m": float(np.max([float(r["max_human_step_m"]) for r in rows])),
        },
        "definitions": {
            "success": "distance to goal < 0.20 m, checked at a 0.05 s tick before collision",
            "collision": "true center distance - (0.15 + 0.30) m < 0",
            "timeout": "neither success nor collision within 25.0 s",
            "nav_time_s": "terminal MuJoCo time; mean/median/std reported over successful episodes only",
            "fallback": "if no success, T_nav=25.0 s and path efficiency=0.0, matching repo summarize()",
            "discomfort_rate": "ticks with true clearance < 0.25 m / total control ticks, averaged over all episodes",
            "path_efficiency": "6.0 m / accumulated robot path length, successful episodes only",
            "angular_jerk_rad_s2": "mean |omega_t - omega_{t-1}| / 0.05 s over all episodes",
        },
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="override test seeds")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    scenario = cfg["scenario"]
    planner = cfg["planner"]
    seeds = args.seeds if args.seeds is not None else scenario["test_seeds"]
    out = args.out
    trace_dir = out / "trajectories"
    trace_dir.mkdir(parents=True, exist_ok=True)

    started_epoch = time.time()
    t0 = time.perf_counter()
    rows: list[dict] = []
    for seed in seeds:
        t_seed = time.perf_counter()
        metrics, trace = run_episode_recorded(
            seed=int(seed),
            num_humans=int(scenario["pedestrians"]),
            sensor_noise=float(scenario["position_noise_std_m"]),
            sense_range=float(scenario["sensor_range_m"]),
            max_time=float(scenario["max_episode_time_s"]),
            planner_params={k: float(v) for k, v in planner["parameters"].items()},
            decision_interval_s=float(scenario.get("apf_decision_interval_s", CONTROL_DT)),
        )
        rows.append(metrics)
        np.savez_compressed(trace_dir / f"seed_{int(seed):02d}.npz", **trace)
        print(
            f"seed {int(seed):02d}: {metrics['outcome']:9s} "
            f"T={metrics['nav_time_s']:.2f}s "
            f"DR={metrics['discomfort_rate']:.4f} "
            f"eta={metrics['path_efficiency']:.3f} "
            f"min_clr={metrics['min_clearance_m']:+.4f}m "
            f"({time.perf_counter() - t_seed:.2f}s)",
            flush=True,
        )

    write_csv(out / "per_seed.csv", rows)
    summary = summarize(rows)
    summary.update(
        {
            "method": planner.get("display_name", "APF Fair-Info"),
            "planner_function": planner["function"],
            "planner_parameters": planner["parameters"],
            "scenario": scenario,
            "validation": cfg.get("validation"),
        }
    )
    (out / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_epoch)),
        "elapsed_s": time.perf_counter() - t0,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "repo_commit": _git_commit(),
        "config_sha256": _sha256(args.config),
        "simulate_sha256": _sha256(Path(__file__)),
        "seeds": seeds,
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        "\nSUMMARY "
        f"SR={summary['rates']['success_rate'] * 100:.1f}% "
        f"CR={summary['rates']['collision_rate'] * 100:.1f}% "
        f"TO={summary['rates']['timeout_rate'] * 100:.1f}% "
        f"T_nav={summary['metrics']['navigation_time_s']['mean']:.3f}s "
        f"DR={summary['metrics']['discomfort_rate']['mean']:.4f} "
        f"eta={summary['metrics']['path_efficiency']['mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
