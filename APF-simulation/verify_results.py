#!/usr/bin/env python
"""Validate the exported APF-fair results.

Checks, in order:
1. CSV/JSON/summary consistency and schema.
2. Trace shape, timing, clearance recomputation and terminal state.
3. Independent reference replay through the repository's unmodified
   ``run_episode`` for every test seed (metric-by-metric comparison).
4. Validation-grid provenance (36 configurations, selected arm in config).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import simulate as sim  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from Shared.mujoco_crowd_env import run_episode


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_rows(rows: list[dict]) -> list[dict]:
    out = []
    for raw in rows:
        row = dict(raw)
        row["seed"] = int(row["seed"])
        for k in ("success", "collision", "timeout"):
            row[k] = str(row[k]).lower() == "true"
        for k in ("ticks", "control_steps_executed", "first_collision_human_id", "first_collision_tick"):
            row[k] = int(row[k])
        for k in raw:
            if k not in {
                "outcome", "seed", "success", "collision", "timeout", "ticks",
                "control_steps_executed", "first_collision_human_id", "first_collision_tick",
            }:
                row[k] = float(row[k])
        out.append(row)
    return out


def close(a: float, b: float, tol: float = 1e-10) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=tol, atol=tol))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    rows = parse_rows(read_rows(args.results / "per_seed.csv"))
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    seeds = cfg["scenario"]["test_seeds"]
    assert len(rows) == len(seeds) == 20, (len(rows), len(seeds))
    assert [r["seed"] for r in rows] == seeds, "CSV seeds/order differ from config"

    # 1. Outcome flags and summary consistency.
    for r in rows:
        flags = [r["success"], r["collision"], r["timeout"]]
        assert sum(flags) == 1, f"seed {r['seed']}: not exactly one outcome"
        assert r["outcome"] == ("success" if r["success"] else "collision" if r["collision"] else "timeout")
        expected_ticks = r["control_steps_executed"] + (0 if r["timeout"] else 1)
        assert r["ticks"] == expected_ticks, f"seed {r['seed']}: tick/control-step mismatch"
        for k in ("nav_time_s", "discomfort_rate", "path_efficiency", "angular_jerk_rad_s2",
                  "min_clearance_m", "max_human_step_m", "final_goal_distance_m", "mean_sensed_humans"):
            assert np.isfinite(r[k]), f"seed {r['seed']}: non-finite {k}"
        assert 0 <= r["discomfort_rate"] <= 1
        assert r["path_efficiency"] >= 0
        assert r["max_human_step_m"] < 0.15, "human teleport / excessive step"
    recomputed = sim.summarize(rows)
    for key in ("outcomes", "rates"):
        assert recomputed[key] == summary[key], f"summary mismatch: {key}"
    for metric, stats in recomputed["metrics"].items():
        for stat, value in stats.items():
            got = summary["metrics"][metric][stat]
            if value is None or got is None:
                assert value == got, (metric, stat, value, got)
            else:
                assert close(value, got, 1e-12), (metric, stat, value, got)
    assert close(summary["global"]["min_clearance_m"], min(r["min_clearance_m"] for r in rows), 1e-12)
    assert close(summary["global"]["max_human_step_m"], max(r["max_human_step_m"] for r in rows), 1e-12)

    # 2. Traces.
    H = int(cfg["scenario"]["pedestrians"])
    robot_radius = float(cfg["scenario"]["robot_radius_m"])
    human_radius = float(cfg["scenario"]["pedestrian_radius_m"])
    trace_dir = args.results / "trajectories"
    for r in rows:
        seed = r["seed"]
        with np.load(trace_dir / f"seed_{seed:02d}.npz") as tr:
            t = tr["t"]
            robot = tr["robot_xy"]
            humans = tr["human_xy"]
            clearance = tr["min_clearance_m"]
            theta = tr["robot_theta"]
            v = tr["v_cmd_rad"]
            w = tr["w_cmd_rad_s"]
            assert tr["goal"].tolist() == [3.0, 0.0]
            assert tr["robot_start"].tolist() == [-3.0, 0.0]
        n = len(t)
        assert n == r["control_steps_executed"] + 1, (seed, n, r["control_steps_executed"])
        assert robot.shape == (n, 2) and humans.shape == (n, H, 2) and theta.shape == (n,)
        assert v.shape == (n,) and w.shape == (n,)
        assert np.all(np.diff(t) > 0), f"seed {seed}: time not increasing"
        assert np.allclose(np.diff(t), 0.05, atol=1e-9), f"seed {seed}: control grid drift"
        assert close(t[0], 0.0) and close(t[-1], r["nav_time_s"], 1e-9)
        assert np.allclose(robot[0], [-3.0, 0.0])
        assert np.all(np.isfinite(robot)) and np.all(np.isfinite(humans))
        assert np.all(np.isfinite(v[:-1])) and np.all(np.isfinite(w[:-1]))
        # Clearance recorded at each pre-action state must match true geometry.
        m = len(clearance)
        d = np.linalg.norm(robot[:m, None, :] - humans[:m], axis=2) - (robot_radius + human_radius)
        assert np.allclose(d.min(axis=1), clearance, atol=1e-9), f"seed {seed}: clearance mismatch"
        assert close(clearance.min(), r["min_clearance_m"], 1e-9)
        assert close(np.linalg.norm(robot[-1] - [3.0, 0.0]), r["final_goal_distance_m"], 1e-9)
        if r["collision"]:
            assert r["min_clearance_m"] < 0.0
            assert r["first_collision_tick"] >= 0 and r["first_collision_human_id"] >= 0
        if r["success"]:
            assert r["final_goal_distance_m"] < 0.2
            assert close(r["nav_time_s"], r["control_steps_executed"] * 0.05, 1e-9)
        if r["timeout"]:
            assert r["ticks"] == 500 and close(r["nav_time_s"], 25.0, 1e-9)

    # 3. Independent replay through original repo run_episode.
    if not args.skip_reference:
        check_keys = ("success", "collision", "timeout", "nav_time", "discomfort_rate",
                      "path_efficiency", "angular_jerk", "min_clearance", "max_h_jump")
        p = cfg["planner"]["parameters"]
        sc = cfg["scenario"]
        for r in rows:
            ref = run_episode(
                num_humans=int(sc["pedestrians"]),
                seed=r["seed"],
                sensor_noise=float(sc["position_noise_std_m"]),
                sense_range=float(sc["sensor_range_m"]),
                max_time=float(sc["max_episode_time_s"]),
                planner_mode="force_field_fair",
                k_att=float(p["k_att"]),
                A_rep=float(p["A_rep"]),
                B_rep=float(p["B_rep"]),
                k_f=float(p["k_f"]),
                k_w=float(p["k_w"]),
                k_tang=float(p["k_tang"]),
                t_pred=float(p["t_pred"]),
            )
            ours = {
                "success": r["success"], "collision": r["collision"], "timeout": r["timeout"],
                "nav_time": r["nav_time_s"], "discomfort_rate": r["discomfort_rate"],
                "path_efficiency": r["path_efficiency"], "angular_jerk": r["angular_jerk_rad_s2"],
                "min_clearance": r["min_clearance_m"], "max_h_jump": r["max_human_step_m"],
            }
            for k in check_keys:
                if isinstance(ref[k], (bool, np.bool_)):
                    assert bool(ref[k]) == bool(ours[k]), (r["seed"], k, ref[k], ours[k])
                else:
                    assert close(ref[k], ours[k], 1e-12), (r["seed"], k, ref[k], ours[k])
        print(f"PASS reference replay: {len(rows)}/20 seeds match repo run_episode exactly")

    # 4. Validation provenance.
    vg_path = args.results / "validation_grid.csv"
    if vg_path.exists():
        vg = read_rows(vg_path)
        assert len(vg) == 36, len(vg)
        sel_path = args.results / "validation_selection.json"
        selection = json.loads(sel_path.read_text(encoding="utf-8"))
        want = cfg["validation"]["selected"]
        got = selection["selected_matched_015"]
        for k in ("A_rep", "B_rep", "k_tang", "t_pred"):
            assert close(want[k], got[k], 1e-12), (k, want[k], got[k])
        print("PASS validation provenance: 36 configs, selected matched arm agrees with config")

    manifest = json.loads((args.results / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["seeds"] == seeds, "manifest seeds differ from config"
    assert manifest["config_sha256"] == sha256(args.config), "manifest/config hash mismatch"
    assert manifest["simulate_sha256"] == sha256(HERE / "simulate.py"), "manifest/simulator hash mismatch"
    print("PASS manifest: seeds and hashes match")
    print(
        "PASS all checks | "
        f"SR={summary['rates']['success_rate']:.3f} CR={summary['rates']['collision_rate']:.3f} "
        f"TO={summary['rates']['timeout_rate']:.3f} | "
        f"T_nav={summary['metrics']['navigation_time_s']['mean']:.4f} s | "
        f"DR={summary['metrics']['discomfort_rate']['mean']:.6f}"
    )


if __name__ == "__main__":
    main()
