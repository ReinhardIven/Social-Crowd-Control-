#!/usr/bin/env python
"""Reproduce validation-only selection of the matched APF-fair configuration.

This uses seeds 100-109 only, exactly like repo/Evaluation/compare_ff_vs_sarl.py.
The held-out test seeds 0-19 are never read or simulated here.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _find_repo_root() -> Path:
    for candidate in (HERE.parent, HERE.parent / "repo"):
        if (candidate / "Shared" / "mujoco_crowd_env.py").is_file():
            return candidate
    raise FileNotFoundError("Cannot find Shared/mujoco_crowd_env.py near " + str(HERE))


REPO_ROOT = _find_repo_root()
sys.path.insert(0, str(REPO_ROOT))

with contextlib.redirect_stdout(io.StringIO()):
    from Shared.mujoco_crowd_env import run_episode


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    val = cfg["validation"]
    seeds = val["seeds"]
    grid = val["grid"]
    args.out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for a_rep, b_rep, k_tang, t_pred in itertools.product(
        grid["A_rep"], grid["B_rep"], grid["k_tang"], grid["t_pred"]
    ):
        t0 = time.perf_counter()
        results = [
            run_episode(
                num_humans=10,
                seed=seed,
                sensor_noise=0.03,
                planner_mode="force_field_fair",
                A_rep=a_rep,
                B_rep=b_rep,
                k_att=val["fixed"]["k_att"],
                k_f=val["fixed"]["k_f"],
                k_tang=k_tang,
                t_pred=t_pred,
            )
            for seed in seeds
        ]
        m = summarize(results)
        score = m["SR"] - 0.5 * m["CR"] - 0.1 * m["DR"]
        row = {
            "A_rep": a_rep,
            "B_rep": b_rep,
            "k_tang": k_tang,
            "t_pred": t_pred,
            "SR": m["SR"],
            "CR": m["CR"],
            "TO": m["TO"],
            "DR": m["DR"],
            "T_nav_s": m["T_nav"],
            "eta": m["eta"],
            "jerk": m["jerk"],
            "min_clearance_m": m["min_clr"],
            "max_human_step_m": m["max_jump"],
            "selection_score": score,
        }
        rows.append(row)
        print(
            f"A={a_rep:.1f} B={b_rep:.2f} k_tang={k_tang:.2f} t_pred={t_pred:.2f} | "
            f"SR={m['SR']:.1%} CR={m['CR']:.1%} TO={m['TO']:.0%} "
            f"T={m['T_nav']:.2f}s DR={m['DR']:.3f} score={score:.3f} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    def key(row: dict) -> tuple[float, float]:
        return (row["selection_score"], -row["T_nav_s"])

    matched = [r for r in rows if r["t_pred"] == 0.15]
    best_matched = max(matched, key=key)
    best_any = max(rows, key=key)
    for row in rows:
        row["selected_matched_015"] = row is best_matched
        row["selected_best_horizon"] = row is best_any

    fieldnames = list(rows[0].keys())
    with (args.out / "validation_grid.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    selection = {
        "validation_seeds": seeds,
        "selection_metric": "SR - 0.5*CR - 0.1*DR",
        "tie_breaker": "lower navigation time T_nav",
        "selected_matched_015": {k: best_matched[k] for k in ("A_rep", "B_rep", "k_tang", "t_pred", "SR", "CR", "TO", "DR", "T_nav_s", "selection_score")},
        "selected_best_horizon": {k: best_any[k] for k in ("A_rep", "B_rep", "k_tang", "t_pred", "SR", "CR", "TO", "DR", "T_nav_s", "selection_score")},
    }
    (args.out / "validation_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    print("Selected matched 0.15 s arm:", selection["selected_matched_015"], flush=True)


if __name__ == "__main__":
    main()
