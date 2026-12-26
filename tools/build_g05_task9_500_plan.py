#!/usr/bin/env python3
"""Build the G0.5 task9 large evaluation plan from successful rollouts.

A candidate is a timestep where the G0.5 10-step correct chunk increases the
stove qpos by more than --delta-min.  All candidates are written out; branch
collection then filters to informative 3-way comparisons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout_dir", default="/root/workspace/vla-wm/results/g05_task9_action_scoring/rollouts_500")
    ap.add_argument("--delta_min", type=float, default=0.02)
    ap.add_argument("--out", default="/root/workspace/vla-wm/results/g05_task9_action_scoring/plan_500.json")
    args = ap.parse_args()
    root = Path(args.rollout_dir)
    rows = []
    for d in sorted(root.iterdir(), key=lambda p: int(p.name)):
        if not (d / "meta.json").exists() or not (d / "rollout.npz").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if not meta.get("success"):
            continue
        z = np.load(d / "rollout.npz")
        q = z["qpos"].astype(np.float64)
        n = len(z["actions"])
        for t in range(n - 10):
            delta = float(q[t + 10] - q[t])
            if delta > args.delta_min:
                rows.append({
                    "task_id": int(d.name), "step": int(t),
                    "qpos_start": float(q[t]), "qpos_end_correct": float(q[t + 10]),
                    "correct_delta": delta,
                })
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r["step"])
    plan = ";".join(f"{tid}:{','.join(str(x) for x in sorted(steps))}" for tid, steps in sorted(by_task.items()))
    out = {"delta_min": args.delta_min, "n_points": len(rows), "n_rollouts": len(by_task),
           "plan": plan, "points": rows}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps({"n_points": len(rows), "n_rollouts": len(by_task),
                      "points_per_rollout": {k: len(v) for k, v in sorted(by_task.items())}},
                     indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
