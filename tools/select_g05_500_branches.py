#!/usr/bin/env python3
"""Select 500 informative G0.5 branch points from candidate collections.

Informative = final qpos range across correct/opposite/random > 0.05, matching
the original 10-point protocol. Multiple candidate directories can be passed;
they are concatenated before selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_DIRS = [
    "/root/workspace/vla-wm/results/g05_task9_action_scoring/branches_500_candidates",
    "/root/workspace/vla-wm/results/g05_task9_action_scoring/branches_500_extra",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate_dir", action="append", default=[])
    ap.add_argument("--output", default="/root/workspace/vla-wm/results/g05_task9_action_scoring/branches_500")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qpos_min_range", type=float, default=0.05)
    args = ap.parse_args()
    dirs = [Path(x) for x in (args.candidate_dir or DEFAULT_DIRS)]
    dirs = [d for d in dirs if (d / "branch_qpos.npy").exists()]
    if not dirs:
        raise SystemExit("no candidate directories")
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)

    q_parts, a_parts, s_parts, f_parts, points = [], [], [], [], []
    for src in dirs:
        q = np.load(src / "branch_qpos.npy")
        q_parts.append(q)
        a_parts.append(np.load(src / "branch_actions.npy"))
        s_parts.append(np.load(src / "branch_states8.npy")[:, :, 0])
        frames = np.load(src / "branch_frames.npy", mmap_mode="r")
        f_parts.append(np.asarray(frames[:, :, 0]))
        meta = json.loads((src / "meta.json").read_text())
        for i in range(len(q)):
            row = meta["branches"][3 * i]
            points.append({
                "source_dir": str(src),
                "task_id": int(row["task_id"]),
                "branch_step": int(row["branch_step"]),
                "qpos_start": float(row["qpos_start"]),
            })
    q = np.concatenate(q_parts)
    q1 = q[:, :, -1]
    rng = q1.max(1) - q1.min(1)
    informative = np.where(rng > args.qpos_min_range)[0]
    print("candidate points", len(q), "from", len(dirs), "dirs; informative", len(informative))
    if len(informative) < args.n:
        raise SystemExit(f"only {len(informative)} informative points; need {args.n}")
    rng_obj = np.random.default_rng(args.seed)
    if len(informative) > args.n:
        chosen = np.sort(rng_obj.choice(informative, size=args.n, replace=False))
    else:
        chosen = informative
    point_meta = []
    for idx in chosen:
        row = dict(points[int(idx)])
        row.update({
            "candidate_index": int(idx),
            "qpos_end": {v: float(q[idx, j, -1]) for j, v in enumerate(["correct", "opposite", "random"])},
            "qpos_range": float(rng[idx]),
        })
        point_meta.append(row)
    np.save(dst / "branch_actions.npy", np.concatenate(a_parts)[chosen])
    np.save(dst / "branch_qpos.npy", q[chosen])
    np.save(dst / "branch_states8_start.npy", np.concatenate(s_parts)[chosen])
    np.save(dst / "branch_frames_start.npy", np.concatenate(f_parts)[chosen])
    (dst / "meta.json").write_text(json.dumps({
        "sources": [str(x) for x in dirs], "n": int(args.n), "seed": args.seed,
        "qpos_min_range": args.qpos_min_range,
        "n_informative_candidates": int(len(informative)),
        "points": point_meta,
    }, indent=2))
    (dst / "selection.json").write_text(json.dumps({
        "n_candidates": int(len(q)), "n_informative": int(len(informative)),
        "selected_indices": [int(x) for x in chosen],
        "informative_indices": [int(x) for x in informative],
    }, indent=2))
    print("selected", len(chosen), "->", dst)
    print("rollouts", len({m["task_id"] for m in point_meta}),
          "min/max qpos_range", round(float(rng[chosen].min()), 4), round(float(rng[chosen].max()), 4))


if __name__ == "__main__":
    main()
