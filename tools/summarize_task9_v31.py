#!/usr/bin/env python3
"""Collect comparable metrics for v3 and v3.1 experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("/root/workspace/wm_robust_vla")


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def action_means(d):
    out = {}
    if d is None:
        return out
    for v in ("correct", "opposite", "random"):
        out[v] = {
            "p1_mae": float(np.mean([d["per_l"][str(L)]["variants"][v]["p1_mae"] for L in range(10, 33)])),
            "latent_l1": float(np.mean([d["per_l"][str(L)]["variants"][v]["latent_l1"] for L in range(10, 33)])),
        }
    for v in ("opposite", "random"):
        out["corr_better_" + v] = float(np.mean([d["per_l"][str(L)]["sensitivity"][v]["frac_p_correct_better"] for L in range(10, 33)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/task9_value_v31/summary.json"))
    args = ap.parse_args()
    R = ROOT / "results"

    def pack(prefix):
        if prefix == "v3":
            ev = load(R / "task9_value_v3/eval_seed0_best_all.json")
            ac = load(R / "task9_value_v3/action_control_seed0_best.json")
            sp = load(R / "task9_value_v3/state_probe_seed0_best.json")
            br = load(R / "task9_value_v31_branch_v3.json")
            rn = load(R / "task9_value_v31_random_v3.json")
        else:
            ev = load(R / f"task9_value_v31/eval_{prefix}_all.json")
            ac = load(R / f"task9_value_v31/action_control_{prefix}.json")
            sp = load(R / f"task9_value_v31/state_probe_{prefix}.json")
            br = load(R / f"task9_value_v31/branch_{prefix}.json")
            rn = load(R / f"task9_value_v31/random_{prefix}.json")
        out = {"eval": ev, "action": action_means(ac), "state_probe": sp,
               "branch": br["overall"] if br else None,
               "random": {k: rn["per_l"][k] for k in ("10", "16", "24", "32")} if rn else None}
        if ev:
            out["dense_p0"] = ev["K0"]["dense_current"]["mae"]
            out["k1_progress"] = ev["K"]["1"]["steps"]["1"]["progress"]["mae"]
            out["k6_progress"] = ev["K"]["6"]["steps"]["6"]["progress"]["mae"]
            out["k1_latent"] = ev["K"]["1"]["steps"]["1"]["latent"]["l1"]
        return out

    summary = {k: pack(k) for k in ("v3", "algo", "rand", "cf", "cfdev", "cfadapter", "cfchannel", "cfcentered")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
