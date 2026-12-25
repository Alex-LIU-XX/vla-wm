#!/usr/bin/env python3
"""Print compact Markdown tables from the task-9 value evaluation JSON."""
import argparse
import json
from pathlib import Path

import numpy as np


def f(x, n=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        if np.isnan(x):
            return "n/a"
    except Exception:
        pass
    return f"{float(x):.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--val-log", default="")
    args = ap.parse_args()
    m = json.loads(Path(args.eval).read_text())

    if args.val_log:
        vals = [json.loads(x) for x in Path(args.val_log).read_text().splitlines() if x.strip()]
        means = [v["val"]["mean_total"] for v in vals]
        best_i = int(np.argmin(means))
        print("val best step", vals[best_i]["step"], "best mean_total", f(means[best_i], 4),
              "final mean_total", f(means[-1], 4), "initial", f(means[0], 4))
        print()
        print("best-step validation losses")
        print("| K | visual | state | value | reward | cum | total |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        bv = vals[best_i]["val"]
        for K in ("1", "2", "3"):
            row = bv[str(K)]
            print("|", K, "|", f(row["dyn"]), "|", f(row["state"]), "|", f(row["value"]),
                  "|", f(row["reward"]), "|", f(row["cum"]), "|", f(row["total"]), "|")
        print()

    d = m.get("dense_current", {})
    print("dense current (all val frames):", " ".join(
        f"{k}={f(d.get(k), 4)}" for k in ("n", "mae", "pearson", "spearman")
    ))
    print()

    print("value/reward metrics")
    print("| K | n_windows | p0 MAE | p0 ρ | future MAE | future ρ | reward MAE | reward ρ | cum MAE | cum ρ |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for K in ("1", "2", "3"):
        k = m["K"][K]
        print("|", K, "|", k["n_windows"], "|", f(k["current"]["mae"]), "|", f(k["current"]["pearson"]),
              "|", f(k["future"]["mae"]), "|", f(k["future"]["pearson"]),
              "|", f(k["reward"]["mae"]), "|", f(k["reward"]["pearson"]),
              "|", f(k["cum"]["mae"]), "|", f(k["cum"]["pearson"]), "|")
    print()

    print("visual/state metrics")
    print("| K | visual L1 | persist L1 | visual ΔR² | state Δ MAE | zero Δ MAE | next pos | next rot (deg) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for K in ("1", "2", "3"):
        k = m["K"][K]
        print("|", K, "|", f(k["visual_aggregate"]["l1"]), "|", f(k["visual_aggregate"]["persist_l1"]),
              "|", f(k["visual_aggregate"]["delta_r2_vs_persistence"]),
              "|", f(k["state_aggregate"]["delta_mae"]), "|", f(k["state_aggregate"]["zero_delta_mae"]),
              "|", f(k["state_aggregate"]["next_pos_mae"]), "|", f(k["state_aggregate"]["next_rot_deg"]), "|")
    print()

    print("final-step metrics")
    print("| K | visual L1 | next pos | next rot (deg) | progress MAE | reward MAE | cum MAE |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for K in ("1", "2", "3"):
        s = m["K"][K]["steps"][K]
        print("|", K, "|", f(s["visual"]["l1"]), "|", f(s["state"]["next_pos_mae"]),
              "|", f(s["state"]["next_rot_deg"]), "|", f(s["progress"]["mae"]),
              "|", f(s["reward"]["mae"]), "|", f(s["cum"]["mae"]), "|")


if __name__ == "__main__":
    main()
