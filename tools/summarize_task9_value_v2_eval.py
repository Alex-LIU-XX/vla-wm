#!/usr/bin/env python3
"""Print compact Markdown tables for the v2 K=0..6 evaluation."""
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
    ap.add_argument("--val-log", required=True)
    args = ap.parse_args()
    m = json.loads(Path(args.eval).read_text())
    vals = [json.loads(x) for x in Path(args.val_log).read_text().splitlines() if x.strip()]
    means = [v["val"]["mean_total"] for v in vals]
    bi = int(np.argmin(means))
    print("val best step", vals[bi]["step"], "best mean", f(means[bi], 4),
          "final", f(means[-1], 4), "initial", f(means[0], 4))
    print()
    print("best-step val losses")
    print("| K | visual | value | reward | cum | total |")
    print("|---:|---:|---:|---:|---:|---:|")
    for K in range(0, 7):
        r = vals[bi]["val"][str(K)]
        print("|", K, "|", f(r["dyn"]), "|", f(r["value"]), "|", f(r["reward"]),
              "|", f(r["cum"]), "|", f(r["total"]), "|")
    print()
    d = m["K0"]["dense_current"]
    print("dense current", {k: f(d[k], 4) for k in ("n", "mae", "rmse", "pearson", "spearman")})
    print()
    print("value/reward (K=1..6)")
    print("| K | n | p0 MAE | p0 rho | future MAE | future rho | reward MAE | reward rho | cum MAE | cum rho |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for K in range(1, 7):
        k = m["K"][str(K)]
        print("|", K, "|", k["n_windows"], "|", f(k["current"]["mae"]), "|", f(k["current"]["pearson"]),
              "|", f(k["future"]["mae"]), "|", f(k["future"]["pearson"]),
              "|", f(k["reward"]["mae"]), "|", f(k["reward"]["pearson"]),
              "|", f(k["cum"]["mae"]), "|", f(k["cum"]["pearson"]), "|")
    print()
    print("visual/state closure (K=1..6)")
    print("| K | visual L1 | persist L1 | visual dR2 | state closure mean | state closure max |")
    print("|---:|---:|---:|---:|---:|---:|")
    for K in range(1, 7):
        k = m["K"][str(K)]
        print("|", K, "|", f(k["visual_aggregate"]["l1"]), "|", f(k["visual_aggregate"]["persist_l1"]),
              "|", f(k["visual_aggregate"]["delta_r2_vs_persistence"]),
              "|", f(k["state_aggregate"]["closure_mean"], 8), "|", f(k["state_aggregate"]["closure_max"], 8), "|")
    print()
    print("final-step metrics (K=1..6)")
    print("| K | visual L1 | progress MAE | reward MAE | cum MAE | state closure |")
    print("|---:|---:|---:|---:|---:|---:|")
    for K in range(1, 7):
        s = m["K"][str(K)]["steps"][str(K)]
        print("|", K, "|", f(s["visual"]["l1"]), "|", f(s["progress"]["mae"]),
              "|", f(s["reward"]["mae"]), "|", f(s["cum"]["mae"]),
              "|", f(s["state"]["closure_mean"], 8), "|")


if __name__ == "__main__":
    main()
