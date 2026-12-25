#!/usr/bin/env python3
"""Print v1-vs-v2 comparison tables (all valid windows)."""
import argparse
import json
from pathlib import Path


def f(x, n=3):
    return f"{float(x):.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-eval", required=True)
    ap.add_argument("--v2-eval", required=True)
    ap.add_argument("--v1-action", required=True)
    ap.add_argument("--v2-action", required=True)
    args = ap.parse_args()
    v1 = json.loads(Path(args.v1_eval).read_text())
    v2 = json.loads(Path(args.v2_eval).read_text())
    a1 = json.loads(Path(args.v1_action).read_text())
    a2 = json.loads(Path(args.v2_action).read_text())
    print("dense current")
    print("| model | p0 MAE | Pearson | Spearman |")
    print("|---|---:|---:|---:|")
    for name, d in (("v1", v1["dense_current"]), ("v2", v2["K0"]["dense_current"])):
        print("|", name, "|", f(d["mae"]), "|", f(d["pearson"]), "|", f(d["spearman"]), "|")
    print()
    print("K=1..3 metrics")
    print("| K | model | future MAE | future rho | reward MAE | reward rho | cum MAE | cum rho | visual L1 | visual dR2 |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for K in ("1", "2", "3"):
        for name, m in (("v1", v1["K"][K]), ("v2", v2["K"][K])):
            print("|", K, "|", name, "|", f(m["future"]["mae"]), "|", f(m["future"]["pearson"]),
                  "|", f(m["reward"]["mae"]), "|", f(m["reward"]["pearson"]),
                  "|", f(m["cum"]["mae"]), "|", f(m["cum"]["pearson"]),
                  "|", f(m["visual_aggregate"]["l1"]), "|", f(m["visual_aggregate"]["delta_r2_vs_persistence"]), "|")
    print()
    print("K=1 action control")
    print("| model | condition | state err | p1 MAE | reward MAE | visual L1 |")
    print("|---|---|---:|---:|---:|---:|")
    for name, a in (("v1", a1), ("v2", a2)):
        for cond in ("true", "shuffled", "mean_action"):
            r = a[cond]
            print("|", name, "|", cond, "|", f(r.get("state_err", float("nan")) if isinstance(r.get("state_err"), (int, float)) else r.get("delta_mae", float("nan"))),
                  "|", f(r["p1_mae"]), "|", f(r["reward_mae"]), "|", f(r["visual_l1"]), "|")


if __name__ == "__main__":
    main()
