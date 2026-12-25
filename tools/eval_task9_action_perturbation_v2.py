#!/usr/bin/env python3
"""Action-perturbation test for the Task 9 v2 deterministic-state model.

For each validation window (start s, length L, one transition K=1), compare:

- correct: the true DROID action block a_s..a_{s+L-1};
- opposite: every action delta negated (-a);
- random: an action block of length L taken from another validation window.

We report the value/score at the target (p1), the visual latent prediction
error vs the true future latent, state integration error, and the sensitivity
of the score / visual latent to the action perturbation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
import evaluate_task9_vjepa_value_v2 as E2  # noqa: E402
import evaluate_task9_vjepa_value as E1  # noqa: E402

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
ALL_L = list(range(1, 33))
VARIANTS = ("correct", "opposite", "random")


def corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/task9_vjepa_value_v2_seed0_best.pt")
    ap.add_argument("--out", default=str(ROOT / "results/task9_value_v2_viewer/action_perturbation.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = len(ids); offsets[e] = int(ids[0])
    valid_next = np.zeros(len(ep), dtype=bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid_next
    mean = action[tr].mean(0).astype(np.float32)
    std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    an = (action - mean) / std
    sets = {L: np.asarray([
        s for e in VAL_EPS for s in range(offsets[e], offsets[e] + lengths[e] - L)
    ], dtype=np.int64) for L in ALL_L}
    model = E2.load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    per_l = {}
    for L in ALL_L:
        starts = sets[L]
        n = len(starts)
        if n == 0:
            continue
        rng = np.random.default_rng(args.seed + L)
        pool = starts
        rec = {v: {"p": [], "true": [], "visual_l1": [], "persist_l1": [], "visual_motion": [],
                   "true_motion": [], "state_err": []} for v in VARIANTS}
        vis = {v: [] for v in VARIANTS}
        for i in range(0, n, args.batch):
            st = starts[i:i + args.batch]
            B = len(st)
            targets = st + L
            s0 = torch.from_numpy(state[st]).to(DEV).float()
            v0_raw = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
            v0 = F.layer_norm(v0_raw, (1408,))
            vt = F.layer_norm(torch.from_numpy(np.asarray(feats[targets])).to(DEV).float(), (1408,))
            s1_true = torch.from_numpy(state[targets]).to(DEV).float()
            lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
            raw_true = torch.zeros(B, 32, 7, device=DEV)
            raw_rand = torch.zeros(B, 32, 7, device=DEV)
            nm_true = torch.zeros(B, 32, 7, device=DEV)
            nm_rand = torch.zeros(B, 32, 7, device=DEV)
            for j, s in enumerate(st):
                raw_true[j, :L] = torch.from_numpy(action[s:s + L]).float().to(DEV)
                nm_true[j, :L] = torch.from_numpy(an[s:s + L]).float().to(DEV)
                r = int(pool[rng.integers(0, len(pool))])
                if len(pool) > 1:
                    while r == int(s):
                        r = int(pool[rng.integers(0, len(pool))])
                raw_rand[j, :L] = torch.from_numpy(action[r:r + L]).float().to(DEV)
                nm_rand[j, :L] = torch.from_numpy(an[r:r + L]).float().to(DEV)
            blocks = {
                "correct": (raw_true, nm_true),
                "opposite": (-raw_true, -nm_true),
                "random": (raw_rand, nm_rand),
            }
            for v in VARIANTS:
                raw, nm = blocks[v]
                with autocast():
                    _, outs = model.rollout(v0_raw, s0, [raw], [nm], lengths_t)
                p1 = outs[0]["value_next"].view(-1).float()
                visual = outs[0]["visual"].float()
                sp = outs[0]["state"].float()
                rec[v]["p"].extend(p1.cpu().numpy().tolist())
                rec[v]["true"].extend(progress[targets].astype(float).tolist())
                rec[v]["visual_l1"].extend((visual - vt).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
                rec[v]["persist_l1"].extend((v0 - vt).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
                rec[v]["visual_motion"].extend((visual - v0).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
                rec[v]["true_motion"].extend((vt - v0).abs().mean(dim=(1, 2)).cpu().numpy().tolist())
                rec[v]["state_err"].extend((sp - s1_true).abs().mean(1).cpu().numpy().tolist())
                vis[v].append(visual.cpu())
        p = {v: np.asarray(rec[v]["p"]) for v in VARIANTS}
        true = np.asarray(rec["correct"]["true"])
        out = {"n": int(n), "L": int(L), "variants": {}, "sensitivity": {}}
        for v in VARIANTS:
            pr, sr = corr(p[v], true)
            vals = {k: np.asarray(rec[v][k]) for k in ("visual_l1", "persist_l1", "visual_motion", "true_motion", "state_err")}
            out["variants"][v] = {
                "p1_mae": float(np.mean(np.abs(p[v] - true))),
                "p1_rmse": float(np.sqrt(np.mean((p[v] - true) ** 2))),
                "p1_pearson": pr,
                "p1_spearman": sr,
                "p1_mean": float(np.mean(p[v])),
                "true_mean": float(np.mean(true)),
                "visual_l1": float(np.mean(vals["visual_l1"])),
                "visual_persist_l1": float(np.mean(vals["persist_l1"])),
                "visual_motion": float(np.mean(vals["visual_motion"])),
                "true_motion": float(np.mean(vals["true_motion"])),
                "state_err": float(np.mean(vals["state_err"])),
            }
        for other in ("opposite", "random"):
            out["sensitivity"][other] = {
                "p_abs": float(np.mean(np.abs(p[other] - p["correct"]))),
                "p_signed": float(np.mean(p[other] - p["correct"])),
                "visual_shift": float(np.mean(np.concatenate([
                    (vis["correct"][b] - vis[other][b]).abs().mean(dim=(1, 2)).numpy()
                    for b in range(len(vis["correct"]))
                ]))),
                "state_shift": float(np.mean(np.abs(
                    np.asarray(rec[other]["state_err"]) - np.asarray(rec["correct"]["state_err"])))),
                "frac_correct_better": float(np.mean(np.abs(p["correct"] - true) < np.abs(p[other] - true))),
                "visual_frac_correct_better": float(np.mean(
                    np.asarray(rec["correct"]["visual_l1"]) < np.asarray(rec[other]["visual_l1"]))),
            }
        per_l[str(L)] = out
        print(f"L={L:2d} n={n:4d} | p1 MAE correct={out['variants']['correct']['p1_mae']:.4f} "
              f"opp={out['variants']['opposite']['p1_mae']:.4f} rand={out['variants']['random']['p1_mae']:.4f} "
              f"| |dp| opp={out['sensitivity']['opposite']['p_abs']:.4f} rand={out['sensitivity']['random']['p_abs']:.4f} "
              f"| visL1 corr={out['variants']['correct']['visual_l1']:.4f} opp={out['variants']['opposite']['visual_l1']:.4f} "
              f"rand={out['variants']['random']['visual_l1']:.4f}", flush=True)

    summary = {
        "checkpoint": args.checkpoint,
        "test": "K=1 action perturbation; correct vs sign-negated opposite vs random validation action block",
        "definition": {
            "correct": "true 7D DROID state-delta block a_s..a_{s+L-1}",
            "opposite": "elementwise negation -a of the true block",
            "random": "a length-L action block sampled from a different validation window (same L)",
            "K": 1,
            "val_eps": VAL_EPS,
            "L_list": ALL_L,
        },
        "per_l": per_l,
        "elapsed_sec": time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print("wrote", args.out, "elapsed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
