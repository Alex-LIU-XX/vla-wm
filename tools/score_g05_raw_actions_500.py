#!/usr/bin/env python3
"""Batch-score the large G0.5 raw-action branch dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/vla-wm")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
from prepare_task9_v31_data import state7_from_state8  # noqa: E402

DEV = "cuda"


def top1(a, b):
    return float(np.argmax(a) == np.argmax(b))


def pairwise(true, pred):
    ok = n = 0
    for i in range(len(true)):
        for j in range(i + 1, len(true)):
            if abs(true[i] - true[j]) < 1e-4:
                continue
            n += 1
            ok += ((true[i] > true[j]) == (pred[i] > pred[j]))
    return ok, n


def action_stats():
    D = np.load(ROOT / "data/task9_demo_actions.npz")
    ep = np.load("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/episode.npy").astype(np.int64)
    acts = []
    for e in range(383, 433):
        a = D[f"ep{e}_a"].copy().astype(np.float32)
        a[:, 6] = 1 - 2 * a[:, 6]
        acts.append(a)
    acts = np.concatenate(acts)
    trmask = np.isin(ep, range(383, 428))
    valid_next = np.zeros(len(ep), bool)
    valid_next[:-1] = ep[1:] == ep[:-1]
    am = acts[trmask & valid_next].mean(0)
    ast = np.maximum(acts[trmask & valid_next].std(0), 1e-6)
    return am, ast


def metrics(p1, p0, q1, q0):
    names = ["correct", "opposite", "random"]
    keep = (q1.max(1) - q1.min(1)) > 0.05
    t = [top1(q1[i], p1[i]) for i in range(len(q1)) if keep[i]]
    pw = [pairwise(q1[i], p1[i]) for i in range(len(q1)) if keep[i]]
    rho = float(spearmanr((p1[keep] - p0[keep]).reshape(-1),
                          (q1[keep] - q0[keep]).reshape(-1)).correlation)
    rho_abs = float(spearmanr(p1[keep].reshape(-1), q1[keep].reshape(-1)).correlation)
    top1_n = int(sum(t))
    pair_ok, pair_n = sum(a for a, _ in pw), sum(b for _, b in pw)
    select_correct = int(sum(np.argmax(p1[i]) == 0 for i in range(len(q1)) if keep[i]))
    pair_types = {}
    true_best_counts = {n: 0 for n in names}
    best_selected = {n: 0 for n in names}
    for i in range(len(q1)):
        if not keep[i]:
            continue
        tb = int(np.argmax(q1[i])); pb = int(np.argmax(p1[i]))
        true_best_counts[names[tb]] += 1
        best_selected[names[tb]] += int(tb == pb)
        for a in range(3):
            for b in range(a + 1, 3):
                if abs(q1[i, a] - q1[i, b]) < 1e-4:
                    continue
                key = f"{names[a]}_vs_{names[b]}"
                rec = pair_types.setdefault(key, {"ok": 0, "n": 0})
                rec["n"] += 1
                rec["ok"] += int((q1[i, a] > q1[i, b]) == (p1[i, a] > p1[i, b]))
    n_inf = int(keep.sum())
    return {
        "n_points": int(len(q1)), "n_informative": n_inf,
        "top1": top1_n / n_inf, "top1_n": f"{top1_n}/{n_inf}",
        "pairwise": pair_ok / pair_n, "pairwise_n": f"{pair_ok}/{pair_n}",
        "spearman_delta": rho, "spearman_abs": rho_abs,
        "select_correct": select_correct / n_inf,
        "select_correct_n": f"{select_correct}/{n_inf}",
        "pairwise_by_type": pair_types,
        "true_best_counts": true_best_counts, "best_selected": best_selected,
        "p1_mean": float(p1[keep].mean()), "q1_mean": float(q1[keep].mean()),
        "p1_q1_mae": float(np.abs(p1[keep] - q1[keep]).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data_dir", default=str(ROOT / "results/g05_task9_action_scoring/branches_500"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    d = Path(args.data_dir)
    raw = np.load(d / "branch_actions.npy").astype(np.float32)
    s8 = np.load(d / "branch_states8_start.npy").astype(np.float32)
    q = np.load(d / "branch_qpos.npy").astype(np.float32)
    feats = np.load(d / "branch_features_start.npy", mmap_mode="r")
    if args.limit:
        raw, s8, q = raw[:args.limit], s8[:args.limit], q[:args.limit]
        feats = feats[:args.limit * 3]
    P = len(raw)
    N = P * 3
    feats = feats.reshape(N, 256, 1408)
    s7 = state7_from_state8(s8)
    flat_s7 = s7.reshape(N, 7)
    raw_flat = raw.reshape(N, 10, 7)
    am, ast = action_stats()
    norm_flat = (raw_flat - am) / ast
    Araw = torch.from_numpy(raw_flat).to(DEV)
    Anorm = torch.from_numpy(norm_flat.astype(np.float32)).to(DEV)
    lengths = torch.full((N,), 10, dtype=torch.long, device=DEV)

    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV31(base).to(DEV)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()

    p0_all, p1_all = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, N, args.batch):
            b = min(args.batch, N - i)
            F = torch.from_numpy(np.array(feats[i:i + b], copy=True)).to(DEV).float()
            S = torch.from_numpy(flat_s7[i:i + b]).to(DEV).float()
            z = model.encode(F, S)
            p0 = model.process(z).float().cpu().numpy().reshape(-1)
            _, outs = model.rollout(z, [Araw[i:i + b]], [Anorm[i:i + b]], lengths[i:i + b])
            p1 = outs[0]["value_next"].float().cpu().numpy().reshape(-1)
            p0_all.append(p0); p1_all.append(p1)
            if i % (args.batch * 8) == 0:
                print(f"scored {i + b}/{N}", flush=True)
    p0 = np.concatenate(p0_all).reshape(P, 3)
    p1 = np.concatenate(p1_all).reshape(P, 3)
    q0 = q[:, :, 0]
    q1 = q[:, :, -1]
    result = {
        "checkpoint": args.checkpoint, "name": args.name, "data_dir": str(d),
        "n_points": P, "batch": args.batch,
        **metrics(p1, p0, q1, q0),
        "p0": p0.tolist(), "p1": p1.tolist(), "q0": q0.tolist(), "q1": q1.tolist(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if out.exists():
        try:
            old = json.loads(out.read_text())
        except Exception:
            old = {}
    old[args.name] = result
    out.write_text(json.dumps(old, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("p0", "p1", "q0", "q1")}, indent=2))


if __name__ == "__main__":
    main()
