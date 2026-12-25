#!/usr/bin/env python3
"""Score G0.5 raw-action branches with arbitrary v3.1/v3.2 checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code")); sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
from prepare_task9_v31_data import state7_from_state8  # noqa: E402

DEV = "cuda"
BASE = ROOT / "results/g05_task9_action_scoring"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", default="v32_raw")
    ap.add_argument("--out", default=str(BASE / "raw_action_v32_scoring.json"))
    args = ap.parse_args()
    out_path = Path(args.out)

    D = np.load(ROOT / "data/task9_demo_actions.npz")
    ep = np.load("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz/episode.npy").astype(np.int64)
    acts = []
    for e in range(383, 433):
        a = D[f"ep{e}_a"].copy().astype(np.float32)
        a[:, 6] = 1 - 2 * a[:, 6]
        acts.append(a)
    acts = np.concatenate(acts)
    trmask = np.isin(ep, range(383, 428))
    valid_next = np.zeros(len(ep), bool); valid_next[:-1] = ep[1:] == ep[:-1]
    am = acts[trmask & valid_next].mean(0)
    ast = np.maximum(acts[trmask & valid_next].std(0), 1e-6)

    raw = np.load(BASE / "branches/branch_actions.npy").reshape(-1, 3, 10, 7).astype(np.float32)
    s8 = np.load(BASE / "branches/branch_states8.npy")
    s7 = state7_from_state8(s8)
    q = np.load(BASE / "branches/branch_qpos.npy").astype(np.float32)
    q1, q0 = q[:, :, -1], q[:, :, 0]
    feats = np.load(BASE / "branches/features_ext_2ac.npy").reshape(len(s8), 3, 11, 256, 1408)
    F0 = torch.from_numpy(np.asarray(feats[:, :, 0])).to(DEV).float()
    S = torch.from_numpy(s7[:, :, 0].astype(np.float32)).to(DEV)
    Araw = torch.from_numpy(raw).to(DEV).float()
    Anorm = torch.from_numpy((raw - am) / ast).to(DEV).float()
    keep = (q1.max(1) - q1.min(1)) > 0.05

    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV31(base).to(DEV)
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()

    p0all, p1all = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for pi in range(len(s8)):
            pp0, pp1 = [], []
            for b in range(3):
                z = model.encode(F0[pi, b:b + 1], S[pi, b:b + 1])
                _, outs = model.rollout(z, [Araw[pi, b:b + 1]], [Anorm[pi, b:b + 1]],
                                        torch.tensor([10], device=DEV))
                pp0.append(float(model.process(z).view(-1)[0]))
                pp1.append(float(outs[0]["value_next"].view(-1)[0]))
            p0all.append(pp0); p1all.append(pp1)
    p0 = np.asarray(p0all); p1 = np.asarray(p1all)
    t = [top1(q1[i], p1[i]) for i in range(len(q1)) if keep[i]]
    pw = [pairwise(q1[i], p1[i]) for i in range(len(q1)) if keep[i]]
    rho = float(spearmanr((p1[keep] - p0[keep]).reshape(-1),
                          (q1[keep] - q0[keep]).reshape(-1)).correlation)
    result = {
        "checkpoint": args.checkpoint,
        "name": args.name,
        "top1": float(np.mean(t)),
        "top1_n": f"{int(sum(t))}/{len(t)}",
        "pairwise": float(sum(a for a, _ in pw) / sum(b for _, b in pw)),
        "pairwise_n": f"{sum(a for a, _ in pw)}/{sum(b for _, b in pw)}",
        "spearman_delta": rho,
        "p0": p0.tolist(), "p1": p1.tolist(), "q1": q1.tolist(), "q0": q0.tolist(),
    }
    old = {}
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text())
        except Exception:
            old = {}
    old[args.name] = result
    out_path.write_text(json.dumps(old, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("p0", "p1", "q1", "q0")}, indent=2))


if __name__ == "__main__":
    main()
