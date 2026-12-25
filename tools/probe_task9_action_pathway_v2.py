#!/usr/bin/env python3
"""Diagnostic: where does action-conditioned value sensitivity come from?

For each variant (correct/opposite/random), compute:
  full            = value_head(pred visual, pred state)       [normal p1]
  visual-oracle   = value_head(pred visual, true target state) [true state]
  state-oracle    = value_head(true target visual, pred state) [true visual]
  oracle          = value_head(true target visual, true state)

This is a diagnostic, not a trained setting.  If the action effect remains
with true state, the predicted visual latent contains action information; if
it disappears, the normal p1 action sensitivity is mostly carried by state.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.models.ac_value_predictor import pool_visual_tokens  # noqa: E402
import evaluate_task9_vjepa_value_v2 as E2  # noqa: E402

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
L_LIST = [1, 8, 10, 16, 24, 32]
VARIANTS = ("correct", "opposite", "random")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v2/task9_vjepa_value_v2_seed0_best.pt")
    ap.add_argument("--out", default=str(ROOT / "results/task9_value_v2_viewer/action_pathway_probe.json"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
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
    mean = action[tr].mean(0).astype(np.float32); std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    an = (action - mean) / std
    model = E2.load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out = {}
    for L in L_LIST:
        starts = np.asarray([s for e in VAL_EPS for s in range(offsets[e], offsets[e] + lengths[e] - L)], dtype=np.int64)
        rng = np.random.default_rng(args.seed + L)
        pool = starts
        rec = {v: {k: [] for k in ("full", "visual_oracle", "state_oracle", "oracle")} for v in VARIANTS}
        for i in range(0, len(starts), 32):
            st = starts[i:i + 32]; B = len(st); targets = st + L
            s0 = torch.from_numpy(state[st]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
            vt = F.layer_norm(torch.from_numpy(np.asarray(feats[targets])).to(DEV).float(), (1408,))
            s1 = torch.from_numpy(state[targets]).to(DEV).float()
            lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
            raw_true = torch.zeros(B, 32, 7, device=DEV); nm_true = torch.zeros(B, 32, 7, device=DEV)
            raw_rand = torch.zeros(B, 32, 7, device=DEV); nm_rand = torch.zeros(B, 32, 7, device=DEV)
            for j, s in enumerate(st):
                raw_true[j, :L] = torch.from_numpy(action[s:s + L]).float().to(DEV)
                nm_true[j, :L] = torch.from_numpy(an[s:s + L]).float().to(DEV)
                r = int(pool[rng.integers(0, len(pool))])
                if len(pool) > 1:
                    while r == int(s): r = int(pool[rng.integers(0, len(pool))])
                raw_rand[j, :L] = torch.from_numpy(action[r:r + L]).float().to(DEV)
                nm_rand[j, :L] = torch.from_numpy(an[r:r + L]).float().to(DEV)
            blocks = {"correct": (raw_true, nm_true), "opposite": (-raw_true, -nm_true), "random": (raw_rand, nm_rand)}
            with autocast():
                s1_token = model.encode_state(s1)
                for v in VARIANTS:
                    raw, nm = blocks[v]
                    _, outs = model.rollout(v0, s0, [raw], [nm], lengths_t)
                    o = outs[0]
                    p_full = o["value_next"].view(-1).float()
                    p_vis_oracle = model.value_head(pool_visual_tokens(o["visual"]), s1_token).view(-1).float()
                    p_state_oracle = model.value_head(pool_visual_tokens(vt), o["state_token"]).view(-1).float()
                    p_oracle = model.value_head(pool_visual_tokens(vt), s1_token).view(-1).float()
                    rec[v]["full"].extend(p_full.cpu().numpy().tolist())
                    rec[v]["visual_oracle"].extend(p_vis_oracle.cpu().numpy().tolist())
                    rec[v]["state_oracle"].extend(p_state_oracle.cpu().numpy().tolist())
                    rec[v]["oracle"].extend(p_oracle.cpu().numpy().tolist())
        o = {"n": len(starts), "L": L, "variants": {}}
        for v in VARIANTS:
            true = progress[np.asarray([s + L for s in starts])]
            ao = np.asarray(rec[v]["oracle"])
            o["variants"][v] = {
                "full_mae": float(np.mean(np.abs(np.asarray(rec[v]["full"]) - true))),
                "visual_oracle_mae": float(np.mean(np.abs(np.asarray(rec[v]["visual_oracle"]) - true))),
                "state_oracle_mae": float(np.mean(np.abs(np.asarray(rec[v]["state_oracle"]) - true))),
                "oracle_mae": float(np.mean(np.abs(ao - true))),
                "full_abs_vs_correct": float(np.mean(np.abs(np.asarray(rec[v]["full"]) - np.asarray(rec["correct"]["full"])))),
                "visual_oracle_abs_vs_correct": float(np.mean(np.abs(np.asarray(rec[v]["visual_oracle"]) - np.asarray(rec["correct"]["visual_oracle"])))),
                "state_oracle_abs_vs_correct": float(np.mean(np.abs(np.asarray(rec[v]["state_oracle"]) - np.asarray(rec["correct"]["state_oracle"])))),
            }
        out[str(L)] = o
        print(L, {v: round(o["variants"][v]["full_abs_vs_correct"], 4) for v in VARIANTS}, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
