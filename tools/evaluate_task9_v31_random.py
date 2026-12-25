#!/usr/bin/env python3
"""Evaluate a latent transition model on held-out random-arm trajectories.

Random-arm data is never trained on these 10 episodes (ids 1040-1049).
Reports K=1/2 latent L1 and persistence at L=10,16,24,32.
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
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
from src.models.ac_value_predictor_v3 import ACValuePredictorV3  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))
DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
DATA31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
VAL_EPS = list(range(1040, 1050))
TRAIN_EPS = list(range(383, 428))


def load_model(ckpt, use_v3=False):
    enc, base = vjepa2_ac_vit_giant(pretrained=False); del enc
    model = (ACValuePredictorV3 if use_v3 else ACValuePredictorV31)(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-l", type=int, default=8)
    ap.add_argument("--v3", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(args.checkpoint, use_v3=args.v3)

    ep = np.load(DATA / "episode.npy").astype(np.int64)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    valid = np.zeros(len(ep), bool); valid[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid
    am = action[tr].mean(0).astype(np.float32); ast = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)

    rep = np.load(DATA31 / "random_episode.npy").astype(np.int64)
    state = np.load(DATA31 / "random_state7.npy").astype(np.float32)
    ra = np.load(DATA31 / "random_action_delta.npy").astype(np.float32)
    ran = (ra - am) / ast
    feats = np.load(DATA31 / "random_features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in np.unique(rep):
        ids = np.where(rep == e)[0]
        lengths[int(e)] = int(len(ids)); offsets[int(e)] = int(ids[0])
    out = {"checkpoint": args.checkpoint, "use_v3": bool(args.v3), "per_l": {}}
    rng = np.random.default_rng(0)
    for L in (10, 16, 24, 32):
        starts = []
        for e in VAL_EPS:
            n = lengths[e] - 2 * L
            if n > 0:
                starts.extend(range(offsets[e], offsets[e] + n))
        starts = np.asarray(starts)
        n = min(args.per_l, len(starts))
        starts = starts[np.sort(rng.choice(len(starts), size=n, replace=False))]
        rec = {"correct": [], "persist": []}
        for K in (1, 2):
            rec[f"K{K}"] = []
        for i in range(0, n, 16):
            st = starts[i:i + 16]; B = len(st)
            s0 = torch.from_numpy(state[st]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = model.encode(v0, s0).detach()
            per_k = {1: [], 2: []}
            for K in (1, 2):
                z = z0
                for k in range(1, K + 1):
                    raw = torch.zeros(B, 32, 7, device=DEV); nm = torch.zeros(B, 32, 7, device=DEV)
                    for j, s in enumerate(st):
                        raw[j, :L] = torch.from_numpy(ra[s + (k - 1) * L:s + k * L]).float()
                        nm[j, :L] = torch.from_numpy(ran[s + (k - 1) * L:s + k * L]).float()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = model.transition(z, raw, nm, torch.full((B,), L, device=DEV, dtype=torch.long)).float()
                ti = st + K * L
                vt = F.layer_norm(torch.from_numpy(np.asarray(feats[ti])).to(DEV).float(), (1408,))
                stt = torch.from_numpy(state[ti]).to(DEV).float()
                zt = model.encode(vt, stt).detach().float()
                per_k[K].append((z - zt).abs().mean(dim=(1, 2)).cpu().numpy())
            rec["correct"] = per_k
            # persistence at L
            ti = st + L
            vt = F.layer_norm(torch.from_numpy(np.asarray(feats[ti])).to(DEV).float(), (1408,))
            stt = torch.from_numpy(state[ti]).to(DEV).float()
            zt = model.encode(vt, stt).detach().float()
            rec["persist"].append((z0 - zt).abs().mean(dim=(1, 2)).cpu().numpy())
        out["per_l"][str(L)] = {
            "n": int(n),
            "K1_l1": float(np.mean(np.concatenate(rec["correct"][1]))) if rec["correct"][1] else None,
            "K2_l1": float(np.mean(np.concatenate(rec["correct"][2]))) if rec["correct"][2] else None,
            "persist_l1": float(np.mean(np.concatenate(rec["persist"]))) if rec["persist"] else None,
        }
        print(L, out["per_l"][str(L)], flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
