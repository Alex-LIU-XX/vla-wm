#!/usr/bin/env python3
"""Evaluate v3.1 on true counterfactual branch targets.

For each validation branch point and L=10..32, compare the predicted latent
for correct / opposite / random actions against the *true* future latent of
each branch.  Reports:
  * per-branch latent L1 / mean / deviation error;
  * 3x3 cross-target distance matrix (prediction branch x target branch);
  * action-target matching accuracy (argmin of each row);
  * state-readout error.
All metrics are latent-only (no state input/output at inference).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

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
VAL_EPS = list(range(428, 433))
TRAIN_EPS = list(range(383, 428))
NAMES = ["correct", "opposite", "random"]


def load_model(ckpt, use_v3=False):
    enc, base = vjepa2_ac_vit_giant(pretrained=False); del enc
    model = (ACValuePredictorV3 if use_v3 else ACValuePredictorV31)(base).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def state_repr(s):
    return torch.cat([s[..., :3], torch.sin(s[..., 3:4]), torch.cos(s[..., 3:4]), s[..., 4:7]], dim=-1)


def state_raw(r):
    roll = torch.atan2(r[..., 3], r[..., 4])
    return torch.cat([r[..., :3], roll[..., None], r[..., 5:]], dim=-1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--v3", action="store_true", help="load a v3 (no action_film/state_readout) checkpoint")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(args.checkpoint, use_v3=args.v3)

    # action stats from demo train split
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    valid = np.zeros(len(ep), bool); valid[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid
    am = action[tr].mean(0).astype(np.float32); ast = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    am_t = torch.from_numpy(am).to(DEV); ast_t = torch.from_numpy(ast).to(DEV)

    bep = np.load(DATA31 / "branch_episode.npy").astype(np.int64)
    bp = np.load(DATA31 / "branch_point.npy").astype(np.int64)
    bvalid = np.load(DATA31 / "branch_valid.npy")
    bL = np.load(DATA31 / "branch_L.npy").astype(np.int64)
    start_idx = np.load(DATA31 / "branch_start_feat_idx.npy").astype(np.int64)
    target_idx = np.load(DATA31 / "branch_target_feat_idx.npy").astype(np.int64)
    start_state = np.load(DATA31 / "branch_start_state7.npy").astype(np.float32)
    target_state = np.load(DATA31 / "branch_target_state7.npy").astype(np.float32)
    actions = np.load(DATA31 / "branch_action_delta.npy").astype(np.float32)
    feats = np.load(DATA31 / "branch_features_ext_2ac.npy", mmap_mode="r")

    rows = []
    for bi in range(len(bep)):
        if int(bep[bi]) not in VAL_EPS:
            continue
        for li, L in enumerate(bL):
            if bvalid[bi, 0, li] and bvalid[bi, 1, li] and bvalid[bi, 2, li]:
                rows.append((bi, li))
    rows = np.asarray(rows, np.int64)
    print("val branch triplets", len(rows), flush=True)

    # collect detailed per-triplet metrics
    per = []
    for i in range(0, len(rows), args.batch):
        sel = rows[i:i + args.batch]
        bi, li = sel[:, 0], sel[:, 1]
        s0 = torch.from_numpy(start_state[bi]).to(DEV).float()
        v0 = torch.from_numpy(np.asarray(feats[start_idx[bi]])).to(DEV).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = model.encode(v0, s0)
            preds, targs, s_mae = [], [], []
            for k in range(3):
                a = torch.from_numpy(actions[bi, k, :, :]).to(DEV)  # [B,32,7]
                an = (a - am_t) / ast_t
                z = model.transition(z0, a, an, torch.from_numpy(bL[li]).to(DEV).long()).float()
                ti = torch.from_numpy(target_idx[bi, k, li]).to(DEV).long()
                vt = torch.nn.functional.layer_norm(
                    torch.from_numpy(np.asarray(feats[ti.cpu().numpy()])).to(DEV).float(), (1408,))
                st = torch.from_numpy(target_state[bi, k, li]).to(DEV).float()
                zt = model.encode(vt, st).detach().float()
                preds.append(z); targs.append(zt)
                if hasattr(model, "read_state"):
                    pr = state_raw(model.read_state(z).float()).cpu().numpy()
                    err = np.abs(pr - target_state[bi, k, li])
                    err[:, 3] = np.minimum(err[:, 3], 2 * np.pi - err[:, 3])
                    s_mae.append(err.mean(1))
                else:
                    s_mae.append(np.full(len(sel), np.nan))
        # distances per sample
        for j in range(len(sel)):
            D = np.zeros((3, 3)); Dd = np.zeros((3, 3)); Dm = np.zeros((3, 3))
            for a in range(3):
                for b in range(3):
                    D[a, b] = float((preds[a][j] - targs[b][j]).abs().mean())
                    pa = preds[a][j] - preds[a][j].mean(0, keepdim=True)
                    tb = targs[b][j] - targs[b][j].mean(0, keepdim=True)
                    Dd[a, b] = float((pa - tb).abs().mean())
                    Dm[a, b] = float((preds[a][j].mean(0) - targs[b][j].mean(0)).abs().mean())
            per.append({
                "L": int(bL[li[j]]), "D": D.tolist(), "Dd": Dd.tolist(), "Dm": Dm.tolist(),
                "own": [D[k, k] for k in range(3)],
                "own_dev": [Dd[k, k] for k in range(3)],
                "own_mean": [Dm[k, k] for k in range(3)],
                "match": float(np.mean(np.argmin(D, 1) == np.arange(3))),
                "match_dev": float(np.mean(np.argmin(Dd, 1) == np.arange(3))),
                "match_mean": float(np.mean(np.argmin(Dm, 1) == np.arange(3))),
                "state_mae": [float(s_mae[k][j]) for k in range(3)],
            })
    # aggregate
    def agg(items):
        D = np.mean([x["D"] for x in items], 0)
        Dd = np.mean([x["Dd"] for x in items], 0)
        Dm = np.mean([x["Dm"] for x in items], 0)
        return {
            "n": len(items),
            "latent_l1": {NAMES[k]: float(np.mean([x["own"][k] for x in items])) for k in range(3)},
            "latent_dev": {NAMES[k]: float(np.mean([x["own_dev"][k] for x in items])) for k in range(3)},
            "latent_mean": {NAMES[k]: float(np.mean([x["own_mean"][k] for x in items])) for k in range(3)},
            "match_full": float(np.mean([x["match"] for x in items])),
            "match_dev": float(np.mean([x["match_dev"] for x in items])),
            "match_mean": float(np.mean([x["match_mean"] for x in items])),
            "state_mae": {NAMES[k]: float(np.mean([x["state_mae"][k] for x in items])) for k in range(3)},
            "matrix_full": D.tolist(), "matrix_dev": Dd.tolist(), "matrix_mean": Dm.tolist(),
        }
    out = {"checkpoint": args.checkpoint, "use_v3": bool(args.v3), "n_triplets": len(per),
           "overall": agg(per), "per_l": {}}
    for L in sorted(set(x["L"] for x in per)):
        out["per_l"][str(L)] = agg([x for x in per if x["L"] == L])
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["overall"], indent=2), flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
