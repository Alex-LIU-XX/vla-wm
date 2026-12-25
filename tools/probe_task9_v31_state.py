#!/usr/bin/env python3
"""Linear probe: is state information linearly decodable from the v3.1 latent?"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
sys.path.insert(0, str(ROOT / "tools"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))
DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV31(base).to(DEV)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    model.eval()
    return model


@torch.no_grad()
def extract(model, idx, state, feats, batch=32):
    X, Y = [], []
    for i in range(0, len(idx), batch):
        ids = idx[i:i + batch]
        v = torch.from_numpy(np.asarray(feats[ids])).to(DEV).float()
        s = torch.from_numpy(state[ids]).to(DEV).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.encode(v, s)
            f = model.pool_latent(z).float()
        X.append(f.cpu().numpy()); Y.append(state[ids].astype(float))
    return np.concatenate(X), np.concatenate(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=10.0)
    args = ap.parse_args()
    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    train_idx = np.where(np.isin(ep, TRAIN_EPS))[0]
    val_idx = np.where(np.isin(ep, VAL_EPS))[0]
    model = load_model(args.checkpoint)
    Xtr, Ytr = extract(model, train_idx, state, feats)
    Xva, Yva = extract(model, val_idx, state, feats)
    mu = Xtr.mean(0, keepdims=True); sd = np.maximum(Xtr.std(0, keepdims=True), 1e-6)
    Xtrn = (Xtr - mu) / sd; Xvan = (Xva - mu) / sd
    reg = Ridge(alpha=args.alpha).fit(Xtrn, Ytr)
    pred = reg.predict(Xvan)
    mae = np.abs(pred - Yva).mean(0)
    r2 = r2_score(Yva, pred, multioutput="raw_values")
    out = {
        "checkpoint": args.checkpoint, "alpha": args.alpha,
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "probe": "Ridge on pool_latent(z_t) (mean+max, 2048-d) -> 7D raw state",
        "state_mae_per_dim": mae.tolist(),
        "state_r2_per_dim": r2.tolist(),
        "state_mae_mean": float(mae.mean()),
        "state_r2_mean": float(np.mean(r2)),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
