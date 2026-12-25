#!/usr/bin/env python3
"""K=1 action control for the pure-latent v3.1 model.

Compare correct / opposite / random action blocks from the same start latent.
Everything (transition and process head) is latent-only; there is no state
argument.  Reports p1 MAE, latent L1 to the true s+L latent, and action-induced
latent / score shifts.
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
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))

DEV = "cuda"
DATA = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_20hz")
TRAIN_EPS = list(range(383, 428))
VAL_EPS = list(range(428, 433))
L_LIST = list(range(1, 33))
VARIANTS = ("correct", "opposite", "random")


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False)
    del enc
    model = ACValuePredictorV31(base).to(DEV)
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
    ap.add_argument("--per-l", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = load_model(args.checkpoint)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

    ep = np.load(DATA / "episode.npy").astype(np.int64)
    state = np.load(DATA / "state7.npy").astype(np.float32)
    action = np.load(DATA / "action_delta.npy").astype(np.float32)
    progress = np.load(DATA / "progress.npy").astype(np.float32)
    feats = np.load(DATA / "features_ext_2ac.npy", mmap_mode="r")
    lengths, offsets = {}, {}
    for e in range(383, 433):
        ids = np.where(ep == e)[0]
        lengths[e] = int(len(ids)); offsets[e] = int(ids[0])
    valid_next = np.zeros(len(ep), dtype=bool); valid_next[:-1] = ep[1:] == ep[:-1]
    tr = np.isin(ep, TRAIN_EPS) & valid_next
    action_mean = action[tr].mean(0).astype(np.float32)
    action_std = np.maximum(action[tr].std(0).astype(np.float32), 1e-6)
    action_norm = (action - action_mean) / action_std

    per_l = {}
    rng = np.random.default_rng(args.seed)
    all_rec = {v: [] for v in VARIANTS}
    for L in L_LIST:
        starts = np.asarray([s for e in VAL_EPS for s in range(offsets[e], offsets[e] + lengths[e] - L)], dtype=np.int64)
        if len(starts) == 0:
            continue
        n = min(args.per_l, len(starts))
        starts = starts[np.sort(rng.choice(len(starts), size=n, replace=False))]
        pool = np.asarray([s for e in VAL_EPS for s in range(offsets[e], offsets[e] + lengths[e] - L)], dtype=np.int64)
        r = np.random.default_rng(args.seed + L)
        rec = {v: {"p": [], "true": [], "latent_l1": [], "latent_rel": [], "latent_cos": []} for v in VARIANTS}
        true_z = []
        for i in range(0, n, 32):
            st = starts[i:i + 32]; B = len(st); targets = st + L
            s0 = torch.from_numpy(state[st]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats[st])).to(DEV).float()
            vt = F.layer_norm(torch.from_numpy(np.asarray(feats[targets])).to(DEV).float(), (1408,))
            st_true = torch.from_numpy(state[targets]).to(DEV).float()
            lengths_t = torch.full((B,), L, device=DEV, dtype=torch.long)
            raw_true = torch.zeros(B, 32, 7, device=DEV); nm_true = torch.zeros(B, 32, 7, device=DEV)
            raw_rand = torch.zeros(B, 32, 7, device=DEV); nm_rand = torch.zeros(B, 32, 7, device=DEV)
            for j, s in enumerate(st):
                raw_true[j, :L] = torch.from_numpy(action[s:s + L]).float().to(DEV)
                nm_true[j, :L] = torch.from_numpy(action_norm[s:s + L]).float().to(DEV)
                rr = int(pool[r.integers(0, len(pool))])
                if len(pool) > 1:
                    while rr == int(s):
                        rr = int(pool[r.integers(0, len(pool))])
                raw_rand[j, :L] = torch.from_numpy(action[rr:rr + L]).float().to(DEV)
                nm_rand[j, :L] = torch.from_numpy(action_norm[rr:rr + L]).float().to(DEV)
            blocks = {"correct": (raw_true, nm_true), "opposite": (-raw_true, -nm_true), "random": (raw_rand, nm_rand)}
            with autocast():
                z0 = model.encode(v0, s0)
                zt = model.encode(vt, st_true)
                for v in VARIANTS:
                    raw, nm = blocks[v]
                    _, outs = model.rollout(z0, [raw], [nm], lengths_t)
                    z = outs[0]["latent"].float()
                    p = outs[0]["value_next"].view(-1).float()
                    rec[v]["p"].extend(p.cpu().numpy().tolist())
                    rec[v]["true"].extend(progress[targets].astype(float).tolist())
                    l1 = (z - zt).abs().mean(dim=(1, 2))
                    rec[v]["latent_l1"].extend(l1.cpu().numpy().tolist())
                    rec[v]["latent_rel"].extend((l1 / (zt.abs().mean(dim=(1, 2)) + 1e-6)).cpu().numpy().tolist())
                    rec[v]["latent_cos"].extend(F.cosine_similarity(z, zt, dim=-1).mean(1).cpu().numpy().tolist())
        out = {"n": n, "variants": {}}
        p = {v: np.asarray(rec[v]["p"]) for v in VARIANTS}
        true = np.asarray(rec["correct"]["true"])
        for v in VARIANTS:
            out["variants"][v] = {
                "p1_mae": float(np.mean(np.abs(p[v] - true))),
                "p1_mean": float(np.mean(p[v])),
                "latent_l1": float(np.mean(rec[v]["latent_l1"])),
                "latent_rel": float(np.mean(rec[v]["latent_rel"])),
                "latent_cos": float(np.mean(rec[v]["latent_cos"])),
            }
            all_rec[v].extend(rec[v]["p"])
        for v in ("opposite", "random"):
            out.setdefault("sensitivity", {})[v] = {
                "p_abs": float(np.mean(np.abs(p[v] - p["correct"]))),
                "p_signed": float(np.mean(p[v] - p["correct"])),
                "frac_p_correct_better": float(np.mean(np.abs(p["correct"] - true) < np.abs(p[v] - true))),
            }
        per_l[str(L)] = out
        print(f"L={L:2d} n={n:3d} p1 MAE corr={out['variants']['correct']['p1_mae']:.4f} "
              f"opp={out['variants']['opposite']['p1_mae']:.4f} rand={out['variants']['random']['p1_mae']:.4f} "
              f"latent L1 corr={out['variants']['correct']['latent_l1']:.4f} "
              f"opp={out['variants']['opposite']['latent_l1']:.4f} rand={out['variants']['random']['latent_l1']:.4f}", flush=True)
    summary = {
        "checkpoint": args.checkpoint, "per_l": args.per_l, "seed": args.seed,
        "test": "K=1, pure latent, no state input/output",
        "definition": {
            "correct": "true DROID state-delta block",
            "opposite": "elementwise negation -a",
            "random": "length-L block from another validation window",
        },
        "per_l": per_l,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
