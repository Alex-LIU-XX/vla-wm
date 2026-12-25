#!/usr/bin/env python3
"""Measure how large the *true* counterfactual latent differences are.

Uses the v3 encoder (the shared image+state encoder) to encode the true target
frames of the correct / opposite / random branches, and compares them.
This is the upper-level signal that the transition model is asked to learn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v3 import ACValuePredictorV3  # noqa: E402
import src.models.utils.modules as _vj_mod  # noqa: E402

_orig_rope = _vj_mod.rotate_queries_or_keys
_vj_mod.rotate_queries_or_keys = lambda x, pos: _orig_rope(x, pos.to(x.dtype))
DEV = "cuda"
D31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
VAL_EPS = list(range(428, 433))


def load_model(ckpt):
    enc, base = vjepa2_ac_vit_giant(pretrained=False); del enc
    model = ACValuePredictorV3(base).to(DEV)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
    model.eval()
    return model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt")
    ap.add_argument("--out", default=str(ROOT / "results/task9_v31_true_latent_branch.json"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_model(args.checkpoint)
    bep = np.load(D31 / "branch_episode.npy").astype(np.int64)
    bL = np.load(D31 / "branch_L.npy").astype(np.int64)
    bvalid = np.load(D31 / "branch_valid.npy")
    start_idx = np.load(D31 / "branch_start_feat_idx.npy").astype(np.int64)
    target_idx = np.load(D31 / "branch_target_feat_idx.npy").astype(np.int64)
    start_state = np.load(D31 / "branch_start_state7.npy").astype(np.float32)
    target_state = np.load(D31 / "branch_target_state7.npy").astype(np.float32)
    feats = np.load(D31 / "branch_features_ext_2ac.npy", mmap_mode="r")
    sel = np.where(np.isin(bep, VAL_EPS))[0]
    per_l = {int(L): {"full": [], "mean": [], "dev": []} for L in bL}
    for bi in sel:
        for li, L in enumerate(bL):
            if not bvalid[bi, :, li].all():
                continue
            s0 = torch.from_numpy(start_state[bi][None]).to(DEV).float()
            v0 = torch.from_numpy(np.asarray(feats[start_idx[bi]][None])).to(DEV).float()
            z0 = model.encode(v0, s0)
            zs = []
            for k in range(3):
                ti = target_idx[bi, k, li]
                vt = torch.nn.functional.layer_norm(
                    torch.from_numpy(np.asarray(feats[ti][None])).to(DEV).float(), (1408,))
                st = torch.from_numpy(target_state[bi, k, li][None]).to(DEV).float()
                zs.append(model.encode(vt, st))
            for k in (1, 2):
                diff = (zs[0] - zs[k]).abs()
                per_l[int(L)]["full"].append(float(diff.mean()))
                per_l[int(L)]["mean"].append(float((zs[0].mean(1) - zs[k].mean(1)).abs().mean()))
                zd = (zs[0] - zs[0].mean(1, keepdim=True) - (zs[k] - zs[k].mean(1, keepdim=True))).abs()
                per_l[int(L)]["dev"].append(float(zd.mean()))
    out = {"checkpoint": args.checkpoint, "per_l": {}, "description": "true target latent distance correct vs opposite/random, averaged over val branch points"}
    for L in sorted(per_l):
        out["per_l"][str(L)] = {k: float(np.mean(v)) for k, v in per_l[L].items() if v}
    Path(args.out).write_text(json.dumps(out, indent=2))
    Ls = sorted(int(k) for k in out["per_l"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), dpi=160)
    for ax, key, title in [(axes[0], "full", "true target latent L1"), (axes[1], "dev", "true token-deviation L1")]:
        ax.plot(Ls, [out["per_l"][str(L)][key] for L in Ls], marker="o", ms=3)
        ax.set_xlabel("L"); ax.set_ylabel("L1"); ax.set_title(title); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/创新点/fig_task9_v31_true_latent_action_effect.png", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: out["per_l"][k] for k in ("10", "16", "24", "32")}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
