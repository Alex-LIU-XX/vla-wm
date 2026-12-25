#!/usr/bin/env python3
"""Upper bound/ceiling of action-target matching on true branch targets.

For each val branch point and L, encode the three true target latents and
compute the 3x3 target-target distance matrix.  If the diagonal is not the
argmin, the branch targets themselves are not distinguishable in that metric.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
D31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_31")
D31 = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task9_v31")
VAL_EPS = list(range(428, 433))


@torch.no_grad()
def main():
    ckpt = "/mnt/data/wm_robust_vla_weights/task9_vjepa_value_v3/task9_vjepa_value_v3_seed0_best.pt"
    enc, base = vjepa2_ac_vit_giant(pretrained=False); del enc
    model = ACValuePredictorV3(base).to(DEV)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
    model.eval()
    bep = np.load(D31 / "branch_episode.npy").astype(np.int64)
    bL = np.load(D31 / "branch_L.npy").astype(np.int64)
    bvalid = np.load(D31 / "branch_valid.npy")
    target_idx = np.load(D31 / "branch_target_feat_idx.npy").astype(np.int64)
    target_state = np.load(D31 / "branch_target_state7.npy").astype(np.float32)
    feats = np.load(D31 / "branch_features_ext_2ac.npy", mmap_mode="r")
    rec = {k: [] for k in ["match_full", "match_dev", "match_mean", "diag_full", "diag_dev",
                            "corr_vs_neg_full", "corr_vs_neg_dev"]}
    n = 0
    for bi in np.where(np.isin(bep, VAL_EPS))[0]:
        for li, L in enumerate(bL):
            if not bvalid[bi, :, li].all():
                continue
            zs = []
            for k in range(3):
                ti = target_idx[bi, k, li]
                vt = torch.nn.functional.layer_norm(
                    torch.from_numpy(np.asarray(feats[ti][None])).to(DEV).float(), (1408,))
                st = torch.from_numpy(target_state[bi, k, li][None]).to(DEV).float()
                zs.append(model.encode(vt, st))
            D = np.zeros((3, 3)); Dd = np.zeros((3, 3)); Dm = np.zeros((3, 3))
            for a in range(3):
                for b in range(3):
                    D[a, b] = float((zs[a] - zs[b]).abs().mean())
                    za = zs[a] - zs[a].mean(1, keepdim=True); zb = zs[b] - zs[b].mean(1, keepdim=True)
                    Dd[a, b] = float((za - zb).abs().mean())
                    Dm[a, b] = float((zs[a].mean(1) - zs[b].mean(1)).abs().mean())
            rec["match_full"].append(float(np.mean(np.argmin(D, 1) == np.arange(3))))
            rec["match_dev"].append(float(np.mean(np.argmin(Dd, 1) == np.arange(3))))
            rec["match_mean"].append(float(np.mean(np.argmin(Dm, 1) == np.arange(3))))
            rec["diag_full"].append(float(np.mean(np.diag(D))))
            rec["diag_dev"].append(float(np.mean(np.diag(Dd))))
            rec["corr_vs_neg_full"].append(float((D[0, 1] + D[0, 2]) / 2))
            rec["corr_vs_neg_dev"].append(float((Dd[0, 1] + Dd[0, 2]) / 2))
            n += 1
    out = {"checkpoint": ckpt, "n": n, "per_metric": {k: float(np.mean(v)) for k, v in rec.items()}}
    Path(ROOT / "results/task9_v31_branch_target_upper.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
