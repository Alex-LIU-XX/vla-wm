#!/usr/bin/env python3
"""Compare task0 qpos-derived and Yuheng dense progress labels/predictions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/workspace/wm_robust_vla")
sys.path.insert(0, str(ROOT / "src/vjepa2_code"))
from src.hub.backbones import vjepa2_ac_vit_giant  # noqa: E402
from src.models.ac_value_predictor_v31 import ACValuePredictorV31  # noqa: E402

D = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot")
DY = Path("/mnt/data/wm_robust_vla_data/jepa_ac/task0_fewshot_yuheng")
OUT = ROOT / "docs/创新点/fig_task9_task0_progress_yuheng.png"
for fam in ["Alibaba PuHuiTi", "Droid Sans Fallback", "Noto Sans CJK SC", "WenQuanYi Zen Hei"]:
    if any(f.name == fam for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def predict(ckpt, idx):
    feats = np.load(D / "features_ext_2ac.npy", mmap_mode="r")
    states = np.load(D / "state7.npy")
    F = torch.from_numpy(np.asarray(feats[idx])).float().cuda()
    S = torch.from_numpy(states[idx]).float().cuda()
    enc, base = vjepa2_ac_vit_giant(pretrained=False); del enc
    model = ACValuePredictorV31(base).cuda()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.encode(F, S)
        p = model.process(z).view(-1).float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return p


def main():
    ep = np.load(D / "episode.npy"); steps = np.load(D / "step.npy")
    qprog = np.load(D / "progress.npy"); yprog = np.load(DY / "progress.npy")
    val = np.where(np.isin(ep, [428, 429]))[0]
    p_q = predict("/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_scratch/task0_open_drawer_fewshot_scratch_best.pt", val)
    p_y = predict("/mnt/data/wm_robust_vla_weights/task0_open_drawer_fewshot_yuheng/task0_open_drawer_fewshot_yuheng_best.pt", val)
    true = yprog[val]
    metrics = {}
    for name, p in [("qpos_progress_ckpt", p_q), ("yuheng_progress_ckpt", p_y)]:
        metrics[name] = {"mae": float(np.abs(p - true).mean()),
                         "rmse": float(np.sqrt(((p - true) ** 2).mean())),
                         "spearman": float(spearmanr(p, true).correlation),
                         "p_min": float(p.min()), "p_max": float(p.max())}
    (D / "progress_comparison.json").write_text(json.dumps(metrics, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.0), dpi=180)
    ax = axes[0]
    m = ep == 383
    x = steps[m]
    ax.plot(x, qprog[m], color="#64748b", label="qpos-derived")
    ax.plot(x, yprog[m], color="#d97706", label="Yuheng dense")
    ax.set_title("init 0 的真实 progress", fontsize=11)
    ax.set_xlabel("step", fontsize=9); ax.set_ylabel("progress", fontsize=9)
    ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.18)

    ax = axes[1]
    m = ep[val] == 428
    x = steps[val][m]
    ax.plot(x, true[m], color="#d97706", lw=2.0, label="true Yuheng")
    ax.plot(x, p_q[m], color="#64748b", label="qpos-progress ckpt")
    ax.plot(x, p_y[m], color="#2563eb", label="Yuheng-progress ckpt")
    ax.set_title("init 3：预测 p vs Yuheng progress", fontsize=11)
    ax.set_xlabel("step", fontsize=9); ax.set_ylabel("progress / p", fontsize=9)
    ax.legend(fontsize=7, frameon=False); ax.grid(alpha=.18)

    ax = axes[2]
    labels = ["MAE", "RMSE", "Spearman"]
    q = [metrics["qpos_progress_ckpt"][k] for k in ["mae", "rmse", "spearman"]]
    y = [metrics["yuheng_progress_ckpt"][k] for k in ["mae", "rmse", "spearman"]]
    xx = np.arange(3); w = .35
    ax.bar(xx - w/2, q, w, color="#64748b", label="qpos-progress ckpt")
    ax.bar(xx + w/2, y, w, color="#2563eb", label="Yuheng-progress ckpt")
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("held-out init 3/4 上的进度头", fontsize=11)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=.18)

    fig.suptitle("task0 progress：LiBERO demo 参考帧生成的 Yuheng dense progress", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(OUT, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("wrote", OUT)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
