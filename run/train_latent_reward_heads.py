"""Train latent success and progress heads from automatic glow labels.

For the stove task the burner glow is detected in the external RGB frames and
used as a free success label.  A frame-level MLP maps V-JEPA 2-AC features to
(1) success probability and (2) normalized task progress.  No simulator state
or action labels are used for these heads.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = Path("/mnt/data/wm_robust_vla_data/jepa_ac")
DEV = "cuda"


def glow_count(img):
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return int(((r > 0.45) & (g < 0.25) & (b < 0.25) & (r - g > 0.3)).sum())


def make_labels(ep, task, frames):
    n = len(ep)
    succ = np.zeros(n, np.float32)
    phase = np.zeros(n, np.float32)
    for e in np.unique(ep[task == 9]):
        ids = np.where(ep == e)[0]
        counts = np.array([glow_count(np.asarray(frames[i])) for i in ids])
        hit = np.where(counts > 10)[0]
        tstar = int(hit[0]) if len(hit) else len(ids) - 1
        succ[ids[tstar:]] = 1.0
        phase[ids] = np.minimum(np.arange(len(ids)) / max(1, tstar), 1.0)
    return succ, phase


def pool_features(feats_path, out_path):
    if Path(out_path).exists():
        return np.load(out_path, mmap_mode="r")
    feats = np.load(feats_path, mmap_mode="r")
    N = len(feats)
    out = np.empty((N, 2816), np.float32)
    for i in range(0, N, 64):
        b = np.asarray(feats[i:i + 64], dtype=np.float32)
        b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-6)
        out[i:i + len(b)] = np.concatenate([b.mean(1), b.max(1)], 1)
    np.save(out_path, out)
    return out


class Head(nn.Module):
    def __init__(self, nin=2816, hidden=512, out=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(nin, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hidden // 2, out),
        )

    def forward(self, x):
        return self.net(x)


def train_head(X, y_succ, y_phase, tr, te, epochs=1500, seed=0):
    torch.manual_seed(seed)
    model = Head(X.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    Xtr = torch.tensor(X[tr]).cuda()
    S = torch.tensor(y_succ[tr]).cuda()
    P = torch.tensor(y_phase[tr]).cuda()
    posw = torch.tensor([(S == 0).sum() / max(1, S.sum())]).cuda()
    for step in range(epochs):
        idx = torch.randint(0, len(Xtr), (256,), device="cuda")
        pred = model(Xtr[idx])
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], S[idx], pos_weight=posw) + F.mse_loss(pred[:, 1], P[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0:
            print("step", step, loss.item(), flush=True)
    model.eval()
    with torch.no_grad():
        Xte = torch.tensor(X[te]).cuda()
        pred = model(Xte)
        pc = pred[:, 0].sigmoid().cpu().numpy()
        pp = pred[:, 1].cpu().numpy()
        yc = y_succ[te]; yp = y_phase[te]
        pos = pc[yc == 1]; neg = pc[yc == 0]
        auc = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
        # phase MAE on pre-success frames, and final-frame prediction
        mae = np.abs(pp - yp).mean()
        # ranking: for each test episode, does the final 2 frames have highest success scores?
        return dict(auc=float(auc), success_pos_mean=float(pos.mean()), success_neg_mean=float(neg.mean()),
                    phase_mae=float(mae), phase_final_mean=float(pp[yc == 1].mean()) if (yc==1).any() else None), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="ext,wrist")
    ap.add_argument("--train_range", default="383-407")
    ap.add_argument("--test_range", default="408-432")
    args = ap.parse_args()
    meta = np.load(D / "meta_arrays.npz")
    ep, task = meta["episode"], meta["task"]
    frames = np.load(D / "frames_ext_256.npy", mmap_mode="r")
    succ, phase = make_labels(ep, task, frames)
    print("target positive frames", int(succ.sum()), "episodes", len(np.unique(ep[succ > 0])), flush=True)

    camtag = args.cams.replace(",", "_")
    feats = {}
    for cam in args.cams.split(","):
        p = D / f"features_{cam}_2ac.npy"
        if p.exists():
            feats[cam] = pool_features(p, D / f"pooled_{cam}_meanmax.npy")
    keys = list(feats)
    X = np.concatenate([feats[k] for k in keys], 1)
    sel = np.where(task == 9)[0]
    y_succ, y_phase = succ[sel], phase[sel]
    e_sel = ep[sel]
    out = dict(cameras=keys, dim=int(X.shape[1]), target_frames=int(len(sel)), positives=int(y_succ.sum()))
    results = {}
    # 25/25 heldout target episodes
    lo,hi=[int(x) for x in args.train_range.split("-")]; tlo,thi=[int(x) for x in args.test_range.split("-")]
    tr_e = set(range(lo, hi+1)); te_e = set(range(tlo, thi+1))
    tr = np.array([e in tr_e for e in e_sel]); te = ~tr
    res, model = train_head(X[sel], y_succ, y_phase, tr, te)
    print("heldout", json.dumps(res), flush=True)
    results["heldout_383_407"] = res
    torch.save(model.state_dict(), D / f"reward_head_holdout_{camtag}.pt")
    # one-demo (383) only
    tr = e_sel == 383; te = np.array([e in te_e for e in e_sel])
    res1, model1 = train_head(X[sel], y_succ, y_phase, tr, te, epochs=1000)
    print("one_demo", json.dumps(res1), flush=True)
    results["one_demo_383"] = res1
    torch.save(model1.state_dict(), D / f"reward_head_onedemo_{camtag}.pt")
    # all target episodes for final planning
    tr = np.ones(len(sel), bool); te = np.ones(len(sel), bool)
    resall, modelall = train_head(X[sel], y_succ, y_phase, tr, te, epochs=1500)
    print("all_target_in_sample", json.dumps(resall), flush=True)
    results["all_target"] = resall
    torch.save(modelall.state_dict(), D / f"reward_head_all_{camtag}.pt")
    out["eval_range"] = results["heldout_383_407"]
    out["eval_onedemo"] = results["one_demo_383"]
    out["eval_all"] = resall
    (D / "reward_head_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
